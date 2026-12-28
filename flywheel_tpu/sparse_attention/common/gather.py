# Copyright 2026 heavyball-research
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Generic SparseCore paged gather engine shared across sparse attention
variants (DSA and CSA2): gathers each token's selected primary rows and a
pluggable SecondStream from paged HBM caches into dense HBM buffers."""

import functools
from typing import NamedTuple

import jax
import jax.numpy as jnp
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu, tpu_sc as plsc

from flywheel_tpu.core.tpu import NUM_LANES, NUM_SUBLANES
from flywheel_tpu.topk.kernels.sparse_core_topk import sparse_core_vmem_words

# A primary cache row's 512 fp8 dims, 4 a 32-bit word: byte b of word w is
# dim 128 b + w.
ROW_WORDS = 128
# Top-k slots one gather moves. A call of one token cuts them in half, so
# that every worker takes a chunk.
CHUNK_SLOTS = 128
MIN_CHUNK_SLOTS = 64
# Note (david): a ring step starts the chunk GATHER_LEAD chunks ahead of the
# one it finishes, which takes GATHER_LEAD + 1 buffers; one more buffer lets
# a refill wait on a write-back whose read has already finished.
GATHER_LEAD = 2
MIN_BUFFERS = GATHER_LEAD + 1
MAX_BUFFERS = GATHER_LEAD + 2
# Note (david): the row of an unused slot, which its gather skips.
IGNORED_ROW = -1
# The logical index of an unused slot.
UNUSED_INDEX = -1
UNUSED_FLAG = 1
BYTE_BITS = 8
HALF_BITS = 16
WORD_BITS = 32
# Lanes of a token's metadata row: its request's block-table offset, the last
# position it may attend (-1 for padding), and the slots the gather fills and
# the attention reads, from slot 0 on.
META_WORDS = 16
META_TABLE_OFFSET = 0
META_POSITION = 1
META_SLOTS = 2
# Rows of the buffers' state: whether the chunk last started in a buffer is
# active (its gather and write-back issued), and whether the buffer holds
# finite words throughout.
STATE_ACTIVE = 0
STATE_FILLED = 1
NUM_STATE_ROWS = 2
# Lanes of the call's chunk row: the index row of its first token, that
# token's row of the metadata, and the call's last tokens that gather
# nothing, which its workers skip.
CHUNK_WORDS = 16
CHUNK_FIRST_INDEX_ROW = 0
CHUNK_FIRST_TOKEN = 1
CHUNK_EMPTY_TOKENS = 2
SEM_ROWS = 0
SEM_STREAM = 1
SEM_OUT = 2
NUM_SEM_ROWS = 3
# VMEM words of a chunk buffer per slot outside its second stream: its index,
# row and flag words and its primary row.
RING_WORDS_PER_SLOT = 3 + ROW_WORDS
# Note (david): a worker copies a request's table entries once, through the
# page of the last entry its token's used slots may name, in pieces of the
# largest power of two up to min(MAX_TABLE_PIECE, pages_per_seq) entries, the
# last one moved back to end at the row's end; a later token of the request
# copies only the pieces past them. A SparseCore copy starts on a 32-byte
# granule, so a row's copies start at the granule that holds its first entry
# and the row's entry i lands at i plus the row's offset within that granule.
MAX_TABLE_PIECE = 128
TABLE_GRANULE = 8
# Lanes of the table state: the table offset of the request whose entries the
# table holds (NO_REQUEST before the first), and the pieces it holds.
TABLE_STATE_WORDS = 2
TABLE_OFFSET = 0
TABLE_PIECES = 1
NO_REQUEST = -1
# The RingRefs fields before the ring's scratch.
NUM_RING_OPERANDS = 4


def table_words(pages_per_seq: int) -> int:
    """VMEM words of a table row of pages_per_seq entries from any offset."""
    return pl.cdiv(pages_per_seq, TABLE_GRANULE) * TABLE_GRANULE + TABLE_GRANULE


def table_skew(offset: jax.Array) -> jax.Array:
    """Where a table row at offset starts within its first granule."""
    return offset & (TABLE_GRANULE - 1)


def tiled_index_slot(token, slot, slots_per_token: int) -> jax.Array:
    """The flat offset of (token, slot) in (T, slots_per_token) indices laid
    out in (NUM_SUBLANES, NUM_LANES) tiles, the tiles row by row."""
    tile = (token // NUM_SUBLANES) * (slots_per_token // NUM_LANES)
    tile = tile + slot // NUM_LANES
    within = lax.rem(token, NUM_SUBLANES) * NUM_LANES + lax.rem(slot, NUM_LANES)
    return tile * (NUM_SUBLANES * NUM_LANES) + within


def gather_layout(
    num_tokens: int,
    top_k: int,
    row_words: int,
    vmem_words: int,
    stream_words: int,
) -> tuple[int, int]:
    """(chunk_slots, num_buffers) of a gather whose scratch fits vmem_words
    of a subcore's VMEM next to its row_words-word table row, its second
    stream taking stream_words a slot: the largest chunk of which
    MIN_BUFFERS fit, CHUNK_SLOTS only if every worker gets a chunk, and as
    many buffers as fit up to MAX_BUFFERS."""
    sparse_core = pltpu.get_tpu_info().sparse_core
    num_workers = sparse_core.num_cores * sparse_core.num_subcores
    if num_tokens * top_k // CHUNK_SLOTS < num_workers:
        slot_choices = (MIN_CHUNK_SLOTS,)
    else:
        slot_choices = (CHUNK_SLOTS, MIN_CHUNK_SLOTS)
    free_words = vmem_words - (CHUNK_WORDS + META_WORDS + row_words)
    slot_words = RING_WORDS_PER_SLOT + stream_words
    for chunk_slots in slot_choices:
        num_buffers = free_words // (chunk_slots * slot_words)
        if num_buffers >= MIN_BUFFERS:
            return chunk_slots, min(MAX_BUFFERS, num_buffers)
    raise ValueError(
        f"A {row_words}-word block-table row leaves room for"
        f" {num_buffers} gather buffers in {vmem_words} words of SparseCore"
        f" VMEM; the gather needs {MIN_BUFFERS}."
    )


class SparseCorePlan(NamedTuple):
    """A SparseCore kernel's body on its operands, outputs and scratch."""

    body: functools.partial
    out_type: tuple[jax.ShapeDtypeStruct, ...]
    scratch_types: tuple


def gathered_types(
    num_tokens: int, top_k: int, stream
) -> tuple[jax.ShapeDtypeStruct, ...]:
    """The gather's outputs: num_tokens tokens' top_k primary rows, then the
    static stream's outputs."""
    num_slots = num_tokens * top_k
    return (
        jax.ShapeDtypeStruct((num_slots, ROW_WORDS), jnp.int32),
        *stream.out_types(num_slots),
    )


def ring_scratch_types(num_buffers: int, chunk_slots: int) -> tuple:
    """A GatherRing's scratch outside its second stream, in RingRefs order."""
    return (
        pltpu.VMEM((CHUNK_WORDS,), jnp.int32),
        pltpu.VMEM((num_buffers, chunk_slots), jnp.int32),
        pltpu.VMEM((num_buffers, chunk_slots), jnp.int32),
        pltpu.SMEM((NUM_STATE_ROWS, num_buffers), jnp.int32),
        pltpu.VMEM((num_buffers, chunk_slots, ROW_WORDS), jnp.int32),
        pltpu.SemaphoreType.DMA((NUM_SEM_ROWS, num_buffers)),
    )


class SecondStream:
    """A GatherRing's second stream on its cache, outputs and scratch: it
    reads each used slot through the slot's row with the primary rows, readies
    its buffer once the chunk lands and writes it back with them. A static
    stream descriptor binds one. The defaults keep no state and read every
    chunk with gather_copy."""

    zeroed_buffers = ()
    # A fixed stream fills every chunk, including zeroing its unused lanes.
    fixed_slots = False

    def reset(self) -> None:
        """Runs at the ring's reset."""

    def call_prologue(
        self,
        ring: "GatherRing",
        rows: "TokenRows",
        chunk_row,
        pages_per_seq,
        indices_hbm,
        first_chunk,
    ) -> None:
        """Runs before the ring, even on workers with no active chunks."""

    def primary_rows(self, rows, slot):
        """Indices for the primary HBM read; the second stream keeps rows."""
        del slot
        return rows

    def start_rows(self, ring: "GatherRing", rows_copy, rows, slot) -> None:
        """Starts the chunk's primary rows into buffer slot, by default
        rows_copy, the copy through the cache rows."""
        del ring, rows, slot
        rows_copy.start()

    def wait_rows(self, ring: "GatherRing", rows_copy, rows, slot) -> None:
        del ring, rows, slot
        rows_copy.wait()

    def load_token_rows(
        self, ring: "GatherRing", token, rows: "TokenRows", pages_per_seq
    ):
        pltpu.sync_copy(ring.refs.token_meta_hbm.at[token], rows.meta)
        meta = ring.meta_row(rows.meta)
        ring.load_table(
            rows, meta[META_TABLE_OFFSET], meta[META_POSITION], pages_per_seq
        )

    def load_token(self, ring: "GatherRing", rows: "TokenRows") -> None:
        """Runs once a token's metadata row and table entries are loaded."""

    def prepare_indices(self, ring, slot, first_slot, index_at, meta, table):
        """Resolve the shared gather indices and stage the second stream."""
        positions = ring.compute_rows(slot, first_slot, index_at, meta, table)
        self.fill(ring, slot, positions)

    def fill(self, ring: "GatherRing", slot, positions) -> None:
        """Runs once the chunk's rows are computed, positions its (lane,
        logical index, is_used) vectors, an unused slot's index 0."""

    def gather_copy(self, rows, slot, sem):
        raise NotImplementedError

    def start(self, rows, slot, sem) -> None:
        self.gather_copy(rows, slot, sem).start()

    def wait(self, rows, slot, sem) -> None:
        self.gather_copy(rows, slot, sem).wait()

    def prepare(self, ring: "GatherRing", slot) -> None:
        """Readies the chunk's buffer once its gathers land."""

    def out_copies(self, ring: "GatherRing", first_slot, slot, sem):
        raise NotImplementedError


def sparse_core_mesh() -> plsc.VectorSubcoreMesh:
    sparse_core = pltpu.get_tpu_info().sparse_core
    return plsc.VectorSubcoreMesh(
        core_axis_name="core",
        subcore_axis_name="subcore",
        num_cores=sparse_core.num_cores,
        num_subcores=sparse_core.num_subcores,
    )


def sparse_core_barrier(sem: jax.Array) -> None:
    """Blocks until every subcore of sparse_core_mesh reaches it, with sem a
    regular semaphore: each subcore meets its peers on the other cores, then
    the subcores of its own core meet. The writes a subcore waited before it
    are done for every subcore after it."""
    pltpu.core_barrier(sem, core_axis_name="core")
    plsc.subcore_barrier()


def gather_compiler_params() -> pltpu.CompilerParams:
    # Note (david): untiled operands let the gather take narrow second-stream
    # rows (e.g. 16-word rope rows or 1-word scales). The top-k it shares a
    # call with takes no layout passes, so neither does it.
    return pltpu.CompilerParams(
        use_tc_tiling_on_sc=False,
        needs_layout_passes=False,
        disable_bounds_checks=True,
    )


def gather_plan(
    num_tokens: int,
    top_k: int,
    page_size: int,
    pages_per_seq: int,
    vmem_words: int,
    stream,
    tiled_indices: bool,
) -> SparseCorePlan:
    """The gather of num_tokens tokens' top_k slots on this chip's
    SparseCores, its second stream that of the static stream, its scratch
    within vmem_words of each subcore's VMEM; tiled_indices: the indices are
    laid out as tiled_index_slot says."""
    sparse_core = pltpu.get_tpu_info().sparse_core
    num_workers = sparse_core.num_cores * sparse_core.num_subcores
    chunk_slots, num_buffers = gather_layout(
        num_tokens,
        top_k,
        table_words(pages_per_seq),
        vmem_words - stream.fixed_words,
        stream.words_per_slot,
    )
    body = functools.partial(
        gather_kernel,
        stream=stream,
        num_tokens=num_tokens,
        num_workers=num_workers,
        chunks_per_token=top_k // chunk_slots,
        page_shift=page_size.bit_length() - 1,
        pages_per_seq=pages_per_seq,
        tiled_indices=tiled_indices,
        num_subcores=sparse_core.num_subcores,
        num_lanes=sparse_core.num_lanes,
    )
    scratch_types = (
        pltpu.VMEM((num_buffers, chunk_slots), jnp.int32),
        pltpu.SemaphoreType.DMA((num_buffers,)),
        pltpu.VMEM((META_WORDS,), jnp.int32),
        pltpu.VMEM((table_words(pages_per_seq),), jnp.int32),
        pltpu.SMEM((TABLE_STATE_WORDS,), jnp.int32),
        pltpu.SemaphoreType.DMA(()),
        *ring_scratch_types(num_buffers, chunk_slots),
        *stream.scratch_types(num_buffers, chunk_slots),
    )
    out_type = gathered_types(num_tokens, top_k, stream)
    return SparseCorePlan(body, out_type, scratch_types)


def gather_pallas(
    chunk_row: jax.Array | None,
    indices: jax.Array,
    token_meta: jax.Array,
    block_table: jax.Array,
    rows_cache: jax.Array,
    stream_cache: jax.Array,
    *,
    num_tokens: int,
    top_k: int,
    page_size: int,
    pages_per_seq: int,
    stream,
    tiled_indices: bool,
    name: str,
) -> tuple[jax.Array, ...]:
    """SparseCore paged gather of num_tokens consecutive tokens with the
    static stream's second stream from stream_cache: returns the primary rows,
    then the stream's outputs. With tiled_indices, indices are (T, top_k) laid
    out as tiled_index_slot says, T a multiple of NUM_SUBLANES; the table may
    have any pages_per_seq."""
    plan = gather_plan(
        num_tokens,
        top_k,
        page_size,
        pages_per_seq,
        sparse_core_vmem_words(),
        stream,
        tiled_indices,
    )
    kernel = pl.kernel(
        plan.body,
        out_type=plan.out_type,
        mesh=sparse_core_mesh(),
        scratch_types=plan.scratch_types,
        compiler_params=gather_compiler_params(),
        name=name,
    )
    return kernel(
        chunk_row, indices, token_meta, block_table, rows_cache, stream_cache
    )


class TokenRows(NamedTuple):
    """The gather kernel's rows of the token it gathers: its metadata row,
    its request's table entries, the table state (TABLE_STATE_WORDS, SMEM)
    and the semaphore of the table's copies."""

    meta: jax.Array
    table: jax.Array
    table_state: jax.Array
    table_sem: jax.Array


class RingRefs(NamedTuple):
    """A GatherRing's operands, outputs and scratch (ring_scratch_types),
    outside its second stream."""

    token_meta_hbm: jax.Array
    block_table_hbm: jax.Array
    rows_cache_hbm: jax.Array
    rows_out_hbm: jax.Array
    chunk_vmem: jax.Array
    row_vmem: jax.Array
    flag_vmem: jax.Array
    state_smem: jax.Array
    rows_buffer: jax.Array
    sems: jax.Array


def gather_ring(
    operands: tuple[jax.Array, ...],
    stream_cache_hbm: jax.Array,
    stream_outputs: tuple[jax.Array, ...],
    scratch: tuple[jax.Array, ...],
    *,
    stream,
    page_shift: int,
    num_lanes: int,
) -> "GatherRing":
    """The GatherRing of the RingRefs operands (token metadata, block table,
    primary cache, primary output) and the static stream's cache and outputs,
    with scratch ring_scratch_types, then the stream's."""
    num_ring_scratch = len(RingRefs._fields) - NUM_RING_OPERANDS
    return GatherRing(
        RingRefs(*operands, *scratch[:num_ring_scratch]),
        stream.bind(
            stream_cache_hbm, stream_outputs, scratch[num_ring_scratch:]
        ),
        page_shift=page_shift,
        num_lanes=num_lanes,
    )


class GatherRing:
    """A subcore's ring of chunk buffers. A chunk is chunk_slots top-k slots
    of one token: its rows are gathered into a buffer while earlier chunks
    finish, then written back at the chunk's place, slot c * chunk_slots of
    the call's token-major slots.

    A chunk is active when it starts below its token's slot count. A used
    slot (its index in [0, the token's position]) reads the cache row of its
    index through the token's block-table row. An unused slot reads nothing
    and is flagged; its output rows hold finite words the attention weighs
    by 0. The second stream reads through the same rows, readies its buffer
    once the chunk lands and writes it back with the primary rows.
    """

    def __init__(self, refs: RingRefs, stream, *, page_shift: int, num_lanes):
        self.refs = refs
        self.stream = stream
        self.num_buffers, self.chunk_slots = refs.row_vmem.shape
        self.page_shift = page_shift
        self.num_lanes = num_lanes

    def load_chunk_row(self, chunk_hbm: jax.Array) -> jax.Array:
        """The call's chunk row, as a vector."""
        pltpu.sync_copy(chunk_hbm, self.refs.chunk_vmem)
        return self.refs.chunk_vmem[pl.ds(0, self.num_lanes)]

    def meta_copy(self, token, meta, sem):
        """The copy of the token's metadata row into meta."""
        return pltpu.make_async_copy(
            self.refs.token_meta_hbm.at[token], meta, sem
        )

    def table_copy(self, meta, table, sem):
        """The copy of the table row of meta's request into table."""
        offset = self.meta_row(meta)[META_TABLE_OFFSET]
        return pltpu.make_async_copy(
            self.refs.block_table_hbm.at[pl.ds(offset, table.shape[0])],
            table,
            sem,
        )

    def load_token(self, token, rows: TokenRows, pages_per_seq: int) -> None:
        self.load_token_rows(token, rows, pages_per_seq)
        self.stream.load_token(self, rows)

    def load_token_rows(
        self, token, rows: TokenRows, pages_per_seq: int
    ) -> None:
        """Loads the token's metadata row, and its request's table entries
        through the page of the last entry its used slots may name."""
        self.stream.load_token_rows(self, token, rows, pages_per_seq)

    def load_table(self, rows: TokenRows, offset, bound, pages_per_seq: int):
        """Loads the pieces of the table entries of the request at table
        offset that the table lacks, through the piece of the page of
        position bound, none for a bound below 0; entry i lands at i plus the
        row's table_skew."""
        skew = table_skew(offset)
        aligned_entries = pl.cdiv(pages_per_seq, TABLE_GRANULE) * TABLE_GRANULE
        piece_shift = min(MAX_TABLE_PIECE, aligned_entries).bit_length() - 1
        piece = 1 << piece_shift
        span = (skew + pages_per_seq + TABLE_GRANULE - 1) & -TABLE_GRANULE
        num_loaded = jnp.where(
            offset == rows.table_state[TABLE_OFFSET],
            rows.table_state[TABLE_PIECES],
            0,
        )
        last_entry = skew + lax.shift_right_logical(bound, self.page_shift)
        num_needed = jnp.where(
            bound >= 0, lax.shift_right_logical(last_entry, piece_shift) + 1, 0
        )

        def piece_copy(index):
            first = jnp.minimum(index * piece, span - piece)
            return pltpu.make_async_copy(
                self.refs.block_table_hbm.at[
                    pl.ds(offset - skew + first, piece)
                ],
                rows.table.at[pl.ds(first, piece)],
                rows.table_sem,
            )

        @pl.loop(num_loaded, num_needed)
        def _start(index):
            piece_copy(index).start()

        @pl.loop(num_loaded, num_needed)
        def _wait(index):
            piece_copy(index).wait()

        rows.table_state[TABLE_OFFSET] = offset
        rows.table_state[TABLE_PIECES] = jnp.maximum(num_loaded, num_needed)

    def meta_row(self, meta) -> jax.Array:
        return meta[pl.ds(0, self.num_lanes)]

    def gather(self, slot, *, is_start: bool) -> None:
        """Starts, or waits, the chunk's gathers into buffer slot."""
        refs = self.refs
        rows = plsc.Indices(refs.row_vmem.at[slot], ignored_value=IGNORED_ROW)
        rows_copy = pltpu.make_async_copy(
            refs.rows_cache_hbm.at[self.stream.primary_rows(rows, slot)],
            refs.rows_buffer.at[slot],
            refs.sems.at[SEM_ROWS, slot],
        )
        stream_sem = refs.sems.at[SEM_STREAM, slot]
        if is_start:
            self.stream.start_rows(self, rows_copy, rows, slot)
            self.stream.start(rows, slot, stream_sem)
        else:
            self.stream.wait_rows(self, rows_copy, rows, slot)
            self.stream.wait(rows, slot, stream_sem)

    def out_copies(self, chunk, slot):
        """The chunk's primary and second-stream write-backs from buffer
        slot."""
        refs = self.refs
        first_slot = chunk * self.chunk_slots
        sem = refs.sems.at[SEM_OUT, slot]
        return (
            pltpu.make_async_copy(
                refs.rows_buffer.at[slot],
                refs.rows_out_hbm.at[pl.ds(first_slot, self.chunk_slots)],
                sem,
            ),
            *self.stream.out_copies(self, first_slot, slot, sem),
        )

    def store_rows(self, slot, lane, position, is_used, page) -> None:
        """Write one vector of physical rows and the mask for skipped DMAs."""
        page_mask = (1 << self.page_shift) - 1
        row = lax.shift_left(page, self.page_shift) | (position & page_mask)
        cols = pl.ds(lane, self.num_lanes)
        self.refs.row_vmem[slot, cols] = jnp.where(is_used, row, IGNORED_ROW)
        self.refs.flag_vmem[slot, cols] = jnp.where(is_used, 0, UNUSED_FLAG)

    def compute_rows(self, slot, first_slot, index_at, meta, table):
        """Write physical rows and unused flags; return logical positions
        and validity for the second stream."""
        lanes = self.num_lanes
        meta_row = self.meta_row(meta)
        bound = jnp.full((lanes,), meta_row[META_POSITION])
        skew = table_skew(meta_row[META_TABLE_OFFSET])
        positions = []
        for lane in range(0, self.chunk_slots, lanes):
            index = index_at(lane)
            slot_number = (
                first_slot + lane + lax.broadcasted_iota(jnp.int32, (lanes,), 0)
            )
            is_used = (index >= 0) & (index <= bound) & (slot_number <= bound)
            position = jnp.where(is_used, index, 0)
            entry = lax.shift_right_logical(position, self.page_shift) + skew
            page = plsc.load_gather(table, [entry])
            self.store_rows(slot, lane, position, is_used, page)
            positions.append((lane, position, is_used))
        return positions

    def wait_out(self, slot) -> None:
        """Retire a slot's outstanding fixed-size writes."""
        for copy in self.out_copies(0, slot):
            copy.wait()

    def start_chunk(self, slot, first_slot, index_at, meta, table) -> None:
        """Starts the gather of the chunk from first_slot into buffer slot, if
        the chunk is active, once the slot's former write-backs land."""
        is_active = first_slot < self.meta_row(meta)[META_SLOTS]
        state = self.refs.state_smem

        pl.when(state[STATE_ACTIVE, slot] != 0)(
            functools.partial(self.wait_out, slot)
        )

        state[STATE_ACTIVE, slot] = is_active.astype(jnp.int32)

        @pl.when(is_active)
        def _gather():
            self.stream.prepare_indices(
                self, slot, first_slot, index_at, meta, table
            )
            self.gather(slot, is_start=True)

    def zero_unused_rows(self, slot) -> None:
        """Zeros in the slot's buffer rows of unused slots, which their
        gather skips, so that rows the slot never held are finite."""
        refs = self.refs
        lanes = self.num_lanes
        zeros = jnp.zeros((lanes,), jnp.int32)

        @plsc.parallel_loop(0, self.chunk_slots)
        def _row(row):
            is_unused = (
                plsc.load_gather(
                    refs.flag_vmem.at[slot],
                    [jnp.full((lanes,), row, jnp.int32)],
                )
                != 0
            )
            for buffer, num_words in (
                (refs.rows_buffer, ROW_WORDS),
                *self.stream.zeroed_buffers,
            ):
                for word in range(0, num_words, lanes):
                    plsc.store_compressed(
                        buffer.at[slot, row, pl.ds(word, lanes)],
                        zeros,
                        mask=is_unused,
                    )

    def finish(self, chunk, slot) -> None:
        """Writes back the chunk in buffer slot once its gathers land."""
        state = self.refs.state_smem
        lanes = self.num_lanes

        @pl.when(self.stream.fixed_slots or (state[STATE_ACTIVE, slot] != 0))
        def _write_back():
            self.gather(slot, is_start=False)

            # Variable streams need finite rows; zero once before first use.
            # Verify returns every slot, so zero each skipped row on reuse.
            def _clear_unused():
                unused = jnp.zeros((lanes,), jnp.int32)
                for lane in range(0, self.chunk_slots, lanes):
                    unused |= self.refs.flag_vmem[slot, pl.ds(lane, lanes)]
                pl.when(jnp.max(unused) != 0)(
                    functools.partial(self.zero_unused_rows, slot)
                )
                if not self.stream.fixed_slots:
                    state[STATE_FILLED, slot] = 1

            if self.stream.fixed_slots:
                _clear_unused()
            else:
                pl.when(state[STATE_FILLED, slot] == 0)(_clear_unused)
            self.stream.prepare(self, slot)
            for copy in self.out_copies(chunk, slot):
                copy.start()

    def reset(self) -> None:
        """Empty buffers."""
        for slot in range(self.num_buffers):
            self.refs.state_smem[STATE_ACTIVE, slot] = 0
            self.refs.state_smem[STATE_FILLED, slot] = 0
        self.stream.reset()

    def drain(self) -> None:
        """Waits the write-backs in flight: a kernel must not exit with DMAs
        in flight."""
        for slot in range(self.num_buffers):
            pl.when(self.refs.state_smem[STATE_ACTIVE, slot] != 0)(
                functools.partial(self.wait_out, slot)
            )


def gather_kernel(
    chunk_hbm: jax.Array | None,
    indices_hbm: jax.Array,
    token_meta_hbm: jax.Array,
    block_table_hbm: jax.Array,
    rows_cache_hbm: jax.Array,
    stream_cache_hbm: jax.Array,
    rows_out_hbm: jax.Array,
    *refs: jax.Array,
    stream,
    num_tokens: int,
    num_workers: int,
    chunks_per_token: int,
    page_shift: int,
    pages_per_seq: int,
    tiled_indices: bool,
    num_subcores: int,
    num_lanes: int,
) -> None:
    """Each worker gathers its run of chunks in a GatherRing, chunk c being
    chunk_slots top-k slots of the call's token c // chunks_per_token; the
    runs split the chunks of the call's tokens but the empty ones its chunk
    row names.

    The call's tokens are the metadata rows from the chunk row's first token
    on, and their index rows from its first index row on, flat rows or, with
    tiled_indices, tiles (tiled_index_slot). refs: the static stream's
    outputs, then the index buffers and their semaphores, TokenRows and the
    ring's scratch (gather_ring).
    """
    stream_outputs = refs[: stream.num_outputs]
    index_vmem, index_sems, *scratch = refs[stream.num_outputs :]
    num_token_rows = len(TokenRows._fields)
    token_rows = TokenRows(*scratch[:num_token_rows])
    meta_vmem, table_vmem = token_rows.meta, token_rows.table
    ring = gather_ring(
        (token_meta_hbm, block_table_hbm, rows_cache_hbm, rows_out_hbm),
        stream_cache_hbm,
        stream_outputs,
        scratch[num_token_rows:],
        stream=stream,
        page_shift=page_shift,
        num_lanes=num_lanes,
    )
    num_buffers, chunk_slots = ring.num_buffers, ring.chunk_slots
    core = lax.axis_index("core")
    subcore = lax.axis_index("subcore")
    fixed = ring.stream.fixed_slots
    assert fixed == (chunk_hbm is None)
    if fixed:
        # Verify has a live prefix and a padded suffix. Stripe consecutive
        # workers across cores so both get live chunks in a partial batch.
        worker = subcore * (num_workers // num_subcores) + core
        chunk_row = jnp.zeros((num_lanes,), jnp.int32)
    else:
        worker = core * num_subcores + subcore
        chunk_row = ring.load_chunk_row(chunk_hbm)
    num_chunks = (num_tokens - chunk_row[CHUNK_EMPTY_TOKENS]) * chunks_per_token
    chunks_per_worker = (num_chunks + num_workers - 1) // num_workers
    first_chunk = worker * chunks_per_worker
    num_local = jnp.clip(num_chunks - first_chunk, 0, chunks_per_worker)
    first_token = chunk_row[CHUNK_FIRST_TOKEN]
    first_index_slot = chunk_row[CHUNK_FIRST_INDEX_ROW] * (
        chunks_per_token * chunk_slots
    )
    # Note (david): a padding token's rows ignore its indices, which may lie
    # past the index array; its copy reads the array's last chunk instead.
    last_index_slot = indices_hbm.shape[0] - chunk_slots

    def index_slot(chunk):
        if not tiled_indices:
            return jnp.minimum(
                first_index_slot + chunk * chunk_slots, last_index_slot
            )
        token = chunk_row[CHUNK_FIRST_INDEX_ROW] + chunk // chunks_per_token
        slot = lax.rem(chunk, chunks_per_token) * chunk_slots
        return tiled_index_slot(token, slot, chunks_per_token * chunk_slots)

    def index_copy(local):
        """The copy of the indices of the worker's chunk local, which starts
        while the chunk before it starts."""
        slot = lax.rem(local, num_buffers)
        return pltpu.make_async_copy(
            indices_hbm.at[pl.ds(index_slot(first_chunk + local), chunk_slots)],
            index_vmem.at[slot],
            index_sems.at[slot],
        )

    def reads_indices(first_slot):
        """Whether the loaded token's chunk from first_slot reads its
        indices: a chunk past the token's slots gathers nothing."""
        return first_slot < ring.meta_row(meta_vmem)[META_SLOTS]

    def start(local):
        chunk = first_chunk + local
        slot = lax.rem(local, num_buffers)
        first_slot = lax.rem(chunk, chunks_per_token) * chunk_slots
        next_slot = lax.rem(chunk + 1, chunks_per_token) * chunk_slots
        has_next = local + 1 < num_local
        is_token_start = (local == 0) | (first_slot == 0)
        if fixed:
            # Verify consumes every chunk, including fully masked padding.
            pl.when(has_next)(index_copy(local + 1).start)
        else:
            pl.when(has_next & (next_slot == 0))(index_copy(local + 1).start)
        # Note (david): a worker's chunks are consecutive, so a token's rows
        # are loaded once, at its first chunk or the worker's first.
        pl.when(is_token_start)(
            functools.partial(
                ring.load_token,
                first_token + chunk // chunks_per_token,
                token_rows,
                pages_per_seq,
            )
        )

        def index_at(lane):
            return index_vmem[slot, pl.ds(lane, num_lanes)]

        if fixed:
            index_copy(local).wait()
            # Address scratch is independent of write-back. Since every
            # chunk writes, the local index tells us when a slot is reused.
            ring.stream.prepare_indices(
                ring, slot, first_slot, index_at, meta_vmem, table_vmem
            )
            pl.when(local >= num_buffers)(
                functools.partial(ring.wait_out, slot)
            )
            ring.gather(slot, is_start=True)
        else:
            pl.when(has_next & (next_slot != 0) & reads_indices(next_slot))(
                index_copy(local + 1).start
            )
            pl.when(is_token_start | reads_indices(first_slot))(
                index_copy(local).wait
            )
            ring.start_chunk(slot, first_slot, index_at, meta_vmem, table_vmem)

    # Note (david): every worker runs the stream's prologue, one without
    # chunks too: it may meet the other subcores at a barrier.
    token_rows.table_state[TABLE_OFFSET] = NO_REQUEST
    if fixed:
        ring.stream.prime_verify(ring, token_rows, index_copy(0), num_local)
    else:
        ring.stream.call_prologue(
            ring, token_rows, chunk_row, pages_per_seq, indices_hbm, first_chunk
        )

    @pl.when(num_local > 0)
    def _work():
        if not fixed:
            ring.reset()
            index_copy(0).start()

        @pl.loop(0, num_local + GATHER_LEAD)
        def _step(step):
            pl.when(step < num_local)(functools.partial(start, step))

            @pl.when(step >= GATHER_LEAD)
            def _finish():
                done = step - GATHER_LEAD
                ring.finish(first_chunk + done, lax.rem(done, num_buffers))

        if fixed:
            for slot in range(num_buffers):
                pl.when(slot < num_local)(
                    functools.partial(ring.wait_out, slot)
                )
        else:
            ring.drain()
