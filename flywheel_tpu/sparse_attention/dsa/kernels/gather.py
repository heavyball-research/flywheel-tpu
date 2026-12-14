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

"""SparseCore gather of each token's top-k latent rows from the split DSA
cache into dense buffers the TensorCore attention reads, from given
indices, or in one call with the top-k that selects them."""

import functools
from typing import NamedTuple

import jax
import jax.numpy as jnp
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu, tpu_sc as plsc

from flywheel_tpu.sparse_attention.common.gather import (
    BYTE_BITS,
    CHUNK_EMPTY_TOKENS,
    CHUNK_FIRST_INDEX_ROW,
    CHUNK_FIRST_TOKEN,
    CHUNK_SLOTS,
    CHUNK_WORDS,
    GATHER_LEAD,
    HALF_BITS,
    IGNORED_ROW,
    MAX_BUFFERS,
    META_POSITION,
    META_SLOTS,
    META_TABLE_OFFSET,
    META_WORDS,
    MIN_BUFFERS,
    MIN_CHUNK_SLOTS,
    NO_REQUEST,
    RING_WORDS_PER_SLOT,
    ROW_WORDS,
    SEM_OUT,
    SEM_ROWS,
    SEM_STREAM,
    TABLE_GRANULE,
    UNUSED_INDEX,
    WORD_BITS,
    GatherRing,
    SecondStream,
    SparseCorePlan,
    TokenRows,
    gather_compiler_params,
    gather_layout,
    gather_pallas,
    gather_plan,
    gather_ring,
    gathered_types,
    ring_scratch_types,
    sparse_core_barrier,
    sparse_core_mesh,
    table_skew,
    table_words,
    tiled_index_slot,
)
from flywheel_tpu.topk.kernels.sparse_core_topk import (
    SCRATCH_NAMES as TOPK_SCRATCH_NAMES,
    TopkGeometry,
    scratch_types as topk_scratch_types,
    scratch_vmem_words,
    sparse_core_vmem_words,
    topk_worker,
    worker_major_rows,
)

# A token's 512 fp8 nope dims, 4 a 32-bit word: byte b of word w is dim
# 128 b + w.
NOPE_WORDS = ROW_WORDS
# Its 64 fp8 rope dims, banded the same way: byte b of word w is dim 16 b + w.
ROPE_WORDS = 16
ROPE_TOKENS_PER_ROW = NOPE_WORDS // ROPE_WORDS
# Note (david): the gathered rope packs 4 tokens a word (byte t of word d is
# token 4 q + t's dim d), the tile the TensorCore bitcasts to fp8 (N, 128).
QUAD_TOKENS = 4
# Words of a quad's rope, half of a gathered rope row.
ROPE_HALF_WORDS = QUAD_TOKENS * ROPE_WORDS
# Note (david): a block's rope rows hold its first half's quads in their low
# words and its second half's in their high ones: fp8 row i holds slot i's
# rope, then slot ROPE_HALF_SLOTS + i's.
ROPE_HALF_SLOTS = CHUNK_SLOTS
ROPE_BLOCK_SLOTS = 2 * ROPE_HALF_SLOTS
ROPE_ROW_SLOTS = 2 * QUAD_TOKENS
# Note (david): the gathered flag rows hold a word a slot, FLAG_ROW_SLOTS
# slots a row, UNUSED_FLAG for an unused slot and 0 for a used one.
FLAG_ROW_SLOTS = 128
# Words of the DSA outputs per slot: its nope row and its shares of the rope
# and flag rows.
GATHERED_WORDS_PER_SLOT = (
    NOPE_WORDS + NOPE_WORDS // ROPE_ROW_SLOTS + NOPE_WORDS // FLAG_ROW_SLOTS
)
# Note (david): the top-k takes this shift of a subcore's VMEM in the fused
# call; the gather takes the rest.
FUSED_TOPK_SHIFT = 1
# Note (david): the fused call prefetches a worker's next token's metadata at
# the token's first chunk and its table row part of the way through, so no
# token start waits on HBM.
NUM_PREFETCH_BUFFERS = 2
TABLE_PREFETCH_SHARE = 2
SEM_PREFETCH_META = 0
SEM_PREFETCH_TABLE = 1
NUM_PREFETCH_SEMS = 2
LOW_HALF = 0x0000FFFF
LOW_BYTES = 0x00FF00FF

__all__ = [
    "BYTE_BITS",
    "CHUNK_EMPTY_TOKENS",
    "CHUNK_FIRST_INDEX_ROW",
    "CHUNK_FIRST_TOKEN",
    "CHUNK_SLOTS",
    "CHUNK_WORDS",
    "FLAG_ROW_SLOTS",
    "GATHERED_WORDS_PER_SLOT",
    "HALF_BITS",
    "IGNORED_ROW",
    "MAX_BUFFERS",
    "META_POSITION",
    "META_SLOTS",
    "META_TABLE_OFFSET",
    "META_WORDS",
    "MIN_BUFFERS",
    "MIN_CHUNK_SLOTS",
    "NO_REQUEST",
    "NOPE_WORDS",
    "QUAD_TOKENS",
    "RING_WORDS_PER_SLOT",
    "ROPE_BLOCK_SLOTS",
    "ROPE_HALF_SLOTS",
    "ROPE_HALF_WORDS",
    "ROPE_ROW_SLOTS",
    "ROPE_TOKENS_PER_ROW",
    "ROPE_WORDS",
    "SEM_OUT",
    "SEM_ROWS",
    "SEM_STREAM",
    "TABLE_GRANULE",
    "UNUSED_INDEX",
    "WORD_BITS",
    "GatherRing",
    "RopeRows",
    "RopeStream",
    "SecondStream",
    "SparseCorePlan",
    "TokenRows",
    "dsa_gather_pallas",
    "dsa_topk_gather_pallas",
    "fused_topk_vmem_words",
    "gather_compiler_params",
    "gather_layout",
    "gather_pallas",
    "gather_plan",
    "gather_slots",
    "sparse_core_barrier",
    "sparse_core_mesh",
    "table_skew",
    "table_words",
    "tiled_index_slot",
    "transpose_quad",
]


def _delta_swap(x, y, shift, mask):
    swapped = (lax.shift_right_logical(x, shift) ^ y) & mask
    return x ^ lax.shift_left(swapped, shift), y ^ swapped


def transpose_quad(rows):
    """Four tokens' banded rope words -> four bands of 4-token words: out[b]
    word w byte t is token t's byte b of word w."""
    d0, d1, d2, d3 = rows
    d0, d2 = _delta_swap(d0, d2, HALF_BITS, LOW_HALF)
    d1, d3 = _delta_swap(d1, d3, HALF_BITS, LOW_HALF)
    d0, d1 = _delta_swap(d0, d1, BYTE_BITS, LOW_BYTES)
    d2, d3 = _delta_swap(d2, d3, BYTE_BITS, LOW_BYTES)
    return d0, d1, d2, d3


def gather_slots(top_k: int) -> int:
    """Slots a token of a top_k selection takes in the gather and the
    attention: top_k up to whole rope blocks, the slots past it unused."""
    return pl.cdiv(top_k, ROPE_BLOCK_SLOTS) * ROPE_BLOCK_SLOTS


class RopeStream(NamedTuple):
    """The DSA ring's second stream, static: each slot's rope row, read
    through the row of its nope row, and the slots' unused flags. A ring
    that writes cache rows writes the rope rows as the cache holds them,
    else as quads (transpose_quad), two a row (see ROPE_ROW_SLOTS)."""

    writes_cache_rows: bool

    # VMEM words a slot: its rope row and its share of the rope stage; and
    # none outside the chunk buffers.
    words_per_slot = ROPE_WORDS + ROPE_HALF_WORDS // QUAD_TOKENS
    fixed_words = 0
    num_outputs = 2

    def out_types(self, num_slots: int) -> tuple[jax.ShapeDtypeStruct, ...]:
        """num_slots slots' rope rows and flag rows."""
        if self.writes_cache_rows:
            rope_shape = (num_slots, ROPE_WORDS)
        else:
            rope_shape = (num_slots // ROPE_ROW_SLOTS, NOPE_WORDS)
        return (
            jax.ShapeDtypeStruct(rope_shape, jnp.int32),
            jax.ShapeDtypeStruct(
                (num_slots // FLAG_ROW_SLOTS, NOPE_WORDS), jnp.int32
            ),
        )

    def scratch_types(self, num_buffers: int, chunk_slots: int) -> tuple:
        """The rope buffers and the rope stage."""
        return (
            pltpu.VMEM((num_buffers, chunk_slots, ROPE_WORDS), jnp.int32),
            pltpu.VMEM(
                (num_buffers, chunk_slots // QUAD_TOKENS, ROPE_HALF_WORDS),
                jnp.int32,
            ),
        )

    def bind(self, cache_hbm, outputs, scratch) -> "RopeRows":
        return RopeRows(
            cache_hbm,
            *outputs,
            *scratch,
            writes_cache_rows=self.writes_cache_rows,
        )


class RopeRows(SecondStream):
    """RopeStream on its rope cache, its outputs and its scratch."""

    def __init__(
        self,
        cache_hbm: jax.Array,
        rope_out_hbm: jax.Array,
        flag_out_hbm: jax.Array,
        buffer: jax.Array,
        stage: jax.Array,
        *,
        writes_cache_rows: bool,
    ):
        self.cache_hbm = cache_hbm
        self.rope_out_hbm = rope_out_hbm
        self.flag_out_hbm = flag_out_hbm
        self.buffer = buffer
        self.stage = stage
        self.writes_cache_rows = writes_cache_rows
        self.zeroed_buffers = ((buffer, ROPE_WORDS),)

    def gather_copy(self, rows, slot, sem):
        return pltpu.make_async_copy(
            self.cache_hbm.at[rows], self.buffer.at[slot], sem
        )

    def prepare(self, ring: GatherRing, slot) -> None:
        """The chunk's rope as 4-token words in the stage, a quad a row,
        unless the ring writes cache rows."""
        if self.writes_cache_rows:
            return
        lanes = ring.num_lanes

        @plsc.parallel_loop(0, self.stage.shape[1])
        def _quad(quad):
            for lane in range(0, ROPE_WORDS, lanes):
                bands = transpose_quad([
                    self.buffer[
                        slot, quad * QUAD_TOKENS + token, pl.ds(lane, lanes)
                    ]
                    for token in range(QUAD_TOKENS)
                ])
                for band, words in enumerate(bands):
                    self.stage[
                        slot, quad, pl.ds(band * ROPE_WORDS + lane, lanes)
                    ] = words

    def out_copies(self, ring: GatherRing, first_slot, slot, sem):
        """The chunk's rope and flag write-backs."""
        return (
            self.rope_out_copy(ring.chunk_slots, first_slot, slot, sem),
            pltpu.make_async_copy(
                ring.refs.flag_vmem.at[slot],
                self.flag_out_hbm.at[
                    first_slot // FLAG_ROW_SLOTS,
                    pl.ds(first_slot % FLAG_ROW_SLOTS, ring.chunk_slots),
                ],
                sem,
            ),
        )

    def rope_out_copy(self, chunk_slots, first_slot, slot, sem):
        """The rope write-back of the chunk from first_slot: its cache rows,
        or its quads, which fill half of a rope block's rope rows."""
        if self.writes_cache_rows:
            return pltpu.make_async_copy(
                self.buffer.at[slot],
                self.rope_out_hbm.at[pl.ds(first_slot, chunk_slots)],
                sem,
            )
        block, within = (
            first_slot // ROPE_BLOCK_SLOTS,
            first_slot % ROPE_BLOCK_SLOTS,
        )
        rope_row = (
            block * (ROPE_BLOCK_SLOTS // ROPE_ROW_SLOTS)
            + within % ROPE_HALF_SLOTS // QUAD_TOKENS
        )
        rope_word = within // ROPE_HALF_SLOTS * ROPE_HALF_WORDS
        return pltpu.make_async_copy(
            self.stage.at[slot],
            self.rope_out_hbm.at[
                pl.ds(rope_row, self.stage.shape[1]),
                pl.ds(rope_word, ROPE_HALF_WORDS),
            ],
            sem,
        )


# The second stream of the top-k and gather call.
SELECT_GATHER_STREAM = RopeStream(writes_cache_rows=False)


def dsa_gather_pallas(
    chunk_row: jax.Array,
    indices: jax.Array,
    token_meta: jax.Array,
    block_table: jax.Array,
    nope_cache: jax.Array,
    rope_cache: jax.Array,
    *,
    num_tokens: int,
    top_k: int,
    page_size: int,
    pages_per_seq: int,
    writes_cache_rows: bool,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """The gather's SparseCore call on checked operands, for num_tokens
    consecutive tokens of a call.

    Args:
      chunk_row: (CHUNK_WORDS,) int32, lane CHUNK_FIRST_INDEX_ROW the index
        row of the first token, lane CHUNK_FIRST_TOKEN its metadata row and
        lane CHUNK_EMPTY_TOKENS the last tokens, which gather nothing; traced,
        so every chunk of one size shares one kernel.
      indices: (R * top_k,) int32 flat rows of top_k logical positions, a
        real token's row inside them; read in place.
      token_meta: (T, META_WORDS) int32 rows of token_metadata.
      block_table: (B * pages_per_seq,) int32 flat block table.
      nope_cache: (num_rows, NOPE_WORDS) int32 token rows.
      rope_cache: (num_rows, ROPE_WORDS) int32 token rows.
      num_tokens: the tokens gathered.
      top_k: slots a token, a multiple of ROPE_BLOCK_SLOTS.
      page_size: tokens a page, a power of two.
      pages_per_seq: block-table entries a request.
      writes_cache_rows: write the rope rows as the cache holds them, so
        that each token's slots form a cache of their own.

    Returns:
      (nope_rows, rope_rows, flag_rows): (num_tokens * top_k, NOPE_WORDS)
      int32 gathered rows; (num_tokens * top_k, ROPE_WORDS) int32 rope rows
      with writes_cache_rows, else (num_tokens * top_k / ROPE_ROW_SLOTS,
      NOPE_WORDS) int32, the slots' quads as 4-token words, two quads a row
      (see ROPE_ROW_SLOTS); and (num_tokens * top_k / FLAG_ROW_SLOTS,
      NOPE_WORDS) int32 unused-slot flags. Only the rows of each token's
      first META_SLOTS slots are written, an unused slot's finite.
    """
    return gather_pallas(
        chunk_row,
        indices,
        token_meta,
        block_table,
        nope_cache,
        rope_cache,
        num_tokens=num_tokens,
        top_k=top_k,
        page_size=page_size,
        pages_per_seq=pages_per_seq,
        stream=RopeStream(writes_cache_rows),
        tiled_indices=False,
        name="dsa_gather_cache_rows" if writes_cache_rows else "dsa_gather",
    )


def fused_topk_vmem_words() -> int:
    """The top-k's share of a subcore's VMEM in the top-k and gather
    call."""
    return sparse_core_vmem_words() >> FUSED_TOPK_SHIFT


class WorkerRows(NamedTuple):
    """A worker's part of the top-k and gather call: its local rows, each
    row's slot chunks [first_chunk, first_chunk + chunks_per_row), and
    whether it selects each row as the ring reaches it."""

    num_rows: jax.Array
    first_chunk: int | jax.Array
    chunks_per_row: int | jax.Array
    selects_in_ring: bool


def worker_rows(topk, chunks_per_token: int) -> WorkerRows:
    """Row mode: the worker's top-k rows whole, each selected as the ring
    reaches it. Split mode: the top-k selects first, then every member of a
    row's group holds the row's selection and gathers its share of the
    row's chunks."""
    if not topk.geometry.is_split:
        return WorkerRows(topk.num_local_rows, 0, chunks_per_token, True)
    topk.run()
    topk.share_selection()
    per_part = pl.cdiv(chunks_per_token, topk.num_parts)
    first_chunk = jnp.minimum(topk.part * per_part, chunks_per_token)
    end = jnp.minimum(first_chunk + per_part, chunks_per_token)
    is_member = topk.column < topk.geometry.num_rows
    return WorkerRows(
        is_member.astype(jnp.int32), first_chunk, end - first_chunk, False
    )


class TokenBuffers(NamedTuple):
    """The top-k and gather call's metadata rows and table rows, of a token
    and the next one, and their prefetch semaphores."""

    meta: jax.Array
    table: jax.Array
    sems: jax.Array


class _SelectGatherRing:
    """A worker's ring over its rows' slot chunks, row-major, whose start of
    a row's first chunk selects the row in row mode: while the ring's last
    chunks of the row before still gather. Each row's metadata and table
    rows are fetched during the row before."""

    def __init__(
        self,
        ring: GatherRing,
        topk,
        rows: WorkerRows,
        tokens: TokenBuffers,
        first_token: jax.Array,
        *,
        chunks_per_token: int,
    ):
        self.ring = ring
        self.topk = topk
        self.rows = rows
        self.tokens = tokens
        self.first_token = first_token
        self.chunks_per_token = chunks_per_token
        self.num_chunks = rows.num_rows * rows.chunks_per_row

    def place(self, step):
        """(local row, row, slot chunk, chunk within the row) of the
        worker's chunk step."""
        rows = self.rows
        local_row = step // rows.chunks_per_row
        within = step - local_row * rows.chunks_per_row
        return (
            local_row,
            self.topk.row_of(local_row),
            rows.first_chunk + within,
            within,
        )

    def token_rows(self, local_row):
        """(metadata row, table row) buffers of local row local_row."""
        buffer = lax.rem(local_row, NUM_PREFETCH_BUFFERS)
        return self.tokens.meta.at[buffer], self.tokens.table.at[buffer]

    def meta_copy(self, local_row):
        token = self.first_token + self.topk.row_of(local_row)
        meta, _ = self.token_rows(local_row)
        sem = self.tokens.sems.at[SEM_PREFETCH_META]
        return self.ring.meta_copy(token, meta, sem)

    def table_copy(self, local_row):
        meta, table = self.token_rows(local_row)
        sem = self.tokens.sems.at[SEM_PREFETCH_TABLE]
        return self.ring.table_copy(meta, table, sem)

    def start(self, step, stream):
        """Starts chunk step's gather; returns the top-k's stream state."""
        ring, topk = self.ring, self.topk
        local_row, _, chunk, within = self.place(step)
        has_next = local_row + 1 < self.rows.num_rows

        def begin_row(stream):
            if self.rows.selects_in_ring:
                stream = topk.select_row(local_row, stream)
            pl.when(local_row > 0)(lambda: self.table_copy(local_row).wait())
            pl.when(has_next)(lambda: self.meta_copy(local_row + 1).start())
            return stream

        stream = lax.cond(within == 0, begin_row, lambda s: s, stream)

        @pl.when(has_next & (within == self.prefetch_chunk()))
        def _prefetch_table():
            self.meta_copy(local_row + 1).wait()
            self.table_copy(local_row + 1).start()

        first_slot = chunk * ring.chunk_slots
        ring.start_chunk(
            lax.rem(step, ring.num_buffers),
            first_slot,
            self.index_reader(first_slot),
            *self.token_rows(local_row),
        )
        return stream

    def index_reader(self, first_slot):
        """index_at of the chunk from first_slot: the row's selection in the
        top-k's stage, or UNUSED_INDEX in the slots past it. A chunk lies
        wholly inside the selection or past it; one past it reads the
        selection's last chunk, within the stage, and drops it."""
        ring, topk = self.ring, self.topk
        lanes = ring.num_lanes
        num_selected = topk.geometry.k
        if num_selected == self.chunks_per_token * ring.chunk_slots:
            return lambda lane: topk.out_stage[pl.ds(first_slot + lane, lanes)]
        is_selected = jnp.full((lanes,), first_slot) < num_selected
        stage_slot = jnp.minimum(first_slot, num_selected - ring.chunk_slots)
        return lambda lane: jnp.where(
            is_selected,
            topk.out_stage[pl.ds(stage_slot + lane, lanes)],
            UNUSED_INDEX,
        )

    def prefetch_chunk(self):
        """The chunk within a row that starts the next row's table copy."""
        return self.rows.chunks_per_row // TABLE_PREFETCH_SHARE

    def step(self, step, stream):
        """Starts chunk step and finishes chunk step - GATHER_LEAD: one loop
        body, so the top-k's code exists once."""
        stream = lax.cond(
            step < self.num_chunks,
            functools.partial(self.start, step),
            lambda s: s,
            stream,
        )
        done = step - GATHER_LEAD

        @pl.when(done >= 0)
        def _finish():
            _, row, chunk, _ = self.place(done)
            slot = lax.rem(done, self.ring.num_buffers)
            self.ring.finish(row * self.chunks_per_token + chunk, slot)

        return stream

    def run(self) -> None:
        @pl.when(self.num_chunks > 0)
        def _work():
            self.ring.reset()
            # Note (david): a table copy reads its metadata row's table
            # offset, so it is made once that row has landed.
            for make_copy in (self.meta_copy, self.table_copy):
                copy = make_copy(0)
                copy.start()
                copy.wait()
            num_steps = self.num_chunks + GATHER_LEAD
            lax.fori_loop(0, num_steps, self.step, self.topk.empty_stream())
            self.ring.drain()

        if self.rows.selects_in_ring:
            self.topk.finish_rows()


def dsa_topk_gather_kernel(
    chunk_hbm: jax.Array,
    token_meta_hbm: jax.Array,
    block_table_hbm: jax.Array,
    nope_cache_hbm: jax.Array,
    rope_cache_hbm: jax.Array,
    row_lengths_hbm: jax.Array,
    scores_hbm: jax.Array,
    nope_out_hbm: jax.Array,
    rope_out_hbm: jax.Array,
    flag_out_hbm: jax.Array,
    indices_hbm: jax.Array,
    *scratch: jax.Array,
    topk_geometry: TopkGeometry,
    chunks_per_token: int,
    page_shift: int,
    num_lanes: int,
) -> None:
    """The top-k of the call's score rows, and the gather of each token's
    selected rows straight from the top-k's output in the worker's VMEM, in
    a _SelectGatherRing. The top-k writes each row's positions to
    indices_hbm as well. scratch: select_gather_scratch_types, then the
    top-k's."""
    num_tokens_scratch = len(TokenBuffers._fields)
    num_ring_scratch = len(scratch) - len(TOPK_SCRATCH_NAMES)
    ring = gather_ring(
        (token_meta_hbm, block_table_hbm, nope_cache_hbm, nope_out_hbm),
        rope_cache_hbm,
        (rope_out_hbm, flag_out_hbm),
        scratch[num_tokens_scratch:num_ring_scratch],
        stream=SELECT_GATHER_STREAM,
        page_shift=page_shift,
        num_lanes=num_lanes,
    )
    topk = topk_worker(
        row_lengths_hbm,
        scores_hbm,
        indices_hbm,
        *scratch[num_ring_scratch:],
        geometry=topk_geometry,
    )
    first_token = ring.load_chunk_row(chunk_hbm)[CHUNK_FIRST_TOKEN]
    _SelectGatherRing(
        ring,
        topk,
        worker_rows(topk, chunks_per_token),
        TokenBuffers(*scratch[:num_tokens_scratch]),
        first_token,
        chunks_per_token=chunks_per_token,
    ).run()


def select_gather_scratch_types(
    num_buffers: int, chunk_slots: int, pages_per_seq: int
) -> tuple:
    """dsa_topk_gather_kernel's scratch before the top-k's: TokenBuffers,
    then a GatherRing's (gather_ring)."""
    return (
        pltpu.VMEM((NUM_PREFETCH_BUFFERS, META_WORDS), jnp.int32),
        pltpu.VMEM((NUM_PREFETCH_BUFFERS, pages_per_seq), jnp.int32),
        pltpu.SemaphoreType.DMA((NUM_PREFETCH_SEMS,)),
        *ring_scratch_types(num_buffers, chunk_slots),
        *SELECT_GATHER_STREAM.scratch_types(num_buffers, chunk_slots),
    )


def dsa_topk_gather_pallas(
    chunk_row: jax.Array,
    token_meta: jax.Array,
    block_table: jax.Array,
    nope_cache: jax.Array,
    rope_cache: jax.Array,
    row_lengths: jax.Array,
    scores: jax.Array,
    *,
    num_tokens: int,
    top_k: int,
    page_size: int,
    pages_per_seq: int,
    geometry: TopkGeometry,
) -> tuple[jax.Array, ...]:
    """top_k's top-k of num_tokens consecutive tokens' scores and the
    gather of each token's selected rows, as dsa_gather_pallas gathers
    them, in one SparseCore call: the worker that selects a token gathers
    its rows from the selection in its VMEM. geometry is the top-k's of
    the scores and row_lengths within fused_topk_vmem_words; the gather
    takes the rest of a subcore's VMEM.

    Args:
      chunk_row: as dsa_gather_pallas takes it; only its first token is
        read.
      token_meta, block_table, nope_cache, rope_cache, page_size,
        pages_per_seq: as dsa_gather_pallas takes them.
      row_lengths: (num_tokens,) int32 valid scores of each row.
      scores: the tokens' flat scores, as top_k takes them.
      num_tokens: the tokens selected and gathered, geometry.num_rows.
      top_k: slots a token, gather_slots(geometry.k); the slots past the
        geometry.k selected are unused.

    Returns:
      (nope_rows, rope_rows, flag_rows, indices): dsa_gather_pallas's
      outputs, and the top-k's (num_tokens, geometry.k) int32 logical
      positions.
    """
    if (geometry.num_rows, gather_slots(geometry.k)) != (num_tokens, top_k):
        raise ValueError(
            f"The top-k geometry selects {geometry.k} of {geometry.num_rows}"
            f" rows; the gather takes {top_k} slots of {num_tokens}."
        )
    sparse_core = pltpu.get_tpu_info().sparse_core
    topk_scratch = topk_scratch_types(geometry)
    # Note (david): gather_layout counts one token's rows and an index word
    # a slot; the prefetch buffers hold the other tokens' rows.
    prefetch_words = (NUM_PREFETCH_BUFFERS - 1) * (META_WORDS + pages_per_seq)
    chunk_slots, num_buffers = gather_layout(
        num_tokens,
        top_k,
        pages_per_seq,
        sparse_core_vmem_words()
        - scratch_vmem_words(topk_scratch, geometry.num_subcores)
        - prefetch_words,
        SELECT_GATHER_STREAM.words_per_slot,
    )
    body = functools.partial(
        dsa_topk_gather_kernel,
        topk_geometry=geometry,
        chunks_per_token=top_k // chunk_slots,
        page_shift=page_size.bit_length() - 1,
        num_lanes=sparse_core.num_lanes,
    )
    kernel = pl.kernel(
        body,
        out_type=(
            *gathered_types(num_tokens, top_k, SELECT_GATHER_STREAM),
            jax.ShapeDtypeStruct((num_tokens, geometry.k), jnp.int32),
        ),
        mesh=sparse_core_mesh(),
        scratch_types=(
            *select_gather_scratch_types(
                num_buffers, chunk_slots, pages_per_seq
            ),
            *topk_scratch,
        ),
        compiler_params=gather_compiler_params(),
        name="dsa_topk_gather",
    )
    return kernel(
        chunk_row,
        token_meta,
        block_table,
        nope_cache,
        rope_cache,
        worker_major_rows(row_lengths, geometry),
        scores,
    )
