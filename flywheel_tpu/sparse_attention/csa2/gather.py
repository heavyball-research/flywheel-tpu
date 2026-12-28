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

"""SparseCore gather of CSA2's selected records: each token's record words
and scales, from the paged record cache into dense buffers the TensorCore
attention reads, a chunk of consecutive tokens a call.

Slot i of token t is used iff i < min(top_k, record_lens[t]) and
0 <= topk_indices[t, i] < record_lens[t]. A used slot gets its record's
words and scale. An unused slot, and every slot of a padding row, reads
nothing and gets scale 0 and finite words.

The gather is the ring of common/gather.py with the scales as its
second stream: read through each record's row, or, for a request whose
tokens read its few records many times, from a scale copy, a copy of the
request's scales in the worker's VMEM. The scale copy reads the scale pages
of all the records a token sees, which its request has written.

A gather call's plan names the requests whose records its tokens read many
times; each SparseCore copies their record words into its shared memory
before the ring, and their tokens read the words from there.
For a single large prefill chunk, the subcores instead share a sample of
selected physical rows. Hits and misses go directly to their original slots.
"""

import functools
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu, tpu_sc as plsc

from flywheel_tpu.core.tpu import NUM_LANES, NUM_SUBLANES
from flywheel_tpu.sparse_attention.common.gather import (
    CHUNK_FIRST_INDEX_ROW,
    CHUNK_FIRST_TOKEN,
    CHUNK_SLOTS,
    CHUNK_WORDS,
    IGNORED_ROW,
    MAX_BUFFERS,
    META_POSITION,
    META_SLOTS,
    META_TABLE_OFFSET,
    META_WORDS,
    NO_REQUEST,
    RING_WORDS_PER_SLOT,
    ROW_WORDS,
    SEM_ROWS,
    TABLE_GRANULE,
    TABLE_OFFSET,
    UNUSED_INDEX,
    SecondStream,
    TokenRows,
    gather_pallas,
    table_skew,
    table_words,
    tiled_index_slot,
)
from flywheel_tpu.sparse_attention.common.utils import (
    lane_rows,
    slot_indices,
    token_positions,
    token_values,
)
from flywheel_tpu.sparse_attention.csa2.kernels.schedule import RECORD_SLOTS
from flywheel_tpu.topk.kernels.sparse_core_topk import sparse_core_vmem_words

# A record's 512 fp8 dims, 4 a 32-bit word: byte b of word w is dim 128 b + w.
RECORD_WORDS = ROW_WORDS
RECORD_DTYPE = jnp.dtype(jnp.int32)
SCALE_DTYPE = jnp.dtype(jnp.float32)
# Note (david): a request's scales sit in few HBM lines, and the workers'
# reads of one line queue when many of its tokens read them at once. So a
# worker reads a token's scales from its own VMEM copy of the request's
# scales, made once per (worker, request), when the request has at most
# the scale copy's capacity and the call's tokens of the request read at
# least MIN_SCALE_COPY_READS slots per record.
SCALE_COPY_RECORDS = 16384
PREFILL_SCALE_RECORDS = 32768
# Each subcore contributes one chunk. A directory entry packs a physical
# row tag above the bucket bits and a shared row number below them.
SAMPLE_BUCKETS = 8192
SAMPLE_MASK = SAMPLE_BUCKETS - 1
SCALE_WORDS_PER_SLOT = 1
MIN_SCALE_COPY_READS = 4
# Note (david): a scale page copy starts at word page * page_records, and a
# SparseCore copy starts on a TABLE_GRANULE-word granule of HBM.
MIN_PAGE_RECORDS = TABLE_GRANULE
# Lane of a token's metadata row: 1 if it reads the scale copy, else 0.
META_READS_SCALE_COPY = 3
# Note (david): HBM reads of one record row that many subcores have in flight
# queue, and slow every read behind them. So each SparseCore copies the
# record words of a gather call's planned requests into its shared memory
# once, and their tokens read them from there. A request of the call is
# planned when its tokens may read at least MIN_SHARED_READS slots per record
# it holds (each token min(num_slots, records)), enough reads to pay for the
# shared copy. A request's tokens read at most as many slots per record as
# they are, so a call of fewer than MIN_SHARED_READS tokens a request
# (decode, verify) takes no shared copy.
MIN_SHARED_READS = 8
# Note (david): the shared copy takes the shared memory that the subcores'
# gather scratch leaves with a ring of SHARED_RING_BUFFERS buffers of
# SHARED_RING_SLOTS slots, which gather_layout then fits.
SHARED_RING_BUFFERS = MAX_BUFFERS
SHARED_RING_SLOTS = CHUNK_SLOTS
# Note (david): a call's plan is a metadata row past the tokens' rows,
# PLAN_ENTRY_WORDS lanes an entry: a planned request's table offset
# (NO_REQUEST in an empty entry) and the records the shared copy holds of
# it. A call plans at most MAX_SHARED_REQUESTS; a later candidate of it reads
# its words through the cache.
PLAN_ENTRY_WORDS = 2
PLAN_OFFSET = 0
PLAN_RECORDS = 1
MAX_SHARED_REQUESTS = META_WORDS // PLAN_ENTRY_WORDS
# The plan state's third row: each entry's first row in the shared copy.
PLAN_BASE = 2
PLAN_STATE_ROWS = 3
# Lane of the chunk row: the metadata row of the call's plan.
CHUNK_PLAN_ROW = 3
# Lanes of the scale copy's state: the table offset of the request whose
# scales the scale copy holds (NO_REQUEST before the first), its pages
# copied, whether the loaded token reads the scale copy, and the shared
# copy's row of its request's
# first record if it reads the shared words, else NO_SHARED_BASE.
SCALE_COPY_STATE_WORDS = 4
SCALE_COPY_OFFSET = 0
SCALE_COPY_PAGES = 1
TOKEN_READS_SCALE_COPY = 2
TOKEN_SHARED_BASE = 3
NO_SHARED_BASE = -1


class Csa2Selection(NamedTuple):
    """A call's record selection."""

    record_cache: jax.Array  # (num_pages, page_records, RECORD_WORDS) int32
    record_scales: jax.Array  # (num_pages * page_records,) f32
    # (B * pages_per_seq,) int32, request r's row at [r * pages_per_seq, ...)
    block_table: jax.Array
    topk_indices: jax.Array  # (T, top_k) int32, top_k up to RECORD_SLOTS
    record_lens: jax.Array  # (T,) int32


def shared_copy_records(pages_per_seq: int) -> int:
    """Records the shared copy has room for: the shared memory of a
    SparseCore, its subcores' VMEM, that their gather scratch leaves with the
    shared ring (SHARED_RING_BUFFERS of SHARED_RING_SLOTS) and the scale
    copy."""
    num_subcores = pltpu.get_tpu_info().sparse_core.num_subcores
    slot_words = RING_WORDS_PER_SLOT + SCALE_WORDS_PER_SLOT
    scratch_words = (
        CHUNK_WORDS
        + META_WORDS
        + table_words(pages_per_seq)
        + SHARED_RING_BUFFERS * SHARED_RING_SLOTS * slot_words
        + SCALE_COPY_RECORDS
    )
    free_words = sparse_core_vmem_words() - scratch_words
    return free_words * num_subcores // RECORD_WORDS


def shared_records(pages_per_seq: int, page_records: int) -> int:
    """The most records a call's plan shares: shared_copy_records in whole
    pages."""
    return shared_copy_records(pages_per_seq) // page_records * page_records


class ScaleStream(NamedTuple):
    """The CSA2 ring's second stream, static: each slot's record scale, 0 in
    an unused slot. A token whose metadata row says so reads its scales from
    the worker's scale copy of its request's scales; any other reads each
    through its record's row. Shared memory holds either whole pages of
    planned requests or a sample of selected rows."""

    shared_copy_rows: int
    sampled: bool = False

    num_outputs = 1

    @property
    def scale_records(self) -> int:
        return PREFILL_SCALE_RECORDS if self.sampled else SCALE_COPY_RECORDS

    @property
    def words_per_slot(self) -> int:
        # Sampled reads have separate HBM and shared indices. The original
        # physical row remains intact for the scale stream.
        return SCALE_WORDS_PER_SLOT + (2 if self.sampled else 0)

    @property
    def fixed_words(self) -> int:
        """VMEM words of a subcore outside the ring: the scale copy and its
        share of the shared copy."""
        num_subcores = pltpu.get_tpu_info().sparse_core.num_subcores
        shared_words = self.shared_copy_rows * RECORD_WORDS
        if self.sampled:
            # One shared row ID per record and a local copy of all IDs.
            shared_words += self.shared_copy_rows
        words = self.scale_records + pl.cdiv(shared_words, num_subcores)
        if self.sampled:
            words += self.shared_copy_rows + SAMPLE_BUCKETS
        return words

    def out_types(self, num_slots: int) -> tuple[jax.ShapeDtypeStruct]:
        return (jax.ShapeDtypeStruct((num_slots,), SCALE_DTYPE),)

    def scratch_types(self, num_buffers: int, chunk_slots: int) -> tuple:
        """The scale buffers, the scale copy, its state
        (SCALE_COPY_STATE_WORDS), the per-buffer flags and page semaphore,
        then the sampled row directory or whole-page plan scratch."""
        scratch = (
            pltpu.VMEM((num_buffers, chunk_slots), SCALE_DTYPE),
            pltpu.VMEM((self.scale_records,), SCALE_DTYPE),
            pltpu.SMEM((SCALE_COPY_STATE_WORDS,), jnp.int32),
            pltpu.SMEM((num_buffers,), jnp.int32),
            pltpu.SemaphoreType.DMA(()),
        )
        if not self.shared_copy_rows:
            return scratch
        shared = pltpu.VMEM_SHARED(
            (self.shared_copy_rows, RECORD_WORDS), RECORD_DTYPE
        )
        if self.sampled:
            if chunk_slots != CHUNK_SLOTS:
                raise ValueError("The sampled prefill ring needs full chunks.")
            samples = (self.shared_copy_rows // chunk_slots, chunk_slots)
            slots = (num_buffers, chunk_slots)
            return scratch + (
                shared,
                pltpu.VMEM_SHARED(samples, jnp.int32),
                pltpu.VMEM(samples, jnp.int32),
                pltpu.VMEM((SAMPLE_BUCKETS,), jnp.int32),
                pltpu.VMEM(slots, jnp.int32),
                pltpu.VMEM(slots, jnp.int32),
                pltpu.SemaphoreType.DMA((num_buffers,)),
            )
        return scratch + (
            pltpu.SMEM((num_buffers,), jnp.int32),
            shared,
            pltpu.SMEM((PLAN_STATE_ROWS, MAX_SHARED_REQUESTS), jnp.int32),
            pltpu.SMEM((1,), jnp.int32),
            pltpu.SemaphoreType.DMA(()),
        )

    def bind(self, cache_hbm, outputs, scratch) -> "ScaleRows":
        if self.sampled:
            return SampledRows(cache_hbm, *outputs, *scratch)
        if not self.shared_copy_rows:
            return ScaleRows(cache_hbm, *outputs, *scratch)
        return SharedScaleRows(cache_hbm, *outputs, *scratch)


class ScaleRows(SecondStream):
    """ScaleStream on the record scales, the scale output and its
    scratch."""

    def __init__(
        self,
        cache_hbm: jax.Array,
        out_hbm: jax.Array,
        buffer: jax.Array,
        scale_copy: jax.Array,
        scale_copy_state: jax.Array,
        reads_scale_copy: jax.Array,
        scale_copy_sem: jax.Array,
    ):
        self.cache_hbm = cache_hbm
        self.out_hbm = out_hbm
        self.buffer = buffer
        self.scale_copy = scale_copy
        self.scale_copy_state = scale_copy_state
        self.reads_scale_copy = reads_scale_copy
        self.scale_copy_sem = scale_copy_sem

    def reset(self) -> None:
        self.scale_copy_state[SCALE_COPY_OFFSET] = NO_REQUEST

    def load_token(self, ring, rows: TokenRows) -> None:
        """Copies the scale pages of the token's request that the scale
        copy lacks, through the page of its last visible record, if the
        token reads the scale copy."""
        meta = ring.meta_row(rows.meta)
        offset, bound = meta[META_TABLE_OFFSET], meta[META_POSITION]
        reads_scale_copy = meta[META_READS_SCALE_COPY]
        state = self.scale_copy_state
        num_copied = jnp.where(
            offset == state[SCALE_COPY_OFFSET], state[SCALE_COPY_PAGES], 0
        )
        num_needed = jnp.where(
            (reads_scale_copy != 0) & (bound >= 0),
            lax.shift_right_logical(bound, ring.page_shift) + 1,
            0,
        )
        page_records = 1 << ring.page_shift
        skew = table_skew(offset)

        def scale_page_copy(index, page):
            return pltpu.make_async_copy(
                self.cache_hbm.at[pl.ds(page * page_records, page_records)],
                self.scale_copy.at[pl.ds(index * page_records, page_records)],
                self.scale_copy_sem,
            )

        @pl.loop(num_copied, num_needed)
        def _start(index):
            lane_index = jnp.full((ring.num_lanes,), index + skew, jnp.int32)
            page = plsc.load_gather(rows.table, [lane_index])[0]
            scale_page_copy(index, page).start()

        @pl.loop(num_copied, num_needed)
        def _wait(index):
            scale_page_copy(index, 0).wait()

        state[SCALE_COPY_OFFSET] = offset
        state[SCALE_COPY_PAGES] = jnp.maximum(num_copied, num_needed)
        state[TOKEN_READS_SCALE_COPY] = reads_scale_copy

    def fill(self, ring, slot, positions) -> None:
        """The chunk's scales from the scale copy if its token reads it.
        Bit 0 of reads_scale_copy[slot] tracks scale-copy usage; bit 1 tracks
        whether prepare() needs to zero unused slots after an HBM gather."""
        reads_scale_copy = self.scale_copy_state[TOKEN_READS_SCALE_COPY]
        all_used = positions[0][2]
        for _, _, is_used in positions[1:]:
            all_used = all_used & is_used
        needs_prepare = (reads_scale_copy == 0) & jnp.logical_not(
            jnp.all(all_used)
        )
        self.reads_scale_copy[slot] = (reads_scale_copy != 0).astype(
            jnp.int32
        ) | lax.shift_left(needs_prepare.astype(jnp.int32), 1)

        @pl.when(reads_scale_copy != 0)
        def _from_scale_copy():
            for lane, position, is_used in positions:
                scales = plsc.load_gather(self.scale_copy, [position])
                self.buffer[slot, pl.ds(lane, ring.num_lanes)] = jnp.where(
                    is_used, scales, 0.0
                )

    def gather_copy(self, rows, slot, sem):
        return pltpu.make_async_copy(
            self.cache_hbm.at[rows], self.buffer.at[slot], sem
        )

    def start(self, rows, slot, sem) -> None:
        pl.when((self.reads_scale_copy[slot] & 1) == 0)(
            self.gather_copy(rows, slot, sem).start
        )

    def wait(self, rows, slot, sem) -> None:
        pl.when((self.reads_scale_copy[slot] & 1) == 0)(
            self.gather_copy(rows, slot, sem).wait
        )

    def prepare(self, ring, slot) -> None:
        """Scale 0 in the chunk's unused slots, which their gather skips;
        skipped when fill() already zeroed them or every slot is used."""

        @pl.when((self.reads_scale_copy[slot] & 2) != 0)
        def _zero_unused_scales():
            lanes = ring.num_lanes
            for lane in range(0, ring.chunk_slots, lanes):
                is_unused = ring.refs.flag_vmem[slot, pl.ds(lane, lanes)] != 0
                scales = self.buffer[slot, pl.ds(lane, lanes)]
                self.buffer[slot, pl.ds(lane, lanes)] = jnp.where(
                    is_unused, 0.0, scales
                )

    def out_copies(self, ring, first_slot, slot, sem):
        return (
            pltpu.make_async_copy(
                self.buffer.at[slot],
                self.out_hbm.at[pl.ds(first_slot, ring.chunk_slots)],
                sem,
            ),
        )


def ring_pages(ring, records) -> jax.Array:
    """The ring's pages that hold records records."""
    page_records = 1 << ring.page_shift
    return lax.shift_right_logical(records + page_records - 1, ring.page_shift)


# A scalar FP32 scale read transfers a full 32-byte granule. Adjacent IDs
# in the same granule can share one read without reordering any KV rows.
SCALES_PER_LINE = TABLE_GRANULE
SCALE_LINE_SHIFT = SCALES_PER_LINE.bit_length() - 1


class VerifyStream(NamedTuple):
    """Private boundaries and scales; small batches share the page table."""

    batch: int
    shared_table_words: int
    num_outputs = 1
    # Output scale, line ID, VMEM offset and the fetched line.
    words_per_slot = 3 + SCALES_PER_LINE

    @property
    def start_words(self):
        return pl.cdiv(self.batch + 1, META_WORDS) * META_WORDS

    @property
    def fixed_words(self):
        workers = pltpu.get_tpu_info().sparse_core.num_subcores
        return self.start_words + pl.cdiv(self.shared_table_words, workers)

    def out_types(self, num_slots):
        return (jax.ShapeDtypeStruct((num_slots,), SCALE_DTYPE),)

    def scratch_types(self, num_buffers, chunk_slots):
        scratch = (
            pltpu.VMEM((num_buffers, chunk_slots), SCALE_DTYPE),
            pltpu.VMEM((num_buffers, chunk_slots), jnp.int32),
            pltpu.VMEM((num_buffers, chunk_slots), jnp.int32),
            pltpu.VMEM(
                (num_buffers, chunk_slots, SCALES_PER_LINE), SCALE_DTYPE
            ),
            pltpu.VMEM((self.start_words,), jnp.int32),
        )
        if self.shared_table_words:
            scratch += (
                pltpu.VMEM_SHARED((self.shared_table_words,), jnp.int32),
            )
        return scratch

    def bind(self, cache_hbm, outputs, scratch):
        return VerifyRows(cache_hbm, *outputs, *scratch, batch=self.batch)


class VerifyRows(SecondStream):
    """Resolve requests on each subcore and write scales in TensorCore order."""

    fixed_slots = True

    def __init__(
        self,
        cache,
        out,
        buffer,
        line_ids,
        offsets,
        lines,
        starts,
        tables=None,
        *,
        batch,
    ):
        self.cache, self.out, self.buffer = cache, out, buffer
        self.line_ids, self.offsets, self.lines = line_ids, offsets, lines
        self.starts, self.tables, self.batch = starts, tables, batch

    def prime_verify(self, ring, rows, first_index, num_local):
        """Start independent reads before looking up the first request."""
        # Retire the prefix before slot zero issues its first record read.
        prefix = pltpu.make_async_copy(
            ring.refs.token_meta_hbm,
            self.starts.at[pl.ds(0, self.batch + 1)],
            ring.refs.sems.at[SEM_ROWS, 0],
        )
        prefix.start()
        if self.tables is not None:
            workers = pltpu.get_tpu_info().sparse_core.num_subcores
            assert self.tables.shape[0] % (workers * TABLE_GRANULE) == 0
            words = self.tables.shape[0] // workers
            segment = pl.ds(lax.axis_index("subcore") * words, words)
            table = pltpu.make_async_copy(
                ring.refs.block_table_hbm.at[segment],
                self.tables.at[segment],
                rows.table_sem,
            )
            table.start()
        pl.when(num_local > 0)(first_index.start)
        prefix.wait()
        if self.tables is not None:
            table.wait()
            plsc.subcore_barrier()

    def load_token_rows(self, ring, token, rows, pages_per_seq):
        lanes = ring.num_lanes
        # The first boundary is zero. Count past ends, including empty
        # requests; the batch index itself labels the padding tokens.
        request = jnp.int32(-1)
        for col in range(0, self.starts.shape[0], lanes):
            ends = self.starts[pl.ds(col, lanes)]
            past = (ends <= token) & (col + jnp.arange(lanes) <= self.batch)
            request += jnp.sum(jnp.where(past, 1, 0), dtype=jnp.int32)
        # A request row is split into runs of 128 entries in an 8x128
        # tile, one sublane per request. Keep that physical order.
        page = (request // NUM_SUBLANES) * (pages_per_seq * NUM_SUBLANES)
        page += (request & (NUM_SUBLANES - 1)) * NUM_LANES
        # All chunks are present. Only the exclusive limit is used by
        # the lane mask, so keep it in vector form across the whole token.
        end = jnp.where(
            request < self.batch, pages_per_seq << ring.page_shift, 0
        )
        rows.meta[pl.ds(0, lanes)] = jnp.full((lanes,), end)

        # The source uses 8 x 128 tiles. Collect one sublane per tile
        # into the private VMEM row used by the indexed loads.
        @pl.when(
            (request < self.batch) & (page != rows.table_state[TABLE_OFFSET])
        )
        def _stage():
            source = (
                ring.refs.block_table_hbm
                if self.tables is None
                else self.tables
            )

            def copy(first, count):
                return pltpu.make_async_copy(
                    source.at[pl.ds(page + first * NUM_SUBLANES, count)],
                    rows.table.at[pl.ds(first, count)],
                    rows.table_sem,
                )

            @pl.loop(0, pages_per_seq // NUM_LANES)
            def _send(index):
                copy(index * NUM_LANES, NUM_LANES).start()

            # All strips share a semaphore. Wait once for their total size.
            copy(0, pages_per_seq).wait()
            rows.table_state[TABLE_OFFSET] = page

    def prepare_indices(self, ring, slot, first_slot, index_at, meta, table):
        """Issue independent page lookups before consuming their results."""
        del first_slot
        lanes = ring.num_lanes
        # Verify's aligned table covers every slot. The exclusive upper
        # bound is zero for padding; unsigned comparison also rejects -1.
        limit = ring.meta_row(meta).astype(jnp.uint32)
        indices = [
            (lane, index_at(lane)) for lane in range(0, ring.chunk_slots, lanes)
        ]
        pending = []
        for lane, index in indices:
            valid = index.astype(jnp.uint32) < limit
            entry = lax.shift_right_logical(index, ring.page_shift)
            page = plsc.load_gather(table, [entry], mask=valid)
            pending.append((lane, index, valid, page))
        for lane, index, valid, page in pending:
            ring.store_rows(slot, lane, index, valid, page)

    def start_rows(self, ring, rows_copy, rows, slot):
        """Issue KV first, then coalesce runs within each scale vector."""
        rows_copy.start()
        lanes = ring.num_lanes
        positions = jnp.arange(lanes, dtype=jnp.int32)
        records = ring.refs.row_vmem.at[slot]
        pieces = []
        for lane in range(0, ring.chunk_slots, lanes):
            cols = pl.ds(lane, lanes)
            row = ring.refs.row_vmem[slot, cols]
            pieces.append((cols, row, positions + lane))

        previous = [
            plsc.load_gather(records, [(offset - 1) & (ring.chunk_slots - 1)])
            for _, _, offset in pieces
        ]
        for (cols, row, offset), adjacent in zip(pieces, previous, strict=True):
            # Signed shift preserves IGNORED_ROW (-1). The first lane
            # always starts a run, even across a vector of identical IDs.
            line = row >> SCALE_LINE_SHIFT
            head = (positions == 0) | (line != (adjacent >> SCALE_LINE_SHIFT))
            self.line_ids[slot, cols] = jnp.where(head, line, IGNORED_ROW)
            # Only the head receives the DMA. Prefix max broadcasts its
            # VMEM base to the tail; each lane keeps its own word offset.
            base = jnp.where(head, offset << SCALE_LINE_SHIFT, 0)
            source = plsc.cummax(base.astype(jnp.uint32)).astype(jnp.int32)
            self.offsets[slot, cols] = source | (row & (SCALES_PER_LINE - 1))

    def gather_copy(self, rows, slot, sem):
        ids = plsc.Indices(self.line_ids.at[slot], ignored_value=IGNORED_ROW)
        return pltpu.make_async_copy(
            self.cache.reshape(-1, SCALES_PER_LINE).at[ids],
            self.lines.at[slot],
            sem,
        )

    def prepare(self, ring, slot):
        lines = self.lines.at[slot].reshape(-1)
        pending = []
        for offset in range(0, ring.chunk_slots, ring.num_lanes):
            cols = pl.ds(offset, ring.num_lanes)
            indices = self.offsets[slot, cols]
            used = ring.refs.flag_vmem[slot, cols] == 0
            value = plsc.load_gather(lines, [indices], mask=used)
            pending.append((cols, used, value))
        for cols, used, value in pending:
            self.buffer[slot, cols] = jnp.where(used, value, 0.0)

    def out_copies(self, ring, first_slot, slot, sem):
        token = first_slot // RECORD_SLOTS
        col = first_slot & (RECORD_SLOTS - 1)
        offset = tiled_index_slot(token, col, RECORD_SLOTS)
        return (
            pltpu.make_async_copy(
                self.buffer.at[slot],
                self.out.at[pl.ds(offset, ring.chunk_slots)],
                sem,
            ),
        )


class SampledRows(ScaleRows):
    """Share one selected chunk per subcore, indexed by physical record row.

    Logical indices can name different records across requests. The low
    bits choose the directory bucket; comparing the remaining bits makes
    eviction a miss, never a read of another record.
    """

    def __init__(
        self,
        cache_hbm,
        out_hbm,
        buffer,
        scale_copy,
        scale_copy_state,
        reads_scale_copy,
        scale_copy_sem,
        shared,
        shared_ids,
        sample_ids,
        directory,
        hbm_rows,
        shared_rows,
        shared_sems,
    ):
        super().__init__(
            cache_hbm,
            out_hbm,
            buffer,
            scale_copy,
            scale_copy_state,
            reads_scale_copy,
            scale_copy_sem,
        )
        self.shared = shared
        self.shared_ids = shared_ids
        self.sample_ids = sample_ids
        self.directory = directory
        self.hbm_rows = hbm_rows
        self.shared_rows = shared_rows
        self.shared_sems = shared_sems

    def call_prologue(
        self, ring, rows, chunk_row, pages_per_seq, indices_hbm, first_chunk
    ) -> None:
        """Stage a chunk of the worker's first token before the ring starts.
        All workers participate, even when every sampled slot is unused."""
        subcore = lax.axis_index("subcore")
        chunks = RECORD_SLOTS // CHUNK_SLOTS
        token = first_chunk // chunks
        first_slot = lax.rem(subcore, chunks) * CHUNK_SLOTS
        offset = tiled_index_slot(
            chunk_row[CHUNK_FIRST_INDEX_ROW] + token, first_slot, RECORD_SLOTS
        )
        lanes = ring.num_lanes
        refs = ring.refs
        # Reuse the local ID buffer and ring slot zero until the barrier.
        pltpu.sync_copy(
            indices_hbm.at[pl.ds(offset, CHUNK_SLOTS)], self.sample_ids.at[0]
        )
        ring.load_token_rows(
            chunk_row[CHUNK_FIRST_TOKEN] + token, rows, pages_per_seq
        )
        ring.compute_rows(
            0,
            first_slot,
            lambda lane: self.sample_ids[0, pl.ds(lane, lanes)],
            rows.meta,
            rows.table,
        )
        addresses = plsc.Indices(refs.row_vmem.at[0], ignored_value=IGNORED_ROW)
        read = pltpu.make_async_copy(
            refs.rows_cache_hbm.at[addresses],
            refs.rows_buffer.at[0],
            refs.sems.at[SEM_ROWS, 0],
        )
        read.start()

        @plsc.parallel_loop(0, SAMPLE_BUCKETS, lanes)
        def _clear(i):
            self.directory[pl.ds(i, lanes)] = jnp.full(
                (lanes,), IGNORED_ROW, jnp.int32
            )

        pltpu.sync_copy(refs.row_vmem.at[0], self.shared_ids.at[subcore])
        read.wait()
        pltpu.sync_copy(
            refs.rows_buffer.at[0],
            self.shared.at[pl.ds(subcore * CHUNK_SLOTS, CHUNK_SLOTS)],
        )
        plsc.subcore_barrier()
        pltpu.sync_copy(self.shared_ids, self.sample_ids)
        self.build_directory(lanes)

    def build_directory(self, lanes):
        """Use the last valid entry of each bucket, including lane ties."""
        vectors = CHUNK_SLOTS // lanes
        lane = lax.broadcasted_iota(jnp.int32, (lanes,), 0)

        @pl.loop(0, self.shared.shape[0] // lanes)
        def _register(i):
            start = lax.rem(i, vectors) * lanes
            row = self.sample_ids[i // vectors, pl.ds(start, lanes)]
            bucket = row & SAMPLE_MASK
            valid = row != IGNORED_ROW
            _, last = plsc.scan_count(bucket, mask=valid)
            entry = (row & ~SAMPLE_MASK) | (i * lanes + lane)
            plsc.store_scatter(
                self.directory, [bucket], entry, mask=valid & last
            )

    def fill(self, ring, slot, positions) -> None:
        for lane, _, valid in positions:
            span = pl.ds(lane, ring.num_lanes)
            row = ring.refs.row_vmem[slot, span]
            entry = plsc.load_gather(self.directory, [row & SAMPLE_MASK])
            hit = valid & ((entry & ~SAMPLE_MASK) == (row & ~SAMPLE_MASK))
            self.hbm_rows[slot, span] = jnp.where(hit, IGNORED_ROW, row)
            self.shared_rows[slot, span] = jnp.where(
                hit, entry & SAMPLE_MASK, IGNORED_ROW
            )
        super().fill(ring, slot, positions)

    def primary_rows(self, rows, slot):
        del rows
        return plsc.Indices(self.hbm_rows.at[slot], ignored_value=IGNORED_ROW)

    def shared_copy(self, ring, slot):
        rows = plsc.Indices(
            self.shared_rows.at[slot], ignored_value=IGNORED_ROW
        )
        return pltpu.make_async_copy(
            self.shared.at[rows],
            ring.refs.rows_buffer.at[slot],
            self.shared_sems.at[slot],
        )

    def start_rows(self, ring, rows_copy, rows, slot) -> None:
        # Disjoint masks give each used slot exactly one writer.
        rows_copy.start()
        self.shared_copy(ring, slot).start()

    def wait_rows(self, ring, rows_copy, rows, slot) -> None:
        rows_copy.wait()
        self.shared_copy(ring, slot).wait()


class SharedScaleRows(ScaleRows):
    """ScaleRows with the SparseCore's shared copy of the record words of the
    call's planned requests, and its scratch."""

    def __init__(
        self,
        cache_hbm: jax.Array,
        out_hbm: jax.Array,
        buffer: jax.Array,
        scale_copy: jax.Array,
        scale_copy_state: jax.Array,
        reads_scale_copy: jax.Array,
        scale_copy_sem: jax.Array,
        reads_shared: jax.Array,
        shared: jax.Array,
        plan: jax.Array,
        num_started: jax.Array,
        shared_sem: jax.Array,
    ):
        super().__init__(
            cache_hbm,
            out_hbm,
            buffer,
            scale_copy,
            scale_copy_state,
            reads_scale_copy,
            scale_copy_sem,
        )
        self.reads_shared = reads_shared
        self.shared = shared
        self.plan = plan
        self.num_started = num_started
        self.shared_sem = shared_sem

    def call_prologue(
        self, ring, rows, chunk_row, pages_per_seq, indices_hbm, first_chunk
    ) -> None:
        """Copies the requests of the call's plan (its metadata row at the
        chunk row's CHUNK_PLAN_ROW) into the SparseCore's shared copy, entry
        after entry from row 0, each one's records from whole pages; this
        subcore copies the copy's pages p with p mod num_subcores ==
        subcore. Then meets the SparseCore's other subcores. An empty plan
        copies nothing and meets none."""
        del indices_hbm, first_chunk
        plan_row = chunk_row[CHUNK_PLAN_ROW]
        pltpu.sync_copy(ring.refs.token_meta_hbm.at[plan_row], rows.meta)
        plan = ring.meta_row(rows.meta)
        num_pages = jnp.int32(0)
        for entry in range(MAX_SHARED_REQUESTS):
            records = plan[entry * PLAN_ENTRY_WORDS + PLAN_RECORDS]
            self.plan[PLAN_OFFSET, entry] = plan[
                entry * PLAN_ENTRY_WORDS + PLAN_OFFSET
            ]
            self.plan[PLAN_RECORDS, entry] = records
            self.plan[PLAN_BASE, entry] = lax.shift_left(
                num_pages, ring.page_shift
            )
            num_pages += ring_pages(ring, records)

        # Note (david): every subcore reads the same plan, so all of them
        # copy and meet, or none.
        @pl.when(num_pages > 0)
        def _shared_copy():
            self.num_started[0] = 0
            pl.loop(0, MAX_SHARED_REQUESTS)(
                functools.partial(self.start_pages, ring, rows, pages_per_seq)
            )

            @pl.loop(0, self.num_started[0])
            def _wait(_):
                self.shared_page_copy(ring, 0, 0).wait()

            plsc.subcore_barrier()

    def start_pages(self, ring, rows, pages_per_seq, entry) -> None:
        """Starts this subcore's copies of the pages of the plan's entry into
        the shared copy and counts them in num_started."""
        num_subcores = pltpu.get_tpu_info().sparse_core.num_subcores
        offset = self.plan[PLAN_OFFSET, entry]
        num_pages = ring_pages(ring, self.plan[PLAN_RECORDS, entry])
        first_page = lax.shift_right_logical(
            self.plan[PLAN_BASE, entry], ring.page_shift
        )
        first_mine = lax.rem(
            lax.axis_index("subcore")
            - lax.rem(first_page, num_subcores)
            + num_subcores,
            num_subcores,
        )
        num_mine = jnp.maximum(num_pages - first_mine + num_subcores - 1, 0)
        num_mine = num_mine // num_subcores
        last_record = lax.shift_left(num_pages, ring.page_shift) - 1
        pl.when(num_pages > 0)(
            functools.partial(
                ring.load_table, rows, offset, last_record, pages_per_seq
            )
        )
        skew = table_skew(offset)

        @pl.loop(0, num_mine)
        def _start(index):
            page_index = first_mine + index * num_subcores
            lanes = jnp.full((ring.num_lanes,), page_index + skew, jnp.int32)
            page = plsc.load_gather(rows.table, [lanes])[0]
            self.shared_page_copy(ring, page, first_page + page_index).start()

        self.num_started[0] += num_mine

    def shared_page_copy(self, ring, page, copy_page):
        """The copy of record page page into the shared copy's page
        copy_page."""
        page_records = 1 << ring.page_shift
        return pltpu.make_async_copy(
            ring.refs.rows_cache_hbm.at[
                pl.ds(page * page_records, page_records)
            ],
            self.shared.at[pl.ds(copy_page * page_records, page_records)],
            self.shared_sem,
        )

    def shared_base(self, offset) -> jax.Array:
        """The shared copy's row of the first record of the request at table
        offset if the plan names it, else NO_SHARED_BASE. An entry
        holds its request's records through the most a token of it sees
        (request_records), so a token's records are all in the copy."""
        base = jnp.int32(NO_SHARED_BASE)
        for entry in range(MAX_SHARED_REQUESTS):
            holds = offset == self.plan[PLAN_OFFSET, entry]
            base = jnp.where(holds, self.plan[PLAN_BASE, entry], base)
        return base

    def load_token(self, ring, rows: TokenRows) -> None:
        """ScaleRows' load_token, then whether the token reads the shared
        words: only with the scale copy, so that both take its slots by
        record id."""
        super().load_token(ring, rows)
        self.scale_copy_state[TOKEN_SHARED_BASE] = NO_SHARED_BASE

        @pl.when(self.scale_copy_state[TOKEN_READS_SCALE_COPY] != 0)
        def _reads_scale_copy():
            meta = ring.meta_row(rows.meta)
            self.scale_copy_state[TOKEN_SHARED_BASE] = self.shared_base(
                meta[META_TABLE_OFFSET]
            )

    def fill(self, ring, slot, positions) -> None:
        """ScaleRows' fill; if the token reads the shared words, the chunk's
        rows are their shared copy rows."""
        base = self.scale_copy_state[TOKEN_SHARED_BASE]
        self.reads_shared[slot] = (base != NO_SHARED_BASE).astype(jnp.int32)

        @pl.when(base != NO_SHARED_BASE)
        def _shared_rows():
            for lane, position, is_used in positions:
                ring.refs.row_vmem[slot, pl.ds(lane, ring.num_lanes)] = (
                    jnp.where(is_used, base + position, IGNORED_ROW)
                )

        super().fill(ring, slot, positions)

    def shared_copy(self, ring, rows, slot):
        return pltpu.make_async_copy(
            self.shared.at[rows],
            ring.refs.rows_buffer.at[slot],
            ring.refs.sems.at[SEM_ROWS, slot],
        )

    def start_rows(self, ring, rows_copy, rows, slot) -> None:
        """The chunk's words from the shared copy if its token reads it, else
        through its records' rows."""
        reads = self.reads_shared[slot] != 0
        pl.when(reads)(self.shared_copy(ring, rows, slot).start)
        pl.when(jnp.logical_not(reads))(rows_copy.start)

    def wait_rows(self, ring, rows_copy, rows, slot) -> None:
        reads = self.reads_shared[slot] != 0
        pl.when(reads)(self.shared_copy(ring, rows, slot).wait)
        pl.when(jnp.logical_not(reads))(rows_copy.wait)


def csa2_gather_pallas(
    chunk_row: jax.Array | None,
    *,
    indices: jax.Array,
    token_meta: jax.Array,
    block_table: jax.Array,
    record_cache: jax.Array,
    record_scales: jax.Array,
    num_tokens: int,
    num_slots: int,
    page_records: int,
    pages_per_seq: int,
    stream: ScaleStream | VerifyStream,
) -> tuple[jax.Array, jax.Array]:
    """The gather's SparseCore call for num_tokens consecutive tokens, on
    GatherOperands' operands, with the static scale and record stream;
    chunk_row (CHUNK_WORDS,) int32 holds the first
    token in lanes CHUNK_FIRST_INDEX_ROW and CHUNK_FIRST_TOKEN, the metadata
    row of the call's plan (read with the shared copy) in lane
    CHUNK_PLAN_ROW, 0 in the others."""
    return gather_pallas(
        chunk_row,
        indices,
        token_meta,
        block_table,
        record_cache,
        record_scales,
        num_tokens=num_tokens,
        top_k=num_slots,
        page_size=page_records,
        pages_per_seq=pages_per_seq,
        stream=stream,
        tiled_indices=True,
        name="csa2_gather",
    )


# Note (david): a chunk's gather lowers once per shape, however many chunks of
# a call run it.
gather_chunk_records = jax.jit(
    csa2_gather_pallas,
    static_argnames=(
        "num_tokens",
        "num_slots",
        "page_records",
        "pages_per_seq",
        "stream",
    ),
)


class GatherOperands(NamedTuple):
    """The gather's operands of one call, which all its chunks share."""

    indices: jax.Array  # tiled_indices of (T, num_slots), -1 past top_k
    # (T, META_WORDS) int32 token_metadata, then with the shared copy the
    # plans
    token_meta: jax.Array
    block_table: jax.Array  # (B * pages_per_seq,) int32
    record_cache: jax.Array  # (num_pages * page_records, RECORD_WORDS) int32
    record_scales: jax.Array  # (num_pages * page_records,) f32
    num_tokens: int  # T
    chunk_tokens: int  # tokens a gather call takes
    num_slots: int
    page_records: int
    pages_per_seq: int
    stream: ScaleStream


def read_once(*arrays: jax.Array) -> tuple[jax.Array, ...]:
    """The (N,) int32 arrays as slices of their concatenation: each XLA op
    that uses a small operand reads it from HBM itself, so the XLA work of
    a call reads the concatenation, which reads each array from HBM once,
    and the barrier keeps XLA from fusing it back into those ops.
    Fails unless every array is (N,) int32, which the concatenation would
    otherwise promote."""
    int32 = jnp.dtype(jnp.int32)
    if any(array.ndim != 1 or array.dtype != int32 for array in arrays):
        shapes = [(array.shape, str(array.dtype)) for array in arrays]
        raise ValueError(f"read_once takes (N,) int32 arrays; got {shapes}.")
    joined = lax.optimization_barrier(jnp.concatenate(arrays))
    ends = np.cumsum([array.shape[0] for array in arrays])
    return tuple(
        joined[end - array.shape[0] : end] for array, end in zip(arrays, ends)
    )


def has_shared_copy(num_tokens: int, num_requests: int) -> bool:
    """Whether a call of num_tokens tokens of num_requests requests takes
    the shared copy: one of at least MIN_SHARED_READS tokens a request (see
    there), a static choice by its shapes."""
    return num_tokens >= MIN_SHARED_READS * num_requests


def gather_operands(
    selection: Csa2Selection,
    cu_q_lens: jax.Array,
    kv_lens: jax.Array,
    chunk_tokens: int,
    routes: jax.Array | None = None,
    *,
    sampled: bool = False,
) -> GatherOperands:
    """The shared operands of a call's gather calls of chunk_tokens tokens
    each (chunk_starts), on its checked selection and requests (cu_q_lens
    (B + 1,), kv_lens (B,) int32) and their routes; every token takes
    RECORD_SLOTS slots, the ones past its top_k unused."""
    pages_per_seq = check_selection(selection, cu_q_lens, kv_lens)
    num_slots = RECORD_SLOTS
    page_records = selection.record_cache.shape[1]
    num_tokens = selection.record_lens.shape[0]
    capacity = 0
    if sampled:
        sc = pltpu.get_tpu_info().sparse_core
        workers = sc.num_cores * sc.num_subcores
        shared_rows = sc.num_subcores * CHUNK_SLOTS
        if (
            chunk_tokens != num_tokens
            or num_tokens % workers
            or shared_rows > SAMPLE_BUCKETS
        ):
            raise ValueError("Invalid sampled prefill gather geometry.")
    else:
        if has_shared_copy(num_tokens, kv_lens.shape[0]):
            capacity = shared_records(pages_per_seq, page_records)
        shared_rows = shared_copy_records(pages_per_seq) if capacity else 0
    stream = ScaleStream(shared_rows, sampled)
    return GatherOperands(
        indices=tiled_indices(slot_indices(selection.topk_indices, num_slots)),
        token_meta=token_metadata(
            cu_q_lens,
            kv_lens,
            selection.record_lens,
            pages_per_seq,
            num_slots,
            page_records=page_records,
            chunk_tokens=chunk_tokens,
            capacity=capacity,
            routes=routes,
            scale_records=stream.scale_records,
        ),
        block_table=selection.block_table,
        record_cache=selection.record_cache.reshape(-1, RECORD_WORDS),
        record_scales=selection.record_scales,
        num_tokens=num_tokens,
        chunk_tokens=chunk_tokens,
        num_slots=num_slots,
        page_records=page_records,
        pages_per_seq=pages_per_seq,
        stream=stream,
    )


def gather_verified(cache, scales, indices, pages, starts, page_size: int):
    """Gather validated logical indices without changing the tiled layouts."""
    tokens = indices.shape[0]
    check_indices(indices, tokens)
    if not tokens or tokens % NUM_SUBLANES or indices.shape[1] != RECORD_SLOTS:
        raise ValueError("Expected 512 selection slots and whole token tiles")
    if (
        pages.ndim != 2
        or min(pages.shape) == 0
        or starts.shape != (pages.shape[0] + 1,)
    ):
        raise ValueError("Main KV pages and request boundaries disagree")
    if page_size not in (128, 256):
        raise ValueError("Expected 128 or 256 records in a main page")
    if (
        cache.ndim != 2
        or cache.shape[1] != RECORD_WORDS
        or cache.dtype != RECORD_DTYPE
    ):
        raise ValueError("The word pool must have 128 INT32 words per row")
    if scales.shape != cache.shape[:1] or scales.dtype != SCALE_DTYPE:
        raise ValueError("The pool must have one FP32 scale per row")
    if pages.dtype != RECORD_DTYPE or starts.dtype != RECORD_DTYPE:
        raise ValueError("Main pages and request boundaries must be INT32")
    width = pages.shape[1]
    padded_width = pl.cdiv(width, NUM_LANES) * NUM_LANES
    pages = jnp.pad(pages, ((0, 0), (0, padded_width - width)))
    token = jnp.arange(tokens, dtype=jnp.int32)
    live = token < starts[-1]
    # Overlap the page-table transfer with the request boundary read when
    # each subcore contributes at most one row. Larger batches load just
    # the requested rows to avoid duplicating the full table on every core.
    sc = pltpu.get_tpu_info().sparse_core
    requests = pl.cdiv(pages.shape[0], NUM_SUBLANES) * NUM_SUBLANES
    share_table = (
        requests <= sc.num_subcores
        and padded_width <= CHUNK_SLOTS * RECORD_WORDS
    )
    stream = VerifyStream(
        pages.shape[0], requests * padded_width if share_table else 0
    )
    # SparseCore can reshape a 2-D HBM ref into lines, but not a 1-D ref.
    # A full page is a multiple of NUM_LANES, so this is a serving bitcast.
    aligned = jnp.pad(scales, (0, -scales.shape[0] % NUM_LANES))
    words, values = gather_chunk_records(
        None,
        indices=tiled_indices(indices),
        token_meta=starts,
        block_table=tiled_indices(pages),
        record_cache=cache,
        record_scales=aligned.reshape(-1, NUM_LANES),
        num_tokens=tokens,
        num_slots=RECORD_SLOTS,
        page_records=page_size,
        pages_per_seq=padded_width,
        stream=stream,
    )
    counts = jnp.where(live, jnp.sum(indices >= 0, axis=1, dtype=jnp.int32), 0)
    # Undo the view from VerifyRows.out_copies. On TPU this is a bitcast,
    # not an extra HBM pass to convert [T * 512] to tiled [T, 512].
    tiles = values.reshape(
        tokens // NUM_SUBLANES,
        RECORD_SLOTS // NUM_LANES,
        NUM_SUBLANES,
        NUM_LANES,
    )
    values = tiles.transpose(0, 2, 1, 3).reshape(tokens, RECORD_SLOTS)
    return words.reshape(tokens, RECORD_SLOTS, RECORD_WORDS), values, counts


def tiled_indices(indices: jax.Array) -> jax.Array:
    """(T, K) indices flat in the order of their device layout's
    (NUM_SUBLANES, NUM_LANES) tiles, as the gather reads them, which makes
    the view free; T first padded to a multiple of NUM_SUBLANES rows, which
    copies them."""
    num_tokens, num_slots = indices.shape
    num_rows = pl.cdiv(num_tokens, NUM_SUBLANES) * NUM_SUBLANES
    if num_rows != num_tokens:
        indices = jnp.pad(
            indices,
            ((0, num_rows - num_tokens), (0, 0)),
            constant_values=UNUSED_INDEX,
        )
    tiles = indices.reshape(
        num_rows // NUM_SUBLANES,
        NUM_SUBLANES,
        num_slots // NUM_LANES,
        NUM_LANES,
    )
    return tiles.transpose(0, 2, 1, 3).reshape(-1)


def token_metadata(
    cu_q_lens: jax.Array,
    kv_lens: jax.Array,
    record_lens: jax.Array,
    pages_per_seq: int,
    num_slots: int,
    *,
    page_records: int,
    chunk_tokens: int,
    capacity: int,
    routes: jax.Array | None = None,
    scale_records: int = SCALE_COPY_RECORDS,
) -> jax.Array:
    """The gather's token rows (token_rows), then for a shared copy of
    capacity records (0: none) the plan rows of its calls of chunk_tokens
    tokens (shared_plans)."""
    rows = token_rows(
        cu_q_lens,
        kv_lens,
        record_lens,
        pages_per_seq,
        num_slots,
        page_records=page_records,
        routes=routes,
        scale_records=scale_records,
    )
    if not capacity:
        return rows
    plans = shared_plans(
        cu_q_lens,
        record_lens,
        routes,
        num_slots,
        chunk_tokens,
        pages_per_seq=pages_per_seq,
        page_records=page_records,
        capacity=capacity,
    )
    return jnp.concatenate([rows, plans])


def token_rows(
    cu_q_lens: jax.Array,
    kv_lens: jax.Array,
    record_lens: jax.Array,
    pages_per_seq: int,
    num_slots: int,
    *,
    page_records: int,
    routes: jax.Array | None,
    scale_records: int,
) -> jax.Array:
    """The (T, META_WORDS) int32 rows the gather reads per token: its
    request's table offset, its last visible record (-1 in a padding row),
    num_slots, so that every slot is written, and whether it reads the
    scale copy, which holds whole pages of up to scale_records; a
    token of a request routes (B,) sends masked-dense (routes >= 0), and with
    routes a padding row, sees no record and writes no slot."""
    num_tokens = record_lens.shape[0]
    request, position = token_positions(cu_q_lens, kv_lens, num_tokens)
    visible = jnp.where(position >= 0, record_lens, 0)
    slots = jnp.full_like(request, num_slots)
    if routes is not None:
        is_gathered = (token_values(cu_q_lens, routes, num_tokens) < 0) & (
            position >= 0
        )
        visible = jnp.where(is_gathered, visible, 0)
        slots = jnp.where(is_gathered, slots, 0)
    request_slots = num_slots * token_values(
        cu_q_lens, cu_q_lens[1:] - cu_q_lens[:-1], num_tokens
    )
    reads_scale_copy = (
        (visible > 0)
        & (visible <= scale_records)
        & (request_slots >= MIN_SCALE_COPY_READS * visible)
        & (page_records <= scale_records)
    )
    return lane_rows(
        {
            META_TABLE_OFFSET: request * pages_per_seq,
            META_POSITION: visible - 1,
            META_SLOTS: slots,
            META_READS_SCALE_COPY: reads_scale_copy.astype(jnp.int32),
        },
        META_WORDS,
    )


def request_records(cu_q_lens: jax.Array, record_lens: jax.Array):
    """(B,) int32: the most records a token of each request sees."""
    token = jnp.arange(record_lens.shape[0], dtype=jnp.int32)
    holds = (token[None, :] >= cu_q_lens[:-1, None]) & (
        token[None, :] < cu_q_lens[1:, None]
    )
    return jnp.max(jnp.where(holds, record_lens[None, :], 0), axis=1)


def shared_candidates(cu_q_lens, records, routes, num_slots, num_pages):
    """(B,) bool: the requests whose tokens may read at least
    MIN_SHARED_READS slots per record (each min(num_slots, records)), whose
    num_pages fit the shared copy (a positive count) and that attend
    sparse."""
    q_lens = cu_q_lens[1:] - cu_q_lens[:-1]
    reads = q_lens * jnp.minimum(records, num_slots)
    is_candidate = (
        (records > 0) & (reads >= MIN_SHARED_READS * records) & (num_pages > 0)
    )
    if routes is not None:
        is_candidate &= routes < 0
    return is_candidate


def shared_plans(
    cu_q_lens,
    record_lens,
    routes,
    num_slots: int,
    chunk_tokens: int,
    *,
    pages_per_seq: int,
    page_records: int,
    capacity: int,
) -> jax.Array:
    """(num_chunks, META_WORDS) int32 plan rows of a call's gather calls of
    chunk_tokens tokens (chunk_starts): of each call's requests, the
    candidates (shared_candidates) in request order while their whole pages
    fit capacity records, PLAN_ENTRY_WORDS lanes an entry; a candidate past
    MAX_SHARED_REQUESTS of the call reads its words through the cache."""
    records = request_records(cu_q_lens, record_lens)
    page_shift = page_records.bit_length() - 1
    num_pages = lax.shift_right_logical(records + page_records - 1, page_shift)
    num_pages = jnp.where(num_pages <= capacity >> page_shift, num_pages, 0)
    is_candidate = shared_candidates(
        cu_q_lens, records, routes, num_slots, num_pages
    )
    pages = jnp.where(is_candidate, num_pages, 0)
    candidates = is_candidate.astype(jnp.int32)
    request = jnp.arange(records.shape[0], dtype=jnp.int32)
    precedes = (request[:, None] < request[None, :])[:, :, None]
    pages_before, candidates_before = jnp.sum(
        jnp.where(precedes, jnp.stack([pages, candidates], axis=1)[:, None], 0),
        axis=0,
    ).T
    num_tokens = record_lens.shape[0]
    num_chunks = pl.cdiv(num_tokens, chunk_tokens)
    first = jnp.minimum(
        jnp.arange(num_chunks, dtype=jnp.int32) * chunk_tokens,
        num_tokens - chunk_tokens,
    )[:, None]
    ended = cu_q_lens[None, 1:] <= first
    in_call = ~ended & (cu_q_lens[None, :-1] < first + chunk_tokens)
    pages_ended = jnp.sum(jnp.where(ended, pages, 0), axis=1, keepdims=True)
    entry = candidates_before - jnp.sum(
        jnp.where(ended, candidates, 0), axis=1, keepdims=True
    )
    is_planned = (
        is_candidate
        & in_call
        & (pages_before + pages - pages_ended <= capacity >> page_shift)
    )
    return plan_lanes(is_planned, entry, records, pages_per_seq)


def plan_lanes(is_planned, entry, records, pages_per_seq: int) -> jax.Array:
    """(num_chunks, META_WORDS) int32 plan rows from each call's planned
    requests (num_chunks, B) and their entries: an entry's table offset and
    records, NO_REQUEST and 0 in an empty one."""
    request = jnp.arange(records.shape[0], dtype=jnp.int32)
    lane = jnp.arange(META_WORDS, dtype=jnp.int32)[:, None]
    is_offset = lane % PLAN_ENTRY_WORDS == PLAN_OFFSET
    values = jnp.where(is_offset, request * pages_per_seq - NO_REQUEST, records)
    is_entry = is_planned[:, None, :] & (
        entry[:, None, :] == lane // PLAN_ENTRY_WORDS
    )
    plans = jnp.sum(jnp.where(is_entry, values, 0), axis=2)
    return (plans + jnp.where(is_offset[:, 0], NO_REQUEST, 0)).astype(jnp.int32)


def gather_chunk(
    operands: GatherOperands, first_token: int | jax.Array
) -> tuple[jax.Array, jax.Array]:
    """The gathered records of the call's tokens [first_token, first_token +
    operands.chunk_tokens), which must lie within its tokens; first_token
    may be traced, and every chunk shares one compile. The chunks of
    chunk_starts each take their own plan; any other first token takes the
    plan of the chunk ceil(first_token / chunk_tokens).

    Returns:
      (words, scales): (chunk_tokens * K, RECORD_WORDS) int32 and
      (chunk_tokens * K,) f32, K = operands.num_slots, slot-major per token.
    """
    chunk = operands.chunk_tokens
    # Note (david): a call without the shared copy reads no plan row; its
    # lane still keeps a first chunk's row from being all zeros, which XLA
    # would write to HBM in an op before the call instead of passing a
    # literal.
    plan = (first_token + chunk - 1) // chunk
    lanes = {
        CHUNK_FIRST_INDEX_ROW: first_token,
        CHUNK_FIRST_TOKEN: first_token,
        CHUNK_PLAN_ROW: operands.num_tokens + plan,
    }
    if isinstance(first_token, int):
        # Note (david): a known first token makes the row a constant, which
        # saves the call an XLA op.
        row = np.zeros(CHUNK_WORDS, np.int32)
        for lane, value in lanes.items():
            row[lane] = value
        row = jnp.asarray(row)
    else:
        row = lane_rows(
            {lane: jnp.reshape(value, (1,)) for lane, value in lanes.items()},
            CHUNK_WORDS,
        )[0].astype(jnp.int32)
    return gather_chunk_records(
        row,
        indices=operands.indices,
        token_meta=operands.token_meta,
        block_table=operands.block_table,
        record_cache=operands.record_cache,
        record_scales=operands.record_scales,
        num_tokens=chunk,
        num_slots=operands.num_slots,
        page_records=operands.page_records,
        pages_per_seq=operands.pages_per_seq,
        stream=operands.stream,
    )


def check_requests(cu_q_lens: jax.Array, kv_lens: jax.Array) -> int:
    """B; fails unless cu_q_lens and kv_lens are int32 (B + 1,) and (B,) with
    B >= 1."""
    num_requests = kv_lens.shape[0] if kv_lens.ndim == 1 else 0
    if num_requests == 0 or cu_q_lens.shape != (num_requests + 1,):
        raise ValueError(
            "cu_q_lens and kv_lens must be (B + 1,) and (B,) with B >= 1; got"
            f" {cu_q_lens.shape} and {kv_lens.shape}."
        )
    if {cu_q_lens.dtype, kv_lens.dtype} != {jnp.dtype(jnp.int32)}:
        raise ValueError(
            "cu_q_lens and kv_lens must be int32; got"
            f" {cu_q_lens.dtype} and {kv_lens.dtype}."
        )
    return num_requests


def table_width(table: jax.Array, num_requests: int, name: str) -> int:
    """The entries a request of the flat (B * width,) int32 block table;
    fails unless table is one for num_requests requests."""
    if (
        table.ndim != 1
        or table.dtype != jnp.dtype(jnp.int32)
        or table.shape[0] == 0
        or table.shape[0] % num_requests
    ):
        raise ValueError(
            f"{name} must be (B * width,) int32, B = {num_requests}; got"
            f" {table.shape} {table.dtype}."
        )
    return table.shape[0] // num_requests


def check_selection(
    selection: Csa2Selection, cu_q_lens: jax.Array, kv_lens: jax.Array
) -> int:
    """pages_per_seq; fails unless the selection's arrays have
    Csa2Selection's shapes and dtypes for the requests, page_records a power
    of two of at least MIN_PAGE_RECORDS."""
    pages_per_seq = table_width(
        selection.block_table,
        check_requests(cu_q_lens, kv_lens),
        "block_table",
    )
    record_lens = selection.record_lens
    check_indices(selection.topk_indices, record_lens.shape[0])
    cache, scales = selection.record_cache, selection.record_scales
    if (
        cache.ndim != 3
        or cache.shape[2] != RECORD_WORDS
        or scales.shape != (cache.shape[0] * cache.shape[1],)
        or record_lens.ndim != 1
    ):
        raise ValueError(
            "record_cache, record_scales and record_lens must be (num_pages,"
            f" page_records, {RECORD_WORDS}), (num_pages * page_records,) and"
            f" (T,); got {cache.shape}, {scales.shape} and"
            f" {record_lens.shape}."
        )
    if (cache.dtype, scales.dtype, record_lens.dtype) != (
        RECORD_DTYPE,
        SCALE_DTYPE,
        jnp.dtype(jnp.int32),
    ):
        raise ValueError(
            "record_cache, record_scales and record_lens must be int32, f32"
            f" and int32; got {cache.dtype}, {scales.dtype} and"
            f" {record_lens.dtype}."
        )
    page_records = cache.shape[1]
    if page_records & (page_records - 1) or page_records < MIN_PAGE_RECORDS:
        raise ValueError(
            "page_records must be a power of two of at least"
            f" {MIN_PAGE_RECORDS} (a SparseCore HBM copy starts on a"
            f" {MIN_PAGE_RECORDS}-word granule); got {page_records}."
        )
    return pages_per_seq


def check_indices(topk_indices: jax.Array, num_tokens: int) -> None:
    """Fails unless topk_indices is (num_tokens, top_k) int32 with top_k
    from 1 to RECORD_SLOTS, the slots a token attends."""
    if topk_indices.ndim != 2 or topk_indices.shape[0] != num_tokens:
        raise ValueError(
            f"topk_indices must be ({num_tokens}, top_k); got"
            f" {topk_indices.shape}."
        )
    if topk_indices.dtype != jnp.dtype(jnp.int32):
        raise ValueError(
            f"topk_indices must be int32; got {topk_indices.dtype}."
        )
    top_k = topk_indices.shape[1]
    if top_k < 1:
        raise ValueError(f"top_k must be at least 1; got {top_k}.")
    if top_k > RECORD_SLOTS:
        raise NotImplementedError(
            f"The kernel attends {RECORD_SLOTS} slots a token: top_k at"
            f" most {RECORD_SLOTS}; got {top_k}."
        )
