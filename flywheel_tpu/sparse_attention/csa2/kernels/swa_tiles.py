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

"""SWA tiles of the CSA2 attention kernel: a tile's page ids from the
block table, its page chunks into VMEM and the mask of its rows.

A tile's chunk is read only if it holds a position of the tile's window;
its page id comes from the window of the flat block table the kernel copied
to SMEM, TABLE_WINDOW entries from the TABLE_BLOCK that holds the tile's
first page. Rows outside the window may hold anything, NaN included, so
every chunk is masked by row before an MXU reads it: the rows of a chunk
that was not read come out 0.
"""

import functools

import jax
import jax.numpy as jnp
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from flywheel_tpu.core.tpu import BF16_TILE_ROWS, NUM_LANES, NUM_SUBLANES
from flywheel_tpu.sparse_attention.csa2.kernels.schedule import (
    CHUNK_ROWS,
    HEAD_DIM,
    SWA_WINDOW,
    TILE_CHUNKS,
    TILE_ROWS,
    Tile,
)

# Note (david): a TensorCore copy of a one-dimensional array starts and ends
# on whole TABLE_BLOCK-entry tiles of its device layout, and may read the
# padding of its last tile. A tile's TILE_CHUNKS pages lie within two blocks,
# so a tile reads TABLE_WINDOW entries.
TABLE_BLOCK = 128
TABLE_WINDOW = 2 * TABLE_BLOCK
# Low and high halves of an int32 word holding two bf16 rows.
LOW_ROW_BITS = 0xFFFF
HIGH_ROW_BITS = ~0xFFFF


def verify_window_rows(group: int) -> int:
    """Rows needed for a shared window starting on a BF16 tile boundary."""
    # K5 needs at most 128 + 5 live rows and 15 leading rows, rounded
    # up to 160. The packed DMA still lands at the original page offset.
    span = SWA_WINDOW + group - 1 + BF16_TILE_ROWS - 1
    return pl.cdiv(span, BF16_TILE_ROWS) * BF16_TILE_ROWS


def verify_window_origin(tile: Tile):
    """Position of the first row in the compact BF16 window."""
    return tile.lo & -BF16_TILE_ROWS


def swa_in_window(first_position, lo, hi) -> jax.Array:
    """(1, TILE_ROWS) bool: True at the rows in [lo, hi) of the tile from
    first_position, False elsewhere."""
    span = jnp.maximum(hi - lo, 0).astype(jnp.uint32)
    offset = (first_position - lo) + lax.broadcasted_iota(
        jnp.int32, (1, TILE_ROWS), 1
    )
    return offset.astype(jnp.uint32) < span


def swa_bias(first_position, lo, hi) -> jax.Array:
    """(1, TILE_ROWS) f32: 0 at the rows in [lo, hi) of the tile from
    first_position, -inf elsewhere."""
    return jnp.where(swa_in_window(first_position, lo, hi), 0.0, -jnp.inf)


def verify_swa_lanes(first_position, lo, hi) -> tuple[jax.Array, jax.Array]:
    """For each folded lane, return its tile half and window validity.

    A verify run starts within the first 64 rows and advances at most five
    rows. For each lane the first candidate at or after lo is therefore in
    the low half if delta >= 0, otherwise in the high half. Its distance
    from lo is delta modulo 128, even with a clipped or empty window.
    """
    lane = lax.broadcasted_iota(jnp.int32, (1, NUM_LANES), 1)
    delta = lane + (first_position - lo)
    return delta >= 0, (delta & (NUM_LANES - 1)) < (hi - lo)


def folded_swa_in_window(first_position, lo, hi) -> jax.Array:
    """(1, NUM_LANES) bool: True at rows of the 128-row folded SWA tile
    holding a position in [lo, hi) for default SWA windows (lo == 0 when
    hi - lo < NUM_LANES, else all NUM_LANES rows are valid)."""
    del first_position
    return lax.broadcasted_iota(jnp.int32, (1, NUM_LANES), 1) < jnp.maximum(
        hi - lo, 0
    )


def folded_swa_bias(first_position, lo, hi) -> jax.Array:
    """(1, NUM_LANES) f32: 0 at valid rows of a 128-row folded SWA tile,
    -inf elsewhere."""
    return jnp.where(
        folded_swa_in_window(first_position, lo, hi), 0.0, -jnp.inf
    )


def chunk_row_bits(first_position, lo, span) -> jax.Array:
    """(CHUNK_ROWS // 2, NUM_LANES) int32 bitmask of in-window bf16 row pairs
    starting at first_position (low half is the even row)."""
    even = first_position + 2 * lax.broadcasted_iota(
        jnp.int32, (CHUNK_ROWS // 2, NUM_LANES), 0
    )
    low = (even - lo).astype(jnp.uint32) < span
    high = (even + 1 - lo).astype(jnp.uint32) < span
    return jnp.where(low, LOW_ROW_BITS, 0) | jnp.where(high, HIGH_ROW_BITS, 0)


def table_window(num_entries: int) -> int:
    """Entries a tile copies of a flat block table of num_entries."""
    return min(TABLE_WINDOW, pl.cdiv(num_entries, TABLE_BLOCK) * TABLE_BLOCK)


class TableWindows:
    """Copies of a flat block table's windows into an SMEM ring: an entry's
    window is the table_window entries from the TABLE_BLOCK that holds it,
    or the last ones of the table."""

    def __init__(self, table, ring):
        num_entries = table.shape[0]
        self.table = table
        self.ring = ring
        self.size = table_window(num_entries)
        self.last_first = (
            pl.cdiv(num_entries, TABLE_BLOCK) * TABLE_BLOCK - self.size
        )

    def first(self, entry) -> jax.Array:
        """The first entry of entry's window."""
        return jnp.minimum(entry & ~(TABLE_BLOCK - 1), self.last_first)

    def copy(self, entry, ring_slot, sem):
        """The copy of entry's window into ring slot ring_slot."""
        first = pl.multiple_of(self.first(entry), TABLE_BLOCK)
        return pltpu.make_async_copy(
            self.table.at[pl.ds(first, self.size)],
            self.ring.at[pl.ds(ring_slot * self.size, self.size)],
            sem,
        )


class SwaTiles:
    """The copies and masks of the kernel's SWA tiles.

    swa_cache: (pages * page_size, HEAD_DIM) bf16 flat in HBM; swa_table: the
    flat (B * width,) block table in HBM; table_ring: (slots * num_tiles *
    table_window,) int32 SMEM; swa_ring: (slots * num_tiles * TILE_ROWS,
    HEAD_DIM) bf16 flat in VMEM.
    """

    def __init__(
        self,
        swa_cache,
        swa_table,
        table_ring,
        swa_ring,
        table_sems,
        chunk_sems,
        *,
        page_size: int,
        num_requests: int,
        num_tiles: int,
        swa_c2=None,
        full_table: bool = False,
    ):
        self.swa_cache = swa_cache
        self.packed = swa_cache.dtype == jnp.int32
        self.rows_per_token = 2 if self.packed else 1
        self.full_table = full_table
        self.table_entries = swa_table.shape[0]
        if full_table:
            self.windows = None
            self.table_ring_ro = pltpu.annotate(swa_table, no_store=True)
        else:
            self.windows = TableWindows(swa_table, table_ring)
            self.table_ring_ro = pltpu.annotate(table_ring, no_store=True)
        self.swa_ring = swa_ring
        self.swa_ring_dma = pltpu.annotate(swa_ring, no_hazard_no_deps=True)
        self.swa_c2 = swa_c2
        self.swa_c2_dma = (
            pltpu.annotate(swa_c2, no_hazard_no_deps=True)
            if swa_c2 is not None
            else None
        )
        self.tile_stride = TILE_ROWS // 2 if swa_c2 is not None else TILE_ROWS
        self.table_sems = table_sems
        self.chunk_sems = chunk_sems
        self.num_tiles = num_tiles
        self.page_size = page_size
        self.page_shift = page_size.bit_length() - 1
        self.table_width = (
            swa_table.shape[0]
            if self.packed
            else swa_table.shape[0] // num_requests
        )

    def page_entry(self, tile: Tile, position) -> jax.Array:
        """The flat table entry of the tile's request's page at position."""
        return tile.request * self.table_width + lax.shift_right_logical(
            position, self.page_shift
        )

    def first_entry(self, tile: Tile) -> jax.Array:
        """The first flat table entry of the tile's copied entries."""
        return self.windows.first(self.page_entry(tile, tile.first_position))

    def table_base(self, slot, index: int):
        return (slot * self.num_tiles + index) * self.windows.size

    def table_copy(self, tile: Tile, slot, index: int):
        return self.windows.copy(
            self.page_entry(tile, tile.first_position),
            slot * self.num_tiles + index,
            self.table_sems.at[slot],
        )

    def is_read(self, tile: Tile, chunk: int):
        """Whether the chunk holds a position of the tile's window."""
        start = tile.first_position + chunk * CHUNK_ROWS
        return (
            (tile.lo < tile.hi)
            & (start < tile.hi)
            & (start + CHUNK_ROWS > tile.lo)
        )

    def page(self, tile: Tile, table_slot, index: int, chunk: int):
        start = tile.first_position + chunk * CHUNK_ROWS
        if self.packed:
            origin = self.table_ring_ro[0, tile.request]
            offset = lax.shift_right_arithmetic(start - origin, self.page_shift)
            column = jnp.clip(offset, 0, self.table_width - 3)
            return self.table_ring_ro[2 + column, tile.request]
        if self.full_table:
            entry = jnp.clip(
                self.page_entry(tile, start), 0, self.table_entries - 1
            )
            return self.table_ring_ro[entry]
        entry = self.page_entry(tile, start) - self.first_entry(tile)
        entry = jnp.clip(entry, 0, self.windows.size - 1)
        return self.table_ring_ro[self.table_base(table_slot, index) + entry]

    def tile_row_base(self, slot, index: int):
        return (slot * self.num_tiles + index) * self.tile_stride

    def c2_row_base(self, slot, index: int):
        return (slot * self.num_tiles + index) * CHUNK_ROWS

    def chunk_dst(self, slot, index: int, chunk: int, *, dma: bool = False):
        if self.swa_c2 is not None and chunk == 2:
            return (
                self.swa_c2_dma if dma else self.swa_c2,
                self.c2_row_base(slot, index),
            )
        return (
            self.swa_ring_dma if dma else self.swa_ring,
            self.tile_row_base(slot, index) + chunk * CHUNK_ROWS,
        )

    def chunk_copy_to(
        self, tile: Tile, dst_ref, dst_row_base, chunk: int, page, sem
    ):
        row = (tile.first_position + chunk * CHUNK_ROWS) & (self.page_size - 1)
        src_row = pl.multiple_of(
            lax.shift_left(page, self.page_shift) + row, CHUNK_ROWS
        )
        dst_row = pl.multiple_of(dst_row_base + chunk * CHUNK_ROWS, CHUNK_ROWS)
        rows = CHUNK_ROWS * self.rows_per_token
        return pltpu.make_async_copy(
            self.swa_cache.at[pl.ds(src_row * self.rows_per_token, rows)],
            dst_ref.at[pl.ds(dst_row * self.rows_per_token, rows)],
            sem,
        )

    def start_compact(self, tile: Tile, slot, dst, live, *, trim: bool):
        """Read one window. Return packed rows if trimmed, else pages."""
        first = tile.first_position - self.table_ring_ro[0, tile.request]
        column = lax.shift_right_arithmetic(first, self.page_shift)
        rows = self.rows_per_token * CHUNK_ROWS
        if trim:
            return self.start_range(tile, slot, dst, live, column, rows)
        span = jnp.where(
            live & (tile.lo < tile.hi), tile.hi - tile.first_position, 0
        )
        count = lax.shift_right_logical(span + CHUNK_ROWS - 1, self.page_shift)
        for i in range(TILE_CHUNKS):
            col = jnp.clip(column + i, 0, self.table_width - 3)
            page = self.table_ring_ro[2 + col, tile.request]
            read = i < count
            length = pl.multiple_of(jnp.where(read, rows, 0), rows)
            source = pl.multiple_of(jnp.where(read, page * rows, 0), rows)
            target = pl.multiple_of((slot * TILE_CHUNKS + i) * rows, rows)
            pltpu.make_async_copy(
                self.swa_cache.at[pl.ds(source, length)],
                dst.at[pl.ds(target, length)],
                self.chunk_sems.at[slot],
            ).start()
        return count

    def start_range(self, tile: Tile, slot, dst, live, column, rows):
        """Read the aligned intersection with each page at its original offset.

        Four tokens fill eight packed rows. The mask still covers the whole
        tile, including any stale rows we skip at either end of the window.
        """
        assert self.packed and self.rows_per_token == 2
        align = NUM_SUBLANES // self.rows_per_token
        lo = tile.lo - tile.first_position
        start = pl.multiple_of(
            (lo & -align) * self.rows_per_token, NUM_SUBLANES
        )
        hi = tile.hi - tile.first_position
        end = pl.multiple_of(
            ((hi + align - 1) & -align) * self.rows_per_token, NUM_SUBLANES
        )
        stop = pl.multiple_of(
            jnp.where(live & (tile.lo < tile.hi), end, start), NUM_SUBLANES
        )

        def copy_range(page, skip, target, length):
            source = pl.multiple_of(page * rows + skip, NUM_SUBLANES)
            pltpu.make_async_copy(
                self.swa_cache.at[pl.ds(source, length)],
                dst.at[pl.ds(target, length)],
                self.chunk_sems.at[slot],
            ).start()

        for i in range(TILE_CHUNKS):
            col = jnp.clip(column + i, 0, self.table_width - 3)
            page = self.table_ring_ro[2 + col, tile.request]
            skip = start if i == 0 else 0
            length = pl.multiple_of(
                jnp.clip(stop - i * rows, 0, rows) - skip, NUM_SUBLANES
            )
            target = pl.multiple_of(
                (slot * TILE_CHUNKS + i) * rows + skip, NUM_SUBLANES
            )

            pl.when(length > 0)(
                functools.partial(copy_range, page, skip, target, length)
            )

        return stop - start

    def start_chunks(
        self,
        tile: Tile,
        table_slot,
        slot,
        index: int,
        is_needed,
        num_chunks: int = TILE_CHUNKS,
        *,
        static_size: bool = False,
        static_first: bool = False,
        batch_lookups: bool = False,
        step_live=None,
    ):
        """Starts the tile's chunk copies that it reads, if is_needed; returns
        the number of chunks started."""
        has_win = is_needed & (tile.lo < tile.hi)
        fp = tile.first_position
        base_entry = jnp.maximum(self.page_entry(tile, fp), 0)
        tile_dst_base = self.tile_row_base(slot, index)
        sem = self.chunk_sems.at[slot]
        same_page = self.page_size == CHUNK_ROWS
        if not self.full_table:
            first_ent = self.windows.first(base_entry)
            tbase = self.table_base(table_slot, index)
            off0 = base_entry - first_ent
            max_ent = self.windows.size - 1
        else:
            first_ent = tbase = off0 = 0
            max_ent = self.table_entries - 1
        if step_live is not None and (static_size or static_first):
            static_rows = pl.multiple_of(
                jnp.where(step_live, CHUNK_ROWS, 0), CHUNK_ROWS
            )
            static_inc = step_live.astype(jnp.int32)
        else:
            static_rows = CHUNK_ROWS
            static_inc = jnp.int32(1)
        copies = [] if batch_lookups else None
        started = jnp.int32(0)
        for chunk in range(num_chunks):
            start = fp + chunk * CHUNK_ROWS
            read = has_win if chunk == 0 else has_win & (start < tile.hi)
            if self.full_table:
                if same_page:
                    ent = jnp.minimum(base_entry + chunk, max_ent)
                else:
                    ent = jnp.clip(self.page_entry(tile, start), 0, max_ent)
                page = self.table_ring_ro[ent]
            else:
                if same_page:
                    ent = jnp.minimum(off0 + chunk, max_ent)
                else:
                    ent = jnp.clip(
                        self.page_entry(tile, start) - first_ent, 0, max_ent
                    )
                page = self.table_ring_ro[tbase + ent]
            if same_page:
                src_raw = lax.shift_left(page, self.page_shift)
            else:
                row = start & (self.page_size - 1)
                src_raw = lax.shift_left(page, self.page_shift) + row
            src_row = pl.multiple_of(jnp.where(read, src_raw, 0), CHUNK_ROWS)
            if self.swa_c2 is not None and chunk == 2:
                dst_ref = self.swa_c2_dma
                dst_row = pl.multiple_of(
                    self.c2_row_base(slot, index), CHUNK_ROWS
                )
            else:
                dst_ref = self.swa_ring_dma
                dst_row = pl.multiple_of(
                    tile_dst_base + chunk * CHUNK_ROWS, CHUNK_ROWS
                )
            if static_size or (static_first and chunk == 0):
                copy = pltpu.make_async_copy(
                    self.swa_cache.at[pl.ds(src_row, static_rows)],
                    dst_ref.at[pl.ds(dst_row, static_rows)],
                    sem,
                )
                started = started + static_inc
            else:
                rows = pl.multiple_of(
                    jnp.where(read, CHUNK_ROWS, 0), CHUNK_ROWS
                )
                copy = pltpu.make_async_copy(
                    self.swa_cache.at[pl.ds(src_row, rows)],
                    dst_ref.at[pl.ds(dst_row, rows)],
                    sem,
                )
                started = started + read.astype(jnp.int32)
            if batch_lookups:
                copies.append(copy)
            else:
                copy.start()
        if batch_lookups:
            for copy in copies:
                copy.start()
        return started

    def start_chunk_c2(
        self,
        tile: Tile,
        table_slot,
        slot,
        index,
        is_needed,
        sem,
    ):
        """Starts the predicated chunk-2 DMA into swa_c2 on sem; returns
        1 if started else 0."""
        start = tile.first_position + 2 * CHUNK_ROWS
        read = is_needed & (tile.lo < tile.hi) & (start < tile.hi)
        page = self.page(tile, table_slot, index, 2)
        row = start & (self.page_size - 1)
        src_row = pl.multiple_of(
            jnp.where(read, lax.shift_left(page, self.page_shift) + row, 0),
            CHUNK_ROWS,
        )
        dst_row = pl.multiple_of(self.c2_row_base(slot, index), CHUNK_ROWS)
        rows = pl.multiple_of(jnp.where(read, CHUNK_ROWS, 0), CHUNK_ROWS)
        pltpu.make_async_copy(
            self.swa_cache.at[pl.ds(src_row, rows)],
            self.swa_c2_dma.at[pl.ds(dst_row, rows)],
            sem,
        ).start()
        return read.astype(jnp.int32)

    def wait_chunks(
        self,
        tile: Tile,
        slot,
        index: int,
        is_needed,
        num_chunks: int = TILE_CHUNKS,
        *,
        static_size: bool = False,
    ) -> None:
        for chunk in range(num_chunks):
            dst_ref, dst_row = self.chunk_dst(slot, index, chunk, dma=False)
            row = (tile.first_position + chunk * CHUNK_ROWS) & (
                self.page_size - 1
            )
            copy = pltpu.make_async_copy(
                self.swa_cache.at[
                    pl.ds(pl.multiple_of(row, CHUNK_ROWS), CHUNK_ROWS)
                ],
                dst_ref.at[
                    pl.ds(pl.multiple_of(dst_row, CHUNK_ROWS), CHUNK_ROWS)
                ],
                self.chunk_sems.at[slot],
            )
            if static_size:
                copy.wait()
            else:
                pl.when(is_needed & self.is_read(tile, chunk))(copy.wait)

    def mask_chunk_from(
        self, tile: Tile, src_ref, src_row_base, slot, index: int, chunk: int
    ) -> None:
        """Masks one chunk from src_ref into swa_ring[slot, index]."""
        dst_base = self.tile_row_base(slot, index)
        span = jnp.maximum(tile.hi - tile.lo, 0).astype(jnp.uint32)
        bits = chunk_row_bits(
            tile.first_position + chunk * CHUNK_ROWS, tile.lo, span
        )
        src_rows = pl.ds(
            pl.multiple_of(src_row_base + chunk * CHUNK_ROWS, CHUNK_ROWS),
            CHUNK_ROWS,
        )
        dst_rows = pl.ds(
            pl.multiple_of(dst_base + chunk * CHUNK_ROWS, CHUNK_ROWS),
            CHUNK_ROWS,
        )
        for col in range(0, HEAD_DIM, NUM_LANES):
            cols = pl.ds(col, NUM_LANES)
            words = pltpu.bitcast(src_ref[src_rows, cols], jnp.int32)
            self.swa_ring[dst_rows, cols] = pltpu.bitcast(
                words & bits, jnp.bfloat16
            )

    def mask_chunk(self, tile: Tile, slot, index: int, chunk: int) -> None:
        """Zeroes one chunk's rows outside the tile's window in place."""
        self.mask_chunk_from(
            tile,
            self.swa_ring,
            self.tile_row_base(slot, index),
            slot,
            index,
            chunk,
        )

    def mask_from(
        self,
        tile: Tile,
        src_ref,
        src_row_base,
        slot,
        index: int,
        *,
        rows=TILE_ROWS,
    ) -> None:
        """Masks all chunks of tile from src_ref into swa_ring[slot, index]."""
        if self.packed:
            # All pages in the tile belong to one request. Mask the paired
            # rows before bitcasting so an unused NaN is never a matrix input.
            count = TILE_ROWS * self.rows_per_token
            start = pl.multiple_of(src_row_base * self.rows_per_token, count)
            first = tile.first_position
            if rows < TILE_ROWS:
                first = verify_window_origin(tile)
                start += pl.multiple_of(
                    (first - tile.first_position) * self.rows_per_token,
                    BF16_TILE_ROWS * self.rows_per_token,
                )
            even = first + 2 * jnp.arange(rows // 2, dtype=jnp.int32)
            lo, hi = tile.lo, tile.hi
            mask = jnp.where((lo <= even) & (even < hi), LOW_ROW_BITS, 0)
            mask |= jnp.where(
                (lo <= even + 1) & (even + 1 < hi), HIGH_ROW_BITS, 0
            )
            dst_base = pl.multiple_of(
                self.tile_row_base(slot, index), TILE_ROWS
            )
            # Consecutive INT32 rows are different columns of the same
            # token pair. Strided loads place pairs on consecutive sublanes.
            strips = HEAD_DIM // NUM_LANES
            for strip in range(strips):
                packed = src_ref[pl.ds(start + strip, rows // 2, stride=strips)]
                self.swa_ring[
                    pl.ds(dst_base, rows),
                    pl.ds(strip * NUM_LANES, NUM_LANES),
                ] = pltpu.bitcast(packed & mask[:, None], jnp.bfloat16)
            return
        for chunk in range(TILE_CHUNKS):
            self.mask_chunk_from(
                tile, src_ref, src_row_base, slot, index, chunk
            )

    def fast_mask_folded_c0_c2(self, tile: Tile, slot, index: int) -> None:
        """Fast-path fold of chunk 0 and chunk 2 for a full default window
        (hi - lo == NUM_LANES): rows >= (lo & 63) come from chunk 0, rows
        < (lo & 63) from chunk 2 via a single vsel; NaN-safe on cut == 0 and
        leaves chunk 0 untouched when lo == 0 (short window fallback)."""
        cut = tile.lo & (CHUNK_ROWS - 1)
        row = lax.broadcasted_iota(jnp.int32, (CHUNK_ROWS, NUM_LANES), 0)
        from_c0 = row >= cut
        c0_rows = pl.ds(
            pl.multiple_of(self.tile_row_base(slot, index), CHUNK_ROWS),
            CHUNK_ROWS,
        )
        c2_rows = pl.ds(
            pl.multiple_of(self.c2_row_base(slot, index), CHUNK_ROWS),
            CHUNK_ROWS,
        )
        for col in range(0, HEAD_DIM, NUM_LANES):
            cols = pl.ds(col, NUM_LANES)
            self.swa_ring[c0_rows, cols] = jnp.where(
                from_c0,
                self.swa_ring[c0_rows, cols],
                self.swa_c2[c2_rows, cols],
            )

    def mask_folded_c0_c2(self, tile: Tile, slot, index: int) -> None:
        """Merges in-window rows of chunk 0 (swa_ring[0:64]) and chunk 2
        (swa_c2[0:64]) into swa_ring[0:64] via bitwise mask-OR (100% disjoint
        when hi - lo <= 128, NaN-safe on masked halves)."""
        span = jnp.maximum(tile.hi - tile.lo, 0).astype(jnp.uint32)
        bits0 = chunk_row_bits(tile.first_position, tile.lo, span)
        bits2 = chunk_row_bits(tile.first_position + NUM_LANES, tile.lo, span)
        c0_rows = pl.ds(
            pl.multiple_of(self.tile_row_base(slot, index), CHUNK_ROWS),
            CHUNK_ROWS,
        )
        c2_rows = pl.ds(
            pl.multiple_of(self.c2_row_base(slot, index), CHUNK_ROWS),
            CHUNK_ROWS,
        )
        for col in range(0, HEAD_DIM, NUM_LANES):
            cols = pl.ds(col, NUM_LANES)
            w0 = pltpu.bitcast(self.swa_ring[c0_rows, cols], jnp.int32)
            w2 = pltpu.bitcast(self.swa_c2[c2_rows, cols], jnp.int32)
            self.swa_ring[c0_rows, cols] = pltpu.bitcast(
                (w0 & bits0) | (w2 & bits2), jnp.bfloat16
            )

    def mask(
        self,
        tile: Tile,
        slot,
        index: int,
        num_chunks: int = TILE_CHUNKS,
        *,
        is_needed=True,
    ) -> None:
        """Zeroes the tile's rows outside its window, on the int32 view of
        row pairs (low half the even row). With swa_c2 (paired 128-row tiles),
        folds chunks 0 and 2 into chunk 0 and masks chunk 1 in place. When
        is_needed is False (unused padding slot), zeroes the entire tile so an
        odd paired slot can never leak uncopied VMEM NaNs into its live partner.
        """
        if is_needed is not True:
            tile = tile._replace(hi=jnp.where(is_needed, tile.hi, tile.lo))
        if self.swa_c2 is not None:
            self.mask_folded_c0_c2(tile, slot, index)
            self.mask_chunk(tile, slot, index, 1)
            return
        for chunk in range(num_chunks):
            self.mask_chunk(tile, slot, index, chunk)
