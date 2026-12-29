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

"""SparseCore union of the top-k selections of each run of tokens: the
positions any of its tokens selects, once each, each token's membership
bitmap over the union, the bits of the union indices of the positions it
selects, and the union's metadata row for the gather of its positions;
alone, or in one call between the top-k that selects the rows and the
gather of the unions' positions."""

import functools
import math
from typing import NamedTuple

import jax
import jax.numpy as jnp
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu, tpu_sc as plsc

from flywheel_tpu.core.tpu import NUM_LANES
from flywheel_tpu.sparse_attention.dsa.kernels.gather import (
    CHUNK_EMPTY_TOKENS,
    CHUNK_SLOTS,
    CHUNK_WORDS,
    META_POSITION,
    META_SLOTS,
    META_TABLE_OFFSET,
    META_WORDS,
    UNUSED_INDEX,
    RopeStream,
    SparseCorePlan,
    gather_compiler_params,
    gather_plan,
    sparse_core_barrier,
    sparse_core_mesh,
)
from flywheel_tpu.sparse_attention.dsa.kernels.masked_dense import (
    SLAB_POSITIONS,
    bitmap_rows,
    clear_bitmap,
    set_bitmap_bits,
    wait_last_copies,
)
from flywheel_tpu.sparse_attention.dsa.kernels.union_attention import (
    HEADER_FIRST_UNION,
    HEADER_LAST_UNION,
    HEADER_ROW,
    HEADER_WORDS,
    ROW_FIRST_ROW,
    ROW_FIRST_TOKEN,
    ROW_NEXT_UNION,
    ROW_NUM_PERIODS,
    ROW_NUM_TOKENS,
    ROW_SIZE,
    ROW_WORDS,
    union_periods,
)
from flywheel_tpu.topk.kernels.sparse_core_topk import (
    TopkGeometry,
    check_vmem as check_topk_vmem,
    scratch_types as topk_scratch_types,
    sparse_core_vmem_words,
    topk_worker,
    worker_major_rows,
)

# Lanes of a union's row: its first token's call row, its tokens (consecutive,
# in one request), that token's position, its index row (negative: in the
# previous indices), its previous-indices row and its block-table offset.
UNION_WORDS = 16
UNION_FIRST_TOKEN = 0
UNION_NUM_TOKENS = 1
UNION_FIRST_POSITION = 2
UNION_INDEX_ROW = 3
UNION_PREVIOUS_ROW = 4
UNION_TABLE_OFFSET = 5
# Lane of a chunk's count row: the unions it unites, its first ones. The
# union table holds a block per chunk: its count row, then its union rows.
COUNT_UNIONS = 0
# Lane of the call's chunk row: the first word of its chunk's block.
CHUNK_BLOCK_WORD = 0
# Rows of the call rows' scratch: the schedule header and the gather's chunk
# row.
CALL_SCHEDULE_HEADER = 0
CALL_GATHER_ROW = 1
NUM_CALL_ROWS = 2
# Note (david): a union's positions leave in copies of UNION_PAGE slots, so
# its row holds whole pages.
UNION_PAGE = 256
# Note (david): the gather reads a union's positions in whole chunks, so the
# slots through the end of its last chunk hold UNUSED_INDEX.
UNION_FILL_SLOTS = CHUNK_SLOTS
NUM_INDEX_BUFFERS = 2
NUM_TOKEN_BITMAPS = 2
# Note (deepolar): the union's DMA semaphores in one flat array, one for the
# union copies: the top-k, union and gather call holds every phase's
# semaphores at once, which one unused semaphore put past v6e's 128 bytes
# of SparseCore sync flags.
SEM_INDEX = 0
SEM_BITMAP = SEM_INDEX + NUM_INDEX_BUFFERS
SEM_UNION = SEM_BITMAP + NUM_TOKEN_BITMAPS
NUM_UNION_SEMS = SEM_UNION + 1
UNION_UNROLL = 4
TOPK_UNION_GATHER = "dsa_topk_union_gather"
# Note (david): the phases of the top-k, union and gather call run one after
# another, so their VMEM buffers share one pool, views of its rows of
# POOL_WIDTH words, a DMA granule; the allocator gives each scope of a
# kernel its own memory.
POOL_WIDTH = 8


def num_union_workers() -> int:
    """The union kernel's workers: every subcore of every SparseCore."""
    sparse_core = pltpu.get_tpu_info().sparse_core
    return sparse_core.num_cores * sparse_core.num_subcores


def padded_union_slots(num_slots: int) -> int:
    """A chunk's union rows in the table: its slots padded to a multiple of
    the workers, as a worker loads a whole run of rows."""
    num_workers = num_union_workers()
    return pl.cdiv(num_slots, num_workers) * num_workers


def schedule_rows(num_unions: int) -> int:
    """Rows of a schedule of num_unions unions: the header and a row per
    union."""
    return HEADER_ROW + 1 + num_unions


def union_scratch_shapes(
    num_unions: int,
    union_tokens: int,
    top_k: int,
    union_slots: int,
    num_slabs: int,
    max_seqlen_k: int,
    num_index_buffers: int = NUM_INDEX_BUFFERS,
) -> tuple[tuple[int, ...], ...]:
    """The int32 VMEM scratch shapes in union_kernel argument order."""
    lanes = pltpu.get_tpu_info().sparse_core.num_lanes
    unions_per_worker = pl.cdiv(num_unions, num_union_workers())
    return (
        (unions_per_worker * UNION_WORDS,),
        (num_index_buffers, union_tokens, top_k),
        (NUM_TOKEN_BITMAPS, bitmap_rows(num_slabs), NUM_LANES),
        (pl.cdiv(max_seqlen_k, lanes) * lanes,),
        (union_slots,),
        (unions_per_worker, META_WORDS),
        (unions_per_worker, ROW_WORDS),
        (NUM_CALL_ROWS, UNION_WORDS),
    )


def union_vmem_words(
    num_unions: int,
    union_tokens: int,
    top_k: int,
    union_slots: int,
    num_slabs: int,
    max_seqlen_k: int,
    num_index_buffers: int = NUM_INDEX_BUFFERS,
) -> int:
    """Subcore VMEM words of the union kernel's scratch."""
    shapes = union_scratch_shapes(
        num_unions,
        union_tokens,
        top_k,
        union_slots,
        num_slabs,
        max_seqlen_k,
        num_index_buffers,
    )
    return sum(math.prod(shape) for shape in shapes)


def union_index_buffers(*sizes: int) -> int:
    """The union kernel's index buffers at the sizes union_vmem_words takes:
    NUM_INDEX_BUFFERS, or one where they do not fit a subcore's VMEM."""
    # Note (deepolar): a v6e subcore holds 64K words, which the second index
    # buffer passes at 16K positions and top_k 2048. With one, the next
    # union's index rows load after the union instead of under it. The
    # routing rule (union_fits) still prices NUM_INDEX_BUFFERS.
    if union_vmem_words(*sizes) <= sparse_core_vmem_words():
        return NUM_INDEX_BUFFERS
    return 1


def lane_vector(lane: jax.Array, words: dict[int, jax.Array]) -> jax.Array:
    """A vector of the given words at their lanes, zeros elsewhere."""
    vector = jnp.zeros_like(lane)
    for index, word in words.items():
        vector = jnp.where(lane == index, word, vector)
    return vector


def meta_vector(
    lane: jax.Array,
    table_offset: jax.Array,
    last_position: jax.Array,
    num_slots: jax.Array,
) -> jax.Array:
    """The first lanes of a gather metadata row."""
    return jnp.where(
        lane == META_TABLE_OFFSET,
        table_offset,
        jnp.where(
            lane == META_POSITION,
            last_position,
            jnp.where(lane == META_SLOTS, num_slots, 0),
        ),
    )


def union_kernel(
    indices_hbm: jax.Array,
    previous_indices_hbm: jax.Array,
    unions_hbm: jax.Array,
    chunk_hbm: jax.Array,
    union_hbm: jax.Array,
    meta_hbm: jax.Array,
    bitmap_hbm: jax.Array,
    schedule_hbm: jax.Array,
    gather_row_hbm: jax.Array,
    union_row_vmem: jax.Array,
    index_vmem: jax.Array,
    bitmap_vmem: jax.Array,
    owner_vmem: jax.Array,
    union_vmem: jax.Array,
    meta_vmem: jax.Array,
    schedule_vmem: jax.Array,
    call_vmem: jax.Array,
    sems: jax.Array,
    *,
    top_k: int,
    num_slabs: int,
    num_slots: int,
    num_subcores: int,
    num_lanes: int,
) -> None:
    """Split the chunk's unions evenly across workers and store their rows.

    Each selected position is marked with -(token + 1) for the first token
    that selects it. Walk the tokens in order and replace each mark with a
    union index on its first visit. This preserves selection order and never
    reads owner_vmem before writing it.

    A token's slot is used as the gather reads it: its index in [0, the
    token's position] and the slot not past that position. Its bitmap holds
    the bit of each union index it selects (set_bitmap_bits).
    """

    def read_row_word(row_hbm, word):
        pltpu.sync_copy(row_hbm, union_row_vmem.at[pl.ds(0, UNION_WORDS)])
        return union_row_vmem[pl.ds(0, num_lanes)][word]

    num_workers = num_union_workers()
    worker = lax.axis_index("core") * num_subcores + lax.axis_index("subcore")
    block_word = read_row_word(chunk_hbm, CHUNK_BLOCK_WORD)
    num_unions = read_row_word(
        unions_hbm.at[pl.ds(block_word, UNION_WORDS)], COUNT_UNIONS
    )
    lane = lax.broadcasted_iota(jnp.int32, (num_lanes,), 0)

    @pl.when(worker == 0)
    def store_call_rows():
        """The schedule's header and the gather's chunk row of the call's
        num_unions unions out of num_slots: the gather skips the slots past
        them."""
        rows = {
            CALL_SCHEDULE_HEADER: {
                HEADER_FIRST_UNION: jnp.where(num_unions > 0, 0, num_slots),
                HEADER_LAST_UNION: num_unions - 1,
            },
            CALL_GATHER_ROW: {CHUNK_EMPTY_TOKENS: num_slots - num_unions},
        }
        for row, words in rows.items():
            vector = lane_vector(lane, words)
            for word in range(0, UNION_WORDS, num_lanes):
                call_vmem[row, pl.ds(word, num_lanes)] = (
                    vector if word == 0 else jnp.zeros_like(vector)
                )
        pltpu.sync_copy(
            call_vmem.at[CALL_SCHEDULE_HEADER],
            schedule_hbm.at[HEADER_ROW, pl.ds(0, HEADER_WORDS)],
        )
        pltpu.sync_copy(
            call_vmem.at[CALL_GATHER_ROW, pl.ds(0, CHUNK_WORDS)],
            gather_row_hbm,
        )

    per_worker = (num_unions + num_workers - 1) // num_workers
    first_word = block_word + UNION_WORDS
    first_union = worker * per_worker
    union_slots = union_vmem.shape[0]
    rows_per_token = bitmap_vmem.shape[1]
    num_vectors = top_k // num_lanes
    num_index_buffers = index_vmem.shape[0]
    # Note (deepolar): on chips without MXU accumulators (v6e) a worker
    # waits each of its copies right after it starts it. On jax 0.11.2 +
    # libtpu 0.0.50, a v6e SparseCore with a union's copies in flight
    # halted at random while the union attention loaded HBM. v7x keeps
    # its copies in flight.
    waits_each_copy = not pltpu.get_tpu_info().num_accumulators

    def row_vector(local_union) -> jax.Array:
        return union_row_vmem[pl.ds(local_union * UNION_WORDS, num_lanes)]

    def union_row(local_union):
        """(first token, tokens, first position) of the worker's union."""
        row = row_vector(local_union)
        return (
            row[UNION_FIRST_TOKEN],
            row[UNION_NUM_TOKENS],
            row[UNION_FIRST_POSITION],
        )

    def index_copy(source, row, buffer, token):
        return pltpu.make_async_copy(
            source.at[row],
            index_vmem.at[buffer, token],
            sems.at[SEM_INDEX + buffer],
        )

    def index_copies(local_union, *, is_start: bool) -> None:
        """Starts, or waits, the copies of the union's index rows: a token's
        row from the indices, or from the previous indices before them."""
        row = row_vector(local_union)
        num_tokens = row[UNION_NUM_TOKENS]
        buffer = lax.rem(local_union, num_index_buffers)

        @pl.loop(0, num_tokens)
        def _token(token):
            if not is_start:
                if not waits_each_copy:
                    index_copy(indices_hbm, 0, buffer, token).wait()
                return
            index_row = row[UNION_INDEX_ROW] + token
            pl.when(index_row >= 0)(
                index_copy(indices_hbm, index_row, buffer, token).start
            )
            pl.when(index_row < 0)(
                index_copy(
                    previous_indices_hbm,
                    row[UNION_PREVIOUS_ROW] + token,
                    buffer,
                    token,
                ).start
            )
            if waits_each_copy:
                index_copy(indices_hbm, 0, buffer, token).wait()

    def bitmap_copy(token_row, slot):
        rows = rows_per_token
        return pltpu.make_async_copy(
            bitmap_vmem.at[slot],
            bitmap_hbm.at[pl.ds(token_row * rows, rows)],
            sems.at[SEM_BITMAP + slot],
        )

    def union_copy(local_union, page):
        first_slot = (first_union + local_union) * union_slots
        return pltpu.make_async_copy(
            union_vmem.at[pl.ds(page * UNION_PAGE, UNION_PAGE)],
            union_hbm.at[pl.ds(first_slot + page * UNION_PAGE, UNION_PAGE)],
            sems.at[SEM_UNION],
        )

    def selected(buffer, token, vector, position):
        """(index, is_used) of a vector of the token's slots; an unused
        slot's index reads as 0."""
        index = index_vmem[buffer, token, pl.ds(vector * num_lanes, num_lanes)]
        slot = vector * num_lanes + lane
        is_used = (index >= 0) & (index <= position) & (slot <= position)
        return jnp.where(is_used, index, 0), is_used

    def mark_owners(buffer, num_tokens, first_position):
        """Each selected position's mark: the union's last token marks
        first, so the first token that selects it marks it last."""

        @pl.loop(0, num_tokens)
        def _token(step):
            token = num_tokens - 1 - step
            mark = jnp.full((num_lanes,), -1 - token, jnp.int32)

            @plsc.parallel_loop(0, num_vectors, unroll=UNION_UNROLL)
            def _vector(vector):
                index, is_used = selected(
                    buffer, token, vector, first_position + token
                )
                plsc.store_scatter(owner_vmem, [index], mark, mask=is_used)

    def assign_union_indices(buffer, token, position, size, slot):
        """The token's first selections take union indices from size on, and
        its bitmap goes to bitmap_vmem's slot; returns the union's new size.
        A token's used indices are distinct, so its vectors touch distinct
        owner words."""
        clear_bitmap(bitmap_vmem, slot, num_slabs, num_lanes)

        def _vector(vector, size):
            index, is_used = selected(buffer, token, vector, position)
            owner = plsc.load_gather(owner_vmem, [index])
            is_first = is_used & (owner == -1 - token)
            union_index = size + plsc.cumsum(is_first.astype(jnp.int32)) - 1
            plsc.store_scatter(owner_vmem, [index], union_index, mask=is_first)
            plsc.store_compressed(
                union_vmem.at[pl.ds(size, num_lanes)],
                index,
                mask=is_first,
            )
            member = jnp.where(is_first, union_index, owner)
            set_bitmap_bits(bitmap_vmem.at[slot], member, is_used)
            return size + plsc.all_reduce_population_count(is_first)[0]

        return plsc.parallel_loop(
            0, num_vectors, unroll=UNION_UNROLL, carry=size
        )(_vector)

    def unite(local_union, buffer, num_issued):
        """The union's positions and its tokens' bitmaps, each token's
        leaving as it is done; returns (union size, bitmaps issued)."""
        first_token, num_tokens, first_position = union_row(local_union)

        def _token(token, carry):
            size, num_issued = carry
            slot = lax.rem(num_issued, NUM_TOKEN_BITMAPS)
            if not waits_each_copy:
                pl.when(num_issued >= NUM_TOKEN_BITMAPS)(
                    bitmap_copy(first_token, slot).wait
                )
            size = assign_union_indices(
                buffer, token, first_position + token, size, slot
            )
            copy = bitmap_copy(first_token + token, slot)
            copy.start()
            if waits_each_copy:
                copy.wait()
            return size, num_issued + 1

        return lax.fori_loop(0, num_tokens, _token, (jnp.int32(0), num_issued))

    def finish_union(local_union, size):
        """UNUSED_INDEX after the union's positions, their copy out and the
        union's metadata row: the gather fills its size's slots, each one's
        position at most its last token's; returns the pages in flight."""
        unused = jnp.full((num_lanes,), UNUSED_INDEX, jnp.int32)
        for slot in range(0, UNION_FILL_SLOTS, num_lanes):
            union_vmem[pl.ds(size + slot, num_lanes)] = unused
        num_pages = (size + UNION_FILL_SLOTS + UNION_PAGE - 1) // UNION_PAGE

        @pl.loop(0, num_pages)
        def _page(page):
            copy = union_copy(local_union, page)
            copy.start()
            if waits_each_copy:
                copy.wait()

        row = row_vector(local_union)
        num_tokens = row[UNION_NUM_TOKENS]
        last_position = jnp.where(
            num_tokens > 0, row[UNION_FIRST_POSITION] + num_tokens - 1, -1
        )
        meta = meta_vector(lane, row[UNION_TABLE_OFFSET], last_position, size)
        union = first_union + local_union
        schedule = lane_vector(
            lane,
            {
                ROW_FIRST_TOKEN: row[UNION_FIRST_TOKEN],
                ROW_NUM_TOKENS: num_tokens,
                ROW_SIZE: size,
                ROW_FIRST_ROW: union * union_slots,
                ROW_NUM_PERIODS: union_periods(num_tokens, size),
                ROW_NEXT_UNION: jnp.where(
                    union + 1 < num_unions, union + 1, num_slots
                ),
            },
        )
        for word in range(0, META_WORDS, num_lanes):
            meta_vmem[local_union, pl.ds(word, num_lanes)] = (
                meta if word == 0 else jnp.zeros_like(meta)
            )
        for word in range(0, ROW_WORDS, num_lanes):
            schedule_vmem[local_union, pl.ds(word, num_lanes)] = (
                schedule if word == 0 else jnp.zeros_like(schedule)
            )
        return num_pages

    def wait_union(num_pages):
        if waits_each_copy:
            return

        @pl.loop(0, num_pages)
        def _page(page):
            union_copy(0, page).wait()

    def load_rows() -> None:
        """Loads the union rows from the worker's first on."""
        pltpu.sync_copy(
            unions_hbm.at[
                pl.ds(
                    first_word + first_union * UNION_WORDS,
                    union_row_vmem.shape[0],
                )
            ],
            union_row_vmem,
        )

    def run_union(local_union, carry):
        num_issued, num_pages = carry
        _, num_tokens, first_position = union_row(local_union)
        buffer = lax.rem(local_union, num_index_buffers)
        start_next = functools.partial(
            pl.when(local_union + 1 < num_local),
            functools.partial(index_copies, local_union + 1, is_start=True),
        )
        if num_index_buffers > 1:
            start_next()
        index_copies(local_union, is_start=False)
        mark_owners(buffer, num_tokens, first_position)
        # Note (david): the union stage is free once the union before's
        # pages have left; they leave while this union marks.
        wait_union(num_pages)
        size, num_issued = unite(local_union, buffer, num_issued)
        if num_index_buffers == 1:
            start_next()
        return num_issued, finish_union(local_union, size)

    load_rows()
    num_local = jnp.clip(num_unions - first_union, 0, per_worker)

    @pl.when(num_local > 0)
    def _unite():
        """Unites the worker's first num_local unions and stores their
        metadata and schedule rows."""
        index_copies(0, is_start=True)
        num_issued, num_pages = lax.fori_loop(
            0,
            num_local,
            run_union,
            (jnp.int32(0), jnp.int32(0)),
        )
        wait_union(num_pages)
        if not waits_each_copy:
            wait_last_copies(
                num_issued,
                NUM_TOKEN_BITMAPS,
                lambda issued: bitmap_copy(
                    0, lax.rem(issued, NUM_TOKEN_BITMAPS)
                ).wait(),
            )

        @pl.loop(0, num_local)
        def _store(local_union):
            union = first_union + local_union
            pltpu.sync_copy(
                meta_vmem.at[local_union],
                meta_hbm.at[union],
            )
            pltpu.sync_copy(
                schedule_vmem.at[local_union],
                schedule_hbm.at[HEADER_ROW + 1 + union, pl.ds(0, ROW_WORDS)],
            )


class UnionShape(NamedTuple):
    """Static sizes of one chunk's union: the call's tokens, a union's most
    tokens, slots of a union's row (whole UNION_PAGE, at least union_tokens
    * top_k + UNION_FILL_SLOTS), a bitmap's slabs, the positions' bound and
    the chunk's slots, the unions of its schedule."""

    num_tokens: int
    union_tokens: int
    union_slots: int
    num_slabs: int
    max_seqlen_k: int
    num_slots: int


def union_plan(
    table_words: int, top_k: int, shape: UnionShape
) -> SparseCorePlan:
    """The union of one chunk of a union table of table_words words, top_k
    selected positions a token, on this chip's SparseCores."""
    slots = padded_union_slots(shape.num_slots)
    check_union_operands(
        table_words % ((1 + slots) * UNION_WORDS),
        slots,
        top_k,
        shape.union_tokens,
        shape.union_slots,
        shape.num_slabs,
        shape.max_seqlen_k,
    )
    sizes = (
        slots,
        shape.union_tokens,
        top_k,
        shape.union_slots,
        shape.num_slabs,
        shape.max_seqlen_k,
    )
    scratch_shapes = union_scratch_shapes(*sizes, union_index_buffers(*sizes))
    sparse_core = pltpu.get_tpu_info().sparse_core
    body = functools.partial(
        union_kernel,
        top_k=top_k,
        num_slabs=shape.num_slabs,
        num_slots=shape.num_slots,
        num_subcores=sparse_core.num_subcores,
        num_lanes=sparse_core.num_lanes,
    )
    out_type = union_out_types(
        slots, shape.union_slots, shape.num_tokens, shape.num_slabs
    )
    scratch_types = (
        *(pltpu.VMEM(scratch, jnp.int32) for scratch in scratch_shapes),
        pltpu.SemaphoreType.DMA((NUM_UNION_SEMS,)),
    )
    return SparseCorePlan(body, out_type, scratch_types)


def dsa_union_pallas(
    indices: jax.Array,
    previous_indices: jax.Array,
    unions: jax.Array,
    chunk_row: jax.Array,
    *,
    shape: UnionShape,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    """One chunk's union on the SparseCores.

    Args:
      indices: (R, top_k) int32 positions within each token's request, of
        the rows UNION_INDEX_ROW names; a token's used indices distinct and
        below shape.max_seqlen_k, top_k a multiple of the SparseCore's
        lanes.
      previous_indices: (R', top_k) int32 rows UNION_PREVIOUS_ROW names, for
        a token whose UNION_INDEX_ROW is negative.
      unions: the union table: per chunk a count row (lane COUNT_UNIONS) and
        padded_union_slots(shape.num_slots) union rows, the ones with tokens
        first.
      chunk_row: (UNION_WORDS,) int32, lane CHUNK_BLOCK_WORD the chunk's
        first word in the table.
      shape: the union's static sizes.

    Returns:
      (union, meta, bitmap, schedule, gather_row): each union's positions in
      its row, UNUSED_INDEX through UNION_FILL_SLOTS after them; the gather's
      metadata rows; the tokens' bitmaps over their union; the attention's
      schedule rows; the gather's chunk row, past the unions' slots empty.
    """
    plan = union_plan(unions.shape[0], indices.shape[1], shape)
    kernel = pl.kernel(
        plan.body,
        out_type=plan.out_type,
        mesh=sparse_core_mesh(),
        scratch_types=plan.scratch_types,
        compiler_params=gather_compiler_params(),
        name="dsa_union",
    )
    return kernel(indices, previous_indices, unions, chunk_row)


def is_vmem(buffer: pl.MemoryRef) -> bool:
    return buffer.memory_space == pltpu.VMEM


def unpooled_types(scratch_types: tuple) -> tuple:
    """A phase's scratch outside the pool, in order."""
    return tuple(buffer for buffer in scratch_types if not is_vmem(buffer))


def pool_rows(scratch_types: tuple) -> int:
    """Rows of the pool that holds a phase's VMEM buffers; fails unless each
    is int32 in whole rows."""
    num_rows = 0
    for buffer in filter(is_vmem, scratch_types):
        num_words = math.prod(buffer.shape)
        if buffer.dtype != jnp.int32 or num_words % POOL_WIDTH:
            raise ValueError(
                f"A pooled buffer is int32 in whole rows of {POOL_WIDTH}"
                f" words; got {buffer.shape} {buffer.dtype}."
            )
        num_rows += num_words // POOL_WIDTH
    return num_rows


def pooled_scratch(
    pool: jax.Array, scratch_types: tuple, unpooled_refs: list[jax.Array]
) -> list[jax.Array]:
    """A phase's scratch refs in scratch_types order: each VMEM buffer a
    view of the pool's next rows from its first, the other scratch
    unpooled_refs in order."""
    refs, row, unpooled = [], 0, iter(unpooled_refs)
    for buffer in scratch_types:
        if is_vmem(buffer):
            num_rows = math.prod(buffer.shape) // POOL_WIDTH
            refs.append(pool.at[pl.ds(row, num_rows)].reshape(*buffer.shape))
            row += num_rows
        else:
            refs.append(next(unpooled))
    return refs


def topk_union_gather_kernel(
    row_lengths_hbm: jax.Array,
    scores_hbm: jax.Array,
    previous_indices_hbm: jax.Array,
    unions_hbm: jax.Array,
    chunk_hbm: jax.Array,
    block_table_hbm: jax.Array,
    nope_cache_hbm: jax.Array,
    rope_cache_hbm: jax.Array,
    indices_hbm: jax.Array,
    union_hbm: jax.Array,
    meta_hbm: jax.Array,
    bitmap_hbm: jax.Array,
    schedule_hbm: jax.Array,
    gather_row_hbm: jax.Array,
    nope_out_hbm: jax.Array,
    rope_out_hbm: jax.Array,
    flag_out_hbm: jax.Array,
    pool: jax.Array,
    barrier_sem: jax.Array,
    *unpooled_scratch: jax.Array,
    topk_geometry: TopkGeometry,
    topk_scratch: tuple,
    union: SparseCorePlan,
    gather: SparseCorePlan,
) -> None:
    """The top-k of the chunk's score rows, then the union of its unions
    from those rows in HBM, then the gather of the unions' positions, each
    phase with the work split of its own kernel, its VMEM buffers in the
    pool and its other scratch in unpooled_scratch, phase by phase. Every
    subcore of both SparseCores finishes a phase before any starts the
    next."""
    unpooled = iter(unpooled_scratch)
    topk_refs, union_refs, gather_refs = (
        pooled_scratch(
            pool,
            scratch_types,
            [next(unpooled) for _ in unpooled_types(scratch_types)],
        )
        for scratch_types in (
            topk_scratch,
            union.scratch_types,
            gather.scratch_types,
        )
    )
    topk_worker(
        row_lengths_hbm,
        scores_hbm,
        indices_hbm,
        *topk_refs,
        geometry=topk_geometry,
    ).run()
    sparse_core_barrier(barrier_sem)
    union.body(
        indices_hbm,
        previous_indices_hbm,
        unions_hbm,
        chunk_hbm,
        union_hbm,
        meta_hbm,
        bitmap_hbm,
        schedule_hbm,
        gather_row_hbm,
        *union_refs,
    )
    sparse_core_barrier(barrier_sem)
    gather.body(
        gather_row_hbm,
        union_hbm,
        meta_hbm,
        block_table_hbm,
        nope_cache_hbm,
        rope_cache_hbm,
        nope_out_hbm,
        rope_out_hbm,
        flag_out_hbm,
        *gather_refs,
    )


def dsa_topk_union_gather_pallas(
    row_lengths: jax.Array,
    scores: jax.Array,
    previous_indices: jax.Array,
    unions: jax.Array,
    chunk_row: jax.Array,
    block_table: jax.Array,
    nope_cache: jax.Array,
    rope_cache: jax.Array,
    *,
    geometry: TopkGeometry,
    shape: UnionShape,
    page_size: int,
    pages_per_seq: int,
) -> tuple[jax.Array, ...]:
    """One chunk's top-k, union and gather in one SparseCore call: the
    top-k of its tokens' scores as topk.top_k selects them, the union of its
    unions from those rows as dsa_union_pallas unites them, and the gather
    of the unions' positions as dsa_gather_pallas gathers them with
    writes_cache_rows.

    Args:
      row_lengths: (num_tokens,) int32 valid scores of each of the chunk's
        rows, geometry.num_rows of them.
      scores: the chunk's flat scores, as top_k takes them.
      previous_indices: (R', geometry.k) int32 top-k rows of the chunk
        before, which a union row with a negative UNION_INDEX_ROW reads.
      unions, chunk_row, shape: as dsa_union_pallas takes them; the union
        rows' index rows name the chunk's top-k rows.
      block_table, nope_cache, rope_cache, page_size, pages_per_seq: as
        dsa_gather_pallas takes them.
      geometry: the top-k's of the scores and row_lengths within a
        subcore's VMEM.

    Returns:
      (indices, union, meta, bitmap, schedule, gather_row, nope_rows,
      rope_rows, flag_rows): the (num_tokens, geometry.k) int32 top-k,
      dsa_union_pallas's outputs and the gather's rows of the unions'
      positions.
    """
    union = union_plan(unions.shape[0], geometry.k, shape)
    gather = gather_plan(
        shape.num_slots,
        shape.union_slots,
        page_size,
        pages_per_seq,
        sparse_core_vmem_words(),
        RopeStream(writes_cache_rows=True),
        tiled_indices=False,
    )
    topk_scratch = topk_scratch_types(geometry)
    check_topk_vmem(topk_scratch, geometry.num_subcores, TOPK_UNION_GATHER)
    phases = (topk_scratch, union.scratch_types, gather.scratch_types)
    num_rows = max(pool_rows(scratch_types) for scratch_types in phases)
    body = functools.partial(
        topk_union_gather_kernel,
        topk_geometry=geometry,
        topk_scratch=topk_scratch,
        union=union,
        gather=gather,
    )
    kernel = pl.kernel(
        body,
        out_type=(
            jax.ShapeDtypeStruct((geometry.num_rows, geometry.k), jnp.int32),
            *union.out_type,
            *gather.out_type,
        ),
        mesh=sparse_core_mesh(),
        scratch_types=(
            pltpu.VMEM((num_rows, POOL_WIDTH), jnp.int32),
            pltpu.SemaphoreType.REGULAR,
            *(
                buffer
                for scratch_types in phases
                for buffer in unpooled_types(scratch_types)
            ),
        ),
        compiler_params=gather_compiler_params(),
        name=TOPK_UNION_GATHER,
    )
    return kernel(
        worker_major_rows(row_lengths, geometry),
        scores,
        previous_indices,
        unions,
        chunk_row,
        block_table,
        nope_cache,
        rope_cache,
    )


def union_out_types(
    chunk_slots: int, union_slots: int, num_tokens: int, num_slabs: int
) -> tuple[jax.ShapeDtypeStruct, ...]:
    """The union kernel's int32 outputs, in dsa_union_pallas's order."""
    shapes = (
        (chunk_slots * union_slots,),
        (chunk_slots, META_WORDS),
        (num_tokens * bitmap_rows(num_slabs), NUM_LANES),
        (schedule_rows(chunk_slots), NUM_LANES),
        (CHUNK_WORDS,),
    )
    return tuple(jax.ShapeDtypeStruct(shape, jnp.int32) for shape in shapes)


def check_union_operands(
    table_remainder: int,
    num_unions: int,
    top_k: int,
    union_tokens: int,
    union_slots: int,
    num_slabs: int,
    max_seqlen_k: int,
) -> None:
    """Fails unless the union table holds whole chunk blocks of num_unions
    rows and a union, its bitmaps and the scratch fit."""
    lanes = pltpu.get_tpu_info().sparse_core.num_lanes
    max_size = union_tokens * top_k
    needed_slots = max_size + UNION_FILL_SLOTS
    sizes = (
        num_unions,
        union_tokens,
        top_k,
        union_slots,
        num_slabs,
        max_seqlen_k,
    )
    vmem_words = union_vmem_words(*sizes, union_index_buffers(*sizes))
    if table_remainder:
        raise ValueError(
            "The union table must hold whole blocks of a count row and"
            f" {num_unions} union rows; {table_remainder} words are left."
        )
    elif top_k % lanes:
        raise ValueError(f"top_k must be a multiple of {lanes}; got {top_k}.")
    elif union_slots < needed_slots or union_slots % UNION_PAGE:
        raise ValueError(
            f"union_slots must be at least {needed_slots} in whole"
            f" {UNION_PAGE}; got {union_slots}."
        )
    elif max_size > num_slabs * SLAB_POSITIONS:
        raise ValueError(
            f"{num_slabs} bitmap slabs cover {num_slabs * SLAB_POSITIONS}"
            f" union indices; a union holds up to {max_size}."
        )
    elif vmem_words > sparse_core_vmem_words():
        raise ValueError(
            f"The union kernel needs {vmem_words} words of SparseCore VMEM at"
            f" max_seqlen_k {max_seqlen_k}; a subcore holds"
            f" {sparse_core_vmem_words()}."
        )
