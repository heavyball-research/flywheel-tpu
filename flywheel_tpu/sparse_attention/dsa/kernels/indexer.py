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

"""DSA lightning indexer: scores of a ragged batch on a paged index-K cache.

Requests of at most DECODE_MAX_TOKENS new tokens run the decode phase, which
packs their (request, kv block) pairs into items of DECODE_SLOTS token slots.
Longer requests run the prefill phase, which scores a q block of BLOCK_TOKENS
tokens against one kv block per item. Both phases follow a static item schedule
built from the lengths, so one compile serves every batch mix.
"""

import functools
import math
from typing import NamedTuple

import jax
import jax.numpy as jnp
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from flywheel_tpu.core.tpu import NUM_LANES, NUM_SUBLANES
from flywheel_tpu.softmax_attention.config import vmem_limit_bytes

INDEX_HEAD_DIM = 128
# A token's index heads fill whole (32, 128) fp8 tiles of query rows.
INDEX_HEADS_MULTIPLE = 32
FP8_DTYPE = jnp.dtype(jnp.float8_e4m3fn)
# The cache packs WORD_BYTES key bytes of one token in a 32-bit word: group g
# holds key dims [4g, 4g + 4), and group SCALE_GROUP holds the UE8M0 scale in
# byte 0 and zeros, so a token takes CACHE_GROUPS words.
WORD_BYTES = 4
KEY_GROUPS = INDEX_HEAD_DIM // WORD_BYTES
SCALE_GROUP = KEY_GROUPS
CACHE_GROUPS = KEY_GROUPS + 1
FP8_MAX = 448.0
# A token's max abs is floored here before its scale is derived.
AMAX_FLOOR = 1e-4
F32_MANTISSA_BITS = 23
F32_MANTISSA_MASK = (1 << F32_MANTISSA_BITS) - 1
F32_EXPONENT_MASK = 0xFF
# The biased exponent of 1 / 2^e is RECIPROCAL_EXPONENT_SUM minus that of 2^e.
RECIPROCAL_EXPONENT_SUM = 254


def ue8m0_exponents(amax: jax.Array) -> jax.Array:
    """Biased exponents (uint32) of the UE8M0 scales
    2^ceil(log2(max(amax, AMAX_FLOOR) / FP8_MAX)) for f32 max abs amax."""
    ratio = jnp.maximum(amax, AMAX_FLOOR) * jnp.float32(1.0 / FP8_MAX)
    bits = lax.bitcast_convert_type(ratio, jnp.uint32)
    exponent = (bits >> F32_MANTISSA_BITS) & F32_EXPONENT_MASK
    return exponent + ((bits & F32_MANTISSA_MASK) != 0).astype(jnp.uint32)


def quantize_columns(columns: jax.Array) -> jax.Array:
    """UE8M0 quantization of NUM_LANES tokens' keys, one per column of the
    (INDEX_HEAD_DIM, NUM_LANES) f32 columns, as cache words: rows [0,
    KEY_GROUPS) the fp8 key words, row SCALE_GROUP the scale exponents, then
    zero rows to whole sublane tiles."""
    exponents = ue8m0_exponents(
        jnp.max(jnp.abs(columns), axis=0, keepdims=True)
    )
    reciprocal = lax.bitcast_convert_type(
        (RECIPROCAL_EXPONENT_SUM - exponents) << F32_MANTISSA_BITS,
        jnp.float32,
    )
    quantized = jnp.clip(columns * reciprocal, -FP8_MAX, FP8_MAX)
    key_words = pltpu.bitcast(quantized.astype(FP8_DTYPE), jnp.uint32)
    padding = jnp.zeros((NUM_SUBLANES - 1, NUM_LANES), jnp.uint32)
    return jnp.concatenate([key_words, exponents, padding], axis=0)


# Note (david): a decode item's slots are its MXU dots; DECODE_SLOTS of them
# keep an item long enough to hide the MXU result latency at its end.
DECODE_SLOTS = 32
# Requests of at most this many new tokens take the decode phase, where their
# tokens share a kv block's keys within an item.
DECODE_MAX_TOKENS = 8
BLOCK_TOKENS = 128
# Rows of a packed bf16 vreg: the tokens of one head-major slab.
SLAB_TOKENS = 16
NUM_SLABS = BLOCK_TOKENS // SLAB_TOKENS
# Query rows (q block tokens x index heads) times key chunks of a prefill kv
# block, so an item's work is the same for every head count.
ITEM_CHUNK_ROWS = 32768
# Heads of one packed bf16 vreg in the decode phase's token-major sum.
HEAD_GROUP = 16
# Lane tiles of keys whose head sums accumulate in the vacc registers at once.
VACC_TILES = 4
CHUNK_KEYS = VACC_TILES * NUM_LANES
DECODE_BLOCK_KV = 1024
PREFILL_STAGES = 2
# Note (david): a decode item's copies are issued DECODE_LOOKAHEAD items ahead,
# so they have whole items to land.
DECODE_LOOKAHEAD = 3
DECODE_STAGES = DECODE_LOOKAHEAD + 1
# Zero pairs past the decode pair table's max_pairs: the items staged past
# the last read up to DECODE_STAGES items of entries beyond it, which then
# need no clamp.
DECODE_PAIR_PADDING = DECODE_STAGES * DECODE_SLOTS
REQUEST_SHIFT = 16
INDEX_MASK = (1 << REQUEST_SHIFT) - 1
SCALE_BYTE_MASK = 0xFF
# VMEM banks a strided load's sublanes spread over (32-bit rows modulo).
VMEM_BANKS = 32
(
    COUNT_DECODE_ITEMS,
    COUNT_LOG2_PAIR_TOKENS,
    COUNT_DECODE_PAIRS,
    COUNT_PREFILL_ITEMS,
    COUNT_PREFILL_BLOCKS,
) = range(5)
SEM_KEYS, SEM_QUERIES, SEM_SCORES, NUM_SEMS = range(4)
# The prefill table's fields of a q block, each max_q_blocks entries long.
(
    BLOCK_REQUEST,
    BLOCK_Q_START,
    BLOCK_Q_COUNT,
    BLOCK_FRONTIER,
    BLOCK_KV_BLOCKS,
    NUM_BLOCK_FIELDS,
) = range(6)


class KvGeometry(NamedTuple):
    """A phase's kv block of block_kv keys, copied in pieces of piece_keys
    lanes (a page, or a window of one) and scored in chunks of chunk_keys."""

    block_kv: int
    piece_keys: int
    pieces: int
    chunk_keys: int
    page_size: int
    pages_per_seq: int


def prefill_block_kv(num_heads: int) -> int:
    """Keys of a prefill kv block for num_heads index heads: whole chunks,
    ITEM_CHUNK_ROWS q block rows times chunks of them, or one chunk."""
    return CHUNK_KEYS * max(1, ITEM_CHUNK_ROWS // (BLOCK_TOKENS * num_heads))


# The longest prefill kv block, at the fewest heads.
MAX_PREFILL_BLOCK_KV = prefill_block_kv(INDEX_HEADS_MULTIPLE)


def kv_geometry(
    block_kv: int, page_size: int, pages_per_seq: int
) -> KvGeometry:
    piece_keys = min(page_size, block_kv)
    return KvGeometry(
        block_kv=block_kv,
        piece_keys=piece_keys,
        pieces=block_kv // piece_keys,
        chunk_keys=min(CHUNK_KEYS, piece_keys),
        page_size=page_size,
        pages_per_seq=pages_per_seq,
    )


def start_piece_copy(cache_hbm, piece_ref, sem, geometry, page, lane, size):
    """Start the copy of size (0 or 1) pieces of the cache, lanes [lane,
    lane + piece_keys) of page, into piece_ref."""
    pltpu.make_async_copy(
        cache_hbm.at[pl.ds(page, size), :, :, pl.ds(lane, geometry.piece_keys)],
        piece_ref.at[pl.ds(0, size), :, :, pl.ds(0, geometry.piece_keys)],
        sem,
    ).start()


def page_and_lane(geometry, block, page_of):
    """The page and first lane of a kv block's pieces: page_of(index) maps a
    request page index to its cache page; block is non-negative, so the
    arithmetic runs unsigned."""
    blocks_per_page = geometry.page_size // geometry.block_kv
    if blocks_per_page:
        unsigned_block = block.astype(jnp.uint32)
        window = (unsigned_block % blocks_per_page).astype(jnp.int32)
        page = page_of((unsigned_block // blocks_per_page).astype(jnp.int32))
        return [(page, pl.multiple_of(window * geometry.block_kv, NUM_LANES))]
    return [
        (page_of(block * geometry.pieces + piece), 0)
        for piece in range(geometry.pieces)
    ]


def plan_key_copies(block_table_ref, geometry, request, block, limit, is_live):
    """Plan (page, lane, size) for each piece of this request's KV block. A
    piece at or past `limit` keys moves nothing."""
    table_row = request * geometry.pages_per_seq
    is_whole = geometry.pieces == 1

    def table_index(index):
        if is_whole:
            return table_row + index
        return table_row + jnp.minimum(index, geometry.pages_per_seq - 1)

    plan = []
    for piece, (index, lane) in enumerate(
        page_and_lane(geometry, block, table_index)
    ):
        is_copied = is_live
        if not is_whole:
            position = block * geometry.block_kv + piece * geometry.piece_keys
            is_copied = jnp.logical_and(is_live, position < limit)
        size = is_copied.astype(jnp.int32)
        page = jnp.where(size > 0, block_table_ref[index], 0)
        plan.append((page, jnp.int32(lane), size))
    return tuple(plan)


def start_planned_copies(cache_hbm, keys_stage, sem, geometry, plan):
    """Start a plan's piece copies into pieces [0, len(plan)) of
    keys_stage; returns the live piece count. A plan carried through a loop
    loses its lanes' alignment, which the copy restates."""
    for piece, (page, lane, size) in enumerate(plan):
        start_piece_copy(
            cache_hbm,
            keys_stage.at[pl.ds(piece, 1)],
            sem,
            geometry,
            page,
            pl.multiple_of(lane, NUM_LANES),
            size,
        )
    return sum(size for _, _, size in plan)


def word_rows(keys_ref: jax.Array) -> jax.Array:
    """The staged pieces (..., CACHE_GROUPS, WORD_BYTES, lanes) uint8 as
    32-bit word rows (..., CACHE_GROUPS * lanes / NUM_LANES, NUM_LANES): row
    g * row_tiles + c holds group g of lane tile c."""
    *leading, groups, _, lanes = keys_ref.shape
    return keys_ref.bitcast(jnp.uint32).reshape(
        *leading, groups * (lanes // NUM_LANES), NUM_LANES
    )


def chunk_keys(rows_ref, piece, first_tile, num_tiles):
    """(INDEX_HEAD_DIM, num_tiles * NUM_LANES) fp8 keys, the transposed K a
    dot takes, and their (num_tiles, NUM_LANES) f32 scales (row t for lane
    tile t), from one staged piece's word rows."""
    row_tiles = rows_ref.shape[1] // CACHE_GROUPS
    tiles = [
        pltpu.bitcast(
            rows_ref[
                piece, pl.ds(first_tile + tile, KEY_GROUPS, stride=row_tiles)
            ],
            FP8_DTYPE,
        )
        for tile in range(num_tiles)
    ]
    scale_words = rows_ref[
        piece, pl.ds(SCALE_GROUP * row_tiles + first_tile, num_tiles)
    ]
    scales = lax.bitcast_convert_type(
        (scale_words & SCALE_BYTE_MASK) << F32_MANTISSA_BITS, jnp.float32
    )
    return jnp.concatenate(tiles, axis=1), scales


def staged_lanes(piece_keys: int) -> int:
    """Lanes of a staged piece: its keys, plus a lane tile when a key tile's
    strided load would put two of its sublanes in one VMEM bank."""
    row_tiles = piece_keys // NUM_LANES
    if math.gcd(row_tiles, VMEM_BANKS) > VMEM_BANKS // NUM_SUBLANES:
        return piece_keys + NUM_LANES
    return piece_keys


def bf16_product(relu, weight):
    """relu * weight of two bf16 operands in f32, which lowers to one
    multiply-accumulate per packed vreg."""
    return relu.astype(jnp.float32) * weight.astype(jnp.float32)


def butterfly_rows(parts):
    """Row k of the result is the sum over sublanes of lane tile k of parts."""
    half = NUM_SUBLANES // 2
    while half:
        width = parts.shape[1] // 2
        low, high = parts[:, :width], parts[:, width:]
        row = lax.broadcasted_iota(jnp.int32, low.shape, 0)
        parts = jnp.where(
            (row & half) == 0,
            low + pltpu.roll(low, NUM_SUBLANES - half, 0),
            high + pltpu.roll(high, half, 0),
        )
        half //= 2
    return parts


def token_scores(query, weights, rows_ref, first_piece, geometry):
    """One token's scores against a staged kv block as (block_kv / NUM_LANES,
    NUM_LANES) f32 key tiles."""
    parts = []
    scale_rows = []
    tiles_per_chunk = geometry.chunk_keys // NUM_LANES
    for chunk in range(geometry.block_kv // geometry.chunk_keys):
        start = chunk * geometry.chunk_keys
        keys, scales = chunk_keys(
            rows_ref,
            first_piece + start // geometry.piece_keys,
            (start % geometry.piece_keys) // NUM_LANES,
            tiles_per_chunk,
        )
        scale_rows.append(scales)
        logits = jnp.dot(query, keys, preferred_element_type=jnp.float32)
        relu = jnp.maximum(logits.astype(jnp.bfloat16), 0)
        groups = (query.shape[0] // HEAD_GROUP, HEAD_GROUP, geometry.chunk_keys)
        acc = jnp.sum(
            bf16_product(relu.reshape(groups), weights.reshape(groups)), axis=0
        )
        parts.append(acc[:NUM_SUBLANES] + acc[NUM_SUBLANES:])
    parts = jnp.concatenate(parts, axis=1)
    sums = [
        butterfly_rows(parts[:, first : first + NUM_SUBLANES * NUM_LANES])
        for first in range(0, parts.shape[1], NUM_SUBLANES * NUM_LANES)
    ]
    return jnp.concatenate(sums, axis=0) * jnp.concatenate(scale_rows, axis=0)


def slab_scores(logits, head_weights, slab, num_keys):
    """[SLAB_TOKENS, num_keys] f32 sum over heads of bf16 relu(logits) times
    bf16 weights. Row h * SLAB_TOKENS + t of logits is token t's head h."""
    num_heads = head_weights.shape[1]
    relu = jnp.maximum(logits.astype(jnp.bfloat16), 0).reshape(
        num_heads, SLAB_TOKENS, num_keys
    )
    weights = jnp.concatenate(
        [head_weights[slab]] * (num_keys // NUM_LANES), axis=-1
    )
    return jnp.sum(bf16_product(relu, weights), axis=0)


# An entry is one (request, kv block) pair of an item; consecutive entries of
# one request form a run, whose tokens are staged once.
(
    STAGED_FIRST_PAIR,
    STAGED_PIECES,
    STAGED_ENTRIES,
    STAGED_RUNS,
    STAGED_ROWS,
    STAGED_SCORES,
    NUM_STAGED,
) = range(7)


# A stage's SMEM record: the rows its last score copy moves.
ITEM_SCORES, NUM_ITEM_FIELDS = range(2)


def wait_staged(stage_ref, count, sem):
    """Wait for count rows of stage_ref's copies, which signal sem."""
    staged = stage_ref.at[pl.ds(0, count)]
    pltpu.make_async_copy(staged, staged, sem).wait()


def run_decode_phase(
    cu_q_lens_ref,
    kv_lens_ref,
    block_table_ref,
    decode_pairs_ref,
    decode_runs_ref,
    counts_ref,
    queries_hbm,
    weights_hbm,
    cache_hbm,
    scores_hbm,
    keys_ref,
    queries_ref,
    weights_ref,
    scores_ref,
    run_firsts_ref,
    run_requests_ref,
    staged_counts_ref,
    sems_ref,
    *,
    geometry: KvGeometry,
):
    """Prefetch, score and drain decode items in a ring of DECODE_STAGES."""
    key_rows_ref = word_rows(keys_ref)

    def decode_pair(index):
        """(request, kv block) of decode pair index."""
        packed = decode_pairs_ref[index]
        return (
            lax.shift_right_logical(packed, REQUEST_SHIFT),
            packed & INDEX_MASK,
        )

    def item_entries(item) -> tuple[jax.Array, jax.Array]:
        """The first decode pair of this item and its number of live pairs."""
        pairs_per_item = DECODE_SLOTS >> counts_ref[COUNT_LOG2_PAIR_TOKENS]
        first = item * pairs_per_item
        return first, jnp.clip(
            counts_ref[COUNT_DECODE_PAIRS] - first, 0, pairs_per_item
        )

    def stage_decode_entry(stage, entries, entry, run):
        """Record the entry's run and start its key copies.

        A dead entry moves nothing. Return the run and live piece count.
        """
        first, live_entries = entries
        request, block = decode_pair(first + entry)
        is_live = entry < live_entries
        entry_run = decode_runs_ref[first + entry]
        opens_run = jnp.logical_and(is_live, entry_run != run)
        # Note (david): an entry that opens no run records into the spare last
        # element, so the stores need no branch.
        column = jnp.where(opens_run, entry_run, DECODE_SLOTS)
        run_firsts_ref.at[stage][column] = entry
        run_requests_ref.at[stage][column] = request
        plan = plan_key_copies(
            block_table_ref,
            geometry,
            request,
            block,
            kv_lens_ref[request],
            is_live,
        )
        live_pieces = start_planned_copies(
            cache_hbm,
            keys_ref.at[stage].at[
                pl.ds(entry * geometry.pieces, geometry.pieces)
            ],
            sems_ref.at[SEM_KEYS, stage],
            geometry,
            plan,
        )
        return jnp.where(is_live, entry_run, run), live_pieces

    def record_decode_entries(stage, entries, run, live_pieces):
        counts = staged_counts_ref.at[stage]
        counts[STAGED_FIRST_PAIR], counts[STAGED_ENTRIES] = entries
        counts[STAGED_RUNS] = run + 1
        counts[STAGED_PIECES] = live_pieces

    def stage_decode_entries(stage, item):
        """Record the item's runs and start its entries' key copies."""
        entries = item_entries(item)
        run = jnp.int32(-1)
        live_pieces = 0
        for entry in range(DECODE_SLOTS):
            run, pieces = stage_decode_entry(stage, entries, entry, run)
            live_pieces += pieces
        record_decode_entries(stage, entries, run, live_pieces)

    def run_bounds(stage, run):
        """(first entry, entry count, request) of one of the item's runs."""
        counts = staged_counts_ref.at[stage]
        first = run_firsts_ref.at[stage][run]
        is_last = run + 1 >= counts[STAGED_RUNS]
        end = jnp.where(
            is_last,
            counts[STAGED_ENTRIES],
            run_firsts_ref.at[stage][jnp.minimum(run + 1, DECODE_SLOTS)],
        )
        return first, end - first, run_requests_ref.at[stage][run]

    def start_decode_queries(stage):
        """Start each run's query and weight copies, its request's tokens to
        rows [run * pair tokens, + q_len)."""
        log2_tokens = counts_ref[COUNT_LOG2_PAIR_TOKENS]

        def start_run(run, rows):
            _, _, request = run_bounds(stage, run)
            q_start = cu_q_lens_ref[request]
            q_len = cu_q_lens_ref[request + 1] - q_start
            for source, stage_ref in (
                (queries_hbm, queries_ref.at[stage]),
                (weights_hbm, weights_ref.at[stage]),
            ):
                pltpu.make_async_copy(
                    source.at[pl.ds(q_start, q_len)],
                    stage_ref.at[pl.ds(run << log2_tokens, q_len)],
                    sems_ref.at[SEM_QUERIES, stage],
                ).start()
            return rows + q_len

        staged_counts_ref.at[stage][STAGED_ROWS] = lax.fori_loop(
            0, staged_counts_ref.at[stage][STAGED_RUNS], start_run, 0
        )

    def compute_decode_slot(stage, item, slot):
        """Score slot (entry e, token offset o) against its staged kv block into
        score row o * pairs_per_item + e, so an offset's entries are adjacent.
        """
        log2_tokens = counts_ref[COUNT_LOG2_PAIR_TOKENS]
        pairs_per_item = DECODE_SLOTS >> log2_tokens
        tiles = geometry.block_kv // NUM_LANES
        entry = slot >> log2_tokens
        offset = slot & ((1 << log2_tokens) - 1)
        run = decode_runs_ref[item * pairs_per_item + entry]
        row = (run << log2_tokens) + offset
        weights = jnp.concatenate(
            [weights_ref.at[stage][row]] * (geometry.chunk_keys // NUM_LANES),
            axis=1,
        )
        score_index = offset * pairs_per_item + entry
        scores_ref.at[stage][
            pl.ds(pl.multiple_of(score_index * tiles, tiles), tiles)
        ] = token_scores(
            queries_ref.at[stage][row],
            weights,
            key_rows_ref.at[stage],
            entry * geometry.pieces,
            geometry,
        )

    def start_decode_scores(stage):
        """Start, per run and token, one copy of the run's adjacent score rows
        to the token's row, and record the rows copied for the wait."""
        log2_tokens = counts_ref[COUNT_LOG2_PAIR_TOKENS]
        pairs_per_item = DECODE_SLOTS >> log2_tokens
        tiles = geometry.block_kv // NUM_LANES

        def start_run(run, rows):
            first, length, request = run_bounds(stage, run)
            q_start = cu_q_lens_ref[request]
            _, block = decode_pair(
                staged_counts_ref.at[stage][STAGED_FIRST_PAIR] + first
            )
            num_rows = pl.multiple_of(length * tiles, tiles)

            def start_token(offset, carry):
                source = (offset * pairs_per_item + first) * tiles
                pltpu.make_async_copy(
                    scores_ref.at[stage].at[
                        pl.ds(pl.multiple_of(source, tiles), num_rows)
                    ],
                    scores_hbm.at[
                        q_start + offset,
                        pl.ds(pl.multiple_of(block * tiles, tiles), num_rows),
                    ],
                    sems_ref.at[SEM_SCORES, stage],
                ).start()
                return carry

            q_len = cu_q_lens_ref[request + 1] - q_start
            lax.fori_loop(0, q_len, start_token, 0)
            return rows + q_len * num_rows

        staged_counts_ref.at[stage][STAGED_SCORES] = lax.fori_loop(
            0, staged_counts_ref.at[stage][STAGED_RUNS], start_run, 0
        )

    def wait_decode_scores(stage):
        wait_staged(
            scores_ref.at[stage],
            staged_counts_ref.at[stage][STAGED_SCORES],
            sems_ref.at[SEM_SCORES, stage],
        )

    def run_decode_item(item, carry):
        """Score the current item while staging item + DECODE_LOOKAHEAD.

        Stage entry e after slot e, since earlier slots may read its buffer.
        """
        stage = lax.rem(item, DECODE_STAGES)
        ahead_item = item + DECODE_LOOKAHEAD
        ahead = lax.rem(ahead_item, DECODE_STAGES)
        wait_staged(
            keys_ref.at[stage].at[:, :, :, pl.ds(0, geometry.piece_keys)],
            staged_counts_ref.at[stage][STAGED_PIECES],
            sems_ref.at[SEM_KEYS, stage],
        )
        for stage_ref in (queries_ref.at[stage], weights_ref.at[stage]):
            wait_staged(
                stage_ref,
                staged_counts_ref.at[stage][STAGED_ROWS],
                sems_ref.at[SEM_QUERIES, stage],
            )

        @pl.when(item >= DECODE_STAGES)
        def _free_scores():
            wait_decode_scores(stage)

        entries = item_entries(ahead_item)
        run = jnp.int32(-1)
        live_pieces = 0
        for slot in range(DECODE_SLOTS):
            compute_decode_slot(stage, item, slot)
            run, pieces = stage_decode_entry(ahead, entries, slot, run)
            live_pieces += pieces
        record_decode_entries(ahead, entries, run, live_pieces)
        start_decode_queries(ahead)
        start_decode_scores(stage)
        return carry

    num_items = counts_ref[COUNT_DECODE_ITEMS]

    def stage_item(item, carry):
        stage = item
        stage_decode_entries(stage, item)
        start_decode_queries(stage)
        return carry

    def drain(item, carry):
        # Note (david): the last item of each stage still has score copies
        # in flight.
        @pl.when(item < num_items)
        def _drain():
            wait_decode_scores(item)

        return carry

    lax.fori_loop(0, DECODE_LOOKAHEAD, stage_item, 0)
    lax.fori_loop(0, num_items, run_decode_item, 0)
    lax.fori_loop(0, DECODE_STAGES, drain, 0)


class QueryBlock(NamedTuple):
    """A prefill q block: tokens [q_start, q_start + q_count) of request,
    whose last token sees frontier keys, scored in num_blocks kv blocks."""

    request: jax.Array
    q_start: jax.Array
    q_count: jax.Array
    frontier: jax.Array
    num_blocks: jax.Array


def query_block(prefill_table_ref, ordinal) -> QueryBlock:
    """Prefill q block `ordinal` from the prefill table, its fields read
    independently of each other."""
    max_q_blocks = prefill_table_ref.shape[0] // NUM_BLOCK_FIELDS
    index = jnp.minimum(ordinal, max_q_blocks - 1)
    fields = [
        prefill_table_ref[field * max_q_blocks + index]
        for field in range(NUM_BLOCK_FIELDS)
    ]
    return QueryBlock(
        request=fields[BLOCK_REQUEST],
        q_start=fields[BLOCK_Q_START],
        q_count=fields[BLOCK_Q_COUNT],
        frontier=fields[BLOCK_FRONTIER],
        num_blocks=fields[BLOCK_KV_BLOCKS],
    )


class PrefillItem(NamedTuple):
    """A prefill item: kv block `block` of a q block whose tokens [q_start,
    q_start + q_count) its scores cover, and its key copies."""

    block: jax.Array
    q_start: jax.Array
    q_count: jax.Array
    copies: tuple[tuple[jax.Array, jax.Array, jax.Array], ...]


def run_prefill_phase(
    block_table_ref,
    prefill_table_ref,
    counts_ref,
    queries_hbm,
    weights_hbm,
    cache_hbm,
    scores_hbm,
    keys_ref,
    queries_ref,
    weights_ref,
    head_queries_ref,
    head_weights_ref,
    scores_ref,
    items_ref,
    sems_ref,
    *,
    geometry: KvGeometry,
):
    """Open each prefill query block once and stream its KV blocks."""
    key_rows_ref = word_rows(keys_ref)
    stages, tokens, pitch, _ = scores_ref.shape
    score_rows_ref = scores_ref.reshape(stages, tokens * pitch, NUM_LANES)

    def plan_prefill_item(item, state):
        """The PrefillItem of item at (q block, kv block) state, all scalar
        work, and the next item's state."""
        ordinal, block = state
        is_live = item < counts_ref[COUNT_PREFILL_ITEMS]
        query = query_block(prefill_table_ref, ordinal)
        copies = plan_key_copies(
            block_table_ref,
            geometry,
            query.request,
            block,
            query.frontier,
            is_live,
        )
        wraps = block + 1 >= query.num_blocks
        next_state = (
            ordinal + wraps.astype(jnp.int32),
            jnp.where(wraps, 0, block + 1),
        )
        return (
            PrefillItem(block, query.q_start, query.q_count, copies),
            next_state,
        )

    def build_head_major(parity):
        """The q block's queries and weight columns as head-major slabs: query
        row h * SLAB_TOKENS + t and weight column [h, t] hold token t's head h.
        """
        num_heads = queries_ref.shape[2]

        def build_slab(slab, carry):
            first = pl.multiple_of(slab * SLAB_TOKENS, SLAB_TOKENS)
            tokens = pl.ds(first, SLAB_TOKENS)
            head_queries_ref[slab] = jnp.swapaxes(
                queries_ref[parity, tokens], 0, 1
            ).reshape(num_heads * SLAB_TOKENS, INDEX_HEAD_DIM)
            head_weights_ref[slab] = jnp.swapaxes(
                weights_ref[parity, tokens], 0, 1
            )
            return carry

        lax.fori_loop(0, NUM_SLABS, build_slab, 0)

    def start_query_copies(ordinal):
        """Start q block ordinal's query and weight copies into the buffers of
        its parity; past the last q block they move nothing."""
        query = query_block(prefill_table_ref, ordinal)
        is_live = ordinal < counts_ref[COUNT_PREFILL_BLOCKS]
        count = jnp.where(is_live, query.q_count, 0)
        parity = lax.rem(ordinal, PREFILL_STAGES)
        for source, stage_ref in (
            (queries_hbm, queries_ref),
            (weights_hbm, weights_ref),
        ):
            pltpu.make_async_copy(
                source.at[pl.ds(jnp.where(is_live, query.q_start, 0), count)],
                stage_ref.at[parity, pl.ds(0, count)],
                sems_ref.at[SEM_QUERIES, parity],
            ).start()

    def open_query_block(ordinal):
        """Wait for q block ordinal's query and weight copies, start the next q
        block's into the other parity, and build ordinal's head-major slabs."""
        parity = lax.rem(ordinal, PREFILL_STAGES)
        count = query_block(prefill_table_ref, ordinal).q_count
        for stage_ref in (queries_ref, weights_ref):
            wait_staged(
                stage_ref.at[parity], count, sems_ref.at[SEM_QUERIES, parity]
            )
        start_query_copies(ordinal + 1)
        build_head_major(parity)

    def compute_prefill_item(stage):
        """Score the open q block's tokens against the staged kv block into the
        score stage, a token's key tiles score_pitch rows apart."""
        tiles_per_chunk = geometry.chunk_keys // NUM_LANES
        for chunk in range(geometry.block_kv // geometry.chunk_keys):
            start = chunk * geometry.chunk_keys
            keys, scales = chunk_keys(
                key_rows_ref.at[stage],
                start // geometry.piece_keys,
                (start % geometry.piece_keys) // NUM_LANES,
                tiles_per_chunk,
            )
            scale_row = jnp.concatenate(
                [scales[tile : tile + 1] for tile in range(tiles_per_chunk)],
                axis=1,
            )
            for slab in range(NUM_SLABS):
                logits = jnp.dot(
                    head_queries_ref[slab],
                    keys,
                    preferred_element_type=jnp.float32,
                )
                acc = (
                    slab_scores(
                        logits, head_weights_ref, slab, geometry.chunk_keys
                    )
                    * scale_row
                )
                for tile in range(tiles_per_chunk):
                    first_row = (
                        slab * SLAB_TOKENS * pitch
                        + chunk * tiles_per_chunk
                        + tile
                    )
                    score_rows_ref.at[stage][
                        pl.ds(first_row, SLAB_TOKENS, stride=pitch)
                    ] = acc[:, tile * NUM_LANES : (tile + 1) * NUM_LANES]

    def prefill_scores_window(stage, count):
        tiles = geometry.block_kv // NUM_LANES
        return scores_ref.at[stage].at[pl.ds(0, count), pl.ds(0, tiles)]

    def start_prefill_scores(stage, record):
        """Start the copy of the item's scores to its tokens' rows."""
        tiles = geometry.block_kv // NUM_LANES
        pltpu.make_async_copy(
            prefill_scores_window(stage, record.q_count),
            scores_hbm.at[
                pl.ds(record.q_start, record.q_count),
                pl.ds(pl.multiple_of(record.block * tiles, tiles), tiles),
            ],
            sems_ref.at[SEM_SCORES, stage],
        ).start()
        items_ref.at[stage][ITEM_SCORES] = record.q_count

    def wait_prefill_scores(stage):
        window = prefill_scores_window(stage, items_ref.at[stage][ITEM_SCORES])
        sem = sems_ref.at[SEM_SCORES, stage]
        pltpu.make_async_copy(window, window, sem).wait()

    def start_prefill_keys(item, record):
        """Start the item's key copies into its stage; returns the live piece
        count."""
        stage = lax.rem(item, PREFILL_STAGES)
        return start_planned_copies(
            cache_hbm,
            keys_ref.at[stage],
            sems_ref.at[SEM_KEYS, stage],
            geometry,
            record.copies,
        )

    def run_prefill_item(item, carry):
        """Start the next item's key copies, wait for this item's keys and the
        score copy that last read its stage, score, and start this item's score
        copy. Item + 2 is planned among the compute."""
        record, pieces, next_record, state = carry
        next_pieces = start_prefill_keys(item + 1, next_record)
        stage = lax.rem(item, PREFILL_STAGES)
        wait_staged(
            keys_ref.at[stage].at[:, :, :, pl.ds(0, geometry.piece_keys)],
            pieces,
            sems_ref.at[SEM_KEYS, stage],
        )
        wait_prefill_scores(stage)
        compute_prefill_item(stage)
        later_record, later_state = plan_prefill_item(item + 2, state)
        start_prefill_scores(stage, record)
        return next_record, next_pieces, later_record, later_state

    def run_query_block(ordinal, carry):
        first_item, items = carry
        open_query_block(ordinal)
        end_item = (
            first_item + query_block(prefill_table_ref, ordinal).num_blocks
        )
        items = lax.fori_loop(
            first_item,
            end_item,
            run_prefill_item,
            items,
        )
        return end_item, items

    zero = jnp.int32(0)
    for stage_index in range(PREFILL_STAGES):
        # Note (david): a stage's first score wait then waits for no rows.
        items_ref.at[stage_index][ITEM_SCORES] = 0
    start_query_copies(zero)
    first_record, state = plan_prefill_item(zero, (zero, zero))
    second_record, state = plan_prefill_item(1, state)
    first_pieces = start_prefill_keys(0, first_record)
    lax.fori_loop(
        0,
        counts_ref[COUNT_PREFILL_BLOCKS],
        run_query_block,
        (zero, (first_record, first_pieces, second_record, state)),
    )
    for stage_index in range(PREFILL_STAGES):
        wait_prefill_scores(stage_index)


def score_pitch(block_kv: int) -> int:
    """Rows between two tokens' key tiles in the prefill score stage: the
    block's tiles, padded off a multiple of 16 rows so that a strided store's
    sublanes fall in distinct VMEM banks."""
    tiles = block_kv // NUM_LANES
    return tiles + NUM_SUBLANES if tiles % (2 * NUM_SUBLANES) == 0 else tiles


def staged_keys_shape(geometry: KvGeometry, num_pieces: int, num_stages: int):
    return pltpu.VMEM(
        (
            num_stages,
            num_pieces,
            CACHE_GROUPS,
            WORD_BYTES,
            staged_lanes(geometry.piece_keys),
        ),
        jnp.uint8,
    )


def decode_scratch_shapes(geometry: KvGeometry, num_heads: int):
    tiles = geometry.block_kv // NUM_LANES
    return (
        staged_keys_shape(
            geometry, DECODE_SLOTS * geometry.pieces, DECODE_STAGES
        ),
        pltpu.VMEM(
            (DECODE_STAGES, DECODE_SLOTS, num_heads, INDEX_HEAD_DIM), FP8_DTYPE
        ),
        pltpu.VMEM(
            (DECODE_STAGES, DECODE_SLOTS, num_heads, NUM_LANES), jnp.bfloat16
        ),
        pltpu.VMEM(
            (DECODE_STAGES, DECODE_SLOTS * tiles, NUM_LANES), jnp.float32
        ),
        pltpu.SMEM((DECODE_STAGES, DECODE_SLOTS + 1), jnp.int32),
        pltpu.SMEM((DECODE_STAGES, DECODE_SLOTS + 1), jnp.int32),
        pltpu.SMEM((DECODE_STAGES, NUM_STAGED), jnp.int32),
        pltpu.SemaphoreType.DMA((NUM_SEMS, DECODE_STAGES)),
    )


def prefill_scratch_shapes(geometry: KvGeometry, num_heads: int):
    return (
        staged_keys_shape(geometry, geometry.pieces, PREFILL_STAGES),
        pltpu.VMEM(
            (PREFILL_STAGES, BLOCK_TOKENS, num_heads, INDEX_HEAD_DIM),
            FP8_DTYPE,
        ),
        pltpu.VMEM(
            (PREFILL_STAGES, BLOCK_TOKENS, num_heads, NUM_LANES),
            jnp.bfloat16,
        ),
        pltpu.VMEM(
            (NUM_SLABS, num_heads * SLAB_TOKENS, INDEX_HEAD_DIM), FP8_DTYPE
        ),
        pltpu.VMEM(
            (NUM_SLABS, num_heads, SLAB_TOKENS, NUM_LANES), jnp.bfloat16
        ),
        pltpu.VMEM(
            (
                PREFILL_STAGES,
                BLOCK_TOKENS,
                score_pitch(geometry.block_kv),
                NUM_LANES,
            ),
            jnp.float32,
        ),
        pltpu.SMEM((PREFILL_STAGES, NUM_ITEM_FIELDS), jnp.int32),
        pltpu.SemaphoreType.DMA((NUM_SEMS, PREFILL_STAGES)),
    )


def indexer_kernel(
    cu_q_lens_ref,
    kv_lens_ref,
    block_table_ref,
    decode_pairs_ref,
    decode_runs_ref,
    prefill_table_ref,
    counts_ref,
    queries_hbm,
    weights_hbm,
    cache_hbm,
    scores_hbm,
    *,
    decode_geometry: KvGeometry,
    prefill_geometry: KvGeometry,
) -> None:
    """Run the decode phase, then the prefill phase, each with its own
    scratch."""
    hbm = queries_hbm, weights_hbm, cache_hbm, scores_hbm
    num_heads = queries_hbm.shape[1]
    pl.run_scoped(
        functools.partial(
            run_decode_phase,
            cu_q_lens_ref,
            kv_lens_ref,
            block_table_ref,
            decode_pairs_ref,
            decode_runs_ref,
            counts_ref,
            *hbm,
            geometry=decode_geometry,
        ),
        *decode_scratch_shapes(decode_geometry, num_heads),
    )
    pl.run_scoped(
        functools.partial(
            run_prefill_phase,
            block_table_ref,
            prefill_table_ref,
            counts_ref,
            *hbm,
            geometry=prefill_geometry,
        ),
        *prefill_scratch_shapes(prefill_geometry, num_heads),
    )


def ceil_log2(values: jax.Array, max_log2: int) -> jax.Array:
    return sum(
        (values > (1 << power)).astype(jnp.int32) for power in range(max_log2)
    )


def request_of(ends: jax.Array, count: int) -> jax.Array:
    """For each of count positions, the request whose range of the cumulative
    ends holds it. A dense compare and sum; a gather lowers to selects."""
    position = jnp.arange(count, dtype=jnp.int32)
    return jnp.sum(ends[None, :] <= position[:, None], axis=1).astype(jnp.int32)


def take_request(values: jax.Array, request: jax.Array) -> jax.Array:
    """values[request] as a dense one-hot sum, for the reason request_of
    gives."""
    batch = values.shape[0]
    hits = request[:, None] == jnp.arange(batch, dtype=jnp.int32)[None, :]
    return jnp.sum(jnp.where(hits, values[None, :], 0), axis=1)


def decode_pair_table(
    q_lens: jax.Array, kv_lens: jax.Array, max_pairs: int
) -> tuple[jax.Array, jax.Array]:
    """The decode requests' (request, kv block) pairs in request order as
    request << REQUEST_SHIFT | block, max_pairs entries and
    DECODE_PAIR_PADDING zeros, and their count."""
    batch = kv_lens.shape[0]
    is_decode = jnp.logical_and(q_lens >= 1, q_lens <= DECODE_MAX_TOKENS)
    request_pairs = jnp.where(is_decode, pl.cdiv(kv_lens, DECODE_BLOCK_KV), 0)
    pair_end = jnp.cumsum(request_pairs).astype(jnp.int32)
    request = jnp.minimum(request_of(pair_end, max_pairs), batch - 1)
    pair = jnp.arange(max_pairs, dtype=jnp.int32)
    block = pair - take_request(pair_end - request_pairs, request)
    table = jnp.where(
        pair < pair_end[-1], (request << REQUEST_SHIFT) | block, 0
    )
    table = jnp.pad(table.astype(jnp.int32), (0, DECODE_PAIR_PADDING))
    return table, pair_end[-1]


def decode_run_table(
    decode_pairs: jax.Array, num_pairs: jax.Array, log2_pair_tokens: jax.Array
) -> jax.Array:
    """Each decode pair's run within its item, zero past num_pairs: item i
    holds pairs [i * pairs_per_item, (i + 1) * pairs_per_item), and a run is
    consecutive pairs of one request."""
    num_entries = decode_pairs.shape[0]
    pair = jnp.arange(num_entries, dtype=jnp.int32)
    entry = pair & ((DECODE_SLOTS >> log2_pair_tokens) - 1)
    request = lax.shift_right_logical(decode_pairs, REQUEST_SHIFT)
    previous = jnp.pad(request, (1, 0), constant_values=-1)[:-1]
    opens = jnp.logical_or(entry == 0, request != previous).astype(jnp.int32)
    # Note (david): a run counts the opens from its item's first pair on, at
    # most DECODE_SLOTS - 1 pairs back: a fixed window XLA sums in one pass.
    padded = jnp.pad(opens, (DECODE_SLOTS - 1, 0))
    runs = -1
    for lag in range(DECODE_SLOTS):
        start = DECODE_SLOTS - 1 - lag
        runs = runs + jnp.where(
            lag <= entry, padded[start : start + num_entries], 0
        )
    return jnp.where(pair < num_pairs, runs, 0)


def prefill_table(
    cu_q_lens: jax.Array, kv_lens: jax.Array, max_q_blocks: int, block_kv: int
) -> jax.Array:
    """The prefill q blocks' fields, field-major: entry f * max_q_blocks + j
    is field f (BLOCK_REQUEST, ...) of q block j, zero past the last; kv
    blocks hold block_kv keys."""
    batch = kv_lens.shape[0]
    q_lens = cu_q_lens[1:] - cu_q_lens[:-1]
    request_blocks = jnp.where(
        q_lens > DECODE_MAX_TOKENS, pl.cdiv(q_lens, BLOCK_TOKENS), 0
    )
    block_end = jnp.cumsum(request_blocks).astype(jnp.int32)
    request = jnp.minimum(request_of(block_end, max_q_blocks), batch - 1)
    ordinal = jnp.arange(max_q_blocks, dtype=jnp.int32)
    index = ordinal - take_request(block_end - request_blocks, request)
    q_start = take_request(cu_q_lens[:-1], request) + index * BLOCK_TOKENS
    q_end = take_request(cu_q_lens[1:], request)
    q_count = jnp.minimum(BLOCK_TOKENS, q_end - q_start)
    frontier = take_request(kv_lens, request) - q_end + q_start + q_count
    # In the order of the BLOCK_* fields.
    fields = (
        request,
        q_start,
        q_count,
        frontier,
        pl.cdiv(frontier, block_kv),
    )
    is_live = ordinal < block_end[-1]
    return jnp.concatenate(
        [jnp.where(is_live, field, 0) for field in fields]
    ).astype(jnp.int32)


def indexer_schedule(
    cu_q_lens: jax.Array,
    kv_lens: jax.Array,
    *,
    max_pairs: int,
    max_q_blocks: int,
    block_kv: int,
) -> tuple[jax.Array, ...]:
    """The call's work as tables, a pure function of the lengths, so XLA can
    build them once per step: the decode pair and run tables, the prefill
    table over kv blocks of block_kv keys, and the counts."""
    q_lens = cu_q_lens[1:] - cu_q_lens[:-1]
    decode_pairs, num_pairs = decode_pair_table(q_lens, kv_lens, max_pairs)
    is_decode = jnp.logical_and(q_lens >= 1, q_lens <= DECODE_MAX_TOKENS)
    log2_pair_tokens = ceil_log2(
        jnp.max(jnp.where(is_decode, q_lens, 1)),
        DECODE_MAX_TOKENS.bit_length() - 1,
    )
    prefill = prefill_table(cu_q_lens, kv_lens, max_q_blocks, block_kv)
    kv_blocks = prefill[
        BLOCK_KV_BLOCKS * max_q_blocks : (BLOCK_KV_BLOCKS + 1) * max_q_blocks
    ]
    # In the order of the COUNT_* fields; a live q block has a kv block.
    counts = jnp.stack([
        pl.cdiv(num_pairs << log2_pair_tokens, DECODE_SLOTS),
        log2_pair_tokens,
        num_pairs,
        jnp.sum(kv_blocks),
        jnp.sum(kv_blocks > 0),
    ]).astype(jnp.int32)
    decode_runs = decode_run_table(decode_pairs, num_pairs, log2_pair_tokens)
    return decode_pairs, decode_runs, prefill, counts


def indexer_operands(
    queries: jax.Array,
    weights: jax.Array,
    index_cache: jax.Array,
    cu_q_lens: jax.Array,
    kv_lens: jax.Array,
    block_table: jax.Array,
    num_columns: int,
) -> tuple[tuple[jax.Array, ...], tuple[jax.Array, ...]]:
    """The kernel's scalar prefetches and HBM inputs."""
    num_tokens, num_heads, _ = queries.shape
    batch = block_table.shape[0]
    # Note (david): a request takes the prefill phase only past
    # DECODE_MAX_TOKENS tokens, so these bound its q blocks; a decode request
    # has a token, so at most min(batch, num_tokens) take the decode phase.
    max_q_blocks = max(
        1,
        num_tokens // BLOCK_TOKENS
        + min(batch, num_tokens // (DECODE_MAX_TOKENS + 1)),
    )
    max_decode_requests = min(batch, num_tokens)
    scalar_prefetches = (
        cu_q_lens,
        kv_lens,
        block_table.reshape(-1),
        *indexer_schedule(
            cu_q_lens,
            kv_lens,
            max_pairs=max_decode_requests * (num_columns // DECODE_BLOCK_KV),
            max_q_blocks=max_q_blocks,
            block_kv=prefill_block_kv(num_heads),
        ),
    )
    # Note (david): the kernel reads a head's weight across lanes, so the
    # weights arrive as lane-broadcast bf16 columns.
    weight_columns = jnp.broadcast_to(
        weights.astype(jnp.bfloat16)[:, :, None],
        (*weights.shape, NUM_LANES),
    )
    # Note (david): XLA may place a small operand in VMEM, where the kernel's
    # copies of it would lower to vector load and store loops; the inputs
    # stay in HBM.
    inputs = tuple(
        pltpu.with_memory_space_constraint(x, pltpu.HBM)
        for x in (queries, weight_columns, index_cache)
    )
    return scalar_prefetches, inputs


def indexer_scores_pallas(
    queries: jax.Array,
    weights: jax.Array,
    index_cache: jax.Array,
    cu_q_lens: jax.Array,
    kv_lens: jax.Array,
    block_table: jax.Array,
    *,
    num_columns: int,
) -> jax.Array:
    """dsa_indexer_scores's pallas_call on checked operands: scores (T,
    num_columns / NUM_LANES, NUM_LANES) f32, row-major per token."""
    page_size = index_cache.shape[-1]
    pages_per_seq = block_table.shape[1]
    scalar_prefetches, inputs = indexer_operands(
        queries,
        weights,
        index_cache,
        cu_q_lens,
        kv_lens,
        block_table,
        num_columns,
    )
    hbm_spec = pl.BlockSpec(memory_space=pltpu.HBM)
    call = pl.pallas_call(
        functools.partial(
            indexer_kernel,
            decode_geometry=kv_geometry(
                DECODE_BLOCK_KV, page_size, pages_per_seq
            ),
            prefill_geometry=kv_geometry(
                prefill_block_kv(queries.shape[1]), page_size, pages_per_seq
            ),
        ),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=len(scalar_prefetches),
            grid=(1,),
            in_specs=[hbm_spec] * len(inputs),
            out_specs=hbm_spec,
        ),
        out_shape=jax.ShapeDtypeStruct(
            (queries.shape[0], num_columns // NUM_LANES, NUM_LANES),
            jnp.float32,
        ),
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("arbitrary",),
            vmem_limit_bytes=vmem_limit_bytes(),
            disable_bounds_checks=True,
        ),
        name="dsa_indexer_scores",
    )
    return call(*scalar_prefetches, *inputs)
