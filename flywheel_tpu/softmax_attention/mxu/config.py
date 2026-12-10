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

"""Block sizes, pipeline shapes and row tiling of the explicit MXU builds."""

import dataclasses
import functools
import math
from typing import NamedTuple

import jax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from flywheel_tpu.core.tiling import round_up
from flywheel_tpu.core.tpu import MXU_COLUMNS, is_mxu_head_dim
from flywheel_tpu.softmax_attention.config import BlockSizes, QKVLayout
from flywheel_tpu.softmax_attention.mxu.pipeline import (
    FRAGMENT_ROWS,
    NUM_SLOTS,
    PipelineDelays,
    PipelineShape,
    num_carried_v_pushes,
)
from flywheel_tpu.softmax_attention.schedule import MxuRowTiles, mxu_row_tiles
from flywheel_tpu.softmax_attention.traits import FwdTraits
from flywheel_tpu.softmax_attention.variant import Variant

# The kv tiles of one rolled loop body: a loop back edge stalls the pipeline's
# last latency chains, so a longer body spreads it thinner.
LOOP_BODY_TILES = 2
# A row's start segment holds its first tile and the next one: a loop body
# finishes the items in flight as plain ones, so a plain tile precedes it.
ROW_START_TILES = 2
assert ROW_START_TILES == LOOP_BODY_TILES
# The rows of a per-seq loop alternate between two row states: the previous
# row finishes after the next one has started.
NUM_ROW_PARITIES = 2
# The most rows of row state a row group of several rows holds.
MAX_GROUP_STATE_ROWS = 4096
# The row groups whose rows a loop's Q and output rings hold: the running
# group's and the next one's.
QUEUED_GROUPS = 2
# A replay's QK result slots: the scores, then probs @ V.
REPLAY_RESULT_SLOTS = 2
# The shallowest pipeline: a QK latency, a carried fragment and a PV latency
# of one tick each.
MIN_PV_POP = 3
# The smaller slot rings pipeline_shape tries are the powers of two below it.
assert NUM_SLOTS & (NUM_SLOTS - 1) == 0, NUM_SLOTS
# A row's final unit holds its last FINAL_UNIT_SPAN whole check units and the
# tiles after them.
FINAL_UNIT_SPAN = 2
# The body of a checked block that finishes its first body's items.
SECOND_BODY = 1
# The fewest loop bodies of a kv block: a row's first body precedes the body
# that ends it.
MIN_BLOCK_BODIES = SECOND_BODY + 1
# The row finish normalizes at most this many rows a step.
FINISH_STEP_ROWS = 256
# The schedule checks each row of a group only against the row before it
# (schedule.varlen_schedule_table), so a group holds at most two rows.
MAX_VARLEN_GROUP_ROWS = 2
# A kv block's page DMAs start at least this many tiles before its first
# tile runs, and this many work items: a row of few fragments a tile runs
# through its tiles fast.
MXU_MIN_PREFETCH_TILES = 6
MXU_MIN_PREFETCH_ITEMS = 448
# A kv block's page DMAs start at least this many blocks before its wait.
MXU_MIN_LEAD_BLOCKS = 2


def is_mxu_pipeline_chip() -> bool:
    """Whether the chip runs the explicit MXU pipeline: MXU result
    accumulators and a tile of scores as wide as an MXU."""
    if jax.default_backend() != "tpu":
        return False
    tpu_info = pltpu.get_tpu_info()
    return bool(tpu_info.num_accumulators) and (
        tpu_info.mxu_column_size == MXU_COLUMNS
    )


def mxu_pipeline_applies(
    *,
    block_sizes: BlockSizes,
    head_dim: int,
    head_dim_v: int,
    transposed_pv: bool,
) -> bool:
    """Whether the chip and the shapes allow the explicit MXU pipeline: a chip
    that runs it, K and V of one head_dim the pipeline takes, and tokens on
    sublanes. A kernel adds its own conditions."""
    return (
        is_mxu_pipeline_chip()
        and head_dim == head_dim_v
        and is_mxu_head_dim(head_dim)
        and block_sizes.qkv_layout == QKVLayout.HEAD_DIM_MINOR
        and not transposed_pv
    )


def mxu_block_sizes(block_sizes: BlockSizes) -> BlockSizes:
    """block_sizes as an explicit MXU build runs them: block_q padded to
    whole fragments, block_kv to whole kv tiles, the kv compute tile one MXU
    tile, and the q compute tile whole fragments that divide block_q."""
    block_q = round_up(block_sizes.block_q, FRAGMENT_ROWS)
    block_q_compute = round_up(block_sizes.block_q_compute, FRAGMENT_ROWS)
    while block_q % block_q_compute:
        block_q_compute -= FRAGMENT_ROWS
    return BlockSizes(
        block_q=block_q,
        block_kv=round_up(block_sizes.block_kv, MXU_COLUMNS),
        block_kv_compute=MXU_COLUMNS,
        block_q_compute=block_q_compute,
        num_stages=block_sizes.num_stages,
        qkv_layout=block_sizes.qkv_layout,
    )


def row_tiles(
    fragments_per_tile: int, shape: PipelineShape = PipelineShape()
) -> MxuRowTiles:
    """How a loop on a pipeline of shape groups the kv tiles of a row of
    fragments_per_tile fragments a tile (schedule.mxu_row_tiles)."""
    return mxu_row_tiles(
        fragments_per_tile,
        num_slots=shape.num_slots,
        qk_pop=shape.delays.qk_pop,
        pv_pop=shape.delays.pv_pop,
        min_start_tiles=ROW_START_TILES,
        min_body_tiles=LOOP_BODY_TILES,
    )


def _scaled_delays(pv_pop: int) -> PipelineDelays:
    """The default delays scaled down to pv_pop: carried fragments in the
    default ratio, at least one, equal QK and PV latencies around them, and
    the default push leads, V's at most pv_issue."""
    default = PipelineDelays()
    num_carried = max(pv_pop * default.num_carried_probs // default.pv_pop, 1)
    qk_pop = (pv_pop - num_carried) // 2
    pv_issue = qk_pop + num_carried
    return PipelineDelays(
        qk_pop=qk_pop,
        pv_issue=pv_issue,
        pv_pop=pv_pop,
        k_push_lead=default.k_push_lead,
        v_push_lead=min(default.v_push_lead, pv_issue),
    )


def _fits_block(
    shape: PipelineShape, fragments_per_tile: int, block_tiles: int
) -> bool:
    """Whether shape's ring holds every result plus a replay's, its start
    segment fits in a block of block_tiles tiles and its bodies tile it."""
    tiles = row_tiles(fragments_per_tile, shape)
    return (
        shape.has_enough_slots
        and shape.delays.qk_pop + REPLAY_RESULT_SLOTS <= shape.num_slots
        and tiles.start_tiles <= block_tiles
        and block_tiles % tiles.body_tiles == 0
    )


@functools.cache
def pipeline_shape(fragments_per_tile: int, block_tiles: int) -> PipelineShape:
    """The pipeline of rows of fragments_per_tile fragments a tile whose
    start segment runs inside one kv block of block_tiles tiles. A block of
    at least default pv_pop items takes the default pipeline, and the caller
    pads it to whole default bodies. A smaller block takes the deepest
    shallower pipeline that fits it, on the smallest ring that holds it."""
    default = PipelineShape()
    if block_tiles * fragments_per_tile >= default.delays.pv_pop:
        return default
    ring_sizes = [1 << power for power in range(NUM_SLOTS.bit_length())]
    for pv_pop in range(block_tiles * fragments_per_tile, MIN_PV_POP - 1, -1):
        for num_slots in ring_sizes:
            shape = PipelineShape(_scaled_delays(pv_pop), num_slots)
            if _fits_block(shape, fragments_per_tile, block_tiles):
                return shape
    raise NotImplementedError(
        f"no explicit MXU pipeline runs {fragments_per_tile} fragments a tile"
        f" in kv blocks of {block_tiles} tiles."
    )


def group_capacity(
    fragments_per_tile: int, shape: PipelineShape = PipelineShape()
) -> int:
    """The most rows of a row group: one per tile of a start segment, or one
    when their row states would hold more than MAX_GROUP_STATE_ROWS rows."""
    start_tiles = row_tiles(fragments_per_tile, shape).start_tiles
    if start_tiles * fragments_per_tile * FRAGMENT_ROWS > MAX_GROUP_STATE_ROWS:
        return 1
    return start_tiles


def mxu_row_layout(fragments_per_tile: int) -> tuple[MxuRowTiles, int]:
    """(row tiles, group capacity) of rows of fragments_per_tile fragments
    a tile, as a schedule table groups them (schedule.mxu_row_groups)."""
    return row_tiles(fragments_per_tile), group_capacity(fragments_per_tile)


def num_row_states(fragments_per_tile: int) -> int:
    """The row states of a loop whose row groups alternate between
    NUM_ROW_PARITIES parities."""
    return NUM_ROW_PARITIES * group_capacity(fragments_per_tile)


def zeroes_row_start(
    fragments_per_tile: int, shape: PipelineShape = PipelineShape()
) -> bool:
    """Whether a row starts its accumulator at zero: a tile of fewer items
    than pv_pop leaves first-tile items in flight past the start segment,
    where a loop body finishes them as later ones."""
    return fragments_per_tile < shape.delays.pv_pop


def pivot_kept_rows(window: tuple[int | None, int | None]) -> int | None:
    """The most q rows a per-seq block of an explicit build keeps under
    window, so that every kept row sees the first key the last kept row
    sees; None keeps whole blocks."""
    left, right = window
    if left is None or right is None:
        return None
    return left + right + 1


def dense_uses_mxu_pipeline(
    *,
    variant: Variant,
    block_sizes: BlockSizes,
    head_dim: int,
    head_dim_v: int,
    transposed_pv: bool,
) -> bool:
    """Whether a dense build runs on the explicit MXU pipeline. The loop scales
    its scores by the static Q scale, so it takes no kv descales."""
    return not variant.has_kv_scales and mxu_pipeline_applies(
        block_sizes=block_sizes,
        head_dim=head_dim,
        head_dim_v=head_dim_v,
        transposed_pv=transposed_pv,
    )


def dense_body_tiles(num_fragments: int) -> int:
    """The kv tiles of a loop body of rows of num_fragments fragments: whole
    slot ring laps of items (row_tiles)."""
    return row_tiles(num_fragments).body_tiles


def has_static_causal_blocks(variant: Variant, block_sizes: BlockSizes) -> bool:
    """Whether a build's mask is a static causal one of whole square blocks,
    which the static plan lists."""
    return (
        variant.window == (None, 0)
        and not variant.runtime_causal_offset
        and block_sizes.block_q == block_sizes.block_kv
        and variant.causal_offset % block_sizes.block_kv == 0
    )


def holds_masked_bodies(block_sizes: BlockSizes) -> bool:
    """Whether blocks of block_sizes run masked loop bodies or edge segments:
    kv blocks of whole loop bodies, at least MIN_BLOCK_BODIES."""
    block_q, block_kv = block_sizes.block_q, block_sizes.block_kv
    body_keys = dense_body_tiles(block_q // FRAGMENT_ROWS) * MXU_COLUMNS
    return (
        block_kv % body_keys == 0 and block_kv >= MIN_BLOCK_BODIES * body_keys
    )


def masks_single_block_rows(
    variant: Variant, block_sizes: BlockSizes, num_kv_blocks: int
) -> bool:
    """Whether every row of a build runs the kv axis's one block as one segment
    that masks its items: under a mask without a static causal plan."""
    return (
        num_kv_blocks == 1
        and variant.window != (None, None)
        and not has_static_causal_blocks(variant, block_sizes)
    )


def dense_mxu_runs_blocks(
    variant: Variant, block_sizes: BlockSizes, num_kv_blocks: int
) -> bool:
    """Whether the explicit dense loop runs a build of block_sizes over
    num_kv_blocks kv blocks: any without a mask or under a static causal one of
    whole square blocks; under another mask, blocks that hold masked loop
    bodies, or a kv axis of one block."""
    if variant.window == (None, None) or has_static_causal_blocks(
        variant, block_sizes
    ):
        return True
    return holds_masked_bodies(block_sizes) or num_kv_blocks == 1


def dense_has_checked_units(num_kv_blocks: int, num_fragments: int) -> bool:
    """Whether rows of up to num_kv_blocks kv blocks and num_fragments fragments
    have a check unit before their final unit: none does unless loop bodies are
    LOOP_BODY_TILES tiles."""
    return (
        num_kv_blocks > FINAL_UNIT_SPAN
        and not zeroes_row_start(num_fragments)
        and dense_body_tiles(num_fragments) == LOOP_BODY_TILES
    )


def paged_uses_mxu_pipeline(
    *,
    block_sizes: BlockSizes,
    head_dim: int,
) -> bool:
    """Whether a paged build runs on the explicit MXU pipeline."""
    return mxu_pipeline_applies(
        block_sizes=block_sizes,
        head_dim=head_dim,
        head_dim_v=head_dim,
        transposed_pv=False,
    )


def explicit_paged_block_kv(block_kv: int, tiles: MxuRowTiles) -> int:
    """block_kv padded to whole loop bodies of MXU tiles of the default
    pipeline, at least a row's start segment, which runs inside one block."""
    num_tiles = max(-(-block_kv // MXU_COLUMNS), tiles.start_tiles)
    return round_up(num_tiles, tiles.body_tiles) * MXU_COLUMNS


def paged_mxu_block_sizes(block_sizes: BlockSizes, gqa_fold: int) -> BlockSizes:
    """block_sizes as an explicit paged build runs them: block_kv padded to
    whole loop bodies, at least a start segment, which runs inside one
    block; Q and output rings of QUEUED_GROUPS row groups."""
    blocks = mxu_block_sizes(block_sizes)
    fragments_per_tile = gqa_fold * blocks.block_q // FRAGMENT_ROWS
    return dataclasses.replace(
        blocks,
        block_kv=explicit_paged_block_kv(
            blocks.block_kv, row_tiles(fragments_per_tile)
        ),
        num_stages=QUEUED_GROUPS * group_capacity(fragments_per_tile),
    )


class BlockRing(NamedTuple):
    """The kv block ring: num_slots block slots, plus one past them for a
    replay's tile. The segment that waits for a block starts every page DMA
    of the block lead_blocks blocks after it."""

    num_slots: int
    lead_blocks: int

    @property
    def replay_slot(self) -> int:
        return self.num_slots

    @property
    def num_staging_slots(self) -> int:
        return self.num_slots + 1


def block_ring(group_rows: int, block_kv: int) -> BlockRing:
    """The kv block ring of rows of group_rows rows over kv blocks of
    block_kv keys. A block is waited for as the segment before its first
    tile starts, and the stream keeps lead_blocks blocks started past it:
    a block's first tile runs a loop body and lead_blocks whole blocks after
    its DMAs start, at least MXU_MIN_PREFETCH_TILES tiles and
    MXU_MIN_PREFETCH_ITEMS items. The slots hold the running block, the one
    waited for, the lead blocks and, while a pending V push may still read
    it, the block before the running one; the lead takes the slots a power
    of two leaves."""
    fragments_per_tile = group_rows // FRAGMENT_ROWS
    tiles = row_tiles(fragments_per_tile)
    block_tiles = block_kv // MXU_COLUMNS
    # Note (david): a tile's V is read at its V push, which may run in the
    # segment after the tile's; such tiles lie in the last segment, so in the
    # block before the running one.
    num_unread_tiles = num_carried_v_pushes(
        PipelineDelays(), fragments_per_tile
    )
    assert num_unread_tiles <= tiles.unit_tiles, (num_unread_tiles, tiles)
    num_unread_blocks = int(num_unread_tiles > 0)
    lead_tiles = max(
        MXU_MIN_PREFETCH_TILES,
        -(-MXU_MIN_PREFETCH_ITEMS // fragments_per_tile),
    )
    min_lead_blocks = max(
        -(-(lead_tiles - tiles.body_tiles) // block_tiles), MXU_MIN_LEAD_BLOCKS
    )
    num_slots = pl.next_power_of_2(2 + num_unread_blocks + min_lead_blocks)
    return BlockRing(
        num_slots=num_slots,
        lead_blocks=num_slots - 2 - num_unread_blocks,
    )


def varlen_uses_mxu_pipeline(
    *,
    block_sizes: BlockSizes,
    head_dim: int,
    head_dim_v: int,
    transposed_pv: bool,
) -> bool:
    """Whether a varlen build runs on the explicit MXU pipeline."""
    return mxu_pipeline_applies(
        block_sizes=block_sizes,
        head_dim=head_dim,
        head_dim_v=head_dim_v,
        transposed_pv=transposed_pv,
    )


def varlen_gqa_fold(q_heads_per_kv_head: int, is_token_major: bool) -> int:
    """The q heads a pipeline head stacks: those of one kv head, or one on a
    token-major Q, whose heads ride the lanes of one staged row."""
    return 1 if is_token_major else q_heads_per_kv_head


def varlen_group_rows(fragments_per_tile: int, shape: PipelineShape) -> int:
    """The most rows of a row group of an explicit varlen build on a
    pipeline of shape."""
    return min(group_capacity(fragments_per_tile, shape), MAX_VARLEN_GROUP_ROWS)


def varlen_pipeline_shape(traits: FwdTraits) -> PipelineShape:
    """The pipeline of the build's rows, whose start segment runs inside
    one kv block."""
    return pipeline_shape(
        traits.group_bq // FRAGMENT_ROWS, traits.num_k_compute_tiles
    )


def varlen_mxu_groups(traits: FwdTraits) -> tuple[MxuRowTiles, int]:
    """(row tiles, group capacity) of the build's rows, for its schedule."""
    fragments_per_tile = traits.group_bq // FRAGMENT_ROWS
    shape = varlen_pipeline_shape(traits)
    return (
        row_tiles(fragments_per_tile, shape),
        varlen_group_rows(fragments_per_tile, shape),
    )


def explicit_block_kv(block_kv: int, fragments_per_tile: int) -> int:
    """block_kv in whole MXU tiles, at least ROW_START_TILES, padded to
    whole loop bodies of the pipeline it takes
    (pipeline_shape)."""
    num_tiles = round_up(
        max(-(-block_kv // MXU_COLUMNS), ROW_START_TILES), LOOP_BODY_TILES
    )
    tiles = row_tiles(
        fragments_per_tile, pipeline_shape(fragments_per_tile, num_tiles)
    )
    return round_up(num_tiles, tiles.body_tiles) * MXU_COLUMNS


def varlen_mxu_block_sizes(
    block_sizes: BlockSizes,
    gqa_fold: int,
    window: tuple[int | None, int | None],
) -> BlockSizes:
    """The blocks of an explicit varlen build whose pipeline head stacks
    gqa_fold q heads; block_q counts tokens per head and, under a window
    bounded on both sides, follows the rows a block keeps. block_q_compute
    is the row finish's step."""
    block_q = round_up(block_sizes.block_q, FRAGMENT_ROWS)
    max_kept_rows = pivot_kept_rows(window)
    if max_kept_rows is not None:
        # The smallest per-head block whose folded rows fill whole laps.
        lap_rows = NUM_SLOTS // math.gcd(NUM_SLOTS, gqa_fold) * FRAGMENT_ROWS
        block_q = max(
            min(block_q, max_kept_rows // lap_rows * lap_rows), lap_rows
        )
    block_q_compute = FRAGMENT_ROWS
    while (
        2 * block_q_compute * gqa_fold <= FINISH_STEP_ROWS
        and block_q % (2 * block_q_compute) == 0
    ):
        block_q_compute *= 2
    fragments_per_tile = gqa_fold * block_q // FRAGMENT_ROWS
    block_kv = explicit_block_kv(block_sizes.block_kv, fragments_per_tile)
    shape = pipeline_shape(fragments_per_tile, block_kv // MXU_COLUMNS)
    return BlockSizes(
        block_q=block_q,
        block_kv=block_kv,
        block_kv_compute=MXU_COLUMNS,
        block_q_compute=block_q_compute,
        num_stages=QUEUED_GROUPS * varlen_group_rows(fragments_per_tile, shape),
        qkv_layout=QKVLayout.HEAD_DIM_MINOR,
    )
