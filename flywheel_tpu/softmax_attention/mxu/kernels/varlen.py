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

"""Packed varlen forward main loop on the explicit MXU pipeline."""

# A build with traits.uses_mxu_pipeline runs varlen_mxu_fwd_body in place of
# kernels/fwd_varlen.py's packed_fwd_body. A pipeline head stacks the q heads of
# one kv head, which share every K and V tile. A row runs its live kv tiles in a
# start segment, then loop bodies; its last tile stays in flight into the next
# row's start segment, so rows alternate between NUM_ROW_PARITIES row states.
# Under a left window bound a row starts in its pivot tile, which every kept row
# sees. The overflow guard checks a row by check units of UNIT_TILES tiles and
# replays a flagged unit from its checkpoint.

# Dimensions.
#   D, Dv     head_dim_qk and head_dim_v
#   bq, bkv   q rows and kv keys of a block (traits.bq, traits.bkv)
#   *G        a head-group axis, present when group_heads > 1
#   group_bq  q rows of a pipeline head: gqa_fold * bq (traits.group_bq)
#   states    row states of the loop's scratch: NUM_ROW_PARITIES per group row
#   L         lanes of a row-state row (NUM_LANES); every lane holds the row's
#             value

import dataclasses
from collections.abc import (
    Callable,
)
from functools import cached_property, partial
from typing import NamedTuple

import jax
import jax.numpy as jnp
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from flywheel_tpu.core.tpu import BF16_TILE_ROWS, MXU_COLUMNS, NUM_LANES
from flywheel_tpu.softmax_attention.block_stream import (
    BlockDesc,
    RowVisits,
    needs_kv_load,
    varlen_ahead_desc,
    varlen_first_blocks,
    varlen_visits,
)
from flywheel_tpu.softmax_attention.config import QKVLayout
from flywheel_tpu.softmax_attention.dma import drain
from flywheel_tpu.softmax_attention.fwd_call import staged_shape
from flywheel_tpu.softmax_attention.fwd_io import (
    NUM_KV_STAGES,
    NUM_SEMS,
    KVRefs,
    OutRefs,
    QRefs,
    RowFinish,
    copy_row_lse,
    copy_row_out,
    fill_packed_tail,
    o_copy,
    row_out_slot,
    start_kv_block,
    start_q_row,
    wait_kv_block,
    wait_rotated_kv_block,
    wait_rotated_q_row,
    wait_row_out_slot,
)
from flywheel_tpu.softmax_attention.mxu.config import (
    LOOP_BODY_TILES,
    NUM_ROW_PARITIES,
    REPLAY_RESULT_SLOTS,
    ROW_START_TILES,
    row_tiles,
    varlen_group_rows,
    varlen_pipeline_shape,
    zeroes_row_start,
)
from flywheel_tpu.softmax_attention.mxu.pipeline import (
    FRAGMENT_ROWS,
    FragmentOps,
    MxuPipeline,
    PipelineState,
    Tail,
    WorkItem,
)
from flywheel_tpu.softmax_attention.mxu.row_state import (
    ENTRY_PARITY,
    NUM_CHECKPOINTS,
    UNIT_TILES,
    FlaggedTailOps,
    LargestSums,
    RowCheckpoints,
    TileBounds,
    UnitCheckpoint,
    accumulate_fragment,
    aligned_rows,
    first_final_unit,
    fold_fragment_scores,
    fold_replayed_fragment,
    fold_unit_end_scores,
    for_each_later_row,
    fragment_rows,
    guard_flag,
    masked_logits,
    per_seq_geometry,
    pivot_order,
    replay_matmul,
    row_finish_state,
    stage_row_finish,
    tile_bounds,
)
from flywheel_tpu.softmax_attention.schedule import FwdSchedule, ScheduleRow
from flywheel_tpu.softmax_attention.traits import FwdTraits
from flywheel_tpu.softmax_attention.variant import Variant, VariantOperands

# A row group's later rows read their tiles from its first row's kv block, at
# offsets on the bf16 tile grid.
TILE_START_ROWS = BF16_TILE_ROWS
# A key index past every packed kv axis: a tile from it hides every key.
DEAD_KEY = 1 << 30


def chunk_rows(
    traits: FwdTraits, chunk: jax.Array | int, head: jax.Array | int
) -> pl.Slice:
    """The row-state rows of chunk chunk of folded head head; rows run (q
    compute tile, folded head, token), as the row finish reads them."""
    token = chunk * FRAGMENT_ROWS
    q_tile = token // traits.bq_compute
    first_row = (
        q_tile * traits.frag_rows
        + head * traits.bq_compute
        + token % traits.bq_compute
    )
    return pl.ds(aligned_rows(first_row), FRAGMENT_ROWS)


class TileMask(NamedTuple):
    """What masks a kv tile: its kv block and its first packed key."""

    kv: jax.Array
    first_key: jax.Array


def row_tile_bounds(
    traits: FwdTraits, schedule: FwdSchedule, ctx: ScheduleRow, mask: TileMask
) -> TileBounds:
    """The bounds of a tile of the row of ctx, rows counted from the row's
    first token. Keys below the block's own first belong to the block before."""
    bounds = tile_bounds(
        per_seq_geometry(schedule, ctx),
        mask.first_key,
        owned_key=ctx.kv_base + mask.kv * traits.bkv,
    )
    return bounds.from_row(ctx.q_tok)


def staged_q_head(
    traits: FwdTraits, q_slot_ref: jax.Ref, head: jax.Array | int
) -> jax.Ref:
    """Folded head head's (bq, head_dim) rows of a Q staging slot."""
    if traits.group_heads == 1:
        return q_slot_ref
    return q_slot_ref.at[head]


def fill_padding_tiles(
    traits: FwdTraits,
    packed_q_end: jax.Array,
    stage_ref: jax.Ref,
    finish: RowFinish,
    fill_value: float,
) -> None:
    """fwd_io.fill_packed_padding as a loop over the stage slot's tiles."""
    # Note (david): the compiler predicates fill_packed_padding's whole-slot
    # select into every row's finish; a loop of no step costs next to nothing.
    stage_slot = stage_ref.at[lax.rem(finish.out_count, traits.num_stages)]
    num_tiles = traits.bq // FRAGMENT_ROWS
    first_tile = jnp.clip(
        (packed_q_end - finish.q_tok) // FRAGMENT_ROWS, 0, num_tiles
    )
    leading = (slice(None),) * (len(stage_slot.shape) - 2)

    def _fill_tile(tile, carry):
        first_row = pl.multiple_of(tile * FRAGMENT_ROWS, FRAGMENT_ROWS)
        index = (*leading, pl.ds(first_row, FRAGMENT_ROWS), slice(None))
        staged = stage_slot[index]
        rows = (
            finish.q_tok
            + first_row
            + lax.broadcasted_iota(jnp.int32, staged.shape, staged.ndim - 2)
        )
        stage_slot[index] = jnp.where(
            rows < packed_q_end, staged, jnp.asarray(fill_value, staged.dtype)
        )
        return carry

    lax.fori_loop(first_tile, num_tiles, _fill_tile, None)


class TileRef(NamedTuple):
    """A segment's kv tile: its staging slot, first key row in it, and mask."""

    slot: jax.Array
    start: jax.Array
    mask: TileMask


class TileMember(NamedTuple):
    """The row of a tile key: its Q slot, schedule row and row state refs."""

    q_slot: jax.Array | int
    ctx: ScheduleRow
    row_max_vmem_ref: jax.Ref  # [group_bq, L] f32
    row_sum_vmem_ref: jax.Ref  # [group_bq, L] f32
    o_vmem_ref: jax.Ref  # [group_bq, Dv] f32


def tile_rows(start: jax.Array) -> pl.Slice:
    """The MXU_COLUMNS key rows of a staged block from start on."""
    return pl.ds(pl.multiple_of(start, TILE_START_ROWS), MXU_COLUMNS)


@dataclasses.dataclass(frozen=True, eq=False)
class VarlenFragmentOps:
    """The FragmentOps of a segment of the row of ctx. tiles places each tile
    key, and members names its row in a segment of several rows. row_starts
    says per tile key whether the tile starts its row; empty, none does."""

    traits: FwdTraits
    variant: Variant
    schedule: FwdSchedule
    ctx: ScheduleRow
    q_vmem_ref: jax.Ref  # [q slots, *G, bq, D] Q staging ring
    q_slot: jax.Array
    k_vmem_ref: jax.Ref  # [kv slots, bkv, D] K staging ring
    v_vmem_ref: jax.Ref  # [kv slots, bkv, Dv] V staging ring
    row_max_vmem_ref: jax.Ref  # [group_bq, L] f32
    row_sum_vmem_ref: jax.Ref  # [group_bq, L] f32
    o_vmem_ref: jax.Ref  # [group_bq, Dv] f32
    tiles: tuple[TileRef, ...]
    unit_end: UnitCheckpoint | None = None
    members: tuple[TileMember, ...] = ()
    row_starts: tuple[bool | jax.Array, ...] = ()

    def member(self, tile: int) -> TileMember:
        """The row of tile key tile."""
        if self.members:
            return self.members[tile]
        return TileMember(
            self.q_slot,
            self.ctx,
            self.row_max_vmem_ref,
            self.row_sum_vmem_ref,
            self.o_vmem_ref,
        )

    def is_row_start(self, tile: int) -> bool | jax.Array:
        return bool(self.row_starts) and self.row_starts[tile]

    def _tile_rows(self, tile: int) -> tuple[jax.Array, pl.Slice]:
        ref = self.tiles[tile]
        return ref.slot, tile_rows(ref.start)

    # A V handle: the tile's staging slot and first key row in it.
    v_handle_words = 2

    def v_handle(self, tile: int) -> tuple[jax.Array, ...]:
        ref = self.tiles[tile]
        return (ref.slot, ref.start)

    def v_tile_at(self, handle: tuple[jax.Array, ...]) -> jax.Array:
        slot, start = handle
        return self.v_vmem_ref[slot, tile_rows(start), :]

    def k_tile(self, tile: int) -> jax.Array:
        slot, rows = self._tile_rows(tile)
        return self.k_vmem_ref[slot, rows, :]

    def v_tile(self, tile: int) -> jax.Array:
        slot, rows = self._tile_rows(tile)
        return self.v_vmem_ref[slot, rows, :]

    def q_fragment(self, item: WorkItem) -> jax.Array:
        chunk, head = item.fragment
        q_slot = self.member(item.tile).q_slot
        q_ref = staged_q_head(self.traits, self.q_vmem_ref.at[q_slot], head)
        return q_ref[fragment_rows(chunk), :]

    @cached_property
    def masks(self) -> tuple[TileBounds, ...]:
        """Each tile's bounds; with one q head a pipeline head they count
        from each fragment row. The cache holds values of the trace that
        first reads it, so each branch of a cond builds its own ops."""
        bounds = tuple(
            row_tile_bounds(
                self.traits, self.schedule, self.member(key).ctx, tile.mask
            )
            for key, tile in enumerate(self.tiles)
        )
        if self.traits.gqa_fold > 1:
            return bounds
        return tuple(tile.from_fragment_rows() for tile in bounds)

    def rows(self, item: WorkItem) -> pl.Slice:
        """The row-state rows of item's fragment."""
        chunk, head = item.fragment
        return chunk_rows(self.traits, chunk, head)

    def masked_scores(self, item: WorkItem, scores: jax.Array) -> jax.Array:
        """item's raw scores as masked log2-unit logits."""
        chunk, _ = item.fragment
        return masked_logits(
            self.variant, scores, self.masks[item.tile], chunk * FRAGMENT_ROWS
        )

    def takes_anchor(self, item: WorkItem) -> None:
        """None: every row takes its anchor at its row start."""
        del item

    def is_unit_end(self, item: WorkItem) -> bool:
        return self.unit_end is not None and item.tile == self.unit_end.tile

    def softmax(self, item: WorkItem, scores: jax.Array) -> jax.Array:
        rows, masked = self.rows(item), self.masked_scores(item, scores)
        member = self.member(item.tile)
        if not self.is_unit_end(item):
            return fold_fragment_scores(
                member.row_max_vmem_ref,
                member.row_sum_vmem_ref,
                rows,
                masked,
                is_row_start=self.is_row_start(item.tile),
            )
        assert self.is_row_start(item.tile) is False, item
        return fold_unit_end_scores(
            member.row_max_vmem_ref,
            member.row_sum_vmem_ref,
            rows,
            masked,
            self.unit_end,
        )

    def accumulate(self, item: WorkItem, weighted_values: jax.Array) -> None:
        accumulate_fragment(
            self.member(item.tile).o_vmem_ref,
            self.rows(item),
            weighted_values,
            is_row_start=self.is_row_start(item.tile),
            checkpoint_o_ref=self.unit_end.o_vmem_ref
            if self.is_unit_end(item)
            else None,
        )


class KVStream(NamedTuple):
    """The kv ring while block j runs: the slots of blocks j, j + 1 and
    j + 2, whether j + 2 is in flight, and the descriptors of j + 1, j + 2."""

    slot: jax.Array
    next_slot: jax.Array
    ahead_slot: jax.Array
    is_ahead_fresh: jax.Array
    next_desc: BlockDesc
    ahead_desc: BlockDesc


# What a tile segment hands to the next: the pipeline's carried values, the kv
# stream and the masks of the segment's last unit of tiles.
TileCarry = tuple[tuple[jax.Array, ...], KVStream, tuple[TileMask, ...]]


class RowSpan(NamedTuple):
    """A row's live kv tiles in run order (_tile_place).
    pivot_block counts from lo, num_pivot_tiles of its tiles run first, and
    next_row_tile is the next row's first tile."""

    lo: jax.Array
    first_tile: jax.Array
    num_tiles: jax.Array
    pivot_block: jax.Array
    pivot_tile: jax.Array
    num_pivot_tiles: jax.Array
    next_row_tile: jax.Array


def pivot_block(
    traits: FwdTraits, lo: jax.Array, hi: jax.Array, ctx: ScheduleRow
) -> jax.Array:
    """The kv block a row visits first under a left window bound: the one
    with the first key its last kept row sees, which every kept row sees."""
    return jnp.clip((ctx.last_anchor_key - ctx.kv_base) // traits.bkv, lo, hi)


def pivot_visits(
    traits: FwdTraits, lo: jax.Array, hi: jax.Array, ctx: ScheduleRow
) -> RowVisits:
    """A row's blocks under a left window bound: pivot, down to lo, up to hi."""
    pivot = pivot_block(traits, lo, hi, ctx) - lo
    return RowVisits(hi - lo + 1, lambda visit: lo + pivot_order(pivot, visit))


class GridRow(NamedTuple):
    """A grid row: its group's first head, last kv block and first q token."""

    base_head: jax.Array
    hi: jax.Array
    ctx: ScheduleRow
    q_tok: jax.Array


class RowRun(NamedTuple):
    """A row while its tiles run: its Q slot, row-state index, live tiles
    and grid row, and the first two block descriptors of the next group."""

    q_slot: jax.Array
    state: jax.Array
    span: RowSpan
    row: GridRow
    ahead: tuple[BlockDesc, BlockDesc]


class FinishedGroup(NamedTuple):
    """A row group whose last tiles are in flight when the next group starts.
    is_live is 0 for the entry tile's rows; is_short, its rows share its
    start segment; prev_out_tok, the first token of the row written before."""

    is_live: jax.Array
    base_head: jax.Array
    first_si: jax.Array
    num_rows: jax.Array
    is_short: jax.Array
    parity: jax.Array
    q_count: jax.Array
    out_count: jax.Array
    prev_out_tok: jax.Array


class VarlenRowCarry(NamedTuple):
    """What a row group hands to the next. finished is the group in flight,
    last_mask the masks of a lone row's last unit of tiles, prev_out_tok the
    last row's first token and num_rows the output copies started."""

    q_count: jax.Array
    stream: KVStream
    probs: tuple[jax.Array, ...]
    finished: FinishedGroup
    last_mask: tuple[TileMask, ...]
    prev_out_tok: jax.Array
    num_rows: jax.Array


class ReplayedRow(NamedTuple):
    """A row as a replay recomputes it: its staged Q (slot q_slot of
    q_vmem_ref), row-state index, live tiles, schedule row and kv head."""

    q_vmem_ref: jax.Ref  # [q slots, *G, bq, D] Q staging ring
    q_slot: jax.Array | int
    state: jax.Array
    span: RowSpan
    ctx: ScheduleRow
    kv_head: jax.Array


def varlen_mxu_fwd_body(
    traits: FwdTraits,
    variant: Variant,
    schedule: FwdSchedule,
    q_refs: QRefs,
    kv_refs: KVRefs,
    out_refs: OutRefs,
    row_refs: tuple[jax.Ref, ...],
    *,
    operands: VariantOperands,
) -> None:
    """Stream packed rows on the explicit MXU pipeline, including the
    entry and drain tiles that keep the pipeline full across rows."""
    assert traits.is_per_seq and traits.uses_mxu_pipeline, traits
    assert variant.window == (None, None), variant.window
    # masked_logits scales the scores by the static Q scale.
    assert not variant.has_kv_scales, variant
    variant.check_operands(operands)
    (
        row_max_vmem_ref,
        row_sum_vmem_ref,
        o_vmem_ref,
        checkpoint_sum_vmem_ref,
        checkpoint_o_vmem_ref,
        replay_q,
        replay_k,
        replay_v,
        *rotary_stages,
        guard_smem_ref,
        unit_guard_smem_ref,
        replay_dma,
    ) = row_refs
    replay_q_coeff = rotary_stages.pop(0) if traits.rotary_dim else None
    replay_k_coeff = (
        rotary_stages.pop(0) if traits.rotary_dim and traits.rotary_k else None
    )
    assert not rotary_stages
    replay_q_refs = dataclasses.replace(
        q_refs,
        vmem_ref=replay_q,
        rotary_vmem_ref=replay_q_coeff,
        dma_sems=replay_dma,
    )
    replay_kv_refs = dataclasses.replace(
        kv_refs,
        k_vmem_ref=replay_k,
        v_vmem_ref=replay_v,
        rotary_vmem_ref=replay_k_coeff,
        dma_sems=replay_dma,
    )
    shape = varlen_pipeline_shape(traits)

    num_fragments = traits.group_bq // FRAGMENT_ROWS
    pipeline = MxuPipeline.allocate(
        shape,
        head_dim_v=traits.head_dim_v,
        has_mode_free_accumulate=zeroes_row_start(num_fragments, shape),
    )
    tiling = row_tiles(num_fragments, shape)
    num_slots = tiling.start_tiles
    group_rows = varlen_group_rows(num_fragments, shape)
    num_block_tiles = traits.num_k_compute_tiles
    num_chunks = traits.bq // FRAGMENT_ROWS
    half_items = num_chunks // 2 * traits.gqa_fold
    has_half_tiles = (
        num_chunks % 2 == 0
        and half_items % pipeline.num_slots == 0
        and half_items >= pipeline.delays.pv_pop
        and tiling.unit_tiles == 1
        and tiling.start_tiles == ROW_START_TILES
    )
    has_left_window = schedule.window[0] is not None
    row_visits = partial(pivot_visits, traits) if has_left_window else None

    def _run_grid():
        carry = _run_entry_tile(_first_row_carry())
        carry = lax.fori_loop(
            0,
            schedule.num_head_groups,
            lambda g, head_carry: lax.fori_loop(
                0,
                schedule.num_groups,
                lambda index, group_carry: _run_group(g, index, group_carry),
                head_carry,
            ),
            carry,
        )
        _finish_last_row(carry)

    def _run_group(
        g: jax.Array, index: jax.Array, carry: VarlenRowCarry
    ) -> VarlenRowCarry:
        """Row group index of head group g: its start segment, with the
        finish of the group before staged behind it, then a lone row's other
        tiles. The group's last tiles stay in flight."""
        finished = carry.finished
        parity = NUM_ROW_PARITIES - 1 - finished.parity
        first_si, num_rows = schedule.row_group(index)
        next_g, next_index, is_last = _group_after(g, index)
        next_first_si, next_num_rows = schedule.row_group(next_index)
        span, row, ahead = _group_plan(g, first_si, next_g, next_first_si)
        _wait_group_q(carry.q_count, num_rows)

        @pl.when(jnp.logical_not(is_last))
        def _prefetch_q():
            _start_group_q(
                next_g, carry.q_count + num_rows, next_first_si, next_num_rows
            )

        run = RowRun(
            _q_slot(carry.q_count),
            _row_state(parity, 0),
            span,
            row,
            ahead,
        )
        stream = _step_block(carry.stream, jnp.bool_(True), run, 0)
        is_last_half = _is_last_tile_half(span, row)
        first_finish = _member_finish(finished, 0, finished.prev_out_tok)
        wait_row_out_slot(
            traits,
            out_refs,
            first_finish,
            row_out_slot(traits, first_finish),
        )
        slots = _slot_tiles(first_si, num_rows, run, stream, carry.q_count)
        probs, last_mask = _start_row(
            carry, run, stream, slots, num_rows > 1, is_last_half
        )
        _complete_group(
            finished, _tile_tail(run.q_slot, run.state, row.ctx, last_mask)
        )
        probs, stream, last_mask = _run_tiles(
            (probs, stream, last_mask), run, is_last_half
        )
        _, _, last_ctx = schedule.row_interval(first_si + num_rows - 1)
        return VarlenRowCarry(
            q_count=carry.q_count + num_rows,
            stream=stream,
            probs=probs,
            finished=FinishedGroup(
                is_live=jnp.int32(1),
                base_head=row.base_head,
                first_si=first_si,
                num_rows=num_rows,
                is_short=(num_rows > 1).astype(jnp.int32),
                parity=jnp.int32(parity),
                q_count=carry.q_count,
                out_count=carry.num_rows,
                prev_out_tok=carry.prev_out_tok,
            ),
            last_mask=last_mask,
            prev_out_tok=schedule.q_token(last_ctx),
            num_rows=carry.num_rows + num_rows,
        )

    def _group_plan(
        g: jax.Array,
        first_si: jax.Array,
        next_g: jax.Array,
        next_first_si: jax.Array,
    ) -> tuple[RowSpan, GridRow, tuple[BlockDesc, BlockDesc]]:
        """The live tiles and grid row of a group's first row, and the first
        two block descriptors of the group after it."""
        lo, hi, ctx = schedule.row_interval(first_si)
        first_next_desc, second_next_desc, next_interval = varlen_first_blocks(
            traits, schedule, next_g, next_first_si, row_visits
        )
        next_row_tile = _first_run_tile(*next_interval)
        span = RowSpan(lo, *_row_span(lo, hi, ctx), next_row_tile)
        row = GridRow(g * traits.group_heads, hi, ctx, schedule.q_token(ctx))
        return span, row, (first_next_desc, second_next_desc)

    def _start_row(
        carry: VarlenRowCarry,
        run: RowRun,
        stream: KVStream,
        slots: tuple[tuple[TileRef, ...], tuple[TileMember, ...]],
        is_short: jax.Array,
        is_last_half: jax.Array | bool,
    ) -> tuple[tuple[jax.Array, ...], tuple[TileMask, ...]]:
        """The group's start segment, one copy a parity and kind of group.
        Returns the probabilities and the masks of its last unit of tiles."""
        num_tiles = run.span.num_tiles
        # A group of one-tile rows runs its start segment alone, as its
        # first row would.
        next_k_tile = _next_k_tile(
            stream, run.span, jnp.int32(tiling.start_tiles), jnp.int32(0)
        )
        segment = partial(_start_segment, carry, run, slots, next_k_tile)
        is_second_half = jnp.logical_and(
            has_half_tiles,
            jnp.logical_or(
                num_tiles == 1,
                jnp.logical_and(num_tiles == ROW_START_TILES, is_last_half),
            ),
        )

        def _at_parity(parity, probs):
            return lax.cond(
                is_short,
                partial(segment, parity, True, is_second_half),
                partial(segment, parity, False, is_second_half),
                probs,
            )

        probs = lax.cond(
            carry.finished.parity == ENTRY_PARITY,
            partial(_at_parity, NUM_ROW_PARITIES - 1 - ENTRY_PARITY),
            partial(_at_parity, ENTRY_PARITY),
            carry.probs,
        )
        tiles, _ = slots
        return probs, tuple(tile.mask for tile in tiles[-tiling.unit_tiles :])

    def _run_tiles(
        tile_carry: TileCarry,
        run: RowRun,
        is_last_half: jax.Array | bool,
    ) -> TileCarry:
        """The row's tiles after its start segment: check units, whole loop
        bodies, leftover units, then a half tile when is_last_half."""
        tiles = tiling
        num_tiles = run.span.num_tiles
        has_half_last = jnp.logical_and(
            is_last_half, num_tiles > tiles.start_tiles
        )
        whole_end = jnp.maximum(
            num_tiles - has_half_last.astype(jnp.int32), tiles.start_tiles
        )
        first_whole = tiles.start_tiles
        if _has_checked_units():
            tile_carry, first_whole = _checked_units(tile_carry, run)
        tile_carry = _run_whole_tiles(tile_carry, run, first_whole, whole_end)
        first_left = (
            first_whole
            + (whole_end - first_whole) // tiles.body_tiles * tiles.body_tiles
        )
        tile_carry = _run_units(
            tile_carry,
            run,
            first_left,
            _stream_tiles(num_tiles) - has_half_last.astype(jnp.int32),
        )
        if has_half_tiles:
            tile_carry = _run_last_half_tile(
                has_half_last, num_tiles - 1, tile_carry, run
            )
        return tile_carry

    def _complete_group(finished: FinishedGroup, tail: Tail) -> None:
        """Complete finished's rows behind the next group's start segment,
        which left tail: the first is staged, the later ones stage in turn."""
        _complete_row(_member_finish(finished, 0, finished.prev_out_tok), tail)

        def _complete_member(member):
            _, _, prev_ctx = schedule.row_interval(
                finished.first_si + member - 1
            )
            finish = _member_finish(
                finished, member, schedule.q_token(prev_ctx)
            )
            out_slot = row_out_slot(traits, finish)
            wait_row_out_slot(traits, out_refs, finish, out_slot)
            _stage_row_finish(finish)
            _complete_row(finish, tail)

        for_each_later_row(finished.num_rows, _complete_member)

    def _complete_row(finish: RowFinish, tail: Tail) -> None:
        """A row's finish after stage_row_finish: the replay of its final
        unit behind tail where the guard flagged it, then a live row's
        writes."""

        @pl.when(guard_smem_ref[0] > 0)
        def _replay():
            _replay_row_end(
                finish, pipeline.free_slots(tail, REPLAY_RESULT_SLOTS)
            )
            _stage_row_finish(finish)

        @pl.when(finish.is_live > 0)
        def _write_row():
            packed_q_end = schedule.packed_q_end
            out_slot = row_out_slot(traits, finish)
            copy_row_out(
                traits,
                out_refs,
                finish,
                out_slot,
                packed_q_end,
                fill_padding_tiles,
            )
            if variant.return_lse:
                copy_row_lse(
                    traits,
                    out_refs,
                    finish.base_head // traits.group_heads,
                    finish,
                    out_slot,
                    packed_q_end,
                    fill_padding_tiles,
                )

    def _stream_tiles(num_tiles: jax.Array) -> jax.Array:
        """The tiles a row of num_tiles live tiles runs: whole units, at
        least a start segment; those past its live tiles hide every key."""
        tiles = tiling
        unit = tiles.unit_tiles
        padded = (num_tiles + unit - 1) // unit * unit
        return jnp.maximum(padded, tiles.start_tiles)

    def _row_span(
        lo: jax.Array, hi: jax.Array, ctx: ScheduleRow
    ) -> tuple[jax.Array, ...]:
        """RowSpan's fields from first_tile to num_pivot_tiles of the row of
        ctx over kv blocks lo..hi. A pivot block that other blocks follow is
        padded to whole loop bodies, at least a start segment."""
        tiles, tiles_a_block = tiling, num_block_tiles
        first_tile = _first_live_tile(lo, hi, ctx)
        num_tiles = (
            (hi - lo) * tiles_a_block
            + schedule.num_live_tiles(hi, ctx)
            - first_tile
        )
        if not has_left_window:
            return first_tile, num_tiles, jnp.int32(0), first_tile, num_tiles
        pivot_kv = pivot_block(traits, lo, hi, ctx)
        block_first = jnp.where(pivot_kv == lo, first_tile, 0)
        block_end = jnp.where(
            pivot_kv == hi, schedule.num_live_tiles(hi, ctx), tiles_a_block
        )
        key_tile = (
            ctx.last_anchor_key - schedule.kv_token(pivot_kv, ctx)
        ) // MXU_COLUMNS
        num_pivot_live = block_end - block_first
        body = tiles.body_tiles
        num_padded = jnp.maximum(
            (num_pivot_live + body - 1) // body * body, tiles.start_tiles
        )
        num_padding = jnp.where(
            jnp.logical_and(pivot_kv == hi, lo < hi),
            num_padded - num_pivot_live,
            0,
        )
        return (
            first_tile,
            num_tiles + num_padding,
            pivot_kv - lo,
            jnp.clip(key_tile, block_first, block_end - 1),
            num_pivot_live + num_padding,
        )

    def _tile_place(
        span: RowSpan, index: jax.Array | int
    ) -> tuple[jax.Array, jax.Array, jax.Array]:
        """(visit, kv block, tile in it) of tile index of the row of span in
        run order: the pivot block's tiles (mxu.row_state.pivot_order), the
        blocks below it down to lo, then those above it."""
        tiles_a_block = num_block_tiles
        if not has_left_window:
            position = span.first_tile + index
            block = position // tiles_a_block
            return block, span.lo + block, lax.rem(position, tiles_a_block)
        pivot = span.pivot_block
        pivot_first = jnp.where(pivot == 0, span.first_tile, 0)
        pivot_tile = pivot_first + pivot_order(
            span.pivot_tile - pivot_first, index
        )
        past = index - span.num_pivot_tiles
        num_lower_tiles = jnp.maximum(
            pivot * tiles_a_block - span.first_tile, 0
        )
        lower_block = pivot - 1 - past // tiles_a_block
        lower_tile = lax.rem(past, tiles_a_block) + jnp.where(
            lower_block == 0, span.first_tile, 0
        )
        upper_position = (pivot + 1) * tiles_a_block + past - num_lower_tiles
        upper_block = upper_position // tiles_a_block
        is_pivot = index < span.num_pivot_tiles
        is_lower = past < num_lower_tiles
        block = jnp.where(
            is_pivot, pivot, jnp.where(is_lower, lower_block, upper_block)
        )
        tile = jnp.where(
            is_pivot,
            pivot_tile,
            jnp.where(
                is_lower, lower_tile, lax.rem(upper_position, tiles_a_block)
            ),
        )
        visit = jnp.where(
            is_pivot,
            0,
            jnp.where(is_lower, pivot - lower_block, upper_block),
        )
        return visit, span.lo + block, tile

    def _live_tile_place(
        span: RowSpan, index: jax.Array | int
    ) -> tuple[jax.Array, jax.Array, jax.Array]:
        """tile_place of tile index, clamped to the row's last tile."""
        return _tile_place(span, jnp.minimum(index, span.num_tiles - 1))

    def _visit_start(span: RowSpan, visit: jax.Array) -> jax.Array:
        """The index of the first tile visit visit of the row of span runs."""
        tiles_a_block = num_block_tiles
        if not has_left_window:
            return jnp.maximum(visit * tiles_a_block - span.first_tile, 0)
        pivot = span.pivot_block
        num_lower_tiles = jnp.maximum(
            pivot * tiles_a_block - span.first_tile, 0
        )
        lower_start = span.num_pivot_tiles + (visit - 1) * tiles_a_block
        upper_start = (
            span.num_pivot_tiles
            + num_lower_tiles
            + (visit - pivot - 1) * tiles_a_block
        )
        return jnp.where(
            visit == 0,
            0,
            jnp.where(visit <= pivot, lower_start, upper_start),
        )

    def _tile_items(
        tile: int, *, is_half: bool = False
    ) -> tuple[WorkItem, ...]:
        """One tile's work items, chunk-major, or its second half's when
        is_half; either ends on the same fragments, so all tails match."""
        first_chunk = num_chunks // 2 if is_half else 0
        return tuple(
            WorkItem(fragment=(chunk, head), tile=tile)
            for chunk in range(first_chunk, num_chunks)
            for head in range(traits.gqa_fold)
        )

    def _tile_mask(
        ctx: ScheduleRow, kv: jax.Array, tile: jax.Array
    ) -> TileMask:
        """The mask of tile tile of kv block kv of the row of ctx."""
        first_key = schedule.kv_token(kv, ctx) + tile * MXU_COLUMNS
        return TileMask(kv=kv, first_key=first_key)

    def _dead_mask() -> TileMask:
        """A mask that hides every key."""
        return TileMask(kv=jnp.int32(0), first_key=jnp.int32(DEAD_KEY))

    def _is_last_tile_half(span: RowSpan, row: GridRow) -> jax.Array | bool:
        """Whether no q row of the first half of the row's q block sees a key
        of the row's last tile, which then runs as a half tile."""
        if not has_half_tiles:
            return False
        ctx = row.ctx
        _, kv, tile = _tile_place(span, span.num_tiles - 1)
        first_key = _tile_mask(ctx, kv, tile).first_key
        # Keys below the block's own first one belong to the block before;
        # past it, a key's lowest kept q row only grows with the key.
        owned_key = jnp.maximum(ctx.kv_start, ctx.kv_base + kv * traits.bkv)
        kept_rows = per_seq_geometry(schedule, ctx)._replace(
            row_floor=ctx.kept_start
        )
        q_lower, _ = kept_rows.key_rows(jnp.maximum(first_key, owned_key))
        return q_lower - row.q_tok >= traits.bq // 2

    def _ops(
        q_slot: jax.Array,
        state: jax.Array | int,
        ctx: ScheduleRow,
        tiles: tuple[TileRef, ...],
    ) -> VarlenFragmentOps:
        row_max, row_sum, o = _state_refs(state)
        return VarlenFragmentOps(
            traits=traits,
            variant=variant,
            schedule=schedule,
            ctx=ctx,
            q_vmem_ref=q_refs.vmem_ref,
            q_slot=q_slot,
            k_vmem_ref=kv_refs.k_vmem_ref,
            v_vmem_ref=kv_refs.v_vmem_ref,
            row_max_vmem_ref=row_max,
            row_sum_vmem_ref=row_sum,
            o_vmem_ref=o,
            tiles=tiles,
        )

    def _tile_tail(
        q_slot: jax.Array,
        state: jax.Array | int,
        ctx: ScheduleRow,
        masks: tuple[TileMask, ...],
    ) -> Tail:
        """The tail every segment of a row leaves: one unit of tiles masked
        by masks, with the next segment's first K tile staged."""
        zero = jnp.int32(0)
        ops = _ops(
            q_slot,
            state,
            ctx,
            tuple(TileRef(zero, zero, mask) for mask in masks),
        )
        return pipeline.tail_of(
            _segment_items(len(masks), is_half=False),
            ops,
            has_staged_next_k=True,
        )

    def _k_tile_at(slot: jax.Array, tile: jax.Array) -> jax.Array:
        start = pl.multiple_of(tile * MXU_COLUMNS, MXU_COLUMNS)
        return kv_refs.k_vmem_ref[slot, pl.ds(start, MXU_COLUMNS), :]

    def _next_k_tile(
        stream: KVStream,
        span: RowSpan,
        index: jax.Array | int,
        visit: jax.Array,
    ) -> Callable[[], jax.Array]:
        """The K tile after a segment of visit visit: tile index of the row,
        or the next row's first tile past the last tile the row runs."""
        next_visit, _, next_tile = _live_tile_place(span, index)
        is_row_end = index >= _stream_tiles(span.num_tiles)
        is_in_block = jnp.logical_and(
            next_visit == visit, jnp.logical_not(is_row_end)
        )
        slot = jnp.where(is_in_block, stream.slot, stream.next_slot)
        tile = jnp.where(is_row_end, span.next_row_tile, next_tile)
        return lambda: _k_tile_at(slot, tile)

    def _step_block(
        stream: KVStream,
        is_step: jax.Array,
        run: RowRun,
        visit: jax.Array | int,
    ) -> KVStream:
        """Where is_step holds, wait for the next visit's block and start the
        block two visits on. Returns the stream while visit runs."""
        row = run.row
        ahead_desc = varlen_ahead_desc(
            schedule,
            row.base_head,
            visit,
            varlen_visits(run.span.lo, row.hi, row.ctx, row_visits),
            row.ctx,
            run.ahead,
        )
        is_ahead_fresh = needs_kv_load(traits, ahead_desc, stream.ahead_desc)
        ahead_slot = jnp.where(
            is_ahead_fresh,
            lax.rem(stream.ahead_slot + 1, NUM_KV_STAGES),
            stream.ahead_slot,
        )

        @pl.when(jnp.logical_and(is_step, stream.is_ahead_fresh > 0))
        def _wait_next():
            wait_rotated_kv_block(traits, kv_refs, stream.ahead_slot)

        @pl.when(jnp.logical_and(is_step, is_ahead_fresh))
        def _start_ahead():
            start_kv_block(traits, kv_refs, *ahead_desc, ahead_slot)

        stepped = KVStream(
            slot=stream.next_slot,
            next_slot=stream.ahead_slot,
            ahead_slot=ahead_slot,
            is_ahead_fresh=is_ahead_fresh.astype(jnp.int32),
            next_desc=stream.ahead_desc,
            ahead_desc=ahead_desc,
        )
        return jax.tree.map(
            lambda new, old: jnp.where(is_step, new, old), stepped, stream
        )

    def _row_state(
        parity: jax.Array | int, member: jax.Array | int
    ) -> jax.Array | int:
        """The row-state index of row member of a group at parity."""
        return parity * group_rows + member

    def _state_refs(state: jax.Array | int) -> tuple[jax.Ref, jax.Ref, jax.Ref]:
        """A row state's anchor, lane partial sums and accumulator."""
        return (
            row_max_vmem_ref.at[state],
            row_sum_vmem_ref.at[state],
            o_vmem_ref.at[state],
        )

    def _slot_member(slot: int) -> int:
        """The row state of start segment slot slot of a group of one-tile
        rows: its own row's, or the last row's past the group's capacity."""
        return min(slot, group_rows - 1)

    def _q_slot(q_count: jax.Array) -> jax.Array:
        """The Q ring slot of the row at Q ring position q_count."""
        return lax.rem(q_count, traits.num_stages)

    def _group_after(
        g: jax.Array, index: jax.Array
    ) -> tuple[jax.Array, jax.Array, jax.Array]:
        """(head group, group index) of the row group after group index of
        head group g, and whether that one is the grid's last."""
        is_group_end = index == schedule.num_groups - 1
        is_grid_end = jnp.logical_and(
            g == schedule.num_head_groups - 1, is_group_end
        )
        next_g = jnp.where(
            is_group_end, jnp.minimum(g + 1, schedule.num_head_groups - 1), g
        )
        next_index = jnp.where(
            is_grid_end, index, jnp.where(is_group_end, 0, index + 1)
        )
        return next_g, next_index, is_grid_end

    def _start_group_q(
        g: jax.Array,
        q_count: jax.Array,
        first_si: jax.Array,
        num_rows: jax.Array,
    ) -> None:
        """Start the Q of the num_rows rows of head group g from schedule row
        first_si on, into the Q ring from position q_count on."""

        def _start(member):
            _, _, ctx = schedule.row_interval(first_si + member)
            start_q_row(
                traits,
                q_refs,
                g * traits.group_heads,
                schedule.q_token(ctx),
                _q_slot(q_count + member),
            )

        _start(0)
        for_each_later_row(num_rows, _start)

    def _wait_group_q(q_count: jax.Array, num_rows: jax.Array) -> None:
        """Wait for the rotated, unscaled Q of num_rows rows from q_count on."""

        def _wait(member):
            wait_rotated_q_row(traits, q_refs, _q_slot(q_count + member))

        _wait(0)
        for_each_later_row(num_rows, _wait)

    def _first_run_tile(
        lo: jax.Array, hi: jax.Array, ctx: ScheduleRow
    ) -> jax.Array:
        """The tile the row of ctx runs first."""
        _, _, _, pivot_tile, _ = _row_span(lo, hi, ctx)
        return pivot_tile

    def _first_live_tile(
        lo: jax.Array, hi: jax.Array, ctx: ScheduleRow
    ) -> jax.Array:
        """The first tile of block lo the row runs. A row that spans blocks
        starts at a whole loop body that leaves a start segment in the
        block."""
        tiles = tiling
        first_tile = ctx.first_live_tile_lo
        aligned_tile = jnp.minimum(
            first_tile - first_tile % tiles.body_tiles,
            num_block_tiles - tiles.start_tiles,
        )
        return jnp.where(lo < hi, aligned_tile, first_tile)

    def _member_tiles(
        first_si: jax.Array, num_rows: jax.Array
    ) -> tuple[tuple[ScheduleRow, ...], tuple[jax.Array, ...], tuple]:
        """Per start segment slot of a group of num_rows one-tile rows: its
        schedule row, its tile's first key in the group's kv block and its
        mask. A slot past the rows takes the last row and hides every key."""
        lo, _, first_ctx = schedule.row_interval(first_si)
        block_tok = schedule.kv_token(lo, first_ctx)
        ctxs, starts, masks = [], [], []
        for slot in range(num_slots):
            lo, _, ctx = schedule.row_interval(
                first_si + jnp.minimum(slot, num_rows - 1)
            )
            mask = _tile_mask(ctx, lo, ctx.first_live_tile_lo)
            ctxs.append(ctx)
            starts.append(mask.first_key - block_tok)
            masks.append(_pick_mask(slot < num_rows, mask, _dead_mask()))
        return tuple(ctxs), tuple(starts), tuple(masks)

    def _pick_mask(
        predicate: jax.Array, true_mask: TileMask, false_mask: TileMask
    ) -> TileMask:
        return jax.tree.map(
            partial(jnp.where, predicate), true_mask, false_mask
        )

    def _slot_tiles(
        first_si: jax.Array,
        num_rows: jax.Array,
        run: RowRun,
        stream: KVStream,
        q_count: jax.Array,
    ) -> tuple[tuple[TileRef, ...], tuple[TileMember, ...]]:
        """The tiles of a group's start segment, one a slot, and their rows:
        a lone row's first tiles in run order, or each one-tile row's tile in
        the group's kv block."""
        span, ctx = run.span, run.row.ctx
        is_short = num_rows > 1
        ctxs, starts, masks = _member_tiles(first_si, num_rows)
        tiles, members = [], []
        for slot in range(num_slots):
            has_tile = span.num_tiles > slot
            _, kv, tile = _tile_place(span, jnp.where(has_tile, slot, 0))
            long_mask = _pick_mask(
                has_tile, _tile_mask(ctx, kv, tile), _dead_mask()
            )
            tiles.append(
                TileRef(
                    stream.slot,
                    jnp.where(is_short, starts[slot], tile * MXU_COLUMNS),
                    _pick_mask(is_short, masks[slot], long_mask),
                )
            )
            members.append(
                TileMember(
                    _q_slot(q_count + jnp.minimum(slot, num_rows - 1)),
                    ctxs[slot],
                    *_state_refs(run.state),
                )
            )
        return tuple(tiles), tuple(members)

    def _start_segment(
        carry: VarlenRowCarry,
        run: RowRun,
        slots: tuple[tuple[TileRef, ...], tuple[TileMember, ...]],
        next_k_tile: Callable[[], jax.Array],
        parity: int,
        is_short: bool,
        is_second_half: jax.Array,
        probs: tuple[jax.Array, ...],
    ) -> tuple[jax.Array, ...]:
        """start_row's segment at a static parity, which keeps the two
        groups' row states provably apart, so the finish of the group before
        overlaps it."""
        tiles, _ = slots
        unit = tiling.unit_tiles
        prev_parity = NUM_ROW_PARITIES - 1 - parity
        if not is_short and zeroes_row_start(
            traits.group_bq // FRAGMENT_ROWS, shape
        ):
            o_vmem_ref[_row_state(parity, 0)] = jnp.zeros(
                o_vmem_ref.shape[1:], o_vmem_ref.dtype
            )

        def _segment(is_half, probs):
            state = pipeline.advance(
                PipelineState(
                    probs=probs,
                    tail=_group_tail(
                        carry.finished, prev_parity, carry.last_mask
                    ),
                ),
                _segment_items(num_slots, is_half=is_half),
                _start_ops(run, slots, parity, is_short),
                next_k_tile=next_k_tile,
            )
            # The next segment is a loop body or the next group's start.
            for next_tail in (
                _group_tail_of(state.tail.ops),
                _tile_tail(
                    run.q_slot,
                    _row_state(parity, 0),
                    run.row.ctx,
                    tuple(tile.mask for tile in tiles[-unit:]),
                ),
            ):
                pipeline.check_loop_tail(state.tail, next_tail)
            _stage_row_finish(
                _member_finish(
                    carry.finished, 0, carry.finished.prev_out_tok, prev_parity
                )
            )
            return state.probs

        if is_short or not has_half_tiles:
            return _segment(False, probs)
        return lax.cond(
            is_second_half,
            partial(_segment, True),
            partial(_segment, False),
            probs,
        )

    def _start_ops(
        run: RowRun,
        slots: tuple[tuple[TileRef, ...], tuple[TileMember, ...]],
        parity: int,
        is_short: bool,
    ) -> VarlenFragmentOps:
        """The ops of start_segment's slots at parity: each slot of a group
        of one-tile rows starts a row, else only the first slot does."""
        tiles, members = slots
        ops = _ops(run.q_slot, _row_state(parity, 0), run.row.ctx, tiles)
        if not is_short:
            return dataclasses.replace(
                ops, row_starts=(True,) + (False,) * (num_slots - 1)
            )
        return dataclasses.replace(
            ops,
            members=tuple(
                TileMember(
                    member.q_slot,
                    member.ctx,
                    *_state_refs(_row_state(parity, _slot_member(slot))),
                )
                for slot, member in enumerate(members)
            ),
            row_starts=tuple(slot < group_rows for slot in range(num_slots)),
        )

    def _group_tail_of(ops: VarlenFragmentOps) -> Tail:
        """The tail a start segment's worth of tiles of ops leaves, as the
        next group's start segment assumes it."""
        return pipeline.tail_of(
            _segment_items(num_slots, is_half=False),
            ops,
            has_staged_next_k=True,
        )

    def _group_tail(
        finished: FinishedGroup,
        parity: jax.Array | int,
        last_mask: tuple[TileMask, ...],
    ) -> Tail:
        """The tail finished leaves for the next group's start segment, its
        row states at parity; last_mask masks the last unit of a lone row's
        tiles."""
        is_short = finished.is_short > 0
        _, _, first_ctx = schedule.row_interval(finished.first_si)
        ctxs, _, masks = _member_tiles(finished.first_si, finished.num_rows)
        unit = tiling.unit_tiles
        long_masks = (_dead_mask(),) * (num_slots - unit) + last_mask
        zero = jnp.int32(0)
        tiles, members = [], []
        for slot in range(num_slots):
            tiles.append(
                TileRef(
                    zero,
                    zero,
                    _pick_mask(is_short, masks[slot], long_masks[slot]),
                )
            )
            members.append(
                TileMember(
                    zero,
                    jax.tree.map(
                        partial(jnp.where, is_short), ctxs[slot], first_ctx
                    ),
                    *_state_refs(
                        _row_state(
                            parity,
                            jnp.where(is_short, _slot_member(slot), 0),
                        )
                    ),
                )
            )
        ops = dataclasses.replace(
            _ops(zero, _row_state(parity, 0), first_ctx, tuple(tiles)),
            members=tuple(members),
            row_starts=tuple(
                jnp.logical_and(is_short, slot < group_rows)
                for slot in range(num_slots)
            ),
        )
        return _group_tail_of(ops)

    def _member_finish(
        finished: FinishedGroup,
        member: jax.Array | int,
        prev_out_tok: jax.Array,
        parity: jax.Array | int | None = None,
    ) -> RowFinish:
        """The output finish of finished's row member; parity defaults to
        finished's own."""
        si = finished.first_si + member
        _, _, ctx = schedule.row_interval(si)
        q_tok = schedule.q_token(ctx)
        return RowFinish(
            is_live=finished.is_live,
            si=si,
            q_tok=q_tok,
            base_head=finished.base_head,
            num_blend_rows=schedule.blend_start(ctx) - q_tok,
            prev_out_tok=prev_out_tok,
            out_count=finished.out_count + member,
            parity=_row_state(
                finished.parity if parity is None else parity, member
            ),
        )

    def _segment_items(
        num_tiles: int, *, is_half: bool
    ) -> tuple[WorkItem, ...]:
        """The items of num_tiles tiles, the last a half tile when is_half."""
        return sum(
            (
                _tile_items(offset, is_half=is_half and offset == num_tiles - 1)
                for offset in range(num_tiles)
            ),
            (),
        )

    def _tile_segment(
        index: jax.Array,
        tile_carry: TileCarry,
        run: RowRun,
        *,
        num_segment_tiles: int,
        is_half: bool,
        steps_block: bool,
    ) -> TileCarry:
        """advance_tiles with the row's own ops, as a loop step."""
        state, stream, last_mask = _advance_tiles(
            index,
            tile_carry,
            run,
            num_segment_tiles=num_segment_tiles,
            is_half=is_half,
            steps_block=steps_block,
        )
        return state.probs, stream, last_mask

    def _advance_tiles(
        index: jax.Array,
        tile_carry: TileCarry,
        run: RowRun,
        *,
        num_segment_tiles: int,
        is_half: bool,
        steps_block: bool,
        ops_of: Callable[[VarlenFragmentOps], VarlenFragmentOps] | None = None,
        tail_ops_of: Callable[[VarlenFragmentOps], FragmentOps] | None = None,
    ) -> tuple[PipelineState, KVStream, tuple[TileMask, ...]]:
        """The segment of num_segment_tiles tiles of the row from tile index
        on, all in one visit; under steps_block it first steps the kv stream
        where the segment opens a visit. ops_of maps the segment's ops,
        tail_ops_of the ops that finish the segment before."""
        span, ctx = run.span, run.row.ctx
        probs, stream, prev_masks = tile_carry
        visit, _, _ = _live_tile_place(span, index)
        if steps_block:
            prev_visit, _, _ = _tile_place(span, index - 1)
            stream = _step_block(stream, visit != prev_visit, run, visit)
        tiles = ()
        for offset in range(num_segment_tiles):
            _, kv, tile = _live_tile_place(span, index + offset)
            tiles += (
                TileRef(
                    stream.slot,
                    tile * MXU_COLUMNS,
                    _pick_mask(
                        index + offset < span.num_tiles,
                        _tile_mask(ctx, kv, tile),
                        _dead_mask(),
                    ),
                ),
            )
        ops = _ops(run.q_slot, run.state, ctx, tiles)
        assumed = _tile_tail(run.q_slot, run.state, ctx, prev_masks)
        tail = assumed
        if tail_ops_of is not None:
            tail = assumed.with_ops(tail_ops_of(assumed.ops))
        state = pipeline.advance(
            PipelineState(probs=probs, tail=tail),
            _segment_items(num_segment_tiles, is_half=is_half),
            ops if ops_of is None else ops_of(ops),
            next_k_tile=_next_k_tile(
                stream, span, index + num_segment_tiles, visit
            ),
        )
        pipeline.check_loop_tail(state.tail, assumed)
        unit = tiling.unit_tiles
        return state, stream, tuple(ref.mask for ref in tiles[-unit:])

    def _run_units(
        tile_carry: TileCarry,
        run: RowRun,
        first: jax.Array,
        end: jax.Array,
    ) -> TileCarry:
        """The row's tiles [first, end), fewer than a body, in rolled
        segments of one unit, inside the row's last block."""
        unit = tiling.unit_tiles
        return lax.fori_loop(
            0,
            jnp.maximum(end - first, 0) // unit,
            lambda step, step_carry: _tile_segment(
                first + unit * step,
                step_carry,
                run,
                num_segment_tiles=unit,
                is_half=False,
                steps_block=False,
            ),
            tile_carry,
        )

    def _run_whole_tiles(
        tile_carry: TileCarry,
        run: RowRun,
        first: jax.Array | int,
        whole_end: jax.Array,
    ) -> TileCarry:
        """The row's whole tiles from first up to whole_end, body_tiles a
        step: per visit its block step, then a rolled loop of segments. Every
        visit but the last holds whole bodies."""
        span = run.span
        body_tiles = tiling.body_tiles

        def _visit_of(index):
            visit, _, _ = _tile_place(span, index)
            return visit

        def _run_visit(visit, tile_carry):
            # The segment that opened a visit before first has stepped it.
            probs, stream, prev_mask = tile_carry
            visit_first = _visit_start(span, visit)
            stream = _step_block(stream, visit_first >= first, run, visit)
            begin = jnp.maximum(visit_first, first)
            end = jnp.minimum(_visit_start(span, visit + 1), whole_end)
            return lax.fori_loop(
                0,
                (end - begin) // body_tiles,
                lambda step, step_carry: _tile_segment(
                    begin + body_tiles * step,
                    step_carry,
                    run,
                    num_segment_tiles=body_tiles,
                    is_half=False,
                    steps_block=False,
                ),
                (probs, stream, prev_mask),
            )

        first_visit = _visit_of(first)
        return lax.fori_loop(
            first_visit,
            jnp.where(
                whole_end > first, _visit_of(whole_end - 1) + 1, first_visit
            ),
            _run_visit,
            tile_carry,
        )

    def _final_unit(num_tiles: jax.Array | int) -> jax.Array | int:
        """The first check unit of the final unit of a row of num_tiles live
        tiles; 0 when no unit is checked."""
        if not _has_checked_units():
            return 0
        return first_final_unit(num_tiles // UNIT_TILES)

    def _has_checked_units() -> bool:
        """Whether a row can hold a checked unit."""
        tiles = tiling
        if (
            tiles.body_tiles != LOOP_BODY_TILES
            or tiles.start_tiles != ROW_START_TILES
            or zeroes_row_start(traits.group_bq // FRAGMENT_ROWS, shape)
        ):
            return False
        max_row_tiles = schedule.num_kv_blocks * num_block_tiles
        return first_final_unit(max_row_tiles // UNIT_TILES) > 0

    def _unit_end_ops(
        ops: VarlenFragmentOps,
        *,
        slot: jax.Array,
        largest: LargestSums,
        tile: int,
    ) -> VarlenFragmentOps:
        """ops whose items of tile key tile, a check unit's last tile, also
        write checkpoint slot slot and fold their row sums into largest."""
        unit_end = UnitCheckpoint(
            tile=tile,
            row_sum_vmem_ref=checkpoint_sum_vmem_ref.at[slot],
            o_vmem_ref=checkpoint_o_vmem_ref.at[slot],
            largest=largest,
        )
        return dataclasses.replace(ops, unit_end=unit_end)

    def _checked_units(
        tile_carry: TileCarry, run: RowRun
    ) -> tuple[TileCarry, jax.Array]:
        """Run the row's check units after its start segment; returns the
        carry and the live tile after them."""
        final_unit = _final_unit(run.span.num_tiles)
        num_units = jnp.where(final_unit > 0, final_unit + 1, 0)
        unit_guard_smem_ref[0] = jnp.int32(0)
        tile_carry = lax.fori_loop(
            0,
            num_units,
            partial(_checked_unit, run=run, final_unit=final_unit),
            tile_carry,
        )
        return tile_carry, num_units * UNIT_TILES + LOOP_BODY_TILES

    def _checked_unit(
        unit: jax.Array,
        tile_carry: TileCarry,
        *,
        run: RowRun,
        final_unit: jax.Array,
    ) -> TileCarry:
        """Check unit unit's last body, whose last tile writes the next
        unit's checkpoint, then the next unit's first body, which finishes
        that tile: its row sums flag unit, and a unit before final_unit
        replays. The last body adds nothing for the items a replay redid."""
        next_unit = unit + 1
        largest = LargestSums()
        unit_end_ops = partial(
            _unit_end_ops,
            slot=lax.rem(next_unit, NUM_CHECKPOINTS),
            largest=largest,
        )
        state, stream, last_mask = _advance_tiles(
            unit * UNIT_TILES + LOOP_BODY_TILES,
            tile_carry,
            run,
            num_segment_tiles=LOOP_BODY_TILES,
            is_half=False,
            # A last body opens a kv block only under a left window bound or
            # where a block's tiles are not whole check units.
            steps_block=(has_left_window or num_block_tiles % UNIT_TILES != 0),
            ops_of=partial(unit_end_ops, tile=LOOP_BODY_TILES - 1),
            tail_ops_of=partial(
                FlaggedTailOps,
                is_flagged=unit_guard_smem_ref[0] > 0,
                is_row_bound=lambda mode: mode is not None,
            ),
        )
        state, stream, last_mask = _advance_tiles(
            next_unit * UNIT_TILES,
            (state.probs, stream, last_mask),
            run,
            num_segment_tiles=LOOP_BODY_TILES,
            is_half=False,
            steps_block=True,
            tail_ops_of=partial(unit_end_ops, tile=0),
        )
        unit_guard_smem_ref[0] = jnp.where(
            unit < final_unit, guard_flag(traits, largest.value), 0
        )

        @pl.when(unit_guard_smem_ref[0] > 0)
        def _replay():
            _replay_tiles(
                _replayed_row(run),
                unit,
                next_unit * UNIT_TILES + LOOP_BODY_TILES,
                pipeline.free_slots(state.tail, REPLAY_RESULT_SLOTS),
                checkpoint_unit=next_unit,
            )

        return state.probs, stream, last_mask

    def _run_last_half_tile(
        is_run: jax.Array,
        index: jax.Array,
        tile_carry: TileCarry,
        run: RowRun,
    ) -> TileCarry:
        """The row's last tile as a half tile where is_run holds."""
        return lax.cond(
            is_run,
            partial(
                _tile_segment,
                index,
                run=run,
                num_segment_tiles=1,
                is_half=True,
                steps_block=True,
            ),
            lambda tile_carry: tile_carry,
            tile_carry,
        )

    def _stage_row_finish(finish: RowFinish) -> None:
        """Stage the row's lse and output once its last softmax has run and
        its output stage slot is free; its lane partial sums reduce first,
        which sets its guard flag."""
        stage_row_finish(
            traits,
            variant,
            operands,
            row_finish_state(
                row_max_vmem_ref,
                row_sum_vmem_ref,
                o_vmem_ref,
                guard_smem_ref,
                finish.parity,
            ),
            out_refs,
            finish,
            reduces_sums=True,
        )

    def _replay_row_end(
        finish: RowFinish, slots: tuple[jax.Array, ...]
    ) -> None:
        """Replay finish's final unit into its row state through QK result
        slots slots, between the next row's start segment and its next
        segment. The row's Q is staged again into the replay's own buffer."""
        lo, hi, ctx = schedule.row_interval(finish.si)
        start_q_row(traits, replay_q_refs, finish.base_head, finish.q_tok, 0)
        wait_rotated_q_row(traits, replay_q_refs, 0)
        span = RowSpan(lo, *_row_span(lo, hi, ctx), jnp.int32(0))
        row = ReplayedRow(
            q_vmem_ref=replay_q_refs.vmem_ref,
            q_slot=0,
            state=finish.parity,
            span=span,
            ctx=ctx,
            kv_head=finish.base_head // traits.q_heads_per_kv_head,
        )
        _replay_tiles(row, _final_unit(span.num_tiles), span.num_tiles, slots)

    def _replayed_row(run: RowRun) -> ReplayedRow:
        """The running row as a replay between two of its segments
        recomputes it, from its Q in the Q stream."""
        return ReplayedRow(
            q_vmem_ref=q_refs.vmem_ref,
            q_slot=run.q_slot,
            state=run.state,
            span=run.span,
            ctx=run.row.ctx,
            kv_head=run.row.base_head // traits.q_heads_per_kv_head,
        )

    def _replay_tiles(
        row: ReplayedRow,
        first_unit: jax.Array,
        end_tile: jax.Array,
        slots: tuple[jax.Array, ...],
        checkpoint_unit: jax.Array | None = None,
    ) -> None:
        """Recompute row's tiles from check unit first_unit's first to
        end_tile, in run order: from the row start at unit 0, else from the
        unit's checkpoint. checkpoint_unit's checkpoint is written again at
        its first tile and rebased at the end to the row's raised anchor."""
        span = row.span
        first = first_unit * UNIT_TILES
        checkpoints = _row_checkpoints(row.state)

        @pl.when(first_unit > 0)
        def _restore():
            checkpoints.copy_checkpoint(first_unit, is_restore=True)

        def _replay_visit(visit, carry):
            _, kv, _ = _tile_place(span, _visit_start(span, visit))
            kv_tok = schedule.kv_token(kv, row.ctx)
            start_kv_block(traits, replay_kv_refs, row.kv_head, kv_tok, 0)
            wait_rotated_kv_block(traits, replay_kv_refs, 0)

            def _replay_tile(index, tile_carry):
                if checkpoint_unit is not None:

                    @pl.when(index == checkpoint_unit * UNIT_TILES)
                    def _checkpoint():
                        checkpoints.copy_checkpoint(
                            checkpoint_unit, is_restore=False
                        )
                        checkpoints.save_anchor(first_unit)

                _, _, tile = _tile_place(span, index)
                replay_tile(row, kv, tile, index == 0, slots)
                return tile_carry

            return lax.fori_loop(
                jnp.maximum(_visit_start(span, visit), first),
                jnp.minimum(_visit_start(span, visit + 1), end_tile),
                _replay_tile,
                carry,
            )

        first_visit, _, _ = _tile_place(span, first)
        last_visit, _, _ = _tile_place(span, end_tile - 1)
        lax.fori_loop(first_visit, last_visit + 1, _replay_visit, None)
        if checkpoint_unit is not None:
            checkpoints.rebase_checkpoint(checkpoint_unit, first_unit)

    def replay_tile(
        row: ReplayedRow,
        kv: jax.Array,
        tile: jax.Array,
        is_row_start: jax.Array,
        slots: tuple[jax.Array, ...],
    ) -> None:
        """Fold every fragment of row against tile tile of kv block kv,
        staged in the replay's buffer, rolled by guard_replay_unroll."""
        bounds = row_tile_bounds(
            traits, schedule, row.ctx, _tile_mask(row.ctx, kv, tile)
        )
        lax.fori_loop(
            0,
            traits.group_bq // FRAGMENT_ROWS,
            lambda index, carry: replay_fragment(
                row, index, (tile, bounds), is_row_start, slots
            ),
            None,
            unroll=traits.guard_replay_unroll,
        )

    def replay_fragment(
        row: ReplayedRow,
        index: jax.Array,
        tile_and_bounds: tuple[jax.Array, TileBounds],
        is_row_start: jax.Array,
        slots: tuple[jax.Array, ...],
    ) -> None:
        """Fold fragment index (chunk-major) of row against a tile of the
        replay's staged block, (its index in the block, its bounds)."""
        score_slot, value_slot = slots
        tile, bounds = tile_and_bounds
        chunk, head = index // traits.gqa_fold, index % traits.gqa_fold
        rows = chunk_rows(traits, chunk, head)
        keys = pl.ds(
            pl.multiple_of(tile * MXU_COLUMNS, MXU_COLUMNS), MXU_COLUMNS
        )
        q_ref = staged_q_head(traits, row.q_vmem_ref.at[row.q_slot], head)
        scores = replay_matmul(
            score_slot,
            q_ref[fragment_rows(chunk), :],
            replay_kv_refs.k_vmem_ref[0, keys, :],
            transpose=True,
        )
        first_row = chunk * FRAGMENT_ROWS
        fold_replayed_fragment(
            row_max_vmem_ref.at[row.state, rows],
            row_sum_vmem_ref.at[row.state, rows],
            o_vmem_ref.at[row.state, rows],
            masked_logits(variant, scores, bounds, first_row),
            is_row_start,
            value_slot,
            lambda: replay_kv_refs.v_vmem_ref[0, keys, :],
        )

    def _row_checkpoints(state: jax.Array) -> RowCheckpoints:
        """The check unit checkpoints of the row at row state state."""
        return RowCheckpoints(
            checkpoint_sum_vmem_ref=checkpoint_sum_vmem_ref,
            checkpoint_o_vmem_ref=checkpoint_o_vmem_ref,
            row_sum_vmem_ref=row_sum_vmem_ref,
            o_vmem_ref=o_vmem_ref,
            parity=state,
            row_anchor=lambda rows: row_max_vmem_ref[state, rows, :],
        )

    def _run_entry_tile(carry: VarlenRowCarry) -> VarlenRowCarry:
        """The tile before the first group, on ENTRY_PARITY: it leaves the tail
        every start segment finishes, with the first row's first K tile staged.
        """
        zero = jnp.int32(0)
        first_interval = schedule.row_interval(zero)
        _, _, first_ctx = first_interval
        entry_state = _row_state(ENTRY_PARITY, 0)
        entry_slot = carry.stream.next_slot
        num_entry_tiles = 1 if has_half_tiles else tiling.start_tiles
        entry = pipeline.advance(
            pipeline.idle_state(),
            _segment_items(num_entry_tiles, is_half=has_half_tiles),
            _ops(
                zero,
                entry_state,
                first_ctx,
                (TileRef(entry_slot, zero, _dead_mask()),) * num_entry_tiles,
            ),
            next_k_tile=lambda: _k_tile_at(
                entry_slot, _first_run_tile(*first_interval)
            ),
        )
        pipeline.check_loop_tail(
            entry.tail,
            _group_tail(carry.finished, ENTRY_PARITY, carry.last_mask),
        )
        return carry._replace(probs=entry.probs)

    def _finish_last_row(carry: VarlenRowCarry) -> None:
        """After the last group: a tile on the free parity takes over its tail,
        the pipeline drains, the group finishes and every DMA in flight lands.
        """
        stream, finished = carry.stream, carry.finished
        _, _, ctx = schedule.row_interval(finished.first_si)
        exit_state = pipeline.advance(
            PipelineState(
                probs=carry.probs,
                tail=_group_tail(finished, finished.parity, carry.last_mask),
            ),
            _segment_items(1, is_half=has_half_tiles),
            _ops(
                jnp.int32(0),
                _row_state(NUM_ROW_PARITIES - 1 - finished.parity, 0),
                ctx,
                (TileRef(stream.slot, jnp.int32(0), _dead_mask()),),
            ),
        )
        pipeline.drain(exit_state)
        last_finish = _member_finish(finished, 0, finished.prev_out_tok)
        wait_row_out_slot(
            traits, out_refs, last_finish, row_out_slot(traits, last_finish)
        )
        _stage_row_finish(last_finish)
        _complete_group(finished, exit_state.tail)

        @pl.when(stream.is_ahead_fresh > 0)
        def _wait_ahead():
            wait_kv_block(traits, kv_refs, stream.ahead_slot)

        drain(
            carry.num_rows,
            traits.num_stages,
            lambda slot: o_copy(traits, out_refs, 0, 0, slot).wait(),
        )
        fill_packed_tail(
            traits,
            variant,
            out_refs,
            schedule.packed_q_end,
            schedule.num_head_groups,
        )

    def _first_row_carry() -> VarlenRowCarry:
        """Start the first two kv blocks and the first group's Q, wait for the
        first block, and return the carry the first group starts from."""
        zero = jnp.int32(0)
        first_desc, second_desc, _ = varlen_first_blocks(
            traits, schedule, zero, zero, row_visits
        )

        # A batch of empty sequences runs no group to wait for the first Q.
        @pl.when(schedule.num_groups > 0)
        def _start_first_q():
            _start_group_q(zero, zero, *schedule.row_group(zero))

        start_kv_block(traits, kv_refs, *first_desc, 0)
        wait_rotated_kv_block(traits, kv_refs, 0)
        is_second_fresh = needs_kv_load(traits, second_desc, first_desc).astype(
            jnp.int32
        )
        second_slot = is_second_fresh

        @pl.when(is_second_fresh > 0)
        def _start_second():
            start_kv_block(traits, kv_refs, *second_desc, second_slot)

        return VarlenRowCarry(
            q_count=zero,
            stream=KVStream(
                slot=zero,
                next_slot=zero,
                ahead_slot=second_slot,
                is_ahead_fresh=is_second_fresh,
                next_desc=first_desc,
                ahead_desc=second_desc,
            ),
            probs=pipeline.idle_state().probs,
            # With no row at all, the epilogue finishes the entry tile's parity.
            finished=FinishedGroup(
                is_live=zero,
                base_head=zero,
                first_si=zero,
                num_rows=jnp.int32(1),
                is_short=zero,
                parity=jnp.int32(ENTRY_PARITY),
                q_count=zero,
                out_count=zero,
                prev_out_tok=zero,
            ),
            last_mask=(_dead_mask(),) * tiling.unit_tiles,
            prev_out_tok=zero,
            num_rows=zero,
        )

    if variant.return_lse:
        lse_stage_vmem_ref = out_refs.lse_stage_vmem_ref
        lse_stage_vmem_ref[...] = jnp.zeros(
            lse_stage_vmem_ref.shape, jnp.float32
        )
    # The first group finishes the entry tile as its previous group: from a
    # zero anchor and zero sums its masked scores raise no guard flag.
    for ref in (row_max_vmem_ref, row_sum_vmem_ref):
        ref[_row_state(ENTRY_PARITY, 0)] = jnp.zeros(ref.shape[1:], jnp.float32)
    _run_grid()


def varlen_mxu_scratch_shapes(
    traits: FwdTraits,
    *,
    q_dtype: jnp.dtype,
    k_dtype: jnp.dtype,
    v_dtype: jnp.dtype,
    rotary_dtype: jnp.dtype | None,
    return_lse: bool,
) -> list[pl.MemoryRef]:
    """Every scratch buffer of one explicit varlen build, in the order
    split_fwd_refs and varlen_mxu_fwd_body unpack them: stream stages,
    row states, checkpoints, replay stages, guard flags, semaphores and
    the lse stage."""
    bq, bkv = traits.bq, traits.bkv
    num_stages = traits.num_stages
    head_dim_qk, head_dim_v = traits.head_dim_qk, traits.head_dim_v
    group_bq = traits.group_bq
    num_states = NUM_ROW_PARITIES * varlen_group_rows(
        group_bq // FRAGMENT_ROWS, varlen_pipeline_shape(traits)
    )
    rotary_dim, rotary_k = traits.rotary_dim, traits.rotary_k
    num_rotary_streams = (1 + int(rotary_k)) if rotary_dim else 0
    layout = QKVLayout.HEAD_DIM_MINOR
    vmem = pltpu.VMEM

    def _rotary_buffers(q_stages, kv_stages):
        if not rotary_dim:
            return []
        streams = [(bq, q_stages)] + ([(bkv, kv_stages)] if rotary_k else [])
        return [
            vmem(
                (stages, traits.rotary_groups, block, rotary_dim), rotary_dtype
            )
            for block, stages in streams
        ]

    scratch_shapes = [
        vmem(
            staged_shape(traits, bq, head_dim_qk, layout, num_stages), q_dtype
        ),
        vmem((NUM_KV_STAGES, bkv, head_dim_qk), k_dtype),
        vmem((NUM_KV_STAGES, bkv, head_dim_v), v_dtype),
        *_rotary_buffers(num_stages, NUM_KV_STAGES),
        vmem(staged_shape(traits, bq, head_dim_v, layout, num_stages), q_dtype),
        vmem((num_states, group_bq, NUM_LANES), jnp.float32),
        vmem((num_states, group_bq, NUM_LANES), jnp.float32),
        vmem((num_states, group_bq, head_dim_v), jnp.float32),
        vmem((NUM_CHECKPOINTS, group_bq, NUM_LANES), jnp.float32),
        vmem((NUM_CHECKPOINTS, group_bq, head_dim_v), jnp.float32),
        vmem(staged_shape(traits, bq, head_dim_qk, layout, 1), q_dtype),
        vmem((1, bkv, head_dim_qk), k_dtype),
        vmem((1, bkv, head_dim_v), v_dtype),
        *_rotary_buffers(1, 1),
        pltpu.SMEM((traits.head_fold,), jnp.int32),
        pltpu.SMEM((1,), jnp.int32),
        pltpu.SemaphoreType.DMA(
            (NUM_SEMS + num_rotary_streams, max(num_stages, NUM_KV_STAGES))
        ),
        pltpu.SemaphoreType.DMA((NUM_SEMS + num_rotary_streams, 1)),
    ]
    if return_lse:
        scratch_shapes.append(vmem((num_stages, bq, NUM_LANES), jnp.float32))
    return scratch_shapes
