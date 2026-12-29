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

"""The kv block stream of a dense or packed varlen forward main loop."""

from collections.abc import Callable
from typing import NamedTuple

import jax
import jax.numpy as jnp
from jax import lax
from jax.experimental import pallas as pl

from flywheel_tpu.softmax_attention.fwd_io import (
    NUM_KV_STAGES,
    KVRefs,
    RowStateRefs,
    rotate_staged,
    start_kv_block,
    wait_kv_block,
)
from flywheel_tpu.softmax_attention.schedule import FwdSchedule, ScheduleRow
from flywheel_tpu.softmax_attention.traits import FwdTraits

BlockDesc = tuple[jax.Array, ...]


class RowVisits(NamedTuple):
    """The kv blocks a row visits, in order: num_visits of them, visit v at
    block block_of(v). A dense block outside the kv axis is staged from the
    nearest block inside it; its keys are masked."""

    num_visits: jax.Array
    block_of: Callable[[jax.Array | int], jax.Array]


def select_desc(
    predicate: jax.Array, desc_true: BlockDesc, desc_false: BlockDesc
) -> BlockDesc:
    return tuple(
        jnp.where(predicate, field_true, field_false)
        for field_true, field_false in zip(desc_true, desc_false)
    )


def can_reuse_kv(traits: FwdTraits) -> bool:
    # K rotation mutates the staged tile, so it always needs a fresh copy.
    return not (traits.rotary_dim and traits.rotary_k)


def needs_kv_load(
    traits: FwdTraits, desc: BlockDesc, prev: BlockDesc
) -> jax.Array:
    """Two contiguous blocks share a slot iff their head and token agree."""
    if not can_reuse_kv(traits):
        return jnp.bool_(True)
    head, tok = desc
    prev_head, prev_tok = prev
    return jnp.logical_or(head != prev_head, tok != prev_tok)


def row_after(
    schedule: FwdSchedule, g: jax.Array, si: jax.Array
) -> tuple[jax.Array, jax.Array]:
    """Next (head group, row), clamped at the end of the grid."""
    num_rows = schedule.num_rows
    num_head_groups = schedule.num_head_groups
    if schedule.row_group is None:
        is_row_end = si == num_rows - 1
    else:
        _, _, ctx = schedule.row_interval(si)
        next_si = si + ctx.group_rows
        is_row_end = next_si >= num_rows
    is_grid_end = jnp.logical_and(g == num_head_groups - 1, is_row_end)
    next_g = jnp.where(is_row_end, jnp.minimum(g + 1, num_head_groups - 1), g)
    if schedule.row_group is None:
        next_si = si + 1
    return next_g, jnp.where(is_grid_end, si, jnp.where(is_row_end, 0, next_si))


def dense_desc(
    traits: FwdTraits, schedule: FwdSchedule, head: jax.Array, kv: jax.Array
) -> BlockDesc:
    """Map a dense head and KV block to the DMA's (KV head, first token)."""
    batch = schedule.heads_outer_batch
    group = schedule.q_heads_per_kv_head
    if batch is None:
        kv_head = head // group
    else:
        # The heads-outer fold flattens (heads, batch), not (batch, heads).
        kv_head = (head // batch // group) * batch + head % batch
    if traits.uses_mxu_pipeline:
        # Static MXU plans can visit masked blocks outside the KV axis.
        kv = jnp.clip(kv, 0, schedule.num_kv_blocks - 1)
    return jnp.asarray(kv_head, jnp.int32), jnp.asarray(
        kv * traits.bkv, jnp.int32
    )


def dense_first_blocks(
    traits: FwdTraits,
    schedule: FwdSchedule,
    g: jax.Array,
    si: jax.Array,
    row_visits: Callable[[jax.Array], RowVisits] | None = None,
) -> tuple[BlockDesc, BlockDesc]:
    """The first two dense prefetches, crossing into the next row if needed."""

    def visits(row):
        if row_visits is not None:
            return row_visits(row)
        lo, hi, _ = schedule.row_interval(row)
        return RowVisits(hi - lo + 1, lambda visit: lo + visit)

    group_heads = traits.group_heads
    after_g, after_si = row_after(schedule, g, si)
    current, following = visits(si), visits(after_si)
    first = dense_desc(traits, schedule, g * group_heads, current.block_of(0))
    second = select_desc(
        current.num_visits > 1,
        dense_desc(traits, schedule, g * group_heads, current.block_of(1)),
        dense_desc(
            traits, schedule, after_g * group_heads, following.block_of(0)
        ),
    )
    return first, second


def varlen_desc(
    schedule: FwdSchedule, head: jax.Array, kv: jax.Array, ctx: ScheduleRow
) -> BlockDesc:
    kv_head = head // schedule.q_heads_per_kv_head
    if schedule.kv_page is not None:
        desc = (ctx.page_base, kv_head, ctx.kv_load_end, ctx.kv_used_end, kv)
        return tuple(jnp.asarray(field, jnp.int32) for field in desc)
    tok = schedule.kv_token(kv, ctx)
    return jnp.asarray(kv_head, jnp.int32), jnp.asarray(tok, jnp.int32)


def varlen_visits(lo, hi, ctx, row_visits) -> RowVisits:
    if row_visits is not None:
        return row_visits(lo, hi, ctx)
    return RowVisits(hi - lo + 1, lambda visit: lo + visit)


def varlen_first_blocks(
    traits: FwdTraits,
    schedule: FwdSchedule,
    g: jax.Array,
    si: jax.Array,
    row_visits: (
        Callable[[jax.Array, jax.Array, ScheduleRow], RowVisits] | None
    ) = None,
) -> tuple[BlockDesc, BlockDesc, tuple]:
    """Two packed prefetches in visit order and the first row's interval."""
    group_heads = traits.group_heads
    lo, hi, ctx = schedule.row_interval(si)
    after_g, after_si = row_after(schedule, g, si)
    after_lo, after_hi, after_ctx = schedule.row_interval(after_si)
    if traits.is_paged:
        first = varlen_desc(schedule, g * group_heads, lo, ctx)
        second = select_desc(
            lo < hi,
            varlen_desc(schedule, g * group_heads, lo + 1, ctx),
            varlen_desc(schedule, after_g * group_heads, after_lo, after_ctx),
        )
        return first, second, (lo, hi, ctx)
    visits = varlen_visits(lo, hi, ctx, row_visits)
    first = varlen_desc(schedule, g * group_heads, visits.block_of(0), ctx)
    second = select_desc(
        visits.num_visits > 1,
        varlen_desc(schedule, g * group_heads, visits.block_of(1), ctx),
        varlen_desc(
            schedule,
            after_g * group_heads,
            varlen_visits(after_lo, after_hi, after_ctx, row_visits).block_of(
                0
            ),
            after_ctx,
        ),
    )
    return first, second, (lo, hi, ctx)


def varlen_ahead_desc(
    schedule: FwdSchedule,
    base_head: jax.Array,
    visit: jax.Array,
    visits: RowVisits,
    ctx: ScheduleRow,
    ahead: tuple[BlockDesc, BlockDesc],
) -> BlockDesc:
    """Two visits ahead, including both prefetches across a row boundary."""
    first, second = ahead
    return select_desc(
        visit + 2 < visits.num_visits,
        varlen_desc(schedule, base_head, visits.block_of(visit + 2), ctx),
        select_desc(visit + 2 == visits.num_visits, first, second),
    )


def start_contiguous_kv(
    traits: FwdTraits, kv_refs: KVRefs, first: BlockDesc, second: BlockDesc
) -> tuple:
    """Prime two consecutive KV blocks, sharing a slot on a repeated load."""
    start_kv_block(traits, kv_refs, *first, 0)
    fresh = needs_kv_load(traits, second, first).astype(jnp.int32)
    second_slot = fresh

    @pl.when(fresh > 0)
    def _start_second():
        start_kv_block(traits, kv_refs, *second, second_slot)

    return jnp.int32(0), second_slot, jnp.int32(1), fresh, first, second


def advance_contiguous_kv(
    traits: FwdTraits,
    kv_refs: KVRefs,
    state: RowStateRefs,
    carry: tuple,
    ahead: BlockDesc,
) -> tuple:
    """Wait for block j and stage j+2 while j computes.

    A rotating K must be loaded for every visit. Its DMA start belongs
    inside the compute branch so it can overlap the pending PV.
    """
    slot, next_slot, fresh, next_fresh, _, next_desc = carry
    ahead_fresh = needs_kv_load(traits, ahead, next_desc).astype(jnp.int32)
    ahead_slot = jnp.where(
        ahead_fresh > 0, lax.rem(next_slot + 1, NUM_KV_STAGES), next_slot
    )
    for head in range(traits.head_fold):
        state.guard_smem_ref[head] = 0

    @pl.when(fresh > 0)
    def _wait():
        wait_kv_block(traits, kv_refs, slot)

    if can_reuse_kv(traits):

        @pl.when(ahead_fresh > 0)
        def _start():
            start_kv_block(traits, kv_refs, *ahead, ahead_slot)

    return next_slot, ahead_slot, next_fresh, ahead_fresh, next_desc, ahead


def rotate_and_prefetch_k(
    traits: FwdTraits, kv_refs: KVRefs, slot: jax.Array, next_carry: tuple
) -> None:
    """Rotate K in place and issue the deferred DMA, only for rotary K."""
    if traits.rotary_dim and traits.rotary_k:
        _, ahead_slot, _, _, _, ahead = next_carry
        rotate_staged(
            traits,
            kv_refs.k_vmem_ref,
            kv_refs.rotary_vmem_ref,
            slot,
            traits.bkv,
        )
        start_kv_block(traits, kv_refs, *ahead, ahead_slot)


def drain_contiguous_kv(
    traits: FwdTraits, kv_refs: KVRefs, carry: tuple
) -> None:
    """Wait out the speculative KV loads after the grid's last row."""
    slot, after, fresh, after_fresh, _, _ = carry
    # Explicit dense rows already waited for their successor.
    if not traits.uses_mxu_pipeline:

        @pl.when(fresh > 0)
        def _wait_last():
            wait_kv_block(traits, kv_refs, slot)

    @pl.when(after_fresh > 0)
    def _wait_after_last():
        wait_kv_block(traits, kv_refs, after)
