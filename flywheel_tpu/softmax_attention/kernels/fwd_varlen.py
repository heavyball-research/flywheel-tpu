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

"""Varlen forward kernel driven by a schedule table built from cu_seqlens."""

# The per-seq schedule cuts each sequence into its own q blocks, one SMEM table
# row each, and synthesizes its masks in-kernel: the sequence bounds plus the
# causal or window edges around each sequence's own bottom-right diagonal.
#
# The packed dot_general loop also serves paged KV. Explicit MXU builds
# run their own loops in mxu/kernels/varlen.py and mxu/kernels/paged.py.

import dataclasses

from functools import partial

import jax
import jax.numpy as jnp
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from flywheel_tpu.core.tpu import NUM_LANES
from flywheel_tpu.softmax_attention.block_stream import (
    RowVisits,
    advance_contiguous_kv,
    drain_contiguous_kv,
    rotate_and_prefetch_k,
    row_after,
    select_desc,
    start_contiguous_kv,
    varlen_ahead_desc,
    varlen_desc,
    varlen_first_blocks,
)
from flywheel_tpu.softmax_attention.config import QKVLayout, vmem_limit_bytes
from flywheel_tpu.softmax_attention.dma import advance, drain
from flywheel_tpu.softmax_attention.fwd_blocks import (
    attend_block,
    cancel_pending_pv,
    drain_pending_pv,
)
from flywheel_tpu.softmax_attention.fwd_call import (
    check_qkv_operands,
    check_rotary_operands,
    qkv_scratch_shapes,
    rotary_fields,
)
from flywheel_tpu.softmax_attention.fwd_io import (
    NUM_KV_STAGES,
    KVRefs,
    OutRefs,
    PagedKVRefs,
    QRefs,
    RowFinish,
    RowStateRefs,
    carried_finish,
    fill_packed_tail,
    finish_row_lse_and_sinks,
    finish_row_out,
    o_copy,
    split_fwd_refs,
    stage_bounds,
    start_paged_kv_block,
    start_q_row,
    unpack_paged_block,
    wait_paged_kv_block,
    wait_q_row,
)
from flywheel_tpu.softmax_attention.inputs import ROTARY_TOKEN_AXIS, pad_axis
from flywheel_tpu.softmax_attention.mxu.config import (
    pivot_kept_rows,
    varlen_gqa_fold,
    varlen_mxu_groups,
)
from flywheel_tpu.softmax_attention.mxu.kernels.varlen import (
    varlen_mxu_fwd_body,
    varlen_mxu_scratch_shapes,
)
from flywheel_tpu.softmax_attention.schedule import (
    FwdSchedule,
    ScheduleTableLayout,
    VarlenSchedule,
    make_per_seq_fwd_schedule,
    varlen_schedule_table,
)
from flywheel_tpu.softmax_attention.seqlen import check_cu_seqlens_pair
from flywheel_tpu.softmax_attention.softmax import sink_logits
from flywheel_tpu.softmax_attention.traits import FwdTraits
from flywheel_tpu.softmax_attention.variant import Variant, VariantOperands


def flash_fwd_varlen_kernel(
    # Inputs.
    table_smem_ref: jax.Ref,  # [layout.size] i32 schedule table
    # The sinks (with sinks), Q, K and V operands, outputs and scratch.
    *refs: jax.Ref,
    traits: FwdTraits,
    variant: Variant,
    varlen_sched: VarlenSchedule,
    layout: ScheduleTableLayout,
) -> None:
    if variant.has_sinks:
        sinks_smem_ref, q_hbm_ref, k_hbm_ref, v_hbm_ref, *refs = refs
    else:
        sinks_smem_ref = None
        q_hbm_ref, k_hbm_ref, v_hbm_ref, *refs = refs
    left, right = variant.window
    schedule = make_per_seq_fwd_schedule(
        table_smem_ref,
        layout=layout,
        num_head_groups=traits.num_head_groups,
        q_heads_per_kv_head=traits.q_heads_per_kv_head,
        padded_total_k=varlen_sched.padded_total_k,
        bq=traits.bq,
        bkv=traits.bkv,
        bkv_compute=traits.bkv_compute,
        left=left,
        right=right,
    )
    operands = VariantOperands(sinks_smem_ref=sinks_smem_ref)
    q_refs, kv_refs, out_refs, bounds, scratch = split_fwd_refs(
        traits, variant.return_lse, q_hbm_ref, k_hbm_ref, v_hbm_ref, refs
    )
    # The per-sequence schedule applies each sequence's own diagonal.
    variant = variant.without_mask()
    if traits.uses_mxu_pipeline:
        varlen_mxu_fwd_body(
            traits,
            variant,
            schedule,
            q_refs,
            kv_refs,
            out_refs,
            scratch,
            operands=operands,
        )
    else:
        (state,) = scratch
        packed_fwd_body(
            traits,
            variant,
            schedule,
            q_refs,
            kv_refs,
            out_refs,
            state,
            bounds,
            operands,
        )


def packed_fwd_body(
    traits: FwdTraits,
    variant: Variant,
    schedule: FwdSchedule,
    q_refs: QRefs,
    kv_refs: KVRefs | PagedKVRefs,
    out_refs: OutRefs,
    state: RowStateRefs,
    bounds_vmem_ref: jax.Ref,
    operands: VariantOperands,
) -> None:
    """Stream packed Q rows against contiguous or paged KV.

    The KV layout is static. Both layouts use the same bounds, tile loop,
    and delayed row finish: the next row's first block issues the last PV.
    """
    assert traits.is_per_seq and not traits.uses_mxu_pipeline
    assert schedule.q_token is not None and schedule.num_live_tiles is not None
    assert schedule.heads_outer_batch is None
    assert variant.window == (None, None)
    variant.check_operands(operands)
    paged = traits.is_paged
    assert paged == (schedule.kv_page is not None)
    num_stages = traits.num_stages
    num_k_compute_tiles = traits.num_k_compute_tiles
    group_heads = traits.group_heads
    num_head_groups, num_rows = schedule.num_head_groups, schedule.num_rows
    if variant.return_lse:
        stage = out_refs.lse_stage_vmem_ref
        stage[...] = jnp.zeros(stage.shape, jnp.float32)

    def _block_step(si, kv, lo, hi, ctx, row, ahead, carry):
        """Stage block j + 2, then run the live tiles of block j."""
        q_tok, base_head, q_slot, row_parity, prev_row_finish = row
        kv_slot = carry[0]
        kv_tok = schedule.kv_token(kv, ctx)
        is_first = kv == lo
        is_partial, needs_bounds = schedule.block_flags(si, kv, ctx)
        num_live_tiles = schedule.num_live_tiles(kv, ctx)
        first_live_tile = 0 if paged else schedule.first_live_tile(kv, ctx)
        state.parity_smem_ref[0] = lax.rem(row_parity + kv - lo, 2)

        if paged:
            _, next_slot, block_desc, next_desc = carry
            first, second = ahead
            ahead_desc = select_desc(
                kv + 2 <= hi,
                varlen_desc(schedule, base_head, kv + 2, ctx),
                select_desc(kv + 1 == hi, first, second),
            )
            ahead_slot = lax.rem(next_slot + 1, NUM_KV_STAGES)
            for head in range(traits.head_fold):
                state.guard_smem_ref[head] = 0
            wait_paged_kv_block(traits, kv_refs, block_desc, kv_slot)
            next_carry = next_slot, ahead_slot, next_desc, ahead_desc
        else:
            ahead_desc = varlen_ahead_desc(
                schedule,
                base_head,
                jnp.int32(0),
                RowVisits(hi - kv + 1, lambda visit: kv + visit),
                ctx,
                ahead,
            )
            next_carry = advance_contiguous_kv(
                traits, kv_refs, state, carry, ahead_desc
            )

        def _attend(apply_bounds, skips_dead_tiles=False):
            if apply_bounds:
                stage_bounds(traits, schedule, bounds_vmem_ref, ctx, kv, kv_tok)
            if paged:
                # Start page DMAs inside this copy, away from their waits.
                unpack_paged_block(traits, kv_refs, block_desc, kv_slot)
                start_paged_kv_block(
                    traits, schedule, kv_refs, ahead_desc, ahead_slot
                )
            else:
                rotate_and_prefetch_k(traits, kv_refs, kv_slot, next_carry)
            attend_block(
                traits,
                variant,
                q_refs,
                kv_refs,
                state,
                q_slot=q_slot,
                kv_slot=kv_slot,
                q_tok=q_tok,
                kv_tok=kv_tok,
                is_first=is_first,
                defer_pv=True,
                bounds_vmem_ref=bounds_vmem_ref if apply_bounds else None,
                has_q_span=schedule.has_q_span,
                live_tiles=(first_live_tile, num_live_tiles)
                if skips_dead_tiles
                else None,
            )

        needs_any_mask = jnp.logical_or(is_partial, needs_bounds)

        @pl.when(jnp.logical_not(needs_any_mask))
        def _run_unmasked_block():
            _attend(apply_bounds=False)

        # Note (david): a per-seq q block's kv frontier is a runtime scalar, so
        # a masked block runs only its kv compute tiles below it, in a tile
        # loop that indexes the tile at runtime; only a sublane token axis
        # allows that.
        # Note (david): each tile loop step ends a basic block the fragment
        # pipeline cannot overlap across, so only a block with dead tiles takes
        # the loop: running every masked block through it slowed the packed
        # varlen kernel by 7% (v6e, 32:8 d128: 7.35 against 6.85 ms).
        if num_k_compute_tiles > 1:
            skips_dead_tiles = num_live_tiles < num_k_compute_tiles
            if not paged:
                skips_dead_tiles = jnp.logical_or(
                    skips_dead_tiles, first_live_tile > 0
                )
            runs_every_tile = jnp.logical_and(
                needs_any_mask, jnp.logical_not(skips_dead_tiles)
            )

            @pl.when(jnp.logical_and(needs_any_mask, skips_dead_tiles))
            def _run_live_tile_block():
                _attend(apply_bounds=True, skips_dead_tiles=True)

        else:
            runs_every_tile = needs_any_mask

        @pl.when(runs_every_tile)
        def _run_masked_block():
            _attend(apply_bounds=True)

        # Note (david): the previous row's last PV ran inside this block's
        # copy, and its final parity stays untouched until this row's second
        # block.
        @pl.when(jnp.logical_and(is_first, prev_row_finish.is_live > 0))
        def _finish_previous_row():
            _finish_row_out(prev_row_finish)

        return next_carry

    def _finish_row_out(finish):
        finish_row_out(
            traits,
            operands,
            state,
            out_refs,
            finish,
            schedule.packed_q_end,
        )

    def _row_body(g, si, carry):
        """carry ends with the row's first block's new parity and the previous
        row's RowFinish."""
        (
            q_loaded,
            q_inflight,
            q_slot,
            kv_carry,
            prev_out_tok,
            num_out_copies,
            row_state,
        ) = carry
        row_parity, prev_row_finish = row_state
        prev_row_finish = carried_finish(prev_row_finish)
        lo, hi, ctx = schedule.row_interval(si)
        # Note (david): past the grid's last row the lookahead is that row
        # itself, so the q stream prefetches nothing, and the kv stream reloads
        # blocks the kernel waits out after its loop.
        next_g, next_si = row_after(schedule, g, si)
        first_next_desc, second_next_desc, (_, _, next_ctx) = (
            varlen_first_blocks(traits, schedule, next_g, next_si)
        )
        base_head = g * group_heads
        next_head = next_g * group_heads
        q_tok = schedule.q_token(ctx)
        next_q_tok = schedule.q_token(next_ctx)

        q_loaded, q_inflight, q_slot = advance(
            g * num_rows + si,
            next_g * num_rows + next_si,
            lambda slot: start_q_row(traits, q_refs, base_head, q_tok, slot),
            lambda slot: start_q_row(
                traits, q_refs, next_head, next_q_tok, slot
            ),
            partial(wait_q_row, traits, variant, operands, q_refs),
            q_loaded,
            q_inflight,
            q_slot,
            num_stages,
        )
        kv_carry = lax.fori_loop(
            lo,
            hi + 1,
            lambda kv, block_carry: _block_step(
                si,
                kv,
                lo,
                hi,
                ctx,
                (q_tok, base_head, q_slot, row_parity, prev_row_finish),
                (first_next_desc, second_next_desc),
                block_carry,
            ),
            kv_carry,
        )

        finish = RowFinish(
            is_live=jnp.int32(1),
            si=si,
            q_tok=q_tok,
            base_head=base_head,
            num_blend_rows=schedule.blend_start(ctx) - q_tok,
            prev_out_tok=prev_out_tok,
            out_count=num_out_copies,
            parity=lax.rem(row_parity + hi - lo, 2),
        )
        finish_row_lse_and_sinks(
            traits, variant, operands, schedule, state, out_refs, g, finish
        )
        next_row_state = (1 - finish.parity, finish)
        return (
            q_loaded,
            q_inflight,
            q_slot,
            kv_carry,
            q_tok,
            num_out_copies + 1,
            next_row_state,
        )

    cancel_pending_pv(state)
    first_desc, second_desc, _ = varlen_first_blocks(
        traits, schedule, jnp.int32(0), jnp.int32(0)
    )
    if paged:
        start_paged_kv_block(traits, schedule, kv_refs, first_desc, 0)
        second_slot = jnp.int32(1)
        start_paged_kv_block(
            traits, schedule, kv_refs, second_desc, second_slot
        )
        kv_carry = jnp.int32(0), second_slot, first_desc, second_desc
    else:
        kv_carry = start_contiguous_kv(traits, kv_refs, first_desc, second_desc)

    minus_one = jnp.int32(-1)
    zero = jnp.int32(0)
    init_carry = (
        minus_one,
        minus_one,
        zero,
        kv_carry,
        zero,
        zero,
        (zero, RowFinish(*([zero] * len(RowFinish._fields)))),
    )
    *_, kv_carry, _, num_out_copies, row_state = lax.fori_loop(
        0,
        num_head_groups,
        lambda g, group_carry: lax.fori_loop(
            0,
            num_rows,
            lambda si, row_carry: _row_body(g, si, row_carry),
            group_carry,
        ),
        init_carry,
    )
    # No following row remains to issue the final PV or finish the output.
    last_row_finish = carried_finish(row_state[1])
    drain_pending_pv(traits, state)

    @pl.when(last_row_finish.is_live > 0)
    def _finish_last_row():
        _finish_row_out(last_row_finish)

    if paged:
        last, after, last_desc, after_desc = kv_carry
        wait_paged_kv_block(traits, kv_refs, last_desc, last)
        wait_paged_kv_block(traits, kv_refs, after_desc, after)
    else:
        drain_contiguous_kv(traits, kv_refs, kv_carry)

    drain(
        num_out_copies,
        num_stages,
        lambda slot: o_copy(traits, out_refs, 0, 0, slot).wait(),
    )

    fill_packed_tail(
        traits, variant, out_refs, schedule.packed_q_end, num_head_groups
    )


def varlen_pallas_call(
    smem_operands: list[jax.Array],
    q: jax.Array,
    k: jax.Array,
    v: jax.Array,
    traits: FwdTraits,
    variant: Variant,
    *,
    varlen_sched: VarlenSchedule,
    layout: ScheduleTableLayout,
    interpret: bool,
    rotary: tuple[jax.Array, jax.Array | None] | None,
) -> jax.Array | tuple[jax.Array, jax.Array]:
    """Validate q/k/v against traits, allocate the varlen scratch and run the
    varlen kernel.

    smem_operands are the kernel's SMEM inputs (schedule table, then the sink
    logits under has_sinks), and rotary is prepare_rotary's packed (batch,
    tokens, head_dim) Q and K pair (K None when K arrives rotated) that
    traits' rotary fields describe. Returns o shaped like q (head_dim_v wide),
    or (o, lse) with a (num_q_heads, q_seq_len) float32 natural-log lse.
    """
    assert traits.is_per_seq and not traits.is_paged, traits
    # make_flash_attn_mha rejects any other layout for a per-seq build.
    assert traits.qkv_layout == QKVLayout.HEAD_DIM_MINOR, traits.qkv_layout
    assert not traits.transposed_pv, traits
    assert (rotary is None) == (traits.rotary_dim == 0), traits.rotary_dim
    num_q_heads, head_dim_v = traits.num_q_heads, traits.head_dim_v
    token_major = traits.token_major
    return_lse = variant.return_lse

    q_seq_len, kv_seq_len = check_qkv_operands(q, k, v, traits)
    rotary_dtype, rotary_operands = check_rotary_operands(
        rotary, traits, q.dtype, q_seq_len, kv_seq_len
    )
    if traits.uses_mxu_pipeline:
        scratch_shapes_of = varlen_mxu_scratch_shapes
    else:
        scratch_shapes_of = qkv_scratch_shapes
    scratch_shapes = scratch_shapes_of(
        traits,
        q_dtype=q.dtype,
        k_dtype=k.dtype,
        v_dtype=v.dtype,
        rotary_dtype=rotary_dtype,
        return_lse=return_lse,
    )
    kernel_inputs = [q, k, v, *rotary_operands]
    smem_spec = pl.BlockSpec(memory_space=pltpu.SMEM)
    any_spec = pl.BlockSpec(memory_space=pl.ANY)
    in_specs = [smem_spec] * len(smem_operands) + [any_spec] * len(
        kernel_inputs
    )

    if token_major is None:
        o_shape = (num_q_heads, q_seq_len, head_dim_v)
    else:
        o_shape = (
            *q.shape[:-2],
            q_seq_len,
            token_major.num_q_heads * head_dim_v,
        )
    # Note (david): per-seq LSE gives every head group an explicit minor axis of
    # whole 128-lane tiles, so the kernel DMAs complete tiles at offset zero
    # and groups never alias in the physical layout; only the first
    # group_heads lanes are returned.
    group_heads = traits.group_heads
    lse_shape = (num_q_heads // group_heads, q_seq_len, NUM_LANES)
    if return_lse:
        out_specs = [any_spec, any_spec]
        out_shape = [
            jax.ShapeDtypeStruct(o_shape, q.dtype),
            jax.ShapeDtypeStruct(lse_shape, jnp.float32),
        ]
    else:
        out_specs = any_spec
        out_shape = jax.ShapeDtypeStruct(o_shape, q.dtype)

    kernel_name = "flash_attn_mha_static_t1_guarded_fwd_varlen_per_seq"
    with jax.named_scope(kernel_name):
        outputs = pl.pallas_call(
            partial(
                flash_fwd_varlen_kernel,
                traits=traits,
                variant=variant,
                varlen_sched=varlen_sched,
                layout=layout,
            ),
            in_specs=in_specs,
            out_specs=out_specs,
            out_shape=out_shape,
            scratch_shapes=scratch_shapes,
            name=kernel_name,
            compiler_params=pltpu.CompilerParams(
                vmem_limit_bytes=vmem_limit_bytes()
            ),
            interpret=pltpu.InterpretParams() if interpret else False,
        )(*smem_operands, *kernel_inputs)
    if not return_lse:
        return outputs
    o, lse_kernel = outputs
    return o, lse_kernel[:, :, :group_heads].swapaxes(1, 2).reshape(
        num_q_heads, q_seq_len
    )


def pad_to_blocks(
    q: jax.Array,
    k: jax.Array,
    v: jax.Array,
    rotary: tuple[jax.Array, jax.Array | None] | None,
    traits: FwdTraits,
) -> tuple[
    jax.Array,
    jax.Array,
    jax.Array,
    tuple[jax.Array, jax.Array | None] | None,
    VarlenSchedule,
]:
    """q, k, v and rotary with their packed token axes padded to at least
    one block of traits, and the schedule of the padded totals. Padding rows
    lie past cu_seqlens[-1], so no block reads them as keys."""
    token_axis = q.ndim - 2
    num_pad_q = max(traits.bq - q.shape[token_axis], 0)
    num_pad_kv = max(traits.bkv - k.shape[token_axis], 0)
    padded_q = pad_axis(q, token_axis, num_pad_q)
    padded_k, padded_v = (
        pad_axis(operand, token_axis, num_pad_kv) for operand in (k, v)
    )
    if rotary is None:
        padded_rotary = None
    else:
        q_coeff, k_coeff = rotary
        padded_rotary = (
            pad_axis(q_coeff, ROTARY_TOKEN_AXIS, num_pad_q),
            None
            if k_coeff is None
            else pad_axis(k_coeff, ROTARY_TOKEN_AXIS, num_pad_kv),
        )
    padded_sched = VarlenSchedule(
        padded_total_q=padded_q.shape[token_axis],
        padded_total_k=padded_k.shape[token_axis],
    )
    return padded_q, padded_k, padded_v, padded_rotary, padded_sched


def flash_attn_forward_varlen(
    q: jax.Array,
    k: jax.Array,
    v: jax.Array,
    cu_seqlens_q: jax.Array,
    cu_seqlens_k: jax.Array,
    sinks: jax.Array | None = None,
    *,
    varlen_sched: VarlenSchedule,
    traits: FwdTraits,
    variant: Variant,
    interpret: bool,
    rotary: tuple[jax.Array, jax.Array | None] | None = None,
    rotary_interleaved: bool = False,
) -> jax.Array | tuple[jax.Array, jax.Array]:
    check_cu_seqlens_pair(cu_seqlens_k, cu_seqlens_q)
    assert traits.is_per_seq, traits
    traits = dataclasses.replace(
        traits, **rotary_fields(rotary, rotary_interleaved)
    )
    # Head-major (heads, tokens, d) and token-major (tokens, heads * d)
    # both have tokens on the penultimate axis. Rotary always has axis 1.
    q_len = q.shape[-2]
    if traits.uses_mxu_pipeline:
        traits = dataclasses.replace(
            traits,
            head_fold=1,
            gqa_fold=varlen_gqa_fold(
                traits.q_heads_per_kv_head, traits.token_major is not None
            ),
        )
        q, k, v, rotary, varlen_sched = pad_to_blocks(q, k, v, rotary, traits)
    outputs = run_varlen_kernel(
        q,
        k,
        v,
        rotary,
        seq_operands=(cu_seqlens_q, cu_seqlens_k, sinks),
        varlen_sched=varlen_sched,
        traits=traits,
        variant=variant,
        interpret=interpret,
    )
    if not traits.uses_mxu_pipeline:
        return outputs
    if not variant.return_lse:
        return outputs[..., :q_len, :]
    out, lse = outputs
    return out[..., :q_len, :], lse[:, :q_len]


def check_varlen_sinks(
    sinks: jax.Array, q: jax.Array, traits: FwdTraits
) -> None:
    """Raise unless sinks is (nheads,), one logit per q head."""
    # Note (deepolar): packed rows carry no batch, so the flat q head is the
    # sequence head itself.
    if traits.token_major is None:
        num_seq_heads, *_ = q.shape
    else:
        num_seq_heads = traits.token_major.num_q_heads
    if sinks.shape != (num_seq_heads,):
        raise ValueError(
            f"sinks must be ({num_seq_heads},), one per q head; got"
            f" {sinks.shape}."
        )


def run_varlen_kernel(
    q: jax.Array,
    k: jax.Array,
    v: jax.Array,
    rotary: tuple[jax.Array, jax.Array | None] | None,
    *,
    seq_operands: tuple[jax.Array, jax.Array, jax.Array | None],
    varlen_sched: VarlenSchedule,
    traits: FwdTraits,
    variant: Variant,
    interpret: bool,
) -> jax.Array | tuple[jax.Array, jax.Array]:
    """Build the schedule table of seq_operands, (cu_seqlens_q, cu_seqlens_k,
    sinks), and run the varlen kernel of traits."""
    cu_seqlens_q, cu_seqlens_k, sinks = seq_operands
    # Note (david): padding rows past cu_seqlens_q[-1] own no q block and come
    # back out = 0, lse = -inf, so they cost no attention; kv tokens past
    # cu_seqlens_k[-1] are masked wherever a block loads them. Resolving the
    # schedule once per call spares every q block a search of the cu_seqlens.
    left, right = variant.window
    table, layout = varlen_schedule_table(
        cu_seqlens_q,
        cu_seqlens_k,
        varlen_sched=varlen_sched,
        bq=traits.bq,
        bkv=traits.bkv,
        bkv_compute=traits.bkv_compute,
        left=left,
        right=right,
        max_kept_rows=(
            pivot_kept_rows(variant.window)
            if traits.uses_mxu_pipeline
            else None
        ),
        mxu_groups=(
            varlen_mxu_groups(traits) if traits.uses_mxu_pipeline else None
        ),
    )
    smem_operands = [table]
    variant.check_sinks_operand(sinks)
    if sinks is not None:
        check_varlen_sinks(sinks, q, traits)
        smem_operands.append(sink_logits(sinks))

    return varlen_pallas_call(
        smem_operands,
        q,
        k,
        v,
        traits,
        variant,
        varlen_sched=varlen_sched,
        layout=layout,
        interpret=interpret,
        rotary=rotary,
    )
