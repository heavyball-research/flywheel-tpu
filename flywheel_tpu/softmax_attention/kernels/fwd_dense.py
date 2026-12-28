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

"""Dense forward kernels: static and runtime causal offset schedules."""

# Both kernels run one main loop, dense_fwd_body.

import dataclasses
from collections.abc import Callable, Sequence
from functools import partial

import jax
import jax.numpy as jnp
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from flywheel_tpu.softmax_attention.block_stream import (
    advance_contiguous_kv,
    dense_desc,
    dense_first_blocks,
    drain_contiguous_kv,
    rotate_and_prefetch_k,
    row_after,
    select_desc,
    start_contiguous_kv,
)
from flywheel_tpu.softmax_attention.config import (
    QKVLayout,
    TokenMajorInfo,
    from_head_minor,
    vmem_limit_bytes,
)
from flywheel_tpu.softmax_attention.dma import drain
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
    RowFinish,
    advance_dense_q_row,
    finish_row_lse_and_sinks,
    finish_row_out,
    o_copy,
    split_fwd_refs,
    wait_q_row,
    wait_rotated_kv_block,
)
from flywheel_tpu.softmax_attention.inputs import ROTARY_TOKEN_AXIS, pad_axis
from flywheel_tpu.softmax_attention.mxu.config import dense_has_checked_units
from flywheel_tpu.softmax_attention.mxu.kernels.dense import (
    CheckRefs,
    make_dense_mxu_row,
)
from flywheel_tpu.softmax_attention.mxu.pipeline import FRAGMENT_ROWS
from flywheel_tpu.softmax_attention.schedule import (
    DenseFwdParams,
    FwdSchedule,
    make_dense_fwd_schedule,
    make_runtime_offset_dense_fwd_schedule,
    window_fragment_plans,
)
from flywheel_tpu.softmax_attention.softmax import sink_logits
from flywheel_tpu.softmax_attention.traits import FwdTraits
from flywheel_tpu.softmax_attention.variant import Variant, VariantOperands


def flash_fwd_kernel(
    *refs: jax.Ref,
    traits: FwdTraits,
    variant: Variant,
    dense_params: DenseFwdParams,
    num_valid_keys: int | None = None,
) -> None:
    if variant.has_sinks:
        sinks_smem_ref, q_hbm_ref, k_hbm_ref, v_hbm_ref, *refs = refs
    else:
        sinks_smem_ref = None
        q_hbm_ref, k_hbm_ref, v_hbm_ref, *refs = refs
    dense_fwd_body(
        traits,
        variant,
        make_dense_fwd_schedule(dense_params),
        q_hbm_ref,
        k_hbm_ref,
        v_hbm_ref,
        refs,
        operands=VariantOperands(sinks_smem_ref=sinks_smem_ref),
        num_valid_keys=num_valid_keys,
    )


def dense_fwd_body(
    traits: FwdTraits,
    variant: Variant,
    schedule: FwdSchedule,
    q_hbm_ref: jax.Ref,
    k_hbm_ref: jax.Ref,
    v_hbm_ref: jax.Ref,
    refs: Sequence[jax.Ref],
    *,
    operands: VariantOperands,
    num_valid_keys: int | None = None,
) -> None:
    """Run the dense fragment pipeline over every block the schedule yields.

    traits and variant are static layout and attention options,
    and operands the variant's traced values, and refs are the rotary
    operands, the outputs and the scratch, in qkv_scratch_shapes's order.
    The logits run in log2 units: Q reaches the QK matmul pre-multiplied by
    log2(e). Under traits.uses_mxu_pipeline the rows run through
    make_dense_mxu_row instead. The varlen and paged
    builds run their own loops (kernels/fwd_varlen.py, kernels/fwd_paged.py).

    operands.sinks_smem_ref is None or an SMEM (nheads,) float32 of
    per-head sink logits in log2 units, one per sequence head (flat q head f
    reads f % nheads, or f // heads_outer_batch heads-outer), each added to
    its head's softmax denominator. num_valid_keys is an explicit MXU build's kv
    keys before the padding to whole blocks; None when the mask shows no
    padded key to an unpadded q row (shows_padded_keys).
    """
    assert not (traits.is_paged or traits.is_per_seq), traits
    assert schedule.q_token is None and schedule.num_live_tiles is None
    # A dense grid has no packed padding rows to fill.
    assert schedule.packed_q_end is None, schedule.packed_q_end
    bq, bkv = traits.bq, traits.bkv
    bq_compute, bkv_compute = traits.bq_compute, traits.bkv_compute
    num_stages = traits.num_stages
    variant.check_operands(operands)
    return_lse = variant.return_lse
    window = variant.window
    causal_offset = variant.mask_offset(operands)

    q_refs, kv_refs, out_refs, _, scratch = split_fwd_refs(
        traits, return_lse, q_hbm_ref, k_hbm_ref, v_hbm_ref, refs
    )
    if traits.uses_mxu_pipeline:
        state, row_end_sum_vmem_ref, *check = scratch
        check_refs = (
            CheckRefs(*check)
            if dense_has_checked_units(
                schedule.num_kv_blocks, bq // FRAGMENT_ROWS
            )
            else None
        )
        assert check_refs is not None or not check
    else:
        (state,) = scratch

    has_static_mask = window != (None, None)
    num_head_groups = schedule.num_head_groups
    num_rows = schedule.num_rows
    # Note (david): a partial block of a dense window (causal included) masks
    # every fragment of the generic copy, about as many VPU ops as the softmax.
    # Under bq % bkv == 0 and a static offset its fragment flags are static per
    # block offset, so each offset runs its own branch-free copy over the band
    # alone; runtime fragment flags measured 2x slower than masking everything,
    # since a branch per fragment breaks the QK/PV overlap. Any other build
    # masks every fragment of a partial block, which costs compute, never
    # correctness. A runtime causal_offset is a traced scalar, so the isinstance
    # keeps it off.
    if has_static_mask and isinstance(causal_offset, int) and bq % bkv == 0:
        window_plans = window_fragment_plans(
            bq=bq,
            bkv=bkv,
            bq_compute=bq_compute,
            bkv_compute=bkv_compute,
            left=window[0],
            right=window[1],
            causal_offset=causal_offset,
        )
    else:
        window_plans = None

    def _block_step(si, kv, lo, hi, ctx, row, ahead, carry):
        """One kv block of row si. ahead holds the descriptors of the next row's
        first two blocks in the flattened block order, and carry this block's
        and the next block's ring slot, freshness and descriptor."""
        q_tok, base_head, q_slot, row_parity = row
        kv_slot = carry[0]
        kv_tok = kv * bkv
        is_first = kv == lo
        is_partial, _ = schedule.block_flags(si, kv, ctx)
        # Note (david): row_sum and o scratch ping-pong, so a block's first kv
        # tile reads the previous block's exit state while later tiles update in
        # place; each head keeps its own guard flag, so one head's overflow
        # never replays another. The parity is re-read from SMEM at every use:
        # held as a loop value it lengthened every copy's schedule by about 30%
        # (v6e, 512 x 512 paged: 3537 against 2872 bundles).
        state.parity_smem_ref[0] = lax.rem(row_parity + kv - lo, 2)

        first_next_row_desc, second_ahead_desc = ahead
        ahead_desc = select_desc(
            kv + 2 <= hi,
            dense_desc(traits, schedule, base_head, kv + 2),
            select_desc(kv + 1 == hi, first_next_row_desc, second_ahead_desc),
        )
        next_carry = advance_contiguous_kv(
            traits, kv_refs, state, carry, ahead_desc
        )

        def _attend(mask_window, window_fragments=None, carries_out=False):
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
                defer_pv=carries_out,
                causal_offset=causal_offset,
                mask_window=mask_window,
                window_fragments=window_fragments,
            )

        @pl.when(jnp.logical_not(is_partial))
        def _run_unmasked_block():
            _attend(mask_window=False, carries_out=True)

        if window_plans is not None:
            for block_offset, fragments in window_plans.items():

                @pl.when(
                    jnp.logical_and(is_partial, kv_tok - q_tok == block_offset)
                )
                def _run_window_block(fragments=fragments):
                    _attend(mask_window=True, window_fragments=fragments)

        else:

            @pl.when(is_partial)
            def _run_masked_block():
                _attend(mask_window=has_static_mask)

        return next_carry

    def _row_body(g, si, carry):
        """A dense row drains its own last PV and finishes at its end, so its
        first block starts at parity 0."""
        (
            q_loaded,
            q_inflight,
            q_slot,
            kv_carry,
            num_out_copies,
        ) = carry
        row_parity = 0
        lo, hi, ctx = schedule.row_interval(si)
        # Note (david): past the grid's last row the lookahead is that row
        # itself, so the q stream prefetches nothing, and the kv stream reloads
        # blocks the kernel waits out after its loop.
        next_g, next_si = row_after(schedule, g, si)
        first_next_desc, second_next_desc = dense_first_blocks(
            traits, schedule, next_g, next_si
        )
        (base_head, q_tok), (q_loaded, q_inflight, q_slot) = (
            advance_dense_q_row(
                traits,
                schedule,
                q_refs,
                partial(wait_q_row, traits, variant, operands, q_refs),
                (g, si),
                (next_g, next_si),
                (q_loaded, q_inflight, q_slot),
            )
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
                (q_tok, base_head, q_slot, row_parity),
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
            num_blend_rows=jnp.int32(0),
            prev_out_tok=jnp.int32(0),
            out_count=num_out_copies,
            parity=lax.rem(row_parity + hi - lo, 2),
        )
        finish_row_lse_and_sinks(
            traits, variant, operands, schedule, state, out_refs, g, finish
        )

        drain_pending_pv(traits, state)
        finish_row_out(traits, operands, state, out_refs, finish, None)
        return (
            q_loaded,
            q_inflight,
            q_slot,
            kv_carry,
            num_out_copies + 1,
        )

    if traits.uses_mxu_pipeline:
        row_body, row_visits = make_dense_mxu_row(
            traits=traits,
            variant=variant,
            operands=operands,
            schedule=schedule,
            q_refs=q_refs,
            kv_refs=kv_refs,
            out_refs=out_refs,
            row_state=state,
            row_end_sum_vmem_ref=row_end_sum_vmem_ref,
            check_refs=check_refs,
            num_valid_keys=num_valid_keys,
        )
    else:
        row_body, row_visits = _row_body, None

    cancel_pending_pv(state)
    first_desc, second_desc = dense_first_blocks(
        traits,
        schedule,
        jnp.int32(0),
        jnp.int32(0),
        row_visits,
    )
    kv_carry = start_contiguous_kv(traits, kv_refs, first_desc, second_desc)
    if traits.uses_mxu_pipeline:
        # An explicit row starts with its first block staged.
        wait_rotated_kv_block(traits, kv_refs, 0)
    minus_one = jnp.int32(-1)
    zero = jnp.int32(0)
    init_carry = (minus_one, minus_one, zero, kv_carry, zero)
    *_, kv_carry, num_out_copies = lax.fori_loop(
        0,
        num_head_groups,
        lambda g, group_carry: lax.fori_loop(
            0,
            num_rows,
            lambda si, row_carry: row_body(g, si, row_carry),
            group_carry,
        ),
        init_carry,
    )
    drain_contiguous_kv(traits, kv_refs, kv_carry)
    drain(
        num_out_copies,
        num_stages,
        lambda slot: o_copy(traits, out_refs, 0, 0, slot).wait(),
    )


def dense_pallas_call(
    kernel: Callable[..., None],
    smem_operands: list[jax.Array],
    q: jax.Array,
    k: jax.Array,
    v: jax.Array,
    traits: FwdTraits,
    variant: Variant,
    *,
    kernel_name: str,
    interpret: bool,
    rotary: tuple[jax.Array, jax.Array | None] | None = None,
) -> jax.Array | tuple[jax.Array, jax.Array]:
    """Validate q/k/v against traits, allocate the dense scratch and run a
    dense kernel.

    kernel is the mode kernel with its schedule already bound; traits and
    variant are bound here. smem_operands lead the kernel's inputs, among them
    the variant's traced values, which the kernel reads into VariantOperands.
    rotary is prepare_rotary's packed (batch, tokens, head_dim) Q and K pair
    (K None when K arrives rotated) that traits' rotary fields describe.
    Returns o shaped like q (head_dim_v wide), or (o, lse) with a (num_q_heads,
    q_seq_len) float32 natural-log lse.
    """
    assert not (traits.is_paged or traits.is_per_seq), traits
    bq, bkv = traits.bq, traits.bkv
    qkv_layout, o_layout = traits.qkv_layout, traits.o_layout
    num_q_heads, head_dim_v = traits.num_q_heads, traits.head_dim_v
    transposed_pv = traits.transposed_pv
    token_major = traits.token_major
    return_lse = variant.return_lse
    assert (rotary is None) == (traits.rotary_dim == 0), traits.rotary_dim

    q_seq_len, kv_seq_len = check_qkv_operands(q, k, v, traits)

    # Note (david): a per-seq schedule clamps its windows to the axis end and
    # checks that each block fits, so only the dense grid needs the
    # divisibility.
    if q_seq_len % bq or kv_seq_len % bkv:
        raise ValueError(f"{bq=} and {bkv=} must divide the sequence lengths.")
    rotary_dtype, rotary_operands = check_rotary_operands(
        rotary, traits, q.dtype, q_seq_len, kv_seq_len
    )
    scratch_shapes = qkv_scratch_shapes(
        traits,
        q_dtype=q.dtype,
        k_dtype=k.dtype,
        v_dtype=v.dtype,
        rotary_dtype=rotary_dtype,
        return_lse=return_lse,
        num_kv_blocks=kv_seq_len // bkv,
    )

    if qkv_layout == QKVLayout.SEQ_MINOR:
        q_in, k_in, v_in, *rotary_in = (
            operand.swapaxes(-1, -2) for operand in (q, k, v, *rotary_operands)
        )
    else:
        q_in, k_in, v_in, *rotary_in = (q, k, v, *rotary_operands)
    kernel_inputs = [q_in, k_in, v_in, *rotary_in]
    smem_spec = pl.BlockSpec(memory_space=pltpu.SMEM)
    any_spec = pl.BlockSpec(memory_space=pl.ANY)
    in_specs = [smem_spec] * len(smem_operands) + [any_spec] * len(
        kernel_inputs
    )

    if token_major is None:
        o_shape = (
            num_q_heads,
            *from_head_minor((q_seq_len, head_dim_v), o_layout),
        )
    else:
        o_shape = (
            *q.shape[:-2],
            q_seq_len,
            token_major.num_q_heads * head_dim_v,
        )
    lse_shape = (num_q_heads, q_seq_len)
    if return_lse:
        out_specs = [any_spec, any_spec]
        out_shape = [
            jax.ShapeDtypeStruct(o_shape, q.dtype),
            jax.ShapeDtypeStruct(lse_shape, jnp.float32),
        ]
    else:
        out_specs = any_spec
        out_shape = jax.ShapeDtypeStruct(o_shape, q.dtype)

    with jax.named_scope(kernel_name):
        outputs = pl.pallas_call(
            partial(kernel, traits=traits, variant=variant),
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
    o_kernel, lse_kernel = outputs if return_lse else (outputs, None)
    # Note (david): transposed_pv emits (heads, head_dim_v, seq); for d64 the
    # swap back is the {1,2,0} layout XLA already prefers, so it folds into a
    # bitcast.
    o = o_kernel.swapaxes(-1, -2) if transposed_pv else o_kernel
    if not return_lse:
        return o
    else:
        return o, lse_kernel


def check_dense_sinks(
    sinks: jax.Array,
    num_flat_heads: int,
    heads_outer_batch: int | None,
    token_major: TokenMajorInfo | None,
) -> None:
    """Raise unless sinks is (nheads,), one logit per sequence head."""
    # Note (deepolar): a head-major kernel sees batch * nheads flat heads, so
    # only heads-outer and token-major pin nheads. Batch-outer cannot tell
    # nheads from batch, so it only checks that the length divides the flat
    # heads: every flat head then reads inside the sinks, but a wrong length
    # that divides them passes.
    if token_major is not None:
        is_valid = sinks.shape == (token_major.num_q_heads,)
    elif heads_outer_batch is not None:
        is_valid = sinks.shape == (num_flat_heads // heads_outer_batch,)
    else:
        is_valid = sinks.ndim == 1
        if is_valid:
            (num_sinks,) = sinks.shape
            is_valid = num_sinks > 0 and num_flat_heads % num_sinks == 0
    if not is_valid:
        raise ValueError(
            "sinks must be (nheads,), one logit per sequence head, for"
            f" {num_flat_heads} flat q heads; got {sinks.shape}."
        )


def flash_attn_forward(
    q: jax.Array,
    k: jax.Array,
    v: jax.Array,
    sinks: jax.Array | None = None,
    *,
    dense_params: DenseFwdParams,
    traits: FwdTraits,
    variant: Variant,
    interpret: bool,
    rotary: tuple[jax.Array, jax.Array | None] | None = None,
    rotary_interleaved: bool = False,
) -> jax.Array | tuple[jax.Array, jax.Array]:
    variant.check_sinks_operand(sinks)
    if sinks is not None:
        num_flat_heads, *_ = q.shape
        check_dense_sinks(
            sinks,
            num_flat_heads,
            dense_params.heads_outer_batch,
            traits.token_major,
        )
    smem_operands = [] if sinks is None else [sink_logits(sinks)]
    return run_dense_call(
        partial(flash_fwd_kernel, dense_params=dense_params),
        smem_operands,
        q,
        k,
        v,
        dataclasses.replace(
            traits, **rotary_fields(rotary, rotary_interleaved)
        ),
        variant,
        dense_params,
        kernel_name="flash_attn_mha_static_t1_guarded_fwd",
        interpret=interpret,
        rotary=rotary,
    )


# The token axis of a head-major (heads, seq, head_dim) or token-major
# (batch, seq, heads * head_dim) operand.
TOKEN_AXIS = -2


def shows_padded_keys(variant: Variant, seqlen_q: int, seqlen_kv: int) -> bool:
    """Whether variant's mask shows a key past the kv axis's seqlen_kv keys to
    one of the seqlen_q q rows: not under a right bound that keeps the last
    row inside the axis."""
    _, right = variant.window
    if right is None or variant.runtime_causal_offset:
        return True
    return seqlen_q - 1 + variant.causal_offset + right >= seqlen_kv


def run_dense_call(
    kernel: Callable[..., None],
    smem_operands: list[jax.Array],
    q: jax.Array,
    k: jax.Array,
    v: jax.Array,
    traits: FwdTraits,
    variant: Variant,
    dense_params: DenseFwdParams,
    *,
    kernel_name: str,
    interpret: bool,
    rotary: tuple[jax.Array, jax.Array | None] | None,
) -> jax.Array | tuple[jax.Array, jax.Array]:
    """dense_pallas_call of kernel. An explicit MXU build runs on q and kv
    axes padded to whole blocks of dense_params, its outputs sliced back to
    q's rows; the kernel hides the padded keys where the mask shows them to
    one of those rows (shows_padded_keys)."""
    run_call = partial(
        dense_pallas_call,
        smem_operands=smem_operands,
        traits=traits,
        variant=variant,
        kernel_name=kernel_name,
        interpret=interpret,
    )
    if not traits.uses_mxu_pipeline:
        return run_call(kernel, q=q, k=k, v=v, rotary=rotary)
    token_axis = q.ndim + TOKEN_AXIS
    seqlen_q, seqlen_kv = q.shape[token_axis], k.shape[token_axis]
    # The schedule's last row may end before the q axis: under a window its
    # last q blocks may see no key.
    num_pad_q = -seqlen_q % traits.bq
    num_pad_kv = dense_params.num_kv_blocks * traits.bkv - seqlen_kv
    num_valid_keys = None
    if num_pad_kv and shows_padded_keys(variant, seqlen_q, seqlen_kv):
        num_valid_keys = seqlen_kv
    padded_rotary = rotary
    if rotary is not None:
        q_coeff, k_coeff = rotary
        padded_rotary = (
            pad_axis(q_coeff, ROTARY_TOKEN_AXIS, num_pad_q),
            None
            if k_coeff is None
            else pad_axis(k_coeff, ROTARY_TOKEN_AXIS, num_pad_kv),
        )
    outputs = run_call(
        partial(kernel, num_valid_keys=num_valid_keys),
        q=pad_axis(q, token_axis, num_pad_q),
        k=pad_axis(k, token_axis, num_pad_kv),
        v=pad_axis(v, token_axis, num_pad_kv),
        rotary=padded_rotary,
    )
    if not variant.return_lse:
        return outputs[..., :seqlen_q, :]
    o, lse = outputs
    return o[..., :seqlen_q, :], lse[:, :seqlen_q]


def flash_fwd_runtime_offset_kernel(
    # Inputs.
    offset_smem_ref: jax.Ref,  # [1] i32 runtime causal offset
    q_hbm_ref: jax.Ref,  # Q operand, full array, pl.ANY
    k_hbm_ref: jax.Ref,  # K operand, full array, pl.ANY
    v_hbm_ref: jax.Ref,  # V operand, full array, pl.ANY
    # Rotary operands, outputs and scratch, in qkv_scratch_shapes's order.
    *refs: jax.Ref,
    traits: FwdTraits,
    variant: Variant,
    dense_params: DenseFwdParams,
    num_valid_keys: int | None = None,
) -> None:
    runtime_offset = offset_smem_ref[0]
    dense_fwd_body(
        traits,
        variant,
        make_runtime_offset_dense_fwd_schedule(dense_params, runtime_offset),
        q_hbm_ref,
        k_hbm_ref,
        v_hbm_ref,
        refs,
        operands=VariantOperands(causal_offset=runtime_offset),
        num_valid_keys=num_valid_keys,
    )


def flash_attn_forward_runtime_offset(
    q: jax.Array,
    k: jax.Array,
    v: jax.Array,
    runtime_offset: jax.Array,
    *,
    dense_params: DenseFwdParams,
    traits: FwdTraits,
    variant: Variant,
    interpret: bool,
    rotary: tuple[jax.Array, jax.Array | None] | None = None,
    rotary_interleaved: bool = False,
) -> jax.Array | tuple[jax.Array, jax.Array]:
    variant.check_sinks_operand(None)
    offset = jnp.asarray(runtime_offset, jnp.int32).reshape(1)
    return run_dense_call(
        partial(flash_fwd_runtime_offset_kernel, dense_params=dense_params),
        [offset],
        q,
        k,
        v,
        dataclasses.replace(
            traits, **rotary_fields(rotary, rotary_interleaved)
        ),
        variant,
        dense_params,
        kernel_name="flash_attn_mha_runtime_offset_fwd",
        interpret=interpret,
        rotary=rotary,
    )
