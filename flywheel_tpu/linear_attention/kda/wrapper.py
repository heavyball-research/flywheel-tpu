# Copyright 2026 Google LLC
# Modifications copyright 2026 heavyball-research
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
"""Fused conv1d + KDA kernel: its pallas_call and entry points."""

import dataclasses
import functools
import math
from collections.abc import Callable

import jax
import jax.numpy as jnp
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from flywheel_tpu.core.tiling import round_up
from flywheel_tpu.core.tpu import BF16_TILE_ROWS, F32_BYTES
from flywheel_tpu.linear_attention.kda import (
    compute_conv1d,
    compute_kda,
    config,
    memory_ref,
    vmem_ldst,
)

# Note (david): a verify window keeps one state checkpoint per position in
# VMEM, so large-head models (e.g. Qwen3.5-397B: 64 local v-heads, 21M per
# buffered window even at tile_size 1) do not fit the default budget; windowed
# kernels get a higher limit and the decode tile is sized against it.
# Note (deepolar): at 0.7 of v7x's VMEM, a mixed tile of 128 tokens does not
# compile for the largest KDA and GDN head counts at head_dim 128; 0.8 fits
# them.
# A higher limit costs more than it gains: XLA treats the limit as taken while
# the kernel runs, and near all of VMEM it splits the small ops around the
# kernel into more ops, which slows every decode call.
DEFAULT_VMEM_FRACTION = 0.8
WINDOWED_VMEM_FRACTION = 0.9
# Note (david): pallas_call operands are the flattened metadata leaves, then
# qkv, b, g, conv_state, recurrent_state and the aliased output.
CONV_STATE_OPERAND = 3
RECURRENT_STATE_OPERAND = 4
ALIASED_OUT_OPERAND = 5


def chunk_qkv_view(
    qkv_slot_ref: jax.Array, chunk_idx: int | jax.Array, cfg: config.KDAConfig
) -> jax.Array:
    """[seq, compute_chunk_size, dim] view of chunk chunk_idx of a block-grid
    input; a static index is bounds-checked at trace time."""
    compute_chunk = cfg.compute_chunk_size
    if isinstance(chunk_idx, int):
        chunk_end = (chunk_idx + 1) * compute_chunk
        assert chunk_idx >= 0 and chunk_end <= cfg.qkv_block_rows, (
            chunk_idx,
            compute_chunk,
        )
        chunk_start = chunk_idx * compute_chunk
    else:
        chunk_start = pl.multiple_of(chunk_idx * compute_chunk, compute_chunk)
    return qkv_slot_ref.at[:, pl.ds(chunk_start, compute_chunk)]


def store_out_rows(
    out_slot_ref: jax.Array,
    out: jax.Array,
    chunk_idx: int | jax.Array,
    delta: jax.Array,
    metadata_ref: memory_ref.MetadataRef,
    p_id: jax.Array,
    cfg: config.KDAConfig,
) -> None:
    """Write one compute chunk's output into the tile's output stage.

    out is [seq, chunk, v_dim_size]. PER_SEQ writes chunk chunk_idx at its
    block-grid rows; BATCHED packs each sequence's real rows back to back from
    stage row delta.
    """
    out_dtype = out_slot_ref.dtype
    if cfg.mode == config.KDAMode.PER_SEQ:
        compute_chunk = cfg.compute_chunk_size
        if isinstance(chunk_idx, int):
            row_offset = chunk_idx * compute_chunk
        else:
            # Note (david): out_window_rows makes the stage a multiple of
            # STAGE_TILE_ROWS, which v7x tiles 16 rows deep, so an 8-row hint
            # cannot prove this store aligned (E2003). The chunk grid can.
            row_offset = pl.multiple_of(
                chunk_idx * compute_chunk, compute_chunk
            )
        out_slot_ref[pl.ds(row_offset, compute_chunk)] = out[0].astype(
            out_dtype
        )
    else:
        stage = out_slot_ref[...]
        stage_rows = lax.broadcasted_iota(jnp.int32, stage.shape, 0)
        seq_row_start = delta
        for seq_idx in range(cfg.seq_tile_size):
            num_seq_rows = metadata_ref.get_record(p_id, seq_idx).r_size
            for window_pos in range(cfg.window_size):
                token_out = jnp.broadcast_to(
                    out[seq_idx, window_pos : window_pos + 1].astype(out_dtype),
                    stage.shape,
                )
                is_token_row = (stage_rows == seq_row_start + window_pos) & (
                    window_pos < num_seq_rows
                )
                stage = jnp.where(is_token_row, token_out, stage)
            seq_row_start += num_seq_rows
        out_slot_ref[...] = stage


def inner_kernel(
    p_id: jax.Array,
    qkv_slot_ref: jax.Array,
    b_slot_ref: jax.Array,
    g_slot_ref: jax.Array,
    conv_in_ref: jax.Array,
    recurrent_in_ref: jax.Array,
    out_slot_ref: jax.Array,
    conv_out_ref: jax.Array,
    recurrent_out_ref: jax.Array,
    metadata_ref: memory_ref.MetadataRef,
    weights_ref: memory_ref.WeightRefs,
    carry_conv_scratch_ref: jax.Array | None,
    carry_recurrent_scratch_ref: jax.Array | None,
    replay_in_ref: jax.Array | None,
    replay_out_ref: jax.Array | None,
    replay_gate_in_ref: jax.Array | None,
    replay_gate_out_ref: jax.Array | None,
    recurrent_lo_in_ref: jax.Array | None,
    wait_flush_in: Callable[[], None] | None,
    start_seq_state_out: Callable[[int | jax.Array], None] | None,
    *,
    cfg: config.KDAConfig,
) -> None:
    """Compute one tile from its VMEM ring slots and stage its outputs.

    In BATCHED mode, sequences run in a runtime fori_loop and start their
    recurrent state writes mid-tile via start_seq_state_out(idx). A replay tile
    additionally reads its checkpoints' hi planes from recurrent_in_ref and
    waits once for its flushes' lo plane reads via wait_flush_in().
    """
    profile_scope = compute_kda.profile_scope
    r_base = metadata_ref.get_record(p_id, 0).r_base
    delta = r_base & (config.SUBLANE_ALIGN - 1)

    def _store_states(new_conv_state, new_recurrent_state):
        with profile_scope("state_store"):
            conv_out_ref[...] = new_conv_state
            if cfg.split_checkpoint:
                recurrent_out_ref[...] = jnp.stack(
                    compute_kda.split_checkpoint_planes(new_recurrent_state),
                    axis=-4,
                )
            else:
                recurrent_out_ref[...] = new_recurrent_state.astype(
                    recurrent_out_ref.dtype
                )
            if carry_conv_scratch_ref is not None:
                carry_conv_scratch_ref[...] = new_conv_state[:, -1]
            if carry_recurrent_scratch_ref is not None:
                carry_recurrent_scratch_ref[...] = new_recurrent_state[:, -1]

    if cfg.is_replay:
        window_base, _, _, _ = memory_ref.out_window(p_id, metadata_ref, cfg)
        qkv_block_rows = qkv_slot_ref.shape[1]
        g_block_rows = g_slot_ref.shape[1]
        chunk = cfg.compute_chunk_size
        out_dtype = out_slot_ref.dtype
        perm_mat = compute_kda.interleave_perm_matrix(cfg.kq_head_dim)

        def _extract_rows(block_ref, block_rows, offset, r_size):
            if chunk == 1:
                if (
                    block_ref.dtype == jnp.bfloat16
                    and block_rows % BF16_TILE_ROWS != 0
                ):
                    block = block_ref[0].astype(jnp.float32)
                else:
                    block = block_ref[0]
                shift = (block_rows - offset) % block_rows
                return jnp.where(
                    r_size > 0,
                    pltpu.roll(block, shift, 0)[:1].astype(jnp.float32),
                    0.0,
                )
            # Zero out unused/padding rows before dot so 0 * NaN in padding
            # can never contaminate valid extracted tokens.
            row_idx = lax.broadcasted_iota(jnp.int32, (block_rows, 1), 0)
            valid_row = (row_idx >= offset) & (row_idx < offset + r_size)
            block_clean = jnp.where(
                valid_row, block_ref[0], jnp.array(0, dtype=block_ref.dtype)
            )
            t_idx = lax.broadcasted_iota(jnp.int32, (chunk, block_rows), 0)
            r_idx = lax.broadcasted_iota(jnp.int32, (chunk, block_rows), 1)
            sel = jnp.where(
                (t_idx < r_size) & (r_idx == offset + t_idx), 1.0, 0.0
            )
            if block_ref.dtype == jnp.float32:
                return jax.lax.dot(
                    sel,
                    block_clean,
                    precision=jax.lax.Precision.HIGHEST,
                    preferred_element_type=jnp.float32,
                )
            return jax.lax.dot(
                sel.astype(jnp.bfloat16),
                block_clean,
                preferred_element_type=jnp.float32,
            )

        # Loop over sequences in a runtime fori_loop with zero large vreg
        # live-ins and mid-tile flush overlap: sequences [0, half) overlap with
        # the lo-plane read DMA, then _flush_seq_step flushes all flushing
        # sequences and starts their checkpoint write DMAs, then sequences
        # [half, seq_tile_size) overlap with those checkpoint writes.
        def _replay_seq_step(idx, seq_row_start):
            record = metadata_ref.get_record(p_id, idx)
            s_idx = record.s_idx
            r_size = record.r_size
            has_init = metadata_ref.s_idx_has_initial_state[s_idx]
            num_records = jnp.where(
                record.is_first_tile,
                metadata_ref.s_idx_to_replay_len[s_idx],
                0,
            )

            # Note (david): zero hi and lo planes are the f32 zero checkpoint.
            @pl.when(jnp.logical_not(has_init))
            def _zero_checkpoint():
                hi_ref = recurrent_in_ref.at[idx, 0]
                lo_ref = recurrent_lo_in_ref.at[idx, 0]
                hi_ref[...] = jnp.zeros(hi_ref.shape, hi_ref.dtype)
                lo_ref[...] = jnp.zeros(lo_ref.shape, lo_ref.dtype)

            offset = jnp.where(r_size > 0, record.r_base - window_base, 0)
            with profile_scope("load_qkv"):
                qkv_seq = _extract_rows(
                    qkv_slot_ref, qkv_block_rows, offset, r_size
                )[None]
                g_seq = _extract_rows(g_slot_ref, g_block_rows, offset, r_size)
            with profile_scope("conv1d"):
                hbm_conv = conv_in_ref[idx, 0].astype(jnp.float32)
                prev_conv_seq = jnp.where(has_init, hbm_conv, 0.0)[None]
                cw = weights_ref.conv.weight[...].astype(jnp.float32)
                cb = (
                    None
                    if weights_ref.conv.bias is None
                    else 0.5 * weights_ref.conv.bias[...].astype(jnp.float32)
                )
                qkv_out, conv_ckpt = compute_conv1d.causal_conv1d(
                    chunk_tokens=qkv_seq,
                    prev_conv=prev_conv_seq,
                    conv_weight=cw,
                    conv_bias=cb,
                    cfg=cfg,
                )
            with profile_scope("state_store"):
                conv_out_ref[idx] = conv_ckpt[0].astype(conv_out_ref.dtype)
            with profile_scope("silu"):
                qkv_out = compute_kda.silu_from_half(qkv_out)

            q_s, k_s, v_s = vmem_ldst.split_qkv_heads(qkv_out, cfg)
            d_k = cfg.kq_head_dim
            g_s = jnp.stack(
                [
                    g_seq[:, h * d_k : (h + 1) * d_k]
                    for h in range(cfg.num_v_heads)
                ],
                axis=0,
            )
            b_s = jnp.concatenate(
                [b_slot_ref[idx, t] for t in range(chunk)], axis=0
            )[None]
            a_log_2d = jnp.stack(
                [
                    jnp.full((d_k,), weights_ref.kda.a_log[h], jnp.float32)
                    for h in range(cfg.num_v_heads)
                ],
                axis=0,
            )
            exp_a_log_2d = jnp.exp(a_log_2d)
            a_log_s = a_log_2d[:, None, :]
            dt_bias_s = weights_ref.kda.dt_bias[...]
            exp_a_log_s = exp_a_log_2d[:, None, :]

            records_seq_ref = replay_in_ref.at[idx]
            gates_seq_ref = replay_gate_in_ref.at[idx]
            out_seq, new_records, new_gates = compute_kda.replay_kda(
                q_chunked=q_s[0],
                k_chunked=k_s[0],
                v_chunked=v_s[0],
                b_rows=b_s,
                g_chunked=g_s,
                num_tokens=r_size,
                num_records=num_records,
                records_ref=records_seq_ref,
                gates_ref=gates_seq_ref,
                checkpoint_hi_ref=recurrent_in_ref.at[idx, 0],
                a_log=a_log_s,
                dt_bias=dt_bias_s,
                cfg=cfg,
                exp_a_log=exp_a_log_s,
                perm_mat=perm_mat,
            )

            with profile_scope("replay_merge"):
                base = metadata_ref.replay_base(s_idx)
                if cfg.window_size == 1:
                    align = config.SUBLANE_ALIGN
                    win_delta = base & (align - 1)
                    win_base = pl.multiple_of(base - win_delta, align)
                    row8 = lax.broadcasted_iota(jnp.int32, (align, 1), 0)
                    is_new8 = (row8 == win_delta) & (r_size > 0)
                    if replay_out_ref.dtype == jnp.float32:
                        rec_win = replay_in_ref[idx, pl.ds(win_base, align)]
                        replay_out_ref[idx, pl.ds(win_base, align)] = jnp.where(
                            is_new8, new_records, rec_win
                        )
                    else:
                        row_full = lax.broadcasted_iota(
                            jnp.int32, (cfg.replay_window, 1), 0
                        )
                        replay_out_ref[idx] = jnp.where(
                            (row_full == base) & (r_size > 0),
                            new_records.astype(replay_out_ref.dtype),
                            replay_in_ref[idx],
                        )
                    gate_win = replay_gate_in_ref[idx, pl.ds(win_base, align)]
                    replay_gate_out_ref[idx, pl.ds(win_base, align)] = (
                        jnp.where(is_new8, new_gates, gate_win)
                    )
                else:
                    # Single-tile cyclic roll: rolling an 8-row f32 tile by
                    # (base & 7) is ONE hardware vrot.slane per VREG (0 vsel),
                    # and tiling it across replay_window maps every row
                    # r in [base, base + r_size) to new_records[r - base] even
                    # across 8-row boundaries (zero lax.cond barriers).
                    align = config.SUBLANE_ALIGN
                    row_full = lax.broadcasted_iota(
                        jnp.int32, (cfg.replay_window, 1), 0
                    )
                    is_new = (row_full >= base) & (row_full < base + r_size)

                    def _cyclic_shift_rows(arr, target_dtype):
                        tile_rows = (
                            align
                            if (
                                target_dtype == jnp.float32
                                and cfg.replay_window % align == 0
                                and cfg.window_size <= align
                            )
                            else cfg.replay_window
                        )
                        roll_dtype = (
                            jnp.float32
                            if (
                                target_dtype == jnp.bfloat16
                                and tile_rows % BF16_TILE_ROWS != 0
                            )
                            else target_dtype
                        )
                        arr_cast = arr.astype(roll_dtype)
                        pad = tile_rows - cfg.window_size
                        if pad > 0:
                            padded = jnp.concatenate(
                                [
                                    arr_cast,
                                    jnp.zeros(
                                        (pad, arr_cast.shape[1]), roll_dtype
                                    ),
                                ],
                                axis=0,
                            )
                        else:
                            padded = arr_cast
                        shift = (
                            jnp.where(r_size > 0, base & (tile_rows - 1), 0)
                            if tile_rows < cfg.replay_window
                            else jnp.where(r_size > 0, base, 0)
                        )
                        rolled = pltpu.roll(padded, shift, 0).astype(
                            target_dtype
                        )
                        reps = cfg.replay_window // tile_rows
                        return (
                            rolled
                            if reps == 1
                            else jnp.concatenate([rolled] * reps, axis=0)
                        )

                    shifted_rec = _cyclic_shift_rows(
                        new_records, replay_out_ref.dtype
                    )
                    shifted_gate = _cyclic_shift_rows(new_gates, jnp.float32)
                    replay_out_ref[idx] = jnp.where(
                        is_new, shifted_rec, replay_in_ref[idx]
                    )
                    replay_gate_out_ref[idx] = jnp.where(
                        is_new, shifted_gate, replay_gate_in_ref[idx]
                    )

            with profile_scope("store_out"):
                stage = out_slot_ref[...]
                stage_n = stage.shape[0]
                if cfg.window_size == 1:
                    stage_rows = lax.broadcasted_iota(
                        jnp.int32, (stage_n, 1), 0
                    )
                    token_out = jnp.broadcast_to(
                        out_seq[0:1].astype(out_dtype), stage.shape
                    )
                    out_slot_ref[...] = jnp.where(
                        (stage_rows == seq_row_start) & (r_size > 0),
                        token_out,
                        stage,
                    )
                else:
                    stage_rows = lax.broadcasted_iota(
                        jnp.int32, (stage_n, 1), 0
                    )
                    out_tile_rows = (
                        BF16_TILE_ROWS
                        if out_dtype == jnp.bfloat16
                        else config.SUBLANE_ALIGN
                    )
                    if (
                        stage_n % out_tile_rows == 0
                        and cfg.window_size <= out_tile_rows
                    ):
                        pad_t = out_tile_rows - cfg.window_size
                        out_tile = (
                            out_seq.astype(out_dtype)
                            if pad_t == 0
                            else jnp.concatenate(
                                [
                                    out_seq.astype(out_dtype),
                                    jnp.zeros(
                                        (pad_t, stage.shape[1]), out_dtype
                                    ),
                                ],
                                axis=0,
                            )
                        )
                        roll_start = jnp.where(
                            r_size > 0, seq_row_start & (out_tile_rows - 1), 0
                        )
                        sh_tile = pltpu.roll(out_tile, roll_start, 0)
                        reps = stage_n // out_tile_rows
                        shifted = (
                            sh_tile
                            if reps == 1
                            else jnp.concatenate([sh_tile] * reps, axis=0)
                        )
                    else:
                        out_pad = jnp.concatenate(
                            [
                                out_seq.astype(out_dtype),
                                jnp.zeros(
                                    (stage_n - cfg.window_size, stage.shape[1]),
                                    out_dtype,
                                ),
                            ],
                            axis=0,
                        )
                        roll_start = jnp.where(r_size > 0, seq_row_start, 0)
                        shifted = pltpu.roll(out_pad, roll_start, 0)
                    is_seq_row = (stage_rows >= seq_row_start) & (
                        stage_rows < seq_row_start + r_size
                    )
                    out_slot_ref[...] = jnp.where(is_seq_row, shifted, stage)

            return seq_row_start + r_size

        def _flush_seq_step(idx, lo_waited):
            record = metadata_ref.get_record(p_id, idx)
            s_idx = record.s_idx
            needs_lo = memory_ref.reads_state(
                record, metadata_ref, only_flushing=True
            )

            def _wait_lo_once():
                @pl.when(jnp.logical_and(needs_lo, jnp.logical_not(lo_waited)))
                def _do_wait():
                    wait_flush_in()

            @pl.when(metadata_ref.s_idx_to_flush[s_idx] != 0)
            def _flush():
                has_init = metadata_ref.s_idx_has_initial_state[s_idx]
                num_records = jnp.where(
                    record.is_first_tile,
                    metadata_ref.s_idx_to_replay_len[s_idx],
                    0,
                )

                @pl.when(jnp.logical_not(has_init))
                def _zero_checkpoint_flush():
                    hi_ref = recurrent_in_ref.at[idx, 0]
                    lo_ref = recurrent_lo_in_ref.at[idx, 0]
                    hi_ref[...] = jnp.zeros(hi_ref.shape, hi_ref.dtype)
                    lo_ref[...] = jnp.zeros(lo_ref.shape, lo_ref.dtype)

                compute_kda.replay_flush_stream(
                    records_ref=replay_in_ref.at[idx],
                    gates_ref=replay_gate_in_ref.at[idx],
                    num_records=num_records,
                    checkpoint_hi_ref=recurrent_in_ref.at[idx, 0],
                    checkpoint_lo_ref=recurrent_lo_in_ref.at[idx, 0],
                    checkpoint_out_hi_ref=recurrent_out_ref.at[idx, 0, 0],
                    checkpoint_out_lo_ref=recurrent_out_ref.at[idx, 0, 1],
                    wait_checkpoint_lo=_wait_lo_once,
                    cfg=cfg,
                )
                start_seq_state_out(idx)

            return jnp.logical_or(lo_waited, needs_lo)

        flush_pass_pos = cfg.seq_tile_size // 2
        if flush_pass_pos == 0:
            lax.fori_loop(0, cfg.seq_tile_size, _replay_seq_step, delta)
            lax.fori_loop(
                0, cfg.seq_tile_size, _flush_seq_step, jnp.bool_(False)
            )
        else:

            def _replay_half_phase(phase, seq_row_start):
                @pl.when(phase == 1)
                def _mid_tile_flush():
                    lax.fori_loop(
                        0, cfg.seq_tile_size, _flush_seq_step, jnp.bool_(False)
                    )

                start_i = jnp.where(phase == 0, 0, flush_pass_pos)
                end_i = jnp.where(phase == 0, flush_pass_pos, cfg.seq_tile_size)
                return lax.fori_loop(
                    start_i, end_i, _replay_seq_step, seq_row_start
                )

            lax.fori_loop(0, 2, _replay_half_phase, delta)
        return

    if cfg.mode == config.KDAMode.BATCHED:
        window_base, _, _, _ = memory_ref.out_window(p_id, metadata_ref, cfg)
        qkv_block_rows = qkv_slot_ref.shape[1]
        g_block_rows = g_slot_ref.shape[1]
        chunk = cfg.compute_chunk_size
        out_dtype = out_slot_ref.dtype
        prev_kernel = cfg.prev_kernel_size
        use_token_loop = chunk == 1

        def _extract_row(block_ref, block_rows, row_pos, is_real):
            if (
                block_ref.dtype == jnp.bfloat16
                and block_rows % BF16_TILE_ROWS != 0
            ):
                block = block_ref[0].astype(jnp.float32)
            else:
                block = block_ref[0]
            shift = (block_rows - row_pos) % block_rows
            return jnp.where(
                is_real,
                pltpu.roll(block, shift, 0)[:1].astype(jnp.float32),
                0.0,
            )

        def _extract_rows_batched(block_ref, block_rows, offset, r_size):
            # Zero out unused/padding rows before dot so 0 * NaN in padding
            # can never contaminate valid extracted tokens.
            row_idx = lax.broadcasted_iota(jnp.int32, (block_rows, 1), 0)
            valid_row = (row_idx >= offset) & (row_idx < offset + r_size)
            block_clean = jnp.where(
                valid_row, block_ref[0], jnp.array(0, dtype=block_ref.dtype)
            )
            t_idx = lax.broadcasted_iota(jnp.int32, (chunk, block_rows), 0)
            r_idx = lax.broadcasted_iota(jnp.int32, (chunk, block_rows), 1)
            sel = jnp.where(
                (t_idx < r_size) & (r_idx == offset + t_idx), 1.0, 0.0
            )
            if block_ref.dtype == jnp.float32:
                return jax.lax.dot(
                    sel,
                    block_clean,
                    precision=jax.lax.Precision.HIGHEST,
                    preferred_element_type=jnp.float32,
                )
            return jax.lax.dot(
                sel.astype(jnp.bfloat16),
                block_clean,
                preferred_element_type=jnp.float32,
            )

        def _store_out_batched(out_ref_slice, out_seq, seq_row_start, r_size):
            stage = out_ref_slice[...]
            stage_n = stage.shape[0]
            if chunk == 1:
                stage_rows = lax.broadcasted_iota(jnp.int32, stage.shape, 0)
                token_out = jnp.broadcast_to(
                    out_seq[0:1].astype(out_dtype), stage.shape
                )
                out_ref_slice[...] = jnp.where(
                    (stage_rows == seq_row_start) & (r_size > 0),
                    token_out,
                    stage,
                )
            else:
                stage_rows = lax.broadcasted_iota(jnp.int32, (stage_n, 1), 0)
                out_tile_rows = (
                    BF16_TILE_ROWS
                    if out_dtype == jnp.bfloat16
                    else config.SUBLANE_ALIGN
                )
                if stage_n % out_tile_rows == 0 and chunk <= out_tile_rows:
                    pad_t = out_tile_rows - chunk
                    out_tile = (
                        out_seq.astype(out_dtype)
                        if pad_t == 0
                        else jnp.concatenate(
                            [
                                out_seq.astype(out_dtype),
                                jnp.zeros((pad_t, stage.shape[1]), out_dtype),
                            ],
                            axis=0,
                        )
                    )
                    roll_start = jnp.where(
                        r_size > 0, seq_row_start & (out_tile_rows - 1), 0
                    )
                    sh_tile = pltpu.roll(out_tile, roll_start, 0)
                    reps = stage_n // out_tile_rows
                    shifted = (
                        sh_tile
                        if reps == 1
                        else jnp.concatenate([sh_tile] * reps, axis=0)
                    )
                else:
                    out_pad = jnp.concatenate(
                        [
                            out_seq.astype(out_dtype),
                            jnp.zeros(
                                (stage_n - chunk, stage.shape[1]), out_dtype
                            ),
                        ],
                        axis=0,
                    )
                    roll_start = jnp.where(r_size > 0, seq_row_start, 0)
                    shifted = pltpu.roll(out_pad, roll_start, 0)
                is_seq_row = (stage_rows >= seq_row_start) & (
                    stage_rows < seq_row_start + r_size
                )
                out_ref_slice[...] = jnp.where(is_seq_row, shifted, stage)

        def _run_one_token(
            seq_idx,
            tok_idx,
            r_size,
            has_init,
            offset,
            seq_row_start,
            is_first_token,
        ):
            is_real = tok_idx < r_size
            row_pos = jnp.where(is_real, offset + tok_idx, 0)
            with profile_scope("conv1d"):
                if is_first_token:
                    hbm_conv = conv_in_ref[seq_idx, 0].astype(jnp.float32)
                    prev_conv_tok = jnp.where(has_init, hbm_conv, 0.0)
                else:
                    prev_conv_tok = conv_out_ref[seq_idx, tok_idx - 1].astype(
                        jnp.float32
                    )
                qkv_t = _extract_row(
                    qkv_slot_ref, qkv_block_rows, row_pos, is_real
                )
                cw = weights_ref.conv.weight[...].astype(jnp.float32)
                conv_out = cw[prev_kernel : prev_kernel + 1] * qkv_t
                for tap in range(prev_kernel):
                    conv_out = (
                        conv_out
                        + cw[tap : tap + 1] * prev_conv_tok[tap : tap + 1]
                    )
                if weights_ref.conv.bias is not None:
                    conv_out = (
                        conv_out
                        + (
                            0.5 * weights_ref.conv.bias[...].astype(jnp.float32)
                        )[None]
                    )
                new_conv = (
                    qkv_t
                    if prev_kernel == 1
                    else jnp.concatenate([prev_conv_tok[1:], qkv_t], axis=0)
                )
                conv_out_ref[seq_idx, tok_idx] = new_conv.astype(
                    conv_out_ref.dtype
                )
            with profile_scope("silu"):
                qkv_act = compute_kda.silu_from_half(conv_out)
            g_t = _extract_row(g_slot_ref, g_block_rows, row_pos, is_real)
            b_t = b_slot_ref[seq_idx, tok_idx]
            a_log_tok = jnp.stack(
                [
                    jnp.full(
                        (cfg.kq_head_dim,),
                        weights_ref.kda.a_log[h],
                        jnp.float32,
                    )
                    for h in range(cfg.num_v_heads)
                ],
                axis=0,
            )
            dt_bias_tok = weights_ref.kda.dt_bias[...][:, 0, :]
            state_in_ref = (
                recurrent_in_ref.at[seq_idx, 0]
                if is_first_token
                else recurrent_out_ref.at[seq_idx, tok_idx - 1]
            )

            def _write_out_tok(out_t):
                with profile_scope("store_out"):
                    stage = out_slot_ref[...]
                    stage_rows = lax.broadcasted_iota(
                        jnp.int32, (stage.shape[0], 1), 0
                    )
                    token_out = jnp.broadcast_to(
                        out_t.astype(out_dtype), stage.shape
                    )
                    out_slot_ref[...] = jnp.where(
                        (stage_rows == seq_row_start + tok_idx) & is_real,
                        token_out,
                        stage,
                    )

            compute_kda.recurrent_kda_single_token(
                is_real=is_real,
                qkv_act=qkv_act,
                g_row=g_t,
                b_row=b_t,
                state_in_ref=state_in_ref,
                state_out_ref=recurrent_out_ref.at[seq_idx, tok_idx],
                has_initial_state=has_init if is_first_token else None,
                a_log=a_log_tok,
                dt_bias=dt_bias_tok,
                cfg=cfg,
                on_out=_write_out_tok,
            )

        # Loop over sequences (and tokens when state dtype == compute) in
        # runtime fori_loops with zero vreg live-ins so register spills stay
        # near zero and VMEM temporaries are O(1) token / O(1) sequence.
        def _batched_seq_step(seq_idx, seq_row_start):
            record = metadata_ref.get_record(p_id, seq_idx)
            r_size = record.r_size
            has_init = metadata_ref.s_idx_has_initial_state[record.s_idx]
            offset = jnp.where(r_size > 0, record.r_base - window_base, 0)
            if use_token_loop:
                _run_one_token(
                    seq_idx, 0, r_size, has_init, offset, seq_row_start, True
                )
                if chunk > 1:
                    lax.fori_loop(
                        1,
                        chunk,
                        lambda t, _: _run_one_token(
                            seq_idx,
                            t,
                            r_size,
                            has_init,
                            offset,
                            seq_row_start,
                            False,
                        ),
                        None,
                    )
            else:
                cw = weights_ref.conv.weight[...].astype(jnp.float32)
                cb = (
                    None
                    if weights_ref.conv.bias is None
                    else 0.5 * weights_ref.conv.bias[...].astype(jnp.float32)
                )
                hbm_conv = conv_in_ref[seq_idx, 0].astype(jnp.float32)
                prev_conv_seq = jnp.where(has_init, hbm_conv, 0.0)[None]
                qkv_seq = _extract_rows_batched(
                    qkv_slot_ref, qkv_block_rows, offset, r_size
                )[None]
                g_seq = _extract_rows_batched(
                    g_slot_ref, g_block_rows, offset, r_size
                )
                with profile_scope("conv1d"):
                    qkv_out, conv_ckpt = compute_conv1d.causal_conv1d(
                        chunk_tokens=qkv_seq,
                        prev_conv=prev_conv_seq,
                        conv_weight=cw,
                        conv_bias=cb,
                        cfg=cfg,
                    )
                with profile_scope("state_store"):
                    conv_out_ref[seq_idx] = conv_ckpt[0].astype(
                        conv_out_ref.dtype
                    )
                with profile_scope("silu"):
                    qkv_out = compute_kda.silu_from_half(qkv_out[0])
                b_rows = jnp.concatenate(
                    [b_slot_ref[seq_idx, t] for t in range(chunk)], axis=0
                )
                a_log_2d = jnp.stack(
                    [
                        jnp.full(
                            (cfg.kq_head_dim,),
                            weights_ref.kda.a_log[h],
                            jnp.float32,
                        )
                        for h in range(cfg.num_v_heads)
                    ],
                    axis=0,
                )
                exp_a_log_2d = jnp.exp(a_log_2d)
                a_log_seq = a_log_2d[:, None, :]
                dt_bias_seq = weights_ref.kda.dt_bias[...]
                exp_a_log_seq = exp_a_log_2d[:, None, :]

                def _write_out_seq(out_seq):
                    with profile_scope("store_out"):
                        _store_out_batched(
                            out_slot_ref, out_seq, seq_row_start, r_size
                        )

                compute_kda.recurrent_kda_single_seq(
                    real_size=r_size,
                    qkv_out=qkv_out,
                    g_in=g_seq,
                    b_rows=b_rows,
                    recurrent_in_seq_ref=recurrent_in_ref.at[seq_idx, 0],
                    recurrent_out_seq_ref=recurrent_out_ref.at[seq_idx],
                    has_initial_state=has_init,
                    a_log=a_log_seq,
                    dt_bias=dt_bias_seq,
                    exp_a_log=exp_a_log_seq,
                    cfg=cfg,
                    on_out=_write_out_seq,
                )
            start_seq_state_out(seq_idx)
            return seq_row_start + r_size

        lax.fori_loop(0, cfg.seq_tile_size, _batched_seq_step, delta)
        return

    assert cfg.mode == config.KDAMode.PER_SEQ
    with profile_scope("load_states"):
        _, prev_conv, prev_recurrent = vmem_ldst.load_and_select_states(
            metadata_ref=metadata_ref,
            p_id=p_id,
            conv_state_slot_ref=conv_in_ref,
            recurrent_slot_ref=recurrent_in_ref,
            recurrent_lo_slot_ref=recurrent_lo_in_ref,
            carry_conv_scratch_ref=carry_conv_scratch_ref,
            carry_recurrent_scratch_ref=carry_recurrent_scratch_ref,
            cfg=cfg,
            load_recurrent=(cfg.num_compute_chunks == 1),
        )
    conv_weight = weights_ref.conv.weight[...].astype(jnp.float32)
    if weights_ref.conv.bias is None:
        conv_bias = None
    else:
        conv_bias = 0.5 * weights_ref.conv.bias[...].astype(jnp.float32)
    a_log = jnp.stack(
        [
            jnp.full(
                (1, cfg.kq_head_dim), weights_ref.kda.a_log[h], jnp.float32
            )
            for h in range(cfg.num_v_heads)
        ],
        axis=0,
    )
    dt_bias = weights_ref.kda.dt_bias[...]
    halo_rows = compute_conv1d.HALO_ROWS
    compute_chunk = cfg.compute_chunk_size
    seq_record = metadata_ref.get_record(p_id, 0)
    used_rows = delta + seq_record.r_size
    tap_select = compute_conv1d.tap_select_matrix(
        compute_chunk, cfg.kernel_size
    )

    @pl.when(used_rows % halo_rows != 0)
    def _zero_tail():
        tail_start = pl.multiple_of(
            used_rows - used_rows % halo_rows, halo_rows
        )
        tail_ref = qkv_slot_ref.at[0, pl.ds(tail_start, halo_rows)]
        tail_rows = tail_start + lax.broadcasted_iota(
            jnp.int32, (halo_rows, cfg.dim_size), 0
        )
        tail_ref[...] = jnp.where(tail_rows < used_rows, tail_ref[...], 0)

    def _chunk_front(chunk_idx, halo, cw, cb):
        qkv_view = chunk_qkv_view(qkv_slot_ref, chunk_idx, cfg)
        row_lo = jnp.where(chunk_idx == 0, delta, 0)
        row_hi = jnp.clip(
            used_rows - chunk_idx * compute_chunk, 0, compute_chunk
        )
        with profile_scope("conv1d"):
            qkv_out = compute_conv1d.causal_conv1d_static(
                qkv_view_ref=qkv_view,
                halo=halo,
                conv_weight=cw,
                conv_bias=cb,
                cfg=cfg,
                tap_select=tap_select,
            )
        next_halo = qkv_view[0, compute_chunk - halo_rows : compute_chunk, :]
        with profile_scope("silu"):
            qkv_out = compute_kda.silu_from_half(qkv_out)
        return row_lo, row_hi, qkv_out, next_halo

    def _load_act(chunk_idx, qkv_out):
        # Note (david): the gate block shares the qkv block's grid, so its chunk
        # rows are the same slice, and its pad rows are masked like qkv's.
        g_chunk = chunk_qkv_view(g_slot_ref, chunk_idx, cfg)[...]
        if cfg.num_compute_chunks == 1:
            b_chunk_ref = b_slot_ref
        else:
            # Note (david): the compact b token axis is untiled, so a traced
            # chunk offset needs no alignment hint.
            chunk_rows = pl.ds(chunk_idx * compute_chunk, compute_chunk)
            b_chunk_ref = b_slot_ref.at[:, chunk_rows]
        return vmem_ldst.load_activation_as_chunked(
            qkv_vreg=qkv_out, g_vreg=g_chunk, b_vmem_ref=b_chunk_ref, cfg=cfg
        )

    def _run_chunk(chunk_idx, halo, recurrent_state, cw, cb, al, db, exp_al):
        row_lo, row_hi, qkv_out, next_halo = _chunk_front(
            chunk_idx, halo, cw, cb
        )
        with profile_scope("load_act"):
            q, k, v, b, g = _load_act(chunk_idx, qkv_out)
        out, recurrent_ckpt = compute_kda.chunked_kda(
            row_lo=row_lo,
            row_hi=row_hi,
            q_chunked=q,
            k_chunked=k,
            v_chunked=v,
            b_chunked=b,
            g_chunked=g,
            state_prev=recurrent_state,
            a_log=al,
            dt_bias=db,
            cfg=cfg,
            exp_a_log=exp_al,
        )
        with profile_scope("store_out"):
            store_out_rows(
                out_slot_ref, out, chunk_idx, delta, metadata_ref, p_id, cfg
            )
        with profile_scope("conv_state"):
            conv_ckpt = compute_conv1d.conv_state_on_grid(
                chunk_qkv_view(qkv_slot_ref, chunk_idx, cfg), halo, row_hi, cfg
            )[None, None]
        return conv_ckpt, next_halo, recurrent_ckpt

    if cfg.num_compute_chunks == 1:
        with profile_scope("halo"):
            initial_halo = compute_conv1d.make_halo(
                prev_conv[0],
                delta,
                qkv_slot_ref.at[0, pl.ds(0, halo_rows)],
                cfg,
            )
        exp_a_log = jnp.exp(a_log.astype(jnp.float32))
        conv_ckpt, _, recurrent_ckpt = _run_chunk(
            0,
            initial_halo,
            prev_recurrent,
            conv_weight,
            conv_bias,
            a_log,
            dt_bias,
            exp_a_log,
        )
        _store_states(conv_ckpt, recurrent_ckpt)
        return

    num_active_chunks = pl.cdiv(used_rows, compute_chunk)

    def _full_tile():
        last_chunk_idx = cfg.num_compute_chunks - 1

        def _static_conv_state():
            last_halo = chunk_qkv_view(qkv_slot_ref, last_chunk_idx, cfg)[
                0, compute_chunk - halo_rows : compute_chunk, :
            ]
            return last_halo[halo_rows - cfg.prev_kernel_size :].astype(
                jnp.float32
            )

        def _ragged_conv_state():
            last_row_hi = jnp.clip(
                used_rows - last_chunk_idx * compute_chunk, 0, compute_chunk
            )
            prev_halo = chunk_qkv_view(qkv_slot_ref, last_chunk_idx - 1, cfg)[
                0, compute_chunk - halo_rows : compute_chunk, :
            ]
            return compute_conv1d.conv_state_on_grid(
                chunk_qkv_view(qkv_slot_ref, last_chunk_idx, cfg),
                prev_halo,
                last_row_hi,
                cfg,
            )

        with profile_scope("halo"):
            initial_halo = compute_conv1d.make_halo(
                prev_conv[0],
                delta,
                qkv_slot_ref.at[0, pl.ds(0, halo_rows)],
                cfg,
            )
        exp_a_log = jnp.exp(a_log.astype(jnp.float32))

        def _chunk_halo(chunk_idx: int) -> jax.Array:
            if chunk_idx == 0:
                return initial_halo
            return chunk_qkv_view(qkv_slot_ref, chunk_idx - 1, cfg)[
                0, compute_chunk - halo_rows : compute_chunk, :
            ]

        def _make_chunk(chunk_idx: int) -> compute_kda.ChunkKDA:
            row_lo, row_hi, qkv_out, _ = _chunk_front(
                chunk_idx, _chunk_halo(chunk_idx), conv_weight, conv_bias
            )
            with profile_scope("load_act"):
                q, k, v, b, g = _load_act(chunk_idx, qkv_out)
            q, k, v, g, beta = compute_kda.prepare_chunk(
                row_lo,
                row_hi,
                q,
                k,
                v,
                b,
                g,
                a_log,
                dt_bias,
                cfg,
                exp_a_log=exp_a_log,
                mask_lo=(chunk_idx == 0),
                mask_hi=(chunk_idx == last_chunk_idx),
            )
            return compute_kda.ChunkKDA(q[0], k[0], v[0], g[0], beta[0], cfg)

        def _on_chunk_out(chunk_idx: int, chunk_out: jax.Array) -> None:
            with profile_scope("store_out"):
                store_out_rows(
                    out_slot_ref,
                    compute_kda.pack_out(chunk_out, cfg)[None],
                    chunk_idx,
                    delta,
                    metadata_ref,
                    p_id,
                    cfg,
                )

        def _load_state_full(local_h: int, n_h: int) -> jax.Array:
            return vmem_ldst.load_recurrent_state_slice(
                metadata_ref=metadata_ref,
                p_id=p_id,
                recurrent_slot_ref=recurrent_in_ref,
                carry_recurrent_scratch_ref=carry_recurrent_scratch_ref,
                head_start=local_h,
                num_heads=n_h,
                cfg=cfg,
            )

        def _store_final_state_full(
            local_h: int, state_slice: jax.Array
        ) -> None:
            h_ds = pl.ds(local_h, state_slice.shape[0])
            with profile_scope("state_store"):
                if cfg.split_checkpoint:
                    hi_p, lo_p = compute_kda.split_checkpoint_planes(
                        state_slice
                    )
                    recurrent_out_ref[0, 0, 0, h_ds] = hi_p
                    recurrent_out_ref[0, 0, 1, h_ds] = lo_p
                else:
                    recurrent_out_ref[0, 0, h_ds] = state_slice.astype(
                        recurrent_out_ref.dtype
                    )
                if carry_recurrent_scratch_ref is not None:
                    carry_recurrent_scratch_ref[0, h_ds] = state_slice

        compute_kda.run_pipelined(
            [
                functools.partial(_make_chunk, c)
                for c in range(cfg.num_compute_chunks)
            ],
            _load_state_full,
            on_chunk_out=_on_chunk_out,
            on_final_state=_store_final_state_full,
        )

        with profile_scope("conv_state"):
            conv_ckpt = lax.cond(
                used_rows == cfg.chunk_size,
                _static_conv_state,
                _ragged_conv_state,
            )
        with profile_scope("state_store"):
            conv_out_ref[...] = conv_ckpt[None, None].astype(conv_out_ref.dtype)
            if carry_conv_scratch_ref is not None:
                carry_conv_scratch_ref[...] = conv_ckpt[None]

    def _tail_tile():
        with profile_scope("load_states"):
            tail_prev_recurrent = vmem_ldst.load_recurrent_state_slice(
                metadata_ref=metadata_ref,
                p_id=p_id,
                recurrent_slot_ref=recurrent_in_ref,
                carry_recurrent_scratch_ref=carry_recurrent_scratch_ref,
                head_start=0,
                num_heads=cfg.num_v_heads,
                cfg=cfg,
            )[None]

        with profile_scope("halo"):
            tail_initial_halo = compute_conv1d.make_halo(
                prev_conv[0],
                delta,
                qkv_slot_ref.at[0, pl.ds(0, halo_rows)],
                cfg,
            )
        exp_al = jnp.exp(a_log.astype(cfg.dtypes.compute))

        def _chunk_step(chunk_idx, carry):
            # Note (david): each chunk rebuilds the conv state from its block
            # rows and halo, so the carried one is only read after the loop.
            halo, _, recurrent_state = carry
            conv_ckpt, next_halo, recurrent_ckpt = _run_chunk(
                chunk_idx,
                halo,
                recurrent_state,
                conv_weight,
                conv_bias,
                a_log,
                dt_bias,
                exp_al,
            )
            return next_halo, conv_ckpt[:, -1], recurrent_ckpt[:, -1]

        _, conv_state, recurrent_state = lax.fori_loop(
            0,
            num_active_chunks,
            _chunk_step,
            (tail_initial_halo, prev_conv, tail_prev_recurrent),
        )
        _store_states(conv_state[:, None], recurrent_state[:, None])

    # Note (david): a full tile unrolls its chunks so run_pipelined can
    # interleave them on the MXU; a tail tile loops over its active chunks only.
    lax.cond(
        num_active_chunks == cfg.num_compute_chunks, _full_tile, _tail_tile
    )


def outer_kernel(
    metadata_ref: memory_ref.DecodeSeqRefs | memory_ref.PerSeqRefs,
    qkv_ref: jax.Array,
    b_ref: jax.Array,
    g_ref: jax.Array,
    conv_state_ref: jax.Array,
    recurrent_state_ref: jax.Array,
    aliased_out_ref: jax.Array | None,
    weights_ref: memory_ref.WeightRefs,
    replay_state_ref: jax.Array | None,
    replay_gates_ref: jax.Array | None,
    out_ref: jax.Array,
    conv_state_out_ref: jax.Array,
    recurrent_state_out_ref: jax.Array,
    *extra_state_out_refs: jax.Array,
    # Note (david): pallas_call passes the scratch shapes by keyword, so these
    # names are the keys of cfg.get_scratch_shape_dict.
    qkv_buf: jax.Array,
    b_buf: jax.Array,
    g_buf: jax.Array,
    conv_in_buf: jax.Array,
    rec_in_buf: jax.Array,
    rec_lo_in_buf: jax.Array | None,
    conv_out_buf: jax.Array,
    rec_out_buf: jax.Array,
    replay_in_buf: jax.Array | None,
    replay_out_buf: jax.Array | None,
    replay_gate_in_buf: jax.Array | None,
    replay_gate_out_buf: jax.Array | None,
    out_buf: jax.Array,
    carry_conv_scratch_ref: jax.Array | None,
    carry_recurrent_scratch_ref: jax.Array | None,
    conv_weight_buf: jax.Array,
    weight_sems: jax.Array,
    per_seq_records_buf: jax.Array | None,
    per_seq_num_tiles_buf: jax.Array | None,
    sems: jax.Array,
    cfg: config.KDAConfig,
) -> None:
    """Double-buffered tile pipeline over inner_kernel.

    Tile t uses ring slot t % 2. The inputs of tile t + 1 are prefetched before
    tile t computes and the outputs of tile t - 1 are waited only after tile
    t's outputs start, so both overlap tile t's compute. State inputs and
    outputs use separate rings, so no slot is read by one DMA while another
    writes it. A replay tile's flushes wait for their checkpoints' lo plane
    reads and start their checkpoint writes inside its compute.
    """
    if isinstance(metadata_ref, memory_ref.DecodeSeqRefs):
        metadata_ref = memory_ref.DecodeMetadataRef(metadata_ref, cfg)
    elif isinstance(metadata_ref, memory_ref.PerSeqRefs):
        metadata_ref = memory_ref.build_per_seq_metadata(
            metadata_ref, per_seq_records_buf, per_seq_num_tiles_buf, cfg
        )
    # Note (david): the tile loop indexes its VMEM rings as t % 2 and 1 - slot.
    assert cfg.num_buffers == config.NUM_BUFFERS, cfg.num_buffers
    # Note (david): aliased_out_ref aliases out_ref and the state outputs alias
    # their inputs (the replay records and gates, when present, follow the
    # recurrent one); the DMAs go through the other ref of each pair.
    del aliased_out_ref, conv_state_out_ref, recurrent_state_out_ref
    del extra_state_out_refs

    # Keep conv_weight in HBM as [kernel_size, 1, dim_size] and flatten into
    # conv_weight_buf via one row DMA per tap in the prologue.
    weight_copies = [
        pltpu.make_async_copy(
            weights_ref.conv.weight.at[tap],
            conv_weight_buf.at[pl.ds(tap, 1)],
            weight_sems.at[tap],
        )
        for tap in range(cfg.kernel_size)
    ]
    weights_ref = dataclasses.replace(
        weights_ref,
        conv=dataclasses.replace(weights_ref.conv, weight=conv_weight_buf),
    )

    align = config.SUBLANE_ALIGN
    stage_tile = config.STAGE_TILE_ROWS
    # Note (david): the head blend picks one SUBLANE_ALIGN half of a stage tile.
    assert stage_tile == 2 * align, (stage_tile, align)
    num_tiles = metadata_ref.num_tiles[...]
    first_window_base, _, _, _ = memory_ref.out_window(0, metadata_ref, cfg)
    profile_scope = compute_kda.profile_scope

    def _start_in(p_id, slot):
        with profile_scope("start_in"):
            tile_args = (p_id, metadata_ref, cfg)
            memory_ref.start_qkv_in(
                qkv_ref,
                qkv_buf.at[slot],
                sems.at[config.STREAM_QKV, slot],
                *tile_args,
            )
            memory_ref.start_compact_in(
                b_ref,
                b_buf.at[slot],
                sems.at[config.STREAM_B, slot],
                *tile_args,
            )
            # Note (david): the gate stream is token-major like qkv, so it takes
            # the same widened DMA.
            memory_ref.start_qkv_in(
                g_ref,
                g_buf.at[slot],
                sems.at[config.STREAM_G, slot],
                *tile_args,
            )
            memory_ref.start_conv_in(
                conv_state_ref,
                conv_in_buf.at[slot],
                sems.at[config.STREAM_CONV_IN, slot],
                *tile_args,
            )
            if cfg.is_replay:
                # Note (david): a replay checkpoint has a single slot, so it
                # ignores the read offset. Only the flushes read the lo plane,
                # mid tile, so it queues behind the inputs the tile waits for
                # at its start.
                memory_ref.start_state_in(
                    recurrent_state_ref,
                    rec_in_buf.at[slot],
                    sems.at[config.STREAM_REC_IN, slot],
                    *tile_args,
                    apply_read_offset=False,
                    plane=0,
                )
                memory_ref.start_replay_in(
                    replay_state_ref,
                    replay_in_buf.at[slot],
                    sems.at[config.STREAM_REPLAY_IN, slot],
                    *tile_args,
                )
                memory_ref.start_replay_in(
                    replay_gates_ref,
                    replay_gate_in_buf.at[slot],
                    sems.at[config.STREAM_REPLAY_GATE_IN, slot],
                    *tile_args,
                )
                memory_ref.start_state_in(
                    recurrent_state_ref,
                    rec_lo_in_buf.at[slot],
                    sems.at[config.STREAM_REC_LO_IN, slot],
                    *tile_args,
                    apply_read_offset=False,
                    only_flushing=True,
                    plane=1,
                )
            else:
                memory_ref.start_state_in(
                    recurrent_state_ref,
                    rec_in_buf.at[slot],
                    sems.at[config.STREAM_REC_IN, slot],
                    *tile_args,
                )

    def _wait_in(p_id, slot):
        with profile_scope("wait_in"):
            tile_args = (p_id, metadata_ref, cfg)
            memory_ref.wait_qkv_in(
                qkv_ref,
                qkv_buf.at[slot],
                sems.at[config.STREAM_QKV, slot],
                *tile_args,
            )
            memory_ref.wait_compact_in(
                b_buf.at[slot], sems.at[config.STREAM_B, slot], *tile_args
            )
            memory_ref.wait_qkv_in(
                g_ref,
                g_buf.at[slot],
                sems.at[config.STREAM_G, slot],
                *tile_args,
            )
            memory_ref.wait_conv_in(
                conv_state_ref,
                conv_in_buf.at[slot],
                sems.at[config.STREAM_CONV_IN, slot],
                *tile_args,
            )
            memory_ref.wait_state_in(
                rec_in_buf.at[slot],
                sems.at[config.STREAM_REC_IN, slot],
                *tile_args,
            )
            if cfg.is_replay:
                memory_ref.wait_replay_in(
                    replay_state_ref,
                    replay_in_buf.at[slot],
                    sems.at[config.STREAM_REPLAY_IN, slot],
                    *tile_args,
                )
                memory_ref.wait_replay_in(
                    replay_gates_ref,
                    replay_gate_in_buf.at[slot],
                    sems.at[config.STREAM_REPLAY_GATE_IN, slot],
                    *tile_args,
                )

    def _start_out(p_id, slot):
        with profile_scope("start_out"):
            tile_args = (p_id, metadata_ref, cfg)
            memory_ref.start_out(
                out_ref,
                out_buf.at[slot],
                sems.at[config.STREAM_OUT, slot],
                *tile_args,
            )
            memory_ref.start_conv_out(
                conv_state_ref,
                conv_out_buf.at[slot],
                sems.at[config.STREAM_CONV_OUT, slot],
                *tile_args,
            )
            # Note (david): BATCHED tiles (conventional and replay) start each
            # sequence's recurrent state write mid-tile inside inner_kernel.
            if cfg.is_replay:
                memory_ref.start_replay_out(
                    replay_state_ref,
                    replay_out_buf.at[slot],
                    sems.at[config.STREAM_REPLAY_OUT, slot],
                    *tile_args,
                )
                memory_ref.start_replay_out(
                    replay_gates_ref,
                    replay_gate_out_buf.at[slot],
                    sems.at[config.STREAM_REPLAY_GATE_OUT, slot],
                    *tile_args,
                )
            elif cfg.mode == config.KDAMode.PER_SEQ:
                memory_ref.start_state_out(
                    recurrent_state_ref,
                    rec_out_buf.at[slot],
                    sems.at[config.STREAM_REC_OUT, slot],
                    *tile_args,
                )

    def _wait_out(p_id, slot):
        with profile_scope("wait_out"):
            tile_args = (p_id, metadata_ref, cfg)
            memory_ref.wait_out(
                out_ref,
                out_buf.at[slot],
                sems.at[config.STREAM_OUT, slot],
                *tile_args,
            )
            memory_ref.wait_conv_out(
                conv_state_ref,
                conv_out_buf.at[slot],
                sems.at[config.STREAM_CONV_OUT, slot],
                *tile_args,
            )
            if cfg.is_replay:
                memory_ref.wait_ckpt_out(
                    rec_out_buf.at[slot],
                    sems.at[config.STREAM_REC_OUT, slot],
                    *tile_args,
                )
                memory_ref.wait_replay_out(
                    replay_state_ref,
                    replay_out_buf.at[slot],
                    sems.at[config.STREAM_REPLAY_OUT, slot],
                    *tile_args,
                )
                memory_ref.wait_replay_out(
                    replay_gates_ref,
                    replay_gate_out_buf.at[slot],
                    sems.at[config.STREAM_REPLAY_GATE_OUT, slot],
                    *tile_args,
                )
            else:
                memory_ref.wait_state_out(
                    rec_out_buf.at[slot],
                    sems.at[config.STREAM_REC_OUT, slot],
                    *tile_args,
                )

    @pl.when(num_tiles > 0)
    def _prologue():
        # Note (david): scratch VMEM starts uninitialized, and the block-grid
        # conv's one-hot dot reads whole chunks of the qkv block, including
        # rows a ragged tile's DMA never writes; 0 * NaN = NaN, so the ring is
        # zeroed once before the first DMA.
        qkv_buf[...] = jnp.zeros(qkv_buf.shape, qkv_buf.dtype)
        if cfg.mode == config.KDAMode.BATCHED and cfg.compute_chunk_size > 1:
            # MXU one-hot row extraction multiplies every row of g_buf by 0/1,
            # so g_buf is zeroed once to prevent 0 * NaN on unwritten tail rows.
            g_buf[...] = jnp.zeros(g_buf.shape, g_buf.dtype)
        for copy in weight_copies:
            copy.start()
        # Note (david): tile 0's aligned output window starts below its first
        # row, on rows the BATCHED call already wrote (or on row 0 with delta
        # 0, where nothing is read). Seeding the other slot's head with them
        # lets the ordinary cross-tile blend restore them.
        seed_copy = pltpu.make_async_copy(
            out_ref.at[pl.ds(first_window_base, align)],
            out_buf.at[1, pl.ds(0, align)],
            sems.at[config.STREAM_OUT, 1],
        )
        first_delta = metadata_ref.get_record(0, 0).r_base & (align - 1)

        @pl.when(first_delta > 0)
        def _seed():
            seed_copy.start()
            seed_copy.wait()

        _start_in(0, 0)
        for copy in weight_copies:
            copy.wait()
        # Fold silu's 0.5 factor into conv_weight once per kernel call.
        conv_weight_buf[...] = 0.5 * conv_weight_buf[...]

    def _tile(tile_idx, prev_window_base):
        slot = lax.rem(tile_idx, config.NUM_BUFFERS)
        other_slot = 1 - slot

        @pl.when(tile_idx + 1 < num_tiles)
        def _prefetch_next():
            _start_in(tile_idx + 1, other_slot)

        def _wait_flush_in():
            memory_ref.wait_state_in(
                rec_lo_in_buf.at[slot],
                sems.at[config.STREAM_REC_LO_IN, slot],
                tile_idx,
                metadata_ref,
                cfg,
                only_flushing=True,
            )

        def _start_seq_state_out(idx):
            if cfg.is_replay:
                memory_ref.start_flushed_ckpt_out(
                    recurrent_state_ref,
                    rec_out_buf.at[slot],
                    sems.at[config.STREAM_REC_OUT, slot],
                    tile_idx,
                    idx,
                    metadata_ref,
                )
            else:
                memory_ref.start_state_out_seq(
                    recurrent_state_ref,
                    rec_out_buf.at[slot],
                    sems.at[config.STREAM_REC_OUT, slot],
                    tile_idx,
                    idx,
                    metadata_ref,
                    cfg,
                )

        _wait_in(tile_idx, slot)
        inner_kernel(
            tile_idx,
            qkv_buf.at[slot],
            b_buf.at[slot],
            g_buf.at[slot],
            conv_in_buf.at[slot],
            rec_in_buf.at[slot],
            out_buf.at[slot],
            conv_out_buf.at[slot],
            rec_out_buf.at[slot],
            metadata_ref,
            weights_ref,
            carry_conv_scratch_ref,
            carry_recurrent_scratch_ref,
            None if replay_in_buf is None else replay_in_buf.at[slot],
            None if replay_out_buf is None else replay_out_buf.at[slot],
            None if replay_gate_in_buf is None else replay_gate_in_buf.at[slot],
            None
            if replay_gate_out_buf is None
            else replay_gate_out_buf.at[slot],
            None if rec_lo_in_buf is None else rec_lo_in_buf.at[slot],
            _wait_flush_in if cfg.is_replay else None,
            _start_seq_state_out
            if cfg.mode == config.KDAMode.BATCHED
            else None,
            cfg=cfg,
        )
        window_base, _, delta, used_rows = memory_ref.out_window(
            tile_idx, metadata_ref, cfg
        )

        with profile_scope("out_fixup"):
            # Note (david): rows past the tile's last real one hold stale stage
            # data (a chunk the tail path skipped, or the rotate's zero pad).
            # Only the stage tile holding used_rows can still fall inside the
            # DMA window; the next tile's window overwrites it, and the last
            # tile's lands in the padded tail, which the zero fill below
            # expects zero.
            stage_ref = out_buf.at[slot]
            tail_slab_start = pl.multiple_of(
                used_rows - (used_rows & (stage_tile - 1)), stage_tile
            )
            tail_slab_rows = tail_slab_start + lax.broadcasted_iota(
                jnp.int32, (stage_tile, cfg.v_dim_size), 0
            )
            stage_ref[pl.ds(tail_slab_start, stage_tile)] = jnp.where(
                tail_slab_rows < used_rows,
                stage_ref[pl.ds(tail_slab_start, stage_tile)],
                0,
            )

            # Note (david): the window's head rows belong to the previous tile,
            # whose stage is still resident since only its outbound DMA reads
            # it. Both windows sit on the SUBLANE_ALIGN grid, so the previous
            # stage holds them from row prev_stage_row, a multiple of 8 that
            # may sit mid stage tile, and the previous window always covers
            # row window_base + delta - 1. Both stage tiles are read whole and
            # the previous one's half is picked in f32, where 8 rows are one
            # whole (8, 128) tile.
            @pl.when(delta > 0)
            def _blend_head_rows():
                prev_stage_row = window_base - prev_window_base
                prev_slab_start = pl.multiple_of(
                    prev_stage_row - (prev_stage_row & (stage_tile - 1)),
                    stage_tile,
                )
                prev_slab = out_buf.at[other_slot][
                    pl.ds(prev_slab_start, stage_tile)
                ].astype(jnp.float32)
                own_slab = stage_ref[pl.ds(0, stage_tile)].astype(jnp.float32)
                head_rows = lax.broadcasted_iota(
                    jnp.int32, (align, cfg.v_dim_size), 0
                )
                prev_head = jnp.where(
                    head_rows + (prev_stage_row - prev_slab_start) < align,
                    prev_slab[:align],
                    prev_slab[align:],
                )
                own_head = jnp.where(
                    head_rows < delta, prev_head, own_slab[:align]
                )
                stage_ref[pl.ds(0, stage_tile)] = jnp.concatenate(
                    [own_head, own_slab[align:]]
                ).astype(stage_ref.dtype)

        _start_out(tile_idx, slot)

        # Note (david): tile t + 1 reuses other_slot, so tile t - 1's outputs
        # must leave it first; waiting after this tile's own start keeps two
        # output DMAs in flight.
        @pl.when(tile_idx >= 1)
        def _retire_prev():
            _wait_out(tile_idx - 1, other_slot)

        return window_base

    lax.fori_loop(0, num_tiles, _tile, first_window_base)

    @pl.when(num_tiles > 0)
    def _epilogue():
        last_tile = num_tiles - 1
        _wait_out(last_tile, lax.rem(last_tile, config.NUM_BUFFERS))

    if cfg.mode == config.KDAMode.PER_SEQ and cfg.zero_initialize_out:
        # Note (david): no tile owns the output rows past the last real token.
        # Zeroing them here costs one DMA per stage of padded rows, where an
        # aliased zeros_like output would broadcast the whole output (about
        # 50 us at T = 8192) even without padding. The BATCHED call ran first
        # and only wrote rows below pad_start. The last tile's DMA already
        # zeroed up to the next SUBLANE_ALIGN row, so the fill starts on the
        # grid the token-major output requires.
        pad_start = metadata_ref.refs.query_start_loc[
            metadata_ref.refs.distribution[2]
        ]
        fill_start = pl.multiple_of(pl.cdiv(pad_start, align) * align, align)
        rows_per_fill = cfg.out_window_rows - align
        fill_end = pl.cdiv(cfg.batch_size, align) * align

        @pl.when(fill_start < fill_end)
        def _zero_padded_rows():
            zero_stage_ref = out_buf.at[0]
            zero_stage_ref[...] = jnp.zeros(
                zero_stage_ref.shape, zero_stage_ref.dtype
            )

            def _zero_fill_step(fill_idx, carry):
                fill_base = fill_start + fill_idx * rows_per_fill
                fill_rows = pl.multiple_of(
                    jnp.minimum(rows_per_fill, fill_end - fill_base), align
                )
                zero_copy = pltpu.make_async_copy(
                    zero_stage_ref.at[pl.ds(0, fill_rows)],
                    out_ref.at[pl.ds(fill_base, fill_rows)],
                    sems.at[config.STREAM_OUT, 0],
                )
                zero_copy.start()
                zero_copy.wait()
                return carry

            lax.fori_loop(
                0,
                pl.cdiv(fill_end - fill_start, rows_per_fill),
                _zero_fill_step,
                None,
            )


STATIC_ARGNAMES = (
    "n_kq",
    "n_v",
    "d_k",
    "d_v",
    "kernel_size",
    "num_spec_tokens",
    "decode_tile_size",
    "mixed_tile_size",
    "compute_chunk_size",
    "zero_initialize_out",
    "compute_precision",
    "lower_bound",
    "beta_is_activated",
)


@dataclasses.dataclass(frozen=True)
class ReplayLayout:
    """One slot of the ReplaySSM state of fused_conv1d_kda_replay in HBM.

    record_dim: lanes of one replay record [u | k], the last axis of the
        replay state.
    gate_dim: lanes of one replay gate row, the last axis of the replay
        gates: the per-key-channel log decay per value head.
    checkpoint_shape: the int32 checkpoint, the hi and lo planes of an f32
        [n_v, d_k, d_v] checkpoint with two 16-bit values per word (rows i
        and i + d_k / 2).
    """

    record_dim: int
    gate_dim: int
    checkpoint_shape: tuple[int, int, int, int]


def replay_layout(n_kq: int, n_v: int, d_k: int, d_v: int) -> ReplayLayout:
    """The ReplayLayout of a model with n_kq kq heads of d_k and n_v value
    heads of d_v."""
    # Note (david): a decode unpacks the two row halves of a word onto whole
    # f32 sublane tiles.
    if d_k % (2 * config.SUBLANE_ALIGN):
        raise ValueError(
            "a replay checkpoint needs d_k divisible by "
            f"{2 * config.SUBLANE_ALIGN}, got {d_k}"
        )
    return ReplayLayout(
        record_dim=n_v * d_v + n_kq * d_k,
        gate_dim=n_v * d_k,
        checkpoint_shape=(2, n_v, d_k // 2, d_v),
    )


def split_checkpoint(recurrent_state: jax.Array) -> jax.Array:
    """The int32 replay checkpoint [..., 2, n_v, d_k // 2, d_v] of f32
    recurrent states [..., n_v, d_k, d_v]: plane 0 holds each value's bf16
    rounded half up on its bit pattern, plane 1 its low 16 bits."""
    if recurrent_state.dtype != jnp.float32:
        raise TypeError(
            "split_checkpoint takes float32 states, got "
            f"{recurrent_state.dtype}"
        )
    return jnp.stack(
        compute_kda.split_checkpoint_planes(recurrent_state), axis=-4
    )


def merge_checkpoint(checkpoint: jax.Array) -> jax.Array:
    """The f32 recurrent states [..., n_v, d_k, d_v] of an int32 replay
    checkpoint [..., 2, n_v, d_k // 2, d_v], bit for bit."""
    if checkpoint.dtype != jnp.int32:
        raise TypeError(
            f"merge_checkpoint takes int32 checkpoints, got {checkpoint.dtype}"
        )
    if checkpoint.shape[-4] != 2:
        raise ValueError(
            "merge_checkpoint takes [..., 2, n_v, d_k // 2, "
            f"d_v], got {checkpoint.shape}"
        )
    return compute_kda.merge_checkpoint_planes(
        checkpoint[..., 0, :, :, :], checkpoint[..., 1, :, :, :]
    )


@jax.jit(
    donate_argnames=("conv_state", "recurrent_state"),
    static_argnames=STATIC_ARGNAMES,
)
def fused_conv1d_kda(
    qkv: jax.Array,
    b: jax.Array,
    g: jax.Array,
    conv_state: jax.Array,
    recurrent_state: jax.Array,
    conv_weight: jax.Array,
    conv_bias: jax.Array | None,
    a_log: jax.Array,
    dt_bias: jax.Array,
    query_start_loc: jax.Array,
    state_indices: jax.Array,
    distribution: jax.Array,
    seq_lens: jax.Array,
    read_state_indices: jax.Array,
    read_offsets: jax.Array | None = None,
    *,
    n_kq: int,
    n_v: int,
    d_k: int,
    d_v: int,
    kernel_size: int,
    num_spec_tokens: int = 0,
    zero_initialize_out: bool = True,
    compute_precision: jnp.dtype = jnp.float32.dtype,
    decode_tile_size: int = 4,
    # Note (david): 128 is the widest tile no slower than 64 at every measured
    # v6e shape; wider tiles win 3-9% on long sequences but lose on short
    # ones, whose tail tile runs its chunks without cross-chunk overlap.
    mixed_tile_size: int = 128,
    compute_chunk_size: int = 64,
    lower_bound: float | None = None,
    beta_is_activated: bool = False,
    track_indices: jax.Array | None = None,
    track_end: jax.Array | None = None,
) -> tuple[tuple[jax.Array, jax.Array], jax.Array]:
    """Conv1D + silu + KDA (Kimi Delta Attention) in one fused kernel.

    KDA is the gated delta rule with one decay gate per key channel: the log
    decay -exp(a_log) * softplus(g + dt_bias) is [n_v, d_k] per token, and the
    recurrent state [d_k, d_v] decays row-wise.

    Args:
        qkv: bf16 mixed query, key, value input [batch_size, dim_size], where
            dim_size = n_kq * d_k * 2 + n_v * d_v.
        b: Input to beta [batch_size, n_v].
        g: bf16 raw gate [batch_size, n_v * d_k], head-major like q / k.
        conv_state: Convolution state cache [num_slots, kernel_size - 1,
            dim_size] holding the last kernel_size - 1 tokens of the previous
            invocation. Slot 0 is the null block for padded or invalid tokens.
            A slot may hold garbage on the first invocation of a sequence. A
            slot-major pool [num_slots, kernel_size - 1, 1, dim_size] (the
            in-tree conv state of sglang-torchtpu and vllm-torchtpu) is read
            and written in place, and comes back in that shape.
        recurrent_state: Recurrent state cache [num_slots, n_v, d_k, d_v],
            with the same null block and garbage caveat.
        conv_weight: Convolution weight [dim_size, 1, kernel_size].
        conv_bias: Optional convolution bias [dim_size].
        a_log: Per-head log decay scale [n_v].
        dt_bias: Bias of the decay gate [n_v * d_k].
        query_start_loc: Start locations of the sequences [num_seqs + 1].
        state_indices: State cache slot of each sequence [num_seqs]. With
            speculative decoding these are the base slots of per-request
            groups of num_spec_tokens + 1 consecutive slots.
        distribution: int32 [3], [decode_end, prefill_end, mixed_end]. With
            num_spec_tokens > 0 the first segment holds speculative verify
            windows of up to num_spec_tokens + 1 tokens instead of 1-token
            decodes.
        seq_lens: Length of each sequence [num_seqs].
        read_state_indices: Slot each sequence reads its initial state from
            [num_seqs]. Equals state_indices unless mamba prefix caching
            (align mode) resumes from the cached state block of the previous
            block boundary.
        read_offsets: Optional int32 per-sequence state read offset
            [num_seqs] (num_accepted - 1 from the last verify step). Windowed
            sequences read their initial state from read_state_indices[s] +
            read_offsets[s] and write one checkpoint per window position to
            state_indices[s] + t. Required when num_spec_tokens > 0.
        n_kq: Number of key/query heads.
        n_v: Number of value heads.
        d_k: Key/query head dimension.
        d_v: Value head dimension.
        kernel_size: Convolution kernel size.
        num_spec_tokens: Number of speculative draft tokens; 0 gives plain
            1-token-per-sequence decode.
        zero_initialize_out: Whether to zero the output rows past the last
            real token, which no sequence owns. Real rows are always written.
        compute_precision: Computation dtype.
        decode_tile_size: Sequences per tile for decode sequences.
        mixed_tile_size: Rows one prefill / mixed DMA tile moves; a multiple
            of compute_chunk_size.
        compute_chunk_size: Tokens per chunked-KDA math step; a mixed tile
            unrolls mixed_tile_size // compute_chunk_size of them.
        lower_bound: Optional finite negative bound; when set, the log decay
            is lower_bound * sigmoid(exp(a_log) * (g + dt_bias)) instead.
        beta_is_activated: Whether b already holds beta, skipping the sigmoid.
        track_indices: Optional int32 [num_seqs] snapshot slots for both
            state caches, distinct from active slots and each other. Supply
            with track_end on non-speculative calls.
        track_end: Exclusive int32 [num_seqs] packed token offsets. For
            sequence s, use an end in (query_start_loc[s], query_start_loc[s+1]]
            or -1 to skip the snapshot. Final states still go to state_indices.

    Returns:
        (new_conv_state, new_recurrent_state): The updated state caches.
        out: The output [batch_size, n_v * d_v].
    """
    (conv_state, recurrent_state, _, _), out = launch_fused_conv1d_kda(
        qkv,
        b,
        g,
        conv_state,
        recurrent_state,
        conv_weight,
        conv_bias,
        a_log,
        dt_bias,
        query_start_loc,
        state_indices,
        distribution,
        seq_lens,
        read_state_indices,
        read_offsets,
        None,
        None,
        None,
        n_kq=n_kq,
        n_v=n_v,
        d_k=d_k,
        d_v=d_v,
        kernel_size=kernel_size,
        num_spec_tokens=num_spec_tokens,
        zero_initialize_out=zero_initialize_out,
        compute_precision=compute_precision,
        decode_tile_size=decode_tile_size,
        mixed_tile_size=mixed_tile_size,
        compute_chunk_size=compute_chunk_size,
        lower_bound=lower_bound,
        beta_is_activated=beta_is_activated,
        replay_window=0,
        track_indices=track_indices,
        track_end=track_end,
    )
    return (conv_state, recurrent_state), out


@jax.jit(
    donate_argnames=(
        "conv_state",
        "recurrent_state",
        "replay_state",
        "replay_gates",
    ),
    static_argnames=STATIC_ARGNAMES + ("replay_window",),
)
def fused_conv1d_kda_replay(
    qkv: jax.Array,
    b: jax.Array,
    g: jax.Array,
    conv_state: jax.Array,
    recurrent_state: jax.Array,
    replay_state: jax.Array,
    replay_gates: jax.Array,
    conv_weight: jax.Array,
    conv_bias: jax.Array | None,
    a_log: jax.Array,
    dt_bias: jax.Array,
    query_start_loc: jax.Array,
    state_indices: jax.Array,
    distribution: jax.Array,
    seq_lens: jax.Array,
    read_state_indices: jax.Array,
    replay_lens: jax.Array,
    read_offsets: jax.Array | None = None,
    *,
    n_kq: int,
    n_v: int,
    d_k: int,
    d_v: int,
    kernel_size: int,
    replay_window: int = 16,
    num_spec_tokens: int = 0,
    zero_initialize_out: bool = True,
    compute_precision: jnp.dtype = jnp.float32.dtype,
    decode_tile_size: int = 4,
    mixed_tile_size: int = 128,
    compute_chunk_size: int = 64,
    lower_bound: float | None = None,
    beta_is_activated: bool = False,
) -> tuple[tuple[jax.Array, jax.Array, jax.Array, jax.Array], jax.Array]:
    """fused_conv1d_kda whose decode segment runs ReplaySSM.

    The replay protocol is that of gdn.wrapper.fused_conv1d_gdn_replay: a
    decode sequence keeps the checkpoint in recurrent_state[slot] plus the
    first replay_lens[s] records of replay_state[slot] and
    replay_gates[slot], appends its tokens' records, and writes the
    checkpoint only when it flushes. A KDA gate row holds the
    per-key-channel log decay, n_v * d_k f32 lanes, where a GDN one holds one
    log decay per value head. The checkpoint's hi and lo planes are as there:
    a decode reads only the hi plane, a flush or prefill both.

    replay_layout(n_kq, n_v, d_k, d_v) gives checkpoint_shape, record_dim and
    gate_dim below.

    Args:
        recurrent_state: int32 checkpoint cache [num_slots,
            *checkpoint_shape], each f32 checkpoint as a hi and a lo plane;
            split_checkpoint and merge_checkpoint convert. All-zero planes
            are the zero state.
        replay_state: f32 or bf16 record buffer [num_slots, replay_window,
            record_dim].
        replay_gates: f32 gates of the records [num_slots, replay_window,
            gate_dim].
        replay_lens: int32 committed records of each sequence [num_seqs],
            0 <= replay_lens[s] <= replay_window.
        replay_window: Records a sequence keeps before it flushes; a multiple
            of 8 and at least num_spec_tokens + 1.
        The other arguments are those of fused_conv1d_kda.

    Returns:
        (new_conv_state, new_recurrent_state, new_replay_state,
        new_replay_gates) and out.
    """
    return launch_fused_conv1d_kda(
        qkv,
        b,
        g,
        conv_state,
        recurrent_state,
        conv_weight,
        conv_bias,
        a_log,
        dt_bias,
        query_start_loc,
        state_indices,
        distribution,
        seq_lens,
        read_state_indices,
        read_offsets,
        replay_state,
        replay_gates,
        replay_lens,
        n_kq=n_kq,
        n_v=n_v,
        d_k=d_k,
        d_v=d_v,
        kernel_size=kernel_size,
        num_spec_tokens=num_spec_tokens,
        zero_initialize_out=zero_initialize_out,
        compute_precision=compute_precision,
        decode_tile_size=decode_tile_size,
        mixed_tile_size=mixed_tile_size,
        compute_chunk_size=compute_chunk_size,
        lower_bound=lower_bound,
        beta_is_activated=beta_is_activated,
        replay_window=replay_window,
    )


def next_replay_lens(
    replay_lens: jax.Array,
    query_start_loc: jax.Array,
    seq_lens: jax.Array,
    state_indices: jax.Array,
    read_state_indices: jax.Array,
    distribution: jax.Array,
    num_accepted: jax.Array,
    replay_window: int,
) -> jax.Array:
    """Committed records of each sequence after a fused_conv1d_kda_replay
    step that accepted num_accepted[s] of its tokens (query_len without
    speculation); prefill and mixed sequences restart from 0."""
    query_lens = query_start_loc[1:] - query_start_loc[:-1]
    replay_len, is_flush = memory_ref.plan_replay_step(
        replay_lens,
        query_lens,
        (seq_lens - query_lens) > 0,
        read_state_indices,
        state_indices,
        replay_window,
    )
    base = jnp.where(is_flush, 0, replay_len)
    is_decode = jnp.arange(replay_lens.size) < distribution[0]
    return jnp.where(is_decode, base + num_accepted, 0).astype(jnp.int32)


def launch_fused_conv1d_kda(
    qkv: jax.Array,
    b: jax.Array,
    g: jax.Array,
    conv_state: jax.Array,
    recurrent_state: jax.Array,
    conv_weight: jax.Array,
    conv_bias: jax.Array | None,
    a_log: jax.Array,
    dt_bias: jax.Array,
    query_start_loc: jax.Array,
    state_indices: jax.Array,
    distribution: jax.Array,
    seq_lens: jax.Array,
    read_state_indices: jax.Array,
    read_offsets: jax.Array | None,
    replay_state: jax.Array | None,
    replay_gates: jax.Array | None,
    replay_lens: jax.Array | None,
    *,
    n_kq: int,
    n_v: int,
    d_k: int,
    d_v: int,
    kernel_size: int,
    num_spec_tokens: int,
    zero_initialize_out: bool,
    compute_precision: jnp.dtype,
    decode_tile_size: int,
    mixed_tile_size: int,
    compute_chunk_size: int,
    lower_bound: float | None,
    beta_is_activated: bool,
    replay_window: int,
    track_indices: jax.Array | None = None,
    track_end: jax.Array | None = None,
) -> tuple[
    tuple[jax.Array, jax.Array, jax.Array | None, jax.Array | None], jax.Array
]:
    """fused_conv1d_kda, with a ReplaySSM decode segment when
    replay_window > 0. Returns (conv, recurrent, replay, gates) states and
    out, the last two None without replay."""
    if lower_bound is not None and (
        not math.isfinite(lower_bound) or lower_bound >= 0
    ):
        raise ValueError("lower_bound must be finite and negative")
    if qkv.dtype != jnp.bfloat16:
        raise TypeError(f"qkv must be bfloat16, got {qkv.dtype}")
    if g.dtype != jnp.bfloat16:
        raise TypeError(f"g must be bfloat16, got {g.dtype}")
    if qkv.ndim != 2 or qkv.shape[0] == 0:
        raise ValueError("qkv must be a nonempty [tokens, dim] array")
    snapshots = None
    if track_indices is not None or track_end is not None:
        if track_indices is None or track_end is None:
            raise ValueError(
                "track_indices and track_end must be supplied together"
            )
        if num_spec_tokens or replay_window:
            raise ValueError(
                "Radix snapshots exclude verify windows and replay"
            )
        for name, rows in (
            ("track_indices", track_indices),
            ("track_end", track_end),
        ):
            if rows.shape != (state_indices.size,):
                raise ValueError(f"{name} must have one entry per sequence")
            if rows.dtype != jnp.int32:
                raise TypeError(f"{name} must be int32")
        snapshots = memory_ref.SnapshotPlan(track_indices, track_end)
    # Note (david): the chunked math and the conv halo work on whole bf16
    # sublane tiles.
    sublane_rows = BF16_TILE_ROWS
    if compute_chunk_size <= 0 or compute_chunk_size % sublane_rows:
        raise ValueError(
            f"compute_chunk_size must be a positive multiple of {sublane_rows}"
        )
    # Note (david): the triangular inverse combines diagonal blocks
    # BLOCKS_PER_LEVEL at a time (4 -> 16 -> 64 -> ...), so every level below
    # the chunk must tile it. Levels 4 and 16 divide any multiple of 16, so the
    # check starts one level above.
    inverse_block_size = sublane_rows * compute_kda.BLOCKS_PER_LEVEL
    while inverse_block_size < compute_chunk_size:
        if compute_chunk_size % inverse_block_size:
            raise ValueError(
                "compute_chunk_size must be divisible by inverse block size "
                f"{inverse_block_size}"
            )
        inverse_block_size *= compute_kda.BLOCKS_PER_LEVEL
    if not 1 <= kernel_size - 1 <= compute_conv1d.HALO_ROWS:
        raise ValueError(
            f"kernel_size must be between 2 and {compute_conv1d.HALO_ROWS + 1}"
        )
    if compute_chunk_size <= kernel_size - 1:
        raise ValueError(
            "compute_chunk_size must exceed the convolution history"
        )
    if mixed_tile_size <= 0 or mixed_tile_size % compute_chunk_size:
        raise ValueError(
            "mixed_tile_size must be a positive multiple of compute_chunk_size"
        )

    conv_out_dtype = conv_state.dtype
    recurrent_out_dtype = recurrent_state.dtype

    # The token-axis DMAs of qkv, g and out move whole SUBLANE_ALIGN-row
    # windows (memory_ref.aligned_window), which stay inside the allocation
    # only if XLA pads the token axis to that grid. It does from SUBLANE_ALIGN
    # tokens on; below, it tiles 1, 2 or 4 rows deep (bf16[2, dim] is
    # T(2,128)(2,1)) and the unchecked windows would read and write past the
    # buffers (on v7x the stray write halted a later program, issue #36). So
    # fewer tokens are padded up and the output is cut back. The decode tile
    # is still capped by num_tokens: capped by the padded batch, one decode
    # sequence ran a 4-sequence tile.
    num_tokens = qkv.shape[0]
    token_padding = max(0, config.SUBLANE_ALIGN - num_tokens)
    if token_padding:
        qkv, b, g = (
            jnp.pad(x, ((0, token_padding), (0, 0))) for x in (qkv, b, g)
        )

    # Note (david): qkv enters the kernel in the caller's [batch, dim] layout
    # and dtype and is cast to f32 on-chip; an f32 [batch, 1, dim] reshape here
    # is a T(8,128) -> T(1,128) retile that XLA materializes in HBM, measured
    # on the gdn kernel at 0.497 ms of gdn_v3's 1.306 ms forward at T = 8192,
    # dim = 6144.
    b = b.astype(jnp.float32)
    # Note (david): XLA lays a serving-sized f32 conv cache out slot-minor
    # ({2,0,1:T(8,128)}), so its [kernel_size - 1, num_slots, dim] view is a
    # bitcast, while a slot-major kernel operand cost a transposing copy of the
    # whole cache around every call (v6e: 67 us at 257 slots, 373 us at 1025).
    # Note: a slot-major [num_slots, kernel_size - 1, 1, dim] pool is (1, 128)
    # tiled, so the same swap would copy the whole pool in and out of that
    # layout around every call. The kernel reads and writes such a pool where
    # it is.
    conv_slot_major = conv_state.ndim == 4
    if conv_slot_major:
        expected = (
            recurrent_state.shape[0],
            kernel_size - 1,
            1,
            qkv.shape[1],
        )
        if conv_state.shape != expected:
            raise ValueError(
                "a slot-major conv state must be [num_slots, kernel_size - 1,"
                f" 1, dim] = {expected}, got {conv_state.shape}"
            )
        conv_state = conv_state.astype(jnp.float32)
    else:
        conv_state = jnp.swapaxes(conv_state.astype(jnp.float32), 0, 1)

    num_seqs = state_indices.size
    batch_size, dim = qkv.shape
    assert conv_weight.shape == (dim, 1, kernel_size)
    if conv_bias is not None:
        assert conv_bias.shape == (dim,)
    assert g.shape == (batch_size, n_v * d_k), g.shape
    assert a_log.shape == (n_v,), a_log.shape
    assert dt_bias.size == n_v * d_k, dt_bias.shape
    assert query_start_loc.shape == (num_seqs + 1,)
    assert state_indices.shape == (num_seqs,)
    assert distribution.shape == (3,)
    if num_spec_tokens > 0:
        assert (
            read_offsets is not None
        ), "read_offsets is required when num_spec_tokens > 0"
    if read_offsets is not None:
        read_offsets = read_offsets.astype(jnp.int32)
        assert read_offsets.shape == (num_seqs,)
    assert read_state_indices.shape == (num_seqs,)
    seq_lens = seq_lens.astype(jnp.int32)
    query_start_loc = query_start_loc.astype(jnp.int32)
    state_indices = state_indices.astype(jnp.int32)
    distribution = distribution.astype(jnp.int32)
    read_state_indices = read_state_indices.astype(jnp.int32)
    if replay_state is not None:
        # Note (david): the record buffer moves in whole sublane tiles, and a
        # flushed window writes its records from row 0.
        if replay_window <= 0 or replay_window % config.SUBLANE_ALIGN:
            raise ValueError(
                "replay_window must be a positive multiple of "
                f"{config.SUBLANE_ALIGN}"
            )
        if num_spec_tokens + 1 > replay_window:
            raise ValueError(
                "replay_window must hold a verify window of "
                f"{num_spec_tokens + 1} tokens"
            )
        layout = replay_layout(n_kq, n_v, d_k, d_v)
        num_slots = recurrent_state.shape[0]
        record_shape = (num_slots, replay_window, layout.record_dim)
        if replay_state.shape != record_shape:
            raise ValueError(
                f"replay_state must be {record_shape}, got {replay_state.shape}"
            )
        if replay_state.dtype not in (jnp.float32, jnp.bfloat16):
            raise TypeError(
                "replay_state must be float32 or bfloat16, got "
                f"{replay_state.dtype}"
            )
        gate_shape = (num_slots, replay_window, layout.gate_dim)
        if replay_gates.shape != gate_shape:
            raise ValueError(
                f"replay_gates must be {gate_shape}, got {replay_gates.shape}"
            )
        if replay_gates.dtype != jnp.float32:
            raise TypeError(
                f"replay_gates must be float32, got {replay_gates.dtype}"
            )
        if replay_lens.shape != state_indices.shape:
            raise ValueError("replay_lens must have one entry per sequence")
        checkpoint_shape = (num_slots, *layout.checkpoint_shape)
        if recurrent_state.shape != checkpoint_shape:
            raise ValueError(
                f"a replay checkpoint must be {checkpoint_shape}, got "
                f"{recurrent_state.shape}"
            )
        if recurrent_state.dtype != jnp.int32:
            raise TypeError(
                "a replay checkpoint must be int32, got "
                f"{recurrent_state.dtype}"
            )

    tpu_info = pltpu.get_tpu_info()
    num_lanes = tpu_info.num_lanes
    mixed_tile_size = min(
        mixed_tile_size,
        round_up(batch_size, compute_chunk_size),
    )
    aligned_num_v_heads = round_up(n_v, num_lanes)

    def _kernel_config(
        mode: config.KDAMode,
        tile_size: int,
        *,
        recurrent_state_dtype: jnp.dtype,
        conv_state_dtype: jnp.dtype,
        replay_record_dtype: jnp.dtype,
    ) -> config.KDAConfig:
        if mode == config.KDAMode.PER_SEQ:
            window_size = 1
            kernel_compute_chunk = compute_chunk_size
            kernel_replay_window = 0
        else:
            window_size = num_spec_tokens + 1
            kernel_replay_window = replay_window
            # Note (david): a BATCHED tile holds each sequence's whole verify
            # window, which is one math chunk.
            kernel_compute_chunk = window_size
        return config.KDAConfig(
            mode=mode,
            batch_size=batch_size,
            kernel_size=kernel_size,
            tile_size=tile_size,
            compute_chunk_size=kernel_compute_chunk,
            window_size=window_size,
            lower_bound=lower_bound,
            beta_is_activated=beta_is_activated,
            replay_window=kernel_replay_window,
            split_checkpoint=replay_window > 0,
            conv_slot_major=conv_slot_major,
            max_seqs=num_seqs,
            has_snapshots=snapshots is not None,
            zero_initialize_out=zero_initialize_out,
            dim_size=dim,
            num_kq_heads=n_kq,
            num_v_heads=n_v,
            kq_head_dim=d_k,
            v_head_dim=d_v,
            dtypes=config.Dtypes(
                act_in=qkv.dtype,
                act_out=qkv.dtype,
                compute=compute_precision,
                recurrent_state=recurrent_state_dtype,
                conv_state=conv_state_dtype,
                replay_record=replay_record_dtype,
            ),
        )

    # Note (deepolar): every state ring slot holds each sequence's initial
    # state and its one checkpoint, so a decode tile's scratch grows by four
    # states per sequence, and v7x has half of v6e's VMEM. The tile shrinks
    # until its scratch, plus 1.7 states per sequence for the compiler's
    # temporaries, fits the scoped VMEM limit. The kernel updates the state in
    # f32 whatever its stored dtype, so the temporaries count f32 states.
    # A verify window keeps one checkpoint per position, which the scratch
    # counts; its temporaries grow with the window too, so a windowed tile
    # counts window + 2 states per sequence against the windowed limit.
    # Note (david): a replay tile reads a checkpoint's hi plane, and its lo
    # plane on a flush, and writes at most one checkpoint per sequence whatever
    # its window; its scratch counts the records.
    decode_tile_size = min(decode_tile_size, num_tokens)
    if replay_window:
        vmem_fraction = DEFAULT_VMEM_FRACTION
        # Streamed fori_loop keeps temporaries O(1) sequence regardless of
        # tile_size, letting TPU v7x (64 MiB VMEM) keep decode_tile_size = 4.
        temporaries_tenths = 25
        record_dtype = replay_state.dtype
    elif num_spec_tokens > 0:
        vmem_fraction = WINDOWED_VMEM_FRACTION
        temporaries_tenths = 25
        record_dtype = jnp.float32
    else:
        vmem_fraction = DEFAULT_VMEM_FRACTION
        temporaries_tenths = 25
        record_dtype = jnp.float32
    vmem_limit = int(vmem_fraction * tpu_info.vmem_capacity_bytes)
    state_bytes = n_v * d_k * d_v * F32_BYTES

    def decode_tile_vmem_bytes(tile_size: int) -> int:
        return (
            _kernel_config(
                config.KDAMode.BATCHED,
                tile_size,
                recurrent_state_dtype=recurrent_state.dtype,
                conv_state_dtype=conv_state.dtype,
                replay_record_dtype=record_dtype,
            ).scratch_vmem_bytes()
            + temporaries_tenths * state_bytes // 10
        )

    while (
        decode_tile_size > 1
        and decode_tile_vmem_bytes(decode_tile_size) > vmem_limit
    ):
        decode_tile_size -= 1
    if decode_tile_vmem_bytes(decode_tile_size) > vmem_limit:
        raise ValueError(
            "a decode tile of one sequence needs "
            f"{decode_tile_vmem_bytes(decode_tile_size) / 2**20:.1f} MiB of "
            f"VMEM, over the {vmem_limit / 2**20:.1f} MiB limit"
        )

    # Note (david): b keeps the compact [batch, 1, heads] layout: it is tiny,
    # and its untiled leading token axis keeps ragged DMAs offset-free. g is as
    # wide as k and stays in the caller's [batch, n_v * d_k] layout like qkv.
    num_v_padding = aligned_num_v_heads - n_v
    b = jnp.pad(b, ((0, 0), (0, num_v_padding))).reshape(batch_size, 1, -1)

    # Note (david): unpinned, XLA moves any state that fits its VMEM budget
    # there and back around each call, the whole buffer however few slots the
    # call touches, and a small conv state placed in VMEM makes the one-slot
    # DMAs through the slot-minor view move the wrong rows (jax 0.11.2).
    def _pin(state):
        return pltpu.with_memory_space_constraint(state, pltpu.HBM)

    conv_weight = _pin(conv_weight.swapaxes(0, 2).astype(jnp.float32))
    conv_bias = None if conv_bias is None else conv_bias.astype(jnp.float32)
    # Note (david): dt_bias takes the gate's [n_v, 1, d_k] layout, one
    # lane-dense row per head, so the kernel broadcasts it over tokens for
    # free.
    weights = memory_ref.WeightRefs(
        conv=memory_ref.ConvWeightsRef(weight=conv_weight, bias=conv_bias),
        kda=memory_ref.KDAWeightsRef(
            a_log=a_log.astype(jnp.float32),
            dt_bias=dt_bias.astype(jnp.float32).reshape(n_v, 1, d_k),
        ),
    )

    smem_spec = pl.BlockSpec(memory_space=pltpu.SMEM)
    vmem_spec = pl.BlockSpec(memory_space=pltpu.VMEM)
    hbm_spec = pl.BlockSpec(memory_space=pltpu.HBM)
    weights_spec = memory_ref.WeightRefs(
        conv=memory_ref.ConvWeightsRef(
            weight=hbm_spec,
            bias=None if conv_bias is None else vmem_spec,
        ),
        kda=memory_ref.KDAWeightsRef(
            a_log=smem_spec,
            dt_bias=vmem_spec,
        ),
    )

    def _call_kernel(
        in_conv_state: jax.Array,
        in_recurrent_state: jax.Array,
        aliased_out: jax.Array | None,
        mode: config.KDAMode,
        in_replay_state: jax.Array | None,
        in_replay_gates: jax.Array | None,
    ) -> tuple[
        jax.Array, jax.Array, jax.Array, jax.Array | None, jax.Array | None
    ]:
        if mode == config.KDAMode.PER_SEQ:
            tile_size = mixed_tile_size
        else:
            tile_size = decode_tile_size
        cfg = _kernel_config(
            mode,
            tile_size,
            recurrent_state_dtype=in_recurrent_state.dtype,
            conv_state_dtype=in_conv_state.dtype,
            replay_record_dtype=(
                jnp.float32
                if in_replay_state is None
                else in_replay_state.dtype
            ),
        )
        window_size = cfg.window_size

        if mode == config.KDAMode.PER_SEQ:
            memory_ref.validate_per_seq_packed_limits(
                seq_lens.shape[0], cfg.tile_size
            )
            seq_metadata = memory_ref.PerSeqRefs(
                seq_lens=seq_lens,
                query_start_loc=query_start_loc,
                state_indices=state_indices,
                read_indices=read_state_indices,
                distribution=distribution,
                snapshots=snapshots,
            )
        else:
            seq_metadata = memory_ref.DecodeSeqRefs(
                seq_lens=seq_lens,
                query_start_loc=query_start_loc,
                state_indices=state_indices,
                read_offsets=read_offsets,
                read_indices=read_state_indices,
                distribution=distribution,
                snapshots=snapshots,
                replay_lens=(
                    None
                    if replay_lens is None
                    else replay_lens.astype(jnp.int32)
                ),
            )
        metadata_spec = jax.tree.map(lambda _: smem_spec, seq_metadata)

        num_metadata_leaves = len(jax.tree.leaves(seq_metadata))
        state_aliases = {
            num_metadata_leaves + CONV_STATE_OPERAND: 1,
            num_metadata_leaves + RECURRENT_STATE_OPERAND: 2,
        }
        if aliased_out is None:
            out_shape = jax.ShapeDtypeStruct(
                (cfg.batch_size, cfg.v_dim_size), cfg.dtypes.act_out
            )
            aliased_out_spec = None
            input_output_aliases = state_aliases
        else:
            out_shape = aliased_out
            aliased_out_spec = hbm_spec
            input_output_aliases = state_aliases | {
                num_metadata_leaves + ALIASED_OUT_OPERAND: 0
            }

        if window_size > 1:
            vmem_fraction = WINDOWED_VMEM_FRACTION
            # Note (david): windows of different sizes compile to different
            # kernels; the suffix keeps them apart in profiles.
            kernel_name_suffix = f"_w{window_size}"
        else:
            vmem_fraction = DEFAULT_VMEM_FRACTION
            kernel_name_suffix = ""
        if cfg.is_replay:
            kernel_name_suffix += f"_replay{cfg.replay_window}"

        kernel_metadata = {}
        for path, leaf in jax.tree_util.tree_leaves_with_path(
            dataclasses.asdict(cfg)
        ):
            key = jax.tree_util.keystr(path, simple=True, separator=".")
            if isinstance(leaf, str | int | float):
                kernel_metadata[key] = leaf
            else:
                kernel_metadata[key] = str(leaf)

        operands = (
            seq_metadata,
            _pin(qkv),
            _pin(b),
            _pin(g),
            _pin(in_conv_state),
            _pin(in_recurrent_state),
            None if aliased_out is None else _pin(aliased_out),
            weights,
        )
        in_specs = (
            metadata_spec,
            hbm_spec,
            hbm_spec,
            hbm_spec,
            hbm_spec,
            hbm_spec,
            aliased_out_spec,
            weights_spec,
        )
        out_shapes = (out_shape, in_conv_state, in_recurrent_state)
        out_specs = (hbm_spec, hbm_spec, hbm_spec)
        # Note (david): the replay records and gates follow every other
        # operand, so their flat input index counts the leaves before them.
        for extra_state in (in_replay_state, in_replay_gates):
            if extra_state is None:
                in_specs += (None,)
            else:
                input_output_aliases = input_output_aliases | {
                    len(jax.tree.leaves(operands)): len(out_shapes)
                }
                in_specs += (hbm_spec,)
                out_shapes += (extra_state,)
                out_specs += (hbm_spec,)
                extra_state = _pin(extra_state)
            operands += (extra_state,)

        results = pl.pallas_call(
            functools.partial(outer_kernel, cfg=cfg),
            out_shape=out_shapes,
            in_specs=in_specs,
            out_specs=out_specs,
            scratch_shapes=cfg.get_scratch_shape_dict(),
            input_output_aliases=input_output_aliases,
            compiler_params=pltpu.CompilerParams(
                disable_bounds_checks=True,
                disable_semaphore_checks=True,
                vmem_limit_bytes=int(
                    vmem_fraction * tpu_info.vmem_capacity_bytes
                ),
            ),
            name=f"fused_conv1d_kda_{mode.value}{kernel_name_suffix}",
            metadata=kernel_metadata,
        )(*operands)
        if in_replay_state is None:
            return *results, None, None
        else:
            return tuple(results)

    (
        out,
        conv_state_out,
        recurrent_state_out,
        replay_state_out,
        replay_gates_out,
    ) = _call_kernel(
        conv_state,
        recurrent_state,
        None,
        config.KDAMode.BATCHED,
        replay_state,
        replay_gates,
    )
    out, conv_state_out, recurrent_state_out, _, _ = _call_kernel(
        conv_state_out,
        recurrent_state_out,
        out,
        config.KDAMode.PER_SEQ,
        None,
        None,
    )

    if not conv_slot_major:
        conv_state_out = jnp.swapaxes(conv_state_out, 0, 1)
    return (
        conv_state_out.astype(conv_out_dtype),
        recurrent_state_out.astype(recurrent_out_dtype),
        replay_state_out,
        replay_gates_out,
    ), out[:num_tokens]
