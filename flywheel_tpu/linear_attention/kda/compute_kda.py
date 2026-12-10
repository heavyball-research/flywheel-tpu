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
"""In-kernel KDA math: chunked, recurrent and ReplaySSM paths."""

import contextlib
import functools
import itertools
import math
import os
from collections.abc import Callable

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from flywheel_tpu.core.tpu import BF16_TILE_ROWS, NUM_LANES
from flywheel_tpu.linear_attention.kda import config

L2_NORM_EPS = 1e-6
BASE_BLOCK_SIZE = 4
BLOCKS_PER_LEVEL = 4
NUM_STATE_PHASES = 3
HALF_WORD_BITS = 16
LOW_HALF_MASK = (1 << HALF_WORD_BITS) - 1
LOG2E = 1.0 / math.log(2)
LN2 = math.log(2)
BANDED_BLOCK_SIZE = config.SUBLANE_ALIGN


def profile_scope(name: str) -> contextlib.AbstractContextManager[None]:
    """XProf trace region, active only when KDA_PROFILE_SCOPES=1."""
    # Note (david): named scopes are scheduling barriers (about +19% per-tile
    # time), so they are for attribution only and must stay off for benchmarks.
    if os.environ.get("KDA_PROFILE_SCOPES") == "1":
        return jax.named_scope(name)
    else:
        return contextlib.nullcontext()


def l2_norm(vectors: jax.Array, scale: float = 1.0) -> jax.Array:
    # Note (david): rsqrt, since a divide by sqrt lowers to rsqrt + rcp and on
    # the lane-padded [heads, chunk, 1] norms every EUP push costs a whole vreg.
    # Folding scale into the norm's scalar rsqrt avoids a full-tensor multiply.
    norm_sq = jnp.sum(
        vectors * vectors, axis=-1, keepdims=True, dtype=vectors.dtype
    )
    if scale == 1.0:
        return vectors * jax.lax.rsqrt(norm_sq + L2_NORM_EPS)
    inv_scale_sq = 1.0 / (scale * scale)
    return vectors * jax.lax.rsqrt(
        norm_sq * inv_scale_sq + L2_NORM_EPS * inv_scale_sq
    )


def sigmoid(x: jax.Array) -> jax.Array:
    """Numerically stable sigmoid in f32, preserving non-zero negative tails."""
    return jax.nn.sigmoid(x.astype(jnp.float32)).astype(x.dtype)


def log_decay(
    gate: jax.Array,
    a_log: jax.Array,
    dt_bias: jax.Array,
    lower_bound: float | None,
    base2: bool = False,
    exp_a_log: jax.Array | None = None,
) -> jax.Array:
    """Per-key-channel log decay of the KDA gate.

    -exp(a_log) * softplus(gate + dt_bias), or, with lower_bound set,
    lower_bound * sigmoid(exp(a_log) * (gate + dt_bias)). With base2=True,
    returns the log2 decay so callers can use exp2 directly without a per-exp
    log2(e) multiply. Always evaluates softplus/sigmoid in f32 so bf16 inputs
    do not round 1 + exp2(-|x|) to 1 or tanh(x / 2) to -1.
    """
    out_dtype = gate.dtype
    biased_gate = gate.astype(jnp.float32) + dt_bias.astype(jnp.float32)
    decay_rate = (
        jnp.exp(a_log.astype(jnp.float32))
        if exp_a_log is None
        else exp_a_log.astype(jnp.float32)
    )
    if lower_bound is None:
        if base2:
            # log2(1 + exp(x)) = max(x*log2e, 0) + log2(1 + exp2(-|x*log2e|)).
            # When y < 2e-3, 1.0 + y loses f32 mantissa bits (and rounds to 1.0
            # below 2^-24), so use a 2nd-order Horner polynomial for log2(1+y):
            # < 3e-5 relative error across all float32 inputs, 0 extra EUP ops.
            x_log2 = biased_gate * LOG2E
            y = jnp.exp2(-jnp.abs(x_log2))
            log2_1py_small = y * (LOG2E + (-0.5 * LOG2E) * y)
            log2_1py = jnp.where(y < 2e-3, log2_1py_small, jnp.log2(1.0 + y))
            softplus_log2 = jnp.maximum(x_log2, 0.0) + log2_1py
            res = (-decay_rate) * softplus_log2
        else:
            res = (-decay_rate) * jax.nn.softplus(biased_gate)
    else:
        scale = lower_bound * LOG2E if base2 else lower_bound
        res = scale * jax.nn.sigmoid(decay_rate * biased_gate)
    return res.astype(out_dtype)


def silu(pre_activation: jax.Array) -> jax.Array:
    # Note (david): the tanh form of x * sigmoid(x) is one EUP push, against
    # exp + rcp for jax.nn.silu.
    half = 0.5 * pre_activation
    return half + half * jnp.tanh(half)


def silu_from_half(half_pre_activation: jax.Array) -> jax.Array:
    """silu(2 * h) = h + h * tanh(h), saving a full-width 0.5 multiply when
    the 0.5 factor is folded into the preceding conv1d weights and bias."""
    return half_pre_activation + half_pre_activation * jnp.tanh(
        half_pre_activation
    )


def get_mask_dtype(dtype: jnp.dtype) -> jnp.dtype:
    """Integer dtype as wide as dtype, for iota masks over dtype data."""
    match jnp.dtype(dtype).itemsize:
        case 4:
            return jnp.int32
        case 2:
            return jnp.int16
        case _:
            raise ValueError(f"Unsupported dtype: {dtype}")


def pack_width(chunk: int, num_v_heads: int) -> int:
    """Heads packed side by side along lanes per [chunk, chunk] block row.

    128 // chunk when 16 | chunk | 128 and it divides num_v_heads, else 1.
    """
    # Note (david): a lone [chunk, chunk] f32 block is lane-padded to 128
    # lanes, so packing 128 // chunk heads halves the vregs at chunk 64 while
    # each dot stays one vreg column wide.
    if chunk % BF16_TILE_ROWS or NUM_LANES % chunk:
        return 1
    elif num_v_heads % (NUM_LANES // chunk):
        return 1
    else:
        return NUM_LANES // chunk


def pack_lanes(per_head: jax.Array) -> jax.Array:
    """[groups, pack, rows, cols] -> [groups, rows, pack * cols]."""
    return jnp.concatenate(
        [per_head[:, i] for i in range(per_head.shape[1])], axis=-1
    )


def unpack_lanes(packed: jax.Array, pack: int) -> jax.Array:
    """[groups, rows, pack * cols] -> [groups * pack, rows, cols]."""
    groups, rows, width = packed.shape
    cols = width // pack
    per_head = [packed[..., i * cols : (i + 1) * cols] for i in range(pack)]
    return jnp.stack(per_head, axis=1).reshape(groups * pack, rows, cols)


def block_diag(packed: jax.Array, block: int) -> jax.Array:
    """[X_0 | .. | X_{P-1}] -> blockdiag(X_0, .., X_{P-1}).

    packed is [groups, rows, pack * block]; the result is [groups, pack * rows,
    pack * block], block i being one masked select of packed.
    """
    groups, rows, cols = packed.shape
    if cols == block:
        return packed
    else:
        # On TPU v7x+, bf16 uses 16-row tiling matching int16 masks (saves ~25%
        # VALU per block_diag); on v6e int32 avoids vmmov overhead.
        mask_dtype = (
            jnp.int16
            if (
                packed.dtype == jnp.bfloat16
                and pltpu.get_tpu_info().generation >= 7
            )
            else jnp.int32
        )
        lane = jax.lax.broadcasted_iota(mask_dtype, (groups, rows, cols), 2)
        lane_block = lane >> (block.bit_length() - 1)
        return jnp.concatenate(
            [
                jnp.where(lane_block == i, packed, 0)
                for i in range(cols // block)
            ],
            axis=1,
        )


def batched_matmul(
    lhs: jax.Array,
    rhs: jax.Array,
    precision: jax.lax.Precision | None = None,
) -> jax.Array:
    """[batch, m, k] @ [batch, k, n] -> [batch, m, n], accumulated in f32."""
    return jax.lax.dot(
        lhs,
        rhs,
        dimension_numbers=(((2,), (1,)), ((0,), (0,))),
        precision=precision,
        preferred_element_type=jnp.float32,
    )


def stacked_dots(
    lhs_parts: list[jax.Array],
    rhs: jax.Array,
    dot: Callable[[jax.Array, jax.Array], jax.Array] = batched_matmul,
) -> list[jax.Array]:
    """dot(part, rhs) for every part, as one stacked dot when rows align."""
    # Note (david): the MXU instruction stream is the critical path and Mosaic
    # shares a weight push only between adjacent dots, so parts sharing rhs are
    # stacked into one dot; the sublane concat needs 16-row bf16 tiles.
    if all(part.shape[1] % BF16_TILE_ROWS == 0 for part in lhs_parts):
        part_rows = [part.shape[1] for part in lhs_parts]
        stacked = dot(jnp.concatenate(lhs_parts, axis=1), rhs)
        return jnp.split(
            stacked, list(itertools.accumulate(part_rows))[:-1], axis=1
        )
    else:
        return [dot(part, rhs) for part in lhs_parts]


def dot_per_block(lhs: jax.Array, rhs: jax.Array, block: int) -> jax.Array:
    """Per head lhs_h @ rhs_h, with lhs_h lane block h of a packed row.

    lhs is [groups, rows, pack * block] bf16 and rhs [groups * pack, block, n]
    bf16; returns [groups * pack, rows, n] f32.
    """
    groups, rows, cols = lhs.shape
    pack = cols // block
    rhs_per_head = rhs.reshape(groups, pack, block, -1)
    out_cols = rhs_per_head.shape[-1]
    # Note (david): only lane block 0 is an aligned slice and slicing block
    # i > 0 costs an XLU lane rotate on the dependency chain, so the whole
    # packed row streams against rhs_h zero-padded to rows [i * block,
    # (i + 1) * block), at pack - 1 extra weight pushes per head.
    per_head_outs = [batched_matmul(lhs[:, :, :block], rhs_per_head[:, 0])]
    for i in range(1, pack):
        leading_zeros = jnp.zeros(
            (groups, i * block, out_cols), rhs_per_head.dtype
        )
        if i + 1 < pack:
            padded_rhs_parts = [
                leading_zeros,
                rhs_per_head[:, i],
                jnp.zeros(
                    (groups, (pack - 1 - i) * block, out_cols),
                    rhs_per_head.dtype,
                ),
            ]
        else:
            padded_rhs_parts = [leading_zeros, rhs_per_head[:, i]]
        per_head_outs.append(
            batched_matmul(lhs, jnp.concatenate(padded_rhs_parts, axis=1))
        )
    return jnp.stack(per_head_outs, axis=1).reshape(
        groups * pack, rows, out_cols
    )


def invert_triangular_matrix(
    unit_lower: jax.Array,
    pack: int = 1,
    fill: Callable[[int, int], None] | None = None,
) -> jax.Array:
    """Inverse of unit lower triangular blocks, [groups, chunk, pack * chunk].

    pack heads sit side by side along lanes, one [chunk, chunk] block each.
    fill(slot, num_slots), if given, runs after each dot is issued so the
    caller can emit independent MXU work into its result-latency gap.
    """
    groups, chunk, cols = unit_lower.shape
    assert cols == pack * chunk, unit_lower.shape
    dtype = unit_lower.dtype
    # Note (david): with L strictly lower, (I + L)^-1 = (I - L)(I + L^2)
    # (I + L^4) ... runs as batched MXU dots, ~1.0 us per 64-token tile on v6e
    # against 2.0 for a row-serial VPU forward substitution. Its intermediates
    # hold binomial sums of key correlations (~1e17 over 64 repeated keys at
    # beta 1) that cancel only in the last product, losing the small inverse
    # entries to mantissa precision. So the series runs on 4 x 4 diagonal
    # blocks (worst intermediate 2), and each level combines 4 blocks as
    # T^-1 = D^-1 (I - N)(I + N^2) with N = E D^-1 and N^4 == 0. Every operand
    # stays bounded like the inverse, so plain bf16 dots reach 9e-3 max abs
    # error against f64 on repeated keys.
    if chunk % BF16_TILE_ROWS == 0:
        level_sizes = [BASE_BLOCK_SIZE]
        while level_sizes[-1] < chunk:
            level_sizes.append(min(level_sizes[-1] * BLOCKS_PER_LEVEL, chunk))
        operand_dtype, precision = jnp.bfloat16, None
    else:
        # Note (david): a chunk below 16 rows cannot fill a bf16 sublane tile,
        # so it runs one level with input-dtype operands at HIGHEST precision.
        assert chunk < BF16_TILE_ROWS, chunk
        level_sizes = [chunk]
        operand_dtype, precision = dtype, jax.lax.Precision.HIGHEST

    def _chain_levels(size: int) -> int:
        return max((size - 1).bit_length() - 1, 0)

    # Note (david): fill gets one slot per dot, so num_slots counts the base
    # squaring and chain products, then per block level the N dot, the stacked
    # D^-1 N dot and that level's chain products.
    levels = _chain_levels(level_sizes[0])
    num_slots = (levels + 1 if levels else 0) + sum(
        _chain_levels(hi // lo) + 2
        for lo, hi in itertools.pairwise(level_sizes)
    )
    slot_counter = itertools.count()

    def _emit() -> None:
        if fill is not None:
            fill(next(slot_counter), num_slots)

    def _dot(lhs: jax.Array, rhs: jax.Array) -> jax.Array:
        return batched_matmul(
            lhs.astype(operand_dtype), rhs.astype(operand_dtype), precision
        ).astype(dtype)

    def _product_chain(
        product: jax.Array, power: jax.Array, num_levels: int, block: int
    ) -> jax.Array:
        # Note (david): the squaring for the next level shares the product's
        # weight, so both ride one stacked dot.
        for level in range(num_levels):
            power = power.astype(operand_dtype)
            power_diag = block_diag(power, block)
            if level + 1 < num_levels:
                product_times_power, power = stacked_dots(
                    [product, power], power_diag, _dot
                )
            else:
                (product_times_power,) = stacked_dots(
                    [product], power_diag, _dot
                )
            _emit()
            product = product + product_times_power
        return product

    iota_dtype = (
        jnp.int16
        if (dtype == jnp.bfloat16 and pltpu.get_tpu_info().generation >= 7)
        else jnp.int32
    )

    def _lane_iota(rows: int) -> jax.Array:
        lane = jax.lax.broadcasted_iota(iota_dtype, (groups, rows, cols), 2)
        return lane & (chunk - 1) if pack > 1 else lane

    def _row_iota(rows: int) -> jax.Array:
        return jax.lax.broadcasted_iota(iota_dtype, (groups, rows, cols), 1)

    def _diagonal_blocks(size: int) -> jax.Array:
        if size == chunk:
            return unit_lower
        else:
            lane_block = _lane_iota(size) >> (size.bit_length() - 1)
            blocks = unit_lower[:, :size]
            for i in range(1, chunk // size):
                blocks = jnp.where(
                    lane_block == i,
                    unit_lower[:, i * size : (i + 1) * size],
                    blocks,
                )
            return blocks

    def _sub_block_index(rows: int, block: int, enclosing: int) -> jax.Array:
        index = _lane_iota(rows) >> (block.bit_length() - 1)
        return index & (enclosing // block - 1) if enclosing < chunk else index

    # Note (david): the base level holds the chunk's 16 x 16 diagonal blocks in
    # one [groups, 16, cols] slab, a bf16 sublane tile, and masks out the
    # slab's off-diagonal base blocks.
    block_size = level_sizes[0]
    slab_rows = min(chunk, BF16_TILE_ROWS)
    lane = _lane_iota(slab_rows)
    lane_in_slab = lane & (slab_rows - 1) if slab_rows < chunk else lane
    row = _row_iota(slab_rows)
    identity = jnp.where(row == lane_in_slab, 1, 0).astype(dtype)
    slab_lower = _diagonal_blocks(slab_rows) - identity
    if block_size < slab_rows:
        shift = block_size.bit_length() - 1
        strictly_lower = jnp.where(
            row >> shift == lane_in_slab >> shift, slab_lower, 0
        )
    else:
        strictly_lower = slab_lower
    base_inverse = identity - strictly_lower
    if levels:
        strictly_lower_diag = block_diag(
            strictly_lower.astype(operand_dtype), slab_rows
        )
        power = _dot(strictly_lower, strictly_lower_diag)
        _emit()
        inverse = _product_chain(base_inverse, power, levels, slab_rows)
    else:
        inverse = base_inverse

    for next_size in level_sizes[1:]:
        num_blocks = next_size // block_size
        shift = block_size.bit_length() - 1
        lane_block = _sub_block_index(next_size, block_size, next_size)
        row_block = _row_iota(next_size) >> shift
        if inverse.shape[1] == next_size:
            d_inv = inverse
        else:
            inverse_lane_block = _sub_block_index(
                block_size, block_size, next_size
            )
            d_inv = jnp.concatenate(
                [
                    jnp.where(inverse_lane_block == i, inverse, 0)
                    for i in range(num_blocks)
                ],
                axis=1,
            )
        strict_block_lower = jnp.where(
            row_block > lane_block, _diagonal_blocks(next_size), 0
        )
        d_inv_operand = d_inv.astype(operand_dtype)
        nilpotent = _dot(
            strict_block_lower, block_diag(d_inv_operand, next_size)
        ).astype(operand_dtype)
        _emit()
        nilpotent_diag = block_diag(nilpotent, next_size)
        block_levels = _chain_levels(num_blocks)
        # Note (david): D^-1 (I - N) and the N^2 the chain needs next share N's
        # weight, so they run as one stacked dot.
        if block_levels:
            d_inv_nilpotent, power = stacked_dots(
                [d_inv_operand, nilpotent], nilpotent_diag, _dot
            )
            _emit()
            inverse = _product_chain(
                d_inv - d_inv_nilpotent, power, block_levels, next_size
            )
        else:
            (d_inv_nilpotent,) = stacked_dots(
                [d_inv_operand], nilpotent_diag, _dot
            )
            _emit()
            inverse = d_inv - d_inv_nilpotent
        block_size = next_size
    return inverse


def _cumsum_8(increments_4d: jax.Array) -> jax.Array:
    """Inclusive cumsum along axis 2 (size 8), in f32."""
    prefix = increments_4d
    row = jax.lax.broadcasted_iota(jnp.int32, (1, 1, BANDED_BLOCK_SIZE, 1), 2)
    for shift in (1, 2, 4):
        prefix = prefix + jnp.where(
            row >= shift, pltpu.roll(prefix, shift, 2), 0.0
        )
    return prefix


def _mxu_row_op_2split(mat_bf16: jax.Array, values_f32: jax.Array) -> jax.Array:
    """16-bit accuracy (~3e-5) matrix-vector product mat_bf16 @ values_f32
    along axis 1 via paired 2-split bf16 MXU dots."""
    heads, _, cols = values_f32.shape
    bf16 = jnp.bfloat16
    m2 = jnp.concatenate([mat_bf16, mat_bf16], axis=1)
    g0 = values_f32.astype(bf16)
    g1 = (values_f32 - g0.astype(jnp.float32)).astype(bf16)
    rhs = jnp.concatenate([g0, g1], axis=1)
    outs = []
    for h0 in range(0, heads, 2):
        if h0 + 1 < heads:
            r2 = jnp.concatenate([rhs[h0], rhs[h0 + 1]], axis=-1)
            o2 = jax.lax.dot(m2, r2, preferred_element_type=jnp.float32)
            outs.append(o2[:, :cols])
            outs.append(o2[:, cols:])
        else:
            outs.append(
                jax.lax.dot(m2, rhs[h0], preferred_element_type=jnp.float32)
            )
    return jnp.stack(outs, axis=0)


def _cumsum_rows_2split(increments: jax.Array) -> jax.Array:
    """Fast 16-bit accuracy (~3e-5) inclusive cumsum along axis 1 for replay
    paths whose outputs feed bf16 / 2-split operands."""
    dtype = increments.dtype
    prefix_sums = increments.astype(jnp.float32)
    chunk = prefix_sums.shape[1]
    if (
        prefix_sums.ndim == 3
        and BF16_TILE_ROWS <= chunk <= 64
        and chunk % BF16_TILE_ROWS == 0
    ):
        r = jax.lax.broadcasted_iota(jnp.int32, (chunk, chunk), 0)
        c = jax.lax.broadcasted_iota(jnp.int32, (chunk, chunk), 1)
        lower = jnp.where(r >= c, 1.0, 0.0).astype(jnp.bfloat16)
        return _mxu_row_op_2split(lower, prefix_sums).astype(dtype)
    return cumsum_rows(increments)


def _mxu_row_op_3split(mat_bf16: jax.Array, values_f32: jax.Array) -> jax.Array:
    """Exact-f32 matrix-vector product mat_bf16 @ values_f32 along axis 1.

    mat_bf16 is [out_rows, chunk] bf16 and values_f32 is [heads, chunk, cols]
    f32 with BF16_TILE_ROWS <= chunk <= 64 and chunk % BF16_TILE_ROWS == 0.
    Splits each f32 value into 3 bf16 terms (exact 24-bit mantissa) and pairs
    adjacent heads along lanes so one [out_rows, 3*chunk] @ [3*chunk, 2*cols]
    MXU dot computes 2 heads with zero XLU/vrot/vsel.
    """
    heads, _, cols = values_f32.shape
    bf16 = jnp.bfloat16
    m3 = jnp.concatenate([mat_bf16, mat_bf16, mat_bf16], axis=1)
    g0 = values_f32.astype(bf16)
    r1 = values_f32 - g0.astype(jnp.float32)
    g1 = r1.astype(bf16)
    g2 = (r1 - g1.astype(jnp.float32)).astype(bf16)
    rhs = jnp.concatenate([g0, g1, g2], axis=1)
    outs = []
    for h0 in range(0, heads, 2):
        if h0 + 1 < heads:
            r2 = jnp.concatenate([rhs[h0], rhs[h0 + 1]], axis=-1)
            o2 = jax.lax.dot(m3, r2, preferred_element_type=jnp.float32)
            outs.append(o2[:, :cols])
            outs.append(o2[:, cols:])
        else:
            outs.append(
                jax.lax.dot(m3, rhs[h0], preferred_element_type=jnp.float32)
            )
    return jnp.stack(outs, axis=0)


def _cumsum_mxu_3split(increments_f32: jax.Array) -> jax.Array:
    """Exact-f32 inclusive cumsum along axis 1 via paired 3-split MXU dot."""
    chunk = increments_f32.shape[1]
    r = jax.lax.broadcasted_iota(jnp.int32, (chunk, chunk), 0)
    c = jax.lax.broadcasted_iota(jnp.int32, (chunk, chunk), 1)
    lower = jnp.where(r >= c, 1.0, 0.0).astype(jnp.bfloat16)
    return _mxu_row_op_3split(lower, increments_f32)


def cumsum_rows(increments: jax.Array) -> jax.Array:
    """Inclusive cumsum along axis 1, accumulated in exact f32."""
    dtype = increments.dtype
    prefix_sums = increments.astype(jnp.float32)
    chunk = prefix_sums.shape[1]
    if (
        prefix_sums.ndim == 3
        and BF16_TILE_ROWS <= chunk <= 64
        and chunk % BF16_TILE_ROWS == 0
    ):
        return _cumsum_mxu_3split(prefix_sums).astype(dtype)
    if (
        prefix_sums.ndim == 3
        and chunk > BANDED_BLOCK_SIZE
        and chunk % BANDED_BLOCK_SIZE == 0
    ):
        heads, _, cols = prefix_sums.shape
        num_strips = chunk // BANDED_BLOCK_SIZE
        local = _cumsum_8(
            prefix_sums.reshape(heads, num_strips, BANDED_BLOCK_SIZE, cols)
        )
        totals = local[:, :, BANDED_BLOCK_SIZE - 1, :]
        strip_row = jax.lax.broadcasted_iota(jnp.int32, (1, num_strips, 1), 1)
        shift = 1
        while shift < num_strips:
            totals = totals + jnp.where(
                strip_row >= shift, pltpu.roll(totals, shift, 1), 0.0
            )
            shift *= 2
        strip_offsets = jnp.where(strip_row >= 1, pltpu.roll(totals, 1, 1), 0.0)
        return (
            (local + strip_offsets[:, :, None, :])
            .reshape(heads, chunk, cols)
            .astype(dtype)
        )
    row = jax.lax.broadcasted_iota(jnp.int32, prefix_sums.shape, 1)
    shift = 1
    while shift < chunk:
        prefix_sums = prefix_sums + jnp.where(
            row >= shift, pltpu.roll(prefix_sums, shift, 1), 0
        )
        shift *= 2
    return prefix_sums.astype(dtype)


def fused_transpose_broadcast(
    values: jax.Array,
    src_dim: int,
    dst_dim: int,
    dst_size: int | None = None,
    src_offset: int | jax.Array = 0,
) -> jax.Array:
    """Moves axis src_dim of values into its size-1 axis dst_dim.

    Axis src_dim of the result has size 1; the masked reduction stays in the
    dtype of values. When dst_size is set, only indices [src_offset,
    src_offset + dst_size) are extracted along dst_dim.
    """
    assert values.shape[dst_dim] == 1
    dtype = values.dtype
    mask_dtype = get_mask_dtype(dtype)
    mask_shape = list(values.shape)
    mask_shape[dst_dim] = mask_shape[src_dim] if dst_size is None else dst_size
    src_iota = jax.lax.broadcasted_iota(mask_dtype, mask_shape, src_dim)
    dst_iota = jax.lax.broadcasted_iota(mask_dtype, mask_shape, dst_dim)
    if not isinstance(src_offset, int) or src_offset != 0:
        dst_iota = dst_iota + jnp.asarray(src_offset, dtype=mask_dtype)
    is_same_index = src_iota == dst_iota
    return jnp.where(is_same_index, values, 0).sum(
        axis=src_dim, keepdims=True, dtype=dtype
    )


def transpose_heads_to_col(values: jax.Array) -> jax.Array:
    """[num_heads, cols] -> [num_heads, cols, 1] via 2D XLU transpose.

    Pads num_heads to a multiple of SUBLANE_ALIGN so the transpose stays on
    whole f32 sublane tiles, then slices each head's column.
    """
    dtype = values.dtype
    vals_f32 = values.astype(jnp.float32)
    num_heads, _ = vals_f32.shape
    pad_heads = (-num_heads) % config.SUBLANE_ALIGN
    if pad_heads:
        vals_f32 = jnp.pad(vals_f32, ((0, pad_heads), (0, 0)))
    transposed = jnp.transpose(vals_f32)
    return jnp.stack(
        [transposed[:, h : h + 1] for h in range(num_heads)], axis=0
    ).astype(dtype)


def beta_to_col(
    beta: jax.Array, num_v_heads: int, head_start: int = 0
) -> jax.Array:
    """[1, chunk, gate_lanes] -> [num_v_heads, chunk, 1] via lane slices."""
    b_2d = beta[0].astype(jnp.float32)
    return jnp.stack(
        [
            b_2d[:, h : h + 1]
            for h in range(head_start, head_start + num_v_heads)
        ],
        axis=0,
    ).astype(beta.dtype)


def prepare_chunk(
    row_lo: jax.Array,
    row_hi: jax.Array,
    q_chunked: jax.Array,
    k_chunked: jax.Array,
    v_chunked: jax.Array,
    b_chunked: jax.Array,
    g_chunked: jax.Array,
    a_log: jax.Array,
    dt_bias: jax.Array,
    cfg: config.KDAConfig,
    exp_a_log: jax.Array | None = None,
    mask_lo: bool = True,
    mask_hi: bool = True,
    beta_is_prepared: bool = False,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    """Masks one chunk to its real rows [row_lo, row_hi) and derives the gates.

    q_chunked and k_chunked are [seq, num_kq_heads, chunk, kq_head_dim],
    v_chunked is [seq, num_v_heads, chunk, v_head_dim], g_chunked is [seq,
    num_v_heads, chunk, kq_head_dim], and b_chunked is [seq, 1, chunk,
    gate_lanes] with the value heads on lanes, padded to
    cfg.aligned_num_v_heads. row_lo is nonzero only for the pad rows before a
    sequence's first token on the block grid. Returns (q, k, v, g, beta) in
    the compute dtype: q, k, v masked but not normalized, the per-key-channel
    log2 decay g shaped like g_chunked, and beta shaped like b_chunked.
    """
    assert cfg.mode == config.KDAMode.PER_SEQ

    compute = cfg.dtypes.compute
    mask_dtype = get_mask_dtype(compute)
    if mask_lo or mask_hi:
        token_iota = jax.lax.broadcasted_iota(
            mask_dtype, (cfg.seq_tile_size, 1, cfg.compute_chunk_size, 1), 2
        )
        if mask_lo and mask_hi:
            is_real_token = jnp.logical_and(
                token_iota >= row_lo.reshape(-1, 1, 1, 1).astype(mask_dtype),
                token_iota < row_hi.reshape(-1, 1, 1, 1).astype(mask_dtype),
            )
        elif mask_lo:
            is_real_token = token_iota >= row_lo.reshape(-1, 1, 1, 1).astype(
                mask_dtype
            )
        else:
            is_real_token = token_iota < row_hi.reshape(-1, 1, 1, 1).astype(
                mask_dtype
            )
    else:
        is_real_token = None

    with profile_scope("kda_mask"):
        q = q_chunked.astype(compute)
        k = k_chunked.astype(compute)
        v = v_chunked.astype(compute)
        if is_real_token is not None:
            q = jnp.where(is_real_token, q, 0)
            k = jnp.where(is_real_token, k, 0)
            v = jnp.where(is_real_token, v, 0)

    b_chunked = b_chunked.astype(compute)
    g_chunked = g_chunked.astype(compute)

    a_log_cast = a_log[None].astype(compute)
    exp_a_log_cast = (
        None if exp_a_log is None else exp_a_log[None].astype(jnp.float32)
    )
    dt_bias_cast = dt_bias[None].astype(compute)

    with profile_scope("gates"):
        if beta_is_prepared:
            beta = b_chunked
        else:
            beta = b_chunked if cfg.beta_is_activated else sigmoid(b_chunked)
        g = log_decay(
            g_chunked,
            a_log_cast,
            dt_bias_cast,
            cfg.lower_bound,
            base2=True,
            exp_a_log=exp_a_log_cast,
        )
        if is_real_token is not None:
            if not beta_is_prepared:
                beta = jnp.where(is_real_token, beta, 0)
            # Note (david): pad rows get log decay 0, a decay of exp(0) = 1, so
            # they carry the previous state through unchanged.
            g = jnp.where(is_real_token, g, 0)

    return q, k, v, g, beta


def pack_out(out: jax.Array, cfg: config.KDAConfig) -> jax.Array:
    """[num_v_heads, chunk, v_head_dim] -> [chunk, num_v_heads * v_head_dim]."""
    # Note (david): each head is exactly one 128-lane tile, so gluing heads
    # along lanes is vreg naming, where swapaxes(0, 1) would be a real sublane
    # transpose.
    return jnp.concatenate([out[h] for h in range(cfg.num_v_heads)], axis=-1)


# Note (david): the phases are separate methods because the MXU issues in
# program order, so a dot fills another's latency gap only if emitted there;
# run_pipelined interleaves a tile's chunks through them.
class ChunkKDA:
    """One chunk of the Kimi delta rule for one sequence.

    q_chunked and k_chunked are [num_kq_heads, chunk, kq_head_dim], masked but
    not normalized; v_chunked is [num_v_heads, chunk, v_head_dim]; the
    per-key-channel log decay g is [num_v_heads, chunk, kq_head_dim] and beta
    [1, chunk, gate_lanes], value heads on lanes. With G[i, d] the cumulative
    log decay of key channel d at row i,

        Akk[i, j] = beta_i sum_d k[i,d] k[j,d] exp(G[i,d] - G[j,d])  (i > j)
        Aqk[i, j] =        sum_d q[i,d] k[j,d] exp(G[i,d] - G[j,d])  (i >= j)

    and T = I + Akk gives the WY operands u = T^-1 (v beta) and
    w = T^-1 (k beta exp(G)); the [kq_head_dim, v_head_dim] state decays per
    key row. q carries l2 normalization and kq_head_dim**-0.5, k l2
    normalization. Value head h reads kq head h // cfg.v_per_kq_head, and a
    head group holds pack adjacent value heads. The phases kkt_qk, tinv, uw,
    state and state_out run in that order; the last three take a half-open
    head-group range [lo, hi).
    """

    def __init__(
        self,
        q_chunked: jax.Array,
        k_chunked: jax.Array,
        v_chunked: jax.Array,
        g: jax.Array,
        beta: jax.Array,
        cfg: config.KDAConfig,
        beta_head_offset: int | jax.Array = 0,
    ) -> None:
        self.cfg = cfg
        self.compute_dtype = cfg.dtypes.compute

        # Note (david): k is normalized first because the chunk's first dot
        # waits on it for the weight k^T and the leading LHS rows; q only feeds
        # the trailing rows of that stacked kkt / qk dot.
        with profile_scope("l2norm_k"):
            k_normed = l2_norm(k_chunked)
        # Note (david): repeating the kq heads over their v heads (GQA) along a
        # non lane / sublane dim is free.
        self.k_repeat = jnp.repeat(k_normed, cfg.v_per_kq_head, axis=0)

        with profile_scope("g_cumsum"):
            # With lower_bound >= -5.0, per-step log2 decay is >= -7.213, so a
            # 16-row causal diagonal block has max span 15 * 7.213 = 108.2
            # (< 127 bf16 max) and eliminates the b=8 binary level completely.
            # Otherwise use 8-row causal diagonal blocks; keep g_cumsum
            # unclamped (-1e6) so inter-block decays and state recurrence stay
            # exact, and clamp only the local 8-row diagonal scan at -15.0
            # (7 * 15 = 105 < 127, 2^-15 = 3e-5) to prevent bf16 exp2 overflow.
            g_f32 = g.astype(jnp.float32)
            chunk = self.chunk = cfg.compute_chunk_size
            self.use_binary_banded = (
                chunk >= BF16_TILE_ROWS and (chunk & (chunk - 1)) == 0
            )
            self.use_16_diag = (
                self.use_binary_banded
                and 16 <= chunk <= 64
                and cfg.lower_bound is not None
                and cfg.lower_bound >= -5.0
            )
            self.diag_b = 16 if self.use_16_diag else BANDED_BLOCK_SIZE
            self.clamp_diag_scan = (
                self.use_binary_banded
                and not self.use_16_diag
                and (cfg.lower_bound is None or cfg.lower_bound < -10.0)
            )
            # Clamp scan input at -140.0 (exp2(-140) = 0 in f32 FTZ) so state
            # and inter-block decays stay exact while consecutive differences
            # g_cs[t] - g_cs[t-1] retain precision for the local 8-row block.
            self.g_cumsum = cumsum_rows(jnp.maximum(g_f32, -140.0))

        # Note (david): pair matrices are packed as [groups, chunk, pack *
        # chunk], entry [group, i, p * chunk + j] being head group * pack + p at
        # token pair (i, j); block-diagonal weights keep heads from mixing.
        pack = self.pack = pack_width(chunk, cfg.num_v_heads)
        groups = self.groups = cfg.num_v_heads // pack
        pair_shape = (groups, chunk, pack * chunk)

        with profile_scope("masks"):
            mask_dtype = get_mask_dtype(self.compute_dtype)
            row_idx = jax.lax.broadcasted_iota(mask_dtype, pair_shape, 1)
            lane_idx = jax.lax.broadcasted_iota(mask_dtype, pair_shape, 2)
            col_idx = lane_idx & (chunk - 1) if pack > 1 else lane_idx
            self.is_diagonal = row_idx == col_idx

        with profile_scope("l2norm_q"):
            q_normed = l2_norm(q_chunked, scale=cfg.kq_head_dim**-0.5)
        self.q_repeat = jnp.repeat(q_normed, cfg.v_per_kq_head, axis=0)
        if self.use_16_diag:
            # For 16x16 diagonal blocks (lower_bound >= -5.0), precompute exact
            # f32 Aqk[i, i] = q_i . k_i so 15-step d_q * (1/d_q) bf16 rounding
            # never perturbs the main diagonal.
            qk_diag_kq = jnp.sum(
                q_normed.astype(jnp.float32) * k_normed.astype(jnp.float32),
                axis=-1,
                keepdims=True,
            )
            self.qk_diag_repeat = jnp.repeat(
                qk_diag_kq, cfg.v_per_kq_head, axis=0
            )
        else:
            self.qk_diag_repeat = None

        self.v_chunked = v_chunked

        if self.use_binary_banded:
            self.beta_col = fused_transpose_broadcast(
                beta,
                src_dim=2,
                dst_dim=0,
                dst_size=cfg.num_v_heads,
                src_offset=beta_head_offset,
            )
            self.q_decayed_bf16_parts: list[jax.Array] = []
            self.decay_chunk_row_parts: list[jax.Array] = []
            self.k_decayed_t_parts: list[jax.Array] = []
            self.uw_rhs_parts: list[jax.Array] = []
        else:
            bf16 = jnp.bfloat16
            beta_col = beta_to_col(beta, cfg.num_v_heads)
            self.k_beta = self.k_repeat * beta_col
            self.v_beta = v_chunked * beta_col
            decay_from_start = jnp.exp2(self.g_cumsum).astype(
                self.compute_dtype
            )
            self.q_decayed_bf16 = (self.q_repeat * decay_from_start).astype(
                bf16
            )
            g_last = self.g_cumsum[:, -1:]
            decay_to_end = jnp.exp2(g_last - self.g_cumsum).astype(
                self.compute_dtype
            )
            self.decay_chunk_tables = _prep_mxu_col_tables(
                jnp.exp2(g_last[:, 0]), self.compute_dtype
            )
            self.k_t = self.transposed(self.k_repeat.astype(bf16))
            self.k_t_weight = block_diag(self.k_t, chunk)
            self.k_decayed_t = self.transposed(
                (self.k_repeat * decay_to_end).astype(bf16)
            )
            self.uw_rhs = jnp.concatenate(
                [self.v_beta, self.k_beta * decay_from_start], axis=-1
            ).astype(bf16)
            with profile_scope("qk_kk_operands"):
                self.qk_kk_operands = self.prepare_qk_kk_operands(
                    self.q_repeat, self.k_beta, self.k_repeat, self.g_cumsum
                )

        self.akk_parts: list[jax.Array] = []
        self.aqk_parts: list[jax.Array] = []
        self.num_kkt_groups_done = 0
        self.uw_parts: dict[tuple[int, int], list[jax.Array]] = {}
        self.state_prev_parts: dict[tuple[int, int], jax.Array] = {}
        self.state_read_parts: dict[
            tuple[int, int], tuple[jax.Array, jax.Array]
        ] = {}
        self.out_parts: dict[tuple[int, int], tuple[jax.Array, jax.Array]] = {}

    def transposed(
        self, per_head: jax.Array, num_groups: int | None = None
    ) -> jax.Array:
        """[num_groups * pack, rows, dim] -> [num_groups, dim, pack * rows].

        The pack's per-head transposes sit side by side along lanes.
        """
        num_g = self.groups if num_groups is None else num_groups
        rows = per_head.shape[1]
        return jnp.swapaxes(
            per_head.reshape(num_g, self.pack, rows, -1).reshape(
                num_g, self.pack * rows, -1
            ),
            1,
            2,
        )

    def _kkt_qk_binary_banded(self, lo: int, hi: int) -> None:
        """Exact causal diagonal + binary MXU Akk / Aqk.

        Decomposes the causal lower triangle into disjoint regions on the MXU
        with bf16 transposes (zero XLU lane sums):
        - Diagonal blocks of size diag_b (16 when lower_bound >= -5.0, else 8):
          factored with strictly causal reference g_ref = G[diag_b * m] in ONE
          stacked MXU dot, reusing the local cumsum from ChunkKDA.__init__.
        - Binary levels b = diag_b, 2*diag_b, ..., chunk // 2: half-row stacked
          MXU dots using exp2(-|g_b - g_ref|), sharing k * decay_b between LHS
          query half and full-lane bf16 RHS (zero lane rolls).
        Multiplies beta into Akk once at the end, and builds q_decayed_bf16,
        decay_chunk, k_decayed_t and uw_rhs immediately so q_repeat, k_repeat
        and decay_from_start do not stay live across tinv.
        """
        num_g = hi - lo
        chunk = self.chunk
        half = chunk // 2
        pack = self.pack
        hs = self.value_head_slice(lo, hi)
        num_h = num_g * pack
        key_dim = self.cfg.kq_head_dim
        num_strips = chunk // BANDED_BLOCK_SIZE
        bf16 = jnp.bfloat16

        q_s = self.q_repeat[hs].astype(jnp.float32)
        k_s = self.k_repeat[hs].astype(jnp.float32)
        q_bf16 = q_s.astype(bf16)
        k_bf16 = k_s.astype(bf16)
        beta_s = self.beta_col[hs].astype(jnp.float32)
        g_cs = self.g_cumsum[hs]

        pair_cols = pack * chunk
        row_full = jax.lax.broadcasted_iota(jnp.int32, (1, chunk, pair_cols), 1)
        lane_full = jax.lax.broadcasted_iota(
            jnp.int32, (1, chunk, pair_cols), 2
        )
        col_full = lane_full & (chunk - 1) if pack > 1 else lane_full

        def _pack_col_vec(vec: jax.Array) -> jax.Array:
            per_head = vec.reshape(num_g, pack, chunk, 1)
            if pack == 1:
                return jnp.broadcast_to(
                    per_head[:, 0], (num_g, chunk, pair_cols)
                )
            lane_head = lane_full >> (chunk.bit_length() - 1)
            packed = per_head[:, pack - 1]
            for p in reversed(range(pack - 1)):
                packed = jnp.where(lane_head == p, per_head[:, p], packed)
            return packed

        # 1. Diagonal blocks (16x16 when lower_bound >= -5.0, else 8x8) in ONE
        #    stacked MXU dot with strictly causal reference G[diag_b * m]. Keep
        #    d_q / d_k multiplies in f32 so bf16 rounding never perturbs the
        #    diagonal; 16x16 blocks add exact f32 q_i . k_i in state().
        diag_b = self.diag_b
        diag_shift = diag_b.bit_length() - 1
        g_blk = g_cs.reshape(num_h, chunk // diag_b, diag_b, key_dim)
        if self.clamp_diag_scan:
            # Clamp only the local 8-row diagonal scan at -15.0 (row 0 = 0 so
            # G[8m+r] - G[8m] stays in [-105, 0], bf16 overflow-free) while
            # keeping g_cs unclamped for binary levels and state recurrence.
            row_in_blk = jax.lax.broadcasted_iota(
                jnp.int32, (1, 1, diag_b, 1), 2
            )
            g_step = jnp.where(
                row_in_blk == 0,
                0.0,
                jnp.maximum(g_blk - pltpu.roll(g_blk, 1, 2), -15.0),
            )
            g_diag_rel = _cumsum_8(g_step).reshape(num_h, chunk, key_dim)
        else:
            g_diag_rel = (g_blk - g_blk[:, :, :1, :]).reshape(
                num_h, chunk, key_dim
            )
        d_q = jnp.exp2(g_diag_rel)
        d_k = jnp.exp2(-g_diag_rel)
        if self.use_16_diag:
            lhs_kd = pack_lanes(
                (k_s * d_q).astype(bf16).reshape(num_g, pack, chunk, key_dim)
            )
            lhs_qd = pack_lanes(
                (q_s * d_q).astype(bf16).reshape(num_g, pack, chunk, key_dim)
            )
            rhs_kd = block_diag(
                self.transposed((k_s * d_k).astype(bf16), num_g), chunk
            )
        else:
            d_q_bf16 = d_q.astype(bf16)
            d_k_bf16 = d_k.astype(bf16)
            lhs_kd = pack_lanes(
                (k_bf16 * d_q_bf16).reshape(num_g, pack, chunk, key_dim)
            )
            lhs_qd = pack_lanes(
                (q_bf16 * d_q_bf16).reshape(num_g, pack, chunk, key_dim)
            )
            rhs_kd = block_diag(
                self.transposed(k_bf16 * d_k_bf16, num_g), chunk
            )
        kkt_d, aqk_d = stacked_dots([lhs_kd, lhs_qd], rhs_kd)

        same_diag = (row_full >> diag_shift) == (col_full >> diag_shift)
        kkt_full = jnp.where(same_diag & (row_full > col_full), kkt_d, 0.0)
        if self.qk_diag_repeat is not None:
            # For 16x16 diagonal blocks, exact f32 q_i . k_i * v_new[i] is
            # added in state(), so aqk_full stays strictly lower triangular.
            aqk_full = jnp.where(same_diag & (row_full > col_full), aqk_d, 0.0)
        else:
            aqk_full = jnp.where(same_diag & (row_full >= col_full), aqk_d, 0.0)

        # 2. Binary levels b = diag_b, ..., chunk // 2 (half-row LHS, full-lane
        #    bf16 RHS -> zero lane rolls; k_dec_b shared between LHS & RHS).
        #    Once b >= BF16_TILE_ROWS (16), pack aqk into 16-row bf16 slabs
        #    (aqk feeds bf16 MXU directly with no beta multiply) while keeping
        #    kkt in f32 until beta_packed multiply for negative-eigenvalue
        #    stability.
        use_bf16_aqk_slabs = chunk % BF16_TILE_ROWS == 0
        kkt_strips = [
            kkt_full[:, s * BANDED_BLOCK_SIZE : (s + 1) * BANDED_BLOCK_SIZE]
            for s in range(num_strips)
        ]
        aqk_strips = [
            aqk_full[:, s * BANDED_BLOCK_SIZE : (s + 1) * BANDED_BLOCK_SIZE]
            for s in range(num_strips)
        ]
        aqk_slabs: list[jax.Array] | None = None
        col_strip = col_full[:, :1, :]
        col_slab = (
            col_strip.astype(jnp.int16)
            if (use_bf16_aqk_slabs and pltpu.get_tpu_info().generation >= 7)
            else col_strip
        )

        q_decays_first: list[jax.Array] = []
        k_decays_last: list[jax.Array] = []

        b = diag_b
        while b <= half:
            if use_bf16_aqk_slabs and aqk_slabs is None and b >= BF16_TILE_ROWS:
                aqk_slabs = [
                    jnp.concatenate(
                        [aqk_strips[2 * s], aqk_strips[2 * s + 1]], axis=1
                    ).astype(bf16)
                    for s in range(chunk // BF16_TILE_ROWS)
                ]
            num_blocks = chunk // (2 * b)
            b_shift = b.bit_length() - 1
            g_b = g_cs.reshape(num_h, num_blocks, 2, b, key_dim)
            g_ref = g_b[:, :, 0:1, b - 1 : b, :]
            # g_cs is non-increasing, so -|g_b - g_ref| equals g_ref - g_b on
            # the key half and g_b - g_ref on the query half with zero select.
            decay_b = jnp.exp2(-jnp.abs(g_b - g_ref))
            q_decay_b = decay_b[:, :, 1]
            k_decay_b = decay_b[:, :, 0]
            q_decays_first.append(q_decay_b[:, 0])
            k_decays_last.append(k_decay_b[:, num_blocks - 1])

            decay_b_bf16 = decay_b.astype(bf16)
            k_dec_b = k_bf16 * decay_b_bf16.reshape(num_h, chunk, key_dim)
            k_qry_b = k_dec_b.reshape(num_h, num_blocks, 2, b, key_dim)[
                :, :, 1
            ].reshape(num_h, half, key_dim)
            q_qry_b = (
                q_bf16.reshape(num_h, num_blocks, 2, b, key_dim)[:, :, 1]
                * decay_b_bf16[:, :, 1]
            ).reshape(num_h, half, key_dim)

            lhs_stacked = pack_lanes(
                jnp.concatenate([k_qry_b, q_qry_b], axis=1).reshape(
                    num_g, pack, chunk, key_dim
                )
            )
            rhs_kb = block_diag(self.transposed(k_dec_b, num_g), chunk)
            out_stacked = batched_matmul(lhs_stacked, rhs_kb)
            kkt_b, aqk_b = jnp.split(out_stacked, 2, axis=1)
            strips_per_b = b // BANDED_BLOCK_SIZE
            col_blk = col_strip >> b_shift
            for m in range(num_blocks):
                dest_strip_base = (2 * m + 1) * strips_per_b
                col_mask = (
                    col_strip < b if num_blocks == 1 else (col_blk == 2 * m)
                )
                for sub in range(strips_per_b):
                    dst_s = dest_strip_base + sub
                    r_lo = m * b + sub * BANDED_BLOCK_SIZE
                    r_hi = r_lo + BANDED_BLOCK_SIZE
                    kkt_strips[dst_s] = jnp.where(
                        col_mask, kkt_b[:, r_lo:r_hi], kkt_strips[dst_s]
                    )
                    if aqk_slabs is None:
                        aqk_strips[dst_s] = jnp.where(
                            col_mask, aqk_b[:, r_lo:r_hi], aqk_strips[dst_s]
                        )
            if aqk_slabs is not None:
                aqk_b_bf16 = aqk_b.astype(bf16)
                slabs_per_b = b // BF16_TILE_ROWS
                col_blk_s = col_slab >> b_shift
                for m in range(num_blocks):
                    dest_slab_base = (2 * m + 1) * slabs_per_b
                    col_mask_s = (
                        col_slab < b
                        if num_blocks == 1
                        else (col_blk_s == 2 * m)
                    )
                    for sub in range(slabs_per_b):
                        dst_s = dest_slab_base + sub
                        r_lo = m * b + sub * BF16_TILE_ROWS
                        r_hi = r_lo + BF16_TILE_ROWS
                        aqk_slabs[dst_s] = jnp.where(
                            col_mask_s,
                            aqk_b_bf16[:, r_lo:r_hi],
                            aqk_slabs[dst_s],
                        )
            b *= 2

        beta_packed = beta_s if pack == 1 else _pack_col_vec(beta_s)
        self.akk_parts.append(jnp.concatenate(kkt_strips, axis=1) * beta_packed)
        if aqk_slabs is not None:
            self.aqk_parts.append(jnp.concatenate(aqk_slabs, axis=1))
        else:
            # state_out only consumes aqk in bf16; cast now to halve live vregs
            # across tinv, uw, and state.
            self.aqk_parts.append(
                jnp.concatenate(aqk_strips, axis=1)
                .astype(self.compute_dtype)
                .astype(bf16)
            )

        # 3. Reconstruct decay_from_start and decay_to_end reusing
        #    q_decays_first and k_decays_last (only diag_b-row boundary exp2s).
        p_fwd = jnp.exp2(g_cs[:, :diag_b])
        fwd_parts = [p_fwd]
        last_fwd = p_fwd[:, -1:]
        for q_dec_first in q_decays_first:
            block_fwd = q_dec_first * last_fwd
            fwd_parts.append(block_fwd)
            last_fwd = block_fwd[:, -1:]
        decay_from_start_s = jnp.concatenate(fwd_parts, axis=1)

        g_last = g_cs[:, -1:]
        p_bwd = jnp.exp2(g_last - g_cs[:, chunk - diag_b :])
        bwd_parts = [p_bwd]
        b_cur = diag_b
        for k_dec_last in k_decays_last:
            ref_row = chunk - b_cur - 1
            factor = jnp.exp2(g_last - g_cs[:, ref_row : ref_row + 1])
            bwd_parts.append(k_dec_last * factor)
            b_cur *= 2
        decay_to_end_s = jnp.concatenate(list(reversed(bwd_parts)), axis=1)

        self.q_decayed_bf16_parts.append(
            q_bf16 * decay_from_start_s.astype(bf16)
        )
        self.decay_chunk_row_parts.append(jnp.exp2(g_last[:, 0]))
        self.k_decayed_t_parts.append(
            self.transposed((k_s * decay_to_end_s).astype(bf16), num_g)
        )
        self.uw_rhs_parts.append(
            jnp.concatenate(
                [
                    self.v_chunked[hs] * beta_s,
                    (k_s * decay_from_start_s) * beta_s,
                ],
                axis=-1,
            ).astype(bf16)
        )

    def prepare_qk_kk_operands(
        self,
        q: jax.Array,
        k_beta: jax.Array,
        k: jax.Array,
        g_cumsum: jax.Array,
    ) -> list[tuple[jax.Array, jax.Array, jax.Array, jax.Array]]:
        """Fallback hierarchical operands for non-power-of-2 chunk sizes."""
        chunk, pack = self.chunk, self.pack
        heads, _, key_dim = q.shape
        bf16 = jnp.bfloat16
        pair_shape = (1, chunk, pack * chunk)
        row = jax.lax.broadcasted_iota(jnp.int32, pair_shape, 1)
        lane = jax.lax.broadcasted_iota(jnp.int32, pair_shape, 2)
        col = lane & (chunk - 1) if pack > 1 else lane
        query_rows = jax.lax.broadcasted_iota(jnp.int32, (1, chunk, 1), 1)

        def _block_index(position: jax.Array, block_width: int) -> jax.Array:
            return position >> (block_width.bit_length() - 1)

        def _g_reference(block: int, offset: int) -> jax.Array:
            ref_rows = [
                jnp.broadcast_to(
                    g_cumsum[:, ref_row : ref_row + 1], (heads, block, key_dim)
                )
                for ref_row in range(offset, chunk, block)
            ]
            if len(ref_rows) == 1:
                return ref_rows[0]
            else:
                return jnp.concatenate(ref_rows, axis=1)

        level_sizes = [1]
        while level_sizes[-1] < chunk:
            level_sizes.append(min(level_sizes[-1] * BLOCKS_PER_LEVEL, chunk))
        operands = []
        for sub_chunk_size, block_size in itertools.pairwise(level_sizes):
            is_bottom_level = sub_chunk_size == 1
            if is_bottom_level:
                k_decayed_t = self.k_t_weight
            else:
                k_decayed = k * jnp.exp2(
                    _g_reference(sub_chunk_size, sub_chunk_size - 1) - g_cumsum
                )
                k_decayed_t = block_diag(
                    self.transposed(k_decayed).astype(bf16), chunk
                )
            query_sub_chunk_rows = _block_index(
                query_rows & (block_size - 1), sub_chunk_size
            )
            query_sub_chunk = _block_index(
                row & (block_size - 1), sub_chunk_size
            )
            key_sub_chunk = _block_index(col & (block_size - 1), sub_chunk_size)
            is_same_enclosing_block = _block_index(
                row, block_size
            ) == _block_index(col, block_size)
            num_sub_chunks = block_size // sub_chunk_size
            num_key_sub_chunks = (
                num_sub_chunks if is_bottom_level else num_sub_chunks - 1
            )
            for key_sub_chunk_idx in range(num_key_sub_chunks):
                is_valid_query_row = (
                    query_sub_chunk_rows >= key_sub_chunk_idx
                    if is_bottom_level
                    else query_sub_chunk_rows > key_sub_chunk_idx
                )
                is_pair_in_dot = (
                    is_same_enclosing_block
                    & (key_sub_chunk == key_sub_chunk_idx)
                    & (
                        query_sub_chunk >= key_sub_chunk_idx
                        if is_bottom_level
                        else query_sub_chunk > key_sub_chunk_idx
                    )
                )
                g_ref = _g_reference(
                    block_size, sub_chunk_size * (key_sub_chunk_idx + 1) - 1
                )
                decay = jnp.exp2(
                    jnp.where(is_valid_query_row, g_cumsum - g_ref, 0)
                )
                q_decayed = pack_lanes(
                    (q * decay)
                    .astype(bf16)
                    .reshape(self.groups, pack, chunk, -1)
                )
                k_beta_decayed = pack_lanes(
                    (k_beta * decay)
                    .astype(bf16)
                    .reshape(self.groups, pack, chunk, -1)
                )
                operands.append(
                    (q_decayed, k_beta_decayed, k_decayed_t, is_pair_in_dot)
                )
        return operands

    def kkt_qk(self, hi: int | None = None) -> None:
        """Emits Akk and Aqk of groups [done, hi) from the decayed operands."""
        lo = self.num_kkt_groups_done
        hi = self.groups if hi is None else hi
        if hi <= lo:
            return
        with profile_scope("kkt_qk"):
            if self.use_binary_banded:
                self._kkt_qk_binary_banded(lo, hi)
                self.num_kkt_groups_done = hi
                return
            for operand_idx, (
                q_decayed,
                k_beta_decayed,
                k_decayed_t,
                is_pair_in_dot,
            ) in enumerate(self.qk_kk_operands):
                akk_part, aqk_part = stacked_dots(
                    [k_beta_decayed[lo:hi], q_decayed[lo:hi]],
                    k_decayed_t[lo:hi],
                )
                akk_part = jnp.where(is_pair_in_dot, akk_part, 0)
                aqk_part = jnp.where(is_pair_in_dot, aqk_part, 0)
                if operand_idx == 0:
                    akk, aqk = akk_part, aqk_part
                else:
                    akk, aqk = akk + akk_part, aqk + aqk_part
            self.akk_parts.append(akk)
            self.aqk_parts.append(aqk)
            self.num_kkt_groups_done = hi

    def tinv(self, fill: Callable[[int, int], None] | None = None) -> None:
        """Inverts T = I + Akk and collects Aqk.

        fill(slot, num_slots) runs after each dot of the inversion chain.
        """
        self.kkt_qk()
        if self.use_binary_banded:
            self.q_decayed_bf16 = jnp.concatenate(
                self.q_decayed_bf16_parts, axis=0
            )
            self.decay_chunk_tables = _prep_mxu_col_tables(
                jnp.concatenate(self.decay_chunk_row_parts, axis=0),
                self.compute_dtype,
            )
            self.k_decayed_t = jnp.concatenate(self.k_decayed_t_parts, axis=0)
            self.uw_rhs = jnp.concatenate(self.uw_rhs_parts, axis=0)
        with profile_scope("kkt_gate"):
            # Note (david): Akk and Aqk arrive gated and lower triangular, so
            # only Akk's k_i . k_i diagonal gives way to T's unit diagonal.
            # Keep t_in in compute_dtype so invert_triangular_matrix preserves
            # f32 accumulation while still running MXU dots in bf16.
            akk_cat = jnp.concatenate(self.akk_parts, axis=0)
            t_in = jnp.where(
                self.is_diagonal,
                jnp.array(1, dtype=self.compute_dtype),
                akk_cat.astype(self.compute_dtype),
            )

        with profile_scope("tinv"):
            self.t_inv = invert_triangular_matrix(t_in, self.pack, fill).astype(
                jnp.bfloat16
            )

        with profile_scope("qk_gate"):
            if self.use_binary_banded:
                self.aqk = jnp.concatenate(self.aqk_parts, axis=0)
            else:
                self.aqk = (
                    jnp.concatenate(self.aqk_parts, axis=0)
                    .astype(self.compute_dtype)
                    .astype(jnp.bfloat16)
                )

    def value_head_slice(self, lo: int, hi: int) -> slice:
        """Value heads of head groups [lo, hi)."""
        return slice(lo * self.pack, hi * self.pack)

    def uw(self, lo: int, hi: int) -> None:
        """u = T^-1 (v beta) and w = T^-1 (k beta exp(G)) of groups [lo, hi)."""
        with profile_scope("uw"):
            uw_concat = dot_per_block(
                self.t_inv[lo:hi],
                self.uw_rhs[self.value_head_slice(lo, hi)],
                self.chunk,
            ).astype(self.compute_dtype)
            self.uw_parts[(lo, hi)] = jnp.split(
                uw_concat, [self.cfg.v_head_dim], axis=-1
            )

    def state(
        self,
        state_prev: jax.Array | Callable[[int, int], jax.Array],
        lo: int,
        hi: int,
    ) -> None:
        """Reads the incoming state S for groups [lo, hi), after their uw.

        state_prev may be a full [num_v_heads, d_k, d_v] array or a lazy slice
        loader (head_start, num_heads) -> [num_heads, d_k, d_v] so incoming
        state is not loaded and spilled before kkt_qk / tinv finish.
        """
        bf16 = jnp.bfloat16
        head_slice = self.value_head_slice(lo, hi)
        if callable(state_prev):
            state_slice = state_prev(lo * self.pack, (hi - lo) * self.pack)
        else:
            state_slice = state_prev[head_slice]
        self.state_prev_parts[(lo, hi)] = state_slice
        with profile_scope("state"):
            u, w = self.uw_parts[(lo, hi)]
            # Note (david): only the MXU copy of S is bf16; state_out decays the
            # original S.
            state_reads = batched_matmul(
                jnp.concatenate(
                    [w.astype(bf16), self.q_decayed_bf16[head_slice]], axis=1
                ),
                state_slice.astype(bf16),
            )
            w_state, out_inter = jnp.split(state_reads, 2, axis=1)
            v_new_f32 = u - w_state.astype(self.compute_dtype)
            if self.qk_diag_repeat is not None:
                out_inter = out_inter + self.qk_diag_repeat[head_slice].astype(
                    out_inter.dtype
                ) * v_new_f32.astype(out_inter.dtype)
            v_new = v_new_f32.astype(bf16)
            self.state_read_parts[(lo, hi)] = (out_inter, v_new)

    def state_out(
        self,
        lo: int,
        hi: int,
        on_final_state: Callable[[int, jax.Array], None] | None = None,
    ) -> None:
        """Outgoing state and output of groups [lo, hi), after their state.

        S_out = exp(G_last) S + sum_j (k_j exp(G_last - G_j))^T v_new_j, with
        exp(G_last) per key row, and out_i = out_inter_i
        + sum_{j <= i} Aqk[i, j] v_new_j.
        """
        with profile_scope("state_out"):
            out_inter, v_new = self.state_read_parts[(lo, hi)]
            k_decayed_t = self.k_decayed_t[lo:hi]
            aqk_operand = self.aqk[lo:hi]
            # Note (david): both dots take the weight v_new, so they run as one
            # dot with a stacked LHS against blockdiag(v_new_h), pushing the
            # pack's weights once rather than once per head. A head is a whole
            # vreg wide, so the block diagonal is a lane-tile concat with zeros
            # (vreg naming) rather than block_diag's selects.
            v_new_per_head = v_new.reshape(hi - lo, self.pack, self.chunk, -1)
            zeros = jnp.zeros_like(v_new_per_head[:, 0])
            v_new_block_diag = jnp.concatenate(
                [
                    jnp.concatenate(
                        [zeros] * i
                        + [v_new_per_head[:, i]]
                        + [zeros] * (self.pack - 1 - i),
                        axis=-1,
                    )
                    for i in range(self.pack)
                ],
                axis=1,
            )
            state_update, out_intra = stacked_dots(
                [k_decayed_t, aqk_operand], v_new_block_diag
            )
            d_v = self.cfg.v_head_dim
            h_start = lo * self.pack
            h_end = hi * self.pack
            decay_chunk = jnp.stack(
                [
                    _mxu_col_bcast(
                        self.decay_chunk_tables[h // MXU_COL_BLOCK],
                        h % MXU_COL_BLOCK,
                        d_v,
                        self.compute_dtype,
                    )
                    for h in range(h_start, h_end)
                ],
                axis=0,
            )
            state = self.state_prev_parts[
                (lo, hi)
            ] * decay_chunk + unpack_lanes(state_update, self.pack)
            out = out_inter + unpack_lanes(out_intra, self.pack)
            if on_final_state is not None:
                on_final_state(h_start, state)
                self.out_parts[(lo, hi)] = (out, None)  # type: ignore[assignment]
            else:
                self.out_parts[(lo, hi)] = (out, state)


def run_pipelined(
    chunks: list[ChunkKDA | Callable[[], ChunkKDA]],
    state_prev: jax.Array | Callable[[int, int], jax.Array],
    on_chunk_out: Callable[[int, jax.Array], None] | None = None,
    on_final_state: Callable[[int, jax.Array], None] | None = None,
) -> tuple[list[jax.Array], jax.Array | None]:
    """Runs consecutive chunks of one sequence with their phases interleaved.

    Entries of `chunks` may be ChunkKDA instances or zero-arg factories built
    lazily just before their kkt_qk phase. `state_prev` may be a lazy slice
    loader (head_start, num_heads) -> state_slice so incoming state is not
    loaded until chunk 0's state phase. When `on_final_state` is given, the
    last chunk writes each head-group slice directly without materializing the
    full outgoing state in registers.
    """
    chunk_outputs: list[jax.Array] = []
    state_carry: jax.Array | Callable[[int, int], jax.Array] | None = state_prev
    resolved: list[ChunkKDA | None] = [
        c if isinstance(c, ChunkKDA) else None for c in chunks
    ]

    def _get_chunk(idx: int) -> ChunkKDA:
        ch = resolved[idx]
        if ch is None:
            factory = chunks[idx]
            assert callable(factory)
            ch = factory()
            resolved[idx] = ch
        return ch

    num_chunks = len(chunks)

    def _build_state_steps(
        chunk: ChunkKDA, chunk_idx: int, num_slots: int
    ) -> list[Callable[[], None]]:
        num_pieces = max(1, num_slots // NUM_STATE_PHASES)
        group_bounds = sorted({
            piece * chunk.groups // num_pieces
            for piece in range(num_pieces + 1)
        })
        group_ranges = list(itertools.pairwise(group_bounds))
        is_last = chunk_idx == num_chunks - 1
        final_cb = on_final_state if is_last else None
        # Order state steps depth-first per piece (uw -> state -> state_out)
        # so u, w, v_new, and state_prev are consumed immediately instead of
        # spilling across sibling head-group pieces while keeping the exact
        # same tinv gap-filling schedule.
        assert state_carry is not None
        state_steps: list[Callable[[], None]] = []
        for lo, hi in group_ranges:
            state_steps.append(functools.partial(chunk.uw, lo, hi))
            state_steps.append(
                functools.partial(chunk.state, state_carry, lo, hi)
            )
            state_steps.append(
                functools.partial(chunk.state_out, lo, hi, final_cb)
            )

        def _finish_chunk() -> None:
            nonlocal state_carry
            done_ranges = sorted(chunk.out_parts)
            assert (
                sum(hi - lo for lo, hi in done_ranges) == chunk.groups
            ), done_ranges
            chunk_out = jnp.concatenate(
                [
                    chunk.out_parts[group_range][0]
                    for group_range in done_ranges
                ],
                axis=0,
            )
            if on_chunk_out is not None:
                on_chunk_out(chunk_idx, chunk_out)
            else:
                chunk_outputs.append(chunk_out)
            if final_cb is not None:
                state_carry = None
            else:
                state_carry = jnp.concatenate(
                    [
                        chunk.out_parts[group_range][1]
                        for group_range in done_ranges
                    ],
                    axis=0,
                )

        return state_steps + [_finish_chunk]

    _get_chunk(0).kkt_qk()
    for chunk_idx in range(num_chunks):
        chunk = _get_chunk(chunk_idx)
        previous_chunk = _get_chunk(chunk_idx - 1) if chunk_idx > 0 else None
        has_next = chunk_idx + 1 < num_chunks
        pending_state_steps: list[Callable[[], None]] | None = None
        pending_kkt_groups: list[int] = []

        # Note (david): tinv calls _fill synchronously within this iteration,
        # so closing over this iteration's chunks is safe.
        def _fill(slot: int, num_slots: int) -> None:
            # pylint: disable=cell-var-from-loop
            nonlocal pending_state_steps, pending_kkt_groups
            # Note (david): the chain reports its gap count only at slot 0, so
            # both queues are sized, and the incoming state bound, there.
            if slot == 0:
                if previous_chunk is None:
                    pending_state_steps = []
                else:
                    pending_state_steps = _build_state_steps(
                        previous_chunk, chunk_idx - 1, num_slots
                    )
                if has_next and num_slots > 1:
                    next_groups = _get_chunk(chunk_idx + 1).groups
                    pending_kkt_groups = sorted({
                        piece * next_groups // (num_slots - 1)
                        for piece in range(num_slots)
                    })[1:]
                else:
                    pending_kkt_groups = []
            if pending_state_steps:
                pending_state_steps.pop(0)()
            if pending_kkt_groups:
                _get_chunk(chunk_idx + 1).kkt_qk(pending_kkt_groups.pop(0))

        chunk.tinv(_fill)
        # Note (david): a chain without gaps never calls _fill, so the previous
        # chunk's state chain runs here in full.
        if pending_state_steps is not None:
            remaining_state_steps = pending_state_steps
        elif previous_chunk is not None:
            remaining_state_steps = _build_state_steps(
                previous_chunk, chunk_idx - 1, NUM_STATE_PHASES
            )
        else:
            remaining_state_steps = []
        for step in remaining_state_steps:
            step()
        if has_next:
            _get_chunk(chunk_idx + 1).kkt_qk()
    for step in _build_state_steps(
        _get_chunk(num_chunks - 1), num_chunks - 1, NUM_STATE_PHASES
    ):
        step()
    return chunk_outputs, state_carry


def chunked_kda(
    row_lo: jax.Array,
    row_hi: jax.Array,
    q_chunked: jax.Array,
    k_chunked: jax.Array,
    v_chunked: jax.Array,
    b_chunked: jax.Array,
    g_chunked: jax.Array,
    state_prev: jax.Array,
    a_log: jax.Array,
    dt_bias: jax.Array,
    cfg: config.KDAConfig,
    exp_a_log: jax.Array | None = None,
) -> tuple[jax.Array, jax.Array]:
    """Chunked KDA over [seq, num_heads, chunk, head_dim] inputs.

    Returns out [seq, chunk, num_v_heads * v_head_dim] and the final state
    [seq, 1, num_v_heads, kq_head_dim, v_head_dim], laid out like one
    recurrent checkpoint. Only the final state is produced, so this path is
    never taken when a sequence needs more than one checkpoint.
    """
    q, k, v, g, beta = prepare_chunk(
        row_lo,
        row_hi,
        q_chunked,
        k_chunked,
        v_chunked,
        b_chunked,
        g_chunked,
        a_log,
        dt_bias,
        cfg,
        exp_a_log=exp_a_log,
    )

    seq_outs = []
    seq_states = []
    for seq_idx in range(cfg.seq_tile_size):
        with profile_scope("kda"):
            chunk = ChunkKDA(
                q[seq_idx],
                k[seq_idx],
                v[seq_idx],
                g[seq_idx],
                beta[seq_idx],
                cfg,
            )
            chunk_outputs, state = run_pipelined([chunk], state_prev[seq_idx])
        seq_outs.append(pack_out(chunk_outputs[0], cfg))
        seq_states.append(state)
    return (
        jnp.stack(seq_outs, axis=0),
        jnp.stack(seq_states, axis=0)[:, jnp.newaxis],
    )


def recurrent_kda_per_seq(
    q_token: jax.Array,
    k_token: jax.Array,
    k_token_t: jax.Array,
    v_token: jax.Array,
    decay: jax.Array,
    beta: jax.Array,
    state_prev: jax.Array,
    cfg: config.KDAConfig,
) -> tuple[jax.Array, jax.Array]:
    """Recurrent KDA over one sequence, one token at a time.

    q_token and k_token are [num_kq_heads, chunk, 1, kq_head_dim], k_token_t
    [num_kq_heads, chunk, kq_head_dim, 1], v_token [num_v_heads, chunk, 1,
    v_head_dim], decay (the exp of the per-key-channel log decay)
    [num_v_heads, chunk, kq_head_dim, 1], beta [num_v_heads, chunk, 1, 1], and
    state_prev [num_v_heads, kq_head_dim, v_head_dim]. Returns out [chunk,
    num_v_heads * v_head_dim] and the post-token states of the last
    cfg.window_size positions, [window_size, num_v_heads, kq_head_dim,
    v_head_dim].
    """
    token_outs = []
    window_states = []
    state = state_prev
    for token_idx in range(cfg.compute_chunk_size):
        q_curr = jnp.repeat(q_token[:, token_idx], cfg.v_per_kq_head, axis=0)
        k_curr = jnp.repeat(k_token[:, token_idx], cfg.v_per_kq_head, axis=0)
        v_curr = v_token[:, token_idx]
        k_curr_t = jnp.repeat(
            k_token_t[:, token_idx], cfg.v_per_kq_head, axis=0
        )
        beta_curr = beta[:, token_idx]
        decay_curr = decay[:, token_idx]

        state_decayed = state * decay_curr
        v_pred = batched_matmul(k_curr, state_decayed).astype(
            cfg.dtypes.compute
        )
        v_new = beta_curr * (v_curr - v_pred)
        # Note (david): the outer product with k_curr_t expands the operand by
        # kq_head_dim, so it comes as late as possible.
        state = state_decayed + k_curr_t * v_new
        out = batched_matmul(q_curr, state).astype(cfg.dtypes.compute)
        token_outs.append(pack_out(out, cfg))
        # Note (david): the caller masks rows past real_sizes, so the state
        # stops changing there and trailing checkpoints repeat the last real
        # token's state; the compiler drops the unkept positions' states.
        if token_idx >= cfg.compute_chunk_size - cfg.window_size:
            window_states.append(state)

    return jnp.concatenate(token_outs, axis=0), jnp.stack(window_states, axis=0)


MXU_COL_BLOCK = BF16_TILE_ROWS


def _prep_mxu_col_tables(
    rows: jax.Array, compute_dtype: jnp.dtype
) -> list[jax.Array]:
    """Prepare transposed bf16 tables for row-to-col broadcast on MXU.

    rows is [num_heads, d_k]. In f32 compute mode, splits each value into 2
    bf16 terms (16-bit mantissa, ~3e-5 relative accuracy) and transposes blocks
    of 16 heads into [d_k, 32] bf16; in bf16 mode, transposes [d_k, 16] bf16.
    """
    block = MXU_COL_BLOCK
    num_heads = rows.shape[0]
    is_bf16 = jnp.dtype(compute_dtype) == jnp.bfloat16
    rows_f32 = rows.astype(jnp.float32)
    tables = []
    for h0 in range(0, num_heads, block):
        chunk = rows_f32[h0 : min(h0 + block, num_heads)]
        pad = block - chunk.shape[0]
        if pad:
            chunk = jnp.pad(chunk, ((0, pad), (0, 0)))
        if is_bf16:
            tables.append(jnp.transpose(chunk.astype(jnp.bfloat16)))
        else:
            c0 = chunk.astype(jnp.bfloat16)
            c1 = (chunk - c0.astype(jnp.float32)).astype(jnp.bfloat16)
            tables.append(jnp.transpose(jnp.concatenate([c0, c1], axis=0)))
    return tables


def _mxu_col_bcast(
    table: jax.Array,
    local_head: int,
    d_v: int,
    compute_dtype: jnp.dtype,
) -> jax.Array:
    """Broadcast head local_head of table to [d_k, d_v] via one MXU dot."""
    block = MXU_COL_BLOCK
    idx = jax.lax.broadcasted_iota(jnp.int32, (block, 1), 0)
    m = (idx == local_head).astype(jnp.bfloat16)
    if jnp.dtype(compute_dtype) == jnp.bfloat16:
        mask = jnp.broadcast_to(m, (block, d_v))
    else:
        mask = jnp.broadcast_to(
            jnp.concatenate([m, m], axis=0), (2 * block, d_v)
        )
    return jax.lax.dot(table, mask, preferred_element_type=jnp.float32).astype(
        compute_dtype
    )


def _xlu_bf16_col(row_1xdk: jax.Array, d_v: int) -> jax.Array:
    """Broadcast [1, d_k] along columns to [d_k, d_v] bf16 via XLU transpose.

    Uses half the VREGs and XLU ops of an f32 transpose (8 VREGs for 128x128),
    allowing XLU k-column broadcasts to overlap 100% with 256-col MXU decay
    broadcasts on TPU v7x.
    """
    return jnp.transpose(
        jnp.broadcast_to(
            row_1xdk.astype(jnp.bfloat16), (d_v, row_1xdk.shape[-1])
        )
    )


def _wide_state_reads(
    queries: list[jax.Array] | jax.Array,
    load_state_bf16: Callable[[int], jax.Array],
    num_heads: int,
    d_k: int,
    d_v: int,
    out_dtype: jnp.dtype,
) -> list[jax.Array]:
    """Compute [M, d_k] @ [d_k, d_v] for each head, packing 4 heads into
    [4*M, 2*d_k] @ [2*d_k, 2*d_v] or 2 heads into [2*M, d_k] @ [d_k, 2*d_v]
    on TPU v7x's 256x256 MXU (halving vmatpush/vmatprep and cutting vmatmul
    by 2x-4x with bit-identical math)."""
    q0 = queries[0]
    m_rows = q0.shape[0]
    tpu_info = pltpu.get_tpu_info()
    wide_cols = tpu_info.mxu_column_size >= 2 * d_v
    if (
        wide_cols
        and tpu_info.generation >= 7
        and 2 * d_k <= 256
        and 4 * m_rows <= BF16_TILE_ROWS
        and num_heads % 4 == 0
    ):
        zeros = jnp.zeros((m_rows, d_k), q0.dtype)
        outs: list[jax.Array] = []
        for h in range(0, num_heads, 4):
            lhs = jnp.concatenate(
                [
                    jnp.concatenate([queries[h], zeros], axis=1),
                    jnp.concatenate([queries[h + 1], zeros], axis=1),
                    jnp.concatenate([zeros, queries[h + 2]], axis=1),
                    jnp.concatenate([zeros, queries[h + 3]], axis=1),
                ],
                axis=0,
            )
            top = jnp.concatenate(
                [load_state_bf16(h), load_state_bf16(h + 1)], axis=1
            )
            bot = jnp.concatenate(
                [load_state_bf16(h + 2), load_state_bf16(h + 3)], axis=1
            )
            rhs = jnp.concatenate([top, bot], axis=0)
            r = jax.lax.dot(
                lhs, rhs, preferred_element_type=jnp.float32
            ).astype(out_dtype)
            outs.append(r[0:m_rows, :d_v])
            outs.append(r[m_rows : 2 * m_rows, d_v:])
            outs.append(r[2 * m_rows : 3 * m_rows, :d_v])
            outs.append(r[3 * m_rows : 4 * m_rows, d_v:])
        return outs
    if wide_cols and 2 * m_rows <= BF16_TILE_ROWS and num_heads % 2 == 0:
        outs = []
        for h in range(0, num_heads, 2):
            lhs = jnp.concatenate([queries[h], queries[h + 1]], axis=0)
            rhs = jnp.concatenate(
                [load_state_bf16(h), load_state_bf16(h + 1)], axis=1
            )
            r = jax.lax.dot(
                lhs, rhs, preferred_element_type=jnp.float32
            ).astype(out_dtype)
            outs.append(r[0:m_rows, :d_v])
            outs.append(r[m_rows : 2 * m_rows, d_v:])
        return outs
    return [
        jax.lax.dot(
            queries[h], load_state_bf16(h), preferred_element_type=jnp.float32
        ).astype(out_dtype)
        for h in range(num_heads)
    ]


def _mxu_col_bcast_pair(
    table: jax.Array,
    head_a: int,
    head_b: int,
    d_v: int,
    compute_dtype: jnp.dtype,
) -> tuple[jax.Array, jax.Array]:
    """Broadcast two heads from table to two [rows, d_v] arrays in ONE
    [rows, 2*block] @ [2*block, 2*d_v] MXU dot (v7x's 256-col MXU).
    """
    block = MXU_COL_BLOCK
    idx = jax.lax.broadcasted_iota(jnp.int32, (block, 1), 0)
    ma = jnp.broadcast_to((idx == head_a).astype(jnp.bfloat16), (block, d_v))
    mb = jnp.broadcast_to((idx == head_b).astype(jnp.bfloat16), (block, d_v))
    m_pair = jnp.concatenate([ma, mb], axis=-1)
    if jnp.dtype(compute_dtype) == jnp.bfloat16:
        mask = m_pair
    else:
        mask = jnp.concatenate([m_pair, m_pair], axis=0)
    both = jax.lax.dot(table, mask, preferred_element_type=jnp.float32).astype(
        compute_dtype
    )
    return both[:, :d_v], both[:, d_v:]


def recurrent_kda_single_token(
    is_real: jax.Array,
    qkv_act: jax.Array,
    g_row: jax.Array,
    b_row: jax.Array,
    state_in_ref: jax.Ref,
    state_out_ref: jax.Ref,
    has_initial_state: jax.Array | None,
    a_log: jax.Array,
    dt_bias: jax.Array,
    cfg: config.KDAConfig,
    on_out: Callable[[jax.Array], None] | None = None,
) -> jax.Array:
    """Single-token streaming recurrent KDA for one sequence.

    qkv_act is [1, dim_size] post-conv/silu, g_row is [1, n_v * d_k],
    b_row is [1, aligned_num_v_heads], a_log and dt_bias are [n_v, d_k].
    Reads each head from state_in_ref[h] (zeroing when has_initial_state is
    not None and False) and writes directly to state_out_ref[h]. Returns
    out [1, v_dim_size].
    """
    assert not cfg.split_checkpoint
    compute = cfg.dtypes.compute
    num_kq_heads = cfg.num_kq_heads
    num_v_heads = cfg.num_v_heads
    v_per_kq = cfg.v_per_kq_head
    d_k = cfg.kq_head_dim
    d_v = cfg.v_head_dim
    rec_out_dtype = state_out_ref.dtype

    k_offset = num_kq_heads * d_k
    v_offset = 2 * k_offset
    q_raw = jnp.concatenate(
        [qkv_act[:, h * d_k : (h + 1) * d_k] for h in range(num_kq_heads)],
        axis=0,
    )
    k_raw = jnp.concatenate(
        [
            qkv_act[:, k_offset + h * d_k : k_offset + (h + 1) * d_k]
            for h in range(num_kq_heads)
        ],
        axis=0,
    )
    v_raw = jnp.concatenate(
        [
            qkv_act[:, v_offset + h * d_v : v_offset + (h + 1) * d_v]
            for h in range(num_v_heads)
        ],
        axis=0,
    )
    g_raw = jnp.concatenate(
        [g_row[:, h * d_k : (h + 1) * d_k] for h in range(num_v_heads)],
        axis=0,
    )

    q = jnp.where(is_real, q_raw.astype(compute), 0)
    k = jnp.where(is_real, k_raw.astype(compute), 0)
    v = jnp.where(is_real, v_raw.astype(compute), 0)

    b_cast = b_row.astype(compute)
    beta = b_cast if cfg.beta_is_activated else sigmoid(b_cast)
    beta = jnp.where(is_real, beta, 0)
    beta_col = beta_to_col(beta[None], num_v_heads)

    g = log_decay(
        g_raw.astype(compute),
        a_log.astype(compute),
        dt_bias.astype(compute),
        cfg.lower_bound,
        base2=True,
    )
    # Note (david): pad rows get log decay 0, a decay of exp2(0) = 1, so they
    # carry the previous state through unchanged.
    g = jnp.where(is_real, g, 0)
    decay = jnp.exp2(g).astype(compute)

    q = l2_norm(q, scale=d_k**-0.5)
    k = l2_norm(k)
    q_dot_k_kq = jnp.sum(q * k, axis=-1, keepdims=True)

    zero_state_bf16 = (
        None
        if has_initial_state is None
        else jnp.zeros((d_k, d_v), jnp.bfloat16)
    )
    # Phase 1: stream all state reads first (zero spills; 256-col MXU pair
    # packing on v7x halves weight pushes while keeping only 2 heads = 16 VREGs
    # live), compute v_new and out per pair, and write out immediately via
    # on_out so q, v, beta, and out die before Phase 2.
    tpu_info = pltpu.get_tpu_info()
    use_wide_p1 = tpu_info.mxu_column_size >= 2 * d_v and num_v_heads % 2 == 0

    def _load_state_bf16(h: int) -> jax.Array:
        s_bf16 = state_in_ref[h].astype(jnp.bfloat16)
        return (
            s_bf16
            if has_initial_state is None
            else jnp.where(has_initial_state, s_bf16, zero_state_bf16)
        )

    head_outs: list[jax.Array] = []
    v_news_list: list[jax.Array] = []
    if use_wide_p1:
        for h0 in range(0, num_v_heads, 2):
            h1 = h0 + 1
            hq0, hq1 = h0 // v_per_kq, h1 // v_per_kq
            d0, d1 = decay[h0 : h0 + 1], decay[h1 : h1 + 1]
            kq0 = jnp.concatenate(
                [k[hq0 : hq0 + 1] * d0, q[hq0 : hq0 + 1] * d0], axis=0
            ).astype(jnp.bfloat16)
            kq1 = jnp.concatenate(
                [k[hq1 : hq1 + 1] * d1, q[hq1 : hq1 + 1] * d1], axis=0
            ).astype(jnp.bfloat16)
            lhs = jnp.concatenate([kq0, kq1], axis=0)
            rhs = jnp.concatenate(
                [_load_state_bf16(h0), _load_state_bf16(h1)], axis=1
            )
            r = jax.lax.dot(
                lhs, rhs, preferred_element_type=jnp.float32
            ).astype(compute)
            r0, r1 = r[:2, :d_v], r[2:, d_v:]
            vn0 = beta_col[h0] * (v[h0 : h0 + 1] - r0[0:1])
            vn1 = beta_col[h1] * (v[h1 : h1 + 1] - r1[0:1])
            v_news_list.extend([vn0, vn1])
            head_outs.append(r0[1:2] + q_dot_k_kq[hq0 : hq0 + 1] * vn0)
            head_outs.append(r1[1:2] + q_dot_k_kq[hq1 : hq1 + 1] * vn1)
    else:
        for hq in range(num_kq_heads):
            k_curr = k[hq : hq + 1]
            q_curr = q[hq : hq + 1]
            qdk = q_dot_k_kq[hq : hq + 1]
            for g_idx in range(v_per_kq):
                h = hq * v_per_kq + g_idx
                d_row = decay[h : h + 1]
                kq_dec = jnp.concatenate(
                    [k_curr * d_row, q_curr * d_row], axis=0
                ).astype(jnp.bfloat16)
                reads = jax.lax.dot(
                    kq_dec,
                    _load_state_bf16(h),
                    preferred_element_type=jnp.float32,
                ).astype(compute)
                v_new = beta_col[h] * (v[h : h + 1] - reads[0:1])
                v_news_list.append(v_new)
                head_outs.append(reads[1:2] + qdk * v_new)

    out_packed = jnp.concatenate(head_outs, axis=-1)
    if on_out is not None:
        on_out(out_packed)

    # Phase 2: update each head's state in 64-row halves (8 VREGs each) so
    # operands fit inside the 32-VREG file with near-zero spills. On TPU v7x
    # (256-col MXU + dual XLU), overlap XLU bf16 k-column broadcasts with
    # 256-col MXU paired decay broadcasts (cutting Phase 2 MXU cycles by 33%-50%
    # while keeping full 2-bf16 decay accuracy).
    use_wide_mxu = tpu_info.mxu_column_size >= 2 * d_v
    use_hybrid_xlu_mxu = (
        use_wide_mxu and d_k % BF16_TILE_ROWS == 0 and d_v % NUM_LANES == 0
    )
    row_step = 64 if (d_k >= 128 and d_k % 64 == 0) else d_k
    state_dtype = jnp.promote_types(state_in_ref.dtype, compute)
    zero_slice = (
        None
        if has_initial_state is None
        else jnp.zeros((row_step, d_v), state_dtype)
    )

    def _load_state_sl(h: int, row_sl: slice) -> jax.Array:
        hbm_slice = state_in_ref[h, row_sl].astype(state_dtype)
        return (
            hbm_slice
            if has_initial_state is None
            else jnp.where(has_initial_state, hbm_slice, zero_slice)
        )

    if use_hybrid_xlu_mxu and v_per_kq % 2 == 0:
        d_tables = _prep_mxu_col_tables(decay, compute)
        for hq in range(num_kq_heads):
            kc_b = _xlu_bf16_col(k[hq : hq + 1], d_v)
            for g_idx in range(0, v_per_kq, 2):
                h0 = hq * v_per_kq + g_idx
                d_blk, d_loc = divmod(h0, MXU_COL_BLOCK)
                for row_lo in range(0, d_k, row_step):
                    row_sl = slice(row_lo, row_lo + row_step)
                    dc0, dc1 = _mxu_col_bcast_pair(
                        d_tables[d_blk][row_sl],
                        d_loc,
                        d_loc + 1,
                        d_v,
                        compute,
                    )
                    kcs = kc_b[row_sl].astype(compute)
                    state_out_ref[h0, row_sl] = (
                        _load_state_sl(h0, row_sl) * dc0 + kcs * v_news_list[h0]
                    ).astype(rec_out_dtype)
                    state_out_ref[h0 + 1, row_sl] = (
                        _load_state_sl(h0 + 1, row_sl) * dc1
                        + kcs * v_news_list[h0 + 1]
                    ).astype(rec_out_dtype)
    elif use_hybrid_xlu_mxu and v_per_kq == 1 and num_v_heads % 2 == 0:
        d_tables = _prep_mxu_col_tables(decay, compute)
        for hq in range(0, num_kq_heads, 2):
            kc0_b = _xlu_bf16_col(k[hq : hq + 1], d_v)
            kc1_b = _xlu_bf16_col(k[hq + 1 : hq + 2], d_v)
            d_blk, d_loc = divmod(hq, MXU_COL_BLOCK)
            for row_lo in range(0, d_k, row_step):
                row_sl = slice(row_lo, row_lo + row_step)
                dc0, dc1 = _mxu_col_bcast_pair(
                    d_tables[d_blk][row_sl], d_loc, d_loc + 1, d_v, compute
                )
                state_out_ref[hq, row_sl] = (
                    _load_state_sl(hq, row_sl) * dc0
                    + kc0_b[row_sl].astype(compute) * v_news_list[hq]
                ).astype(rec_out_dtype)
                state_out_ref[hq + 1, row_sl] = (
                    _load_state_sl(hq + 1, row_sl) * dc1
                    + kc1_b[row_sl].astype(compute) * v_news_list[hq + 1]
                ).astype(rec_out_dtype)
    elif (
        use_wide_mxu and (v_per_kq + 1) <= MXU_COL_BLOCK and v_per_kq in (1, 2)
    ):
        v_news = v_news_list
        rows_per_hq = v_per_kq + 1
        hqs_per_tbl = MXU_COL_BLOCK // rows_per_hq
        for hq_base in range(0, num_kq_heads, hqs_per_tbl):
            hq_end = min(hq_base + hqs_per_tbl, num_kq_heads)
            tbl_rows = []
            for hq in range(hq_base, hq_end):
                tbl_rows.append(k[hq : hq + 1])
                tbl_rows.append(decay[hq * v_per_kq : (hq + 1) * v_per_kq])
            dk_tbl = _prep_mxu_col_tables(
                jnp.concatenate(tbl_rows, axis=0), compute
            )[0]
            for row_lo in range(0, d_k, row_step):
                row_sl = slice(row_lo, row_lo + row_step)
                tbl_sl = dk_tbl[row_sl]
                if v_per_kq == 1:
                    for hq in range(hq_base, hq_end):
                        off = (hq - hq_base) * 2
                        kc, dc = _mxu_col_bcast_pair(
                            tbl_sl, off, off + 1, d_v, compute
                        )
                        state_out_ref[hq, row_sl] = (
                            _load_state_sl(hq, row_sl) * dc + kc * v_news[hq]
                        ).astype(rec_out_dtype)
                else:
                    hq = hq_base
                    while hq + 1 < hq_end:
                        off0 = (hq - hq_base) * 3
                        off1 = off0 + 3
                        h00, h01 = 2 * hq, 2 * hq + 1
                        h10, h11 = 2 * (hq + 1), 2 * (hq + 1) + 1
                        kc0, dc00 = _mxu_col_bcast_pair(
                            tbl_sl, off0, off0 + 1, d_v, compute
                        )
                        state_out_ref[h00, row_sl] = (
                            _load_state_sl(h00, row_sl) * dc00
                            + kc0 * v_news[h00]
                        ).astype(rec_out_dtype)
                        dc01, kc1 = _mxu_col_bcast_pair(
                            tbl_sl, off0 + 2, off1, d_v, compute
                        )
                        state_out_ref[h01, row_sl] = (
                            _load_state_sl(h01, row_sl) * dc01
                            + kc0 * v_news[h01]
                        ).astype(rec_out_dtype)
                        dc10, dc11 = _mxu_col_bcast_pair(
                            tbl_sl, off1 + 1, off1 + 2, d_v, compute
                        )
                        state_out_ref[h10, row_sl] = (
                            _load_state_sl(h10, row_sl) * dc10
                            + kc1 * v_news[h10]
                        ).astype(rec_out_dtype)
                        state_out_ref[h11, row_sl] = (
                            _load_state_sl(h11, row_sl) * dc11
                            + kc1 * v_news[h11]
                        ).astype(rec_out_dtype)
                        hq += 2
                    if hq < hq_end:
                        off0 = (hq - hq_base) * 3
                        h00, h01 = 2 * hq, 2 * hq + 1
                        kc0, dc00 = _mxu_col_bcast_pair(
                            tbl_sl, off0, off0 + 1, d_v, compute
                        )
                        state_out_ref[h00, row_sl] = (
                            _load_state_sl(h00, row_sl) * dc00
                            + kc0 * v_news[h00]
                        ).astype(rec_out_dtype)
                        dc01 = _mxu_col_bcast(tbl_sl, off0 + 2, d_v, compute)
                        state_out_ref[h01, row_sl] = (
                            _load_state_sl(h01, row_sl) * dc01
                            + kc0 * v_news[h01]
                        ).astype(rec_out_dtype)
    else:
        v_news = v_news_list
        d_tables = _prep_mxu_col_tables(decay, compute)
        k_tables = _prep_mxu_col_tables(k, compute)
        for hq in range(num_kq_heads):
            k_blk, k_loc = divmod(hq, MXU_COL_BLOCK)
            for row_lo in range(0, d_k, row_step):
                row_sl = slice(row_lo, row_lo + row_step)
                kc = _mxu_col_bcast(
                    k_tables[k_blk][row_sl], k_loc, d_v, compute
                )
                for g_idx in range(v_per_kq):
                    h = hq * v_per_kq + g_idx
                    state_sl = _load_state_sl(h, row_sl)
                    d_blk, d_loc = divmod(h, MXU_COL_BLOCK)
                    dc = _mxu_col_bcast(
                        d_tables[d_blk][row_sl], d_loc, d_v, compute
                    )
                    state_out_ref[h, row_sl] = (
                        state_sl * dc + kc * v_news[h]
                    ).astype(rec_out_dtype)

    return out_packed


def recurrent_kda_single_seq(
    real_size: jax.Array,
    qkv_out: jax.Array,
    g_in: jax.Array,
    b_rows: jax.Array,
    recurrent_in_seq_ref: jax.Ref,
    recurrent_out_seq_ref: jax.Ref,
    has_initial_state: jax.Array,
    a_log: jax.Array,
    dt_bias: jax.Array,
    exp_a_log: jax.Array,
    cfg: config.KDAConfig,
    on_out: Callable[[jax.Array], None] | None = None,
) -> jax.Array:
    """Streaming recurrent KDA for one sequence inside a BATCHED fori_loop.

    qkv_out is [chunk, dim_size] post-conv/silu, g_in is [chunk, n_v * d_k],
    b_rows is [chunk, aligned_num_v_heads]. Streams recurrent_in_seq_ref[h]
    in GQA groups and writes each window checkpoint directly to
    recurrent_out_seq_ref[w_pos, h], using a single stacked [k*d; q*d] @ S MXU
    read per token and 3-split bf16 MXU row-to-col broadcasts (near-zero XLU,
    exact f32). Returns out [chunk, v_dim_size].
    """
    assert not cfg.split_checkpoint
    compute = cfg.dtypes.compute
    mask_dtype = get_mask_dtype(compute)
    chunk = cfg.compute_chunk_size
    num_kq_heads = cfg.num_kq_heads
    num_v_heads = cfg.num_v_heads
    v_per_kq = cfg.v_per_kq_head
    d_k = cfg.kq_head_dim
    d_v = cfg.v_head_dim
    rec_out_dtype = recurrent_out_seq_ref.dtype

    k_offset = num_kq_heads * d_k
    v_offset = 2 * k_offset
    q_raw = jnp.stack(
        [qkv_out[:, h * d_k : (h + 1) * d_k] for h in range(num_kq_heads)],
        axis=0,
    )
    k_raw = jnp.stack(
        [
            qkv_out[:, k_offset + h * d_k : k_offset + (h + 1) * d_k]
            for h in range(num_kq_heads)
        ],
        axis=0,
    )
    v_raw = jnp.stack(
        [
            qkv_out[:, v_offset + h * d_v : v_offset + (h + 1) * d_v]
            for h in range(num_v_heads)
        ],
        axis=0,
    )
    g_raw = jnp.stack(
        [g_in[:, h * d_k : (h + 1) * d_k] for h in range(num_v_heads)],
        axis=0,
    )

    token_iota = jax.lax.broadcasted_iota(mask_dtype, (1, chunk, 1), 1)
    is_real_token = token_iota < real_size.astype(mask_dtype)

    q = jnp.where(is_real_token, q_raw.astype(compute), 0)
    k = jnp.where(is_real_token, k_raw.astype(compute), 0)
    v = jnp.where(is_real_token, v_raw.astype(compute), 0)

    b_cast = b_rows.astype(compute)
    beta = b_cast if cfg.beta_is_activated else sigmoid(b_cast)
    beta = jnp.where(is_real_token[0], beta, 0)
    beta_col = beta_to_col(beta[None], num_v_heads)

    g = log_decay(
        g_raw.astype(compute),
        a_log.astype(compute),
        dt_bias.astype(compute),
        cfg.lower_bound,
        base2=True,
        exp_a_log=exp_a_log.astype(jnp.float32),
    )
    # Note (david): pad rows get log decay 0, a decay of exp2(0) = 1, so they
    # carry the previous state through unchanged.
    g = jnp.where(is_real_token, g, 0)
    decay = jnp.exp2(g).astype(compute)
    g_cs = g if chunk == 1 else cumsum_rows(g)
    g_cs_decay = jnp.exp2(g_cs).astype(compute)

    q = l2_norm(q, scale=d_k**-0.5)
    k = l2_norm(k)
    q_dot_self_kq = jnp.sum(q * k, axis=-1, keepdims=True)
    k_repeat = jnp.repeat(k, v_per_kq, axis=0)
    q_repeat = jnp.repeat(q, v_per_kq, axis=0)

    # Phase 1: hoist all initial-state reads into ONE [2 * chunk, d_k] @ S_0
    # MXU dot per head (4x fewer S weight pushes at w=4), then solve the exact
    # f32 intra-window recurrence vectorized across all heads (just like
    # replay_tokens) so q, v, beta, g_cs, k_dots, q_dots all die before Phase 2.
    kq_init_all = jnp.concatenate(
        [k_repeat * g_cs_decay, q_repeat * g_cs_decay], axis=1
    ).astype(jnp.bfloat16)

    zero_state_bf16 = jnp.zeros((d_k, d_v), jnp.bfloat16)

    def _load_init_state_bf16(h: int) -> jax.Array:
        return jnp.where(
            has_initial_state,
            recurrent_in_seq_ref[h].astype(jnp.bfloat16),
            zero_state_bf16,
        )

    init_reads_list = _wide_state_reads(
        kq_init_all, _load_init_state_bf16, num_v_heads, d_k, d_v, compute
    )
    init_reads_all = jnp.stack(init_reads_list, axis=0)
    residual = v - init_reads_all[:, :chunk]
    q_reads = init_reads_all[:, chunk:]

    k_dots_by_lag: list[jax.Array] = []
    q_dots_by_lag: list[jax.Array] = []
    token_row_i32 = jax.lax.broadcasted_iota(jnp.int32, (1, chunk, 1), 1)
    for lag in range(1, chunk):
        g_prev = pltpu.roll(g_cs, lag, 1)
        k_prev_kq = pltpu.roll(k, lag, 1)
        decay_lag = jnp.exp2(
            jnp.where(token_row_i32 >= lag, g_cs - g_prev, 0.0)
        )
        k_prev = jnp.repeat(k_prev_kq, v_per_kq, axis=0) * decay_lag
        kq_prod = jnp.concatenate(
            [k_repeat * k_prev, q_repeat * k_prev], axis=1
        )
        dots_lag = jnp.sum(kq_prod, axis=-1, keepdims=True)
        k_dots_by_lag.append(dots_lag[:, :chunk])
        q_dots_by_lag.append(dots_lag[:, chunk:])

    q_dot_self_all = jnp.repeat(q_dot_self_kq, v_per_kq, axis=0)
    u_rows: list[jax.Array] = []
    out_rows: list[jax.Array] = []
    for t in range(chunk):
        res_t = residual[:, t : t + 1]
        out_t = q_reads[:, t : t + 1]
        for prev in range(t):
            lag_idx = t - prev - 1
            res_t = res_t - k_dots_by_lag[lag_idx][:, t : t + 1] * u_rows[prev]
            out_t = out_t + q_dots_by_lag[lag_idx][:, t : t + 1] * u_rows[prev]
        u_t = beta_col[:, t : t + 1] * res_t
        u_rows.append(u_t)
        out_rows.append(out_t + q_dot_self_all[:, t : t + 1] * u_t)
    out_packed = pack_out(jnp.concatenate(out_rows, axis=1), cfg)
    if on_out is not None:
        on_out(out_packed)

    # Phase 2: update S_0 -> S_1 .. S_chunk with zero MXU reads and zero
    # intra-window dependencies. Split d_k into 64-row halves (8 VREGs each)
    # when aligned so states[0..v_per_kq-1], kc, and dc fit inside the 32-VREG
    # file with minimal spills; on 256-col MXU (v7x), pair kc with dc_0 into
    # one 256-col MXU dot (-33% to -50% Phase 2 MXU dots).
    wide_cols = pltpu.get_tpu_info().mxu_column_size >= 2 * d_v
    pack_dk_per_hq = (v_per_kq + 1) * chunk <= MXU_COL_BLOCK
    use_wide_mxu = pack_dk_per_hq and wide_cols

    row_step = 64 if (d_k >= 128 and d_k % 64 == 0) else d_k
    state_dtype = jnp.promote_types(recurrent_in_seq_ref.dtype, compute)
    zero_slice = jnp.zeros((row_step, d_v), state_dtype)

    d_tables: list[list[jax.Array]] = []
    k_tables: list[list[jax.Array]] = []
    if not pack_dk_per_hq:
        d_tables = [
            _prep_mxu_col_tables(decay[:, t, :], compute) for t in range(chunk)
        ]
        k_tables = [
            _prep_mxu_col_tables(k[:, t, :], compute) for t in range(chunk)
        ]

    for hq in range(num_kq_heads):
        dk_tbl: jax.Array | None = None
        k_blk, k_loc = 0, 0
        if pack_dk_per_hq:
            d_hq = decay[hq * v_per_kq : (hq + 1) * v_per_kq].reshape(
                v_per_kq * chunk, d_k
            )
            dk_tbl = _prep_mxu_col_tables(
                jnp.concatenate([d_hq, k[hq]], axis=0), compute
            )[0]
        else:
            k_blk, k_loc = divmod(hq, MXU_COL_BLOCK)

        for row_lo in range(0, d_k, row_step):
            row_sl = slice(row_lo, row_lo + row_step)
            states = [
                jnp.where(
                    has_initial_state,
                    recurrent_in_seq_ref[hq * v_per_kq + g_idx, row_sl].astype(
                        state_dtype
                    ),
                    zero_slice,
                )
                for g_idx in range(v_per_kq)
            ]
            for t in range(chunk):
                if use_wide_mxu:
                    kc, dc0 = _mxu_col_bcast_pair(
                        dk_tbl[row_sl],
                        v_per_kq * chunk + t,
                        t,
                        d_v,
                        compute,
                    )
                    h0 = hq * v_per_kq
                    states[0] = states[0] * dc0 + kc * u_rows[t][h0]
                    if t >= chunk - cfg.window_size:
                        w_pos = t - (chunk - cfg.window_size)
                        recurrent_out_seq_ref[w_pos, h0, row_sl] = states[
                            0
                        ].astype(rec_out_dtype)
                    for g_idx in range(1, v_per_kq):
                        h = hq * v_per_kq + g_idx
                        dc = _mxu_col_bcast(
                            dk_tbl[row_sl], g_idx * chunk + t, d_v, compute
                        )
                        states[g_idx] = states[g_idx] * dc + kc * u_rows[t][h]
                        if t >= chunk - cfg.window_size:
                            w_pos = t - (chunk - cfg.window_size)
                            recurrent_out_seq_ref[w_pos, h, row_sl] = states[
                                g_idx
                            ].astype(rec_out_dtype)
                else:
                    if pack_dk_per_hq:
                        kc = _mxu_col_bcast(
                            dk_tbl[row_sl],
                            v_per_kq * chunk + t,
                            d_v,
                            compute,
                        )
                    else:
                        kc = _mxu_col_bcast(
                            k_tables[t][k_blk][row_sl], k_loc, d_v, compute
                        )
                    for g_idx in range(v_per_kq):
                        h = hq * v_per_kq + g_idx
                        if pack_dk_per_hq:
                            dc = _mxu_col_bcast(
                                dk_tbl[row_sl], g_idx * chunk + t, d_v, compute
                            )
                        else:
                            d_blk, d_loc = divmod(h, MXU_COL_BLOCK)
                            dc = _mxu_col_bcast(
                                d_tables[t][d_blk][row_sl],
                                d_loc,
                                d_v,
                                compute,
                            )
                        states[g_idx] = states[g_idx] * dc + kc * u_rows[t][h]
                        if t >= chunk - cfg.window_size:
                            w_pos = t - (chunk - cfg.window_size)
                            recurrent_out_seq_ref[w_pos, h, row_sl] = states[
                                g_idx
                            ].astype(rec_out_dtype)

    return out_packed


def recurrent_kda(
    real_sizes: jax.Array,
    q_token: jax.Array,
    k_token: jax.Array,
    v_token: jax.Array,
    b_token: jax.Array,
    g_token: jax.Array,
    state_prev: jax.Array,
    a_log: jax.Array,
    dt_bias: jax.Array,
    cfg: config.KDAConfig,
) -> tuple[jax.Array, jax.Array]:
    """Recurrent KDA over [seq, num_heads, chunk, 1, head_dim] inputs.

    Returns out [seq, chunk, num_v_heads * v_head_dim] and one state
    checkpoint per window position, [seq, window_size, num_v_heads,
    kq_head_dim, v_head_dim]. Positions at or past real_sizes repeat the last
    real state and are never written back to HBM.
    """
    compute = cfg.dtypes.compute
    mask_dtype = get_mask_dtype(compute)
    chunk = cfg.compute_chunk_size
    token_iota = jax.lax.broadcasted_iota(
        mask_dtype, (cfg.seq_tile_size, 1, chunk, 1, 1), 2
    )
    is_real_token = token_iota < real_sizes.reshape(-1, 1, 1, 1, 1).astype(
        mask_dtype
    )

    q_token = jnp.where(is_real_token, q_token.astype(compute), 0)
    k_token = jnp.where(is_real_token, k_token.astype(compute), 0)
    v_token = jnp.where(is_real_token, v_token.astype(compute), 0)

    b_token = b_token.astype(compute)
    g_token = g_token.astype(compute)

    a_log = a_log[None, :, None].astype(compute)
    dt_bias = dt_bias[None, :, None].astype(compute)

    q_token = l2_norm(q_token, scale=cfg.kq_head_dim**-0.5)
    k_token = l2_norm(k_token)

    beta = b_token if cfg.beta_is_activated else sigmoid(b_token)
    g = log_decay(g_token, a_log, dt_bias, cfg.lower_bound, base2=True)

    beta = jnp.where(is_real_token, beta, 0)
    g = jnp.where(is_real_token, g, 0)
    decay = jnp.exp2(g).astype(compute)

    seq_outs = []
    seq_states = []
    for seq_idx in range(cfg.seq_tile_size):
        k_t_seq = jnp.stack(
            [
                transpose_heads_to_col(k_token[seq_idx, :, t, 0, :])
                for t in range(chunk)
            ],
            axis=1,
        )
        decay_seq = jnp.stack(
            [
                transpose_heads_to_col(decay[seq_idx, :, t, 0, :])
                for t in range(chunk)
            ],
            axis=1,
        )
        beta_seq = beta_to_col(beta[seq_idx, :, :, 0, :], cfg.num_v_heads)[
            :, :, None, :
        ]
        out, window_states = recurrent_kda_per_seq(
            q_token[seq_idx],
            k_token[seq_idx],
            k_t_seq,
            v_token[seq_idx],
            decay_seq,
            beta_seq,
            state_prev[seq_idx],
            cfg,
        )
        seq_outs.append(out)
        seq_states.append(window_states)

    return jnp.stack(seq_outs, axis=0), jnp.stack(seq_states, axis=0)


def split_checkpoint_planes(state: jax.Array) -> tuple[jax.Array, jax.Array]:
    """The hi and lo planes [..., kq_head_dim // 2, v_head_dim] int32 of an f32
    checkpoint [..., kq_head_dim, v_head_dim].

    hi holds each value's bf16, rounded half up on its bit pattern, and lo its
    low 16 bits. A word holds row i in its low half and row
    i + kq_head_dim / 2 in its high half.
    """

    def _pack_rows(halves):
        num_rows = halves.shape[-2] // 2
        return halves[..., :num_rows, :] | (
            halves[..., num_rows:, :] << HALF_WORD_BITS
        )

    # Note (david): only integer ops and same-width bitcasts touch the bits,
    # so no float op can flush a subnormal or quiet a NaN. Round half up
    # leaves exactly 2^16 bit patterns per hi value (round to nearest even
    # leaves 2^16 + 1 per even one), so hi and lo give the f32 back; a carry
    # into the exponent is correct rounding.
    bits = jax.lax.bitcast_convert_type(state, jnp.int32)
    hi_rounding_bias = 1 << (HALF_WORD_BITS - 1)
    hi_halves = jax.lax.shift_right_logical(
        bits + hi_rounding_bias, jnp.int32(HALF_WORD_BITS)
    )
    return _pack_rows(hi_halves), _pack_rows(bits & LOW_HALF_MASK)


def merge_checkpoint_planes(
    hi_words: jax.Array, lo_words: jax.Array
) -> jax.Array:
    """The f32 checkpoint whose planes split_checkpoint_planes made, bit for
    bit."""

    def _unpack_rows(hi_bits, lo_bits):
        # Note (david): hi was rounded up exactly when lo has its top bit set.
        upper_bits = hi_bits - jax.lax.shift_right_logical(
            lo_bits, jnp.int32(HALF_WORD_BITS - 1)
        )
        return (upper_bits << HALF_WORD_BITS) | lo_bits

    half_shift = jnp.int32(HALF_WORD_BITS)
    rows = jnp.concatenate(
        [
            _unpack_rows(hi_words & LOW_HALF_MASK, lo_words & LOW_HALF_MASK),
            _unpack_rows(
                jax.lax.shift_right_logical(hi_words, half_shift),
                jax.lax.shift_right_logical(lo_words, half_shift),
            ),
        ],
        axis=-2,
    )
    return jax.lax.bitcast_convert_type(rows, jnp.float32)


def replay_record_parts(
    records: jax.Array,
    gates: jax.Array,
    num_records: jax.Array,
    cfg: config.KDAConfig,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Split a [replay_window, record_dim] record buffer into u [num_v_heads,
    rows, v_head_dim] and k [num_kq_heads, rows, kq_head_dim], and its
    [replay_window, gate_dim] gates into g [num_v_heads, rows, kq_head_dim];
    rows from num_records on are zero."""
    d_k, d_v = cfg.kq_head_dim, cfg.v_head_dim
    # Note (david): rows past num_records may hold NaN from stale VMEM, so they
    # are selected away, not scaled: 0 * NaN is NaN.
    record_row = jax.lax.broadcasted_iota(jnp.int32, records.shape, 0)
    records = jnp.where(record_row < num_records, records, 0)
    gate_record_row = jax.lax.broadcasted_iota(jnp.int32, gates.shape, 0)
    gates = jnp.where(gate_record_row < num_records, gates, 0)
    u_records = jnp.stack([
        records[:, head * d_v : (head + 1) * d_v]
        for head in range(cfg.num_v_heads)
    ])
    k_records = jnp.stack([
        records[
            :,
            cfg.record_k_offset
            + head * d_k : cfg.record_k_offset
            + (head + 1) * d_k,
        ]
        for head in range(cfg.num_kq_heads)
    ])
    g_records = jnp.stack([
        gates[:, head * d_k : (head + 1) * d_k]
        for head in range(cfg.num_v_heads)
    ])
    return u_records, k_records, g_records


def interleave_perm_matrix(d_k: int) -> jax.Array:
    """[d_k, d_k] bf16 permutation matching pltpu.bitcast(hi_words, bf16).

    split_checkpoint_planes packs row r in the low 16 bits and row r + d_k // 2
    in the high 16 bits of word r, so zero-copy pltpu.bitcast(hi_words, bf16)
    has interleaved row order [0, d_k // 2, 1, d_k // 2 + 1, ...]. Multiplying
    ckpt_query @ perm_mat aligns its columns to that exact order on the MXU.
    """
    half_k = d_k // 2
    src_i = jax.lax.broadcasted_iota(jnp.int32, (d_k, d_k), 0)
    dst_j = jax.lax.broadcasted_iota(jnp.int32, (d_k, d_k), 1)
    expected_src = (dst_j >> 1) + (dst_j & 1) * half_k
    return jnp.where(src_i == expected_src, 1.0, 0.0).astype(jnp.bfloat16)


def _slice_replay_block(
    records_ref: jax.Ref,
    gates_ref: jax.Ref,
    num_records: jax.Array,
    u_off: int | jax.Array,
    k_off: int | jax.Array,
    g_off: int | jax.Array,
    step: int,
    kq_step: int,
    cfg: config.KDAConfig,
    bf16_uk: bool = False,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Read and mask [step] v-heads of u/g and [kq_step] kq-heads of k from
    the [replay_window, dim] VMEM refs. With bf16_uk=True (replay_kda read),
    masks u and k directly in bf16 to halve select/pack ops."""
    d_k, d_v = cfg.kq_head_dim, cfg.v_head_dim
    r_win = cfg.replay_window
    row_iota = jax.lax.broadcasted_iota(jnp.int32, (r_win, 1), 0)
    valid = row_iota < num_records

    if bf16_uk:
        bf16 = jnp.bfloat16
        valid_uk = (
            (
                jax.lax.broadcasted_iota(jnp.int16, (r_win, 1), 0)
                < num_records.astype(jnp.int16)
            )
            if (
                r_win % BF16_TILE_ROWS == 0
                and pltpu.get_tpu_info().generation >= 7
            )
            else valid
        )
        u_raw = jnp.where(
            valid_uk,
            records_ref[:, pl.ds(u_off, step * d_v)].astype(bf16),
            jnp.bfloat16(0.0),
        )
        k_raw = jnp.where(
            valid_uk,
            records_ref[:, pl.ds(k_off, kq_step * d_k)].astype(bf16),
            jnp.bfloat16(0.0),
        )
    else:
        u_raw = records_ref[:, pl.ds(u_off, step * d_v)].astype(jnp.float32)
        u_raw = jnp.where(valid, u_raw, 0.0)
        k_raw = records_ref[:, pl.ds(k_off, kq_step * d_k)].astype(jnp.float32)
        k_raw = jnp.where(valid, k_raw, 0.0)
    g_raw = gates_ref[:, pl.ds(g_off, step * d_k)]
    g_raw = jnp.where(valid, g_raw, 0.0)

    u_blk = jnp.stack(
        [u_raw[:, i * d_v : (i + 1) * d_v] for i in range(step)], axis=0
    )
    k_blk = jnp.stack(
        [k_raw[:, i * d_k : (i + 1) * d_k] for i in range(kq_step)], axis=0
    )
    g_blk = jnp.stack(
        [g_raw[:, i * d_k : (i + 1) * d_k] for i in range(step)], axis=0
    )
    return u_blk, k_blk, g_blk


def _replay_stream_step(cfg: config.KDAConfig, target_step: int) -> int | None:
    """Largest valid lane-aligned v-head block <= target_step for dynamic
    replay ref slicing, or None if heads/dims cannot use dynamic lane slices."""
    v_per_kq = cfg.v_per_kq_head
    d_k, d_v = cfg.kq_head_dim, cfg.v_head_dim
    if cfg.record_k_offset % NUM_LANES != 0:
        return None
    step = target_step
    while step >= v_per_kq:
        if (
            cfg.num_v_heads % step == 0
            and step % v_per_kq == 0
            and (step * d_v) % NUM_LANES == 0
            and ((step // v_per_kq) * d_k) % NUM_LANES == 0
            and (step * d_k) % NUM_LANES == 0
        ):
            return step
        step -= 1
    return None


def replay_kda(
    q_chunked: jax.Array,
    k_chunked: jax.Array,
    v_chunked: jax.Array,
    b_rows: jax.Array,
    g_chunked: jax.Array,
    num_tokens: jax.Array,
    num_records: jax.Array,
    records_ref: jax.Ref,
    gates_ref: jax.Ref,
    checkpoint_hi_ref: jax.Ref,
    a_log: jax.Array,
    dt_bias: jax.Array,
    cfg: config.KDAConfig,
    exp_a_log: jax.Array | None = None,
    perm_mat: jax.Array | None = None,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """One ReplaySSM step of one sequence: outputs and new records, no state.

    With G the per-key-channel cumulative log decay over the committed
    records and then the new tokens, token t reads the state

        diag(exp(G_t)) S + sum_{j < t} diag(exp(G_t - G_j)) k_j^T u_j.

    exp(G_t - G_j) splits at the records' end E into exp(G_t - G_E) *
    exp(G_E - G_j), both at most 1, so the decays fold into the new tokens'
    k / q and the records' k; S, as the zero-copy bf16 bitcast of the
    checkpoint's hi plane in checkpoint_hi_ref, enters through permuted
    [k; q] @ S streamed together with the record reads so large record buffers
    never spill across checkpoint reads. Returns (packed_out, new_records,
    new_gates_base_e).
    """
    window = cfg.window_size
    num_v_heads = cfg.num_v_heads
    v_per_kq = cfg.v_per_kq_head
    d_k = cfg.kq_head_dim
    compute = cfg.dtypes.compute
    bf16 = jnp.bfloat16

    token_row = jax.lax.broadcasted_iota(jnp.int32, (1, window, 1), 1)
    is_token = token_row < num_tokens
    q = jnp.where(is_token, q_chunked.astype(compute), 0)
    k = jnp.where(is_token, k_chunked.astype(compute), 0)
    v = jnp.where(is_token, v_chunked.astype(compute), 0)
    b_cast = b_rows.astype(compute)
    beta = b_cast if cfg.beta_is_activated else sigmoid(b_cast)
    beta = jnp.where(is_token, beta, 0)
    # Note (david): pad rows get log decay 0, a decay of 1, so they leave
    # the cumulative decay of the rows after them unchanged.
    g_log2 = jnp.where(
        is_token,
        log_decay(
            g_chunked.astype(compute),
            a_log.astype(compute),
            dt_bias.astype(compute),
            cfg.lower_bound,
            base2=True,
            exp_a_log=(
                None if exp_a_log is None else exp_a_log.astype(jnp.float32)
            ),
        ),
        0,
    )

    q = l2_norm(q, scale=d_k**-0.5)
    k = l2_norm(k)
    beta_col = beta_to_col(beta, num_v_heads)
    g_new_cumsum = g_log2 if window == 1 else cumsum_rows(g_log2)
    decay_new = jnp.exp2(g_new_cumsum)
    k_repeat = jnp.repeat(k, v_per_kq, axis=0)
    q_repeat = jnp.repeat(q, v_per_kq, axis=0)
    kq_decayed = jnp.concatenate(
        [k_repeat * decay_new, q_repeat * decay_new], axis=1
    )
    k_out = k
    g_log2_out = g_log2

    if perm_mat is None:
        perm_mat = interleave_perm_matrix(d_k)

    # Compute record reads straight-line (streaming 16 heads at a time when
    # aligned) so the entire per-sequence body stays one VLIW superblock with
    # full overlap across conv1d, record_read, ckpt_read, replay_tokens, and
    # replay_merge (no lax.cond pipeline drain).
    stream_step = _replay_stream_step(cfg, 16)
    if stream_step is not None and stream_step < num_v_heads:
        kq_step = stream_step // v_per_kq
        rec_read_parts = []
        g_tot_parts = []
        for h0 in range(0, num_v_heads, stream_step):
            hs = slice(h0, h0 + stream_step)
            kq0 = h0 // v_per_kq
            u_blk, k_blk, g_blk = _slice_replay_block(
                records_ref,
                gates_ref,
                num_records,
                h0 * cfg.v_head_dim,
                cfg.record_k_offset + kq0 * d_k,
                h0 * d_k,
                stream_step,
                kq_step,
                cfg,
                bf16_uk=True,
            )
            g_cs = _cumsum_rows_2split(g_blk * LOG2E)
            g_tot = g_cs[:, -1:]
            g_tot_parts.append(g_tot)
            k_dec = jnp.repeat(k_blk, v_per_kq, axis=0) * jnp.exp2(
                g_tot - g_cs
            ).astype(bf16)
            kq_blk = kq_decayed[hs]
            with profile_scope("replay_record_read"):
                rec_coeffs = jax.lax.dot_general(
                    kq_blk.astype(bf16),
                    k_dec,
                    (((2,), (2,)), ((0,), (0,))),
                    preferred_element_type=jnp.float32,
                )
                rec_read_parts.append(
                    batched_matmul(rec_coeffs.astype(bf16), u_blk)
                )
        record_reads = jnp.concatenate(rec_read_parts, axis=0)
        g_records_total = jnp.concatenate(g_tot_parts, axis=0)
    else:
        u_records, k_records, g_records = replay_record_parts(
            records_ref[...].astype(jnp.float32),
            gates_ref[...],
            num_records,
            cfg,
        )
        g_records_cumsum = _cumsum_rows_2split(g_records * LOG2E)
        g_records_total = g_records_cumsum[:, -1:]
        k_records_decayed = jnp.repeat(k_records, v_per_kq, axis=0).astype(
            bf16
        ) * jnp.exp2(g_records_total - g_records_cumsum).astype(bf16)
        with profile_scope("replay_record_read"):
            record_coeffs = jax.lax.dot_general(
                kq_decayed.astype(bf16),
                k_records_decayed,
                (((2,), (2,)), ((0,), (0,))),
                preferred_element_type=jnp.float32,
            )
            record_reads = batched_matmul(
                record_coeffs.astype(bf16), u_records.astype(bf16)
            )

    with profile_scope("replay_ckpt_read"):
        ckpt_query = (kq_decayed * jnp.exp2(g_records_total)).astype(bf16)
        ckpt_query_perm = jax.lax.dot_general(
            ckpt_query,
            perm_mat,
            (((2,), (0,)), ((), ())),
            preferred_element_type=jnp.float32,
        ).astype(bf16)
        tpu_info = pltpu.get_tpu_info()
        if (
            tpu_info.mxu_column_size >= 2 * cfg.v_head_dim
            and tpu_info.generation >= 7
            and 2 * d_k <= 256
            and 4 * (2 * window) <= BF16_TILE_ROWS
            and num_v_heads % 4 == 0
        ):
            ckpt_read_parts = _wide_state_reads(
                ckpt_query_perm,
                lambda h: pltpu.bitcast(checkpoint_hi_ref[h], bf16),
                num_v_heads,
                d_k,
                cfg.v_head_dim,
                jnp.float32,
            )
            ckpt_reads = jnp.stack(ckpt_read_parts, axis=0)
        else:
            ckpt_read_parts = []
            for h0 in range(0, num_v_heads, 4):
                h1 = min(h0 + 4, num_v_heads)
                ckpt_bf16 = pltpu.bitcast(checkpoint_hi_ref[h0:h1], bf16)
                ckpt_read_parts.append(
                    batched_matmul(ckpt_query_perm[h0:h1], ckpt_bf16)
                )
            ckpt_reads = jnp.concatenate(ckpt_read_parts, axis=0)
    reads = ckpt_reads + record_reads

    residual = v - reads[:, :window]
    q_reads = reads[:, window:]

    with profile_scope("replay_tokens"):
        q_dot_self_all = jnp.repeat(
            jnp.sum(q * k, axis=-1, keepdims=True), v_per_kq, axis=0
        )
        if window == 1:
            u = beta_col * residual
            out = q_reads + q_dot_self_all * u
        else:
            # Compute all strict causal pairs (t, t - lag) in parallel by lag
            # using 1 roll per lag (zero row-gather vsel; rolls k before GQA
            # repeat and stacks k_dot/q_dot into one [n_v, 2*window, d_k] sum).
            k_dots_by_lag: list[jax.Array] = []
            q_dots_by_lag: list[jax.Array] = []
            for lag in range(1, window):
                g_prev = pltpu.roll(g_new_cumsum, lag, 1)
                k_prev_kq = pltpu.roll(k, lag, 1)
                # Mask wrap-around rows (t < lag) so g_new - g_prev never > 0.
                decay_lag = jnp.exp2(
                    jnp.where(token_row >= lag, g_new_cumsum - g_prev, 0.0)
                )
                k_prev = jnp.repeat(k_prev_kq, v_per_kq, axis=0) * decay_lag
                kq_prod = jnp.concatenate(
                    [k_repeat * k_prev, q_repeat * k_prev], axis=1
                )
                dots_lag = jnp.sum(kq_prod, axis=-1, keepdims=True)
                k_dots_by_lag.append(dots_lag[:, :window])
                q_dots_by_lag.append(dots_lag[:, window:])

            # Solve the strictly lower-triangular intra-window system in-place
            # on [n_v, window, d_v] via (window - 1) vectorized passes (zero
            # per-token [:, t:t+1] slices or concat selects; the final pass's
            # rolls hold exact u[0..window-2] and are reused directly for out).
            u_init = beta_col * residual
            m_lags = [
                jnp.broadcast_to(
                    jnp.where(
                        token_row >= lag,
                        beta_col * k_dots_by_lag[lag - 1],
                        0.0,
                    ),
                    u_init.shape,
                )
                for lag in range(1, window)
            ]
            q_lags = [
                jnp.where(token_row >= lag, q_dots_by_lag[lag - 1], 0.0)
                for lag in range(1, window)
            ]
            u = u_init
            last_rolls: list[jax.Array] = []
            for step in range(1, window):
                last_rolls = [
                    pltpu.roll(u, lag, 1) for lag in range(1, step + 1)
                ]
                corr = m_lags[0] * last_rolls[0]
                for lag in range(2, step + 1):
                    corr = corr + m_lags[lag - 1] * last_rolls[lag - 1]
                u = u_init - corr
            out = q_reads + q_dot_self_all * u
            for lag in range(1, window):
                out = out + q_lags[lag - 1] * last_rolls[lag - 1]

    new_records = jnp.concatenate(
        [u[head] for head in range(num_v_heads)]
        + [k_out[head] for head in range(cfg.num_kq_heads)],
        axis=-1,
    )
    g_e = g_log2_out * LN2
    new_gates = jnp.concatenate(
        [g_e[head] for head in range(num_v_heads)], axis=-1
    )

    return pack_out(out, cfg), new_records, new_gates


def _matmul_lhs_t_bf16_3pass(
    lhs_src_f32: jax.Array, rhs_f32: jax.Array
) -> jax.Array:
    """16-bit accuracy (~1.5e-5) batched matmul lhs_src^T @ rhs via 3 bf16 MXU
    passes instead of Precision.HIGHEST's 6 passes:
    [A0^T | A0^T | A1^T] @ [B0; B1; B0].

    Splits into bf16 and concatenates along rows (multiples of BF16_TILE_ROWS,
    zero-cost vreg concat) BEFORE transposing so the XLU does a single packed
    bf16 transpose instead of an f32 transpose plus lane-concat repacking.
    """
    bf16 = jnp.bfloat16
    a0 = lhs_src_f32.astype(bf16)
    a1 = (lhs_src_f32 - a0.astype(jnp.float32)).astype(bf16)
    lhs_t = jnp.swapaxes(jnp.concatenate([a0, a0, a1], axis=1), 1, 2)
    b0 = rhs_f32.astype(bf16)
    b1 = (rhs_f32 - b0.astype(jnp.float32)).astype(bf16)
    return batched_matmul(lhs_t, jnp.concatenate([b0, b1, b0], axis=1))


def replay_flush_stream(
    records_ref: jax.Ref,
    gates_ref: jax.Ref,
    num_records: jax.Array,
    checkpoint_hi_ref: jax.Ref,
    checkpoint_lo_ref: jax.Ref,
    checkpoint_out_hi_ref: jax.Ref,
    checkpoint_out_lo_ref: jax.Ref,
    wait_checkpoint_lo: Callable[[], None],
    cfg: config.KDAConfig,
) -> None:
    """Fold one sequence's first num_records records into its f32 checkpoint,
    streaming head blocks in a runtime fori_loop from hi/lo refs into output
    hi/lo refs.

    Kept decoupled from replay_kda so non-flushing sequences (75%-94% of all
    steps) never keep record intermediates live across replay_tokens and
    replay_merge, and looped at runtime so the flushing path has near-zero
    spills and small IMEM.
    """
    num_v_heads = cfg.num_v_heads
    v_per_kq = cfg.v_per_kq_head
    d_v = cfg.v_head_dim
    compute = cfg.dtypes.compute
    step = _replay_stream_step(cfg, 8)

    if step is not None:
        kq_step = step // v_per_kq
        num_blks = num_v_heads // step
        d_k = cfg.kq_head_dim

        with profile_scope("replay_flush"):
            wait_checkpoint_lo()

            def _flush_blk(blk, _):
                h0 = pl.multiple_of(blk * step, step)
                u_off = pl.multiple_of(blk * (step * d_v), step * d_v)
                k_off = pl.multiple_of(
                    cfg.record_k_offset + blk * (kq_step * d_k),
                    kq_step * d_k,
                )
                g_off = pl.multiple_of(blk * (step * d_k), step * d_k)
                u_blk, k_blk, g_blk = _slice_replay_block(
                    records_ref,
                    gates_ref,
                    num_records,
                    u_off,
                    k_off,
                    g_off,
                    step,
                    kq_step,
                    cfg,
                )
                g_cs = _cumsum_rows_2split(g_blk * LOG2E)
                g_tot = g_cs[:, -1:]
                k_dec = jnp.repeat(k_blk, v_per_kq, axis=0) * jnp.exp2(
                    g_tot - g_cs
                )
                if cfg.replay_window % BF16_TILE_ROWS == 0:
                    update = _matmul_lhs_t_bf16_3pass(k_dec, u_blk)
                else:
                    update = batched_matmul(
                        jnp.swapaxes(k_dec, 1, 2),
                        u_blk,
                        precision=jax.lax.Precision.HIGHEST,
                    )
                decay_row = jnp.exp2(g_tot[:, 0, :])
                d_tbl = _prep_mxu_col_tables(decay_row, jnp.float32)[0]
                if (
                    pltpu.get_tpu_info().mxu_column_size >= 2 * d_v
                    and step % 2 == 0
                ):
                    dc_parts: list[jax.Array] = []
                    for h in range(0, step, 2):
                        dc0, dc1 = _mxu_col_bcast_pair(
                            d_tbl, h, h + 1, d_v, jnp.float32
                        )
                        dc_parts.extend([dc0, dc1])
                    dc = jnp.stack(dc_parts, axis=0)
                else:
                    dc = jnp.stack(
                        [
                            _mxu_col_bcast(d_tbl, h, d_v, jnp.float32)
                            for h in range(step)
                        ],
                        axis=0,
                    )

                hs = pl.ds(h0, step)
                ckpt = merge_checkpoint_planes(
                    checkpoint_hi_ref[hs], checkpoint_lo_ref[hs]
                )
                new_ckpt = ckpt.astype(compute) * dc + update
                hi_plane, lo_plane = split_checkpoint_planes(
                    new_ckpt.astype(jnp.float32)
                )
                checkpoint_out_hi_ref[hs] = hi_plane
                checkpoint_out_lo_ref[hs] = lo_plane
                return None

            jax.lax.fori_loop(0, num_blks, _flush_blk, None)
        return

    u_records, k_records, g_records = replay_record_parts(
        records_ref[...].astype(jnp.float32), gates_ref[...], num_records, cfg
    )
    with profile_scope("replay_flush"):
        g_records_cumsum = _cumsum_rows_2split(g_records * LOG2E)
        g_records_total = g_records_cumsum[:, -1:]
        k_records_decayed = jnp.repeat(k_records, v_per_kq, axis=0) * jnp.exp2(
            g_records_total - g_records_cumsum
        )
        decay_total_row = jnp.exp2(g_records_total[:, 0, :])
        d_tables = _prep_mxu_col_tables(decay_total_row, jnp.float32)
        wait_checkpoint_lo()
        for h0 in range(0, num_v_heads, 2):
            h1 = min(h0 + 2, num_v_heads)
            hs = slice(h0, h1)
            update = batched_matmul(
                jnp.swapaxes(k_records_decayed[hs], 1, 2),
                u_records[hs],
                precision=jax.lax.Precision.HIGHEST,
            )
            dc = jnp.stack(
                [
                    _mxu_col_bcast(
                        d_tables[h // MXU_COL_BLOCK],
                        h % MXU_COL_BLOCK,
                        d_v,
                        jnp.float32,
                    )
                    for h in range(h0, h1)
                ],
                axis=0,
            )
            ckpt = merge_checkpoint_planes(
                checkpoint_hi_ref[hs], checkpoint_lo_ref[hs]
            )
            new_ckpt = ckpt.astype(compute) * dc + update
            hi_plane, lo_plane = split_checkpoint_planes(
                new_ckpt.astype(jnp.float32)
            )
            checkpoint_out_hi_ref[hs] = hi_plane
            checkpoint_out_lo_ref[hs] = lo_plane


def replay_flush(
    records: jax.Array,
    gates: jax.Array,
    num_records: jax.Array,
    checkpoint_hi_ref: jax.Ref,
    checkpoint_lo_ref: jax.Ref,
    wait_checkpoint_lo: Callable[[], None],
    cfg: config.KDAConfig,
) -> jax.Array:
    """Fold one sequence's first num_records records into its f32 checkpoint,
    rebuilt from its hi and lo planes, and return the new checkpoint.

    wait_checkpoint_lo runs right before checkpoint_lo_ref is read, so the
    caller can wait for its DMA there.
    """
    u_records, k_records, g_records = replay_record_parts(
        records, gates, num_records, cfg
    )
    # Note (david): the fold is the only place record error enters the
    # recurrence, and it runs once per flush, so it pays for f32 precision.
    with profile_scope("replay_flush"):
        g_records_cumsum = cumsum_rows(g_records)
        g_records_total = g_records_cumsum[:, -1:]
        k_records_decayed = jnp.repeat(
            k_records, cfg.v_per_kq_head, axis=0
        ) * jnp.exp(g_records_total - g_records_cumsum)
        update = batched_matmul(
            jnp.swapaxes(k_records_decayed, 1, 2),
            u_records,
            precision=jax.lax.Precision.HIGHEST,
        )
        decay_total = fused_transpose_broadcast(
            jnp.exp(g_records_total), src_dim=2, dst_dim=1
        )
        wait_checkpoint_lo()
        checkpoint = merge_checkpoint_planes(
            checkpoint_hi_ref[...], checkpoint_lo_ref[...]
        )
        return checkpoint.astype(cfg.dtypes.compute) * decay_total + update
