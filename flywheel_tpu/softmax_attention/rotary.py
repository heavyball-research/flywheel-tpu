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

"""RoPE table preparation and VMEM tile rotation for prefill forward."""

import jax
import jax.numpy as jnp
from jax import lax
from jax.experimental.pallas import tpu as pltpu

# Note (david): GPU FlashAttention requires rotary_dim divisible by 16; keep the
# same table contract.
ROTARY_DIM_MULTIPLE = 16


def prepare_rotary(
    cos: jax.Array | None,
    sin: jax.Array | None,
    *,
    head_dim: int,
    dtype: jnp.dtype,
    seqlen_q: int,
    seqlen_k: int,
    interleaved: bool,
    cu_q: jax.Array | None = None,
    cu_k: jax.Array | None = None,
    max_seqlen_k: int | None = None,
    rotate_k: bool = True,
    seqused_k: jax.Array | None = None,
) -> tuple[jax.Array, jax.Array | None] | None:
    """Gather per-token cos/sin coefficients without materializing rotated Q or
    K.

    cos and sin are (seqlen_ro, head_dim / 2) tables in Q's dtype or float32;
    float32 keeps the in-kernel f32 rotation identical to an f32 RoPE outside
    the kernel. Prefill positions are 0..len_k-1 for K and len_k-len_q..len_k-1
    for Q per sequence. Returns (q_coefficients, k_coefficients), each (1,
    tokens, head_dim) with cos and sin packed in the rotation's own pairing:
    [cos | sin] for split halves, [cos_0, sin_0, cos_1, sin_1, ...] interleaved,
    so rotate_tile pairs them with the same rolls as the head. The packed plane
    is the same bytes as separate half-width cos and sin planes. The singleton
    axis is shared by all batch rows or packed heads. k_coefficients is None
    when rotate_k is False (K arrives already rotated). Returns None without
    tables.

    seqused_k replaces cu_k for a paged KV cache, whose K arrives rotated
    (rotate_k=False).
    """
    if type(interleaved) is not bool:
        raise ValueError("rotary_interleaved must be a static bool.")
    if type(rotate_k) is not bool:
        raise ValueError("rotary_k must be a static bool.")
    if (cos is None) != (sin is None):
        raise ValueError("rotary_cos and rotary_sin must be provided together.")
    if cos is None and not rotate_k:
        raise ValueError("rotary_k=False needs rotary_cos and rotary_sin.")
    if cos is None:
        return None
    else:
        cos, sin = jnp.asarray(cos), jnp.asarray(sin)
        if cos.ndim != 2 or sin.shape != cos.shape:
            raise ValueError(
                "rotary_cos and rotary_sin must have the same 2-D shape."
            )
        rotary_dim = 2 * cos.shape[1]
        if rotary_dim == 0 or rotary_dim % ROTARY_DIM_MULTIPLE:
            raise ValueError(
                "rotary_dim must be positive and divisible by"
                f" {ROTARY_DIM_MULTIPLE}."
            )
        if rotary_dim != head_dim:
            raise ValueError(
                f"rotary_dim ({rotary_dim}) must equal head_dim ({head_dim});"
                " partial rotary is not supported."
            )
        if cos.dtype != sin.dtype or cos.dtype not in (
            jnp.dtype(dtype),
            jnp.dtype(jnp.float32),
        ):
            raise ValueError(
                "rotary_cos and rotary_sin must share Q's dtype or be float32."
            )
        if cu_q is None:
            kv_len_bound = seqlen_k
        else:
            kv_len_bound = max_seqlen_k
        if cos.shape[0] < kv_len_bound:
            raise ValueError(
                "rotary table is shorter than the KV sequence bound."
            )

        def _packed_positions(cu_seqlens, num_tokens, seq_offsets):
            token_ids = jnp.arange(num_tokens, dtype=jnp.int32)
            seq_ids = jnp.minimum(
                jnp.searchsorted(cu_seqlens, token_ids, side="right") - 1,
                cu_seqlens.shape[0] - 2,
            )
            positions = token_ids - cu_seqlens[seq_ids] + seq_offsets[seq_ids]
            # Note (david): unused packed capacity is a kernel-internal padding
            # sequence whose rotation is irrelevant; position 0 keeps it in the
            # table.
            return jnp.where(token_ids < cu_seqlens[-1], positions, 0)

        if cu_q is None and seqlen_q > seqlen_k:
            raise ValueError("RoPE prefill requires seqlen_q <= seqlen_k.")
        elif cu_q is None:
            q_positions = jnp.arange(seqlen_q) + seqlen_k - seqlen_q
            k_positions = jnp.arange(seqlen_k)
        else:
            q_lens = jnp.diff(cu_q)
            if seqused_k is None:
                k_lens = jnp.diff(cu_k)
            else:
                k_lens = jnp.asarray(seqused_k, q_lens.dtype)
            are_lengths_valid = jnp.all(
                (q_lens >= 0) & (k_lens >= q_lens) & (k_lens <= cos.shape[0])
            )

            def _raise_invalid_lengths():
                raise ValueError(
                    "RoPE requires 0 <= len_q <= len_k <= rotary table length."
                )

            # Note (david): traced cu_seqlens cannot be checked at trace time,
            # so the check runs on device and raises through an ordered debug
            # callback.
            if isinstance(are_lengths_valid, jax.core.Tracer):
                lax.cond(
                    are_lengths_valid,
                    lambda: None,
                    lambda: jax.debug.callback(
                        _raise_invalid_lengths, ordered=True
                    ),
                )
            elif not bool(are_lengths_valid):
                _raise_invalid_lengths()
            q_positions = _packed_positions(cu_q, seqlen_q, k_lens - q_lens)
            if seqused_k is None:
                k_positions = _packed_positions(
                    cu_k, seqlen_k, jnp.zeros_like(k_lens)
                )
            else:
                k_positions = None

        if interleaved:
            table = jnp.stack((cos, sin), axis=-1).reshape(
                cos.shape[0], rotary_dim
            )
        else:
            table = jnp.concatenate((cos, sin), axis=-1)
        q_coefficients = table[q_positions][None]
        if rotate_k:
            k_coefficients = table[k_positions][None]
        else:
            k_coefficients = None
        return q_coefficients, k_coefficients


def rotate_heads(
    heads: jax.Array, coefficients: jax.Array, *, interleaved: bool
) -> jax.Array:
    """(..., head_dim) heads rotated outside the kernels as rotate_tile rotates
    a tile: in f32, rounded once to their dtype. coefficients is
    prepare_rotary's packed cos/sin plane, broadcasting against heads."""
    heads_f32 = heads.astype(jnp.float32)
    packed = coefficients.astype(jnp.float32)
    if interleaved:
        cosine, sine = packed[..., 0::2], packed[..., 1::2]
        first, second = heads_f32[..., 0::2], heads_f32[..., 1::2]
    else:
        half = heads.shape[-1] // 2
        cosine, sine = packed[..., :half], packed[..., half:]
        first, second = heads_f32[..., :half], heads_f32[..., half:]
    rotated_first = first * cosine - second * sine
    rotated_second = second * cosine + first * sine
    if interleaved:
        rotated = jnp.stack((rotated_first, rotated_second), axis=-1)
        rotated = rotated.reshape(*rotated.shape[:-2], -1)
    else:
        rotated = jnp.concatenate((rotated_first, rotated_second), axis=-1)
    return rotated.astype(heads.dtype)


def rotate_tile(
    tile: jax.Array,
    coefficients: jax.Array,
    *,
    interleaved: bool,
    head_dim_minor: bool,
) -> jax.Array:
    """Rotate one head tile in f32, then round once to its dtype.

    coefficients is prepare_rotary's packed cos/sin plane for the tile's tokens,
    laid out like the tile's physical Q/K layout.
    """
    head_dim_axis = 1 if head_dim_minor else 0
    head_dim = tile.shape[head_dim_axis]
    dim_ids = lax.broadcasted_iota(jnp.int32, tile.shape, head_dim_axis)
    # Note (david): Mosaic's dynamic_gather reads one source vreg along the
    # gather axis, so a head wider than 128 lanes cannot gather its partner,
    # while rolls cross vregs. pltpu.roll takes non-negative shifts only, so a
    # roll by head_dim - 1 brings each dim its successor.
    if interleaved:
        is_first_of_pair = dim_ids % 2 == 0

        def _swap_pairs(value):
            # Note (david): the wrapped dims of both rolls are never selected.
            return jnp.where(
                is_first_of_pair,
                pltpu.roll(value, head_dim - 1, head_dim_axis),
                pltpu.roll(value, 1, head_dim_axis),
            )

    else:
        is_first_of_pair = dim_ids < head_dim // 2

        def _swap_pairs(value):
            return pltpu.roll(value, head_dim // 2, head_dim_axis)

    tile_f32 = tile.astype(jnp.float32)
    packed = coefficients.astype(jnp.float32)
    # Note (david): swapping the packed plane's pairs puts sin under each cos
    # and cos under each sin, so one select per plane spreads both over the
    # head.
    swapped = _swap_pairs(packed)
    cosine = jnp.where(is_first_of_pair, packed, swapped)
    sine = jnp.where(is_first_of_pair, -swapped, packed)
    rotated = tile_f32 * cosine + _swap_pairs(tile_f32) * sine
    return rotated.astype(tile.dtype)
