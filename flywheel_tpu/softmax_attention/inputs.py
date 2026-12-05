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

"""User arguments -> kernel inputs: shape and keyword checks, padding and
the Variant."""

import math
from typing import NamedTuple

import jax
import jax.numpy as jnp

from flywheel_tpu.core.tiling import round_up
from flywheel_tpu.core.tpu import NUM_LANES
from flywheel_tpu.softmax_attention.kv_layout import (
    HEAD_DIM_PACKED_KV,
    KV_PARTS,
    is_head_dim_packed,
)
from flywheel_tpu.softmax_attention.mxu.config import is_mxu_pipeline_chip
from flywheel_tpu.softmax_attention.rotary import rotate_heads
from flywheel_tpu.softmax_attention.variant import Variant

# Note (david): seq is axis 1 of the token-major dense layout (batch, seq,
# heads * head_dim) and axis 2 of both head-major ones, (batch, heads, seq,
# head_dim) and heads-outer (heads, batch, seq, head_dim); tokens are axis 0 of
# the token-major packed layout (total, heads * head_dim) and axis 1 of the
# head-major one (heads, total, head_dim).
TOKEN_MAJOR_SEQ_AXIS = 1
HEAD_MAJOR_SEQ_AXIS = 2
TOKEN_MAJOR_PACKED_AXIS = 0
HEAD_MAJOR_PACKED_AXIS = 1
AXIS_NAMES = {
    "b": "batch",
    "h": "nheads",
    "s": "seqlen",
    "t": "total",
    "d": "headdim",
}
# Note (david): prepare_rotary returns (batch, tokens, head_dim) packed cos/sin
# planes.
ROTARY_TOKEN_AXIS = 1


class HeadDimPackedCall(NamedTuple):
    """A dense or varlen call at HEAD_DIM_PACKED_KV as the kernels run it:
    each KV head's K and V packed into one row of KV_PARTS * head_dim lanes,
    the row passed as both K and V, so the output's upper lanes are P @ V;
    q padded with zeros to the row width, so its scores read the row's K half
    alone; the softmax scale defaulting on q's own head_dim. head_dim is the
    token-major split of the padded q and the rows, None head-major."""

    q: jax.Array
    kv: jax.Array
    softmax_scale: float
    head_dim: int | None

    def unpack_output(
        self, outputs: jax.Array | tuple[jax.Array, jax.Array]
    ) -> jax.Array | tuple[jax.Array, jax.Array]:
        """The kernel's out, or (out, lse), at q's head_dim."""
        is_lse_returned = isinstance(outputs, tuple)
        out = outputs[0] if is_lse_returned else outputs
        if self.head_dim is None:
            out = out[..., HEAD_DIM_PACKED_KV:]
        else:
            *leading, width = out.shape
            out = out.reshape(*leading, width // self.head_dim, self.head_dim)
            out = out[..., HEAD_DIM_PACKED_KV:].reshape(*leading, -1)
        return (out, outputs[1]) if is_lse_returned else out


def is_head_dim_packed_call(
    head_dim_qk: int, head_dim_v: int, *, token_major: bool
) -> bool:
    """Whether a dense or varlen call runs with K and V packed along head_dim:
    q, K and V all at HEAD_DIM_PACKED_KV, token-major (no kernel takes that
    head_dim token-major) or on a chip that runs the explicit MXU pipeline. A
    head-major call elsewhere runs at head_dim itself, which is faster where
    the 128-lane build gets no MXU pipeline."""
    if not is_head_dim_packed(head_dim_qk) or head_dim_v != head_dim_qk:
        return False
    return token_major or is_mxu_pipeline_chip()


def head_dim_packed_call(
    q: jax.Array,
    k: jax.Array,
    v: jax.Array,
    *,
    token_major: bool,
    softmax_scale: float | None,
    rotary: tuple[jax.Array, jax.Array | None] | None,
    rotary_interleaved: bool,
) -> HeadDimPackedCall:
    """The HeadDimPackedCall of q, k and v at HEAD_DIM_PACKED_KV in one
    layout. rotary, prepare_rotary's (q, k) coefficients, rotates q and K
    before the packing: the kernels' fused RoPE spans the whole row."""
    row_width = KV_PARTS * HEAD_DIM_PACKED_KV

    def _split_heads(operand):
        # Note (david): a token-major operand fuses its heads into the last
        # axis, so each head is packed on a split-off head axis.
        if not token_major:
            return operand
        return operand.reshape(*operand.shape[:-1], -1, HEAD_DIM_PACKED_KV)

    def _rotate(heads, coefficients):
        if coefficients is None:
            return heads
        # Note (david): the coefficients are (1, tokens, head_dim); a
        # token-major head axis sits after the tokens.
        if token_major:
            coefficients = coefficients.reshape(-1, 1, HEAD_DIM_PACKED_KV)
        return rotate_heads(heads, coefficients, interleaved=rotary_interleaved)

    def _join_heads(heads, operand):
        return heads.reshape(*operand.shape[:-1], -1) if token_major else heads

    q_coefficients, k_coefficients = (None, None) if rotary is None else rotary
    q_heads = _rotate(_split_heads(q), q_coefficients)
    k_heads = _rotate(_split_heads(k), k_coefficients)
    head_pad = [(0, 0)] * (q_heads.ndim - 1) + [
        (0, row_width - HEAD_DIM_PACKED_KV)
    ]
    rows = jnp.concatenate([k_heads, _split_heads(v)], axis=-1)
    return HeadDimPackedCall(
        q=_join_heads(jnp.pad(q_heads, head_pad), q),
        kv=_join_heads(rows, k),
        softmax_scale=(
            1.0 / math.sqrt(HEAD_DIM_PACKED_KV)
            if softmax_scale is None
            else softmax_scale
        ),
        head_dim=row_width if token_major else None,
    )


def pad_seqlen(seqlen: int) -> int:
    return round_up(seqlen, NUM_LANES)


def pad_axis(operand: jax.Array, axis: int, num_pad: int) -> jax.Array:
    if num_pad == 0:
        return operand
    else:
        return jnp.pad(
            operand,
            [(0, num_pad if dim == axis else 0) for dim in range(operand.ndim)],
        )


def descale_scalar(
    descale: float | jax.Array | None, arg_name: str
) -> jax.Array:
    """One per-tensor KV descale as an f32 scalar, possibly traced; None
    is 1."""
    descale = jnp.asarray(1.0 if descale is None else descale, jnp.float32)
    if descale.size != 1:
        raise ValueError(
            f"{arg_name} must be one per-tensor value; got shape"
            f" {descale.shape}."
        )
    return descale.reshape(())


def check_sinks(sinks: jax.Array | None, nheads: int) -> jax.Array | None:
    """sinks as a (nheads,) float32 array, or None."""
    if sinks is None:
        return None
    sinks = jnp.asarray(sinks)
    if sinks.shape != (nheads,) or not jnp.issubdtype(
        sinks.dtype, jnp.floating
    ):
        raise ValueError(
            f"learnable_sink must be a ({nheads},) float array, one logit per"
            f" query head; got {sinks.shape} {sinks.dtype}."
        )
    return sinks.astype(jnp.float32)


def parse_token_major(
    q: jax.Array,
    k: jax.Array,
    v: jax.Array,
    head_dim: int | None,
    expected_rank: int,
) -> tuple[int, int, int, int]:
    if head_dim is None:
        raise ValueError(
            "token-major (fused head_dim) inputs require head_dim=; the fused"
            f" width alone cannot determine the head split (got {q.shape=})."
        )
    if type(head_dim) is not int:
        raise ValueError(
            f"head_dim must be a static python int; got {head_dim!r}."
        )
    if head_dim <= 0 or (
        head_dim % NUM_LANES and not is_head_dim_packed(head_dim)
    ):
        raise ValueError(
            "token-major inputs require head_dim % 128 == 0 or head_dim"
            f" {HEAD_DIM_PACKED_KV}; got {head_dim}."
        )
    if k.ndim != expected_rank or v.ndim != expected_rank:
        raise ValueError(
            f"q/k/v ranks must match; got {q.shape=}, {k.shape=}, {v.shape=}."
        )
    if q.shape[-1] % head_dim or k.shape[-1] % head_dim:
        raise ValueError(
            f"head_dim {head_dim} must divide q/k fused widths; got"
            f" {q.shape=}, {k.shape=}."
        )
    nheads = q.shape[-1] // head_dim
    nheads_k = k.shape[-1] // head_dim
    if v.shape[-1] % nheads_k:
        raise ValueError(
            f"v fused width {v.shape[-1]} must be a multiple of"
            f" nheads_k {nheads_k}."
        )
    head_dim_v = v.shape[-1] // nheads_k
    if is_head_dim_packed(head_dim) or is_head_dim_packed(head_dim_v):
        is_head_dim_v_valid = is_head_dim_packed_call(
            head_dim, head_dim_v, token_major=True
        )
    else:
        is_head_dim_v_valid = head_dim_v % NUM_LANES == 0
    if not is_head_dim_v_valid:
        raise ValueError(
            "token-major requires head_dim_v % 128 == 0, or q, K and V all at"
            f" head_dim {HEAD_DIM_PACKED_KV}; got head_dim {head_dim},"
            f" head_dim_v {head_dim_v}."
        )
    return nheads, nheads_k, head_dim, head_dim_v


def parse_qkv(
    q: jax.Array,
    k: jax.Array,
    v: jax.Array,
    head_dim: int | None,
    token_major: bool,
    expected_rank: int,
    axes: str,
) -> tuple[int, int, int, int]:
    """nheads, nheads_k, head_dim_qk, head_dim_v of q/k/v.

    axes names the head-major layout's axes ("bhsd", "hbsd" or "thd": batch,
    heads, seqlen, total tokens, head_dim); token-major inputs fuse the heads
    into the last axis instead.
    """
    if token_major:
        if q.ndim != expected_rank:
            raise ValueError(
                f"token_major=True expects {expected_rank}-D (..., seqlen,"
                f" nheads * head_dim) q/k/v; got {q.shape=}. Pass"
                f" token_major=False for {expected_rank + 1}-D inputs."
            )
        nheads, nheads_k, head_dim_qk, head_dim_v = parse_token_major(
            q, k, v, head_dim, expected_rank
        )
        batch_axes = range(expected_rank - 2)
    else:
        if head_dim is not None:
            raise ValueError(
                "head_dim is only meaningful for token-major (..., seqlen,"
                f" nheads * head_dim) inputs; {expected_rank}-D inputs carry"
                " the split in their shape."
            )
        if any(operand.ndim != expected_rank for operand in (q, k, v)):
            layout = ", ".join(AXIS_NAMES[name] for name in axes)
            raise ValueError(
                f"q/k/v must be {expected_rank}-D ({layout}); got {q.shape=},"
                f" {k.shape=}, {v.shape=}."
            )
        if q.shape[-1] != k.shape[-1]:
            raise ValueError(f"Incompatible shapes: {q.shape=} vs {k.shape=}.")
        head_axis = axes.index("h")
        nheads, head_dim_qk = q.shape[head_axis], q.shape[-1]
        nheads_k, head_dim_v = k.shape[head_axis], v.shape[-1]
        batch_axes = [axis for axis, name in enumerate(axes) if name == "b"]
    if any(q.shape[axis] != k.shape[axis] for axis in batch_axes):
        raise ValueError(f"Incompatible shapes: {q.shape=} vs {k.shape=}.")
    # Note (david): v may differ from k in head_dim only (MLA-style), since the
    # kernel sizes the qk and v head dims independently.
    if k.shape[:-1] != v.shape[:-1]:
        raise ValueError(
            f"k and v must share every axis but head_dim; got {k.shape=},"
            f" {v.shape=}."
        )
    if nheads % nheads_k:
        raise ValueError(f"{nheads=} must be a multiple of {nheads_k=}.")
    if not q.dtype == k.dtype == v.dtype == jnp.bfloat16:
        raise NotImplementedError(
            f"Only bfloat16 is supported on TPU (v0); got {q.dtype=},"
            f" {k.dtype=}, {v.dtype=}."
        )
    return nheads, nheads_k, head_dim_qk, head_dim_v


def check_common_kwargs(
    window_size: tuple[int, int],
    dropout_p: float = 0.0,
    softcap: float = 0.0,
    alibi_slopes: jax.Array | None = None,
    deterministic: bool = False,
    return_attn_probs: bool = False,
) -> tuple[int, int]:
    if dropout_p != 0.0:
        raise NotImplementedError("dropout_p is not supported on TPU (v0).")
    # Note (david): window_size comes back as a tuple so it can key the kernel
    # cache.
    window_size = tuple(window_size)
    if len(window_size) != 2 or any(
        bound != -1 and bound < 0 for bound in window_size
    ):
        raise ValueError(
            "window_size must be a 2-tuple of -1 (unbounded) or non-negative"
            f" ints; got {window_size}."
        )
    if softcap < 0.0:
        raise ValueError(f"softcap must be non-negative; got {softcap}.")
    if alibi_slopes is not None:
        raise NotImplementedError("alibi_slopes is not supported on TPU (v0).")
    if deterministic:
        raise NotImplementedError(
            "deterministic is not supported on TPU (v0); the forward kernel is"
            " deterministic already."
        )
    if return_attn_probs:
        raise NotImplementedError(
            "return_attn_probs is not supported on TPU (v0)."
        )
    return window_size


def make_variant(
    softmax_scale: float,
    *,
    softcap: float,
    causal: bool,
    window_size: tuple[int, int],
    learnable_sink: jax.Array | None,
    return_lse: bool,
    causal_offset: int = 0,
    runtime_causal_offset: bool = False,
    has_kv_scales: bool = False,
) -> Variant:
    """The Variant of one call from its user kwargs: softmax_scale resolved,
    window_size as check_common_kwargs returns it, and learnable_sink, which
    stays a kernel operand, only marking that the build takes sinks.

    softmax_scale may be any concrete scalar, a 0-d array included; it is
    taken as a Python float, since the Variant keys the kernel cache.
    """
    return Variant(
        softmax_scale=float(softmax_scale),
        softcap=softcap,
        causal=causal,
        window_size=window_size,
        causal_offset=causal_offset,
        runtime_causal_offset=runtime_causal_offset,
        has_sinks=learnable_sink is not None,
        has_kv_scales=has_kv_scales,
        return_lse=return_lse,
    )
