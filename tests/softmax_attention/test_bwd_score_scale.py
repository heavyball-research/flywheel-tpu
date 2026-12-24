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

"""The backward recomputes the forward's logits.

p = exp2(logits - lse) is normalized only if the backward's logits are the
ones the forward's lse came from. The explicit MXU forward (a chip with MXU
accumulators) scales the f32 scores of the raw q, while the other forwards
round q * q_scale to q's dtype first; the two differ by the bf16 rounding of
q, which is large next to a peaked softmax's lse.

The CPU interpreter cannot build the MXU forward, so attn_with_vjp gets a
pure-JAX stand-in for build_kernel: it computes the logits either way and
reports which in traits.uses_mxu_pipeline, as get_kernel's builds do. The real
backward kernels then run on its out and lse. dV depends on the logits only
through p, so its error isolates the pairing: a mismatched backward misses
the f32 reference by several times the bf16 rounding of dV. On a chip with
MXU accumulators, test_mxu_forward_bwd runs the same check through
flash_attn_func.
"""

import functools
import math
import types

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from flywheel_tpu import flash_attn_func
from flywheel_tpu.softmax_attention.bwd import autograd
from flywheel_tpu.softmax_attention.bwd.kernels import bwd as bwd_kernels
from flywheel_tpu.softmax_attention.config import BlockSizes
from flywheel_tpu.softmax_attention.dispatch import get_kernel
from flywheel_tpu.softmax_attention.inputs import make_variant
from tests.softmax_attention.util import (
    MASK_VALUE,
    attention_ref,
    requires_mxu_accumulators,
)

NHEADS = 4
HEAD_DIM = 128
# Logit std about 4, as in test_prefill's peaked cases.
QK_SCALE = 2.0
# Two q blocks and two kv blocks at 512 tokens.
MULTI_BLOCKS = BlockSizes(
    block_q=256, block_kv=256, block_kv_compute=128, block_q_compute=256
)


def _logits(q, k, variant, scales_scores):
    """Log2-unit logits of head-major q (h, sq, d) and k (h, sk, d), scaled as
    the explicit MXU forward does (scales_scores) or as the others do, and
    which of them are visible."""
    f32 = jnp.float32

    def _scores(q_operand):
        return jnp.einsum(
            "hqd,hkd->hqk",
            q_operand,
            k.astype(f32),
            precision=jax.lax.Precision.HIGHEST,
        )

    if scales_scores:
        logits = _scores(q.astype(f32)) * variant.q_scale
    else:
        # The rounded q's logits with the raw q's derivatives: the backward
        # takes dq/dk from the raw q, so the rounding only shifts the logits.
        q_scaled = q.astype(f32) * variant.q_scale
        q_rounded = q_scaled.astype(jnp.bfloat16).astype(f32)
        raw_logits = _scores(q_scaled)
        logits = raw_logits + jax.lax.stop_gradient(
            _scores(q_rounded) - raw_logits
        )
    q_len, kv_len = logits.shape[1:]
    if variant.causal:
        is_visible = (
            jnp.arange(kv_len)[None, :]
            <= jnp.arange(q_len)[:, None] + variant.causal_offset
        )
    else:
        is_visible = jnp.ones((q_len, kv_len), bool)
    return jnp.where(is_visible, logits, MASK_VALUE), is_visible


def _attention(q, k, v, variant, scales_scores):
    """(out, natural-log lse) in f32 for head-major q, k and v; a row with no
    visible key has out 0 and lse -inf, as the kernels write it."""
    group = q.shape[0] // k.shape[0]
    k, v = (jnp.repeat(x, group, axis=0) for x in (k, v))
    logits, is_visible = _logits(q, k, variant, scales_scores)
    lse_log2 = jax.nn.logsumexp(logits * math.log(2.0), axis=-1) / math.log(2.0)
    p = jnp.where(is_visible, jnp.exp2(logits - lse_log2[..., None]), 0.0)
    out = jnp.einsum(
        "hqk,hkd->hqd",
        p,
        v.astype(jnp.float32),
        precision=jax.lax.Precision.HIGHEST,
    )
    has_key = is_visible.any(axis=-1)
    return out, jnp.where(has_key, lse_log2 * math.log(2.0), -jnp.inf)


def _head_major(x):
    """(batch, seq, heads * HEAD_DIM) -> (batch * heads, seq, HEAD_DIM)."""
    batch, seq_len, width = x.shape
    x = x.reshape(batch, seq_len, width // HEAD_DIM, HEAD_DIM)
    return x.transpose(0, 2, 1, 3).reshape(-1, seq_len, HEAD_DIM)


def _token_major(x, batch):
    """_head_major's inverse."""
    heads, seq_len, head_dim = x.shape
    x = x.reshape(batch, heads // batch, seq_len, head_dim)
    return x.transpose(0, 2, 1, 3).reshape(batch, seq_len, -1)


def _stand_in_forward(q, k, v, *, traits, variant, token_major):
    batch = q.shape[0]
    if token_major:
        q, k, v = map(_head_major, (q, k, v))
    out, lse = _attention(q, k, v, variant, traits.uses_mxu_pipeline)
    out = out.astype(q.dtype)
    if token_major:
        out = _token_major(out, batch)
    if variant.return_lse:
        return out, lse
    return out


def _stand_in_build_kernel(uses_mxu_pipeline, token_major):
    traits = types.SimpleNamespace(uses_mxu_pipeline=uses_mxu_pipeline)

    def build_kernel(*, variant):
        return functools.partial(
            _stand_in_forward,
            traits=traits,
            variant=variant,
            token_major=token_major,
        )

    return build_kernel


def rel_rms(x, ref):
    x, ref = (y.astype(jnp.float32) for y in (x, ref))
    return float(jnp.sqrt(jnp.mean((x - ref) ** 2) / jnp.mean(ref**2)))


def check_grads(grads, grads_ref):
    """Assert each gradient's rel rms error from the f32 reference is within
    a few times its own bf16 rounding: 2x for dV, which depends on the logits
    only through p; 4x for dQ and dK, which also carry delta = rowsum(dO * O)
    from the bf16 out."""
    failures = {}
    for name, grad, grad_ref in zip(("dQ", "dK", "dV"), grads, grads_ref):
        assert bool(jnp.isfinite(grad.astype(jnp.float32)).all()), name
        error = rel_rms(grad, grad_ref)
        rounding = rel_rms(grad_ref.astype(grad.dtype), grad_ref)
        print(f"{name} rel rms error {error:.3g}, bf16 rounding {rounding:.3g}")
        if error > (2.0 if name == "dV" else 4.0) * rounding:
            failures[name] = (error, rounding)
    assert not failures, failures


@pytest.mark.parametrize("uses_mxu_pipeline", [False, True])
@pytest.mark.parametrize(
    "build,q_len,kv_len,nheads_kv,causal,token_major",
    [
        # One block of 4 folded heads: flash_attn_bwd_folded.
        ("folded", 256, 256, NHEADS, True, False),
        ("folded", 256, 256, NHEADS, False, False),
        ("folded", 256, 256, NHEADS, True, True),
        # bwd_body over 2 x 2 blocks: MHA, GQA, token-major.
        ("multi_block", 512, 512, NHEADS, True, False),
        ("multi_block", 512, 512, 2, False, False),
        ("multi_block", 512, 512, NHEADS, True, True),
        # bwd_body with causal offsets: MQA at +256, and GQA at -256, whose
        # first 256 rows see no key (lse -inf).
        ("analytic", 256, 512, 1, True, False),
        ("analytic", 512, 256, 2, True, False),
        # bwd_body per q-row chunk (flash_attn_bwd_q_chunked).
        ("q_chunked", 512, 512, NHEADS, True, False),
    ],
)
def test_bwd_matches_forward_logits(
    monkeypatch,
    uses_mxu_pipeline,
    build,
    q_len,
    kv_len,
    nheads_kv,
    causal,
    token_major,
):
    if build in ("multi_block", "q_chunked"):
        resolve = autograd.resolve_bwd_config

        def resolve_multi_block(*args, **kwargs):
            _, head_fold = resolve(*args, **kwargs)
            return MULTI_BLOCKS, None if head_fold is None else 1

        monkeypatch.setattr(autograd, "resolve_bwd_config", resolve_multi_block)
    if build == "q_chunked":
        # One q block's f32 dq per chunk.
        monkeypatch.setattr(
            bwd_kernels,
            "DQ_ACC_VMEM_LIMIT_BYTES",
            MULTI_BLOCKS.block_q * HEAD_DIM * 4,
        )
    rng = np.random.default_rng(0)

    def randn(nheads, seq_len, scale=1.0):
        x = jnp.asarray(
            rng.standard_normal((nheads, seq_len, HEAD_DIM)) * scale,
            dtype=jnp.bfloat16,
        )
        return _token_major(x, 1) if token_major else x

    q = randn(NHEADS, q_len, QK_SCALE)
    k = randn(nheads_kv, kv_len, QK_SCALE)
    v = randn(nheads_kv, kv_len)
    do = randn(NHEADS, q_len)
    variant = make_variant(
        HEAD_DIM**-0.5,
        softcap=0.0,
        causal=causal,
        window_size=(-1, -1),
        learnable_sink=None,
        return_lse=False,
        causal_offset=kv_len - q_len,
    )

    grads = jax.vjp(
        functools.partial(
            autograd.attn_with_vjp,
            build_kernel=_stand_in_build_kernel(uses_mxu_pipeline, token_major),
            variant=variant,
            interpret=True,
            token_major=token_major,
            head_dim=HEAD_DIM if token_major else None,
        ),
        q,
        k,
        v,
    )[1](do)

    def reference(q, k, v):
        if token_major:
            q, k, v = map(_head_major, (q, k, v))
        out = _attention(q, k, v, variant, uses_mxu_pipeline)[0]
        return _token_major(out, 1) if token_major else out

    grads_ref = jax.vjp(reference, *(x.astype(jnp.float32) for x in (q, k, v)))[
        1
    ](do.astype(jnp.float32))
    check_grads(grads, grads_ref)


@requires_mxu_accumulators
@pytest.mark.parametrize("nheads_kv", [NHEADS, 1])
def test_mxu_forward_bwd(nheads_kv):
    seq_len = 4096
    variant = make_variant(
        HEAD_DIM**-0.5,
        softcap=0.0,
        causal=True,
        window_size=(-1, -1),
        learnable_sink=None,
        return_lse=True,
    )
    kernel = get_kernel(
        NHEADS, nheads_kv, seq_len, seq_len, variant, False, HEAD_DIM, HEAD_DIM
    )
    assert kernel.keywords["traits"].uses_mxu_pipeline
    rng = np.random.default_rng(0)

    def randn(nheads, scale=1.0):
        return jnp.asarray(
            rng.standard_normal((1, seq_len, nheads, HEAD_DIM)) * scale,
            dtype=jnp.bfloat16,
        )

    q, k = randn(NHEADS, QK_SCALE), randn(nheads_kv, QK_SCALE)
    v, do = randn(nheads_kv), randn(NHEADS)

    def attn(q, k, v):
        return jnp.swapaxes(
            flash_attn_func(
                *(jnp.swapaxes(x, 1, 2) for x in (q, k, v)), causal=True
            ),
            1,
            2,
        )

    grads = jax.vjp(attn, q, k, v)[1](do)
    grads_ref = jax.vjp(
        lambda *qkv: attention_ref(*qkv, causal=True)[0],
        *(x.astype(jnp.float32) for x in (q, k, v)),
    )[1](do.astype(jnp.float32))
    check_grads(grads, grads_ref)
