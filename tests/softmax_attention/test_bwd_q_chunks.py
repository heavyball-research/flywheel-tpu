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

"""Q-row chunk sizing of the GQA/MQA backward under a VMEM limit.

A GQA group stages all of its q heads, so the general kernel's scratch is the
group's staging plus the f32 dq accumulator, and the fold gate checks the sum
against FOLD_VMEM_LIMIT_FRACTION of the VMEM limit. The chunk size has to
leave room for that staging. Off TPU the limit is v6e's 100 MiB, so these
tests patch it: 64 MiB is v7x's.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from flywheel_tpu import flash_attn_func
from flywheel_tpu.softmax_attention.bwd import autograd
from flywheel_tpu.softmax_attention.bwd.kernels import bwd
from flywheel_tpu.softmax_attention.config import BlockSizes
from flywheel_tpu.softmax_attention.dispatch import resolve_bwd_config
from flywheel_tpu.softmax_attention.inputs import (
    check_common_kwargs,
    make_variant,
)
from tests.softmax_attention.util import attention_ref, randn

INTERPRET = jax.default_backend() != "tpu"
MIB = 1024 * 1024


@pytest.fixture(name="chunk_rows")
def fixture_chunk_rows(monkeypatch):
    """Records the q length of each flash_attn_bwd call through the bwd
    module: the q chunks, plus the outer build when a test calls it there.
    autograd holds its own reference, so its outer call is not recorded."""
    flash_attn_bwd = bwd.flash_attn_bwd
    rows = []

    def recorded(q, *args, **kwargs):
        rows.append(q.shape[-2])
        return flash_attn_bwd(q, *args, **kwargs)

    monkeypatch.setattr(bwd, "flash_attn_bwd", recorded)
    return rows


def set_vmem_limit(monkeypatch, limit):
    monkeypatch.setattr(bwd, "vmem_limit_bytes", lambda: limit)


def gqa_variant(head_dim, causal):
    return make_variant(
        head_dim**-0.5,
        softcap=0.0,
        causal=causal,
        window_size=check_common_kwargs((-1, -1)),
        learnable_sink=None,
        return_lse=False,
    )


# (vmem limit, q heads per kv head, head_dim, seq_len, causal, chunk rows).
# The first three fail the fold gate without the staging-aware chunk size: an
# 8-head d128 group at block 1024 stages ~25 MB, which leaves ~28.5 MB of
# v7x's 53.7 MB gate for dq, not the 32 MiB half of the limit, and a 16-head
# group on v6e's limit is short in the same way. The last two already fit and
# keep their chunks.
SIZING_CASES = [
    (64 * MIB, 8, 128, 16384, True, [6144, 6144, 4096]),
    (64 * MIB, 8, 128, 8192, False, [4096, 4096]),
    (100 * MIB, 16, 128, 16384, True, [4096, 4096, 4096, 4096]),
    (100 * MIB, 8, 128, 16384, True, [8192, 8192]),
    (64 * MIB, 4, 128, 32768, False, [16384, 16384]),
]


@pytest.mark.parametrize(
    "limit,group,head_dim,seq_len,causal,expected_rows", SIZING_CASES
)
def test_gqa_chunks_fit_fold_gate(
    monkeypatch,
    chunk_rows,
    limit,
    group,
    head_dim,
    seq_len,
    causal,
    expected_rows,
):
    """Traces the default-config backward (no kernel runs) under limit."""
    set_vmem_limit(monkeypatch, limit)
    variant = gqa_variant(head_dim, causal)
    q = jax.ShapeDtypeStruct((group, seq_len, head_dim), jnp.bfloat16)
    kv = jax.ShapeDtypeStruct((1, seq_len, head_dim), jnp.bfloat16)
    lse = jax.ShapeDtypeStruct((group, seq_len), jnp.float32)
    block_sizes, head_fold = resolve_bwd_config(
        q, kv, kv, variant=variant, token_major=False, head_dim=None
    )

    def backward(q, k, v, o, lse, do):
        return bwd.flash_attn_bwd(
            q,
            k,
            v,
            o,
            lse,
            do,
            block_sizes=block_sizes,
            head_fold=head_fold,
            variant=variant,
        )

    jax.eval_shape(backward, q, kv, kv, q, lse, q)
    assert chunk_rows[1:] == expected_rows


def max_abs(x):
    return jnp.abs(x.astype(jnp.float32)).max(initial=0.0).item()


# 8 q heads per kv head at d128 in 128-row blocks: a q block's f32 dq is
# 0.5 MiB and the rest of the scratch estimate is 3 MiB. Under a 5 MiB limit
# the 512-row build fits dq_acc's half but not the fold gate, so it now runs
# as two chunks; under 6 MiB the 1024-row build was cut into two chunks that
# each failed the gate, and now runs as three.
NUMERIC_BLOCKS = BlockSizes(
    block_q=128, block_kv=128, block_kv_compute=128, block_q_compute=128
)
NUMERIC_CASES = [
    (5 * MIB, 512, [256, 256]),
    (6 * MIB, 1024, [384, 384, 256]),
]


@pytest.mark.parametrize("causal", [True, False])
@pytest.mark.parametrize("limit,seq_len,expected_rows", NUMERIC_CASES)
def test_gqa_chunked_backward_matches_reference(
    monkeypatch, chunk_rows, limit, seq_len, expected_rows, causal
):
    set_vmem_limit(monkeypatch, limit)
    resolve = autograd.resolve_bwd_config

    def resolve_small_blocks(*args, **kwargs):
        _, head_fold = resolve(*args, **kwargs)
        return NUMERIC_BLOCKS, head_fold

    monkeypatch.setattr(autograd, "resolve_bwd_config", resolve_small_blocks)
    num_heads, head_dim = 8, 128
    rng = np.random.default_rng(0)
    q = randn(rng, (1, seq_len, num_heads, head_dim))
    k = randn(rng, (1, seq_len, 1, head_dim))
    v = randn(rng, (1, seq_len, 1, head_dim))
    g = randn(rng, (1, seq_len, num_heads, head_dim))

    def attn(q, k, v):
        out = flash_attn_func(
            *(jnp.swapaxes(x, 1, 2) for x in (q, k, v)),
            causal=causal,
            interpret=INTERPRET,
        )
        return jnp.swapaxes(out, 1, 2)

    def attn_ref(q, k, v, **kwargs):
        return attention_ref(q, k, v, causal=causal, **kwargs)[0]

    grads = jax.vjp(attn, q, k, v)[1](g)
    assert chunk_rows == expected_rows
    grads_ref = jax.vjp(attn_ref, q, k, v)[1](g)
    grads_bf16 = jax.vjp(
        lambda q, k, v: attn_ref(q, k, v, upcast=False, reorder_ops=True),
        q,
        k,
        v,
    )[1](g)
    for name, grad, grad_ref, grad_bf16 in zip(
        ("dQ", "dK", "dV"), grads, grads_ref, grads_bf16
    ):
        assert bool(jnp.isfinite(grad.astype(jnp.float32)).all()), name
        atol = 3 * float(jnp.finfo(grad_ref.dtype).eps) * max_abs(grad_ref)
        assert (
            max_abs(grad - grad_ref)
            <= 2 * max_abs(grad_bf16 - grad_ref) + atol + 1e-4
        ), name
