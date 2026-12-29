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

"""flash_attn_func gradients through the general multi-block backward.

test_prefill caps interpret-mode sequences at 256 tokens, where the analytic
backward blocks cover the whole sequence and every MHA build runs the
single-block folded kernel. Here the backward blocks are forced below the
sequence length, so bwd_body's multi-block loop (several q and kv blocks,
diagonal and off-diagonal tiles) runs on CPU too. The head fold is the one a
multi-block build takes: None under GQA/MQA, 1 otherwise. Token-major d64 packs
K and V into 128-lane rows before the kernel, so its backward runs at d128.
The pass criterion is test_prefill's: error from the f32 reference at most
rtol times that of the bf16 reference, plus arithmetic rounding.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from flywheel_tpu import flash_attn_func
from flywheel_tpu.softmax_attention.bwd import autograd
from flywheel_tpu.softmax_attention.config import BlockSizes
from tests.softmax_attention.util import attention_ref, randn

INTERPRET = jax.default_backend() != "tpu"
SEQLEN = 512
NHEADS = 4
# Two q blocks and two kv blocks, each kv block in two compute tiles.
FORCED_BLOCKS = BlockSizes(
    block_q=256, block_kv=256, block_kv_compute=128, block_q_compute=256
)


def max_abs(x):
    return jnp.abs(x.astype(jnp.float32)).max(initial=0.0).item()


def mean_abs(x):
    return jnp.abs(x.astype(jnp.float32)).mean().item()


def arithmetic_atol(ref):
    return 3 * float(jnp.finfo(ref.dtype).eps) * max_abs(ref)


@pytest.fixture(name="forced_multi_block")
def fixture_forced_multi_block(monkeypatch):
    """Patches the backward config to FORCED_BLOCKS and records each build."""
    resolve = autograd.resolve_bwd_config
    builds = []

    def resolve_forced(*args, **kwargs):
        _, head_fold = resolve(*args, **kwargs)
        if head_fold is not None:
            head_fold = 1
        builds.append(head_fold)
        return FORCED_BLOCKS, head_fold

    monkeypatch.setattr(autograd, "resolve_bwd_config", resolve_forced)
    return builds


@pytest.mark.parametrize("q_scale", [1.0, 4.0])
@pytest.mark.parametrize("causal", [False, True])
@pytest.mark.parametrize(
    "d,nheads_kv,token_major",
    [
        (64, NHEADS, False),
        (128, NHEADS, False),
        (256, NHEADS, False),
        (128, 2, False),
        (128, 1, False),
        (64, NHEADS, True),
        (128, NHEADS, True),
    ],
)
def test_multi_block_backward(
    forced_multi_block, d, nheads_kv, token_major, causal, q_scale
):
    rng = np.random.default_rng(0)
    # q_scale 4 sharpens the softmax (logit std about 4), so rounding p and dS
    # to bf16 is exercised away from near-uniform attention.
    q = randn(rng, (1, SEQLEN, NHEADS, d)) * q_scale
    k = randn(rng, (1, SEQLEN, nheads_kv, d))
    v = randn(rng, (1, SEQLEN, nheads_kv, d))
    g = randn(rng, (1, SEQLEN, NHEADS, d))

    def to_kernel(x):
        if token_major:
            return x.reshape(*x.shape[:2], -1)
        return jnp.swapaxes(x, 1, 2)

    def attn(q, k, v):
        out = flash_attn_func(
            *map(to_kernel, (q, k, v)),
            causal=causal,
            interpret=INTERPRET,
            token_major=token_major,
            head_dim=d if token_major else None,
        )
        if token_major:
            return out.reshape(*out.shape[:2], NHEADS, d)
        return jnp.swapaxes(out, 1, 2)

    def attn_ref(q, k, v, **kwargs):
        return attention_ref(q, k, v, causal=causal, **kwargs)[0]

    grads = jax.vjp(attn, q, k, v)[1](g)
    assert forced_multi_block, "the backward never resolved a config"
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
        print(f"{name} max diff: {max_abs(grad - grad_ref)}")
        print(f"{name} mean diff: {mean_abs(grad - grad_ref)}")
        print(
            f"{name} bf16 reference max diff: {max_abs(grad_bf16 - grad_ref)}"
        )
        print(
            f"{name} bf16 reference mean diff: {mean_abs(grad_bf16 - grad_ref)}"
        )
        assert bool(jnp.isfinite(grad.astype(jnp.float32)).all()), name
        atol = arithmetic_atol(grad_ref) + 1e-4
        assert (
            max_abs(grad - grad_ref) <= 2 * max_abs(grad_bf16 - grad_ref) + atol
        ), name
