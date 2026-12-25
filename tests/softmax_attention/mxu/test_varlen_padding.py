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

"""pad_to_blocks and run_padded_to_blocks pad and slice the token axis of
head-major (heads, seq, d) and token-major (tokens, heads * d) operands, never
the fused heads * d lanes of a token-major row."""

import jax.numpy as jnp
import pytest

from flywheel_tpu.softmax_attention.config import BlockSizes, TokenMajorInfo
from flywheel_tpu.softmax_attention.mxu.config import MXU_COLUMNS
from flywheel_tpu.softmax_attention.mxu.kernels.varlen import (
    pad_to_blocks,
    run_padded_to_blocks,
)
from flywheel_tpu.softmax_attention.traits import FwdTraits

NUM_Q_HEADS = 8
NUM_KV_HEADS = 2
HEAD_DIM = 128
BLOCK = 512


def varlen_traits(token_major):
    return FwdTraits(
        block_sizes=BlockSizes(
            block_q=BLOCK,
            block_kv=BLOCK,
            block_kv_compute=MXU_COLUMNS,
            block_q_compute=MXU_COLUMNS,
        ),
        num_q_heads=NUM_Q_HEADS,
        num_kv_heads=NUM_KV_HEADS,
        head_dim_qk=HEAD_DIM,
        head_dim_v=HEAD_DIM,
        head_fold=1,
        token_major=(
            TokenMajorInfo(
                batch=None,
                num_q_heads=NUM_Q_HEADS,
                num_kv_heads=NUM_KV_HEADS,
                head_dim_qk=HEAD_DIM,
                head_dim_v=HEAD_DIM,
            )
            if token_major
            else None
        ),
        transposed_pv=False,
        is_per_seq=True,
        guard_threshold=60.0,
        uses_mxu_pipeline=True,
    )


def operands(token_major, num_tokens):
    if token_major:
        shapes = [
            (num_tokens, NUM_Q_HEADS * HEAD_DIM),
            (num_tokens, NUM_KV_HEADS * HEAD_DIM),
            (num_tokens, NUM_KV_HEADS * HEAD_DIM),
        ]
    else:
        shapes = [
            (NUM_Q_HEADS, num_tokens, HEAD_DIM),
            (NUM_KV_HEADS, num_tokens, HEAD_DIM),
            (NUM_KV_HEADS, num_tokens, HEAD_DIM),
        ]
    return [jnp.ones(shape, jnp.bfloat16) for shape in shapes]


def with_tokens(shape, num_tokens):
    *lead, _, lanes = shape
    return (*lead, num_tokens, lanes)


# Note: 1000 tokens already cover a block and the kv rows (256 lanes) are
# narrower than one, the shape of the GQA token-major case that used to come
# back 512 lanes wide; 200 tokens need token padding in both layouts.
@pytest.mark.parametrize("token_major", [False, True])
@pytest.mark.parametrize("num_tokens", [200, 1000])
def test_pad_to_blocks_pads_tokens_only(token_major, num_tokens):
    q, k, v = operands(token_major, num_tokens)
    rotary = (
        jnp.ones((1, num_tokens, HEAD_DIM), jnp.float32),
        jnp.ones((1, num_tokens, HEAD_DIM), jnp.float32),
    )
    padded_q, padded_k, padded_v, padded_rotary, sched = pad_to_blocks(
        q, k, v, rotary, varlen_traits(token_major)
    )
    padded_tokens = max(num_tokens, BLOCK)
    assert padded_q.shape == with_tokens(q.shape, padded_tokens)
    assert padded_k.shape == with_tokens(k.shape, padded_tokens)
    assert padded_v.shape == with_tokens(v.shape, padded_tokens)
    for coeff in padded_rotary:
        assert coeff.shape == (1, padded_tokens, HEAD_DIM)
    assert sched.padded_total_q == padded_tokens
    assert sched.padded_total_k == padded_tokens


@pytest.mark.parametrize("token_major", [False, True])
@pytest.mark.parametrize("return_lse", [False, True])
def test_run_padded_to_blocks_slices_tokens_back(token_major, return_lse):
    num_tokens = 200
    q, k, v = operands(token_major, num_tokens)
    seen = {}

    def run_kernel(q, k, v, rotary, *, varlen_sched, traits):
        del v, rotary, traits
        seen["q"], seen["k"], seen["sched"] = q.shape, k.shape, varlen_sched
        o = jnp.zeros(q.shape, q.dtype)
        if not return_lse:
            return o
        lse = jnp.zeros((NUM_Q_HEADS, q.shape[-2]), jnp.float32)
        return o, lse

    outputs = run_padded_to_blocks(
        run_kernel,
        q,
        k,
        v,
        None,
        varlen_traits(token_major),
        return_lse=return_lse,
    )
    assert seen["q"] == with_tokens(q.shape, BLOCK)
    assert seen["k"] == with_tokens(k.shape, BLOCK)
    assert seen["sched"].padded_total_q == BLOCK
    if return_lse:
        o, lse = outputs
        assert lse.shape == (NUM_Q_HEADS, num_tokens)
    else:
        o = outputs
    assert o.shape == q.shape
