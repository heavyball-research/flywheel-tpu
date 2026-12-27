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

"""DSA data flow checks that do not require a physical TPU."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from flywheel_tpu.sparse_attention.common.utils import (
    chunk_starts,
    token_positions,
)
from flywheel_tpu.sparse_attention.dsa import attention
from flywheel_tpu.sparse_attention.dsa.attention import (
    dsa_attention,
    dsa_attention_from_indices,
    dsa_indices,
)
from flywheel_tpu.sparse_attention.dsa.cache_write import dsa_cache_shapes
from flywheel_tpu.sparse_attention.dsa.indexer import index_cache_shape
from flywheel_tpu.sparse_attention.dsa.routing import (
    MODE_MASKED_DENSE,
    MODE_SPARSE,
    MODE_UNION,
    request_modes,
)
from flywheel_tpu.sparse_attention.dsa.selection import (
    assemble_indices,
    chunk_lengths,
)
from flywheel_tpu.sparse_attention.dsa.union_attention import token_unions


def test_overlapping_chunks_preserve_causal_positions():
    """The last chunk overlaps its predecessor. Keep the earlier selection."""
    cu_q_lens = jnp.array([0, 3, 3, 10, 13], jnp.int32)
    kv_lens = jnp.array([24, 0, 15, 31], jnp.int32)
    num_tokens, size = 16, 6
    expected = token_positions(cu_q_lens, kv_lens, num_tokens)[1]
    pieces = []
    for first in chunk_starts(num_tokens, size):
        cu_chunk, kv_chunk = chunk_lengths(cu_q_lens, kv_lens, first, size)
        _, position = token_positions(cu_chunk, kv_chunk, size)
        np.testing.assert_array_equal(position, expected[first : first + size])
        # Tag each row with its origin to distinguish duplicate positions.
        pieces.append((first, jnp.full((size, 1), first)))
    indices = assemble_indices(pieces, 13)
    np.testing.assert_array_equal(indices[:, 0], [0] * 6 + [6] * 6 + [10])


def test_mixed_union_boundaries():
    """Start unions at request boundaries, skipping sparse and dense rows."""
    cu_q_lens = jnp.array([0, 3, 67, 67, 77, 82], jnp.int32)
    kv_lens = jnp.array([40, 512, 0, 512, 5], jnp.int32)
    modes = request_modes(
        cu_q_lens, kv_lens, max_masked_dense_kv_len=3072, has_union=True
    )
    np.testing.assert_array_equal(
        modes,
        [MODE_SPARSE, MODE_MASKED_DENSE, MODE_SPARSE, MODE_UNION, MODE_UNION],
    )
    first, counts, positions, requests = token_unions(
        cu_q_lens, kv_lens, modes == MODE_UNION, num_unions=4
    )
    np.testing.assert_array_equal(first, [67, 75, 77, 82])
    np.testing.assert_array_equal(counts, [8, 2, 5, 0])
    np.testing.assert_array_equal(positions[:3], [502, 510, 0])
    np.testing.assert_array_equal(requests[:3], [3, 3, 4])


def test_causal_indices_skip_indexer():
    """A full causal prefix needs neither scores nor a SparseCore top-k."""
    tokens, top_k = 512, 128
    indices = dsa_indices(
        jnp.zeros((tokens, 16, 128), jnp.float8_e4m3fn),
        jnp.zeros((tokens, 16), jnp.float32),
        jnp.zeros(index_cache_shape(2, 128), jnp.uint8),
        jnp.array([0, 2, 2, 5], jnp.int32),
        jnp.array([4, 0, 3], jnp.int32),
        jnp.array([[0], [0], [1]], jnp.int32),
        max_seqlen_k=top_k,
        top_k=top_k,
    )
    expected = np.full((tokens, top_k), -1, np.int32)
    for row, length in enumerate((3, 4, 1, 2, 3)):
        expected[row, :length] = np.arange(length)
    np.testing.assert_array_equal(indices, expected)


def trace_attention(
    route, tokens, *, given, return_lse, device="TPU7x", batch=4
):
    """Trace real kernels on an abstract device, including both switch arms."""
    shape = jax.ShapeDtypeStruct
    heads, top_k, pages = 64, 256, batch * 16
    queries = (
        shape((tokens, heads, 512), jnp.bfloat16),
        shape((tokens, heads, 64), jnp.bfloat16),
        *(shape(s, jnp.int32) for s in dsa_cache_shapes(pages, 128)),
    )
    requests = (
        shape((batch + 1,), jnp.int32),
        shape((batch,), jnp.int32),
        shape((batch, pages // batch), jnp.int32),
    )
    kwargs = dict(
        max_seqlen_k=2048,
        sm_scale=0.0625,
        kv_scale=shape((), jnp.float32),
        return_lse=return_lse,
        route=route,
        chunk_tokens=64,
    )
    indices = shape((tokens, top_k), jnp.int32)
    mesh = jax.sharding.AbstractMesh(
        (1,),
        ("x",),
        axis_types=(jax.sharding.AxisType.Auto,),
        abstract_device=jax.sharding.AbstractDevice(device, 1, "tpu"),
    )
    with jax.sharding.use_abstract_mesh(mesh):
        if given:
            return dsa_attention_from_indices.trace(
                *queries, indices, *requests, **kwargs
            ).out_info
        return dsa_attention.trace(
            shape((tokens, 64, 128), jnp.float8_e4m3fn),
            shape((tokens, 64), jnp.float32),
            shape(index_cache_shape(pages, 128), jnp.uint8),
            *queries,
            *requests,
            top_k=top_k,
            return_indices=True,
            **kwargs,
        ).out_info


@pytest.mark.parametrize(
    "route,tokens,given,return_lse,device",
    [
        ("sparse", 133, False, True, "TPU7x"),
        ("masked_dense", 65, False, True, "TPU7x"),
        ("union", 131, True, False, "TPU v6 lite"),
        (None, 513, False, False, "TPU7x"),
        (None, 513, True, True, "TPU7x"),
    ],
)
def test_attention_paths(route, tokens, given, return_lse, device):
    """The same public outputs survive padding, reusing indices and mixing."""
    actual = trace_attention(
        route, tokens, given=given, return_lse=return_lse, device=device
    )
    expected = [jax.ShapeDtypeStruct((tokens, 64, 512), jnp.bfloat16)]
    if return_lse:
        expected.append(jax.ShapeDtypeStruct((64, tokens), jnp.float32))
    if not given:
        expected.append(jax.ShapeDtypeStruct((tokens, 256), jnp.int32))
    assert actual == (tuple(expected) if len(expected) > 1 else expected[0])


def test_pinned_union_rejects_lse():
    with pytest.raises(NotImplementedError, match="returns no lse"):
        trace_attention("union", 65, given=True, return_lse=True)


@pytest.mark.parametrize("given", [False, True])
def test_single_request_skips_mixed_passes(monkeypatch, given):
    """The single-request switch must not trace a mixed-batch sparse pass."""

    def unexpected_mixed(*args, **kwargs):
        del args, kwargs
        pytest.fail("Single-request attention traced the mixed-batch path.")

    monkeypatch.setattr(attention, "attend_mixed", unexpected_mixed)
    trace_attention(None, 513, given=given, return_lse=given, batch=1)
