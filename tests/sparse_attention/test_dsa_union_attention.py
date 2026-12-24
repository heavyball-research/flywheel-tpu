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

"""The union attention of some of a call's unions, against the reference
sparse MLA on their tokens' rows; and of every token's unions from scores,
each chunk's top-k, union and gather in one SparseCore call."""

import dataclasses
import functools
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from flywheel_tpu.core.tpu import NUM_LANES
from flywheel_tpu.sparse_attention.dsa.attention import (
    assemble_indices,
    attend_selected,
    dsa_attention,
)
from flywheel_tpu.sparse_attention.dsa.cache_write import dsa_cache_shapes
from flywheel_tpu.sparse_attention.dsa.indexer import (
    index_cache_shape,
    score_columns,
)
from flywheel_tpu.sparse_attention.dsa.sparse_mla import chunk_starts
from flywheel_tpu.sparse_attention.dsa.union_attention import (
    attend_given,
    chunk_union_slots,
    max_unions,
    token_unions,
    union_pass,
)
from tests.softmax_attention.mla.reference import SM_SCALE, check_is_allclose
from tests.sparse_attention.dsa_reference import (
    dsa_split_cache,
    grid_params,
    indexer_row_lengths,
    indexer_topk,
    make_dsa_case,
    param_id,
    sparse_mla_reference,
)

requires_tpu = pytest.mark.skipif(
    jax.default_backend() != "tpu", reason="the DSA kernels need a SparseCore"
)

# Note (david): test_dsa_sparse_mla's tolerances.
OUT_TOL = dict(abs_tol=1.8e-2, rel_tol=2.01 / 128, cos_diff_tol=5.5e-4)
# Note (david): a few selected slots hold -1 or positions past their token,
# and the slots past each token's positions name positions it sees.
PARAMS = grid_params(h_q=64, has_dropped_slots=True, has_stale_slots=True)
# The dropped request leaves unions without tokens between the kept ones.
KEPT_REQUESTS = (0, 2)
# Note (david): chunks whose window ends cut a kept request's union; the last
# chunk overlaps the one before it.
MAX_CHUNK_TOKENS = 64


@pytest.mark.parametrize(
    "q_lens,chunk_tokens,valid",
    [
        ((8,), 2, False),
        ((1, 8, 3), 4, False),
        ((5, 8, 5), 6, False),
        ((8,), 4, True),
        ((1, 16, 7), 8, True),
    ],
)
def test_fused_union_chunk_size(q_lens, chunk_tokens, valid):
    """An eight-token union can reach back past the previous chunk even
    with four-token chunks if its request starts off the chunk boundary."""
    num_tokens = sum(q_lens)
    batch = len(q_lens)
    pages = 64 * batch
    shape = jax.ShapeDtypeStruct
    mesh = jax.sharding.AbstractMesh(
        (1,),
        ("x",),
        axis_types=(jax.sharding.AxisType.Auto,),
        abstract_device=jax.sharding.AbstractDevice("TPU7x", 1, "tpu"),
    )
    trace = functools.partial(
        dsa_attention.trace,
        shape((num_tokens, 64, 128), jnp.float8_e4m3fn),
        shape((num_tokens, 64), jnp.float32),
        shape(index_cache_shape(pages, 128), jnp.uint8),
        shape((num_tokens, 64, 512), jnp.bfloat16),
        shape((num_tokens, 64, 64), jnp.bfloat16),
        *(shape(s, jnp.int32) for s in dsa_cache_shapes(pages, 128)),
        np.asarray([0, *np.cumsum(q_lens)], np.int32),
        np.full((batch,), 8192, np.int32),
        shape((batch, 64), jnp.int32),
        max_seqlen_k=8192,
        sm_scale=SM_SCALE,
        kv_scale=shape((), jnp.float32),
        top_k=4224,
        route="union",
        chunk_tokens=chunk_tokens,
    )
    with jax.sharding.use_abstract_mesh(mesh):
        if valid:
            assert trace().out_info.shape == (num_tokens, 64, 512)
        else:
            with pytest.raises(
                ValueError, match="Fused union requires chunk_tokens"
            ):
                trace()


@requires_tpu
@pytest.mark.parametrize("force_replay", [False, True])
@pytest.mark.parametrize("param", PARAMS, ids=param_id)
def test_union_subset(param, force_replay):
    """Only the kept requests' unions are attended, their rows right, also
    through the replay an overflowing union takes, and every other row keeps
    previous_out's."""
    case = make_dsa_case(param)
    out_ref, _ = sparse_mla_reference(case)
    nope_cache, rope_cache = dsa_split_cache(case.kv_cache)
    num_tokens, batch = case.q_nope.shape[0], case.kv_lens.shape[0]
    num_unions = max_unions(num_tokens, batch, 1)
    unions = token_unions(
        jnp.asarray(case.cu_q_lens),
        jnp.asarray(case.kv_lens),
        jnp.ones((batch,), bool),
        num_unions,
    )
    is_kept = jnp.isin(unions.request, jnp.asarray(KEPT_REQUESTS))
    unions = unions._replace(
        num_tokens=jnp.where(is_kept, unions.num_tokens, 0)
    )
    chunk_tokens = min(MAX_CHUNK_TOKENS, num_tokens)
    starts = chunk_starts(num_tokens, chunk_tokens)
    passes = functools.partial(
        union_pass,
        unions=unions,
        starts=starts,
        chunk_tokens=chunk_tokens,
        index_starts=[0] * len(starts),
        num_slots=chunk_union_slots(chunk_tokens, batch, 1, num_unions),
        top_k=case.topk_indices.shape[1],
        sm_scale=SM_SCALE,
        max_seqlen_k=int(case.kv_lens.max()),
        force_replay=force_replay,
    )

    @jax.jit
    def attend(
        q_nope, q_pe, nope_cache, rope_cache, block_table, indices, out, scale
    ):
        return attend_given(
            passes(
                q_nope,
                q_pe,
                nope_cache,
                rope_cache,
                block_table,
                kv_scale=scale,
            ),
            indices,
            out,
        )

    previous_out = jnp.ones(case.q_nope.shape, jnp.bfloat16)
    out = attend(
        jnp.asarray(case.q_nope),
        jnp.asarray(case.q_pe),
        jnp.asarray(nope_cache),
        jnp.asarray(rope_cache),
        jnp.asarray(case.block_table),
        jnp.asarray(case.topk_indices),
        previous_out,
        jnp.float32(case.kv_scale),
    )
    rows = np.concatenate([
        np.arange(case.cu_q_lens[request], case.cu_q_lens[request + 1])
        for request in KEPT_REQUESTS
    ])
    assert check_is_allclose(
        "out", out[rows], out_ref[rows].astype(jnp.bfloat16), **OUT_TOL
    )
    other_rows = np.setdiff1d(np.arange(num_tokens), rows)
    np.testing.assert_array_equal(np.asarray(out[other_rows], np.float32), 1.0)


class GivenScores(NamedTuple):
    """An IndexerChunks of given flat scores: a chunk's scores are its rows
    of them."""

    flat_scores: jax.Array
    row_lengths: jax.Array

    def scores(self, first, num_tokens, anchor):
        del anchor  # Unused: the scores exist already.
        return self.flat_scores[first : first + num_tokens]


@requires_tpu
@pytest.mark.parametrize("param", PARAMS, ids=param_id)
def test_union_selection(param):
    """From scores, each chunk's top-k, union and gather in one SparseCore
    call: every token attends as the reference over the scores' exact
    top-k, and its top-k comes back."""
    case = make_dsa_case(param)
    num_tokens, batch = case.q_nope.shape[0], case.kv_lens.shape[0]
    max_seqlen_k = int(case.kv_lens.max())
    lengths = indexer_row_lengths(case.cu_q_lens, case.kv_lens, num_tokens)
    scores = np.random.default_rng(param.seed).standard_normal(
        (num_tokens, score_columns(max_seqlen_k)), np.float32
    )
    expected = indexer_topk(scores, lengths, param.top_k)
    out_ref, _ = sparse_mla_reference(
        dataclasses.replace(case, topk_indices=expected)
    )
    nope_cache, rope_cache = dsa_split_cache(case.kv_cache)
    num_unions = max_unions(num_tokens, batch, 1)
    chunk_tokens = min(MAX_CHUNK_TOKENS, num_tokens)
    starts = chunk_starts(num_tokens, chunk_tokens)

    @jax.jit
    def attend(q_nope, q_pe, nope_cache, rope_cache, requests, flat, scale):
        cu_q_lens, kv_lens, block_table, row_lengths = requests
        unions = union_pass(
            q_nope,
            q_pe,
            nope_cache,
            rope_cache,
            block_table,
            token_unions(
                cu_q_lens, kv_lens, jnp.ones((batch,), bool), num_unions
            ),
            starts,
            chunk_tokens,
            index_starts=starts,
            num_slots=chunk_union_slots(chunk_tokens, batch, 1, num_unions),
            top_k=param.top_k,
            sm_scale=SM_SCALE,
            kv_scale=scale,
            max_seqlen_k=max_seqlen_k,
        )
        out, selections = attend_selected(
            GivenScores(flat, row_lengths),
            unions,
            starts,
            chunk_tokens,
            jnp.zeros(q_nope.shape, q_nope.dtype),
        )
        return out, assemble_indices(selections, num_tokens)

    requests = (case.cu_q_lens, case.kv_lens, case.block_table, lengths)
    out, indices = attend(
        jnp.asarray(case.q_nope),
        jnp.asarray(case.q_pe),
        jnp.asarray(nope_cache),
        jnp.asarray(rope_cache),
        tuple(jnp.asarray(values) for values in requests),
        jnp.asarray(scores).reshape(num_tokens, -1, NUM_LANES),
        jnp.float32(case.kv_scale),
    )
    num_real = int(case.cu_q_lens[-1])
    np.testing.assert_array_equal(
        np.sort(np.asarray(indices)[:num_real], axis=1),
        np.sort(expected[:num_real], axis=1),
    )
    assert check_is_allclose(
        "out",
        out[:num_real],
        out_ref[:num_real].astype(jnp.bfloat16),
        **OUT_TOL,
    )
