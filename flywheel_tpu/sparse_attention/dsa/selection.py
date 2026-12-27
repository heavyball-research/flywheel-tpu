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

"""Chunked DSA selection shared by standalone, sparse and union attention."""

from collections.abc import Callable

import jax
import jax.numpy as jnp
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from flywheel_tpu.sparse_attention.common.utils import (
    after,
    chunk_starts,
    token_positions,
)
from flywheel_tpu.sparse_attention.dsa.indexer import (
    dsa_indexer_scores,
    score_columns,
)
from flywheel_tpu.sparse_attention.dsa.kernels.gather import (
    CHUNK_SLOTS,
    GATHERED_WORDS_PER_SLOT,
    NOPE_WORDS,
    gather_slots,
)
from flywheel_tpu.sparse_attention.dsa.kernels.indexer import BLOCK_TOKENS
from flywheel_tpu.sparse_attention.dsa.kernels.sparse_mla import tokens_per_step
from flywheel_tpu.sparse_attention.dsa.routing import causal_indices
from flywheel_tpu.topk import topk
from flywheel_tpu.topk.kernels.sparse_core_topk import WORD_BYTES

# Note (david): chunks of about PIPELINE_CHUNK_TOKENS keep the pipeline's fill
# and drain short; each chunk adds a call of each kernel.
PIPELINE_CHUNK_TOKENS = 256
MIN_PIPELINE_CHUNKS = 4
MAX_PIPELINE_CHUNKS = 8
MIN_CHUNK_TOKENS = 128
# Note (david): chunk c attends after chunk c + ATTEND_LAG's scores, so the
# SparseCore runs its queued calls back to back; scores issued after an
# attention would hold the next call back until that attention ends.
ATTEND_LAG = 3
# Note (david): ATTEND_LAG + 1 chunks of rows and scores are live at once;
# together they fit HBM >> PIPELINE_HBM_SHIFT, each under a SparseCore limit.
PIPELINE_HBM_SHIFT = 1
MAX_SPARSE_CORE_TENSOR_BYTES = 16 << 30

type ScoreChunk = Callable[
    [int, int, jax.Array | None], tuple[jax.Array, jax.Array]
]


def whole_steps(num_tokens: int, top_k: int) -> int:
    """num_tokens up to whole steps of the sparse MLA of top_k slots."""
    step_tokens = tokens_per_step(num_tokens, top_k)
    return pl.cdiv(num_tokens, step_tokens) * step_tokens


def max_chunk_tokens(top_k: int, max_seqlen_k: int) -> int:
    """Tokens of the largest chunk, in whole q blocks of the indexer, whose
    live gathered rows and scores fit the pipeline's share of the HBM, and
    whose gathered nope rows and scores each fit a SparseCore tensor."""
    num_slots = gather_slots(top_k)
    nope_bytes = WORD_BYTES * num_slots * NOPE_WORDS
    score_bytes = WORD_BYTES * score_columns(max_seqlen_k)
    token_bytes = WORD_BYTES * num_slots * GATHERED_WORDS_PER_SLOT + score_bytes
    live_bytes = (ATTEND_LAG + 1) * token_bytes
    hbm_bytes = pltpu.get_tpu_info().hbm_capacity_bytes >> PIPELINE_HBM_SHIFT
    max_tokens = min(
        hbm_bytes // live_bytes,
        MAX_SPARSE_CORE_TENSOR_BYTES // max(nope_bytes, score_bytes),
    )
    return max(BLOCK_TOKENS, max_tokens // BLOCK_TOKENS * BLOCK_TOKENS)


def chunk_lengths(
    cu_q_lens: jax.Array,
    kv_lens: jax.Array,
    first: int,
    num_tokens: int | jax.Array,
) -> tuple[jax.Array, jax.Array]:
    """Slice the requests without changing any token's causal frontier."""
    q_ends = cu_q_lens[1:]
    past = jnp.clip(q_ends - (first + num_tokens), 0, q_ends - cu_q_lens[:-1])
    return jnp.clip(cu_q_lens - first, 0, num_tokens), kv_lens - past


def pipeline_chunk_tokens(
    chunk_tokens: int | None, padded: int, top_k: int, max_seqlen_k: int
) -> int:
    """Fit whole indexer blocks to the pipeline's HBM budget."""
    if chunk_tokens is not None:
        check_chunk_tokens(chunk_tokens, padded, top_k)
        return min(chunk_tokens, padded)
    limit = max_chunk_tokens(top_k, max_seqlen_k)
    chunks = min(
        MAX_PIPELINE_CHUNKS,
        max(MIN_PIPELINE_CHUNKS, pl.cdiv(padded, PIPELINE_CHUNK_TOKENS)),
    )
    chunks = max(chunks, pl.cdiv(padded, limit))
    target = max(MIN_CHUNK_TOKENS, pl.cdiv(padded, chunks))
    return min(padded, limit, pl.cdiv(target, BLOCK_TOKENS) * BLOCK_TOKENS)


def check_top_k(top_k: int) -> None:
    """Fails unless the gather takes top_k."""
    if top_k <= 0 or top_k % CHUNK_SLOTS:
        raise ValueError(
            f"top_k must be a positive multiple of {CHUNK_SLOTS}; got {top_k}."
        )


def check_chunk_tokens(chunk_tokens: int, num_tokens: int, top_k: int) -> None:
    """Fails unless chunk_tokens is a multiple of the attention step's tokens
    in a call of num_tokens tokens of top_k slots."""
    step_tokens = tokens_per_step(num_tokens, top_k)
    if chunk_tokens <= 0 or chunk_tokens % step_tokens:
        raise ValueError(
            f"chunk_tokens must be a positive multiple of {step_tokens} tokens;"
            f" got {chunk_tokens}."
        )


def assemble_indices(
    chunk_indices: list[tuple[int, jax.Array]], num_tokens: int
) -> jax.Array:
    """Keep the earlier selection where the final two chunks overlap."""
    pieces = []
    covered = 0
    for first, indices in chunk_indices:
        pieces.append(indices[covered - first :])
        covered = first + indices.shape[0]
    return jnp.concatenate(pieces)[:num_tokens]


def prepare_indexer(
    index_queries: jax.Array,
    index_weights: jax.Array,
    index_cache: jax.Array,
    cu_q_lens: jax.Array,
    kv_lens: jax.Array,
    block_table: jax.Array,
    *,
    max_seqlen_k: int,
    top_k: int,
) -> ScoreChunk:
    """Pad once. Each call returns a chunk of scores and valid row lengths."""
    check_top_k(top_k)
    padded_tokens = whole_steps(index_queries.shape[0], top_k)
    pad = ((0, padded_tokens - index_queries.shape[0]), (0, 0))
    queries = jnp.pad(index_queries, (*pad, (0, 0)))
    weights = jnp.pad(index_weights, pad)
    _, position = token_positions(cu_q_lens, kv_lens, padded_tokens)
    row_lengths = position + 1

    def score_chunk(first, size, anchor):
        tokens = slice(first, first + size)
        q = queries[tokens]
        if anchor is not None:
            q = after(q, anchor)
        scores = dsa_indexer_scores(
            q,
            weights[tokens],
            index_cache,
            *chunk_lengths(cu_q_lens, kv_lens, first, size),
            block_table,
            max_seqlen_k=max_seqlen_k,
        )
        return scores, row_lengths[tokens]

    return score_chunk


def select_indices(
    score_chunk: ScoreChunk,
    cu_q_lens: jax.Array,
    kv_lens: jax.Array,
    *,
    num_tokens: int,
    top_k: int,
    max_seqlen_k: int,
    chunk_tokens: int | None,
    allow_causal: bool = True,
) -> jax.Array:
    """Score and select each chunk, unless the full causal prefix fits."""

    def causal():
        return causal_indices(cu_q_lens, kv_lens, num_tokens, top_k)

    def select():
        padded = whole_steps(num_tokens, top_k)
        size = pipeline_chunk_tokens(chunk_tokens, padded, top_k, max_seqlen_k)
        selections = []
        for first in chunk_starts(padded, size):
            scores, lengths = score_chunk(first, size, None)
            indices = topk.top_k(scores, top_k, row_lengths=lengths)
            selections.append((first, indices))
        return assemble_indices(selections, num_tokens)

    if not allow_causal:
        return select()
    if max_seqlen_k <= top_k:
        return causal()
    return lax.cond(jnp.max(kv_lens) <= top_k, causal, select)
