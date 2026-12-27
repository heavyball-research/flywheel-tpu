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

"""DeepSeek sparse attention: select once, then attend by request mode."""

import functools

import jax
import jax.numpy as jnp
from jax import lax
from jax.experimental import pallas as pl

from flywheel_tpu.core.tpu import NUM_LANES
from flywheel_tpu.sparse_attention.common.utils import slot_indices
from flywheel_tpu.sparse_attention.dsa import routing
from flywheel_tpu.sparse_attention.dsa.cache_write import check_requests
from flywheel_tpu.sparse_attention.dsa.kernels.gather import (
    UNUSED_INDEX,
    gather_slots,
)
from flywheel_tpu.sparse_attention.dsa.kernels.sparse_mla import tokens_per_step
from flywheel_tpu.sparse_attention.dsa.masked_dense import (
    SUPPORTED_HEADS,
    masked_dense_attention,
)
from flywheel_tpu.sparse_attention.dsa.selection import (
    ScoreChunk,
    check_chunk_tokens,
    chunk_lengths,
    pipeline_chunk_tokens,
    prepare_indexer,
    select_indices,
    whole_steps,
)
from flywheel_tpu.sparse_attention.dsa.sparse_mla import (
    attend_chunk_rows,
    check_indices,
    check_operands,
    chunk_outputs,
    chunk_row,
    default_chunk_tokens,
    gather_rows,
    sparse_attention,
    sparse_chunk_tokens,
    sparse_metadata,
)
from flywheel_tpu.sparse_attention.dsa.union_attention import (
    chunk_union_slots,
    max_unions,
    token_unions,
    union_attention,
    union_fits,
)

DSA_TOPK = 2048
ROUTE_SPARSE = "sparse"
ROUTE_MASKED_DENSE = "masked_dense"
ROUTE_UNION = "union"
ROUTES = (ROUTE_SPARSE, ROUTE_MASKED_DENSE, ROUTE_UNION)
UNION_HEADS = (64,)
MIN_ROUTED_TOKENS = 512
SPARSE_HEAD_TOKENS = 256

_STATIC_ARGS = (
    "max_seqlen_k",
    "sm_scale",
    "return_lse",
    "chunk_tokens",
    "max_seqlen_q",
    "route",
)


@functools.partial(
    jax.jit, static_argnames=(*_STATIC_ARGS, "top_k", "return_indices")
)
def dsa_attention(
    index_queries: jax.Array,
    index_weights: jax.Array,
    index_cache: jax.Array,
    q_nope: jax.Array,
    q_pe: jax.Array,
    nope_cache: jax.Array,
    rope_cache: jax.Array,
    cu_q_lens: jax.Array,
    kv_lens: jax.Array,
    block_table: jax.Array,
    *,
    max_seqlen_k: int,
    sm_scale: float,
    kv_scale: jax.Array,
    top_k: int = DSA_TOPK,
    return_lse: bool = False,
    return_indices: bool = False,
    chunk_tokens: int | None = None,
    max_seqlen_q: int | None = None,
    route: str | None = None,
) -> jax.Array | tuple[jax.Array, ...]:
    """Select up to top_k causal cache positions per token and attend them.

    The queries, caches, page table and lengths follow dsa_indexer_scores
    and dsa_sparse_mla. Both caches must be populated and share a page size.
    top_k is a positive multiple of 128. See dsa_attention_from_indices for
    routing. chunk_tokens controls the score pipeline; a fused union spanning
    more than two chunks needs at least 8 tokens per chunk.

    Returns bf16 out (T, H, 512), followed by optional f32 LSE (H, T) and
    optional int32 indices (T, top_k), in that order.
    """
    queries = q_nope, q_pe
    caches = nope_cache, rope_cache
    requests = cu_q_lens, kv_lens, block_table
    check_operands(*queries, *caches, *requests)
    if index_queries.shape[0] != q_nope.shape[0]:
        raise ValueError(
            "index_queries and q_nope must share their token count."
        )
    if index_cache.shape[-1] != nope_cache.shape[1]:
        raise ValueError("Index and latent cache page sizes must match.")
    score_chunk = prepare_indexer(
        index_queries,
        index_weights,
        index_cache,
        *requests,
        max_seqlen_k=max_seqlen_k,
        top_k=top_k,
    )
    return _attention(
        queries,
        caches,
        requests,
        score_chunk=score_chunk,
        topk_indices=None,
        top_k=top_k,
        max_seqlen_q=max_seqlen_q,
        max_seqlen_k=max_seqlen_k,
        sm_scale=sm_scale,
        kv_scale=kv_scale,
        return_lse=return_lse,
        return_indices=return_indices,
        chunk_tokens=chunk_tokens,
        route=route,
    )


@functools.partial(jax.jit, static_argnames=_STATIC_ARGS)
def dsa_attention_from_indices(
    q_nope: jax.Array,
    q_pe: jax.Array,
    nope_cache: jax.Array,
    rope_cache: jax.Array,
    topk_indices: jax.Array,
    cu_q_lens: jax.Array,
    kv_lens: jax.Array,
    block_table: jax.Array,
    *,
    max_seqlen_k: int,
    sm_scale: float,
    kv_scale: jax.Array,
    return_lse: bool = False,
    chunk_tokens: int | None = None,
    max_seqlen_q: int | None = None,
    route: str | None = None,
) -> jax.Array | tuple[jax.Array, jax.Array]:
    """Reuse int32 (T, top_k) indices without running the indexer.

    Inputs and results match dsa_sparse_mla. Each token reads its first
    min(top_k, position + 1) slots. Requests short enough for masked-dense
    to skip the bitmap must supply the full causal prefix, as dsa_indices
    does. chunk_tokens controls the sparse gather.

    max_seqlen_q (default T, 1 for decode) and max_seqlen_k bound request
    lengths. With route=None small batches use sparse MLA; otherwise route
    by request length (routing.py). Pinning "sparse", "masked_dense" or
    "union" forces that mode and fails on unsupported configurations.
    """
    queries = q_nope, q_pe
    caches = nope_cache, rope_cache
    requests = cu_q_lens, kv_lens, block_table
    check_operands(*queries, *caches, *requests)
    check_indices(topk_indices, q_nope.shape[0])
    if chunk_tokens is not None:
        check_chunk_tokens(chunk_tokens, q_nope.shape[0], topk_indices.shape[1])
    return _attention(
        queries,
        caches,
        requests,
        score_chunk=None,
        topk_indices=topk_indices,
        top_k=topk_indices.shape[1],
        max_seqlen_q=max_seqlen_q,
        max_seqlen_k=max_seqlen_k,
        sm_scale=sm_scale,
        kv_scale=kv_scale,
        return_lse=return_lse,
        return_indices=False,
        chunk_tokens=chunk_tokens,
        route=route,
    )


@functools.partial(
    jax.jit, static_argnames=("max_seqlen_k", "top_k", "chunk_tokens")
)
def dsa_indices(
    index_queries: jax.Array,
    index_weights: jax.Array,
    index_cache: jax.Array,
    cu_q_lens: jax.Array,
    kv_lens: jax.Array,
    block_table: jax.Array,
    *,
    max_seqlen_k: int,
    top_k: int = DSA_TOPK,
    chunk_tokens: int | None = None,
) -> jax.Array:
    """Return (T, top_k) int32 logical positions, padded with -1.

    Same indexer inputs as dsa_attention. Routed batches skip scoring
    when every request fits top_k.
    """
    num_tokens = index_queries.shape[0]
    check_requests(cu_q_lens, kv_lens, block_table)
    score_chunk = prepare_indexer(
        index_queries,
        index_weights,
        index_cache,
        cu_q_lens,
        kv_lens,
        block_table,
        max_seqlen_k=max_seqlen_k,
        top_k=top_k,
    )
    return select_indices(
        score_chunk,
        cu_q_lens,
        kv_lens,
        num_tokens=num_tokens,
        top_k=top_k,
        max_seqlen_k=max_seqlen_k,
        chunk_tokens=chunk_tokens,
        allow_causal=num_tokens >= MIN_ROUTED_TOKENS,
    )


def _attention(
    queries: tuple[jax.Array, jax.Array],
    caches: tuple[jax.Array, jax.Array],
    requests: tuple[jax.Array, jax.Array, jax.Array],
    *,
    score_chunk: ScoreChunk | None,
    topk_indices: jax.Array | None,
    top_k: int,
    max_seqlen_q: int | None,
    max_seqlen_k: int,
    sm_scale: float,
    kv_scale: jax.Array,
    return_lse: bool,
    return_indices: bool,
    chunk_tokens: int | None,
    route: str | None,
):
    """Single requests use one mode; mixed batches may need several passes."""
    num_tokens, heads, _ = queries[0].shape
    cu_q_lens, kv_lens, block_table = requests
    batch = kv_lens.shape[0]
    padded = whole_steps(num_tokens, top_k)
    if max_seqlen_q is None:
        max_seqlen_q = num_tokens

    def result(out, indices):
        if not return_indices:
            return out
        return (*out, indices) if return_lse else (out, indices)

    def sparse():
        size = (
            sparse_chunk_tokens(chunk_tokens, num_tokens, top_k)
            if topk_indices is not None
            else pipeline_chunk_tokens(
                chunk_tokens, padded, top_k, max_seqlen_k
            )
        )
        return result(
            *sparse_attention(
                *queries,
                *caches,
                *requests,
                top_k=top_k,
                sm_scale=sm_scale,
                kv_scale=kv_scale,
                return_lse=return_lse,
                chunk_tokens=size,
                topk_indices=topk_indices,
                score_chunk=score_chunk,
            )
        )

    if route == ROUTE_SPARSE or (
        route is None and num_tokens < MIN_ROUTED_TOKENS
    ):
        return sparse()

    min_union_q = 1 if route == ROUTE_UNION else routing.MIN_UNION_Q_LEN
    num_unions = max_unions(num_tokens, batch, min_union_q)
    has_masked = heads in SUPPORTED_HEADS
    has_union = heads in UNION_HEADS and not return_lse
    if route == ROUTE_UNION:
        if not has_union:
            raise NotImplementedError(
                f"Union requires {UNION_HEADS} heads and returns no lse."
            )
        if not union_fits(num_unions, top_k, max_seqlen_k):
            raise NotImplementedError("Union exceeds SparseCore VMEM.")
    elif route == ROUTE_MASKED_DENSE:
        if not has_masked:
            raise NotImplementedError(
                f"Masked-dense requires {SUPPORTED_HEADS} heads."
            )
    elif route is None:
        has_masked = (
            has_masked and max_seqlen_q >= routing.MIN_MASKED_DENSE_Q_LEN
        )
        has_union = (
            has_union
            and max_seqlen_q >= min_union_q
            and union_fits(num_unions, top_k, max_seqlen_k)
        )
        if not (has_masked or has_union):
            return sparse()
    else:
        raise ValueError(f"route must be None or one of {ROUTES}; got {route}.")

    active = routing.request_q_lens(cu_q_lens) > 0
    modes = None
    dense_bound = max_seqlen_k
    if route is None:
        dense_bound = min(
            max_seqlen_k, routing.masked_dense_kv_len_bound(heads, has_union)
        )
        modes = routing.request_modes(
            cu_q_lens,
            kv_lens,
            max_masked_dense_kv_len=dense_bound,
            has_union=has_union,
        )

    # Single requests and pinned routes have exactly one active pass.
    mixed = modes is not None and batch > 1
    pad = ((0, padded - num_tokens), (0, 0), (0, 0))
    q = tuple(jnp.pad(x, pad) for x in queries)

    def finish_mixed(indices, union_out=None):
        outputs = attend_mixed(
            q,
            caches,
            requests,
            indices,
            union_out,
            is_sparse=active & (modes == routing.MODE_SPARSE),
            is_masked=(modes == routing.MODE_MASKED_DENSE)
            if has_masked
            else None,
            max_seqlen_q=max_seqlen_q,
            max_seqlen_k=dense_bound,
            sm_scale=sm_scale,
            kv_scale=kv_scale,
            return_lse=return_lse,
            chunk_tokens=chunk_tokens if topk_indices is not None else None,
        )
        return result(chunk_outputs(outputs, num_tokens, heads), indices)

    def without_union():
        indices = topk_indices
        if indices is None:
            indices = select_indices(
                score_chunk,
                cu_q_lens,
                kv_lens,
                num_tokens=num_tokens,
                top_k=top_k,
                max_seqlen_k=max_seqlen_k,
                chunk_tokens=chunk_tokens,
            )
        if mixed:
            return finish_mixed(indices)
        out = masked_dense_attention(
            *queries,
            *caches,
            indices,
            *requests,
            sm_scale=sm_scale,
            kv_scale=kv_scale,
            max_seqlen_q=max_seqlen_q,
            max_seqlen_k=dense_bound,
            return_lse=return_lse,
        )
        return result(out, indices)

    def with_union():
        size = pipeline_chunk_tokens(
            chunk_tokens if score_chunk is not None else None,
            padded,
            top_k,
            max_seqlen_k,
        )
        mask = active & (modes == routing.MODE_UNION) if mixed else active

        def run(given):
            return union_attention(
                *q,
                *caches,
                block_table,
                token_unions(cu_q_lens, kv_lens, mask, num_unions),
                initial_output(cu_q_lens, q[0]),
                num_tokens=num_tokens,
                chunk_tokens=size,
                num_slots=chunk_union_slots(
                    size, batch, min_union_q, num_unions
                ),
                top_k=top_k,
                sm_scale=sm_scale,
                kv_scale=kv_scale,
                max_seqlen_k=max_seqlen_k,
                topk_indices=given,
                score_chunk=score_chunk,
            )

        def causal():
            return run(
                routing.causal_indices(cu_q_lens, kv_lens, num_tokens, top_k)
            )

        if topk_indices is not None:
            out, indices = run(topk_indices)
        elif max_seqlen_k <= top_k:
            out, indices = causal()
        else:
            out, indices = lax.cond(
                jnp.max(kv_lens) <= top_k, causal, lambda: run(None)
            )
        if mixed:
            return finish_mixed(indices, out)
        return result(out[:num_tokens], indices)

    if modes is None:
        return with_union() if route == ROUTE_UNION else without_union()
    if batch == 1:
        if not has_masked:
            return lax.cond(modes[0] == routing.MODE_UNION, with_union, sparse)
        branch = modes[0]
    else:
        # Skip whole padding chunks by using the bounded sparse pass.
        only_sparse = jnp.all(~active | (modes == routing.MODE_SPARSE)) & (
            padded - cu_q_lens[-1] < default_chunk_tokens(padded, top_k)
        )
        any_union = jnp.any(active & (modes == routing.MODE_UNION))
        branch = jnp.where(only_sparse, 0, jnp.where(any_union, 2, 1))

    branches = (
        (sparse, without_union, with_union)
        if has_union
        else (sparse, without_union)
    )
    return lax.switch(branch, branches)


def initial_output(cu_q_lens: jax.Array, q_nope: jax.Array) -> jax.Array:
    """Active rows will be overwritten. Only padding needs initialization."""
    return lax.cond(
        cu_q_lens[-1] < q_nope.shape[0],
        lambda: jnp.zeros(q_nope.shape, q_nope.dtype),
        lambda: lax.empty(q_nope.shape, q_nope.dtype),
    )


def sparse_extent(
    cu_q_lens: jax.Array, is_sparse: jax.Array, num_tokens: int, top_k: int
) -> tuple[jax.Array, jax.Array]:
    """The first and end token of the requests is_sparse marks, in whole
    steps of the sparse MLA of top_k slots and within the call's requests:
    (num_tokens, 0) when it marks none."""
    step_tokens = tokens_per_step(num_tokens, top_k)
    first = jnp.min(jnp.where(is_sparse, cu_q_lens[:-1], num_tokens))
    last = jnp.max(jnp.where(is_sparse, cu_q_lens[1:], 0))
    end = jnp.minimum(pl.cdiv(last, step_tokens) * step_tokens, cu_q_lens[-1])
    return first // step_tokens * step_tokens, end


def lse_rows(lse: jax.Array, step_tokens: int) -> jax.Array:
    """(H, T) lse as the sparse MLA's (T / G, G, NUM_LANES) rows."""
    num_heads = lse.shape[0]
    rows = jnp.pad(lse.T, ((0, 0), (0, NUM_LANES - num_heads)))
    return rows.reshape(-1, step_tokens, NUM_LANES)


def attend_mixed(
    queries,
    caches,
    requests,
    indices,
    union_out,
    *,
    is_masked: jax.Array | None,
    is_sparse: jax.Array,
    max_seqlen_q: int,
    max_seqlen_k: int,
    sm_scale: float,
    kv_scale: jax.Array,
    return_lse: bool,
    chunk_tokens: int | None,
) -> tuple[jax.Array, ...]:
    """Without unions: masked-dense, sparse head, sparse tail.
    With unions: sparse head, masked-dense if needed, sparse tail.
    A None mask excludes that pass at trace time.
    """
    q_nope, q_pe = queries
    cu_q_lens, kv_lens, block_table = requests
    num_tokens = q_nope.shape[0]
    top_k = indices.shape[1]
    size = min(num_tokens, sparse_chunk_tokens(chunk_tokens, num_tokens, top_k))

    def dense(previous):
        result = masked_dense_attention(
            *queries,
            *caches,
            indices,
            *requests,
            sm_scale=sm_scale,
            kv_scale=kv_scale,
            max_seqlen_q=max_seqlen_q,
            max_seqlen_k=max_seqlen_k,
            return_lse=return_lse,
            is_masked=is_masked,
            previous_out=None if previous is None else previous[0],
        )
        if not return_lse:
            return (result,)
        out, lse = result
        return out, lse_rows(lse, tokens_per_step(num_tokens, top_k))

    if union_out is not None:
        outputs = (union_out,)
    elif is_masked is not None:
        outputs = dense(None)
    else:
        outputs = (initial_output(cu_q_lens, q_nope),)

    # A sparse step may overlap other modes. It computes the same selection
    # there, but must not touch steps beyond the sparse extent.
    first, end = sparse_extent(cu_q_lens, is_sparse, num_tokens, top_k)
    cu_sparse, kv_sparse = chunk_lengths(cu_q_lens, kv_lens, 0, end)
    padded_indices = jnp.pad(
        indices,
        ((0, num_tokens - indices.shape[0]), (0, 0)),
        constant_values=UNUSED_INDEX,
    )
    num_slots = gather_slots(top_k)
    num_head = min(pl.cdiv(num_tokens, size), pl.cdiv(SPARSE_HEAD_TOKENS, size))

    def gather(index, table, meta):
        start = jnp.minimum(first + index * size, num_tokens - size)
        chunk = lax.dynamic_slice_in_dim(padded_indices, start, size)
        rows = gather_rows(
            chunk_row(0, start),
            slot_indices(chunk, num_slots),
            meta,
            table,
            *caches,
            num_tokens=size,
            num_slots=num_slots,
        )
        return start, rows

    def attend(start, rows, scalars, previous):
        return tuple(
            attend_chunk_rows(
                q_nope,
                jnp.swapaxes(q_pe, 1, 2),
                *rows,
                scalars,
                previous,
                cu_q_lens=cu_sparse,
                first_token=jnp.full((1,), start, jnp.int32),
                num_chunk_tokens=size,
                sm_scale=sm_scale,
                return_lse=return_lse,
                writes_padding=False,
            )
        )

    # Unroll the head so gather i + 1 can overlap attention i.
    sparse_inputs = (
        cu_sparse,
        kv_sparse,
        block_table,
        kv_scale,
        num_tokens,
        num_slots,
    )
    table, meta, scalars = sparse_metadata(*sparse_inputs)
    current = gather(0, table, meta)
    for index in range(1, num_head):
        upcoming = gather(index, table, meta)
        outputs = attend(*current, scalars, outputs)
        current = upcoming
    outputs = attend(*current, scalars, outputs)

    if union_out is not None and is_masked is not None:
        outputs = lax.cond(
            jnp.any(is_masked), dense, lambda prev: prev, outputs
        )

    def tail(index, previous):
        # Build operands inside the loop to avoid a SparseCore layout copy.
        loop_table, loop_meta, loop_scalars = sparse_metadata(*sparse_inputs)
        offset, gathered = gather(index, loop_table, loop_meta)
        return attend(offset, gathered, loop_scalars, previous)

    num_chunks = pl.cdiv(end - first, size)
    return lax.cond(
        num_chunks > num_head,
        lambda prev: lax.fori_loop(num_head, num_chunks, tail, prev),
        lambda prev: prev,
        outputs,
    )
