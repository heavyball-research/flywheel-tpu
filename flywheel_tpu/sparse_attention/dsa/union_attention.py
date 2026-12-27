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

"""DSA attention of given indices with one gather per union: the
UNION_TOKENS consecutive tokens of a request that form a union share one
SparseCore gather of the positions any of them selects, whose rows the
union attention attends, each token masked to the positions it selects.

The unions run in chunks that follow the call's token chunks: chunk c takes
the unions whose last token lies in its tokens. Each chunk is a union, a
gather of its positions and a union attention over the gathered rows; from
the indexer's scores, the chunk's top-k, union and gather run in one
SparseCore call.
"""

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from flywheel_tpu.sparse_attention.common.utils import (
    after,
    chunk_starts,
    lane_rows,
    slot_indices,
)
from flywheel_tpu.sparse_attention.dsa.kernels.gather import NOPE_WORDS, ROPE_WORDS
from flywheel_tpu.sparse_attention.dsa.kernels.union import (
    CHUNK_BLOCK_WORD,
    COUNT_UNIONS,
    UNION_FILL_SLOTS,
    UNION_FIRST_POSITION,
    UNION_FIRST_TOKEN,
    UNION_INDEX_ROW,
    UNION_NUM_TOKENS,
    UNION_PREVIOUS_ROW,
    UNION_TABLE_OFFSET,
    UNION_WORDS,
    UnionShape,
    dsa_topk_union_gather_pallas,
    dsa_union_pallas,
    num_union_workers,
    padded_union_slots,
    union_vmem_words,
)
from flywheel_tpu.sparse_attention.dsa.kernels.union_attention import (
    UNION_BLOCK_KV,
    dsa_union_attention_pallas,
)
from flywheel_tpu.sparse_attention.dsa.kernels.union_attention_vmem import (
    dsa_union_attention_vmem_pallas,
)
from flywheel_tpu.sparse_attention.dsa.masked_dense import bitmap_slabs
from flywheel_tpu.sparse_attention.dsa.routing import (
    cumulative_lens,
    request_q_lens,
)
from flywheel_tpu.sparse_attention.dsa.selection import (
    ATTEND_LAG,
    ScoreChunk,
    assemble_indices,
)
from flywheel_tpu.sparse_attention.dsa.sparse_mla import (
    gather_rows,
    padded_block_table,
    whole_chunk_slots,
)
from flywheel_tpu.topk import topk
from flywheel_tpu.topk.kernels.sparse_core_topk import sparse_core_vmem_words

UNION_TOKENS = 8
# Note (david): a window of tokens cuts at most two requests, one at each
# end; the one its start cuts adds at most one union.
EDGE_REQUESTS = 2
EDGE_UNIONS = 1
# Note (david): a chunk's kernels lower once per shape, however many chunks
# of a call run them.
unite_chunk = jax.jit(dsa_union_pallas, static_argnames=("shape",))
topk_union_gather_chunk = jax.jit(
    dsa_topk_union_gather_pallas,
    static_argnames=("geometry", "shape", "page_size", "pages_per_seq"),
)

# First token, token count, first position and request, one column per field.
type UnionColumns = tuple[jax.Array, jax.Array, jax.Array, jax.Array]


def max_unions(num_tokens: int, batch: int, min_q_len: int) -> int:
    """The most unions num_tokens tokens make in requests of at least
    min_q_len tokens out of batch: each request's last union may be
    partial."""
    num_partial = min(batch, num_tokens // min_q_len) * (UNION_TOKENS - 1)
    return max(1, (num_tokens + num_partial) // UNION_TOKENS)


def token_unions(
    cu_q_lens: jax.Array,
    kv_lens: jax.Array,
    is_union: jax.Array,
    num_unions: int,
) -> UnionColumns:
    """The tokens of the requests is_union marks in unions of UNION_TOKENS
    from the request's first, the last maybe partial; num_unions unions,
    the ones that hold tokens first, in token order."""
    batch = kv_lens.shape[0]
    q_lens = request_q_lens(cu_q_lens)
    union_starts = cumulative_lens(
        jnp.where(is_union, pl.cdiv(q_lens, UNION_TOKENS), 0)
    )
    union = jnp.arange(num_unions, dtype=jnp.int32)
    request = jnp.minimum(
        jnp.searchsorted(
            union_starts[1:], union, side="right", method="compare_all"
        ),
        batch - 1,
    ).astype(jnp.int32)
    # Note (david): one gather of the requests' columns costs what a gather of
    # one column does.
    q_start, q_end, first_position, union_start = jnp.stack(
        [cu_q_lens[:-1], cu_q_lens[1:], kv_lens - q_lens, union_starts[:-1]],
        axis=1,
    )[request].T
    token_in_request = (union - union_start) * UNION_TOKENS
    first_token = q_start + token_in_request
    is_real = union < union_starts[batch]
    return (
        jnp.where(is_real, first_token, cu_q_lens[batch]),
        jnp.where(is_real, jnp.minimum(UNION_TOKENS, q_end - first_token), 0),
        first_position + token_in_request,
        request,
    )


def union_slots(top_k: int) -> int:
    """Slots of a union's row: its largest size and the fill after it, in
    whole kv blocks of the union attention."""
    return pl.cdiv(UNION_TOKENS * top_k + UNION_FILL_SLOTS, UNION_BLOCK_KV) * (
        UNION_BLOCK_KV
    )


def union_fits(num_unions: int, top_k: int, max_seqlen_k: int) -> bool:
    """Whether the union kernel's scratch for num_unions unions fits a
    SparseCore subcore's VMEM at max_seqlen_k."""
    top_k = whole_chunk_slots(top_k)
    vmem_words = union_vmem_words(
        num_unions,
        UNION_TOKENS,
        top_k,
        union_slots(top_k),
        bitmap_slabs(UNION_TOKENS * top_k),
        max_seqlen_k,
    )
    return vmem_words <= sparse_core_vmem_words()


def chunk_union_slots(
    window_tokens: int, batch: int, min_q_len: int, num_unions: int
) -> int:
    """Slots of a union chunk: the most unions whose last token lies in a
    window of window_tokens tokens of requests of at least min_q_len tokens
    out of batch, at most the call's num_unions."""
    num_requests = min(batch, window_tokens // min_q_len + EDGE_REQUESTS)
    return min(
        num_unions,
        (window_tokens + (UNION_TOKENS - 1) * num_requests) // UNION_TOKENS
        + EDGE_UNIONS,
    )


def window_unions(
    unions: UnionColumns, windows: list[tuple[int, int]], num_slots: int
) -> tuple[UnionColumns, jax.Array]:
    """(C, num_slots) columns of each window's unions, the ones whose last
    token lies in its [first, end) tokens, in its first slots, the other
    slots without tokens; and each window's (C,) count of them."""
    first, end = (
        jnp.asarray(bound, jnp.int32)[:, None] for bound in zip(*windows)
    )
    first_token, num_tokens, _, _ = unions
    last_token = first_token + num_tokens - 1
    is_window = (num_tokens > 0) & (last_token >= first) & (last_token < end)
    # Note (david): a union's rank among its window's unions counts the ones
    # up to it, so the window's union u is the first whose rank passes u.
    rank = jnp.cumsum(is_window.astype(jnp.int32), axis=1)
    slot = jnp.arange(num_slots, dtype=jnp.int32)
    union = jnp.minimum(
        jnp.sum(rank[:, None, :] <= slot[None, :, None], axis=-1),
        rank.shape[1] - 1,
    )
    num_unions = rank[:, -1]
    first_token, num_tokens, first_position, request = jnp.moveaxis(
        jnp.stack(unions, axis=-1)[union], -1, 0
    )
    window = (
        first_token,
        jnp.where(slot < num_unions[:, None], num_tokens, 0),
        first_position,
        request,
    )
    return window, num_unions


def union_table(
    windows: UnionColumns,
    num_unions: jax.Array,
    index_starts: list[int],
    pages_per_seq: int,
) -> jax.Array:
    """(C * (1 + P) * UNION_WORDS,) int32 union table of the windows'
    unions, P padded_union_slots of their slots: chunk c's block holds its
    count row, then its union rows, whose index rows count from the token
    index_starts[c]."""
    first_token, num_tokens, first_position, request = windows
    num_chunks, num_slots = first_token.shape
    index_first = jnp.asarray(index_starts, jnp.int32)[:, None]
    previous_first = jnp.asarray(
        index_starts[:1] + index_starts[:-1], jnp.int32
    )[:, None]
    columns = {
        UNION_FIRST_TOKEN: first_token,
        UNION_NUM_TOKENS: num_tokens,
        UNION_FIRST_POSITION: first_position,
        UNION_INDEX_ROW: first_token - index_first,
        UNION_PREVIOUS_ROW: first_token - previous_first,
        UNION_TABLE_OFFSET: request * pages_per_seq,
    }
    rows = lane_rows(
        {lane: column.reshape(-1) for lane, column in columns.items()},
        UNION_WORDS,
    ).reshape(num_chunks, num_slots, UNION_WORDS)
    padding = padded_union_slots(num_slots) - num_slots
    count_rows = lane_rows({COUNT_UNIONS: num_unions}, UNION_WORDS)
    return jnp.concatenate(
        [count_rows[:, None], jnp.pad(rows, ((0, 0), (0, padding), (0, 0)))],
        axis=1,
    ).reshape(-1)


def chunk_row(chunk: int, num_slots: int) -> jax.Array:
    """Offset of this chunk's count row in the union table."""
    row = np.zeros(UNION_WORDS, np.int32)
    row[CHUNK_BLOCK_WORD] = (
        chunk * (1 + padded_union_slots(num_slots)) * UNION_WORDS
    )
    return jnp.asarray(row)


def union_attention(
    q_nope: jax.Array,
    q_pe: jax.Array,
    nope_cache: jax.Array,
    rope_cache: jax.Array,
    block_table: jax.Array,
    unions: UnionColumns,
    out: jax.Array,
    *,
    num_tokens: int,
    chunk_tokens: int,
    num_slots: int,
    top_k: int,
    sm_scale: float,
    kv_scale: jax.Array,
    max_seqlen_k: int,
    topk_indices: jax.Array | None,
    score_chunk: ScoreChunk | None,
    force_replay: bool = False,
) -> tuple[jax.Array, jax.Array]:
    """Write union requests into out and return the whole batch's selections.

    Each union belongs to the chunk containing its last token. Given indices
    are relative to the batch; fused top-k reads this chunk and its predecessor.
    """
    starts = chunk_starts(q_nope.shape[0], chunk_tokens)
    num_chunks = len(starts)
    ends = [first + chunk_tokens for first in starts]
    windows, counts = window_unions(
        unions, list(zip([0] + ends[:-1], ends)), num_slots
    )
    pages = padded_block_table(block_table)
    index_starts = starts if topk_indices is None else [0] * num_chunks
    table = union_table(windows, counts, index_starts, pages.shape[1])
    top_k = whole_chunk_slots(top_k)
    shape = UnionShape(
        num_tokens=q_nope.shape[0],
        union_tokens=UNION_TOKENS,
        union_slots=union_slots(top_k),
        num_slabs=bitmap_slabs(UNION_TOKENS * top_k),
        max_seqlen_k=max_seqlen_k,
        num_slots=num_slots,
    )
    # v7x keeps QK and PV in MXU accumulators; v6e stages them in VMEM.
    if pltpu.get_tpu_info().num_accumulators:
        kernel = dsa_union_attention_pallas
    else:
        kernel = dsa_union_attention_vmem_pallas
    scale = jnp.asarray(kv_scale, jnp.float32).reshape(1)

    def attend(
        queries, nope_rows, rope_rows, bitmap, schedule, previous, anchor
    ):
        return kernel(
            *queries,
            nope_rows,
            rope_rows.reshape(-1, NOPE_WORDS),
            bitmap,
            schedule,
            scale,
            union_tokens=UNION_TOKENS,
            num_unions=num_slots,
            sm_scale=sm_scale,
            num_slabs=shape.num_slabs,
            previous_out=after(previous, anchor),
            force_replay=force_replay,
        )

    if topk_indices is not None:
        # Launch gather c + 1 and union c + 2 before attending c. Pin their
        # inputs, not their outputs, so the attention need not wait for them.
        indices = slot_indices(topk_indices, top_k)

        def unite(chunk, anchor):
            pinned = table if anchor is None else after(table, anchor)
            selection = unite_chunk(
                indices,
                indices,
                pinned,
                chunk_row(chunk, num_slots),
                shape=shape,
            )
            return selection, pinned

        def gather(selection, anchor):
            positions, meta, bitmap, schedule, row = selection
            pinned = after(pages, meta if anchor is None else anchor)
            nope, rope, _ = gather_rows(
                row,
                positions,
                meta,
                pinned,
                nope_cache,
                rope_cache,
                num_tokens=num_slots,
                num_slots=shape.union_slots,
                writes_cache_rows=True,
            )
            return (nope, rope, bitmap, schedule), (meta, pinned)

        first, _ = unite(0, None)
        upcoming = unite(1, None)[0] if num_chunks > 1 else None
        current, (_, first_pages) = gather(first, None)
        q, pe = after((q_nope, q_pe), first_pages)
        step = queries = (q, jnp.swapaxes(pe, 1, 2))
        for chunk in range(1, num_chunks):
            following, launched = gather(upcoming, step)
            if chunk + 1 < num_chunks:
                upcoming, pinned = unite(chunk + 1, step)
                launched = (*launched, pinned)
            step = out = attend(queries, *current, out, (step, launched))
            current = following
        return attend(queries, *current, out, step), topk_indices

    # An off-boundary union may start in the previous chunk, never earlier.
    if num_chunks > 2 and chunk_tokens < UNION_TOKENS:
        raise ValueError(
            f"Fused union requires chunk_tokens >= {UNION_TOKENS} for more"
            f" than two chunks; got {chunk_tokens}."
        )
    lag = min(ATTEND_LAG, num_chunks - 1)
    scored = []
    selected = []
    padding = max(num_union_workers() - chunk_tokens, 0)

    def score(first, anchor):
        scores, lengths = score_chunk(first, chunk_tokens, anchor)
        scored.append((scores, lengths))
        return scores

    def select_and_gather(chunk, anchor):
        previous = (
            selected[-1]
            if chunk
            else lax.empty((chunk_tokens, top_k), jnp.int32)
        )
        # The fused top-k must not split one row across subcores: the
        # following gather reuses its VMEM. Give every worker at least one row.
        scores, lengths = scored[chunk]
        logits = jnp.pad(scores, ((0, padding), (0, 0), (0, 0)))
        valid = jnp.pad(lengths, (0, padding))
        geometry = topk.flat_topk_geometry(
            logits, valid, top_k, sparse_core_vmem_words()
        )
        indices, _, _, bitmap, schedule, _, nope, rope, _ = (
            topk_union_gather_chunk(
                valid,
                logits,
                previous,
                table if anchor is None else after(table, anchor),
                chunk_row(chunk, num_slots),
                pages.reshape(-1),
                nope_cache.reshape(-1, NOPE_WORDS),
                rope_cache.reshape(-1, ROPE_WORDS),
                geometry=geometry,
                shape=shape,
                page_size=nope_cache.shape[1],
                pages_per_seq=pages.shape[1],
            )
        )
        selected.append(indices[:chunk_tokens])
        return nope, rope, bitmap, schedule

    # Warm up, then launch selection c + 1 and score c + lag before MLA c.
    step = score(starts[0], None)
    current = select_and_gather(0, None)
    for first in starts[1 : lag + 1]:
        step = score(first, step)
    q, pe = after((q_nope, q_pe), step)
    step = queries = (q, jnp.swapaxes(pe, 1, 2))
    for chunk in range(num_chunks):
        following = (
            select_and_gather(chunk + 1, step)
            if chunk + 1 < num_chunks
            else None
        )
        later = chunk + lag
        if chunk > 0 and later < num_chunks:
            step = score(starts[later], step)
        step = out = attend(queries, *current, out, step)
        current = following
    # Reading the selections earlier would wait for the SparseCore launches.
    return out, assemble_indices(
        list(zip(starts, after(selected, out))), num_tokens
    )
