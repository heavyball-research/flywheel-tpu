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

"""DSA sparse MLA: each query token attends its own top-k cached latents.

The token axis runs in chunks of one size: the SparseCore gathers chunk
i + 1's rows from the split cache while the TensorCore attends chunk i.
"""

import collections
import functools

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl

from flywheel_tpu.core.tpu import NUM_LANES, NUM_SUBLANES
from flywheel_tpu.softmax_attention.mla.kernels.decode import (
    LATENT_DIM,
    ROPE_DIM,
)
from flywheel_tpu.sparse_attention.common.utils import (
    after,
    chunk_starts,
    lane_rows,
    slot_indices,
)
from flywheel_tpu.sparse_attention.dsa.cache_write import (
    check_caches,
    check_requests,
    token_positions,
)
from flywheel_tpu.sparse_attention.dsa.kernels.gather import (
    CHUNK_FIRST_INDEX_ROW,
    CHUNK_FIRST_TOKEN,
    CHUNK_SLOTS,
    CHUNK_WORDS,
    META_POSITION,
    META_SLOTS,
    META_TABLE_OFFSET,
    META_WORDS,
    NOPE_WORDS,
    ROPE_WORDS,
    dsa_gather_pallas,
    dsa_topk_gather_pallas,
    fused_topk_vmem_words,
    gather_slots,
)
from flywheel_tpu.sparse_attention.dsa.kernels.sparse_mla import (
    BLOCK_SLOTS,
    attention_scalars,
    dsa_sparse_mla_pallas,
    max_blocked_slots,
    tokens_per_step,
)
from flywheel_tpu.sparse_attention.dsa.selection import (
    ATTEND_LAG,
    ScoreChunk,
    assemble_indices,
    check_chunk_tokens,
    whole_steps,
)
from flywheel_tpu.topk import topk

# Note (david): a chunk's kernels lower once per shape, however many chunks
# of a call run them.
attend_chunk_rows = jax.jit(
    dsa_sparse_mla_pallas,
    static_argnames=(
        "num_chunk_tokens",
        "sm_scale",
        "return_lse",
        "writes_padding",
    ),
)
QUERY_DTYPE = jnp.dtype(jnp.bfloat16)
MAX_HEADS = NUM_LANES
# Note (david): a call cuts its tokens into about TARGET_CHUNKS chunks, so each
# gather runs under another chunk's attention; MIN_CHUNK_TOKENS keeps per-call
# cost from outweighing that overlap, MAX_CHUNK_TOKENS bounds the gathered HBM.
TARGET_CHUNKS = 8
MIN_CHUNK_TOKENS = 32
MAX_CHUNK_TOKENS = 256


def default_chunk_tokens(num_tokens: int, top_k: int) -> int:
    """Tokens a chunk of a call of num_tokens tokens of top_k slots holds: a
    whole number of attention steps."""
    step_tokens = tokens_per_step(num_tokens, top_k)
    target = min(
        MAX_CHUNK_TOKENS,
        max(MIN_CHUNK_TOKENS, pl.cdiv(num_tokens, TARGET_CHUNKS)),
    )
    return pl.cdiv(target, step_tokens) * step_tokens


def sparse_chunk_tokens(
    chunk_tokens: int | None, num_tokens: int, top_k: int
) -> int:
    """Choose the sparse gather size in whole MLA steps."""
    if chunk_tokens is None:
        return default_chunk_tokens(num_tokens, top_k)
    check_chunk_tokens(chunk_tokens, num_tokens, top_k)
    return chunk_tokens


def chunk_row(first_index_row: int, first_token: int | jax.Array) -> jax.Array:
    """Offsets into the index rows and the batch's token metadata."""
    lanes = jnp.arange(CHUNK_WORDS, dtype=jnp.int32)
    row = jnp.where(lanes == CHUNK_FIRST_TOKEN, first_token, 0)
    return jnp.where(lanes == CHUNK_FIRST_INDEX_ROW, first_index_row, row)


def padded_block_table(block_table: jax.Array) -> jax.Array:
    """Align each request's page IDs to a 32-byte SparseCore DMA granule."""
    width = block_table.shape[1]
    return jnp.pad(block_table, ((0, 0), (0, -width % NUM_SUBLANES)))


def sparse_metadata(
    cu_q_lens: jax.Array,
    kv_lens: jax.Array,
    block_table: jax.Array,
    kv_scale: jax.Array,
    num_tokens: int,
    num_slots: int,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Aligned page table, per-token gather rows and per-step MLA scalars."""
    table = padded_block_table(block_table)
    request, position = token_positions(cu_q_lens, kv_lens, num_tokens)
    step_tokens = tokens_per_step(num_tokens, num_slots)
    used = jnp.clip(position + 1, 0, num_slots).reshape(-1, step_tokens).max(1)
    blocked = (used + BLOCK_SLOTS - 1) // BLOCK_SLOTS * BLOCK_SLOTS
    step_slots = jnp.where(
        blocked > max_blocked_slots(num_slots), num_slots, blocked
    )
    token_meta = lane_rows(
        {
            META_TABLE_OFFSET: request * table.shape[1],
            META_POSITION: position,
            META_SLOTS: jnp.repeat(step_slots, step_tokens),
        },
        META_WORDS,
    )
    scale = jnp.asarray(kv_scale, jnp.float32).reshape(1)
    return table, token_meta, attention_scalars(scale, step_slots)


@functools.partial(
    jax.jit, static_argnames=("num_tokens", "num_slots", "writes_cache_rows")
)
def gather_rows(
    row: jax.Array,
    indices: jax.Array,
    token_meta: jax.Array,
    block_table: jax.Array,
    nope_cache: jax.Array,
    rope_cache: jax.Array,
    *,
    num_tokens: int,
    num_slots: int,
    writes_cache_rows: bool = False,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Gather NoPE, RoPE and flags from a page-aligned split cache."""
    return dsa_gather_pallas(
        row,
        indices.reshape(-1),
        token_meta,
        block_table.reshape(-1),
        nope_cache.reshape(-1, NOPE_WORDS),
        rope_cache.reshape(-1, ROPE_WORDS),
        num_tokens=num_tokens,
        top_k=num_slots,
        page_size=nope_cache.shape[1],
        pages_per_seq=block_table.shape[1],
        writes_cache_rows=writes_cache_rows,
    )


@functools.partial(jax.jit, static_argnames=("top_k",))
def select_and_gather(
    row: jax.Array,
    scores: jax.Array,
    row_lengths: jax.Array,
    token_meta: jax.Array,
    block_table: jax.Array,
    nope_cache: jax.Array,
    rope_cache: jax.Array,
    *,
    top_k: int,
) -> tuple[jax.Array, ...]:
    """One SparseCore launch: top-k, then gather directly from its VMEM."""
    geometry = topk.flat_topk_geometry(
        scores, row_lengths, top_k, fused_topk_vmem_words()
    )
    return dsa_topk_gather_pallas(
        row,
        token_meta,
        block_table.reshape(-1),
        nope_cache.reshape(-1, NOPE_WORDS),
        rope_cache.reshape(-1, ROPE_WORDS),
        row_lengths,
        scores,
        num_tokens=scores.shape[0],
        top_k=gather_slots(top_k),
        page_size=nope_cache.shape[1],
        pages_per_seq=block_table.shape[1],
        geometry=geometry,
    )


def chunk_outputs(
    outputs: tuple[jax.Array, ...], num_tokens: int, num_heads: int
) -> jax.Array | tuple[jax.Array, jax.Array]:
    """The attention's (out, [lse]) over padded tokens as the call's out, or
    (out, lse) with lse (H, T)."""
    out = outputs[0][:num_tokens]
    if len(outputs) == 1:
        return out
    else:
        lse = outputs[1].reshape(-1, NUM_LANES)
        return out, lse[:num_tokens, :num_heads].T


@functools.partial(
    jax.jit, static_argnames=("sm_scale", "return_lse", "chunk_tokens")
)
def dsa_sparse_mla(
    q_nope: jax.Array,
    q_pe: jax.Array,
    nope_cache: jax.Array,
    rope_cache: jax.Array,
    topk_indices: jax.Array,
    cu_q_lens: jax.Array,
    kv_lens: jax.Array,
    block_table: jax.Array,
    *,
    sm_scale: float,
    kv_scale: jax.Array,
    return_lse: bool = False,
    chunk_tokens: int | None = None,
) -> jax.Array | tuple[jax.Array, jax.Array]:
    """Each query token attends its selected cache positions as MQA with one
    key head of the latent and the rope, and the latent as the value.

    The probabilities round to bf16 for P @ V. One kernel serves decode
    and prefill tokens alike.

    Args:
      q_nope: (T, H, LATENT_DIM) bf16 queries with W_UK absorbed, packed
        token-major; H at most 128.
      q_pe: (T, H, ROPE_DIM) bf16 rope queries.
      nope_cache, rope_cache: dsa_cache_shapes(num_pages, page_size) int32
        split fp8 cache, holding every token the indices name; read only.
      topk_indices: (T, top_k) int32 logical positions within each token's
        request, -1 for an unused slot; any top_k. Slots from
        min(top_k, position + 1) on are unused whatever they hold.
      cu_q_lens: (B + 1,) int32 from 0, nondecreasing: request r's tokens are
        rows [cu_q_lens[r], cu_q_lens[r + 1]); rows past cu_q_lens[B] are
        padding, with a zero output.
      kv_lens: (B,) int32 tokens of each request in the cache, its tokens the
        last q_len of them.
      block_table: (B, pages_per_seq) int32 cache page of each request page.
      sm_scale: scale of q_nope . latent + q_pe . rope.
      kv_scale: f32 scalar, a cached value being its fp8 value times
        kv_scale; traced, so a new scale compiles no new kernel.
      return_lse: also return the natural-log lse.
      chunk_tokens: tokens a chunk holds, a multiple of the attention step's
        tokens; default_chunk_tokens(T, top_k) if None.

    Returns:
      out (T, H, LATENT_DIM) bf16, or (out, lse) with return_lse, lse (H, T)
      f32, +inf for a token that sees no key.
    """
    num_tokens = q_nope.shape[0]
    check_operands(
        q_nope, q_pe, nope_cache, rope_cache, cu_q_lens, kv_lens, block_table
    )
    check_indices(topk_indices, num_tokens)
    top_k = topk_indices.shape[1]
    chunk_tokens = sparse_chunk_tokens(chunk_tokens, num_tokens, top_k)
    out, _ = sparse_attention(
        q_nope,
        q_pe,
        nope_cache,
        rope_cache,
        cu_q_lens,
        kv_lens,
        block_table,
        top_k=top_k,
        sm_scale=sm_scale,
        kv_scale=kv_scale,
        return_lse=return_lse,
        chunk_tokens=chunk_tokens,
        topk_indices=topk_indices,
        score_chunk=None,
    )
    return out


def sparse_attention(
    q_nope: jax.Array,
    q_pe: jax.Array,
    nope_cache: jax.Array,
    rope_cache: jax.Array,
    cu_q_lens: jax.Array,
    kv_lens: jax.Array,
    block_table: jax.Array,
    *,
    top_k: int,
    sm_scale: float,
    kv_scale: jax.Array,
    return_lse: bool,
    chunk_tokens: int,
    topk_indices: jax.Array | None,
    score_chunk: ScoreChunk | None,
) -> tuple[jax.Array | tuple[jax.Array, jax.Array], jax.Array]:
    """Attend given selections or pipeline scoring with attention."""
    num_tokens, num_heads, _ = q_nope.shape
    padded = whole_steps(num_tokens, top_k)
    pad = ((0, padded - num_tokens), (0, 0), (0, 0))
    q_nope = jnp.pad(q_nope, pad)
    q_pe_t = jnp.pad(jnp.swapaxes(q_pe, 1, 2), pad)
    num_slots = gather_slots(top_k)
    table, meta, scalars = sparse_metadata(
        cu_q_lens, kv_lens, block_table, kv_scale, padded, num_slots
    )
    gather_inputs = meta, table, nope_cache, rope_cache

    # With one score chunk, run top-k once and tile only the gather and MLA.
    if score_chunk is not None and chunk_tokens == padded:
        scores, lengths = score_chunk(0, padded, None)
        topk_indices = topk.top_k(scores, top_k, row_lengths=lengths)
        chunk_tokens = default_chunk_tokens(padded, top_k)

    chunk_tokens = min(chunk_tokens, padded)
    starts = chunk_starts(padded, chunk_tokens)

    def attend(first, rows, previous, anchor=None):
        return attend_chunk_rows(
            q_nope,
            q_pe_t,
            *rows,
            scalars if anchor is None else after(scalars, anchor),
            previous,
            cu_q_lens=cu_q_lens,
            first_token=jnp.full((1,), first, jnp.int32),
            num_chunk_tokens=chunk_tokens,
            sm_scale=sm_scale,
            return_lse=return_lse,
            writes_padding=True,
        )

    outputs = None
    if topk_indices is not None:
        indices = slot_indices(topk_indices, num_slots)
        for first in starts:
            rows = gather_rows(
                chunk_row(first, first),
                indices,
                *gather_inputs,
                num_tokens=chunk_tokens,
                num_slots=num_slots,
            )
            outputs = attend(first, rows, outputs)
    else:
        # TensorCore scores c + lag before attending c. The intervening
        # SparseCore calls select and gather independently of the attention.
        lag = min(ATTEND_LAG, len(starts) - 1)
        pending = collections.deque()
        selections = []
        anchor = None
        for first in starts:
            scores, lengths = score_chunk(first, chunk_tokens, anchor)
            *rows, selected = select_and_gather(
                chunk_row(0, first),
                scores,
                lengths,
                *gather_inputs,
                top_k=top_k,
            )
            pending.append((first, rows))
            selections.append((first, selected))
            anchor = scores
            if len(pending) > lag:
                outputs = attend(*pending.popleft(), outputs, scores)
                anchor = outputs[0]
        for first, rows in pending:
            outputs = attend(first, rows, outputs)
        topk_indices = assemble_indices(selections, num_tokens)

    return (
        chunk_outputs(outputs, num_tokens, num_heads),
        topk_indices[:num_tokens],
    )


def whole_chunk_slots(top_k: int) -> int:
    """top_k slots up to whole CHUNK_SLOTS chunks: the index row the
    SparseCore kernels read."""
    return pl.cdiv(top_k, CHUNK_SLOTS) * CHUNK_SLOTS


def whole_chunk_indices(topk_indices: jax.Array) -> jax.Array:
    """The (T, top_k) indices, then UNUSED_INDEX through whole chunks."""
    return slot_indices(topk_indices, whole_chunk_slots(topk_indices.shape[1]))


def check_operands(
    q_nope: jax.Array,
    q_pe: jax.Array,
    nope_cache: jax.Array,
    rope_cache: jax.Array,
    cu_q_lens: jax.Array,
    kv_lens: jax.Array,
    block_table: jax.Array,
) -> None:
    """Fails unless the sparse MLA's queries, caches and requests meet its
    contract."""
    num_tokens, num_heads, _ = q_nope.shape
    check_caches(nope_cache, rope_cache)
    check_requests(cu_q_lens, kv_lens, block_table)
    if q_nope.shape[2] != LATENT_DIM or q_pe.shape != (
        num_tokens,
        num_heads,
        ROPE_DIM,
    ):
        raise ValueError(
            f"q_nope and q_pe must be (T, H, {LATENT_DIM}) and (T, H,"
            f" {ROPE_DIM}); got {q_nope.shape} and {q_pe.shape}."
        )
    elif {q_nope.dtype, q_pe.dtype} != {QUERY_DTYPE}:
        raise NotImplementedError(
            "The sparse MLA takes bf16 queries; got"
            f" {q_nope.dtype} and {q_pe.dtype}."
        )
    elif num_heads > MAX_HEADS or num_heads % NUM_SUBLANES:
        raise NotImplementedError(
            f"The sparse MLA supports a multiple of {NUM_SUBLANES} heads up to"
            f" {MAX_HEADS}; got {num_heads}."
        )


def check_indices(topk_indices: jax.Array, num_tokens: int) -> None:
    """Fails unless topk_indices is (num_tokens, top_k) int32 with top_k
    positive."""
    if (
        topk_indices.ndim != 2
        or topk_indices.shape[0] != num_tokens
        or topk_indices.shape[1] < 1
    ):
        raise ValueError(
            f"topk_indices must be ({num_tokens}, top_k) with top_k positive;"
            f" got {topk_indices.shape}."
        )
    elif topk_indices.dtype != jnp.dtype(jnp.int32):
        raise NotImplementedError(
            f"topk_indices must be int32; got {topk_indices.dtype}."
        )
