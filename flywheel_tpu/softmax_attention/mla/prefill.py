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

"""Absorbed MLA chunked prefill on a paged latent cache."""

# Dimensions.
#   B              requests
#   T              query tokens of the chunk, packed token-major
#   H              query heads
#   N              pages of the cache pool
#   page_size      tokens of a page
#   packing        tokens of a 32-bit cache word
#   W              words of a page: page_size // packing
#   pages_per_seq  pages of a request's block_table row

import functools

import jax
import jax.numpy as jnp
from jaxtyping import Array, Float, Int

from flywheel_tpu.softmax_attention.mla.decode import (
    CACHE_DTYPES,
    FP8_CACHE_DTYPE,
    QUERY_DTYPE,
)
from flywheel_tpu.softmax_attention.mla.kernels.decode import (
    CACHE_ROW_DIM,
    LATENT_DIM,
    ROPE_DIM,
    cache_packing,
    cache_tile_rows,
)
from flywheel_tpu.softmax_attention.mla.kernels.prefill import (
    mla_prefill_pallas,
)
from flywheel_tpu.softmax_attention.mla.kernels.prefill_config import (
    default_mla_prefill_config,
)

SUPPORTED_HEADS = (8, 16, 32, 64, 128)


def check_prefill_operands(
    q_nope: jax.Array,
    q_pe: jax.Array,
    kv_cache: jax.Array,
    cu_q_lens: jax.Array,
    kv_lens: jax.Array,
    block_table: jax.Array,
    *,
    kv_scale: jax.Array | None,
    max_seqlen_q: int,
    max_seqlen_k: int,
) -> None:
    """Fails unless flash_mla_prefill takes the operands: a ValueError for
    operands that break its contract, a NotImplementedError for valid ones
    the kernel does not support."""
    num_tokens, num_heads, _ = q_nope.shape
    batch = kv_lens.shape[0]
    cache_dtype = jnp.dtype(kv_cache.dtype)
    packing = cache_packing(cache_dtype)
    if not (
        q_pe.shape == (num_tokens, num_heads, ROPE_DIM)
        and q_nope.shape[-1] == LATENT_DIM
        and cu_q_lens.shape == (batch + 1,)
        and block_table.ndim == 2
        and block_table.shape[0] == batch
    ):
        raise ValueError(
            "flash_mla_prefill takes q_nope (T, H, LATENT_DIM), q_pe (T, H,"
            " ROPE_DIM), cu_q_lens (B + 1,), kv_lens (B,) and block_table (B,"
            f" pages_per_seq); got {q_nope.shape}, {q_pe.shape},"
            f" {cu_q_lens.shape}, {kv_lens.shape} and {block_table.shape}."
        )
    if num_heads not in SUPPORTED_HEADS:
        raise NotImplementedError(
            f"flash_mla_prefill supports {SUPPORTED_HEADS} query heads; got"
            f" {num_heads}."
        )
    if {q_nope.dtype, q_pe.dtype} != {QUERY_DTYPE}:
        raise NotImplementedError(
            "flash_mla_prefill supports bfloat16 queries only; got"
            f" {q_nope.dtype} and {q_pe.dtype}."
        )
    if {cu_q_lens.dtype, kv_lens.dtype, block_table.dtype} != {
        jnp.dtype(jnp.int32)
    }:
        raise ValueError(
            "cu_q_lens, kv_lens and block_table must be int32; got"
            f" {cu_q_lens.dtype}, {kv_lens.dtype} and {block_table.dtype}."
        )
    if cache_dtype not in CACHE_DTYPES:
        raise NotImplementedError(
            "flash_mla_prefill supports bfloat16 and float8_e4m3fn caches"
            f" only; got {cache_dtype}."
        )
    if kv_cache.ndim != 4 or kv_cache.shape[2:] != (packing, CACHE_ROW_DIM):
        raise ValueError(
            f"A {cache_dtype} kv_cache must be mla_cache_shape(num_pages,"
            f" page_size, dtype); got {kv_cache.shape}."
        )
    _, page_words, _, _ = kv_cache.shape
    page_size = page_words * packing
    tile_rows = cache_tile_rows(cache_dtype)
    if page_size % tile_rows:
        raise NotImplementedError(
            f"flash_mla_prefill supports a {cache_dtype} page_size of whole"
            f" {tile_rows}-token tiles only; got {page_size}."
        )
    if (cache_dtype == FP8_CACHE_DTYPE) != (kv_scale is not None):
        raise ValueError(
            "kv_scale must be given for an fp8 cache and only for it; the"
            f" cache is {cache_dtype}."
        )
    if not 1 <= max_seqlen_q <= num_tokens:
        raise ValueError(
            f"max_seqlen_q must be in [1, T={num_tokens}]; got {max_seqlen_q}."
        )
    _, pages_per_seq = block_table.shape
    capacity = pages_per_seq * page_size
    if not 1 <= max_seqlen_k <= capacity:
        raise ValueError(
            f"max_seqlen_k must be in [1, the {capacity} tokens block_table"
            f" holds]; got {max_seqlen_k}."
        )


@functools.partial(
    jax.jit,
    static_argnames=(
        "sm_scale",
        "causal",
        "return_lse",
        "max_seqlen_q",
        "max_seqlen_k",
        "interpret",
    ),
)
def flash_mla_prefill(
    q_nope: Float[Array, "T H LATENT_DIM"],
    q_pe: Float[Array, "T H ROPE_DIM"],
    kv_cache: Float[Array, "N W packing CACHE_ROW_DIM"],
    cu_q_lens: Int[Array, "B+1"],
    kv_lens: Int[Array, "B"],
    block_table: Int[Array, "B pages_per_seq"],
    *,
    sm_scale: float,
    kv_scale: Float[Array, ""] | None = None,
    causal: bool = True,
    return_lse: bool = False,
    max_seqlen_q: int,
    max_seqlen_k: int,
    interpret: bool = False,
) -> (
    Float[Array, "T H LATENT_DIM"]
    | tuple[Float[Array, "T H LATENT_DIM"], Float[Array, "H T"]]
):
    """Attends a ragged chunk of queries to their requests' cache as MQA with
    one key head of the latent and the rope, and the latent as the value. The
    chunk's own latents must already be in the cache.

    Args:
      q_nope: bf16 queries with W_UK absorbed, packed token-major; H is one
        of SUPPORTED_HEADS.
      q_pe: bf16 rope queries.
      kv_cache: mla_cache_shape(N, page_size, dtype), bf16 or float8_e4m3fn,
        with page_size whole cache tiles of the dtype; read only.
      cu_q_lens: int32 from 0, nondecreasing: request r's queries are rows
        [cu_q_lens[r], cu_q_lens[r + 1]); the rows past cu_q_lens[B] are
        padding, whose outputs are unspecified.
      kv_lens: int32 tokens of each request in the cache, its chunk the last
        q_len of them.
      block_table: int32 cache page of each request page; entries past
        cdiv(kv_lens, page_size) may hold anything.
      sm_scale: scale of q_nope . latent + q_pe . rope.
      kv_scale: f32 scalar of an fp8 cache, whose real values are fp8 *
        kv_scale, or None for a bf16 cache. It is traced, so a new scale
        compiles no new kernel.
      causal: chunk token i sees the positions up to kv_lens - q_len + i;
        without it every token sees all kv_lens positions.
      return_lse: also return the natural-log lse.
      max_seqlen_q: a static bound on the q_lens, which sizes the q blocks and
        the schedule.
      max_seqlen_k: a static bound on kv_lens, which sizes the kv blocks.
      interpret: run the Pallas interpreter.

    Returns:
      out bf16, or (out, lse) with return_lse, lse f32, +inf for a row that
      sees no key.
    """
    check_prefill_operands(
        q_nope,
        q_pe,
        kv_cache,
        cu_q_lens,
        kv_lens,
        block_table,
        kv_scale=kv_scale,
        max_seqlen_q=max_seqlen_q,
        max_seqlen_k=max_seqlen_k,
    )
    _, num_heads, _ = q_nope.shape
    _, page_words, packing, _ = kv_cache.shape
    _, pages_per_seq = block_table.shape
    config = default_mla_prefill_config(
        num_heads=num_heads,
        page_size=page_words * packing,
        pages_per_seq=pages_per_seq,
        cache_dtype=jnp.dtype(kv_cache.dtype),
        return_lse=return_lse,
        max_seqlen_q=max_seqlen_q,
        max_seqlen_k=max_seqlen_k,
        batch=kv_lens.shape[0],
        num_tokens=q_nope.shape[0],
    )
    return mla_prefill_pallas(
        q_nope,
        q_pe,
        kv_cache,
        cu_q_lens,
        kv_lens,
        block_table,
        kv_scale=kv_scale,
        sm_scale=sm_scale,
        causal=causal,
        return_lse=return_lse,
        max_seqlen_q=max_seqlen_q,
        interpret=interpret,
        block_q=config.block_q,
        block_kv=config.block_kv,
        row_groups=config.row_groups,
    )
