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

"""Ragged write of prefill chunks into the paged MLA latent cache."""

# Dimensions.
#   B              requests
#   T              new tokens, packed token-major
#   N              pages of the cache pool
#   page_size      tokens of a page
#   packing        tokens of a 32-bit cache word
#   W              words of a page: page_size // packing
#   pages_per_seq  pages of a request's block_table row

import functools

import jax
import jax.numpy as jnp
from jaxtyping import Array, Float, Int

from flywheel_tpu.softmax_attention.mla.decode import CACHE_DTYPES
from flywheel_tpu.softmax_attention.mla.kernels.cache_write import (
    mla_cache_write_pallas,
)
from flywheel_tpu.softmax_attention.mla.kernels.cache_write_config import (
    default_mla_cache_write_config,
)
from flywheel_tpu.softmax_attention.mla.kernels.decode import (
    CACHE_ROW_DIM,
    LATENT_DIM,
    ROPE_DIM,
    cache_packing,
    cache_tile_rows,
)


def check_cache_write_operands(
    new_kv_c: jax.Array,
    new_k_pe: jax.Array,
    kv_cache: jax.Array,
    cu_q_lens: jax.Array,
    kv_lens: jax.Array,
    block_table: jax.Array,
) -> None:
    """Fails unless mla_cache_write takes the operands: a ValueError for
    operands that break its contract, a NotImplementedError for valid ones
    the kernel does not support."""
    cache_dtype = jnp.dtype(kv_cache.dtype)
    packing = cache_packing(cache_dtype)
    num_tokens = new_kv_c.shape[0]
    batch = block_table.shape[0]
    if cache_dtype not in CACHE_DTYPES:
        raise NotImplementedError(
            "mla_cache_write supports bfloat16 and float8_e4m3fn caches only;"
            f" got {cache_dtype}."
        )
    if kv_cache.ndim != 4 or kv_cache.shape[2:] != (packing, CACHE_ROW_DIM):
        raise ValueError(
            f"A {cache_dtype} kv_cache must be (num_pages, page_size /"
            f" {packing}, {packing}, {CACHE_ROW_DIM}); got {kv_cache.shape}."
        )
    _, page_words, _, _ = kv_cache.shape
    page_size = page_words * packing
    tile_rows = cache_tile_rows(cache_dtype)
    if page_size % tile_rows:
        raise NotImplementedError(
            f"mla_cache_write supports a {cache_dtype} page_size of whole"
            f" {tile_rows}-token tiles only; got {page_size}."
        )
    if new_kv_c.shape != (num_tokens, LATENT_DIM) or new_k_pe.shape != (
        num_tokens,
        ROPE_DIM,
    ):
        raise ValueError(
            f"new_kv_c and new_k_pe must be (T, {LATENT_DIM}) and (T,"
            f" {ROPE_DIM}); got {new_kv_c.shape} and {new_k_pe.shape}."
        )
    if {new_kv_c.dtype, new_k_pe.dtype} != {cache_dtype}:
        raise ValueError(
            "new_kv_c and new_k_pe must be in the cache's dtype"
            f" {cache_dtype}; got {new_kv_c.dtype} and {new_k_pe.dtype}."
        )
    if (
        block_table.ndim != 2
        or batch == 0
        or cu_q_lens.shape != (batch + 1,)
        or kv_lens.shape != (batch,)
    ):
        raise ValueError(
            "block_table, cu_q_lens and kv_lens must be (B, pages_per_seq),"
            f" (B + 1,) and (B,) with B >= 1; got {block_table.shape},"
            f" {cu_q_lens.shape} and {kv_lens.shape}."
        )
    if {cu_q_lens.dtype, kv_lens.dtype, block_table.dtype} != {
        jnp.dtype(jnp.int32)
    }:
        raise ValueError(
            "cu_q_lens, kv_lens and block_table must be int32; got"
            f" {cu_q_lens.dtype}, {kv_lens.dtype} and {block_table.dtype}."
        )


# Note (david): the cache is donated so that the write aliases the caller's
# buffer instead of a copy of the whole pool; under an outer jax.jit, donate
# it on that jit instead.
@functools.partial(
    jax.jit, static_argnames=("interpret",), donate_argnames=("kv_cache",)
)
def mla_cache_write(
    new_kv_c: Float[Array, "T LATENT_DIM"],
    new_k_pe: Float[Array, "T ROPE_DIM"],
    kv_cache: Float[Array, "N W packing CACHE_ROW_DIM"],
    cu_q_lens: Int[Array, "B+1"],
    kv_lens: Int[Array, "B"],
    block_table: Int[Array, "B pages_per_seq"],
    *,
    interpret: bool = False,
) -> Float[Array, "N W packing CACHE_ROW_DIM"]:
    """Writes each request's chunk of new latent tokens into its pages, each
    token's cache row its latent, its rope and zeros.

    Every other bit of the cache keeps its value. HBM traffic follows the
    chunks' tokens: only the cache tiles a chunk starts or ends inside are
    read, to keep their other tokens.

    Args:
      new_kv_c: new latents in the cache's dtype, token-major packed: request
        r's at rows [cu_q_lens[r], cu_q_lens[r + 1]), the rows past
        cu_q_lens[B] padding. A T of whole cache tiles is read in place; any
        other T is padded to them first, a copy of the new tokens.
      new_k_pe: new ropes, likewise.
      kv_cache: mla_cache_shape(N, page_size, dtype), bf16 or float8_e4m3fn,
        with page_size whole cache tiles; updated in place.
      cu_q_lens: int32 cumulative chunk lengths from 0; a request of none is
        inactive and writes nothing.
      kv_lens: int32 tokens of each request after the write, its chunk at
        [kv_lens - q_len, kv_lens).
      block_table: int32 cache page of each request page; entries past
        cdiv(kv_lens, page_size) may hold anything.
      interpret: run the Pallas interpreter.

    Returns:
      kv_cache with the chunks written.
    """
    check_cache_write_operands(
        new_kv_c, new_k_pe, kv_cache, cu_q_lens, kv_lens, block_table
    )
    config = default_mla_cache_write_config()
    return mla_cache_write_pallas(
        new_kv_c,
        new_k_pe,
        kv_cache,
        cu_q_lens,
        kv_lens,
        block_table,
        group_tokens=config.group_tokens,
        interpret=interpret,
    )
