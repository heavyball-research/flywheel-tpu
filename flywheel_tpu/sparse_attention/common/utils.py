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

"""Shared sparse-attention constants, byte-plane transposition, bitmap sizing,
and host-side token/chunk/ordering helpers used by both DSA and CSA2."""

import jax
import jax.numpy as jnp
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from flywheel_tpu.core.tpu import NUM_LANES, NUM_SUBLANES
from flywheel_tpu.sparse_attention.common.gather import (
    BYTE_BITS,
    HALF_BITS,
    UNUSED_INDEX,
    WORD_BITS,
)

FP8_DTYPE = jnp.dtype(jnp.float8_e4m3fn)
# A bitmap word row covers SLAB_POSITIONS positions: bit b of lane l flags
# position b * NUM_LANES + l of the slab.
SLAB_POSITIONS = WORD_BITS * NUM_LANES


def bitmap_rows(num_slabs: int) -> int:
    """Word rows of a token's bitmap: its slabs in whole sublane tiles."""
    return pl.cdiv(num_slabs, NUM_SUBLANES) * NUM_SUBLANES


def pack_low(x: jax.Array, y: jax.Array, bits: int) -> jax.Array:
    """Words whose 2 * bits-wide fields hold x's low bits, then y's."""
    if bits == HALF_BITS:
        return pltpu.pack_elementwise([x, y], packed_dtype=jnp.int16)
    packed = pltpu.pack_elementwise(
        [pltpu.bitcast(x, jnp.int16), pltpu.bitcast(y, jnp.int16)],
        packed_dtype=jnp.int8,
    )
    return pltpu.bitcast(packed, jnp.uint32)


def pack_pair(
    x: jax.Array, y: jax.Array, bits: int
) -> tuple[jax.Array, jax.Array]:
    """Interleave x's and y's low and high bits-wide fields of each
    2 * bits-wide field: (x low, y low) words and (x high, y high) words."""
    return pack_low(x, y, bits), pack_low(x >> bits, y >> bits, bits)


def byte_planes(words: list[jax.Array]) -> tuple[jax.Array, ...]:
    """Four word arrays -> four byte planes: plane b word byte j is
    words[j]'s byte b, by a 16-bit then an 8-bit pack round."""
    w0, w1, w2, w3 = words
    w0, w2 = pack_pair(w0, w2, HALF_BITS)
    w1, w3 = pack_pair(w1, w3, HALF_BITS)
    p0, p1 = pack_pair(w0, w1, BYTE_BITS)
    p2, p3 = pack_pair(w2, w3, BYTE_BITS)
    return p0, p1, p2, p3


def token_values(
    cu_q_lens: jax.Array, values: jax.Array, num_tokens: int
) -> jax.Array:
    """(T,) int32: each token's entry of its request in the (B,) int32
    values, the last request's for padding rows."""
    # Note (david): a gather from a short table lowers to one select pass per
    # entry, so the value is the first entry plus the steps before each token.
    token = jnp.arange(num_tokens, dtype=jnp.int32)
    is_past = cu_q_lens[None, 1:-1] <= token[:, None]
    steps = values[1:] - values[:-1]
    return values[0] + jnp.sum(
        jnp.where(is_past, steps[None, :], 0), axis=1, dtype=jnp.int32
    )


def token_positions(
    cu_q_lens: jax.Array, kv_lens: jax.Array, num_tokens: int
) -> tuple[jax.Array, jax.Array]:
    """(request, position) of each of num_tokens packed tokens, (T,) int32.
    Padding rows are request 0 at position -1."""
    batch = kv_lens.shape[0]
    token = jnp.arange(num_tokens, dtype=jnp.int32)
    # Note (david): counting the requests that end by a token avoids a gather.
    request = jnp.sum(
        cu_q_lens[None, 1:] <= token[:, None], axis=1, dtype=jnp.int32
    )
    is_padding = request >= batch
    request = jnp.where(is_padding, 0, request)
    position = (
        token_values(cu_q_lens, kv_lens - cu_q_lens[1:], num_tokens) + token
    )
    return request, jnp.where(is_padding, -1, position)


def lane_rows(columns: dict[int, jax.Array], num_words: int) -> jax.Array:
    """(N, num_words) rows of the (N,) columns keyed by their lane, zeros in
    the other lanes."""
    zeros = jnp.zeros_like(next(iter(columns.values())))
    return jnp.stack(
        [columns.get(lane, zeros) for lane in range(num_words)], axis=1
    )


def chunk_starts(num_tokens: int, chunk_tokens: int) -> list[int]:
    """First tokens of chunks of chunk_tokens tokens that cover num_tokens:
    consecutive, the last one moved back to end at num_tokens, so that every
    chunk has one size and shares one compile; its tokens that the chunk
    before it holds too are computed twice, to the same values."""
    return [
        min(first, num_tokens - chunk_tokens)
        for first in range(0, num_tokens, chunk_tokens)
    ]


def slot_indices(topk_indices: jax.Array, num_slots: int) -> jax.Array:
    """The (T, num_slots) indices the gather reads: the (T, top_k) indices,
    then UNUSED_INDEX in the slots past top_k."""
    top_k = topk_indices.shape[1]
    if top_k == num_slots:
        return topk_indices
    return jnp.pad(
        topk_indices,
        ((0, 0), (0, num_slots - top_k)),
        constant_values=UNUSED_INDEX,
    )


def after[Value](value: Value, anchor: object) -> Value:
    """value, which XLA may use only once anchor exists. A SparseCore call
    with a pinned operand launches after anchor; a SparseCore call's output
    in value or anchor waits for the call there."""
    return lax.optimization_barrier((value, anchor))[0]
