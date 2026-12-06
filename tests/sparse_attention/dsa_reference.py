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

"""Host references of DeepSeek sparse attention (DSA): the lightning indexer
and the sparse MLA, on logical tensors.

The indexer quantizes q and k per block to float8_e4m3fn under UE8M0 scales
and scores key s for token t as

    k_scale[s] * sum_h w[t, h] * relu(q_fp8[t, h] . k_fp8[s])

in f32. A token sees the causal prefix of its request, and its top-k are the
indices of its min(INDEX_TOPK, row length) highest scores.

The paged index-K cache keeps tokens along lanes: cache[page, g, i, slot] is
byte i of key dim 4 * g + i for g < KEY_GROUPS, and group SCALE_GROUP holds
the UE8M0 scale in byte 0.

The sparse MLA reference is mla/reference.py's attention with each token's
selection as its mask.

The kernel tests' batches are LENGTH_CELLS at each top_k of TOP_KS; the
layer test also runs a prefill grid and a decode grid, whose cases
make_prefill_grid_case and make_decode_grid_case lay out.
"""

import dataclasses
import random
from typing import NamedTuple

import jax.numpy as jnp
import numpy as np

from flywheel_tpu.softmax_attention.mla.decode import (
    FP8_CACHE_DTYPE,
    LATENT_DIM,
    ROPE_DIM,
)
from flywheel_tpu.sparse_attention.dsa.indexer import (
    CACHE_GROUPS,
    FP8_DTYPE,
    INDEX_HEAD_DIM,
    KEY_GROUPS,
    SCALE_GROUP,
    WORD_BYTES,
)
from flywheel_tpu.sparse_attention.dsa.routing import MIN_MASKED_DENSE_Q_LEN
from tests.softmax_attention.mla.reference import (
    QK_DIM,
    SM_SCALE,
    cdiv,
    clamped_randn,
    paged_cache,
)

INDEX_TOPK = 2048
# Index heads of DeepSeek and of GLM.
DEEPSEEK_V32_INDEX_HEADS = 64
GLM52_INDEX_HEADS = 32
FP8_MAX = 448.0
# A block's max abs is floored here before it sets the scale.
AMAX_FLOOR = 1e-4
F32_MANTISSA_BITS = 23
F32_MANTISSA_MASK = (1 << F32_MANTISSA_BITS) - 1
F32_EXPONENT_MASK = 0xFF
# Token rows scored at a time, which bounds the logits' memory.
REFERENCE_ROWS = 64
# Each batch's (q_lens, kv_lens): keys that end on a page and inside one,
# requests just past top_k, and requests of several chunks.
LENGTH_CELLS = (
    ((1, 3, 7, 2), (1, 63, 127, 64)),
    ((129, 3, 1), (4097, 2051, 2049)),
    ((3, 128, 641), (16384, 16000, 12289)),
)
TOP_KS = (512, 2048)
# Padding rows after each batch's tokens.
PADDED_TOKENS = 3


def ue8m0_scale_exponent(amax: np.ndarray) -> np.ndarray:
    """The biased exponent (uint8) of the UE8M0 scale of blocks of max abs
    amax: 2 ** ceil(log2(max(amax, AMAX_FLOOR) / FP8_MAX)), the ratio
    rounded to f32 first."""
    ratio = np.maximum(amax.astype(np.float32), np.float32(AMAX_FLOOR))
    ratio = ratio * np.float32(1.0 / FP8_MAX)
    bits = ratio.view(np.uint32)
    exponent = (bits >> F32_MANTISSA_BITS) & F32_EXPONENT_MASK
    has_mantissa = (bits & F32_MANTISSA_MASK) != 0
    return (exponent + has_mantissa).astype(np.uint8)


def exponent_to_scale(exponent: np.ndarray) -> np.ndarray:
    """f32 power of two of a UE8M0 biased exponent."""
    return (exponent.astype(np.uint32) << F32_MANTISSA_BITS).view(np.float32)


def ue8m0_quantize(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """UE8M0 quantization over the last axis, one INDEX_HEAD_DIM block:
    (x / scale clamped to +-FP8_MAX as FP8_DTYPE, scale f32)."""
    values = np.asarray(x).astype(np.float32)
    scale = exponent_to_scale(ue8m0_scale_exponent(np.abs(values).max(-1)))
    quantized = np.clip(values / scale[..., None], -FP8_MAX, FP8_MAX)
    return quantized.astype(FP8_DTYPE), scale


def index_weights(weights_proj: np.ndarray, q_scale: np.ndarray) -> np.ndarray:
    """The indexer's per-head weights w (T, H) f32 from the weight
    projection's output and q's UE8M0 scales, both (T, H)."""
    num_heads = weights_proj.shape[-1]
    softmax_scale = np.float32(INDEX_HEAD_DIM**-0.5)
    head_scale = np.float32(num_heads**-0.5)
    return (
        weights_proj.astype(np.float32) * head_scale * q_scale * softmax_scale
    )


def chunk_positions(
    cu_q_lens: np.ndarray, kv_lens: np.ndarray
) -> list[tuple[int, int, int]]:
    """Per request, (first token row, first cache position, q_len) of its
    chunk of new tokens at cache positions [kv_len - q_len, kv_len)."""
    cu_q_lens = np.asarray(cu_q_lens)
    return [
        (int(cu_q_lens[r]), int(kv_len) - q_len, q_len)
        for r, kv_len in enumerate(np.asarray(kv_lens).tolist())
        for q_len in (int(cu_q_lens[r + 1] - cu_q_lens[r]),)
    ]


def write_index_chunks(
    cache: np.ndarray,
    k_fp8: np.ndarray,
    k_scale: np.ndarray,
    cu_q_lens: np.ndarray,
    kv_lens: np.ndarray,
    block_table: np.ndarray,
) -> np.ndarray:
    """A copy of the byte cache with each request's chunk tokens, rows of
    k_fp8 (T, INDEX_HEAD_DIM) and k_scale (T,), written at their positions;
    every other byte keeps its value."""
    cache = np.array(cache, copy=True)
    page_size = cache.shape[-1]
    key_bytes = np.asarray(k_fp8).view(np.uint8)
    exponents = (
        np.asarray(k_scale, np.float32).view(np.uint32) >> F32_MANTISSA_BITS
    ).astype(np.uint8)
    block_table = np.asarray(block_table)
    for r, (row, start, q_len) in enumerate(
        chunk_positions(cu_q_lens, kv_lens)
    ):
        for offset in range(q_len):
            position = start + offset
            page = block_table[r, position // page_size]
            slot = position % page_size
            cache[page, :KEY_GROUPS, :, slot] = key_bytes[row + offset].reshape(
                KEY_GROUPS, WORD_BYTES
            )
            cache[page, SCALE_GROUP, :, slot] = 0
            cache[page, SCALE_GROUP, 0, slot] = exponents[row + offset]
    return cache


def gather_index_keys(
    cache: np.ndarray, kv_len: int, page_row: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """One request's first kv_len cached keys: k_fp8 (kv_len, INDEX_HEAD_DIM)
    and k_scale (kv_len,) f32, from the pages page_row lists."""
    page_size = cache.shape[-1]
    pages = np.asarray(page_row)[: -(-kv_len // page_size)]
    # (pages, groups, bytes, slots) -> (positions, groups * bytes)
    tokens = np.asarray(cache)[pages].transpose(0, 3, 1, 2)
    tokens = tokens.reshape(-1, CACHE_GROUPS * WORD_BYTES)[:kv_len]
    k_fp8 = tokens[:, :INDEX_HEAD_DIM].copy().view(FP8_DTYPE)
    k_scale = exponent_to_scale(tokens[:, SCALE_GROUP * WORD_BYTES])
    return k_fp8, k_scale


def indexer_row_lengths(
    cu_q_lens: np.ndarray, kv_lens: np.ndarray, num_tokens: int
) -> np.ndarray:
    """Positions each token row sees, (num_tokens,) int32; rows past
    cu_q_lens[-1] are padding and see none."""
    lengths = np.zeros(num_tokens, np.int32)
    for row, start, q_len in chunk_positions(cu_q_lens, kv_lens):
        lengths[row : row + q_len] = start + 1 + np.arange(q_len)
    return lengths


def score_request(
    q_fp8: np.ndarray,
    weights: np.ndarray,
    k_fp8: np.ndarray,
    k_scale: np.ndarray,
) -> np.ndarray:
    """Index scores of one request's rows: q_fp8 (n, H, D), weights (n, H),
    k_fp8 (S, D), k_scale (S,) -> scores (n, S) f32, every key scored."""
    keys = k_fp8.astype(np.float32)
    scores = np.zeros((q_fp8.shape[0], keys.shape[0]), np.float32)
    for first in range(0, q_fp8.shape[0], REFERENCE_ROWS):
        rows = slice(first, first + REFERENCE_ROWS)
        logits = np.einsum("thd,sd->ths", q_fp8[rows].astype(np.float32), keys)
        scores[rows] = np.einsum(
            "ths,th->ts", np.maximum(logits, 0.0), weights[rows]
        )
    return scores * k_scale[None, :]


def indexer_scores(
    q_fp8: np.ndarray,
    weights: np.ndarray,
    cache: np.ndarray,
    cu_q_lens: np.ndarray,
    kv_lens: np.ndarray,
    block_table: np.ndarray,
    num_columns: int,
) -> np.ndarray:
    """Index scores of every token row against its request's cached keys,
    (T, num_columns) f32: each row's causal prefix scored, -inf past it and
    in padding rows."""
    num_tokens = q_fp8.shape[0]
    q_fp8 = np.asarray(q_fp8)
    weights = np.asarray(weights, np.float32)
    scores = np.full((num_tokens, num_columns), -np.inf, np.float32)
    lengths = indexer_row_lengths(cu_q_lens, kv_lens, num_tokens)
    for r, (row, start, q_len) in enumerate(
        chunk_positions(cu_q_lens, kv_lens)
    ):
        if q_len == 0:
            continue
        kv_len = start + q_len
        k_fp8, k_scale = gather_index_keys(
            cache, kv_len, np.asarray(block_table)[r]
        )
        rows = slice(row, row + q_len)
        request_scores = score_request(
            q_fp8[rows], weights[rows], k_fp8, k_scale
        )
        visible = np.arange(kv_len)[None, :] < lengths[rows, None]
        scores[rows, :kv_len] = np.where(visible, request_scores, -np.inf)
    return scores


def indexer_topk(
    scores: np.ndarray, row_lengths: np.ndarray, topk: int = INDEX_TOPK
) -> np.ndarray:
    """(T, topk) int32 indices of each row's min(topk, row length) highest
    scores among its first row-length columns, by descending score with ties
    to the lower index, then -1."""
    scores = np.asarray(scores, np.float32)
    num_tokens, num_columns = scores.shape
    columns = np.arange(num_columns)[None, :]
    masked = np.where(columns < row_lengths[:, None], scores, -np.inf)
    # A stable sort of the negated scores orders ties by index.
    order = np.argsort(-masked, axis=1, kind="stable")[:, :topk]
    indices = np.full((num_tokens, topk), -1, np.int32)
    width = order.shape[1]
    kept = np.arange(width)[None, :] < np.minimum(row_lengths, topk)[:, None]
    indices[:, :width] = np.where(kept, order, -1)
    return indices


# Note (david): the DSA cache keeps no padding lanes, its nope and rope apart.
DSA_ROPE_START = LATENT_DIM
# Tokens a 128-word rope row of the DSA cache holds.
DSA_ROPE_TOKENS_PER_ROW = 8
# An index past every request, which the kernel must not look up.
FAR_POSITION = 1 << 30


@dataclasses.dataclass(frozen=True)
class DsaParam:
    """A ragged batch for DSA sparse MLA: request r has q_lens[r] query tokens
    after prefix_lens[r] cached ones; each token selects up to top_k of the
    positions it sees, in random order."""

    q_lens: tuple[int, ...]
    prefix_lens: tuple[int, ...]
    h_q: int = 128
    page_size: int = 64
    top_k: int = 2048
    padded_tokens: int = 0
    seed: int = 0
    # A few selected slots hold -1 or positions past their token instead.
    has_dropped_slots: bool = False
    # Slots after the first min(top_k, p + 1) name seen positions, to ignore.
    has_stale_slots: bool = False


@dataclasses.dataclass(frozen=True)
class DsaCase:
    """A DSA batch as host arrays, T tokens packed token-major."""

    q_nope: np.ndarray  # (T, h_q, LATENT_DIM) bf16
    q_pe: np.ndarray  # (T, h_q, ROPE_DIM) bf16
    # (num_pages, page_size, LATENT_DIM + ROPE_DIM) fp8, the logical cache
    # after the batch's tokens are written; NaN past each request's kv_len.
    kv_cache: np.ndarray
    new_kv: np.ndarray  # (T, LATENT_DIM + ROPE_DIM) fp8, each token's latent
    cu_q_lens: np.ndarray  # (b + 1,) i32
    kv_lens: np.ndarray  # (b,) i32
    block_table: np.ndarray  # (b, pages_per_seq) i32
    topk_indices: np.ndarray  # (T, top_k) i32
    kv_scale: np.float32


def prefix_lens(
    q_lens: tuple[int, ...], kv_lens: tuple[int, ...]
) -> tuple[int, ...]:
    """Each request's cached tokens before its q_lens new ones."""
    return tuple(kv_len - q_len for q_len, kv_len in zip(q_lens, kv_lens))


def grid_params(
    top_ks: tuple[int, ...] = TOP_KS, **fields: object
) -> list[DsaParam]:
    """A DsaParam of every LENGTH_CELLS batch at every top_k of top_ks,
    PADDED_TOKENS padding rows after it."""
    return [
        DsaParam(
            q_lens=q_lens,
            prefix_lens=prefix_lens(q_lens, kv_lens),
            top_k=top_k,
            padded_tokens=PADDED_TOKENS,
            seed=seed,
            **fields,
        )
        for seed, (q_lens, kv_lens) in enumerate(LENGTH_CELLS)
        for top_k in top_ks
    ]


def param_id(param: DsaParam) -> str:
    return "-".join([
        "q" + "_".join(map(str, param.q_lens)),
        "p" + "_".join(map(str, param.prefix_lens)),
        f"h{param.h_q}",
        f"k{param.top_k}",
    ])


def make_dsa_case(param: DsaParam) -> DsaCase:
    """A DSA batch of mla/reference.py's prefill draws quantized to fp8, with
    each token's top-k selection; padding tokens select far positions."""
    assert len(param.q_lens) == len(param.prefix_lens), param
    rng = np.random.default_rng(param.seed)
    q_lens = np.array(param.q_lens, np.int32)
    kv_lens = np.array(param.prefix_lens, np.int32) + q_lens
    cu_q_lens = np.zeros(len(q_lens) + 1, np.int32)
    cu_q_lens[1:] = np.cumsum(q_lens)
    chunk_tokens = int(cu_q_lens[-1])
    num_tokens = chunk_tokens + param.padded_tokens
    q = np.full((num_tokens, param.h_q, QK_DIM), np.nan, jnp.bfloat16)
    q[:chunk_tokens] = clamped_randn(
        rng, (chunk_tokens, param.h_q, QK_DIM), 1.0
    )
    kv_cache, block_table = paged_cache(rng, kv_lens, kv_lens, param.page_size)
    owned_pages = [
        block_table[i, : cdiv(kv_len, param.page_size)]
        for i, kv_len in enumerate(kv_lens.tolist())
    ]
    amax = max(
        float(
            np.nanmax(np.abs(kv_cache[pages].astype(np.float32)), initial=0.0)
        )
        for pages in owned_pages
    )
    kv_scale = np.float32(amax / FP8_MAX)
    latent = np.full((*kv_cache.shape[:2], QK_DIM), np.nan, FP8_CACHE_DTYPE)
    for pages in owned_pages:
        latent[pages] = (
            kv_cache[pages][..., :QK_DIM].astype(np.float32) / kv_scale
        ).astype(FP8_CACHE_DTYPE)
    topk_indices = rng.integers(
        FAR_POSITION,
        2 * FAR_POSITION,
        (num_tokens, param.top_k),
        dtype=np.int32,
    )
    new_kv = np.zeros((num_tokens, QK_DIM), FP8_CACHE_DTYPE)
    for r, (start, end) in enumerate(zip(cu_q_lens[:-1], cu_q_lens[1:])):
        for token in range(start, end):
            position = kv_lens[r] - end + token
            new_kv[token] = latent[
                block_table[r, position // param.page_size],
                position % param.page_size,
            ]
            topk_indices[token] = select_positions(
                rng, position, int(kv_lens[r]), param
            )
    return DsaCase(
        q_nope=q[..., :LATENT_DIM],
        q_pe=q[..., LATENT_DIM:],
        kv_cache=latent,
        new_kv=new_kv,
        cu_q_lens=cu_q_lens,
        kv_lens=kv_lens,
        block_table=block_table,
        topk_indices=topk_indices,
        kv_scale=kv_scale,
    )


def select_positions(
    rng: np.random.Generator, position: int, kv_len: int, param: DsaParam
) -> np.ndarray:
    """(top_k,) i32: a token's selection among [0, position] in its first
    min(top_k, position + 1) slots, then -1 or stale positions."""
    num_seen = position + 1
    if num_seen <= param.top_k:
        chosen = rng.permutation(num_seen)
    else:
        chosen = rng.choice(num_seen, param.top_k, replace=False)
    num_slots = len(chosen)
    slots = np.full(param.top_k, -1, np.int32)
    slots[:num_slots] = chosen
    # A slot past every request, one past its own cache and one past the
    # token.
    strays = [FAR_POSITION, kv_len + 5]
    if position + 1 < kv_len:
        strays.append(position + 1)
    if param.has_dropped_slots:
        drops = [*strays, -1]
        dropped = rng.choice(num_slots, min(len(drops), num_slots), False)
        slots[dropped] = drops[: len(dropped)]
    slots[:num_slots] = rng.permutation(slots[:num_slots])
    if param.has_stale_slots:
        slots[num_slots:] = rng.integers(0, num_seen, param.top_k - num_slots)
    return slots


def dsa_split_cache(kv_cache: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """A logical (num_pages, page_size, LATENT_DIM + ROPE_DIM) fp8 cache as
    the split int32 caches dsa_cache_shapes describes."""
    num_pages, page_size, _ = kv_cache.shape
    nope = band_words(kv_cache[..., :DSA_ROPE_START].reshape(-1, LATENT_DIM))
    rope = band_words(kv_cache[..., DSA_ROPE_START:].reshape(-1, ROPE_DIM))
    return (
        nope.reshape(num_pages, page_size, -1),
        rope.reshape(num_pages, page_size // DSA_ROPE_TOKENS_PER_ROW, -1),
    )


def band_words(values: np.ndarray) -> np.ndarray:
    """(n, 4 m) fp8 rows as (n, m) int32 words, byte b of word w holding dim
    m b + w."""
    num_rows, num_dims = values.shape
    as_bytes = values.view(np.uint8).reshape(num_rows, 4, num_dims // 4)
    return np.ascontiguousarray(as_bytes.transpose(0, 2, 1)).view(np.int32)[
        ..., 0
    ]


def sparse_mla_reference(
    case: DsaCase, *, sm_scale: float = SM_SCALE
) -> tuple[np.ndarray, np.ndarray]:
    """attend_request with each token's selection as its mask: the token at
    position p attends the distinct positions in [0, p] its first
    min(top_k, p + 1) indices name. A padding token, or one that selects
    nothing, gets out 0 and lse +inf.

    Returns out (T, h_q, LATENT_DIM) f32 and lse (h_q, T) f32 natural log.
    """
    num_tokens, h_q, _ = case.q_nope.shape
    page_size = case.kv_cache.shape[1]
    q = np.concatenate([case.q_nope, case.q_pe], axis=-1).astype(np.float32)
    out = np.zeros((num_tokens, h_q, LATENT_DIM), np.float32)
    lse = np.full((h_q, num_tokens), np.inf, np.float32)
    for r, (start, end) in enumerate(
        zip(case.cu_q_lens[:-1].tolist(), case.cu_q_lens[1:].tolist())
    ):
        for token in range(start, end):
            position = case.kv_lens[r] - end + token
            index = case.topk_indices[token, : position + 1]
            selected = np.unique(index[(index >= 0) & (index <= position)])
            if len(selected) == 0:
                continue
            pages = case.block_table[r, selected // page_size]
            kv = case.kv_cache[pages, selected % page_size].astype(np.float32)
            kv *= case.kv_scale
            scores = (q[token] @ kv.T) * np.float32(sm_scale)
            peak = scores.max(axis=-1, keepdims=True)
            row_lse = peak + np.log(
                np.exp(scores - peak).sum(axis=-1, keepdims=True)
            )
            out[token] = np.exp(scores - row_lse) @ kv[:, :LATENT_DIM]
            lse[:, token] = row_lse[:, 0]
    return out, lse


# The prefill grid's and the decode grid's score scales.
PREFILL_GRID_SM_SCALE = 0.5
DECODE_GRID_SM_SCALE = QK_DIM**-0.55
# The prefill grid's q and keys are randn * PREFILL_DRAW_SCALE, each tensor
# shifted by a uniform draw in [-PREFILL_SHIFT_RANGE / 2,
# PREFILL_SHIFT_RANGE / 2), then clamped to +-PREFILL_CLAMP.
PREFILL_DRAW_SCALE = 0.1
PREFILL_SHIFT_RANGE = 0.1
PREFILL_CLAMP = 10.0
# The decode grid's keys are randn * DECODE_KEY_SCALE and its q randn *
# DECODE_QUERY_SCALE, both clamped to +-1.
DECODE_KEY_SCALE = 0.1
DECODE_QUERY_SCALE = 1.0
PREFILL_GRID_PAGE_SIZE = 64
# A prefill query whose standard normal draw is under this bound has every
# index invalid.
ALL_INVALID_NORMAL_BOUND = -2.0
# A prefill query's topk length is drawn from [0, max(topk + 1, this)).
MIN_TOPK_LENGTH_DRAWS = 64
# The amplified keys: K_AMPLIFIER_PORTION of them, drawn with replacement,
# each scaled by a uniform factor in [1, K_AMPLIFIER_RATIO).
K_AMPLIFIER_PORTION = 0.02
K_AMPLIFIER_RATIO = 2.0**8
UNUSED_SLOT = -1


@dataclasses.dataclass(frozen=True)
class PrefillGridParam:
    """s_q queries, each attending its topk indices among s_kv keys; seed is
    the case's index in the grid."""

    s_q: int
    s_kv: int
    topk: int
    h_q: int
    seed: int
    is_all_indices_invalid: bool = False
    has_topk_length: bool = False
    is_amplified: bool = False
    has_reference: bool = True


@dataclasses.dataclass(frozen=True)
class DecodeGridParam:
    """b requests of s_q queries, each attending topk indices of its main
    cache and, with extra_topk, extra_topk of its extra cache in one softmax.
    The block sizes are each cache's layout; seed is the case's index in the
    grid."""

    b: int
    h_q: int
    s_q: int
    s_k: int
    is_varlen: bool
    topk: int
    seed: int
    is_all_indices_invalid: bool = False
    has_zero_seqlen_k: bool = False
    has_topk_length: bool = False
    extra_s_k: int | None = None
    extra_topk: int | None = None
    block_size: int = 64
    extra_block_size: int | None = None
    has_extra_topk_length: bool = False


class CacheDraw(NamedTuple):
    """One cache of a decode grid case: request i's seqlens[i] key rows, and
    each query's indices into them, valid first, then UNUSED_SLOT."""

    seqlens: np.ndarray  # (b,) int
    keys: list[np.ndarray]  # b arrays (seqlens[i], QK_DIM) f32
    indices: np.ndarray  # (b, s_q, topk) int32


def invalid_indices(s_kv: int) -> np.ndarray:
    """Indices that name no key of s_kv: negative ones and ones past it."""
    return np.array(
        [-(2**31), -123456, -1, s_kv, 114514, 1919810, 2147480000, 2**31 - 1],
        np.int32,
    )


def next_power_of_two(n: int) -> int:
    return 1 << (n - 1).bit_length()


def randperm_rows(
    rng: np.random.Generator,
    ranges: np.ndarray,
    size: int,
    paddings: np.ndarray,
) -> np.ndarray:
    """(len(ranges), size) int32: row i the distinct values of [0, ranges[i])
    in random order, as many as fit, then values drawn from paddings."""
    rows = np.empty((len(ranges), size), np.int32)
    for row, value_range in zip(rows, ranges.tolist()):
        chosen = rng.permutation(value_range)[:size]
        row[: len(chosen)] = chosen
        row[len(chosen) :] = rng.choice(paddings, size - len(chosen))
    return rows


def mask_past_lengths(indices: np.ndarray, lengths: np.ndarray) -> None:
    """Sets each row's slots from its length on to UNUSED_SLOT; lengths
    broadcast over indices' leading axes."""
    slot = np.arange(indices.shape[-1])
    indices[...] = np.where(slot >= lengths[..., None], UNUSED_SLOT, indices)


def shifted_randn(
    rng: np.random.Generator, draws: random.Random, shape: tuple[int, ...]
) -> np.ndarray:
    """randn * PREFILL_DRAW_SCALE plus one shift from Python's random,
    clamped to +-PREFILL_CLAMP."""
    shift = (draws.random() - 0.5) * PREFILL_SHIFT_RANGE
    values = rng.standard_normal(shape, dtype=np.float32)
    values *= np.float32(PREFILL_DRAW_SCALE)
    values += np.float32(shift)
    return np.clip(values, -PREFILL_CLAMP, PREFILL_CLAMP, out=values)


def paged_fp8_case(
    rng: np.random.Generator,
    q: np.ndarray,
    sequences: list[np.ndarray],
    sequence_of_request: np.ndarray,
    kv_lens: np.ndarray,
    topk_indices: np.ndarray,
    page_size: int,
    pages_per_seq: int,
) -> DsaCase:
    """A DsaCase whose requests read shared key sequences.

    q is (T, H, QK_DIM) f32; each sequence (n, QK_DIM) f32, NaN allowed.
    Request r holds sequence sequence_of_request[r] as its first kv_lens[r]
    positions, its tokens the last of them: one token each, the last request
    taking the rest. Each sequence owns pages_per_seq pages of a random
    permutation, NaN past its rows; the keys round to fp8 under one kv_scale
    from their max abs.
    """
    num_sequences = len(sequences)
    num_pages = num_sequences * pages_per_seq
    owned_pages = (
        rng.permutation(num_pages)
        .astype(np.int32)
        .reshape(num_sequences, pages_per_seq)
    )
    amax = max(
        float(np.nanmax(np.abs(keys), initial=0.0)) for keys in sequences
    )
    kv_scale = np.float32(max(amax, AMAX_FLOOR) / FP8_MAX)
    kv_cache = np.full((num_pages, page_size, QK_DIM), np.nan, FP8_CACHE_DTYPE)
    for pages, keys in zip(owned_pages, sequences):
        rows = np.full((pages_per_seq * page_size, QK_DIM), np.nan, np.float32)
        rows[: len(keys)] = keys / kv_scale
        kv_cache[pages] = rows.astype(FP8_CACHE_DTYPE).reshape(
            pages_per_seq, page_size, QK_DIM
        )
    num_tokens, num_requests = q.shape[0], len(kv_lens)
    q_lens = np.ones(num_requests, np.int32)
    q_lens[-1] = num_tokens - (num_requests - 1)
    cu_q_lens = np.zeros(num_requests + 1, np.int32)
    cu_q_lens[1:] = np.cumsum(q_lens)
    q = q.astype(jnp.bfloat16)
    return DsaCase(
        q_nope=q[..., :LATENT_DIM],
        q_pe=q[..., LATENT_DIM:],
        kv_cache=kv_cache,
        new_kv=np.zeros((num_tokens, QK_DIM), FP8_CACHE_DTYPE),
        cu_q_lens=cu_q_lens,
        kv_lens=kv_lens.astype(np.int32),
        block_table=owned_pages[sequence_of_request],
        topk_indices=topk_indices,
        kv_scale=kv_scale,
    )


def make_prefill_grid_case(param: PrefillGridParam) -> DsaCase:
    """A prefill grid case as one request.

    The s_kv keys are the cached prefix and the s_q queries the request's
    last positions, so every query sees every key. A request of at least
    MIN_MASKED_DENSE_Q_LEN queries holds at least topk + 1 positions, the
    selection then deciding what each query sees: rows between the keys and
    the queries fill it. The rows past the keys, which no index names, are
    drawn as the keys are. Each query's indices are distinct keys in random
    order, as many as fit, then invalid_indices; the invalid index s_kv
    would name the row past the keys, so it becomes kv_len, past the
    request. A query's topk length turns its slots from there on to
    UNUSED_SLOT.
    """
    draws = random.Random(param.seed)
    rng = np.random.default_rng(param.seed)
    kv_len = param.s_kv + param.s_q
    if param.s_q >= MIN_MASKED_DENSE_Q_LEN:
        kv_len = max(kv_len, param.topk + 1)
    q = shifted_randn(rng, draws, (param.s_q, param.h_q, QK_DIM))
    keys = shifted_randn(rng, draws, (kv_len, QK_DIM))
    sentinels = invalid_indices(param.s_kv)
    indices = randperm_rows(
        rng, np.full(param.s_q, param.s_kv), param.topk, sentinels
    )
    if param.is_all_indices_invalid:
        is_invalid_row = (
            rng.standard_normal(param.s_q) < ALL_INVALID_NORMAL_BOUND
        )
        indices[is_invalid_row] = draws.choice(sentinels.tolist())
    if param.has_topk_length:
        length_draws = max(param.topk + 1, MIN_TOPK_LENGTH_DRAWS)
        lengths = np.minimum(
            rng.integers(0, length_draws, param.s_q), param.topk
        )
        mask_past_lengths(indices, lengths)
    if param.is_amplified:
        amplified = rng.integers(
            0, param.s_kv, int(param.s_kv * K_AMPLIFIER_PORTION)
        )
        factors = rng.random(len(amplified)) * (K_AMPLIFIER_RATIO - 1) + 1
        keys[amplified] *= factors[:, None].astype(np.float32)
    indices[indices == param.s_kv] = kv_len
    return paged_fp8_case(
        rng,
        q,
        [keys],
        np.zeros(1, np.int32),
        np.array([kv_len]),
        indices,
        PREFILL_GRID_PAGE_SIZE,
        cdiv(kv_len, PREFILL_GRID_PAGE_SIZE),
    )


def draw_cache(
    rng: np.random.Generator,
    draws: random.Random,
    param: DecodeGridParam,
    s_k: int,
    topk: int,
    has_topk_length: bool,
) -> CacheDraw:
    """One cache of a decode grid case: lengths s_k, or with is_varlen
    max(normalvariate(s_k, s_k / 2), s_q) from Python's random;
    has_zero_seqlen_k empties each request whose normal draw is positive.
    Each query takes distinct positions of its request in random order, or
    none with is_all_indices_invalid; a request's topk length turns its
    queries' slots from there on to UNUSED_SLOT."""
    seqlens = np.full(param.b, s_k)
    if param.is_varlen:
        seqlens = np.array([
            int(max(draws.normalvariate(s_k, s_k / 2), param.s_q))
            for _ in range(param.b)
        ])
    if param.has_zero_seqlen_k:
        seqlens[rng.standard_normal(param.b) > 0] = 0
    keys = [
        clamped_randn(rng, (seqlen, QK_DIM), DECODE_KEY_SCALE)
        for seqlen in seqlens.tolist()
    ]
    if param.is_all_indices_invalid:
        indices = np.full((param.b, param.s_q, topk), UNUSED_SLOT, np.int32)
    else:
        indices = randperm_rows(
            rng,
            seqlens.repeat(param.s_q),
            topk,
            np.array([UNUSED_SLOT], np.int32),
        ).reshape((param.b, param.s_q, topk))
    if has_topk_length:
        mask_past_lengths(indices, rng.integers(0, topk + 1, param.b)[:, None])
    return CacheDraw(seqlens, keys, indices)


def make_decode_grid_case(param: DecodeGridParam) -> DsaCase:
    """A decode grid case on the DSA layout.

    Each query is a request of one token after its request's whole cache,
    which it sees whole: the main cache's tokens, then the extra cache's
    after them, in pages of the main cache's block size. Its topk +
    extra_topk slots hold its valid main and extra indices first, then
    UNUSED_SLOT. Rows no index of the request names are NaN; a request with
    both caches empty holds one NaN row, which its unused slots leave unread.
    """
    draws = random.Random(param.seed)
    rng = np.random.default_rng(param.seed)
    q = clamped_randn(
        rng, (param.b * param.s_q, param.h_q, QK_DIM), DECODE_QUERY_SCALE
    )
    caches = [
        draw_cache(
            rng, draws, param, param.s_k, param.topk, param.has_topk_length
        )
    ]
    if param.extra_topk is not None:
        caches.append(
            draw_cache(
                rng,
                draws,
                param,
                param.extra_s_k,
                param.extra_topk,
                param.has_extra_topk_length,
            )
        )
    top_k = sum(cache.indices.shape[-1] for cache in caches)
    indices = np.full((param.b, param.s_q, top_k), UNUSED_SLOT, np.int32)
    sequences = []
    for request in range(param.b):
        keys = np.concatenate([cache.keys[request] for cache in caches])
        if len(keys) == 0:
            keys = np.full((1, QK_DIM), np.nan, np.float32)
        offsets = np.cumsum([0] + [cache.seqlens[request] for cache in caches])
        for token in range(param.s_q):
            valid = np.concatenate([
                row[row >= 0] + offset
                for row, offset in zip(
                    (cache.indices[request, token] for cache in caches),
                    offsets,
                )
            ])
            indices[request, token, : len(valid)] = valid
        named = indices[request][indices[request] >= 0]
        is_named = np.zeros(len(keys), bool)
        is_named[named] = True
        keys[~is_named] = np.nan
        sequences.append(keys)
    kv_lens = np.array([len(keys) for keys in sequences]).repeat(param.s_q)
    page_size = param.block_size
    return paged_fp8_case(
        rng,
        q,
        sequences,
        np.arange(param.b).repeat(param.s_q),
        kv_lens,
        indices.reshape(param.b * param.s_q, top_k),
        page_size,
        next_power_of_two(cdiv(int(kv_lens.max()), page_size)),
    )
