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

"""Host reference of CSA2 attention (DeepSeek-V4.1 compressed sparse
attention), its seeded cases and their grid.

Token t of request r, at position p, attends per head h three kinds of keys,
each also its own value:

- record slot i of topk_indices[t] when i < min(top_k, record_lens[t]) and
  0 <= id < record_lens[t]: the record's fp8 dims times its f32 scale;
- the bf16 SWA rows of positions [lo, hi), by default
  [max(0, p - SWA_WINDOW + 1), p + 1), or swa_windows[t];
- the sink logit sink[h], in the softmax denominator only.

The softmax runs on sm_scale * q . k in f32, and the last ROPE_DIM dims of the
output rotate back by the token's position:
(re, im) -> (re c + im s, im c - re s), with c, s cos_sin[p]'s two halves.
Rows past cu_q_lens[-1] are padding and get 0.

A record packs its HEAD_DIM fp8 dims into RECORD_WORDS int32 words, byte b of
word w holding dim RECORD_WORDS * b + w, under the scale
max(max |x|, AMAX_FLOOR) times the f32 reciprocal of FP8_MAX.

A case poisons everything the attention must not read: NaN words and scales in
the records no request owns, NaN SWA rows outside the positions a request's
windows cover, INVALID_PAGE in every block-table entry the attention does not
need, NaN q in padding rows, and dropped and stale selection slots. Its block
tables have the widths that serve a 1M-token context.

The cells are the DSA tests' LENGTH_CELLS, the dense MLA test's batch shapes
and CSA2's edge cells. A prefill grid and a decode grid add the cases
make_prefill_grid_case and make_decode_grid_case lay out, their slot counts
clamped into csa2_attention's contract.
"""

import dataclasses
import itertools
import random
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from flywheel_tpu.sparse_attention.csa2.gather import (
    MAX_SHARED_REQUESTS,
    MIN_SHARED_READS,
)
from flywheel_tpu.sparse_attention.csa2.kernels.schedule import RECORD_SLOTS
from flywheel_tpu.sparse_attention.csa2.routing import (
    MIN_MASKED_DENSE_CALL_TOKENS,
)
from flywheel_tpu.sparse_attention.dsa.indexer import FP8_DTYPE, WORD_BYTES
from tests.softmax_attention.mla.reference import (
    INVALID_PAGE,
    MlaParam,
    cdiv,
    clamped_randn,
    draw_kv_lens,
)
from tests.sparse_attention.dsa_reference import (
    AMAX_FLOOR,
    FAR_POSITION,
    FP8_MAX,
    LENGTH_CELLS,
    PADDED_TOKENS,
    band_words,
    chunk_positions,
    select_positions,
)

HEAD_DIM = 512
ROPE_DIM = 64
ROPE_START = HEAD_DIM - ROPE_DIM
RECORD_WORDS = HEAD_DIM // WORD_BYTES
SWA_WINDOW = 128
SM_SCALE = HEAD_DIM**-0.5
MAX_TOP_K = 512
TOP_KS = (MAX_TOP_K, 384, 256, 128)
COMPRESS_RATIOS = (1, 2)
# A block window covers SWA_WINDOW positions before a request's first token
# and at most this many tokens of its own.
MAX_BLOCK_QUERIES = 64
MAX_WINDOW = SWA_WINDOW + MAX_BLOCK_QUERIES
# Every byte NaN in float8_e4m3fn.
FP8_NAN_WORD = 0x7F7F7F7F
# Note (david): q and SWA rows are clamped_randn draws at the dense MLA tests'
# scales; a record is one at KEY_SCALE times a log-uniform magnitude, so that a
# wrong scale shows. The sinks span heads where they vanish next to the keys'
# sum and heads where they dominate it.
QUERY_SCALE = 1.0
KEY_SCALE = 0.1
RECORD_MAGNITUDES = (0.5, 2.0)
SINK_RANGE = (-2.0, 10.0)
# Block table widths that serve a 1M-token context.
RECORD_TABLE_COLUMNS = 4096
SWA_TABLE_COLUMNS = 16384
# Pool pages no block table names, so that no pool is empty.
SPARE_PAGES = 1
# Base geometry, from which the edge cells change one axis at a time.
BASE_HEADS = 64
BASE_PAGE_RECORDS = 128
BASE_SWA_PAGE_SIZE = 64
# Kinds of planted extreme logits, in nats against the token's other keys
# and its head's sink. RECORD_PEAK: one selected record PEAK_MARGIN above
# them all. SWA_PEAK: the token's own SWA row likewise. PAIR_PEAK: two keys
# PEAK_MARGIN above the rest, the own SWA row PAIR_GAP below the other (a
# selected record, or without a selection the window's first SWA row).
# SINK_PEAK: the own SWA row PAIR_GAP above a sink at SINK_FAR_ABOVE.
# LOW_KEYS: every key the token sees moved by LOW_LOGIT, its head's sink at
# SINK_FAR_BELOW.
RECORD_PEAK = "record_peak"
SWA_PEAK = "swa_peak"
PAIR_PEAK = "pair_peak"
SINK_PEAK = "sink_peak"
LOW_KEYS = "low_keys"
PEAK_MARGIN = 100.0
MIN_PEAK_MARGIN = 90.0
PAIR_GAP = 1.0
LOW_LOGIT = -150.0
# The highest a LOW_KEYS token's logit may stay, past f32 exp's underflow.
LOW_LOGIT_CEILING = -120.0
SINK_FAR_ABOVE = 150.0
SINK_FAR_BELOW = -300.0
# The logit a planted peak key has for every other (token, head) that sees
# it, low enough that it weighs next to nothing there.
VIEWER_LOGIT = -30.0
# Logit levels in log2 units: eight fractions of a unit, then two with an
# integer part. A level cell moves token row t's logits and sinks by its
# level on its LEVEL_GROUP_HEADS level heads, from t * LEVEL_GROUP_HEADS on.
LOG2_LEVELS = (*(i / 8 for i in range(8)), 3.3, -5.6)
LEVEL_GROUP_HEADS = 2
# How far requantizing a record may leave a key's logit off its level, in
# log2 units; a request's shift is as large as its largest level needs.
LEVEL_SLACK = 0.1


class Plant(NamedTuple):
    """An extreme logit of kind at a token row's head."""

    token: int
    head: int
    kind: str


@dataclasses.dataclass(frozen=True)
class Csa2Param:
    """A ragged batch: request r has q_lens[r] tokens, the last at position
    kv_lens[r] - 1; compress_ratio 0 attends the SWA window alone, else each
    token sees its first (p + 1) // compress_ratio records."""

    q_lens: tuple[int, ...]
    kv_lens: tuple[int, ...]
    # Names a cell whose lengths are drawn, in place of listing them.
    name: str | None = None
    compress_ratio: int = 2
    # record_lens is (p + 1) // record_lens_ratio, compress_ratio when None,
    # and 0 for every record_lens_zero_stride-th token when that is set.
    record_lens_ratio: int | None = None
    record_lens_zero_stride: int | None = None
    top_k: int = MAX_TOP_K
    num_heads: int = BASE_HEADS
    page_records: int = BASE_PAGE_RECORDS
    swa_page_size: int = BASE_SWA_PAGE_SIZE
    # Per request, the first position its tokens may see (a replay floor).
    swa_floors: tuple[int, ...] | None = None
    # Every token of a request sees [first - SWA_WINDOW, first + q_len),
    # clipped at 0.
    is_block_window: bool = False
    # Each real token's window (lo, hi), in token order.
    token_windows: tuple[tuple[int, int], ...] | None = None
    padded_tokens: int = PADDED_TOKENS
    seed: int = 0
    # A few valid slots hold -1 or ids past record_lens instead.
    has_dropped_slots: bool = True
    # Slots past min(top_k, record_lens) name records the token sees.
    has_stale_slots: bool = True
    # (head, sink) pairs set after the draws, then extreme logits planted in
    # order.
    sink_overrides: tuple[tuple[int, float], ...] = ()
    plants: tuple[Plant, ...] = ()
    # Per token row, the level in log2 units its level heads' logits and
    # sinks move by; with is_swa_level_only the records keep their logits.
    levels: tuple[float, ...] = ()
    is_swa_level_only: bool = False


class RecordSelection(NamedTuple):
    """The record selection's fields as host arrays, in Csa2Selection's
    order; the block table by request row."""

    record_cache: np.ndarray  # (num_pages, page_records, RECORD_WORDS) i32
    record_scales: np.ndarray  # (num_pages * page_records,) f32
    block_table: np.ndarray  # (B, pages_per_seq) i32
    topk_indices: np.ndarray  # (T, top_k) i32
    record_lens: np.ndarray  # (T,) i32

    def operands(self) -> tuple[jax.Array, ...]:
        """The Csa2Selection fields as device arrays, the block table flat."""
        return tuple(
            jnp.asarray(value)
            for value in self._replace(block_table=self.block_table.ravel())
        )


@dataclasses.dataclass(frozen=True)
class Csa2Case:
    """A CSA2 batch as host arrays, T tokens packed token-major."""

    q: np.ndarray  # (T, H, HEAD_DIM) bf16
    swa_cache: np.ndarray  # (num_swa_pages, swa_page_size, HEAD_DIM) bf16
    swa_block_table: np.ndarray  # (B, swa_pages_per_seq) i32
    cu_q_lens: np.ndarray  # (B + 1,) i32
    kv_lens: np.ndarray  # (B,) i32
    sink: np.ndarray  # (H,) f32
    cos_sin: np.ndarray  # (max_position, ROPE_DIM) f32, [cos | sin]
    selection: RecordSelection | None
    swa_windows: np.ndarray | None  # (T, 2) i32, each token's [lo, hi)

    def operands(self) -> tuple[jax.Array, ...]:
        """The positional operands of csa2_attention as device arrays, the
        block table and cos_sin flat."""
        return tuple(
            jnp.asarray(value)
            for value in (
                self.q,
                self.swa_cache,
                self.swa_block_table.ravel(),
                self.cu_q_lens,
                self.kv_lens,
                self.sink,
                self.cos_sin.ravel(),
            )
        )

    def windows_operand(self) -> jax.Array | None:
        """swa_windows as csa2_attention takes it, flat, or None."""
        if self.swa_windows is None:
            return None
        return jnp.asarray(self.swa_windows.ravel())


def token_positions(cu_q_lens: np.ndarray, kv_lens: np.ndarray, num_tokens):
    """(num_tokens,) i32 position of each token row, -1 in padding rows."""
    positions = np.full(num_tokens, -1, np.int32)
    for row, first, q_len in chunk_positions(cu_q_lens, kv_lens):
        positions[row : row + q_len] = first + np.arange(q_len)
    return positions


def default_windows(positions: np.ndarray) -> np.ndarray:
    """(T, 2) i32 causal windows [max(0, p - SWA_WINDOW + 1), p + 1)."""
    return np.stack(
        [np.maximum(positions - SWA_WINDOW + 1, 0), positions + 1], axis=1
    ).astype(np.int32)


def swa_windows(param: Csa2Param, cu_q_lens, kv_lens, positions):
    """param's swa_windows (T, 2) i32, or None for the default ones; padding
    rows get [0, 0)."""
    kinds = (
        param.swa_floors,
        param.is_block_window or None,
        param.token_windows,
    )
    if all(kind is None for kind in kinds):
        return None
    assert sum(kind is not None for kind in kinds) == 1, param
    windows = np.zeros((len(positions), 2), np.int32)
    if param.token_windows is not None:
        windows[: len(param.token_windows)] = param.token_windows
        return windows
    for r, (row, first, q_len) in enumerate(
        chunk_positions(cu_q_lens, kv_lens)
    ):
        rows = slice(row, row + q_len)
        if param.is_block_window:
            assert q_len <= MAX_BLOCK_QUERIES, param
            windows[rows] = (max(first - SWA_WINDOW, 0), first + q_len)
        else:
            windows[rows] = default_windows(positions[rows])
            windows[rows, 0] = np.maximum(windows[rows, 0], param.swa_floors[r])
    return windows


def page_table(rng, held, page_size: int, width: int):
    """(block_table (B, width) i32, num_pages): the pages that cover each
    request's held intervals [lo, hi) map to distinct pages of a shuffled
    pool; every other entry is INVALID_PAGE."""
    pages = [
        sorted({
            page
            for lo, hi in intervals
            for page in range(lo // page_size, cdiv(hi, page_size))
        })
        for intervals in held
    ]
    assert all(p < width for request in pages for p in request), width
    pool = rng.permutation(sum(len(request) for request in pages))
    table = np.full((len(held), width), INVALID_PAGE, np.int32)
    taken = 0
    for r, request in enumerate(pages):
        table[r, request] = pool[taken : taken + len(request)]
        taken += len(request)
    return table, taken + SPARE_PAGES


def write_rows(cache, table, request, first, rows) -> None:
    """Writes rows at request's positions [first, first + len(rows)) of the
    paged cache through its block table."""
    positions = first + np.arange(len(rows))
    page_size = cache.shape[1]
    cache[table[request, positions // page_size], positions % page_size] = rows


def make_swa_cache(rng, swa_page_size: int, held):
    """The SWA cache and its block table: bf16 rows at each request's held
    positions, NaN everywhere else."""
    table, num_pages = page_table(rng, held, swa_page_size, SWA_TABLE_COLUMNS)
    cache = np.full((num_pages, swa_page_size, HEAD_DIM), np.nan, jnp.bfloat16)
    for r, intervals in enumerate(held):
        for lo, hi in intervals:
            rows = clamped_randn(rng, (hi - lo, HEAD_DIM), KEY_SCALE)
            write_rows(cache, table, r, lo, rows.astype(jnp.bfloat16))
    return cache, table


def draw_queries(rng, num_tokens: int, num_heads: int) -> np.ndarray:
    """(num_tokens, num_heads, HEAD_DIM) bf16 queries."""
    shape = (num_tokens, num_heads, HEAD_DIM)
    return clamped_randn(rng, shape, QUERY_SCALE).astype(jnp.bfloat16)


def draw_sinks(rng, num_heads: int) -> np.ndarray:
    """(num_heads,) f32 sink logits."""
    return rng.uniform(*SINK_RANGE, num_heads).astype(np.float32)


def quantize_records(latent: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """bf16 records (n, HEAD_DIM) as (fp8 (n, HEAD_DIM), scale (n,) f32),
    scale max(max |x|, AMAX_FLOOR) / FP8_MAX."""
    values = latent.astype(np.float32)
    amax = np.maximum(np.abs(values).max(axis=1), np.float32(AMAX_FLOOR))
    # Note (david): XLA divides by the constant FP8_MAX as a product with its
    # f32 reciprocal, which this keeps, so that the cache matches a jitted
    # quantizer bit for bit.
    scale = amax * np.float32(1.0 / FP8_MAX)
    return (values / scale[:, None]).astype(FP8_DTYPE), scale


def unpack_records(words: np.ndarray) -> np.ndarray:
    """Packed records (n, RECORD_WORDS) i32 as their fp8 dims (n, HEAD_DIM)
    f32, unscaled."""
    as_bytes = words.view(np.uint8).reshape(-1, RECORD_WORDS, WORD_BYTES)
    dims = np.ascontiguousarray(as_bytes.transpose(0, 2, 1))
    return dims.reshape(-1, HEAD_DIM).view(FP8_DTYPE).astype(np.float32)


def draw_records(rng: np.random.Generator, num_records: int) -> np.ndarray:
    """(num_records, HEAD_DIM) bf16 records, clamped_randn at KEY_SCALE times
    a log-uniform magnitude in RECORD_MAGNITUDES per record."""
    low, high = np.log(RECORD_MAGNITUDES)
    magnitude = np.exp(rng.uniform(low, high, (num_records, 1)))
    rows = clamped_randn(rng, (num_records, HEAD_DIM), KEY_SCALE * magnitude)
    return rows.astype(jnp.bfloat16)


def make_record_cache(rng, page_records: int, owned: np.ndarray, draw):
    """(record_cache, record_scales, block_table): request r's first
    owned[r] records, the bf16 rows draw(r, owned[r]), quantized and packed,
    NaN words and scales elsewhere."""
    held = [[(0, num_records)] for num_records in owned.tolist()]
    table, num_pages = page_table(rng, held, page_records, RECORD_TABLE_COLUMNS)
    shape = (num_pages, page_records)
    words = np.full((*shape, RECORD_WORDS), FP8_NAN_WORD, np.int32)
    scales = np.full(shape, np.nan, np.float32)
    for r, num_records in enumerate(owned.tolist()):
        fp8, scale = quantize_records(draw(r, num_records))
        write_rows(words, table, r, 0, band_words(fp8))
        write_rows(scales, table, r, 0, scale)
    return words, scales.reshape(-1), table


def select_records(rng, record_len: int, owned: int, param: Csa2Param):
    """(top_k,) i32: a token's selection of its record_len visible records
    out of its request's owned ones, with dropped and stale slots."""
    if record_len == 0:
        # Note (david): every slot names record 0, which the token does not
        # see.
        return np.zeros(param.top_k, np.int32)
    return select_positions(rng, record_len - 1, owned, param)


def make_record_lens(param: Csa2Param, positions: np.ndarray) -> np.ndarray:
    """(T,) i32 records each token sees, 0 in padding rows."""
    ratio = param.record_lens_ratio or param.compress_ratio
    assert ratio >= param.compress_ratio, param
    record_lens = np.where(positions >= 0, (positions + 1) // ratio, 0)
    if param.record_lens_zero_stride is not None:
        record_lens[:: param.record_lens_zero_stride] = 0
    return record_lens.astype(np.int32)


def make_selection(rng, param: Csa2Param, kv_lens, cu_q_lens, positions):
    """The case's RecordSelection; padding rows see no record and name far
    ones."""
    owned = kv_lens // param.compress_ratio
    record_cache, record_scales, block_table = make_record_cache(
        rng,
        param.page_records,
        owned,
        lambda _, num_records: draw_records(rng, num_records),
    )
    record_lens = make_record_lens(param, positions)
    topk_indices = np.full(
        (len(positions), param.top_k), FAR_POSITION, np.int32
    )
    for r, (row, _, q_len) in enumerate(chunk_positions(cu_q_lens, kv_lens)):
        for t in range(row, row + q_len):
            topk_indices[t] = select_records(
                rng, int(record_lens[t]), int(owned[r]), param
            )
    return RecordSelection(
        record_cache, record_scales, block_table, topk_indices, record_lens
    )


def make_csa2_case(param: Csa2Param) -> Csa2Case:
    """param's seeded batch with every unread value poisoned."""
    assert len(param.q_lens) == len(param.kv_lens), param
    rng = np.random.default_rng(param.seed)
    kv_lens = np.array(param.kv_lens, np.int32)
    cu_q_lens = np.zeros(len(kv_lens) + 1, np.int32)
    cu_q_lens[1:] = np.cumsum(param.q_lens)
    num_tokens = int(cu_q_lens[-1]) + param.padded_tokens
    positions = token_positions(cu_q_lens, kv_lens, num_tokens)
    windows = swa_windows(param, cu_q_lens, kv_lens, positions)
    q = np.full((num_tokens, param.num_heads, HEAD_DIM), np.nan, jnp.bfloat16)
    is_token = positions >= 0
    q[is_token] = draw_queries(rng, int(is_token.sum()), param.num_heads)
    held = held_positions(
        cu_q_lens, kv_lens, effective_windows(windows, positions)
    )
    swa_cache, swa_block_table = make_swa_cache(rng, param.swa_page_size, held)
    cos_sin = draw_cos_sin(rng, int(kv_lens.max()))
    selection, owned = None, None
    if param.compress_ratio > 0:
        selection = make_selection(rng, param, kv_lens, cu_q_lens, positions)
        owned = kv_lens // param.compress_ratio
    case = Csa2Case(
        q=q,
        swa_cache=swa_cache,
        swa_block_table=swa_block_table,
        cu_q_lens=cu_q_lens,
        kv_lens=kv_lens,
        sink=draw_sinks(rng, param.num_heads),
        cos_sin=cos_sin,
        selection=selection,
        swa_windows=windows,
    )
    plant_extremes(case, param)
    move_levels(case, param)
    check_guarantees(case, owned)
    return case


def draw_cos_sin(rng, num_positions: int) -> np.ndarray:
    """(num_positions, ROPE_DIM) f32 [cos | sin] of an angle a position and
    pair, at least one position."""
    angles = rng.uniform(-np.pi, np.pi, (max(num_positions, 1), ROPE_DIM // 2))
    return np.concatenate([np.cos(angles), np.sin(angles)], axis=1).astype(
        np.float32
    )


def effective_windows(windows, positions: np.ndarray) -> np.ndarray:
    """Each token's [lo, hi): windows, or the default ones when None."""
    if windows is None:
        return default_windows(positions)
    return windows


def held_positions(cu_q_lens, kv_lens, windows) -> list[list[tuple]]:
    """Per request, the disjoint intervals [lo, hi) of SWA positions that
    some token's window covers, in order; none for a request without tokens
    or with only empty windows."""
    held = []
    for row, _, q_len in chunk_positions(cu_q_lens, kv_lens):
        intervals = []
        for lo, hi in windows[row : row + q_len].tolist():
            if lo == hi:
                continue
            if intervals and lo <= intervals[-1][1]:
                intervals[-1] = (intervals[-1][0], max(intervals[-1][1], hi))
            else:
                intervals.append((lo, hi))
        held.append(intervals)
    return held


def valid_ids(selection: RecordSelection, token: int) -> np.ndarray:
    """The record ids of the token's valid slots, in slot order."""
    record_len = int(selection.record_lens[token])
    top_k = selection.topk_indices.shape[1]
    slots = selection.topk_indices[token, : min(top_k, record_len)]
    return slots[(slots >= 0) & (slots < record_len)]


def check_guarantees(case: Csa2Case, owned: np.ndarray | None) -> None:
    """Asserts the case keeps the caller's guarantees: windows inside
    [0, kv_len), at most MAX_WINDOW wide, bounds non-decreasing along a
    request; record_lens at most the owned[r] records a request holds;
    distinct valid ids."""
    windows = effective_windows(
        case.swa_windows,
        token_positions(case.cu_q_lens, case.kv_lens, case.q.shape[0]),
    )
    for r, (row, _, q_len) in enumerate(
        chunk_positions(case.cu_q_lens, case.kv_lens)
    ):
        lo, hi = windows[row : row + q_len].T
        assert (0 <= lo).all() and (lo <= hi).all(), r
        assert (hi <= case.kv_lens[r]).all() and (hi - lo <= MAX_WINDOW).all()
        assert (np.diff(lo) >= 0).all() and (np.diff(hi) >= 0).all(), r
        if case.selection is None:
            continue
        record_lens = case.selection.record_lens[row : row + q_len]
        assert (record_lens <= owned[r]).all(), r
        for t in range(row, row + q_len):
            ids = valid_ids(case.selection, t)
            assert len(np.unique(ids)) == len(ids), t


def record_keys(selection: RecordSelection, request: int, token: int):
    """The dequantized records (n, HEAD_DIM) f32 the token's valid slots
    name, one per slot, in slot order."""
    return stored_records(selection, request, valid_ids(selection, token))


def stored_records(selection: RecordSelection, request: int, ids):
    """The dequantized records (n, HEAD_DIM) f32 of the request's ids."""
    page_records = selection.record_cache.shape[1]
    pages = selection.block_table[request, ids // page_records]
    rows = ids % page_records
    scales = selection.record_scales[pages * page_records + rows]
    return unpack_records(selection.record_cache[pages, rows]) * scales[:, None]


def swa_keys(case: Csa2Case, request: int, lo: int, hi: int) -> np.ndarray:
    """The SWA rows (n, HEAD_DIM) f32 of request's positions [lo, hi)."""
    assert 0 <= lo and hi <= case.kv_lens[request], (request, lo, hi)
    positions = np.arange(lo, hi)
    page_size = case.swa_cache.shape[1]
    pages = case.swa_block_table[request, positions // page_size]
    return case.swa_cache[pages, positions % page_size].astype(np.float32)


def token_keys(case: Csa2Case, request: int, token: int, window) -> np.ndarray:
    """Every key (n, HEAD_DIM) f32 the token attends: its valid records in
    slot order, then the SWA rows of its window [lo, hi)."""
    lo, hi = (int(bound) for bound in window)
    keys = [swa_keys(case, request, lo, hi)]
    if case.selection is not None:
        keys.insert(0, record_keys(case.selection, request, token))
    return np.concatenate(keys)


def token_logits(case: Csa2Case, request: int, token: int, head: int, window):
    """The token's logits (n,) f32 at head over token_keys."""
    keys = token_keys(case, request, token, window)
    return (keys @ case.q[token, head].astype(np.float32)) * np.float32(
        SM_SCALE
    )


class TokenLayout(NamedTuple):
    """Each token row's position, window [lo, hi) and request."""

    positions: np.ndarray  # (T,) i32, -1 in padding rows
    windows: np.ndarray  # (T, 2) i32
    requests: np.ndarray  # (T,) i32


def token_layout(case: Csa2Case) -> TokenLayout:
    num_tokens = case.q.shape[0]
    positions = token_positions(case.cu_q_lens, case.kv_lens, num_tokens)
    rows = np.arange(num_tokens)
    return TokenLayout(
        positions,
        effective_windows(case.swa_windows, positions),
        np.searchsorted(case.cu_q_lens, rows, "right").astype(np.int32) - 1,
    )


def key_at_logit(direction, q_row, logit: float) -> np.ndarray:
    """The multiple of direction (HEAD_DIM,) f32 whose logit against q_row is
    logit."""
    return direction * np.float32(logit / (SM_SCALE * float(q_row @ direction)))


def viewer_queries(case, layout: TokenLayout, extreme: Plant, rows, records):
    """The q rows (n, HEAD_DIM) f32 of every other (token, head) of the
    plant's request that attends one of the SWA positions rows or the record
    ids records."""
    request = layout.requests[extreme.token]
    viewers = []
    for t in np.flatnonzero(layout.requests == request):
        lo, hi = layout.windows[t]
        sees = any(lo <= position < hi for position in rows)
        if len(records):
            ids = valid_ids(case.selection, t)
            sees |= bool(np.isin(ids, records).any())
        if sees:
            heads = np.arange(case.q.shape[1])
            if t == extreme.token:
                heads = heads[heads != extreme.head]
            viewers.append(case.q[t, heads].astype(np.float32))
    return np.concatenate(viewers)


def peak_direction(q_row: np.ndarray, viewers: np.ndarray) -> np.ndarray:
    """q_row without its part in the span of the viewers' q rows, so that a
    key along it scores 0 for every viewer."""
    q64 = q_row.astype(np.float64)
    coef, *_ = np.linalg.lstsq(viewers.T.astype(np.float64), q64, rcond=None)
    return (q64 - viewers.T @ coef).astype(np.float32)


def peak_key(q_row: np.ndarray, viewers: np.ndarray, peak: float):
    """The least-norm key (HEAD_DIM,) f32 whose logit is peak against q_row
    and VIEWER_LOGIT against every viewer's q row."""
    rows = np.concatenate([q_row[None], viewers]).astype(np.float64)
    logits = np.full(len(rows), VIEWER_LOGIT)
    logits[0] = peak
    key, *_ = np.linalg.lstsq(rows, logits / SM_SCALE, rcond=None)
    return key.astype(np.float32)


def write_record(selection, request: int, record_id: int, key) -> None:
    """Quantizes key (HEAD_DIM,) f32 into the request's record record_id."""
    fp8, scale = quantize_records(key[None].astype(jnp.bfloat16))
    page_records = selection.record_cache.shape[1]
    page = selection.block_table[request, record_id // page_records]
    selection.record_cache[page, record_id % page_records] = band_words(fp8)[0]
    selection.record_scales[page * page_records + record_id % page_records] = (
        scale[0]
    )


def write_swa_row(case: Csa2Case, request: int, position: int, key) -> None:
    """Writes key (HEAD_DIM,) f32 as the request's bf16 SWA row at position."""
    write_rows(
        case.swa_cache,
        case.swa_block_table,
        request,
        position,
        key[None].astype(jnp.bfloat16),
    )


def add_to_keys(case: Csa2Case, request: int, positions, ids, shift) -> None:
    """Adds shift (HEAD_DIM,) f32 to the request's SWA rows at positions and
    to its records ids, requantizing them."""
    for position in positions:
        row = swa_keys(case, request, position, position + 1)[0]
        write_swa_row(case, request, position, row + shift)
    if len(ids) == 0:
        return
    for record_id, key in zip(
        ids, stored_records(case.selection, request, ids)
    ):
        write_record(case.selection, request, int(record_id), key + shift)


def shift_keys(case: Csa2Case, request: int, token: int, window, shift):
    """Adds shift (HEAD_DIM,) f32 to every key the token attends."""
    lo, hi = (int(bound) for bound in window)
    ids = [] if case.selection is None else valid_ids(case.selection, token)
    add_to_keys(case, request, range(lo, hi), ids, shift)


def plant_slots(case: Csa2Case, extreme: Plant, window, position):
    """(SWA positions, record ids) the plant writes: every key the token sees
    for LOW_KEYS; for a pair, the stronger key first, a record if any."""
    if extreme.kind == LOW_KEYS:
        records = []
        if case.selection is not None:
            records = valid_ids(case.selection, extreme.token).tolist()
        return list(range(int(window[0]), int(window[1]))), records
    if extreme.kind in (SWA_PEAK, SINK_PEAK):
        return [position], []
    assert extreme.kind in (RECORD_PEAK, PAIR_PEAK), extreme
    if case.selection is None:
        assert extreme.kind == PAIR_PEAK, extreme
        return [int(window[0]), position], []
    record = int(valid_ids(case.selection, extreme.token)[0])
    return ([position] if extreme.kind == PAIR_PEAK else []), [record]


def plant(case: Csa2Case, extreme: Plant, layout: TokenLayout) -> None:
    """Plants one extreme logit (see the kinds). Every other (token, head)
    that sees a planted key scores it at VIEWER_LOGIT, so it weighs next to
    nothing there; the shift of LOW_KEYS leaves their logits unchanged, so
    they see it as one common large part of their keys. Either way no other
    row mixes several large keys at comparable weights."""
    token, head = extreme.token, extreme.head
    request, window = layout.requests[token], layout.windows[token]
    q_row = case.q[token, head].astype(np.float32)
    rows, records = plant_slots(case, extreme, window, layout.positions[token])
    viewers = viewer_queries(case, layout, extreme, rows, records)

    def top() -> float:
        logits = token_logits(case, request, token, head, window)
        return max(float(case.sink[head]), float(logits.max()))

    if extreme.kind == LOW_KEYS:
        direction = peak_direction(q_row, viewers)
        shift = key_at_logit(direction, q_row, LOW_LOGIT)
        shift_keys(case, request, token, window, shift)
        return
    if extreme.kind == SINK_PEAK:
        peak = float(case.sink[head]) + PAIR_GAP
    else:
        peak = top() + PEAK_MARGIN
    key = peak_key(q_row, viewers, peak)
    if records:
        write_record(case.selection, request, records[0], key)
    else:
        write_swa_row(case, request, rows[0], key)
    if extreme.kind == PAIR_PEAK:
        pair = key_at_logit(key, q_row, top() - PAIR_GAP)
        write_swa_row(case, request, rows[-1], pair)


def check_plant(case: Csa2Case, extreme: Plant, request: int, window):
    """Asserts the planted logits keep their margins after every plant."""
    logits = token_logits(case, request, extreme.token, extreme.head, window)
    first, second, third = np.sort(logits)[::-1][:3]
    sink = float(case.sink[extreme.head])
    if extreme.kind in (RECORD_PEAK, SWA_PEAK):
        assert first - max(second, sink) >= MIN_PEAK_MARGIN, extreme
    elif extreme.kind == PAIR_PEAK:
        assert second - max(third, sink) >= MIN_PEAK_MARGIN, extreme
        assert first - second <= 2 * PAIR_GAP, extreme
    elif extreme.kind == SINK_PEAK:
        assert 0 < first - sink <= 2 * PAIR_GAP, extreme
        assert second <= sink - MIN_PEAK_MARGIN, extreme
    else:
        assert first <= LOW_LOGIT_CEILING, extreme
        assert sink <= first - MIN_PEAK_MARGIN, extreme


def plant_extremes(case: Csa2Case, param: Csa2Param) -> None:
    """Sets param's sink overrides, plants its extreme logits in order with
    the LOW_KEYS ones last, so that no later plant writes a key a LOW_KEYS
    token sees, then checks every plant's margins."""
    for head, sink in param.sink_overrides:
        case.sink[head] = sink
    layout = token_layout(case)
    for extreme in sorted(param.plants, key=lambda p: p.kind == LOW_KEYS):
        assert layout.positions[extreme.token] >= 0, extreme
        plant(case, extreme, layout)
    for extreme in param.plants:
        t = extreme.token
        check_plant(case, extreme, layout.requests[t], layout.windows[t])


def level_heads(token: int) -> np.ndarray:
    """The level heads of a level cell's token row."""
    return token * LEVEL_GROUP_HEADS + np.arange(LEVEL_GROUP_HEADS)


def level_logits(case: Csa2Case, layout: TokenLayout, token: int):
    """(record logits (heads, n), SWA logits (heads, m)) of the token at its
    level heads."""
    request, window = layout.requests[token], layout.windows[token]
    keys = token_keys(case, request, token, window)
    num_records = 0
    if case.selection is not None:
        num_records = len(valid_ids(case.selection, token))
    q = case.q[token, level_heads(token)].astype(np.float32)
    logits = (q @ keys.T) * np.float32(SM_SCALE)
    return logits[:, :num_records], logits[:, num_records:]


def level_shift(case: Csa2Case, tokens, levels) -> np.ndarray:
    """The least-norm shift (HEAD_DIM,) f32 that moves each token's logits at
    its level heads by its level."""
    rows = np.concatenate([case.q[t, level_heads(t)] for t in tokens])
    nats = np.repeat(np.asarray(levels) * np.log(2.0), LEVEL_GROUP_HEADS)
    shift, *_ = np.linalg.lstsq(
        rows.astype(np.float64), nats / SM_SCALE, rcond=None
    )
    return shift.astype(np.float32)


def move_levels(case: Csa2Case, param: Csa2Param) -> None:
    """Moves each token row's logits at its level heads, and those heads'
    sinks, by its level: one shift per request, added to every key a token
    of the request attends (only the SWA rows with is_swa_level_only).
    Asserts every moved logit lands within LEVEL_SLACK of its level."""
    if not param.levels:
        return
    num_tokens = int(case.cu_q_lens[-1])
    assert len(param.levels) == num_tokens, param
    assert num_tokens * LEVEL_GROUP_HEADS <= case.q.shape[1], param
    layout = token_layout(case)
    before = [level_logits(case, layout, t) for t in range(num_tokens)]
    for request in np.unique(layout.requests[:num_tokens]):
        tokens = np.flatnonzero(layout.requests[:num_tokens] == request)
        shift = level_shift(case, tokens, [param.levels[t] for t in tokens])
        positions = {p for t in tokens for p in range(*layout.windows[t])}
        ids = []
        if case.selection is not None and not param.is_swa_level_only:
            ids = np.unique(
                np.concatenate([valid_ids(case.selection, t) for t in tokens])
            )
        add_to_keys(case, request, sorted(positions), ids, shift)
    for t, level in enumerate(param.levels):
        case.sink[level_heads(t)] += np.float32(level * np.log(2.0))
        for part, (old, new) in enumerate(
            zip(before[t], level_logits(case, layout, t))
        ):
            moved = 0.0 if part == 0 and param.is_swa_level_only else level
            error = np.abs((new - old) / np.log(2.0) - moved)
            assert error.max(initial=0.0) <= LEVEL_SLACK, (t, part, error.max())


def attend(q, keys, sink, sm_scale: float) -> np.ndarray:
    """Softmax attention (H, HEAD_DIM) f32 of q (H, HEAD_DIM) over keys
    (n, HEAD_DIM), which are also the values, each head's sink logit in the
    denominator. A head whose sink is +inf, or that has neither a key nor a
    sink (-inf), attends nothing and gets 0."""
    logits = (q @ keys.T) * np.float32(sm_scale)
    peak = np.maximum(logits.max(axis=1, initial=-np.inf), sink)
    # Note (david): a head that attends nothing takes no key and a sink at
    # its peak, which gives weights of 0 over a denominator of 1.
    is_attending = np.isfinite(peak)
    logits = np.where(is_attending[:, None], logits, -np.inf)
    sink = np.where(is_attending, sink, np.float32(0.0))
    peak = np.where(is_attending, peak, np.float32(0.0))
    weights = np.exp(logits - peak[:, None])
    denominator = np.exp(sink - peak) + weights.sum(axis=1)
    return (weights / denominator[:, None]) @ keys


def inverse_rope(out: np.ndarray, cos_sin_row: np.ndarray) -> np.ndarray:
    """out (H, HEAD_DIM) with each pair (re, im) of its last ROPE_DIM dims
    rotated to (re c + im s, im c - re s)."""
    cos, sin = np.split(cos_sin_row, 2)
    real = out[:, ROPE_START::2].copy()
    imag = out[:, ROPE_START + 1 :: 2].copy()
    rotated = out.copy()
    rotated[:, ROPE_START::2] = real * cos + imag * sin
    rotated[:, ROPE_START + 1 :: 2] = imag * cos - real * sin
    return rotated


def csa2_reference(case: Csa2Case, *, sm_scale: float = SM_SCALE):
    """CSA2 attention of every token, one token at a time.

    Returns out (T, H, HEAD_DIM) f32, 0 in padding rows.
    """
    num_tokens, num_heads, _ = case.q.shape
    positions = token_positions(case.cu_q_lens, case.kv_lens, num_tokens)
    windows = effective_windows(case.swa_windows, positions)
    out = np.zeros((num_tokens, num_heads, HEAD_DIM), np.float32)
    for r, (row, _, q_len) in enumerate(
        chunk_positions(case.cu_q_lens, case.kv_lens)
    ):
        for t in range(row, row + q_len):
            keys = token_keys(case, r, t, windows[t])
            assert np.isfinite(keys).all(), f"token {t} reads poison"
            o = attend(case.q[t].astype(np.float32), keys, case.sink, sm_scale)
            out[t] = inverse_rope(o, case.cos_sin[positions[t]])
    return out


def round_to_output(out: np.ndarray) -> np.ndarray:
    """The reference rounded to the kernel's bf16 output."""
    return out.astype(jnp.bfloat16)


def length_params(**fields) -> list[Csa2Param]:
    """A Csa2Param of every LENGTH_CELLS batch, seeded by its index."""
    return [
        Csa2Param(q_lens, kv_lens, seed=seed, **fields)
        for seed, (q_lens, kv_lens) in enumerate(LENGTH_CELLS)
    ]


def decode_lens(positions, *verify: tuple[int, int]):
    """(q_lens, kv_lens) of one decode request at each of positions, then a
    request of q_len tokens ending at last for each (q_len, last) of
    verify."""
    q_lens = (1,) * len(positions) + tuple(q_len for q_len, _ in verify)
    kv_lens = tuple(p + 1 for p in positions) + tuple(
        last + 1 for _, last in verify
    )
    return q_lens, kv_lens


def page_edge_lens(page_size: int):
    """Decode tokens whose window starts or ends on a page boundary, and a
    verify request across the second one."""
    return decode_lens(
        (
            page_size - 1,
            page_size,
            page_size + SWA_WINDOW - 2,
            page_size + SWA_WINDOW - 1,
            page_size + SWA_WINDOW,
            2 * page_size - 1,
            2 * page_size,
        ),
        (6, 2 * page_size + 2),
    )


# Note (david): tokens around the window's edge (positions 126 to 129), and a
# verify request across it.
WINDOW_EDGE_LENS = decode_lens(range(126, 130), (6, 129))
# Note (david): tokens that see 511, 512 and 513 records, at odd and even
# positions for ratio 2, and the first records of ratio 2 (position 0 sees
# none).
RECORD_EDGE_LENS = {
    1: decode_lens((510, 511, 512), (3, 512)),
    2: decode_lens((0, 1, 2, 3, *range(1021, 1027)), (6, 1026)),
}
# Note (david): (q_lens, kv_lens, floors): floors above the default window's
# start for the first tokens only, for every token, for a token that then sees
# only itself, and none; a request without tokens.
REPLAY_FLOOR_CELL = (
    (45, 20, 0, 1, 1, 3),
    (346, 920, 50, 131, 501, 260),
    (200, 850, 0, 100, 500, 0),
)
# Note (david): block windows that start at 0, that clip at 0, of one token
# and of MAX_BLOCK_QUERIES tokens; a request without tokens.
BLOCK_WINDOW_LENS = ((64, 7, 1, 0, MAX_BLOCK_QUERIES), (64, 207, 101, 50, 1064))
# Note (david): requests without tokens between and after the others, the
# last ones empty as a padded batch's are.
EMPTY_REQUEST_LENS = ((1, 0, 3, 0, 0), (300, 50, 1500, 0, 0))
# Note (david): record_lens off the (p + 1) // compress_ratio formula: a
# quarter of the positions, and 0 for every few tokens.
RECORD_LENS_BATCH = ((1, 7, 33, 129), (2, 600, 1500, 4097))
RECORD_LENS_RATIO = 4
RECORD_LENS_ZERO_STRIDE = 5
# (swa_page_size, page_records) of the page edge cells.
PAGE_SIZES = ((64, 128), (128, 256), (256, 64))

SELECTION_PARAMS = [
    dataclasses.replace(param, compress_ratio=ratio, top_k=top_k)
    for ratio in COMPRESS_RATIOS
    for top_k in TOP_KS
    for param in length_params()
]
SWA_ONLY_PARAMS = length_params(compress_ratio=0)
EDGE_PARAMS = [
    *(
        Csa2Param(*WINDOW_EDGE_LENS, num_heads=num_heads)
        for num_heads in (8, BASE_HEADS, 128)
    ),
    Csa2Param(*WINDOW_EDGE_LENS, compress_ratio=0),
    *(
        Csa2Param(
            *page_edge_lens(swa_page_size),
            swa_page_size=swa_page_size,
            page_records=page_records,
        )
        for swa_page_size, page_records in PAGE_SIZES
    ),
    *(
        Csa2Param(*RECORD_EDGE_LENS[ratio], compress_ratio=ratio, top_k=top_k)
        for ratio in COMPRESS_RATIOS
        for top_k in TOP_KS
    ),
    Csa2Param(*EMPTY_REQUEST_LENS),
    Csa2Param(
        *RECORD_LENS_BATCH,
        record_lens_ratio=RECORD_LENS_RATIO,
        record_lens_zero_stride=RECORD_LENS_ZERO_STRIDE,
    ),
]
WINDOW_PARAMS = [
    *(
        Csa2Param(
            *REPLAY_FLOOR_CELL[:2],
            swa_floors=REPLAY_FLOOR_CELL[2],
            compress_ratio=ratio,
        )
        for ratio in (0, 2)
    ),
    *(
        Csa2Param(
            *BLOCK_WINDOW_LENS, is_block_window=True, compress_ratio=ratio
        )
        for ratio in (0, 2)
    ),
]
# The selection cells whose gathered records the reuse test replays.
GATHERED_PARAMS = [
    length_params()[0],
    length_params(compress_ratio=1, top_k=TOP_KS[1])[1],
    length_params()[2],
    # A full prefill bucket with a sparse request crossing the former
    # chunk boundary, a masked-dense request and partial final steps.
    Csa2Param(
        q_lens=(513, 9) + (0,) * 14,
        kv_lens=(4096, 256) + (0,) * 14,
        padded_tokens=2048 - 513 - 9,
        name="prefill_gather_reuse",
    ),
]
# Note (david): a serving decode batch: DECODE_BATCH requests and no padding
# rows (T = B, a tile per token), with a selection, so that the call is cut
# into two chunks of more steps than the kernel rolls. At DECODE_BATCH_HEADS
# heads (fewer tokens a step), DECODE_HEADS_BATCH requests are one chunk of more
# steps than the kernel rolls, for the selection call and the call on its
# gathered records.
DECODE_BATCH = 136
DECODE_BATCH_HEADS = 128
DECODE_HEADS_BATCH = 40
DECODE_FIRST_POSITION = 63
DECODE_POSITION_STEP = 7


def decode_batch_param(num_requests: int, **fields) -> Csa2Param:
    """A decode batch of num_requests requests without padding rows."""
    return Csa2Param(
        *decode_lens(
            tuple(
                DECODE_FIRST_POSITION + DECODE_POSITION_STEP * request
                for request in range(num_requests)
            )
        ),
        name="decode_batch",
        padded_tokens=0,
        **fields,
    )


DECODE_BATCH_PARAMS = [decode_batch_param(DECODE_BATCH)]
DECODE_HEADS_PARAM = decode_batch_param(
    DECODE_HEADS_BATCH, num_heads=DECODE_BATCH_HEADS
)
# A call without records of more tokens than one kernel call takes
# (MAX_KERNEL_TOKENS), after LARGE_CALL_HISTORY cached positions, with its
# first tokens' windows cut at a replay floor.
LARGE_CALL_TOKENS = 16400
LARGE_CALL_HISTORY = 512
LARGE_CALL_FLOOR = LARGE_CALL_HISTORY - SWA_WINDOW // 2
LARGE_CALL_PARAMS = [
    Csa2Param(
        (LARGE_CALL_TOKENS,),
        (LARGE_CALL_HISTORY + LARGE_CALL_TOKENS,),
        name="large_call",
        compress_ratio=0,
        num_heads=8,
        swa_floors=(LARGE_CALL_FLOOR,),
    )
]
# A request whose record scales the gather copies (few records), for the
# page_records floor.
SMALL_PAGES_LENS = ((1,), (200,))


def mla_param(mla: MlaParam, seed: int) -> Csa2Param:
    """A Csa2Param on the dense MLA test's batch for mla: its drawn kv lengths
    (draw_kv_lens), mla.s_q tokens at the end of each active request and none
    in an inactive one (kv length 0)."""
    kv_lens = draw_kv_lens(mla, np.random.default_rng(mla.seed))
    q_lens = np.where(kv_lens > 0, mla.s_q, 0)
    name = "-".join([
        f"mla_b{mla.b}",
        f"sq{mla.s_q}",
        f"sk{mla.s_k}",
        "varlen" if mla.is_varlen else "fixed",
        *(["zero"] if mla.have_zero_seqlen_k else []),
    ])
    return Csa2Param(
        tuple(q_lens.tolist()), tuple(kv_lens.tolist()), name=name, seed=seed
    )


# Note (david): the dense MLA test's batch shapes (mla/test_decode.py): its
# correctness grid, its corner cases with inactive requests, its batch past a
# lane tile of requests and its large batch.
MLA_SHAPES = [
    *(
        MlaParam(b, s_q, s_k, is_varlen, is_causal=True)
        for b in (1, 2, 6, 64)
        for s_q in (1, 2, 4)
        for s_k in (20, 140, 4096)
        for is_varlen in (False, True)
    ),
    *(
        MlaParam(
            b, s_q, s_k, is_varlen=True, is_causal=True, have_zero_seqlen_k=True
        )
        for b, s_k in ((128, 4096), (6, 140), (1, 20))
        for s_q in (1, 2)
    ),
    *(MlaParam(130, s_q, 20, is_varlen=True, is_causal=True) for s_q in (1, 4)),
    MlaParam(768, 4, 20, is_varlen=True, is_causal=True),
]
MLA_PARAMS = [mla_param(shape, seed) for seed, shape in enumerate(MLA_SHAPES)]
# The MLA batches at the other compress ratios.
MLA_RATIO_PARAMS = [
    dataclasses.replace(param, compress_ratio=ratio)
    for ratio in (0, 1)
    for param in MLA_PARAMS
]

# Note (david): extreme logits in a decode batch and in multi-token requests:
# at the call's first and last tokens, several in a row, next to ordinary
# tokens. Head LOW_HEAD's sink is SINK_FAR_BELOW and head SINK_HEAD's is
# SINK_FAR_ABOVE, far above every key of every token.
LOW_HEAD = 30
SINK_HEAD = 50
EXTREME_SINKS = ((LOW_HEAD, SINK_FAR_BELOW), (SINK_HEAD, SINK_FAR_ABOVE))
EXTREME_DECODE_LENS = decode_lens((299, 199, 149, 699, 89, 999, 400))
EXTREME_DECODE_PLANTS = (
    Plant(0, 3, RECORD_PEAK),
    Plant(1, 10, SWA_PEAK),
    Plant(2, 20, PAIR_PEAK),
    Plant(4, LOW_HEAD, LOW_KEYS),
    Plant(5, SINK_HEAD, SINK_PEAK),
    Plant(6, 40, RECORD_PEAK),
)
EXTREME_REQUEST_LENS = ((5, 1, 5), (400, 260, 1205))
EXTREME_REQUEST_PLANTS = (
    Plant(0, 5, RECORD_PEAK),
    Plant(1, 5, SWA_PEAK),
    Plant(2, 7, PAIR_PEAK),
    Plant(4, SINK_HEAD, SINK_PEAK),
    Plant(5, LOW_HEAD, LOW_KEYS),
    Plant(7, LOW_HEAD, LOW_KEYS),
    Plant(10, 21, RECORD_PEAK),
)


def extreme_params(name: str, lens, plants) -> list[Csa2Param]:
    """The extreme cell at ratio 2, and at ratio 0 with its record peaks
    planted as SWA peaks."""
    swa_plants = tuple(
        extreme._replace(kind=SWA_PEAK)
        if extreme.kind == RECORD_PEAK
        else extreme
        for extreme in plants
    )
    return [
        Csa2Param(
            *lens, name=name, sink_overrides=EXTREME_SINKS, plants=plants
        ),
        Csa2Param(
            *lens,
            name=name,
            compress_ratio=0,
            sink_overrides=EXTREME_SINKS,
            plants=swa_plants,
        ),
    ]


# The extreme decode cell without padding rows: T = B, as in a serving
# decode call, takes a tile per token.
EXTREME_DECODE_UNPADDED = Csa2Param(
    *EXTREME_DECODE_LENS,
    name="extreme_decode_unpadded",
    sink_overrides=EXTREME_SINKS,
    plants=EXTREME_DECODE_PLANTS,
    padded_tokens=0,
)
EXTREME_PARAMS = [
    *extreme_params(
        "extreme_decode", EXTREME_DECODE_LENS, EXTREME_DECODE_PLANTS
    ),
    EXTREME_DECODE_UNPADDED,
    *extreme_params(
        "extreme_requests", EXTREME_REQUEST_LENS, EXTREME_REQUEST_PLANTS
    ),
]

# Note (david): logit levels: ten decode requests, and requests of four, four
# and two tokens grouped by the size of their levels (one shift serves a
# request), each token at its own level of LOG2_LEVELS; with and without a
# selection, at 128 heads, and with only the SWA rows moved. The contexts are
# short and the level heads' sinks start at 0, so that the attended part of
# an output is not small next to the part the common shift of its keys adds.
LEVEL_DECODE_LENS = decode_lens((9, 17, 12, 30, 21, 14, 25, 11, 19, 27))
LEVEL_REQUEST_LENS = ((4, 4, 2), (20, 30, 25))
LEVEL_SINKS = tuple(
    (head, 0.0) for head in range(len(LOG2_LEVELS) * LEVEL_GROUP_HEADS)
)


def level_param(lens, name: str, **fields) -> Csa2Param:
    return Csa2Param(
        *lens,
        name=name,
        sink_overrides=LEVEL_SINKS,
        levels=LOG2_LEVELS,
        **fields,
    )


LEVEL_PARAMS = [
    *(
        level_param(lens, name, compress_ratio=ratio)
        for name, lens in (
            ("level_decode", LEVEL_DECODE_LENS),
            ("level_requests", LEVEL_REQUEST_LENS),
        )
        for ratio in (2, 0)
    ),
    level_param(LEVEL_DECODE_LENS, "level_decode", num_heads=128),
    level_param(
        LEVEL_DECODE_LENS, "level_decode_swa_moved", is_swa_level_only=True
    ),
]


# Note (david): empty windows: decode requests whose replay floor is one past
# their token ([p + 1, p + 1)), so that each token attends only its records
# and its row is anchored at the sink; once with the grid's sinks and once
# with the extreme ones.
EMPTY_WINDOW_LENS = decode_lens((299, 1999, 640, 75, 4095, 1205, 512, 3000))
EMPTY_WINDOW_PARAMS = [
    Csa2Param(
        *EMPTY_WINDOW_LENS,
        name="empty_window",
        swa_floors=EMPTY_WINDOW_LENS[1],
        padded_tokens=0,
        **fields,
    )
    for fields in ({}, {"sink_overrides": EXTREME_SINKS})
]


# Note (david): windows with gaps inside a request, all monotone and at most
# MAX_WINDOW wide: a gap inside one SWA page, a gap that skips whole pages,
# and consecutive empty windows before a short one, then a request of
# causal windows that brings the call to GAPPED_WINDOW_TOKENS tokens (with a
# selection, two chunks, the second moved back over the first).
GAPPED_WINDOW_TOKENS = 125
GAPPED_REQUESTS = (
    (1000, ((900, 910), (920, 930), (930, 950))),
    (2000, ((1000, 1010), (1200, 1210))),
    (600, ((500, 500), (501, 501), (502, 502), (503, 510))),
)
GAPPED_LAST_KV = 3000


def gapped_window_params() -> list[Csa2Param]:
    windows = [w for _, request in GAPPED_REQUESTS for w in request]
    tail = GAPPED_WINDOW_TOKENS - PADDED_TOKENS - len(windows)
    positions = GAPPED_LAST_KV - tail + np.arange(tail)
    windows += default_windows(positions).tolist()
    q_lens = tuple(len(request) for _, request in GAPPED_REQUESTS) + (tail,)
    kv_lens = tuple(kv for kv, _ in GAPPED_REQUESTS) + (GAPPED_LAST_KV,)
    return [
        Csa2Param(
            q_lens,
            kv_lens,
            name="gapped_windows",
            compress_ratio=ratio,
            token_windows=tuple(tuple(w) for w in windows),
        )
        for ratio in (0, 2)
    ]


GAPPED_WINDOW_PARAMS = gapped_window_params()

# Note (david): calls whose requests may take different modes (routing.py):
# requests of MIN_MASKED_DENSE_CALL_TOKENS tokens that see one record below,
# at and above a tile of RECORD_TILE records and half a tile, without padding
# rows, so that the call routes; a prefill next to a long request; alternating
# short and long requests of verify and decode shape, and a mix of empty,
# partial and multi-tile runs; the prefill and verify ones again
# with a top_k below their short requests' records, so that the tokens of a
# request select different records of its tile; the prefill on pages of a
# whole tile; a short request of empty windows ([p + 1, p + 1)) next to a
# long one, on pages of half a tile: its rows anchor at the sink, so that
# head LOW_HEAD's sink far below their records overflows their one-pass
# denominators and the masked-dense pass recomputes them; and a call of more
# tokens than one kernel call takes whose requests all take masked-dense, at
# few heads.
RECORD_TILE = 512
MODE_THRESHOLD_RECORDS = (
    RECORD_TILE - 1,
    RECORD_TILE,
    RECORD_TILE + 1,
    RECORD_TILE // 2,
)
MODE_THRESHOLD_LENS = (
    (MIN_MASKED_DENSE_CALL_TOKENS,) * len(MODE_THRESHOLD_RECORDS),
    tuple(2 * records + 1 for records in MODE_THRESHOLD_RECORDS),
)
MODE_PREFILL_LENS = ((64, 40), (900, 3000))
MODE_VERIFY_LENS = ((6,) * 8, (700, 2000) * 4)
MODE_DECODE_LENS = ((1,) * 16, (500, 3000) * 8)
MODE_OVERFLOW_LENS = ((6, 58), (700, 3000))
CHUNKED_PAGES_LENS = ((520,) * 32, (2 * RECORD_TILE,) * 32)
CHUNKED_PAGES_HEADS = 8


def overflow_windows() -> tuple[tuple[int, int], ...]:
    """MODE_OVERFLOW_LENS's windows: empty ones [p + 1, p + 1) for its first
    request's tokens, the default ones for its second's."""
    (empty_q_len, q_len), (empty_kv_len, kv_len) = MODE_OVERFLOW_LENS
    empty = np.arange(empty_kv_len - empty_q_len, empty_kv_len) + 1
    windows = np.stack([empty, empty], axis=1).tolist()
    windows += default_windows(np.arange(kv_len - q_len, kv_len)).tolist()
    return tuple(tuple(window) for window in windows)


MODE_PARAMS = [
    Csa2Param(*MODE_THRESHOLD_LENS, name="mode_threshold", padded_tokens=0),
    Csa2Param(*MODE_PREFILL_LENS, name="mode_prefill"),
    Csa2Param(*MODE_VERIFY_LENS, name="mode_verify"),
    Csa2Param(*MODE_VERIFY_LENS, name="mode_verify", num_heads=128),
    Csa2Param(*MODE_DECODE_LENS, name="mode_decode", padded_tokens=0),
    Csa2Param(
        (1, 0, 3, 6, 7, 0, 2, 10),
        (127, 0, 512, 2048, 4096, 0, 64, 1024),
        padded_tokens=3,
        name="mode_streaming",
    ),
    Csa2Param(*MODE_PREFILL_LENS, name="mode_prefill", top_k=TOP_KS[2]),
    Csa2Param(*MODE_VERIFY_LENS, name="mode_verify", top_k=TOP_KS[3]),
    Csa2Param(
        *MODE_VERIFY_LENS,
        name="mode_verify",
        sink_overrides=EXTREME_SINKS,
        plants=(
            Plant(0, 5, RECORD_PEAK),
            Plant(7, 21, RECORD_PEAK),
            Plant(13, LOW_HEAD, LOW_KEYS),
        ),
    ),
    Csa2Param(
        *MODE_PREFILL_LENS, name="mode_prefill", page_records=RECORD_TILE
    ),
    Csa2Param(
        *MODE_OVERFLOW_LENS,
        name="mode_overflow",
        page_records=RECORD_TILE // 2,
        sink_overrides=EXTREME_SINKS,
        token_windows=overflow_windows(),
    ),
    Csa2Param(
        *CHUNKED_PAGES_LENS,
        name="chunked_pages",
        num_heads=CHUNKED_PAGES_HEADS,
    ),
]

# Note (david): calls at the shared copy's plan limits (gather.py): two
# gather calls of one candidate more than a plan holds (MAX_SHARED_REQUESTS),
# each a request of MIN_SHARED_READS tokens on pages of PLAN_CAP_PAGE_RECORDS
# records, too small to route a request; and a call whose first gather call
# plans two requests and whose second plans one and leaves out the next,
# which does not fit with it, beside a masked-dense request.
PLAN_CAP_REQUESTS = 2 * (MAX_SHARED_REQUESTS + 1)
PLAN_CAP_KV_LEN = 400
PLAN_CAP_PAGE_RECORDS = 64
PLAN_FIT_LENS = ((10, 60, 40, 16), (1200, 7680, 5120, 900))
SHARED_PLAN_PARAMS = [
    Csa2Param(
        (MIN_SHARED_READS,) * PLAN_CAP_REQUESTS,
        (PLAN_CAP_KV_LEN,) * PLAN_CAP_REQUESTS,
        name="plan_cap",
        page_records=PLAN_CAP_PAGE_RECORDS,
        padded_tokens=0,
    ),
    Csa2Param(*PLAN_FIT_LENS, name="plan_fit"),
]


class SlotCell(NamedTuple):
    """A call the step rule (schedule.step_shape) gives layout and group
    slots a step, from its static shape: len(q_lens) requests and
    sum(q_lens) + padded_tokens tokens."""

    num_heads: int
    compress_ratio: int
    layout: str
    group: int
    q_lens: tuple[int, ...]
    padded_tokens: int


# Note (david): calls the step rule gives every slot count in both layouts,
# at 64 heads and at 128 (fewer slots a step), with records (ratio 2) and
# without (ratio 0). The requests' tokens are uneven, so that in either
# layout some steps are full and some hold two runs; empty requests sit among
# the others. Request r ends at
# SLOT_FIRST_KV + SLOT_KV_STEP r, so that windows cross pages and the later
# requests see more records than a token selects.
SLOT_FIRST_KV = 400
SLOT_KV_STEP = 211
SLOT_CELLS = (
    SlotCell(64, 2, "one_run", 2, (3, 1, 1, 0, 0), 2),
    SlotCell(64, 2, "one_run", 3, (7, 1, 1, 1, 0), 3),
    SlotCell(64, 2, "one_run", 4, (9, 4, 4, 3, 3, 3, 3, 3), 1),
    SlotCell(64, 2, "one_run", 5, (11, 10, 10, 10, 10, 10, 10, 9), 1),
    SlotCell(64, 2, "one_run", 6, (13, 12, 12, 12, 12, 12, 12, 11), 1),
    SlotCell(64, 2, "one_run", 7, (15, 14, 14, 14, 14, 14, 14, 13), 1),
    SlotCell(64, 2, "one_run", 8, (17, 16, 16, 16, 16, 16, 16, 15), 1),
    SlotCell(64, 2, "two_runs", 2, (5, 1, 1, 0, 0, 0, 0), 1),
    SlotCell(64, 2, "two_runs", 3, (7, 1, 0, 0, 0, 0, 0, 0), 1),
    SlotCell(64, 2, "two_runs", 4, (7, 1, 0, 0, 0, 0, 0, 0), 3),
    SlotCell(64, 2, "two_runs", 5, (11, 1, 1, 1, 1, 1, 0, 0), 1),
    SlotCell(64, 2, "two_runs", 6, (13, 1, 1, 1, 0, 0, 0, 0), 2),
    SlotCell(64, 2, "two_runs", 7, (15, 2, 2, 1, 1, 1, 1, 1), 1),
    SlotCell(64, 2, "two_runs", 8, (17, 1, 1, 1, 1, 1, 1, 1), 2),
    SlotCell(64, 0, "one_run", 2, (1, 2, 0), 1),
    SlotCell(64, 0, "one_run", 3, (5, 1, 0), 1),
    SlotCell(64, 0, "one_run", 4, (7, 1, 1), 1),
    SlotCell(64, 0, "one_run", 5, (11, 9, 9, 9, 9, 9, 8, 8), 1),
    SlotCell(64, 0, "one_run", 6, (13, 11, 11, 11, 11, 11, 10, 10), 1),
    SlotCell(64, 0, "one_run", 7, (15, 13, 13, 13, 13, 13, 12, 12), 1),
    SlotCell(64, 0, "one_run", 8, (17, 16, 16, 16, 16, 16, 16, 15), 1),
    SlotCell(64, 0, "two_runs", 2, (5, 1, 1, 0, 0, 0, 0), 1),
    SlotCell(64, 0, "two_runs", 3, (7, 1, 0, 0, 0, 0, 0, 0), 1),
    SlotCell(64, 0, "two_runs", 4, (7, 1, 0, 0, 0, 0, 0, 0), 2),
    SlotCell(64, 0, "two_runs", 5, (11, 1, 1, 1, 1, 1, 0, 0), 1),
    SlotCell(64, 0, "two_runs", 6, (13, 1, 1, 1, 0, 0, 0, 0), 2),
    SlotCell(64, 0, "two_runs", 7, (15, 2, 2, 1, 1, 1, 1, 1), 1),
    SlotCell(64, 0, "two_runs", 8, (17, 1, 1, 1, 1, 1, 1, 1), 2),
    SlotCell(128, 2, "one_run", 2, (5, 2, 2, 2, 2, 1, 1, 1), 1),
    SlotCell(128, 2, "one_run", 3, (7, 6, 6, 6, 6, 6, 6, 5), 1),
    SlotCell(128, 2, "one_run", 4, (9, 8, 8, 8, 8, 8, 8, 7), 1),
    SlotCell(128, 2, "two_runs", 2, (5, 1, 1, 1, 0, 0, 0, 0), 2),
    SlotCell(128, 2, "two_runs", 3, (7, 1, 0, 0, 0, 0, 0, 0), 1),
    SlotCell(128, 2, "two_runs", 4, (9, 1, 1, 1, 1, 1, 1, 1), 2),
    SlotCell(128, 0, "one_run", 2, (1, 2, 0), 2),
    SlotCell(128, 0, "one_run", 3, (7, 6, 6, 6, 6, 6, 6, 5), 1),
    SlotCell(128, 0, "one_run", 4, (9, 8, 8, 8, 8, 8, 8, 7), 1),
    SlotCell(128, 0, "two_runs", 2, (5, 1, 1, 0, 0, 0, 0), 1),
    SlotCell(128, 0, "two_runs", 3, (7, 1, 0, 0, 0, 0, 0, 0), 1),
    SlotCell(128, 0, "two_runs", 4, (7, 1, 0, 0, 0, 0, 0, 0), 2),
)


def slot_param(cell: SlotCell) -> Csa2Param:
    return Csa2Param(
        cell.q_lens,
        tuple(
            SLOT_FIRST_KV + SLOT_KV_STEP * r for r in range(len(cell.q_lens))
        ),
        name=f"slots_{cell.layout}_{cell.group}",
        compress_ratio=cell.compress_ratio,
        num_heads=cell.num_heads,
        padded_tokens=cell.padded_tokens,
    )


SLOT_PARAMS = [slot_param(cell) for cell in SLOT_CELLS]

# Note (david): cells on the contract's bounds. Sinks of +inf (the head
# attends nothing) and -inf (no sink) beside finite ones, with and without
# records, and in a decode batch; requests without a sink whose windows are
# empty, which attend their records alone; and tokens with neither window nor
# record. A top_k off the gather's slot chunks.
INFINITE_SINKS = (
    (3, np.inf),
    (9, -np.inf),
    (LOW_HEAD, np.inf),
    (SINK_HEAD, -np.inf),
)
NO_SINKS = tuple((head, -np.inf) for head in range(BASE_HEADS))
LONELY_ZERO_STRIDE = 2
OFF_CHUNK_TOP_KS = (1, 100, 300, 511)
SINK_PARAMS = [
    *(
        Csa2Param(
            *MODE_VERIFY_LENS,
            name="infinite_sinks",
            compress_ratio=ratio,
            sink_overrides=INFINITE_SINKS,
        )
        for ratio in (2, 0)
    ),
    Csa2Param(
        *EXTREME_DECODE_LENS,
        name="infinite_sinks_decode",
        sink_overrides=INFINITE_SINKS,
        padded_tokens=0,
    ),
    Csa2Param(
        *EMPTY_WINDOW_LENS,
        name="empty_window_no_sink",
        swa_floors=EMPTY_WINDOW_LENS[1],
        sink_overrides=NO_SINKS,
        padded_tokens=0,
    ),
    Csa2Param(
        *EMPTY_WINDOW_LENS,
        name="lonely_tokens",
        swa_floors=EMPTY_WINDOW_LENS[1],
        record_lens_zero_stride=LONELY_ZERO_STRIDE,
        sink_overrides=INFINITE_SINKS,
        padded_tokens=0,
    ),
]
TOP_K_PARAMS = [
    Csa2Param(*RECORD_EDGE_LENS[2], name="off_chunk_top_k", top_k=top_k)
    for top_k in OFF_CHUNK_TOP_KS
]
CONTRACT_PARAMS = SINK_PARAMS + TOP_K_PARAMS

# The prefill grid and the decode grid. A grid case keeps the topk it was
# enumerated with; make_prefill_grid_case and make_decode_grid_case clamp it
# into csa2_attention's contract (record_slots, window_rows).
PREFILL_GRID_SM_SCALE = 0.5
DECODE_GRID_SM_SCALE = HEAD_DIM**-0.55
# The prefill grid's q and records are randn * PREFILL_DRAW_SCALE, each
# tensor shifted by a uniform draw in [-PREFILL_SHIFT_RANGE / 2,
# PREFILL_SHIFT_RANGE / 2), then clamped to +-PREFILL_CLAMP.
PREFILL_DRAW_SCALE = 0.1
PREFILL_SHIFT_RANGE = 0.1
PREFILL_CLAMP = 10.0
# A prefill query whose standard normal draw is under this bound has every
# index invalid.
ALL_INVALID_NORMAL_BOUND = -2.0
# A prefill query's topk length is drawn from [0, max(top_k + 1, this)).
MIN_TOPK_LENGTH_DRAWS = 64
# The amplified records: K_AMPLIFIER_PORTION of them, drawn with
# replacement, each scaled by a uniform factor in [1, K_AMPLIFIER_RATIO).
K_AMPLIFIER_PORTION = 0.02
K_AMPLIFIER_RATIO = 2.0**8
UNUSED_SLOT = -1
# A grid sink is a standard normal draw a head, +inf where the head's second
# draw is above SINK_MASK_BOUND and -inf where it is below -SINK_MASK_BOUND.
SINK_MASK_BOUND = 0.5
GRID_DRAW_SEED = 0

# The prefill grid: (s_kv, topk) of as many records as slots, of records past
# a page boundary, and of fewer records than slots.
PREFILL_SHAPES = (
    (128, 128),
    (256, 256),
    (512, 512),
    (592, 128),
    (1840, 256),
    (1592, 384),
    (1521, 512),
    (95, 128),
    (153, 256),
    (114, 384),
)
PREFILL_FEATURE_SHAPES = PREFILL_SHAPES[3:]
PREFILL_HEADS = (128, 64)
PREFILL_Q_LENS = (1, 62, 213)
PREFILL_FEATURE_Q_LENS = (62, 213)
# (s_q, s_kv, topk) of the queries some of which have no valid index.
ALL_INVALID_SHAPES = (
    (1, 128, 128),
    (1, 256, 256),
    (1234, 4321, 4096),
    (4096, 2048, 2048),
)
# (s_kv, topk) of far fewer records than slots.
FEW_RECORD_SHAPES = ((32, 2048), (64, 8192))
FEW_RECORD_Q_LENS = (1, 1024)
# A chunk too long for the host reference.
LONG_CHUNK = (70000, 256, 256)
LARGE_Q_LEN = 4096
LARGE_TOPK = 640
LARGE_KV_LENS = (4096, 8192, 32768)

# The decode grid: (s_k, topk, block_size) of each cache, the block sizes
# page sizes of csa2_attention: SWA pages for a main cache, record pages for
# an extra one.
DECODE_MAIN_CACHES = (
    (512, 64, 64),
    (512, 64, 256),
    (1024, 576, 64),
    (1024, 576, 64),
    (2046, 2048, 64),
    (2046, 2048, 64),
    (2046, 2048, 512),
)
DECODE_EXTRA_CACHES = (
    (512, 64, 8),
    (512, 64, 256),
    (1024, 576, 8),
    (1024, 576, 256),
    (2046, 2048, 8),
    (2046, 2048, 512),
)
DECODE_MAIN_CORNER_CACHES = ((512, 64, 64), (650, 576, 64))
DECODE_EXTRA_CORNER_CACHES = ((512, 64, 64), (650, 576, 64))
NO_EXTRA_CACHE = ((None, None, None),)
# Note (david): (has an extra cache, its records in a layout CSA2 has none
# of) of each group. A group draws its topk-length flags and its cases'
# sinks, so the last group is enumerated for its draws and seeds, then left
# out.
DECODE_GROUPS = ((False, False), (True, False), (True, True))
RECORD_LAYOUTS = (False, True)
DECODE_HEADS = (64, 128)
DECODE_BATCHES = (4, 74, 321)
DECODE_Q_LENS = (1, 3)
CORNER_BATCHES = (1, 74, 321)
CORNER_Q_LEN = 3
# A batch of this size without topk lengths also runs at fixed lengths.
FIXED_LENGTH_BATCH = 74
# (main cache, extra cache) of the cases after the groups: an extra topk off
# the gather's slot chunks, serving batches, and one long request.
PARTIAL_CHUNK_CACHES = ((512, 128, 64), (512, 100, 64))
PARTIAL_CHUNK_BATCH = 4
PARTIAL_CHUNK_HEADS = 128
PARTIAL_CHUNK_Q_LEN = 3
SERVING_CACHES = ((256, 128, 256), (2048, 512, 64))
SERVING_BATCHES = (64, 128, 256, 512)
SERVING_Q_LEN = 4
LONG_REQUEST_CACHES = ((4096, 128, 64), (4096, 512, 64))
LONG_REQUEST_Q_LEN = 4096


@dataclasses.dataclass(frozen=True)
class PrefillGridParam:
    """s_q queries of one request, each attending its topk indices among
    s_kv records, and the sink; seed is the case's index in the grid."""

    s_q: int
    s_kv: int
    topk: int
    h_q: int
    seed: int
    is_all_indices_invalid: bool = False
    has_sink: bool = False
    has_topk_length: bool = False
    is_amplified: bool = False
    has_reference: bool = True


@dataclasses.dataclass(frozen=True)
class DecodeGridParam:
    """b requests of s_q queries, each attending topk positions of its main
    cache and, with extra_topk, extra_topk records of its extra cache, and
    the sink, in one softmax. The block sizes are each cache's page size;
    seed is the case's index in the grid."""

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
    has_sink: bool = True
    extra_s_k: int | None = None
    extra_topk: int | None = None
    block_size: int = 64
    extra_block_size: int | None = None
    has_extra_topk_length: bool = False


def prefill_grid_params() -> list[PrefillGridParam]:
    """The prefill grid, in order, each case seeded by its index."""
    cells = [
        dict(s_q=s_q, s_kv=s_kv, topk=topk, h_q=h_q)
        for h_q in PREFILL_HEADS
        for s_kv, topk in PREFILL_SHAPES
        for s_q in PREFILL_Q_LENS
    ]
    cells += [
        dict(
            s_q=s_q,
            s_kv=s_kv,
            topk=topk,
            h_q=h_q,
            has_sink=has_sink,
            has_topk_length=has_topk_length,
            is_amplified=is_amplified,
        )
        for h_q in PREFILL_HEADS
        for s_kv, topk in PREFILL_FEATURE_SHAPES
        for s_q in PREFILL_FEATURE_Q_LENS
        for has_sink in (False, True)
        for has_topk_length in (False, True)
        for is_amplified in (False, True)
    ]
    features = dict(has_sink=True, has_topk_length=True)
    cells += [
        dict(
            s_q=s_q,
            s_kv=s_kv,
            topk=topk,
            h_q=h_q,
            is_all_indices_invalid=True,
            is_amplified=is_amplified,
            **features,
        )
        for h_q in PREFILL_HEADS
        for s_q, s_kv, topk in ALL_INVALID_SHAPES
        for is_amplified in (False, True)
    ]
    cells += [
        dict(s_q=s_q, s_kv=s_kv, topk=topk, h_q=h_q, **features)
        for h_q in PREFILL_HEADS
        for s_kv, topk in FEW_RECORD_SHAPES
        for s_q in FEW_RECORD_Q_LENS
    ]
    s_q, s_kv, topk = LONG_CHUNK
    cells += [
        dict(
            s_q=s_q,
            s_kv=s_kv,
            topk=topk,
            h_q=h_q,
            has_reference=False,
            **features,
        )
        for h_q in PREFILL_HEADS
    ]
    cells += [
        dict(
            s_q=LARGE_Q_LEN,
            s_kv=s_kv,
            topk=LARGE_TOPK,
            h_q=h_q,
            has_sink=True,
        )
        for h_q in reversed(PREFILL_HEADS)
        for s_kv in LARGE_KV_LENS
    ]
    return [
        PrefillGridParam(seed=seed, **fields)
        for seed, fields in enumerate(cells)
    ]


def decode_varlens(
    b: int, has_topk_length: bool, has_extra_topk_length: bool
) -> tuple[bool, ...]:
    if b == FIXED_LENGTH_BATCH and not (
        has_topk_length or has_extra_topk_length
    ):
        return (True, False)
    return (True,)


def decode_cache_fields(main, extra) -> dict:
    s_k, topk, block_size = main
    extra_s_k, extra_topk, extra_block_size = extra
    return dict(
        s_k=s_k,
        topk=topk,
        block_size=block_size,
        extra_s_k=extra_s_k,
        extra_topk=extra_topk,
        extra_block_size=extra_block_size,
    )


def decode_regular_cells(draws: random.Random, h_q: int, extras, lengths):
    """One head count's regular cells of a decode grid group, each drawing
    its sink."""
    return [
        dict(
            b=b,
            h_q=h_q,
            s_q=s_q,
            is_varlen=is_varlen,
            has_sink=draws.randint(0, 1) == 1,
            **decode_cache_fields(main, extra),
            **lengths,
        )
        for main, extra, b, s_q in itertools.product(
            DECODE_MAIN_CACHES, extras, DECODE_BATCHES, DECODE_Q_LENS
        )
        for is_varlen in decode_varlens(b, **lengths)
    ]


def decode_corner_cells(h_q: int, extras, lengths) -> list[dict]:
    """One head count's corner cells of a decode grid group: every mix of
    no valid index, empty caches and a sink but none of the three."""
    return [
        dict(
            b=b,
            h_q=h_q,
            s_q=CORNER_Q_LEN,
            is_varlen=is_varlen,
            is_all_indices_invalid=is_invalid,
            has_zero_seqlen_k=has_zero,
            has_sink=has_sink,
            **decode_cache_fields(main, extra),
            **lengths,
        )
        for main, extra, b in itertools.product(
            DECODE_MAIN_CORNER_CACHES, extras, CORNER_BATCHES
        )
        for is_varlen in decode_varlens(b, **lengths)
        for is_invalid, has_zero, has_sink in itertools.product(
            (True, False), repeat=3
        )
        if is_invalid or has_zero or has_sink
    ]


def decode_group_cells(draws: random.Random, has_extra: bool) -> tuple:
    """(regular, corner) cells of one group of the decode grid, each head
    count drawing its topk-length flags."""
    regular, corner = [], []
    for h_q in DECODE_HEADS:
        lengths = dict(
            has_topk_length=draws.choice([False, True]),
            has_extra_topk_length=(
                draws.choice([False, True, True]) if has_extra else False
            ),
        )
        regular += decode_regular_cells(
            draws,
            h_q,
            DECODE_EXTRA_CACHES if has_extra else NO_EXTRA_CACHE,
            lengths,
        )
        corner += decode_corner_cells(
            h_q,
            DECODE_EXTRA_CORNER_CACHES if has_extra else NO_EXTRA_CACHE,
            lengths,
        )
    return regular, corner


def decode_tail_cells() -> list[dict | None]:
    """The decode grid's cells after the groups (see PARTIAL_CHUNK_CACHES),
    each in both record layouts; None in the layout CSA2 has none of."""
    partial_chunk = [
        dict(
            b=PARTIAL_CHUNK_BATCH,
            h_q=PARTIAL_CHUNK_HEADS,
            s_q=PARTIAL_CHUNK_Q_LEN,
            is_varlen=True,
            **decode_cache_fields(*PARTIAL_CHUNK_CACHES),
        )
    ]
    serving = [
        dict(
            b=b,
            h_q=h_q,
            s_q=SERVING_Q_LEN,
            is_varlen=True,
            **decode_cache_fields(*SERVING_CACHES),
        )
        for h_q in DECODE_HEADS
        for b in SERVING_BATCHES
    ]
    long_request = [
        dict(
            b=1,
            h_q=h_q,
            s_q=LONG_REQUEST_Q_LEN,
            is_varlen=False,
            **decode_cache_fields(*LONG_REQUEST_CACHES),
        )
        for h_q in DECODE_HEADS
    ]
    return [
        *(
            None if is_other_layout else cell
            for is_other_layout in RECORD_LAYOUTS
            for cell in partial_chunk
        ),
        *(
            None if is_other_layout else cell
            for is_other_layout in RECORD_LAYOUTS
            for cell in serving
        ),
        *(
            None if is_other_layout else cell
            for cell in long_request
            for is_other_layout in RECORD_LAYOUTS
        ),
    ]


def decode_grid_cells() -> list[dict | None]:
    """The decode grid's fields, in order: each group's regular cells, then
    each group's corner cells, then decode_tail_cells; None for a cell whose
    extra records are in a layout CSA2 has none of."""
    draws = random.Random(GRID_DRAW_SEED)
    regular, corner = [], []
    for has_extra, is_other_layout in DECODE_GROUPS:
        for cells, group_cells in zip(
            (regular, corner), decode_group_cells(draws, has_extra)
        ):
            if is_other_layout:
                group_cells = [None] * len(group_cells)
            cells += group_cells
    return regular + corner + decode_tail_cells()


def decode_grid_params() -> list[DecodeGridParam]:
    """The decode grid's cases CSA2 has a layout for, each seeded by its
    index in the whole grid."""
    return [
        DecodeGridParam(seed=seed, **fields)
        for seed, fields in enumerate(decode_grid_cells())
        if fields is not None
    ]


def record_slots(topk: int) -> int:
    """topk clamped to the record slots a token attends."""
    return min(topk, RECORD_SLOTS)


def window_rows(topk: int) -> int:
    """topk clamped to the rows an SWA window holds."""
    return min(topk, MAX_WINDOW)


def invalid_indices(s_kv: int) -> np.ndarray:
    """Indices that name no record of s_kv: negative ones and ones past it."""
    return np.array(
        [-(2**31), -123456, -1, s_kv, 114514, 1919810, 2147480000, 2**31 - 1],
        np.int32,
    )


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
    """Sets each row's slots from its length on to UNUSED_SLOT."""
    slot = np.arange(indices.shape[1])
    indices[slot >= lengths[:, None]] = UNUSED_SLOT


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


def draw_grid_sink(rng, num_heads: int, has_sink: bool) -> np.ndarray:
    """(num_heads,) f32 grid sink (see SINK_MASK_BOUND), or without a sink
    -inf at every head."""
    if not has_sink:
        return np.full(num_heads, -np.inf, np.float32)
    sink = rng.standard_normal(num_heads, dtype=np.float32)
    mask = rng.standard_normal(num_heads, dtype=np.float32)
    sink[mask > SINK_MASK_BOUND] = np.inf
    sink[mask < -SINK_MASK_BOUND] = -np.inf
    return sink


def grid_selection(
    rng,
    records: list[np.ndarray],
    page_records: int,
    topk_indices: np.ndarray,
    q_len: int,
) -> RecordSelection:
    """The RecordSelection of requests of q_len tokens each: request r holds
    the records records[r] (n, HEAD_DIM) f32, and each of its tokens sees
    them all."""
    owned = np.array([len(rows) for rows in records], np.int32)
    record_cache, record_scales, block_table = make_record_cache(
        rng,
        page_records,
        owned,
        lambda request, _: records[request].astype(jnp.bfloat16),
    )
    return RecordSelection(
        record_cache,
        record_scales,
        block_table,
        topk_indices,
        owned.repeat(q_len),
    )


def grid_case(
    rng,
    q: np.ndarray,
    sink: np.ndarray,
    kv_lens: np.ndarray,
    windows: np.ndarray | None,
    swa_page_size: int,
    selection: RecordSelection | None,
) -> Csa2Case:
    """A grid case without padding rows: requests of as many tokens each, q
    (T, H, HEAD_DIM) f32 and windows (T, 2) int32 in token order, or None
    for the default ones; the SWA cache holds rows at the positions the
    windows cover."""
    kv_lens = kv_lens.astype(np.int32)
    q_len = q.shape[0] // len(kv_lens)
    cu_q_lens = q_len * np.arange(len(kv_lens) + 1, dtype=np.int32)
    positions = token_positions(cu_q_lens, kv_lens, q.shape[0])
    held = held_positions(
        cu_q_lens, kv_lens, effective_windows(windows, positions)
    )
    swa_cache, swa_block_table = make_swa_cache(rng, swa_page_size, held)
    case = Csa2Case(
        q=q.astype(jnp.bfloat16),
        swa_cache=swa_cache,
        swa_block_table=swa_block_table,
        cu_q_lens=cu_q_lens,
        kv_lens=kv_lens,
        sink=sink,
        cos_sin=draw_cos_sin(rng, int(kv_lens.max())),
        selection=selection,
        swa_windows=windows,
    )
    owned = None
    if selection is not None:
        owned = selection.record_lens[cu_q_lens[:-1]]
    check_guarantees(case, owned)
    return case


def make_prefill_grid_case(param: PrefillGridParam) -> Csa2Case:
    """A prefill grid case as one request of s_q tokens at positions [0,
    s_q), each attending its default SWA window, its records and the sink.
    The request holds the s_kv records, which every token sees; a token's
    record_slots(topk) slots are distinct records in random order, as many
    as fit, then invalid_indices. A token's topk length turns its slots from
    there on to UNUSED_SLOT."""
    draws = random.Random(param.seed)
    rng = np.random.default_rng(param.seed)
    top_k = record_slots(param.topk)
    q = shifted_randn(rng, draws, (param.s_q, param.h_q, HEAD_DIM))
    records = shifted_randn(rng, draws, (param.s_kv, HEAD_DIM))
    sentinels = invalid_indices(param.s_kv)
    indices = randperm_rows(
        rng, np.full(param.s_q, param.s_kv), top_k, sentinels
    )
    if param.is_all_indices_invalid:
        is_invalid_row = (
            rng.standard_normal(param.s_q) < ALL_INVALID_NORMAL_BOUND
        )
        indices[is_invalid_row] = draws.choice(sentinels.tolist())
    sink = draw_grid_sink(rng, param.h_q, param.has_sink)
    if param.has_topk_length:
        length_draws = max(top_k + 1, MIN_TOPK_LENGTH_DRAWS)
        lengths = np.minimum(rng.integers(0, length_draws, param.s_q), top_k)
        mask_past_lengths(indices, lengths)
    if param.is_amplified:
        amplified = rng.integers(
            0, param.s_kv, int(param.s_kv * K_AMPLIFIER_PORTION)
        )
        factors = rng.random(len(amplified)) * (K_AMPLIFIER_RATIO - 1) + 1
        records[amplified] *= factors[:, None].astype(np.float32)
    return grid_case(
        rng,
        q,
        sink,
        np.array([param.s_q]),
        None,
        BASE_SWA_PAGE_SIZE,
        grid_selection(rng, [records], BASE_PAGE_RECORDS, indices, param.s_q),
    )


def draw_seqlens(rng, draws: random.Random, param: DecodeGridParam, s_k: int):
    """(b,) int lengths of one cache of a decode grid case: s_k, or with
    is_varlen max(normalvariate(s_k, s_k / 2), s_q) from Python's random;
    has_zero_seqlen_k empties each request whose normal draw is positive."""
    seqlens = np.full(param.b, s_k)
    if param.is_varlen:
        seqlens = np.array([
            int(max(draws.normalvariate(s_k, s_k / 2), param.s_q))
            for _ in range(param.b)
        ])
    if param.has_zero_seqlen_k:
        seqlens[rng.standard_normal(param.b) > 0] = 0
    return seqlens


def draw_lengths(rng, num_requests: int, limit: int, has_length: bool):
    """(num_requests,) int: each request's topk length, drawn from [0,
    limit], or limit without one."""
    if has_length:
        return rng.integers(0, limit + 1, num_requests)
    return np.full(num_requests, limit)


def decode_grid_windows(rng, param: DecodeGridParam, seqlens: np.ndarray):
    """(kv_lens (b,), windows (b * s_q, 2)) of a decode grid case's main
    cache: a request's tokens are the last s_q of its seqlens[r] positions
    (of s_q positions when it has none), and each attends the window_rows(
    topk) positions through its own, cut to its request's topk length; none
    for an empty cache or with is_all_indices_invalid."""
    widths = draw_lengths(
        rng, param.b, window_rows(param.topk), param.has_topk_length
    )
    if param.is_all_indices_invalid:
        widths[:] = 0
    widths[seqlens == 0] = 0
    kv_lens = np.maximum(seqlens, param.s_q)
    first = kv_lens - param.s_q
    ends = (first[:, None] + np.arange(1, param.s_q + 1)).reshape(-1)
    starts = np.maximum(ends - widths.repeat(param.s_q), 0)
    return kv_lens, np.stack([starts, ends], axis=1).astype(np.int32)


def decode_grid_selection(rng, param: DecodeGridParam, seqlens: np.ndarray):
    """The RecordSelection of a decode grid case's extra cache: request r
    holds seqlens[r] records, and each of its tokens takes record_slots(
    extra_topk) distinct ones in random order, as many as fit, or none with
    is_all_indices_invalid; a request's topk length turns its tokens' slots
    from there on to UNUSED_SLOT."""
    top_k = record_slots(param.extra_topk)
    num_tokens = param.b * param.s_q
    if param.is_all_indices_invalid:
        indices = np.full((num_tokens, top_k), UNUSED_SLOT, np.int32)
    else:
        indices = randperm_rows(
            rng,
            seqlens.repeat(param.s_q),
            top_k,
            np.array([UNUSED_SLOT], np.int32),
        )
    lengths = draw_lengths(rng, param.b, top_k, param.has_extra_topk_length)
    mask_past_lengths(indices, lengths.repeat(param.s_q))
    records = [
        clamped_randn(rng, (seqlen, HEAD_DIM), KEY_SCALE)
        for seqlen in seqlens.tolist()
    ]
    return grid_selection(
        rng, records, param.extra_block_size, indices, param.s_q
    )


def make_decode_grid_case(param: DecodeGridParam) -> Csa2Case:
    """A decode grid case: the main cache as each request's SWA positions
    (decode_grid_windows) on pages of block_size, the extra cache as its
    records (decode_grid_selection) on pages of extra_block_size; without an
    extra cache the SWA window alone."""
    draws = random.Random(param.seed)
    rng = np.random.default_rng(param.seed)
    q = clamped_randn(
        rng, (param.b * param.s_q, param.h_q, HEAD_DIM), QUERY_SCALE
    )
    sink = draw_grid_sink(rng, param.h_q, param.has_sink)
    kv_lens, windows = decode_grid_windows(
        rng, param, draw_seqlens(rng, draws, param, param.s_k)
    )
    selection = None
    if param.extra_topk is not None:
        selection = decode_grid_selection(
            rng, param, draw_seqlens(rng, draws, param, param.extra_s_k)
        )
    return grid_case(
        rng,
        q,
        sink,
        kv_lens,
        windows,
        param.block_size,
        selection,
    )
