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


"""Causal verification on the compact serving layout."""

import jax.numpy as jnp
import numpy as np
import pytest

from flywheel_tpu.sparse_attention.csa2 import verify
from flywheel_tpu.sparse_attention.csa2.kernels.attention import (
    DEN_HIGH,
    denominator_in_range,
)
from flywheel_tpu.sparse_attention.csa2.kernels.swa_tiles import folded_swa_lanes
from tests.sparse_attention.csa2_reference import (
    BASE_SWA_PAGE_SIZE,
    MAX_TOP_K,
    RECORD_PEAK,
    RECORD_WORDS,
    SM_SCALE,
    SWA_WINDOW,
    Csa2Case,
    Csa2Param,
    Plant,
    csa2_reference,
    make_csa2_case,
    round_to_output,
    token_positions,
)
from tests.sparse_attention.test_csa2_attention import (
    check_output,
    next_layer,
    run,
    selection_operands,
)
from tests.sparse_attention.test_csa2_gather import check_gathered, used_slots

# The second request starts on the last sublane. The final two-token run
# ends exactly at the table boundary, with no padding for a second read.
STRADDLING_WIDTHS = (7, 6, 2, 1, 6, 2, 6, 2)
STRADDLING_LENGTHS = (1150, 1341, 1002, 19, 1240, 264, 1324, 1077)


def test_csa2_verify_folded_window():
    # Cover every page offset and every position of the six-token run,
    # including arbitrary replay floors and windows crossing lane 127.
    start = 4096
    offsets = np.arange(BASE_SWA_PAGE_SIZE + 5)[:, None, None]
    widths = np.arange(SWA_WINDOW + 1)[None, :, None]
    lo = start + offsets
    low, valid = folded_swa_lanes(
        start, jnp.asarray(lo), jnp.asarray(lo + widths)
    )
    selected = np.concatenate(
        (np.asarray(valid & low), np.asarray(valid & ~low)), axis=-1
    )
    rows = start + np.arange(2 * SWA_WINDOW)
    np.testing.assert_array_equal(selected, (lo <= rows) & (rows < lo + widths))


def compact_inputs(case: Csa2Case, floors):
    tokens = case.q.shape[0]
    page = BASE_SWA_PAGE_SIZE
    starts = case.cu_q_lens
    if floors is None:
        floors = (0,) * (len(starts) - 1)
    positions = token_positions(starts, case.kv_lens, tokens)
    metadata = np.zeros(
        (len(starts) - 1, 3 + (tokens + SWA_WINDOW + page - 1) // page),
        np.int32,
    )
    bounds = np.zeros((len(starts) - 1, 2), np.int32)
    for request, (first, last) in enumerate(
        zip(starts[:-1], starts[1:], strict=True)
    ):
        if first == last:
            continue
        left = max(0, positions[first] + 1 - SWA_WINDOW)
        right = positions[last - 1] + 1
        base = left // page
        pages = case.swa_block_table[request, base : (right + page - 1) // page]
        metadata[request, :2] = base * page, floors[request]
        metadata[request, 2 : 2 + len(pages)] = pages
        bounds[request] = max(left, floors[request]), right

    # Pair adjacent BF16 rows without converting NaNs in unused lanes.
    bits = case.swa_cache.view(np.uint16).astype(np.uint32)
    packed = bits[:, ::2] | (bits[:, 1::2] << 16)
    raw = packed.view(np.int32).reshape(-1, RECORD_WORDS)
    rope = case.cos_sin[np.maximum(positions, 0)]
    return tuple(
        jnp.asarray(x) for x in (raw, starts, positions, rope, metadata, bounds)
    )


@pytest.mark.parametrize(
    "ratio,tokens,peak",
    [
        (1, 48, False),
        (2, 48, False),
        (1, 48, True),
        (2, 48, True),
        (2, 16, False),
        (2, 32, False),
        (2, 64, False),
        (1, 96, False),
        (2, 192, False),
    ],
)
def test_csa2_verify(ratio, tokens, peak):
    check_verify_main(ratio, tokens, (0,) if peak else ())


@pytest.mark.parametrize("ratio", [1, 2])
def test_csa2_verify_replay_every_run(ratio):
    # Each nonempty request in the 48-token bucket fits in one K5 run.
    # Exercise the row-max path for the entire output, including padding.
    check_verify_main(ratio, 48, (0, 6, 9, 10, 16, 18, 24))


def check_verify_main(ratio, tokens, peak_tokens):
    floors = None
    if tokens == 16:
        widths = (0, 3, 6) + (0,) * 13
        lengths = (0, 19, 1320) + (0,) * 13
    elif tokens == 32:
        widths, lengths = STRADDLING_WIDTHS, STRADDLING_LENGTHS
    elif tokens == 64:
        # Only the initial partial run is live. All later prefetches must
        # contribute zero bytes even as the output padding is written.
        widths = (0, 0, 3) + (0,) * 13
        lengths = (0, 0, 1474) + (0,) * 13
    elif tokens == 96:
        # Wrap the DMA rings and reach the last request of the second
        # page-table tile, with a partial last run and a padded suffix.
        widths = (6,) * 15 + (2,)
        lengths = tuple(1500 + 33 * i for i in range(16))
    elif tokens == 192:
        # Split a request across the first two windows. Partial runs and
        # clipped windows then overwrite each slot with a different DMA size.
        widths = (0, 9, 0, 1, 6, 5, 12, 2, 4, 7, 6, 3, 0, 8, 11, 6) * 2
        lengths = tuple(1408 + 29 * i if n else 0 for i, n in enumerate(widths))
        floors = tuple(
            max(0, length - widths[i] - (23 * i % 192))
            for i, length in enumerate(lengths)
        )
    else:
        widths = (6, 0, 3, 1, 6, 2, 6, 5)
        lengths = (1291, 0, 257, 69, 134, 31, 4100, 264)
        floors = (0, 0, 192, 0, 7, 0, 3971, 153)
    param = Csa2Param(
        q_lens=widths,
        kv_lens=lengths,
        swa_floors=floors,
        padded_tokens=tokens - sum(widths),
        page_records=256 // ratio,
        compress_ratio=ratio,
        has_dropped_slots=False,
        has_stale_slots=False,
        plants=tuple(Plant(t, 5, RECORD_PEAK) for t in peak_tokens),
    )
    case = make_csa2_case(param)
    swa, starts, positions, rope, meta, bounds = compact_inputs(case, floors)

    def window(layer):
        return (
            swa,
            None,
            starts,
            positions,
            jnp.asarray(layer.sink),
            rope,
            meta,
            bounds,
        )

    selection = case.selection
    used, _ = used_slots(case)
    ids = np.where(used, selection.topk_indices, -1)
    # The scheduler can leave arbitrary indices beyond the live prefix.
    ids[starts[-1] :] = 0
    main = jnp.asarray(selection.record_cache.reshape(-1, RECORD_WORDS))
    output, words, scales, counts = verify.gather_attend(
        jnp.asarray(case.q),
        main,
        None,
        jnp.asarray(selection.record_scales),
        None,
        jnp.asarray(ids),
        jnp.asarray(selection.block_table),
        starts,
        *window(case),
        param.page_records,
        BASE_SWA_PAGE_SIZE,
        ratio,
        SM_SCALE,
        False,
        6,
    )
    assert words.shape == (tokens, MAX_TOP_K, RECORD_WORDS)
    assert words.dtype == jnp.int32 and scales.dtype == jnp.float32
    assert scales.shape == (tokens, MAX_TOP_K)
    assert counts.shape == (tokens,) and counts.dtype == jnp.int32
    np.testing.assert_array_equal(np.asarray(counts), used.sum(axis=1))
    check_gathered(case, np.asarray(words), np.asarray(scales))
    assert not np.asarray(words)[~used].any()
    assert not np.asarray(scales)[~used].any()
    expected = csa2_reference(case)
    check_output(case, output, expected)
    if peak_tokens:
        # A replay uses the same row maximum and BF16 weights as the
        # general path. Require equality for the whole replayed run, not
        # just the planted head. Other runs round at a different origin.
        original = run(case, selection=selection_operands(case))
        check_output(case, output, original)
        replayed = np.repeat(
            np.isin(np.asarray(starts[:-1]), peak_tokens), widths
        )
        exact = np.pad(
            replayed, (0, tokens - len(replayed)), constant_values=True
        )
        np.testing.assert_array_equal(
            np.asarray(output)[exact], np.asarray(original)[exact]
        )
    else:
        check_output(case, output, round_to_output(expected))

    later = case if peak_tokens else next_layer(case, param.seed)
    reuse = verify.attend(
        jnp.asarray(later.q),
        words,
        scales,
        *window(later),
        counts,
        BASE_SWA_PAGE_SIZE,
        ratio,
        SM_SCALE,
        False,
        6,
    )
    if peak_tokens:
        np.testing.assert_array_equal(np.asarray(reuse), np.asarray(output))
    else:
        check_output(later, reuse, round_to_output(csa2_reference(later)))


@pytest.mark.parametrize("page_size", [128, 256])
@pytest.mark.parametrize("tokens", [16, 48, 96])
def test_csa2_verify_gather_prefixes(page_size, tokens):
    """Mask individual lanes, whole vectors and the padded query suffix."""
    counts = np.array(
        [0, 1, 15, 16, 17, 127, 128, 129, 255, 256, 257, 511, 512, 0, 0, 0],
        np.int32,
    )
    if tokens == 16:
        widths = (0, 6) + (0,) * 6 + (5,) + (0,) * 6 + (2,)
        page_count = 129
    elif tokens == 48:
        # A shared page table with a partially filled final request tile.
        widths = (0, 2, 0, 3, 5, 1, 0, 6, 1)
        page_count = 513
    else:
        # A worker crosses a request boundary, wraps its ring twice and
        # retires a mix of live and padded chunks. Skip empty table rows.
        widths = (2, 0, 1, 4, 0, 6, 2, 1, 5, 0, 3, 4, 6, 1, 0, 2, 5, 0, 2)
        page_count = 641
    counts = np.resize(counts, tokens)
    counts[sum(widths) :] = 0
    starts = np.cumsum((0, *widths), dtype=np.int32)
    requests = np.repeat(np.arange(len(widths)), widths)
    # The final page is in a later table tile. Reverse logical IDs so
    # even a one-element prefix must read it.
    pages = (
        np.arange(len(widths) * page_count, dtype=np.int32).reshape(
            len(widths), page_count
        )
        % 19
    )
    slots = np.arange(MAX_TOP_K, dtype=np.int32)
    stride = 1 if tokens == 16 else page_count * page_size // MAX_TOP_K
    ids = (page_count * page_size - 1) - slots * stride
    selected = np.where(slots < counts[:, None], ids, -1)
    selected[len(requests) :] = 0
    scales = np.arange(1, 19 * page_size + 1, dtype=np.float32)
    cache = np.arange(scales.size * RECORD_WORDS, dtype=np.int32).reshape(
        -1, RECORD_WORDS
    )
    words, values, sizes = verify.gather_verified(
        jnp.asarray(cache),
        jnp.asarray(scales),
        jnp.asarray(selected),
        jnp.asarray(pages),
        jnp.asarray(starts),
        page_size,
    )
    active = slots < counts[:, None]
    rows = (
        pages[requests[:, None], ids // page_size] * page_size + ids % page_size
    )
    used = rows[active[: len(requests)]]
    np.testing.assert_array_equal(np.asarray(sizes), counts)
    np.testing.assert_array_equal(np.asarray(words)[active], cache[used])
    np.testing.assert_array_equal(np.asarray(values)[active], scales[used])
    assert not np.asarray(words)[~active].any()
    assert not np.asarray(values)[~active].any()


def test_csa2_verify_scale_runs():
    """Revisit a line, cross a vector and reuse the same ring slot."""
    page_size = 128
    tokens = 48
    widths = (6, 4, 0, 6, 6, 6, 6, 6)
    starts = np.cumsum((0, *widths), dtype=np.int32)
    requests = np.repeat(np.arange(len(widths)), widths)
    pages = np.arange(32, dtype=np.int32).reshape(8, 4)[:, ::-1].copy()
    # Reverse and repeat offsets in each line. A run crosses lanes 15/16;
    # a new line later returns to the earlier one in the same vector.
    pattern = np.arange(32, dtype=np.int32)
    pattern[:8] = [7, 2, 1, 2, 8, 5, 0, 9]
    pattern[12:19] = [24, 16, 17, 22, 20, 16, 31]
    slot = np.arange(MAX_TOP_K, dtype=np.int32)
    row = np.arange(tokens, dtype=np.int32)[:, None]
    ids = (row * page_size + (slot // 32) * 32 + pattern[slot % 32]) % MAX_TOP_K
    counts = np.where(row < starts[-1], MAX_TOP_K - row % 17, 0)
    valid = slot < counts
    selected = np.where(valid, ids, -1)
    selected[starts[-1] :] = 0
    # The unused tail must not change the addressing of complete pages.
    scales = np.arange(pages.size * page_size + 3, dtype=np.float32) + 1
    cache = np.zeros((scales.size, RECORD_WORDS), np.int32)
    _, values, sizes = verify.gather_verified(
        jnp.asarray(cache),
        jnp.asarray(scales),
        jnp.asarray(selected),
        jnp.asarray(pages),
        jnp.asarray(starts),
        page_size,
    )
    active = ids[: starts[-1]]
    physical = pages[requests[:, None], active // page_size] * page_size
    expected = np.zeros_like(selected, dtype=np.float32)
    expected[: starts[-1]] = scales[physical + active % page_size]
    np.testing.assert_array_equal(np.asarray(sizes), counts[:, 0])
    np.testing.assert_array_equal(
        np.asarray(values), np.where(valid, expected, 0)
    )


def test_csa2_verify_key_lifetime():
    """A decoded tile can be reloaded for QK as well as read by the next PV."""
    batch, width, ratio = 16, verify.VERIFY_WIDTH, 2
    tokens = batch * width
    case = make_csa2_case(
        Csa2Param(
            q_lens=(width,) * batch,
            kv_lens=(ratio * MAX_TOP_K + width,) * batch,
            compress_ratio=ratio,
            padded_tokens=0,
            has_dropped_slots=False,
            has_stale_slots=False,
        )
    )
    swa, starts, positions, rope, meta, bounds = compact_inputs(
        case, (0,) * batch
    )
    selection = case.selection
    page_size = selection.record_cache.shape[1]
    indices = np.arange(MAX_TOP_K)
    pages = selection.block_table[:, indices // page_size]
    physical = pages * page_size + indices % page_size

    # Consecutive requests have different keys. Within a request every
    # slot sees exactly the same Q, KV, zero window and identity rotation.
    def repeat(rows):
        return jnp.asarray(np.repeat(rows, width, axis=0))

    output = verify.attend(
        repeat(case.q[::width]),
        repeat(selection.record_cache.reshape(-1, RECORD_WORDS)[physical]),
        repeat(selection.record_scales[physical]),
        jnp.zeros_like(swa),
        None,
        starts,
        positions,
        jnp.full_like(jnp.asarray(case.sink), -jnp.inf),
        jnp.zeros_like(rope).at[:, : rope.shape[1] // 2].set(1),
        meta,
        bounds,
        jnp.full((tokens,), MAX_TOP_K, jnp.int32),
        BASE_SWA_PAGE_SIZE,
        ratio,
        SM_SCALE,
        False,
        width,
    )
    values = np.asarray(output)
    assert np.isfinite(values).all()
    assert not np.array_equal(values[0], values[width])
    np.testing.assert_array_equal(
        values, np.repeat(values[::width], width, axis=0)
    )


def test_csa2_verify_denominator_range():
    den = jnp.array(
        [0, 0.249, 0.25, 0.72, 1, DEN_HIGH, 2 * DEN_HIGH, jnp.inf, jnp.nan],
        jnp.float32,
    )
    np.testing.assert_array_equal(
        denominator_in_range(1.0 / den, verify_main=True),
        [False, False, True, True, True, True, False, False, False],
    )


@pytest.mark.parametrize("tokens", [16, 96])
@pytest.mark.parametrize("mode", ["record_peak", "low_keys", "infinite_sink"])
def test_csa2_verify_recompute(tokens, mode):
    """Check both ends of the exponent range for two bucket sizes."""
    heads, dim = 64, 512
    width = verify.VERIFY_WIDTH
    batch = (tokens + width - 1) // width
    live = tokens - 2
    # A query of +/-8 against ones gives a logit of +/-181. With a
    # zero window the record can overflow. With all keys equal to one
    # and no sink, every exp can underflow while the answer is still one.
    # Head 9 * lane selects a distinct head tile and sublane per overflow.
    peaks = np.zeros((tokens, heads), dtype=bool)
    if tokens == 16:
        # Replay both full and partial runs in a small bucket.
        rows = (0, 1, 2, 3, 4, 5, 12, 13)
    else:
        # Cover every flag slot once across two flag blocks.
        rows = tuple(
            step * width + lane % width
            for lane, step in enumerate((0, 9, 2, 11, 4, 13, 6, 15))
        )
    for lane, row in enumerate(rows):
        peaks[row, 9 * lane] = True
    magnitude = -8 if mode == "low_keys" else 8
    q = jnp.broadcast_to(
        jnp.asarray(peaks, jnp.bfloat16)[:, :, None] * magnitude,
        (tokens, heads, dim),
    )
    if mode == "record_peak":
        word = 0
        sink = jnp.zeros(heads, jnp.float32)
        expected = np.where(peaks, 1.0, 1.0 / (SWA_WINDOW + 2))
    else:
        word = 0x3F803F80  # Two BF16 ones.
        sink = jnp.full((heads,), -jnp.inf, jnp.float32)
        expected = np.ones((tokens, heads))
        if mode == "infinite_sink":
            sink = sink.at[0].set(jnp.inf)
            expected[:, 0] = 0
    words = jnp.zeros((tokens, MAX_TOP_K, RECORD_WORDS), jnp.int32)
    # FP8 E4M3FN encodes 1 as 0x38 in all four byte planes.
    words = words.at[:, 0].set(0x38383838)
    scales = jnp.zeros((tokens, MAX_TOP_K), jnp.float32).at[:, 0].set(1)
    starts = jnp.minimum(jnp.arange(batch + 1) * width, live)
    positions = SWA_WINDOW - 1 + jnp.arange(tokens) % width
    metadata = jnp.tile(jnp.array([0, 0, 0, 1, 2, 0, 0], jnp.int32), (batch, 1))
    out = verify.attend(
        q,
        words,
        scales,
        jnp.full((8 * BASE_SWA_PAGE_SIZE, RECORD_WORDS), word, jnp.int32),
        None,
        starts.astype(jnp.int32),
        positions.astype(jnp.int32),
        sink,
        jnp.zeros((tokens, 64), jnp.float32).at[:, :32].set(1),
        metadata,
        jnp.zeros((batch, 2), jnp.int32),
        (jnp.arange(tokens) < live).astype(jnp.int32),
        BASE_SWA_PAGE_SIZE,
        2,
        SM_SCALE,
        False,
        width,
    )
    expected = expected.astype(jnp.bfloat16)
    expected[live:] = 0
    np.testing.assert_array_equal(
        np.asarray(out), np.broadcast_to(expected[:, :, None], q.shape)
    )


@pytest.mark.parametrize(
    "tokens,widths,lengths",
    [
        (16, (6, 0, 6, 1), (134, 0, 8194, 130)),
        # A four-page window cut on both ends, then a single valid token.
        (16, (6, 1, 6, 1), (196, 1, 192, 130)),
        # Wrap the output ring with one live query per request.
        (16, (1,) * 16, (1, 64, 128, 129, 191, 192, 193, 257) * 2),
        (32, STRADDLING_WIDTHS, STRADDLING_LENGTHS),
        (48, (0, 6, 0, 0), (0, 255, 0, 0)),
        # Skip consecutive empty requests and split long runs across steps.
        (48, (0, 0, 7, 0, 0, 13, 0, 1), (0, 0, 134, 0, 0, 4097, 0, 258)),
        (96, (6,) * 15 + (2,), tuple(130 + i * 33 for i in range(16))),
    ],
)
def test_csa2_verify_swa(tokens, widths, lengths):
    check_verify_swa(tokens, widths, lengths, None)


@pytest.mark.parametrize("tokens", [16, 96])
@pytest.mark.parametrize("main", [False, True])
def test_csa2_verify_empty_prefix(tokens, main):
    """Poison rows before the floor, including empty queries in a shared run."""
    width, page = verify.VERIFY_WIDTH, BASE_SWA_PAGE_SIZE
    requests = tokens // width
    live = requests * width
    starts = np.minimum(np.arange(17, dtype=np.int32) * width, live)
    positions = np.zeros(tokens, np.int32)
    meta = np.zeros((16, 6), np.int32)
    bounds = np.zeros((16, 2), np.int32)
    window = np.full((4 * requests, page, 512), 0x7FC0, np.uint32)
    keys = np.zeros(tokens, np.int32)
    for request in range(requests):
        rows = slice(request * width, (request + 1) * width)
        # Cross the page boundary at 128. The first run sees no SWA
        # rows and the second sees just one, in its last query.
        first = 126 + request
        end = first + width
        floor = end - request % width
        positions[rows] = first + np.arange(width)
        meta[request, 1] = floor
        meta[request, 2:] = 4 * request + np.arange(4)
        bounds[request] = max(0, first + 1 - SWA_WINDOW), end
        offset = 4 * request * page
        window.reshape(-1, 512)[offset + floor : offset + end] = 0x3F80
        keys[rows] = np.maximum(positions[rows] + 1 - floor, 0) + int(main)
    packed = window[:, ::2] | (window[:, 1::2] << 16)
    pool = packed.view(np.int32).reshape(-1, RECORD_WORDS)
    q = jnp.zeros((tokens, 64, 512), jnp.bfloat16)
    operands = (
        jnp.asarray(pool),
        None,
        jnp.asarray(starts),
        jnp.asarray(positions),
        jnp.zeros(64, jnp.float32),
        jnp.zeros((tokens, 64), jnp.float32).at[:, :32].set(1),
        jnp.asarray(meta),
        jnp.asarray(bounds),
    )
    if main:
        words = jnp.zeros((tokens, MAX_TOP_K, RECORD_WORDS), jnp.int32)
        words = words.at[:live, 0].set(0x38383838)
        scales = jnp.zeros((tokens, MAX_TOP_K), jnp.float32).at[:live, 0].set(1)
        counts = (jnp.arange(tokens) < live).astype(jnp.int32)
        out = verify.attend(
            q, words, scales, *operands, counts, page, 2, SM_SCALE, False, width
        )
    else:
        out = verify.attend_swa(q, *operands, page, SM_SCALE, False, width)
    # Zero logits give each unit-valued key and the zero-valued sink
    # the same weight.
    expected = (keys / (keys + 1)).astype(jnp.bfloat16)
    np.testing.assert_array_equal(
        np.asarray(out), np.broadcast_to(expected[:, None, None], q.shape)
    )


def test_csa2_verify_swa_floors():
    # Include a floor that stops clipping mid-run, a window crossing the
    # 128-lane wrap, and a run whose first query has no visible keys.
    check_verify_swa(
        48,
        (6,) * 8,
        (256, 196, 192, 65, 130, 320, 257, 1024),
        (126, 0, 187, 60, 4, 190, 129, 940),
    )


def check_verify_swa(tokens, widths, lengths, floors):
    param = Csa2Param(
        q_lens=widths,
        kv_lens=lengths,
        swa_floors=floors,
        padded_tokens=tokens - sum(widths),
        compress_ratio=0,
    )
    case = make_csa2_case(param)
    swa, starts, positions, rope, meta, bounds = compact_inputs(case, floors)

    def attend(starts, non_causal=False):
        window = (
            swa,
            None,
            starts,
            positions,
            jnp.asarray(case.sink),
            rope,
            meta,
            bounds,
        )
        return verify.attend_swa(
            jnp.asarray(case.q),
            *window,
            BASE_SWA_PAGE_SIZE,
            SM_SCALE,
            non_causal,
            verify.VERIFY_WIDTH,
        )

    check_output(case, attend(starts), round_to_output(csa2_reference(case)))
    assert not np.asarray(attend(jnp.zeros_like(starts))).any()
    with pytest.raises(ValueError, match="causal K5"):
        attend(starts, non_causal=True)
