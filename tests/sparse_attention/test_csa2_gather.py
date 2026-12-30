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

"""CSA2 gather against the slot rule on the host: a used slot holds its
record's words and scale bit for bit; an unused slot, and every slot of a
padding row, holds scale 0 and words without an fp8 NaN byte.

The cells are the CSA2 attention test's cells with a selection, once per
distinct gather: both compress ratios and every top_k (each token takes the
op's RECORD_SLOTS slots, those past its top_k unused), tokens that see 511 to
513 records, several page sizes, record_lens off the ratio formula, empty
requests and the dense MLA test's batches; a top_k off the slot chunks,
which always runs; and some of them, and requests
of more pages than one table copy holds, on a block table only as wide as
their requests need. Prefill requests read their scales from the workers'
scale copies and the others through the scale stream. Every case poisons the
records no request owns and the table entries past the pages each request
owns, its 4096-column table serves a 1M-token context, and each chunk's
gather runs after a poison of the SparseCore VMEM, its first token traced.

Calls at the edges of the shared copy's rule (a request at the copy's
capacity and one past it, one at the reads threshold and one below it,
requests that fit alone but not together, a prefill request among decode
ones) check each gather call's plan against the rule on the host, and the
attention's output and gathered records with every request that fits
planned and with none bit for bit.
"""

import functools

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.experimental.pallas import tpu as pltpu

from flywheel_tpu.sparse_attention.common.gather import CHUNK_EMPTY_TOKENS
from flywheel_tpu.sparse_attention.csa2 import attention as attention_module
from flywheel_tpu.sparse_attention.csa2 import gather as csa2_gather
from flywheel_tpu.sparse_attention.csa2.attention import (
    chunk_tokens as attention_chunk_tokens,
    csa2_attention,
)
from flywheel_tpu.sparse_attention.csa2.gather import (
    MAX_SHARED_REQUESTS,
    PLAN_ENTRY_WORDS,
    PLAN_OFFSET,
    RECORD_WORDS,
    Csa2Selection,
    gather_chunk,
    gather_operands,
    shared_records,
)
from flywheel_tpu.sparse_attention.csa2.kernels.schedule import RECORD_SLOTS
from flywheel_tpu.sparse_attention.dsa.sparse_mla import chunk_starts
from tests.softmax_attention.mla.reference import cdiv
from tests.sparse_attention.csa2_reference import (
    BASE_PAGE_RECORDS,
    EDGE_PARAMS,
    MAX_TOP_K,
    MLA_PARAMS,
    RECORD_TABLE_COLUMNS,
    SELECTION_PARAMS,
    TOP_K_PARAMS,
    SM_SCALE,
    WINDOW_PARAMS,
    Csa2Case,
    Csa2Param,
    make_csa2_case,
    token_positions,
)
from tests.sparse_attention.test_dsa_sparse_mla import poison_sparse_core_vmem

if jax.default_backend() != "tpu":
    pytest.skip("the CSA2 gather needs a SparseCore", allow_module_level=True)

# Tokens a gather call takes.
CHUNK_TOKENS = 64
# Note (david): the quick checkpoint (pytest --subset) keeps the small cells
# of the base geometry and samples the big cells, ratio 1, the smaller top_k,
# other page sizes and the MLA batches.
BIG_CELL_TOKENS = 8192
SUBSET_STRIDE = 4
# Note (david): requests of more record pages than one table copy holds (141
# and 129 pages of 64 records, MAX_TABLE_PIECE 128), whose table width is no
# multiple of the copy: decode tokens that see a request's last page through
# the cache, and a prefill whose tokens cross page 128 through the scale
# copy.
LONG_REQUEST_PARAM = Csa2Param(
    (3, 65), (9000, 8225), compress_ratio=1, page_records=64
)
# Every byte with these bits set is NaN in float8_e4m3fn (S.1111.111).
FP8_NAN_BITS = 0x7F
# Note (david): the shared-copy cells, built from the rule's constants at
# import (a test may force the rule; the cells stay those of the real one):
# their requests' tokens read twice the reads the rule asks for, but at the
# threshold; a mixed cell's decode requests sit around its prefill one,
# which reads more for its tokens of no record.
SHARED_CELLS = ("capacity_edge", "threshold", "budget", "mixed_middle")
DESIGN_SHARED_READS = csa2_gather.MIN_SHARED_READS
READS_MARGIN = 2
MIXED_READS_MARGIN = 4
MIXED_RECORDS = 2048
THRESHOLD_RECORDS = 256
MIXED_DECODE_REQUESTS = 3
MIXED_ZERO_STRIDE = 5
BUDGET_REQUESTS = 3


def param_id(param: Csa2Param) -> str:
    if param.name is None:
        fields = [
            "q" + "_".join(map(str, param.q_lens)),
            "kv" + "_".join(map(str, param.kv_lens)),
        ]
    else:
        fields = [param.name]
    fields += [
        f"r{param.compress_ratio}",
        f"k{param.top_k}",
        f"pr{param.page_records}",
    ]
    if param.record_lens_ratio is not None:
        fields.append(f"lens{param.record_lens_ratio}")
    return "-".join(fields)


def subset_stride(param: Csa2Param) -> int:
    """The --subset stride of param's cell, 1 for an always-run cell."""
    sampled = (
        sum(param.kv_lens) > BIG_CELL_TOKENS,
        param.compress_ratio == 1,
        param.top_k != MAX_TOP_K,
        param.page_records != BASE_PAGE_RECORDS,
        param.name is not None,
    )
    return SUBSET_STRIDE ** sum(sampled)


def grid(params: list[Csa2Param], is_always_run: bool = False) -> list:
    """The params with a selection as pytest params, one per id (the
    fields the gather reads), marked for the --subset sample unless always
    run."""
    cells = {}
    for param in params:
        if param.compress_ratio == 0 or param_id(param) in cells:
            continue
        stride = 1 if is_always_run else subset_stride(param)
        marks = [pytest.mark.subset_sample(stride)] if stride > 1 else []
        cells[param_id(param)] = pytest.param(
            param, id=param_id(param), marks=marks
        )
    return list(cells.values())


@functools.partial(jax.jit, static_argnames=("chunk_tokens", "sampled"))
def gather_in_chunks(
    selection, cu_q_lens, kv_lens, *, chunk_tokens: int, sampled: bool = False
):
    """Every token's gathered (words, scales), chunk after chunk of
    chunk_tokens tokens, each chunk's gather after a poison of the
    SparseCore VMEM."""
    operands = gather_operands(
        selection, cu_q_lens, kv_lens, chunk_tokens, sampled=sampled
    )
    num_tokens = selection.topk_indices.shape[0]
    words, scales, num_covered = [], [], 0
    for first in chunk_starts(num_tokens, chunk_tokens):
        first_token = first + poison_sparse_core_vmem()[0]
        chunk_words, chunk_scales = gather_chunk(operands, first_token)
        # Note (david): the last chunk ends at the call's end, so it starts
        # among tokens the chunk before covers.
        skipped = (num_covered - first) * operands.num_slots
        words.append(chunk_words[skipped:])
        scales.append(chunk_scales[skipped:])
        num_covered = first + chunk_tokens
    return jnp.concatenate(words), jnp.concatenate(scales)


def used_slots(case: Csa2Case) -> tuple[np.ndarray, np.ndarray]:
    """(is_used, rows), (T, K) each: whether each gathered slot is used, and
    a used slot's record row in the flat record cache."""
    selection = case.selection
    num_tokens, top_k = selection.topk_indices.shape
    num_slots = RECORD_SLOTS
    positions = token_positions(case.cu_q_lens, case.kv_lens, num_tokens)
    record_lens = np.where(positions >= 0, selection.record_lens, 0)
    ids = np.full((num_tokens, num_slots), -1, np.int64)
    ids[:, :top_k] = selection.topk_indices
    is_used = (
        (np.arange(num_slots) < np.minimum(top_k, record_lens)[:, None])
        & (ids >= 0)
        & (ids < record_lens[:, None])
    )
    request = np.searchsorted(case.cu_q_lens, np.arange(num_tokens), "right")
    request = np.minimum(request - 1, len(case.kv_lens) - 1)
    page_records = selection.record_cache.shape[1]
    record = np.where(is_used, ids, 0)
    pages = selection.block_table[request[:, None], record // page_records]
    rows = pages.astype(np.int64) * page_records + record % page_records
    return is_used, np.where(is_used, rows, 0)


def check_gathered(case: Csa2Case, words: np.ndarray, scales: np.ndarray):
    """Assert the gathered words and scales follow the slot rule."""
    is_used, rows = used_slots(case)
    words = words.reshape(*is_used.shape, RECORD_WORDS)
    scales = scales.reshape(is_used.shape)
    record_words = case.selection.record_cache.reshape(-1, RECORD_WORDS)
    record_scales = case.selection.record_scales
    used_rows = rows[is_used]
    np.testing.assert_array_equal(words[is_used], record_words[used_rows])
    np.testing.assert_array_equal(
        scales[is_used].view(np.int32), record_scales[used_rows].view(np.int32)
    )
    assert (scales[~is_used] == 0).all(), "an unused slot's scale is not 0"
    unused_bytes = words[~is_used].view(np.uint8)
    assert not (
        (unused_bytes & FP8_NAN_BITS) == FP8_NAN_BITS
    ).any(), "an unused slot's words hold an fp8 NaN"


def run_gather(case: Csa2Case, block_table: np.ndarray, chunk_tokens=None):
    """The case's gathered (words, scales) through block_table, in chunks
    of chunk_tokens tokens (by default up to CHUNK_TOKENS)."""
    num_tokens = case.selection.topk_indices.shape[0]
    selection = case.selection._replace(block_table=block_table)
    words, scales = gather_in_chunks(
        Csa2Selection(*selection.operands()),
        jnp.asarray(case.cu_q_lens),
        jnp.asarray(case.kv_lens),
        chunk_tokens=chunk_tokens or min(CHUNK_TOKENS, num_tokens),
    )
    return np.asarray(words), np.asarray(scales)


@pytest.mark.parametrize(
    "param",
    grid(SELECTION_PARAMS + EDGE_PARAMS + WINDOW_PARAMS + MLA_PARAMS)
    + grid(TOP_K_PARAMS, is_always_run=True),
)
def test_csa2_gather(param):
    case = make_csa2_case(param)
    check_gathered(case, *run_gather(case, case.selection.block_table))


@pytest.mark.parametrize("ratio", [1, 2])
def test_csa2_packed_reuse(ratio):
    """Short sparse runs keep the packed words, including holes and padding."""
    case = make_csa2_case(
        Csa2Param(
            (6,) * 15 + (2,),
            (2048,) * 16,
            padded_tokens=4,
            compress_ratio=ratio,
            page_records=256 // ratio,
        )
    )
    out, gathered = csa2_attention(
        *case.operands(),
        sm_scale=SM_SCALE,
        selection=Csa2Selection(*case.selection.operands()),
        return_gathered=True,
    )
    assert gathered.keys.dtype == jnp.int32
    check_gathered(case, np.asarray(gathered.keys), np.asarray(gathered.scales))
    reused = csa2_attention(
        *case.operands(), sm_scale=SM_SCALE, gathered=gathered
    )
    np.testing.assert_array_equal(out, reused)


def test_csa2_routed_gather_padding():
    """A masked-dense prefix must not shorten the following sparse request."""
    if pltpu.get_tpu_info().chip_version != pltpu.ChipVersion.TPU_7X:
        pytest.skip("Sampled prefill requires TPU7x")

    @jax.jit
    def padding(selection, starts, lengths, routes):
        tokens = selection.record_lens.shape[0]
        sampled = gather_operands(
            selection, starts, lengths, tokens, routes, sampled=True
        )
        chunk = attention_chunk_tokens(tokens)
        regular = gather_operands(selection, starts, lengths, chunk, routes)
        return jnp.stack([
            sampled.chunk_row(0)[CHUNK_EMPTY_TOKENS],
            *(
                regular.chunk_row(i)[CHUNK_EMPTY_TOKENS]
                for i in chunk_starts(tokens, chunk)
            ),
        ])

    case = make_csa2_case(
        Csa2Param(
            q_lens=(9, 513) + (0,) * 14,
            kv_lens=(256, 4096) + (0,) * 14,
            padded_tokens=2048 - 522,
        )
    )
    args = (
        Csa2Selection(*case.selection.operands()),
        case.cu_q_lens,
        case.kv_lens,
    )
    np.testing.assert_array_equal(
        padding(*args, attention_routes(case)), [2048 - 522, 0, 502, 512, 512]
    )
    np.testing.assert_array_equal(padding(*args, None), 0)


@pytest.mark.skipif(
    pltpu.get_tpu_info().chip_version != pltpu.ChipVersion.TPU_7X,
    reason="The sampled prefill ring is specific to TPU7x.",
)
def test_csa2_sampled_prefill():
    """Identical logical IDs in different requests, both scale paths,
    unused sample lanes and entire subcores with only padding."""
    param = Csa2Param(
        q_lens=(192, 0, 192, 128) + (0,) * 12,
        kv_lens=(63488, 0, 66048, 4096) + (0,) * 12,
        padded_tokens=2048 - 512,
        record_lens_zero_stride=137,
        top_k=385,
    )
    case = make_csa2_case(param)
    selection = case.selection._replace(
        block_table=case.selection.block_table[:, :768]
    )
    ids = selection.topk_indices
    ids[:512] = np.arange(param.top_k, dtype=np.int32)
    ids[:512, ::31] = -1
    ids[:512, 1::31] = selection.record_lens[:512, None]
    words, scales = gather_in_chunks(
        Csa2Selection(*selection.operands()),
        jnp.asarray(case.cu_q_lens),
        jnp.asarray(case.kv_lens),
        chunk_tokens=ids.shape[0],
        sampled=True,
    )
    check_gathered(case, np.asarray(words), np.asarray(scales))


@pytest.mark.parametrize(
    "param",
    grid([
        *(param for param in SELECTION_PARAMS if param.top_k == MAX_TOP_K),
        LONG_REQUEST_PARAM,
    ]),
)
def test_csa2_gather_narrow_table(param):
    """The gather through a block table only as wide as the most pages a
    request owns."""
    case = make_csa2_case(param)
    page_records = case.selection.record_cache.shape[1]
    owned = case.kv_lens // param.compress_ratio
    num_columns = cdiv(int(owned.max()), page_records)
    narrow_table = case.selection.block_table[:, :num_columns]
    check_gathered(case, *run_gather(case, narrow_table))


def shared_param(name: str) -> Csa2Param:
    """The shared-copy cell `name` (SHARED_CELLS) at ratio 2 (the threshold
    cell at ratio 1, whose tokens see few records each)."""
    reads = DESIGN_SHARED_READS
    page_records = BASE_PAGE_RECORDS
    capacity = shared_records(RECORD_TABLE_COLUMNS, page_records)

    def q_len(records, margin=READS_MARGIN):
        slots = min(records, MAX_TOP_K)
        return margin * cdiv(reads * records, slots)

    if name == "capacity_edge":
        records = (capacity, capacity + page_records)
        q_lens = (q_len(records[1]),) * len(records)
        return Csa2Param(q_lens, tuple(2 * r for r in records), name=name)
    if name == "threshold":
        # Note (david): a token of a request of at most MAX_TOP_K records may
        # read every record, so the rule asks for `reads` tokens.
        kv_lens = (2 * THRESHOLD_RECORDS,) * 2
        return Csa2Param((reads, reads - 1), kv_lens, name=name)
    if name == "budget":
        records = (capacity // page_records // 2 + 1) * page_records
        q_lens = (q_len(records),) * BUDGET_REQUESTS + (q_len(page_records),)
        kv_lens = (2 * records,) * BUDGET_REQUESTS + (2 * page_records,)
        return Csa2Param(q_lens, kv_lens, name=name)
    decode = (1,) * MIXED_DECODE_REQUESTS
    prefill = q_len(MIXED_RECORDS, MIXED_READS_MARGIN)
    return Csa2Param(
        decode + (prefill,) + decode,
        (2 * MIXED_RECORDS,) * (2 * MIXED_DECODE_REQUESTS + 1),
        name=name,
        record_lens_zero_stride=MIXED_ZERO_STRIDE,
    )


def expected_plans(case: Csa2Case, chunk_tokens: int) -> list[list[int]]:
    """Each gather call's planned requests by the rule, on the host: of the
    call's requests, in request order, those whose tokens may read
    MIN_SHARED_READS slots per record (each min(slots, records), records the
    most a token of the request sees), while their pages and the earlier
    ones' fit the copy, at most MAX_SHARED_REQUESTS; no plan in a call
    without the copy."""
    selection = case.selection
    num_tokens = selection.topk_indices.shape[0]
    cu_q_lens = case.cu_q_lens
    if not csa2_gather.has_shared_copy(num_tokens, len(case.kv_lens)):
        return []
    page_records = selection.record_cache.shape[1]
    capacity = shared_records(selection.block_table.shape[1], page_records)
    records = np.array([
        selection.record_lens[first:last].max(initial=0)
        for first, last in zip(cu_q_lens[:-1], cu_q_lens[1:])
    ])
    reads = np.diff(cu_q_lens) * np.minimum(records, RECORD_SLOTS)
    held = -(-records // page_records) * page_records
    is_candidate = (
        (records > 0)
        & (reads >= csa2_gather.MIN_SHARED_READS * records)
        & (held <= capacity)
    )
    plans = []
    for first in chunk_starts(num_tokens, chunk_tokens):
        planned, used_records = [], 0
        for r in np.flatnonzero(is_candidate):
            if (
                cu_q_lens[r] >= first + chunk_tokens
                or cu_q_lens[r + 1] <= first
            ):
                continue
            used_records += held[r]
            if used_records <= capacity and len(planned) < MAX_SHARED_REQUESTS:
                planned.append(int(r))
        plans.append(planned)
    return plans


@functools.partial(jax.jit, static_argnames="chunk_tokens")
def plan_rows(selection, cu_q_lens, kv_lens, routes, *, chunk_tokens: int):
    """The plan rows of a call's gather calls of chunk_tokens tokens, its
    requests routed by routes (None: all sparse)."""
    operands = gather_operands(
        selection, cu_q_lens, kv_lens, chunk_tokens, routes
    )
    return operands.token_meta[operands.num_tokens :]


def attention_routes(case: Csa2Case) -> jax.Array | None:
    """The routes the case's attention call takes by the op's rule as it
    stands, None when the call's shapes route no request."""
    num_requests = len(case.kv_lens)
    params = attention_module.call_params(
        case.q,
        num_requests,
        SM_SCALE,
        case.swa_windows,
        main=attention_module.MAIN_WORDS,
    )
    if not attention_module.has_masked_dense(
        case.selection.record_cache.shape[1],
        params.layout,
        params.num_tokens,
        num_requests,
    ):
        return None
    return attention_module.request_routes(
        jnp.asarray(case.cu_q_lens), jnp.asarray(case.selection.record_lens)
    )


def selection_plans(
    case: Csa2Case, chunk_tokens: int, routes=None
) -> list[list[int]]:
    """Each gather call's planned requests in the case's plan rows, its
    requests routed by routes (None: all sparse)."""
    rows = plan_rows(
        Csa2Selection(*case.selection.operands()),
        jnp.asarray(case.cu_q_lens),
        jnp.asarray(case.kv_lens),
        routes,
        chunk_tokens=chunk_tokens,
    )
    offsets = np.asarray(rows)[:, PLAN_OFFSET::PLAN_ENTRY_WORDS]
    width = case.selection.block_table.shape[1]
    return [[int(o) // width for o in row if o >= 0] for row in offsets]


@pytest.mark.parametrize("name", SHARED_CELLS)
def test_csa2_gather_shared_plan(name):
    """The shared copy's plans at the rule's edges, as the attention chunks
    the call, and the gathered slots."""
    case = make_csa2_case(shared_param(name))
    chunk = attention_chunk_tokens(case.selection.topk_indices.shape[0])
    assert selection_plans(case, chunk) == expected_plans(case, chunk)
    block_table = case.selection.block_table
    check_gathered(case, *run_gather(case, block_table, chunk_tokens=chunk))


def attend_planned(case: Csa2Case, monkeypatch, min_reads, has_copy=None):
    """(planned requests, out, keys, scales) of the case's attention call,
    real rows only, the rule at min_reads reads per record and, if given,
    the shared copy forced in (has_copy True) or left to has_shared_copy."""
    monkeypatch.setattr(csa2_gather, "MIN_SHARED_READS", min_reads)
    if has_copy is not None:
        monkeypatch.setattr(csa2_gather, "has_shared_copy", lambda *_: has_copy)
    # Note (david): the rule is read when a call traces.
    jax.clear_caches()
    out, gathered = csa2_attention(
        *case.operands(),
        sm_scale=SM_SCALE,
        selection=Csa2Selection(*case.selection.operands()),
        return_gathered=True,
    )
    chunk = attention_chunk_tokens(case.q.shape[0])
    plans = selection_plans(case, chunk, attention_routes(case))
    planned = sum(map(len, plans))
    monkeypatch.undo()
    jax.clear_caches()
    # Note (david): a padding row's gathered records are never written.
    num_tokens, num_real = case.q.shape[0], int(case.cu_q_lens[-1])
    values = [np.asarray(value) for value in (out, *gathered)]
    rows = [
        value[: value.shape[0] // num_tokens * num_real] for value in values
    ]
    return planned, *rows


def assert_bit_equal(name, actual, desired):
    np.testing.assert_array_equal(
        actual.view(np.uint8), desired.view(np.uint8), err_msg=name
    )


@pytest.mark.parametrize(
    "name", [name for name in SHARED_CELLS if name != "threshold"]
)
def test_csa2_shared_copy_bit_identical(name, monkeypatch):
    """The attention's output and gathered records of a call with every
    request whose pages fit planned: bit for bit those of the same kernel
    with no request planned, and those of the kernel without the shared
    copy on every used slot (an unused slot's words are the ring's
    leftovers, at scale 0)."""
    case = make_csa2_case(shared_param(name))
    never = float("inf")
    planned, *with_plan = attend_planned(case, monkeypatch, 0)
    empty, *without_plan = attend_planned(case, monkeypatch, never, True)
    none, *without_copy = attend_planned(case, monkeypatch, never)
    assert planned > 0 and empty == none == 0, (planned, empty, none)
    for name_of, value, same_kernel in zip(
        ("out", "keys", "scales"), with_plan, without_plan
    ):
        assert_bit_equal(name_of, value, same_kernel)
    out, keys, scales = with_plan
    out_none, keys_none, scales_none = without_copy
    assert_bit_equal("out", out, out_none)
    assert_bit_equal("scales", scales, scales_none)
    is_used = scales != 0
    assert_bit_equal("keys", keys[is_used], keys_none[is_used])
