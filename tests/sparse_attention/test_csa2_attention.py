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

"""CSA2 attention against the host reference of csa2_reference.py.

The grid is the DSA tests' LENGTH_CELLS at both compress ratios and both
top_k, the same batches without a selection, the dense MLA test's batch shapes
at ratio 2 (and sampled at ratios 0 and 1), and edge cells: tokens at the
window's edge, at page boundaries of both caches at several page sizes and at
511 to 513 visible records, head counts, empty requests, record_lens off the
ratio formula, a replay floor, block windows, the shared copy's plan limits
and calls the step rule gives every slot count in both layouts (with
records, through the gathered reuse test); and cells of logits far above or
below the sink and the other keys,
and cells of logits moved to other levels with their sinks, which always run.
Every case poisons what the attention must not read, and its padding rows
must come back 0. A call on gathered records matches the reference as the
selection call that gathered them does, for the same layer and for a later
one.

Cells on the contract's bounds always run: infinite sinks, tokens without a
key and a top_k off the gather's slot chunks. A prefill grid and a decode
grid, sampled under --subset, run the cases csa2_reference.py lays out for
them, each under its own tolerance.
"""

import dataclasses

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from flywheel_tpu.sparse_attention.csa2.attention import (
    Csa2Selection,
    csa2_attention,
)
from flywheel_tpu.sparse_attention.csa2.gather import MIN_PAGE_RECORDS
from flywheel_tpu.sparse_attention.csa2.kernels.attention import (
    DEN_HIGH,
    denominator_in_range,
)
from flywheel_tpu.sparse_attention.csa2.kernels.schedule import (
    MIN_TOKENS_PER_STEP,
    ONE_RUN,
    RECORD_SLOTS,
    TWO_RUNS,
    max_tokens_per_step,
    step_shape,
)
from tests.softmax_attention.mla.reference import (
    check_is_allclose,
    high_memory_marks,
)
from tests.sparse_attention.csa2_reference import (
    BASE_HEADS,
    BASE_PAGE_RECORDS,
    BASE_SWA_PAGE_SIZE,
    CONTRACT_PARAMS,
    DECODE_BATCH_PARAMS,
    DECODE_GRID_SM_SCALE,
    DECODE_HEADS_PARAM,
    EDGE_PARAMS,
    EMPTY_WINDOW_PARAMS,
    EXTREME_DECODE_UNPADDED,
    EXTREME_PARAMS,
    GAPPED_WINDOW_PARAMS,
    GATHERED_PARAMS,
    LARGE_CALL_PARAMS,
    LEVEL_PARAMS,
    MAX_TOP_K,
    MLA_PARAMS,
    MLA_RATIO_PARAMS,
    MODE_PARAMS,
    PREFILL_GRID_SM_SCALE,
    SELECTION_PARAMS,
    SHARED_PLAN_PARAMS,
    SLOT_CELLS,
    SLOT_PARAMS,
    SM_SCALE,
    SMALL_PAGES_LENS,
    SWA_ONLY_PARAMS,
    WINDOW_PARAMS,
    Csa2Case,
    Csa2Param,
    DecodeGridParam,
    PrefillGridParam,
    csa2_reference,
    decode_grid_params,
    draw_queries,
    draw_sinks,
    level_heads,
    make_csa2_case,
    make_decode_grid_case,
    make_prefill_grid_case,
    prefill_grid_params,
    round_to_output,
    token_positions,
)

if jax.default_backend() != "tpu":
    pytest.skip("CSA2 attention runs on TPU v7x only", allow_module_level=True)

# Note (david): the contract's bf16 tolerance, both sides rounded to bf16. Its
# rule, set before any CSA2 result, takes it because the baseline kernel meets
# it on this grid; it is never widened.
OUT_TOL = dict(abs_tol=8e-4, rel_tol=2.01 / 128, cos_diff_tol=5e-6)
# Note (david): the grids' own tolerances. Their cases hold what OUT_TOL's
# cells leave out: token rows of a few keys, and amplified records, whose
# large keys at comparable weights carry the rounding of P to bf16 into the
# output.
PREFILL_GRID_TOL = dict(abs_tol=8e-4, rel_tol=3.01 / 128, cos_diff_tol=1e-5)
AMPLIFIED_GRID_TOL = dict(abs_tol=1.0, rel_tol=1.0, cos_diff_tol=1e-5)
DECODE_GRID_TOL = dict(abs_tol=1e-3, rel_tol=2.01 / 128, cos_diff_tol=5e-6)
# Note (david): the quick checkpoint (pytest --subset) keeps the small edge
# and window cells of the base geometry and samples the rest: the big cells,
# ratio 1, the smaller top_k, other head counts, other page sizes, the MLA
# batches and, more sparsely, the MLA batches at ratios 0 and 1.
BIG_CELL_TOKENS = 8192
SUBSET_STRIDE = 4
GRID_SUBSET_STRIDE = 8
# Offsets a later layer's seed from its case's.
NEXT_LAYER_SEED = 1 << 16


def param_id(param: Csa2Param) -> str:
    if param.name is None:
        fields = [
            "q" + "_".join(map(str, param.q_lens)),
            "kv" + "_".join(map(str, param.kv_lens)),
        ]
    else:
        fields = [param.name]
    fields.append(f"r{param.compress_ratio}")
    if param.compress_ratio:
        fields += [f"k{param.top_k}", f"pr{param.page_records}"]
    fields += [f"h{param.num_heads}", f"ps{param.swa_page_size}"]
    if param.record_lens_ratio is not None:
        fields.append(f"lens{param.record_lens_ratio}")
    if param.swa_floors is not None:
        fields.append("floor")
    if param.is_block_window:
        fields.append("block")
    if param.token_windows is not None:
        fields.append("windows")
    return "-".join(fields)


def subset_stride(param: Csa2Param) -> int:
    """The --subset stride of param's cell, 1 for an always-run cell."""
    sampled = (
        sum(param.kv_lens) > BIG_CELL_TOKENS,
        param.compress_ratio == 1,
        param.compress_ratio > 0 and param.top_k != MAX_TOP_K,
        param.num_heads != BASE_HEADS,
        param.swa_page_size != BASE_SWA_PAGE_SIZE,
        param.compress_ratio > 0 and param.page_records != BASE_PAGE_RECORDS,
    )
    return SUBSET_STRIDE ** sum(sampled)


def grid(
    params: list[Csa2Param], sample: int = 1, is_always_run: bool = False
) -> list:
    """params as pytest params, marked high_memory and, unless always run,
    for the --subset sample (their stride times sample)."""
    cells = []
    for param in params:
        num_tokens = sum(param.q_lens) + param.padded_tokens
        marks = high_memory_marks(
            sum(param.kv_lens), num_tokens * param.num_heads
        )
        stride = subset_stride(param) * sample
        if stride > 1 and not is_always_run:
            marks.append(pytest.mark.subset_sample(stride))
        cells.append(pytest.param(param, id=param_id(param), marks=marks))
    return cells


def selection_operands(case: Csa2Case) -> Csa2Selection | None:
    if case.selection is None:
        return None
    return Csa2Selection(*case.selection.operands())


def run(case: Csa2Case, sm_scale: float = SM_SCALE, **kwargs):
    return csa2_attention(
        *case.operands(),
        sm_scale=sm_scale,
        swa_windows=case.windows_operand(),
        **kwargs,
    )


def check_output(case: Csa2Case, out, expected: np.ndarray) -> None:
    """Assert out has the case's shape, zero padding rows and expected's
    values, expected the reference rounded to bf16."""
    out = np.asarray(out)
    assert out.shape == case.q.shape and out.dtype == jnp.bfloat16, (
        out.shape,
        out.dtype,
    )
    padding = out[case.cu_q_lens[-1] :].astype(np.float32)
    assert (padding == 0).all(), "padding rows are not 0"
    assert check_is_allclose("out", out, expected, **OUT_TOL)


def check_reuse(case: Csa2Case, out, reused) -> None:
    """Assert the selection call's out and the gathered call's out both
    match the reference."""
    expected = round_to_output(csa2_reference(case))
    check_output(case, out, expected)
    check_output(case, reused, expected)


def next_layer(case: Csa2Case, seed: int) -> Csa2Case:
    """case with a later layer's q and sink: the same requests, caches and
    selection."""
    rng = np.random.default_rng(seed + NEXT_LAYER_SEED)
    num_tokens, num_heads, _ = case.q.shape
    is_token = token_positions(case.cu_q_lens, case.kv_lens, num_tokens) >= 0
    q = case.q.copy()
    q[is_token] = draw_queries(rng, int(is_token.sum()), num_heads)
    return dataclasses.replace(case, q=q, sink=draw_sinks(rng, num_heads))


@pytest.mark.parametrize(
    "param",
    grid(SELECTION_PARAMS + SWA_ONLY_PARAMS + EDGE_PARAMS + WINDOW_PARAMS)
    + grid(
        DECODE_BATCH_PARAMS
        + LARGE_CALL_PARAMS
        + EMPTY_WINDOW_PARAMS
        + GAPPED_WINDOW_PARAMS
        + SHARED_PLAN_PARAMS
        + CONTRACT_PARAMS
        + [param for param in SLOT_PARAMS if param.compress_ratio == 0],
        is_always_run=True,
    )
    + grid(MLA_PARAMS, SUBSET_STRIDE)
    + grid(MLA_RATIO_PARAMS, SUBSET_STRIDE**2),
)
def test_csa2_attention(param):
    case = make_csa2_case(param)
    out = run(case, selection=selection_operands(case))
    check_output(case, out, round_to_output(csa2_reference(case)))


def test_csa2_denominator_range():
    den = jnp.array(
        [0, 0.249, 0.25, 0.72, 1, DEN_HIGH, 2 * DEN_HIGH, jnp.inf, jnp.nan],
        jnp.float32,
    )
    np.testing.assert_array_equal(
        denominator_in_range(1.0 / den, zero_anchor=True),
        [False, False, True, True, True, True, False, False, False],
    )


@pytest.mark.parametrize("param", grid(EXTREME_PARAMS))
def test_csa2_attention_extreme_logits(param):
    """Logits far above or below the sink and the other keys. The planted
    (token, head) rows and all other rows also pass OUT_TOL apart, so that
    neither group's cos diff hides the other's errors."""
    case = make_csa2_case(param)
    out = np.asarray(run(case, selection=selection_operands(case)))
    expected = round_to_output(csa2_reference(case))
    check_output(case, out, expected)
    is_planted = np.zeros(out.shape[:2], bool)
    for extreme in param.plants:
        is_planted[extreme.token, extreme.head] = True
    for name, rows in (("planted", is_planted), ("other", ~is_planted)):
        assert check_is_allclose(name, out[rows], expected[rows], **OUT_TOL)


@pytest.mark.parametrize("param", grid(LEVEL_PARAMS, is_always_run=True))
def test_csa2_attention_logit_levels(param):
    """Each token's logits and sinks at its level heads moved by its level.
    Every level's rows also pass OUT_TOL on their own, so that no level's
    errors hide in another's cos diff."""
    case = make_csa2_case(param)
    out = np.asarray(run(case, selection=selection_operands(case)))
    expected = round_to_output(csa2_reference(case))
    check_output(case, out, expected)
    for token, level in enumerate(param.levels):
        rows = (token, level_heads(token))
        assert check_is_allclose(
            f"level {level}", out[rows], expected[rows], **OUT_TOL
        )


@pytest.mark.parametrize(
    "param",
    grid(GATHERED_PARAMS + [EXTREME_DECODE_UNPADDED])
    + grid(
        [DECODE_HEADS_PARAM]
        + [param for param in SLOT_PARAMS if param.compress_ratio > 0],
        is_always_run=True,
    ),
)
def test_csa2_gathered_reuse(param):
    """A call on gathered records against the selection call that gathered
    them, and a later layer's two calls on the same selection."""
    case = make_csa2_case(param)
    selection = selection_operands(case)
    out, gathered = run(case, selection=selection, return_gathered=True)
    check_reuse(case, out, run(case, gathered=gathered))
    layer = next_layer(case, param.seed)
    check_reuse(
        layer,
        run(layer, selection=selection),
        run(layer, gathered=gathered),
    )


def test_csa2_slot_cells_cover_step_shapes():
    """Each SLOT_CELLS call takes its step shape by the rule, and the cells
    take every slot count in both layouts at each of their head counts, with
    and without records."""
    covered = set()
    for cell in SLOT_CELLS:
        has_records = cell.compress_ratio > 0
        shape = step_shape(
            num_tokens=sum(cell.q_lens) + cell.padded_tokens,
            num_requests=len(cell.q_lens),
            num_heads=cell.num_heads,
            has_records=has_records,
        )
        assert shape == (cell.layout, cell.group), (cell, shape)
        covered.add((cell.num_heads, has_records, *shape))
    expected = {
        (heads, has_records, layout, group)
        for heads in {cell.num_heads for cell in SLOT_CELLS}
        for has_records in (False, True)
        for layout in (ONE_RUN, TWO_RUNS)
        for group in range(MIN_TOKENS_PER_STEP, max_tokens_per_step(heads) + 1)
    }
    assert covered == expected, expected - covered


def test_csa2_attention_no_tokens():
    """A selection call of no tokens returns an empty out and an empty
    Csa2Gathered, and a call on it or without records an empty out."""
    case = make_csa2_case(
        Csa2Param((0,), (BASE_SWA_PAGE_SIZE,), padded_tokens=0)
    )
    out, gathered = run(
        case, selection=selection_operands(case), return_gathered=True
    )
    assert out.shape == case.q.shape, out.shape
    assert gathered.keys.shape[0] == 0 and gathered.scales.shape == (0,)
    for out in (run(case, gathered=gathered), run(case)):
        assert out.shape == case.q.shape, out.shape


def test_csa2_attention_rejects_small_pages():
    """page_records below the SparseCore copy granule fails fast."""
    case = make_csa2_case(
        Csa2Param(*SMALL_PAGES_LENS, page_records=MIN_PAGE_RECORDS // 2)
    )
    with pytest.raises(ValueError, match="page_records"):
        run(case, selection=selection_operands(case))


def test_csa2_attention_rejects_wide_selection():
    """A top_k past the record slots a token attends fails fast."""
    case = make_csa2_case(Csa2Param(*SMALL_PAGES_LENS))
    wide = case.selection._replace(
        topk_indices=np.zeros((case.q.shape[0], RECORD_SLOTS + 1), np.int32)
    )
    with pytest.raises(NotImplementedError, match="top_k"):
        run(case, selection=Csa2Selection(*wide.operands()))


def flag_suffix(flags: dict[str, bool]) -> str:
    return "".join(f"-{name}" for name, is_set in flags.items() if is_set)


def prefill_grid_id(param: PrefillGridParam) -> str:
    return (
        f"{param.seed}-q{param.s_q}-kv{param.s_kv}-k{param.topk}-h{param.h_q}"
        + flag_suffix({
            "invalid": param.is_all_indices_invalid,
            "sink": param.has_sink,
            "len": param.has_topk_length,
            "amp": param.is_amplified,
            "noref": not param.has_reference,
        })
    )


def decode_grid_id(param: DecodeGridParam) -> str:
    extra = ""
    if param.extra_topk is not None:
        extra = (
            f"-xsk{param.extra_s_k}-xk{param.extra_topk}"
            f"-xbs{param.extra_block_size}"
        )
    return (
        f"{param.seed}-b{param.b}-q{param.s_q}-sk{param.s_k}-k{param.topk}"
        f"-bs{param.block_size}{extra}-h{param.h_q}"
        + flag_suffix({
            "varlen": param.is_varlen,
            "zero": param.has_zero_seqlen_k,
            "invalid": param.is_all_indices_invalid,
            "sink": param.has_sink,
            "len": param.has_topk_length,
            "xlen": param.has_extra_topk_length,
        })
    )


def grid_cases(params: list, make_id, sizes) -> list:
    """Grid params as pytest params, marked for the --subset sample and
    high_memory by sizes(param), its (cached rows, tokens)."""
    cases = []
    for param in params:
        num_keys, num_tokens = sizes(param)
        marks = high_memory_marks(num_keys, num_tokens * param.h_q)
        marks.append(pytest.mark.subset_sample(GRID_SUBSET_STRIDE))
        cases.append(pytest.param(param, id=make_id(param), marks=marks))
    return cases


def check_grid_case(
    case: Csa2Case, sm_scale: float, tolerance: dict | None
) -> None:
    """A grid case's out against the reference within tolerance; without
    one, finite."""
    out = np.asarray(run(case, sm_scale, selection=selection_operands(case)))
    assert out.shape == case.q.shape and out.dtype == jnp.bfloat16
    if tolerance is None:
        assert np.isfinite(out.astype(np.float32)).all()
        return
    expected = round_to_output(csa2_reference(case, sm_scale=sm_scale))
    assert check_is_allclose("out", out, expected, **tolerance)


@pytest.mark.parametrize(
    "param",
    grid_cases(
        prefill_grid_params(), prefill_grid_id, lambda p: (p.s_kv, p.s_q)
    ),
)
def test_csa2_attention_prefill_grid(param):
    """A request's tokens, each attending its indices among the records and
    the sink, attend as the reference."""
    tolerance = AMPLIFIED_GRID_TOL if param.is_amplified else PREFILL_GRID_TOL
    check_grid_case(
        make_prefill_grid_case(param),
        PREFILL_GRID_SM_SCALE,
        tolerance if param.has_reference else None,
    )


@pytest.mark.parametrize(
    "param",
    grid_cases(
        decode_grid_params(),
        decode_grid_id,
        lambda p: (p.b * (p.s_k + (p.extra_s_k or 0)), p.b * p.s_q),
    ),
)
def test_csa2_attention_decode_grid(param):
    """Decode tokens over a main cache as their SWA windows and an extra
    cache as their records attend as the reference."""
    check_grid_case(
        make_decode_grid_case(param), DECODE_GRID_SM_SCALE, DECODE_GRID_TOL
    )


@pytest.mark.parametrize("param", grid(MODE_PARAMS, is_always_run=True))
def test_csa2_attention_modes(param):
    """Calls whose requests may take different modes, at the mode
    thresholds: the selection call, and the gathered call of the same and a
    later layer on the rows the selection call wrote."""
    test_csa2_gathered_reuse(param)
