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

"""dsa_attention_from_indices, each request in whatever mode the rule gives
it, against the reference sparse MLA with each token's selection as the
mask: on a prefill grid, a decode grid and a batch on the rule's
thresholds."""

import itertools
import random

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from flywheel_tpu.sparse_attention.dsa.attention import (
    dsa_attention_from_indices,
)
from flywheel_tpu.sparse_attention.dsa.kernels.gather import CHUNK_SLOTS
from flywheel_tpu.sparse_attention.dsa.routing import (
    MAX_MASKED_DENSE_KV_LEN_BY_HEADS_WITH_ACCUMULATORS,
    MAX_MASKED_DENSE_KV_LEN_WITH_UNION,
    MIN_MASKED_DENSE_Q_LEN,
    MIN_UNION_Q_LEN,
)
from tests.softmax_attention.mla.reference import SM_SCALE, check_is_allclose
from tests.sparse_attention.dsa_reference import (
    DECODE_GRID_SM_SCALE,
    LENGTH_CELLS,
    PADDED_TOKENS,
    PREFILL_GRID_SM_SCALE,
    TOP_KS,
    DecodeGridParam,
    DsaCase,
    DsaParam,
    PrefillGridParam,
    dsa_split_cache,
    make_decode_grid_case,
    make_dsa_case,
    make_prefill_grid_case,
    param_id,
    prefix_lens,
    sparse_mla_reference,
)

if jax.default_backend() != "tpu":
    pytest.skip("the DSA kernels need a SparseCore", allow_module_level=True)

# Note (david): test_dsa_sparse_mla's tolerances.
OUT_TOL = dict(abs_tol=1.8e-2, rel_tol=2.01 / 128, cos_diff_tol=5.5e-4)
# Note (david): amplified keys take the softmax far from its running max.
AMPLIFIED_OUT_TOL = dict(abs_tol=1.0, rel_tol=1.0, cos_diff_tol=5.5e-4)
GRID_SUBSET_STRIDE = 8

# The prefill grid: (s_kv, topk) of as many keys as slots, of keys past a page
# boundary, and of fewer keys than slots.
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
# (s_kv, topk) where some query blocks hold no valid index.
SPARSE_BLOCK_SHAPES = ((32, 2048), (64, 8192))
SPARSE_BLOCK_Q_LENS = (1, 1024)
# A chunk too long for the host reference.
LONG_CHUNK = (70000, 256, 256)
LARGE_Q_LEN = 4096
LARGE_TOPK = 640
LARGE_KV_LENS = (4096, 8192, 32768)

# The decode grid: (s_k, topk, block_size) of each cache.
DECODE_MAIN_CACHES = (
    (512, 64, 8),
    (512, 64, 256),
    (1024, 576, 8),
    (1024, 576, 64),
    (2046, 2048, 8),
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
DECODE_CORNER_CACHES = ((512, 64, 64), (650, 576, 64))
NO_EXTRA_CACHE = ((None, None, None),)
# Note (david): a group without an extra cache, then two with one, each group
# drawing its topk-length flags.
DECODE_GROUPS = (False, True, True)
DECODE_HEADS = (64, 128)
DECODE_BATCHES = (4, 74, 321)
DECODE_Q_LENS = (1, 3)
CORNER_BATCHES = (1, 74, 321)
CORNER_Q_LEN = 3
# A batch of this size without topk lengths also runs at fixed lengths.
FIXED_LENGTH_BATCH = 74
GRID_DRAW_SEED = 0
# The decode grid's last cases each run under this many seeds.
CASE_REPEATS = 2


def prefill_grid_cells() -> list[dict]:
    """The prefill grid's fields, in order."""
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
            has_topk_length=has_topk_length,
            is_amplified=is_amplified,
        )
        for h_q in PREFILL_HEADS
        for s_kv, topk in PREFILL_FEATURE_SHAPES
        for s_q in PREFILL_FEATURE_Q_LENS
        for has_topk_length in (False, True)
        for is_amplified in (False, True)
    ]
    cells += [
        dict(
            s_q=s_q,
            s_kv=s_kv,
            topk=topk,
            h_q=h_q,
            is_all_indices_invalid=True,
            has_topk_length=True,
            is_amplified=is_amplified,
        )
        for h_q in PREFILL_HEADS
        for s_q, s_kv, topk in ALL_INVALID_SHAPES
        for is_amplified in (False, True)
    ]
    cells += [
        dict(s_q=s_q, s_kv=s_kv, topk=topk, h_q=h_q, has_topk_length=True)
        for h_q in PREFILL_HEADS
        for s_kv, topk in SPARSE_BLOCK_SHAPES
        for s_q in SPARSE_BLOCK_Q_LENS
    ]
    s_q, s_kv, topk = LONG_CHUNK
    cells += [
        dict(
            s_q=s_q,
            s_kv=s_kv,
            topk=topk,
            h_q=h_q,
            has_topk_length=True,
            has_reference=False,
        )
        for h_q in PREFILL_HEADS
    ]
    cells += [
        dict(s_q=LARGE_Q_LEN, s_kv=s_kv, topk=LARGE_TOPK, h_q=h_q)
        for h_q in reversed(PREFILL_HEADS)
        for s_kv in LARGE_KV_LENS
    ]
    return cells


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


def decode_grid_cells() -> list[dict]:
    """The decode grid's fields, in order: each group's regular cases, then
    each group's corner cases, then the larger cases."""
    draws = random.Random(GRID_DRAW_SEED)
    regular, corner = [], []
    for has_extra in DECODE_GROUPS:
        for h_q in DECODE_HEADS:
            lengths = dict(
                has_topk_length=draws.choice([False, True]),
                has_extra_topk_length=(
                    draws.choice([False, True, True]) if has_extra else False
                ),
            )
            extras = DECODE_EXTRA_CACHES if has_extra else NO_EXTRA_CACHE
            for main, extra, b, s_q in itertools.product(
                DECODE_MAIN_CACHES, extras, DECODE_BATCHES, DECODE_Q_LENS
            ):
                for is_varlen in decode_varlens(b, **lengths):
                    # Note (david): one draw per case keeps the later
                    # groups' draws.
                    draws.randint(0, 1)
                    regular.append(
                        dict(
                            b=b,
                            h_q=h_q,
                            s_q=s_q,
                            is_varlen=is_varlen,
                            **decode_cache_fields(main, extra),
                            **lengths,
                        )
                    )
            extras = DECODE_CORNER_CACHES if has_extra else NO_EXTRA_CACHE
            for main, extra, b in itertools.product(
                DECODE_CORNER_CACHES, extras, CORNER_BATCHES
            ):
                for is_varlen, (is_invalid, has_zero) in itertools.product(
                    decode_varlens(b, **lengths),
                    itertools.product((True, False), repeat=2),
                ):
                    corner.append(
                        dict(
                            b=b,
                            h_q=h_q,
                            s_q=CORNER_Q_LEN,
                            is_varlen=is_varlen,
                            is_all_indices_invalid=is_invalid,
                            has_zero_seqlen_k=has_zero,
                            **decode_cache_fields(main, extra),
                            **lengths,
                        )
                    )
    # Note (david): an extra topk of 100 is no multiple of the slot chunk.
    partial_chunk = [
        dict(
            b=4,
            h_q=128,
            s_q=3,
            is_varlen=True,
            **decode_cache_fields((512, 128, 64), (512, 100, 64)),
        )
    ] * CASE_REPEATS
    large_batches = [
        dict(
            b=b,
            h_q=h_q,
            s_q=4,
            is_varlen=True,
            **decode_cache_fields((256, 128, 256), (2048, 512, 64)),
        )
        for _ in range(CASE_REPEATS)
        for h_q in DECODE_HEADS
        for b in (64, 128, 256, 512)
    ]
    long_query_rows = [
        dict(
            b=1,
            h_q=h_q,
            s_q=4096,
            is_varlen=False,
            **decode_cache_fields((4096, 128, 64), (4096, 512, 64)),
        )
        for h_q in DECODE_HEADS
        for _ in range(CASE_REPEATS)
    ]
    return regular + corner + partial_chunk + large_batches + long_query_rows


def flag_suffix(flags: dict[str, bool]) -> str:
    return "".join(f"-{name}" for name, is_set in flags.items() if is_set)


def prefill_grid_id(param: PrefillGridParam) -> str:
    return (
        f"{param.seed}-q{param.s_q}-kv{param.s_kv}-k{param.topk}-h{param.h_q}"
        + flag_suffix({
            "invalid": param.is_all_indices_invalid,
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
            "len": param.has_topk_length,
            "xlen": param.has_extra_topk_length,
        })
    )


def grid_test_params(param_type, cells, make_id) -> list:
    """The cells as pytest params of param_type, each seeded by its index;
    under --subset one in GRID_SUBSET_STRIDE runs."""
    params = []
    for seed, fields in enumerate(cells):
        param = param_type(seed=seed, **fields)
        params.append(
            pytest.param(
                param,
                id=make_id(param),
                marks=pytest.mark.subset_sample(GRID_SUBSET_STRIDE),
            )
        )
    return params


def check_attention(
    case: DsaCase,
    *,
    sm_scale: float,
    max_seqlen_k: int,
    max_seqlen_q: int | None,
    tolerance: dict,
    has_reference: bool = True,
) -> None:
    """dsa_attention_from_indices' out on case against the reference with
    each token's selection as mask; without has_reference, finite."""
    nope_cache, rope_cache = dsa_split_cache(case.kv_cache)
    out = dsa_attention_from_indices(
        jnp.asarray(case.q_nope),
        jnp.asarray(case.q_pe),
        jnp.asarray(nope_cache),
        jnp.asarray(rope_cache),
        jnp.asarray(case.topk_indices),
        jnp.asarray(case.cu_q_lens),
        jnp.asarray(case.kv_lens),
        jnp.asarray(case.block_table),
        max_seqlen_k=max_seqlen_k,
        sm_scale=sm_scale,
        kv_scale=jnp.float32(case.kv_scale),
        max_seqlen_q=max_seqlen_q,
    )
    if has_reference:
        out_ref, _ = sparse_mla_reference(case, sm_scale=sm_scale)
        assert check_is_allclose(
            "out", out, out_ref.astype(jnp.bfloat16), **tolerance
        )
    else:
        assert np.isfinite(np.asarray(out, np.float32)).all()


def cache_capacity(case: DsaCase) -> int:
    """Positions a request's block_table row holds, a bound on kv_lens."""
    return case.block_table.shape[1] * case.kv_cache.shape[1]


@pytest.mark.parametrize(
    "param",
    grid_test_params(PrefillGridParam, prefill_grid_cells(), prefill_grid_id),
)
def test_dsa_attention_prefill_grid(param):
    """A chunk of queries after a prefix of keys, each query's indices among
    the keys, attends as the reference."""
    case = make_prefill_grid_case(param)
    tolerance = AMPLIFIED_OUT_TOL if param.is_amplified else OUT_TOL
    check_attention(
        case,
        sm_scale=PREFILL_GRID_SM_SCALE,
        max_seqlen_k=cache_capacity(case),
        max_seqlen_q=param.s_q,
        tolerance=tolerance,
        has_reference=param.has_reference,
    )


@pytest.mark.parametrize(
    "param",
    grid_test_params(DecodeGridParam, decode_grid_cells(), decode_grid_id),
)
def test_dsa_attention_decode_grid(param):
    """Decode queries over a main and an extra cache, each query's indices
    among both, attend as the reference."""
    case = make_decode_grid_case(param)
    check_attention(
        case,
        sm_scale=DECODE_GRID_SM_SCALE,
        max_seqlen_k=cache_capacity(case),
        max_seqlen_q=1,
        tolerance=OUT_TOL,
    )


# Note (david): a batch on the rule's thresholds: a request under
# MIN_UNION_Q_LEN tokens, one of MIN_MASKED_DENSE_Q_LEN tokens and one of a
# token fewer, both at the masked-dense bound next to the union mode or at the
# heads' own bound if lower, and one of many tokens past that bound. The three
# modes meet at 64 heads; sparse and masked-dense meet at the other head
# counts, which have no union mode.
HEADS = (16, 32, 64, 128)
MIXED_Q_LENS = (
    MIN_UNION_Q_LEN - 1,
    MIN_MASKED_DENSE_Q_LEN,
    MIN_MASKED_DENSE_Q_LEN - 1,
    641,
)


def mixed_kv_lens(num_heads: int) -> tuple[int, ...]:
    masked_dense_kv_len = min(
        MAX_MASKED_DENSE_KV_LEN_WITH_UNION,
        MAX_MASKED_DENSE_KV_LEN_BY_HEADS_WITH_ACCUMULATORS[num_heads],
    )
    return (16384, masked_dense_kv_len, masked_dense_kv_len, 12289)


# Note (david): the slots past each token's positions name positions it sees.
MIXED_PARAMS = [
    DsaParam(
        q_lens=MIXED_Q_LENS,
        prefix_lens=prefix_lens(MIXED_Q_LENS, mixed_kv_lens(heads)),
        h_q=heads,
        top_k=top_k,
        padded_tokens=PADDED_TOKENS,
        seed=len(LENGTH_CELLS),
        has_stale_slots=True,
    )
    for heads in HEADS
    for top_k in TOP_KS
]
# Note (david): a top_k off the slot chunk, its masked-dense request holding
# top_k's whole chunk, several times the positions a token selects.
PARTIAL_CHUNK_TOP_K = 40
PARTIAL_CHUNK_KV_LENS = (
    16384,
    CHUNK_SLOTS,
    MAX_MASKED_DENSE_KV_LEN_WITH_UNION,
    12289,
)
PARTIAL_CHUNK_HEADS = 64
MIXED_PARAMS.append(
    DsaParam(
        q_lens=MIXED_Q_LENS,
        prefix_lens=prefix_lens(MIXED_Q_LENS, PARTIAL_CHUNK_KV_LENS),
        h_q=PARTIAL_CHUNK_HEADS,
        top_k=PARTIAL_CHUNK_TOP_K,
        padded_tokens=PADDED_TOKENS,
        seed=len(LENGTH_CELLS),
        has_stale_slots=True,
    )
)


@pytest.mark.parametrize("param", MIXED_PARAMS, ids=param_id)
def test_dsa_attention_from_indices(param):
    """The output of every request, each in the rule's mode, matches the
    reference with each token's selection as mask."""
    case = make_dsa_case(param)
    check_attention(
        case,
        sm_scale=SM_SCALE,
        max_seqlen_k=int(case.kv_lens.max()),
        max_seqlen_q=None,
        tolerance=OUT_TOL,
    )
