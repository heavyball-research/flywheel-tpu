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

"""Compile-time TPU block selection and its shared selection rule.

Each operator builds the legal candidates and prices them with its fitted
function in ``flywheel_tpu.cost``; this module supplies the common selection
rule and the public entry points that use it.
"""

from __future__ import annotations

import warnings
from collections.abc import Callable, Iterable
from typing import TYPE_CHECKING, TypeVar

import jax.numpy as jnp

from .cost import bwd, contiguous, mla_decode, packed
from .cost.contiguous import (
    ContiguousKvcacheCostConstants,
)
from .cost.fwd import (
    FwdBlockConfig,
    _fwd_in_domain,
    effect_family,
    fwd_candidate_configs,
    fwd_config_score,
    get_fwd_cost_constants,
)
from .cost.gdn import (
    GDN_DEFAULT_CHUNK,
    GDN_DEFAULT_TILE,
    GDN_HEURISTICS,
    gdn_candidates,
    gdn_fits_domain,
)
from .cost.kda import (
    KDA_DEFAULT_CHUNK,
    KDA_DEFAULT_TILE,
    KDA_HEURISTICS,
    kda_candidates,
    kda_fits_domain,
)
from .cost.mla_decode import (  # pylint: disable=unused-import
    MLA_DECODE_MAX_ITEMS_PER_STEP,
    MLA_DECODE_SMEM_BUDGET_FRACTION,
    MLA_DECODE_TARGET_STEP_TOKENS,
    MlaDecodeCostConstants,
    get_mla_cost_constants,
)
from .cost.mla_prefill import (  # pylint: disable=unused-import
    MlaPrefillCostConstants,
    MlaPrefillWorkload,
    get_mla_prefill_cost_constants,
    mla_prefill_candidate_lattice,
    mla_prefill_config_cost,
    mla_prefill_workload_samples,
)
from .cost.packed import (
    KVCACHE_NUM_KV_STAGES,
    KVCACHE_SMEM_LIMIT_BYTES,
    KvcacheDecodeCostConstants,
    _kvcache_warn_smem_fallback,
    kvcache_smem_bytes,
)
from .cost.paged import (
    PAGED_HEURISTICS,
    paged_candidates,
    paged_expected_feature_terms,
    paged_fits_domain,
)
from .cost.varlen import (
    FWD_VARLEN_CALIBRATION,
    varlen_candidates,
    varlen_feature_terms,
    varlen_fits_domain,
)
from .length_prior import WORKLOAD_PRIOR, LengthBase, bases_at_mean_given_max

if TYPE_CHECKING:
    from flywheel_tpu.softmax_attention.config import BlockSizes, KVCacheConfig
    from flywheel_tpu.softmax_attention.mla.kernels.decode_config import (
        MlaDecodeConfig,
    )
    from flywheel_tpu.softmax_attention.mla.kernels.prefill_config import (
        MlaPrefillConfig,
    )

Config = TypeVar("Config")


def best_config(
    candidates: Iterable[Config],
    *,
    cost: Callable[[Config], float | None],
    tie_break: Callable[[Config], tuple] | None = None,
) -> Config | None:
    """Return the candidate with the lowest cost; None if none can be priced.

    ``cost`` returns the predicted time of one candidate (lower is better), or
    None when the candidate is infeasible. Exact cost ties keep the first
    candidate in input order unless ``tie_break`` names a secondary key whose
    smaller value wins, as equal prices prefer the larger tile.
    """
    best: Config | None = None
    best_key: tuple | None = None
    for candidate in candidates:
        value = cost(candidate)
        if value is None:
            continue
        key = (value, *tie_break(candidate)) if tie_break else (value,)
        if best_key is None or key < best_key:
            best, best_key = candidate, key
    return best


def choose_bwd_config(
    *,
    num_heads: int,
    q_seq_len: int,
    kv_seq_len: int,
    head_dim: int,
    head_dim_v: int,
    causal: bool,
    causal_offset: int,
    token_major: bool,
    device_name: str,
    dtype: str,
) -> tuple[BlockSizes, int] | None:
    """The cheapest reduced-lattice config, or None for analytic fallback."""
    if not bwd.bwd_fits_domain(
        num_heads=num_heads,
        q_seq_len=q_seq_len,
        kv_seq_len=kv_seq_len,
        head_dim=head_dim,
        head_dim_v=head_dim_v,
        causal_offset=causal_offset,
        token_major=token_major,
        device_name=device_name,
        dtype=dtype,
    ):
        return None
    points = bwd.bwd_candidates(
        num_heads=num_heads, seq_len=q_seq_len, head_dim=head_dim, causal=causal
    )
    if not points:
        return None
    if len(points) == 1:
        only = points[0]
        return only.block_sizes, only.head_fold
    model = bwd.BWD_HEURISTICS[(device_name, dtype)]

    def cost(candidate) -> float:
        block_sizes = candidate.block_sizes
        return model.cost(
            num_heads=num_heads,
            seq_len=q_seq_len,
            head_dim=head_dim,
            causal=causal,
            fold=candidate.head_fold,
            block_q=block_sizes.block_q,
            block_kv=block_sizes.block_kv,
            block_kv_compute=block_sizes.block_kv_compute,
        )

    best = best_config(points, cost=cost)
    if best is None:
        return None
    return best.block_sizes, best.head_fold


def choose_fwd_block_config(
    *,
    num_heads: int,
    num_kv_heads: int,
    seqlen_q: int,
    seqlen_kv: int,
    head_dim: int,
    head_dim_v: int,
    causal: bool,
    token_major: bool,
    kernel_batch: int | None,
    heads_outer_batch: int | None,
    return_lse: bool,
    varlen_max_seqlen_kv: int | None,
    window_size: tuple[int, int],
    causal_offset: int,
    softcap: float,
    has_sinks: bool,
    chip: str,
    dtype: str,
) -> FwdBlockConfig | None:
    """The heuristic's config for one dense forward build, or None.

    None means the build is outside the supported domain or no cost constants
    exist for the chip/dtype; the caller keeps its analytic block sizes.
    """
    if not _fwd_in_domain(
        num_heads=num_heads,
        num_kv_heads=num_kv_heads,
        seqlen_q=seqlen_q,
        seqlen_kv=seqlen_kv,
        head_dim=head_dim,
        head_dim_v=head_dim_v,
        causal=causal,
        token_major=token_major,
        kernel_batch=kernel_batch,
        heads_outer_batch=heads_outer_batch,
        return_lse=return_lse,
        has_sinks=has_sinks,
        varlen_max_seqlen_kv=varlen_max_seqlen_kv,
        window_size=window_size,
        causal_offset=causal_offset,
        softcap=softcap,
    ):
        return None
    constants = get_fwd_cost_constants(chip, dtype)
    if constants is None:
        return None
    family = effect_family(token_major, head_dim, causal)
    if not constants.is_calibrated(family, head_dim):
        return None
    candidates = fwd_candidate_configs(
        token_major=token_major,
        num_heads=num_heads,
        num_kv_heads=num_kv_heads,
        seq_len=seqlen_q,
        head_dim=head_dim,
        causal=causal,
        heads_outer_batch=heads_outer_batch,
    )
    return best_config(
        candidates,
        cost=lambda config: fwd_config_score(config, family, constants),
        tie_break=lambda config: (
            -config.block_q_compute,
            -config.block_kv_compute,
        ),
    )


def choose_fwd_varlen_block_config(
    *,
    num_tokens: int,
    nseqs: int,
    num_heads: int,
    num_kv_heads: int,
    head_dim: int,
    head_dim_v: int,
    causal: bool,
    max_seqlen: int,
    padded_total: int,
    chip: str,
    dtype: str = "bfloat16",
    bases: tuple[LengthBase, ...] | None = None,
) -> FwdBlockConfig | None:
    """Choose the cheapest varlen build under the static length prior."""
    if not varlen_fits_domain(
        num_tokens=num_tokens,
        nseqs=nseqs,
        num_heads=num_heads,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        head_dim_v=head_dim_v,
        causal=causal,
        max_seqlen=max_seqlen,
        padded_total=padded_total,
    ):
        return None
    weights = FWD_VARLEN_CALIBRATION.get(chip, {}).get(dtype)
    if weights is None:
        return None
    if bases is None:
        bases = bases_at_mean_given_max(
            num_tokens / nseqs,
            max_seqlen,
            nseqs,
            capacity=num_tokens,
        )
    points = varlen_candidates(
        num_heads=num_heads,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        head_dim_v=head_dim_v,
        causal=causal,
        max_seqlen=max_seqlen,
        padded_total=padded_total,
    )

    def cost(config: FwdBlockConfig) -> float:
        terms = varlen_feature_terms(
            num_tokens=num_tokens,
            nseqs=nseqs,
            num_heads=num_heads,
            num_kv_heads=num_kv_heads,
            head_dim=head_dim,
            config=config,
            causal=causal,
            bases=bases,
        )
        return weights.cost_from_terms(terms)

    return best_config(
        points,
        cost=cost,
        tie_break=lambda config: (
            -config.block_q_compute,
            -config.block_kv_compute,
            -config.block_q,
        ),
    )


def choose_gdn_block_config(
    *,
    num_tokens: int,
    nseqs: int,
    n_kq: int,
    n_v: int,
    d_k: int,
    d_v: int,
    kernel_size: int,
    device_name: str | None = None,
    dtype: str = "bfloat16",
) -> tuple[int, int] | None:
    """The cheapest reduced-lattice (mixed_tile_size, compute_chunk_size).

    None means the prefill is outside the supported domain and the caller
    keeps the kernel's (128, 64) defaults. Only compile-time constants are
    accepted: the per-sequence split is device data and is priced as an
    expectation over the shared length prior scaled to the batch mean.
    """
    if device_name is None:
        # pylint: disable=import-outside-toplevel
        from flywheel_tpu.softmax_attention.dispatch import get_device_name

        device_name = get_device_name()
    if not gdn_fits_domain(
        num_tokens=num_tokens,
        nseqs=nseqs,
        n_kq=n_kq,
        n_v=n_v,
        d_k=d_k,
        d_v=d_v,
        kernel_size=kernel_size,
        device_name=device_name,
        dtype=dtype,
    ):
        return None
    points = gdn_candidates(
        num_tokens=num_tokens,
        nseqs=nseqs,
        n_kq=n_kq,
        n_v=n_v,
        d_k=d_k,
        d_v=d_v,
        kernel_size=kernel_size,
    )
    if not points:
        return None
    model = GDN_HEURISTICS[(device_name, dtype)]

    def cost(candidate: tuple[int, int]) -> float:
        tile, chunk = candidate
        return model.cost(
            num_tokens=num_tokens,
            nseqs=nseqs,
            n_kq=n_kq,
            n_v=n_v,
            d_k=d_k,
            d_v=d_v,
            kernel_size=kernel_size,
            tile=tile,
            chunk=chunk,
        )

    return best_config(points, cost=cost)


def resolve_gdn_block_sizes(
    *,
    num_tokens: int,
    nseqs: int,
    n_kq: int,
    n_v: int,
    d_k: int,
    d_v: int,
    kernel_size: int,
    mixed_tile_size: int | None,
    compute_chunk_size: int | None,
    num_spec_tokens: int = 0,
    replay_window: int = 0,
    device_name: str | None = None,
    dtype: str = "bfloat16",
) -> tuple[int, int]:
    """The knobs the prefill kernel launches with.

    An explicit caller wins. Speculative-verify and replay builds keep the
    defaults because the heuristic covers plain PER_SEQ prefill only.
    Otherwise the heuristic's pick is used, or the defaults when it declines.
    Every input is a compile-time constant; the split is priced from the
    shared prior.
    """
    tile = GDN_DEFAULT_TILE if mixed_tile_size is None else mixed_tile_size
    chunk = (
        GDN_DEFAULT_CHUNK if compute_chunk_size is None else compute_chunk_size
    )
    if mixed_tile_size is not None or compute_chunk_size is not None:
        return tile, chunk
    if num_spec_tokens or replay_window:
        return tile, chunk
    chosen = choose_gdn_block_config(
        num_tokens=num_tokens,
        nseqs=nseqs,
        n_kq=n_kq,
        n_v=n_v,
        d_k=d_k,
        d_v=d_v,
        kernel_size=kernel_size,
        device_name=device_name,
        dtype=dtype,
    )
    return chosen or (tile, chunk)


def choose_kda_block_config(
    *,
    num_tokens: int,
    nseqs: int,
    n_kq: int,
    n_v: int,
    d_k: int,
    d_v: int,
    kernel_size: int,
    device_name: str | None = None,
    dtype: str = "bfloat16",
) -> tuple[int, int] | None:
    """The cheapest legal (mixed_tile_size, compute_chunk_size), or None.

    Static inputs only: the per-sequence split is device data and is priced as
    an expectation over the shared length prior scaled to the batch mean. The
    lattice is capped by that prior's q99.
    """
    if device_name is None:
        # pylint: disable=import-outside-toplevel
        from flywheel_tpu.softmax_attention.dispatch import get_device_name

        device_name = get_device_name()
    if not kda_fits_domain(
        num_tokens=num_tokens,
        nseqs=nseqs,
        n_kq=n_kq,
        n_v=n_v,
        d_k=d_k,
        d_v=d_v,
        kernel_size=kernel_size,
        device_name=device_name,
        dtype=dtype,
    ):
        return None
    points = kda_candidates(
        num_tokens=num_tokens,
        nseqs=nseqs,
        n_kq=n_kq,
        n_v=n_v,
        d_k=d_k,
        d_v=d_v,
        kernel_size=kernel_size,
    )
    if not points:
        return None
    model = KDA_HEURISTICS[(device_name, dtype)]

    def cost(candidate: tuple[int, int]) -> float:
        tile, chunk = candidate
        return model.cost(
            num_tokens=num_tokens,
            nseqs=nseqs,
            n_kq=n_kq,
            n_v=n_v,
            d_k=d_k,
            d_v=d_v,
            kernel_size=kernel_size,
            tile=tile,
            chunk=chunk,
        )

    return best_config(points, cost=cost)


def resolve_kda_block_sizes(
    *,
    num_tokens: int,
    nseqs: int,
    n_kq: int,
    n_v: int,
    d_k: int,
    d_v: int,
    kernel_size: int,
    mixed_tile_size: int | None,
    compute_chunk_size: int | None,
    device_name: str | None = None,
    dtype: str = "bfloat16",
) -> tuple[int, int]:
    """The knobs the prefill kernel launches with.

    An explicit caller wins; otherwise the heuristic's pick, or the kernel
    defaults when the shape is outside the fitted domain. Every input is a
    compile-time constant; the per-sequence split is never read, and the
    unknown split is priced from the shared prior.
    """
    if mixed_tile_size is not None or compute_chunk_size is not None:
        return (
            KDA_DEFAULT_TILE if mixed_tile_size is None else mixed_tile_size,
            KDA_DEFAULT_CHUNK
            if compute_chunk_size is None
            else compute_chunk_size,
        )
    chosen = choose_kda_block_config(
        num_tokens=num_tokens,
        nseqs=nseqs,
        n_kq=n_kq,
        n_v=n_v,
        d_k=d_k,
        d_v=d_v,
        kernel_size=kernel_size,
        device_name=device_name,
        dtype=dtype,
    )
    return chosen or (KDA_DEFAULT_TILE, KDA_DEFAULT_CHUNK)


def choose_paged_block_sizes(
    *,
    total_q: int,
    nseqs: int,
    max_seqlen_q: int,
    max_seqlen_k: int,
    page_size: int,
    num_q_heads: int,
    num_kv_heads: int,
    head_dim: int,
    has_window: bool = False,
    causal: bool = True,
    return_lse: bool = False,
    rotary_dtype: str | None = None,
    kv_dtype: str = "bfloat16",
    capacity: int | None = None,
    device_name: str,
    dtype: str = "bfloat16",
) -> BlockSizes | None:
    """The lowest-cost build, or None when constants are unavailable.

    Shapes outside the supported domain also return None.
    """
    # pylint: disable=import-outside-toplevel
    from flywheel_tpu.softmax_attention.mxu.config import (
        paged_uses_mxu_pipeline,
    )

    if not paged_fits_domain(
        num_q_heads=num_q_heads,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        page_size=page_size,
        device_name=device_name,
        dtype=dtype,
    ):
        return None
    model = PAGED_HEURISTICS[(device_name, dtype)]
    points = paged_candidates(
        total_q=total_q,
        nseqs=nseqs,
        max_seqlen_q=max_seqlen_q,
        max_seqlen_k=max_seqlen_k,
        page_size=page_size,
        num_q_heads=num_q_heads,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        has_window=has_window,
        return_lse=return_lse,
        rotary_dtype=rotary_dtype,
        kv_dtype=kv_dtype,
        capacity=capacity,
    )
    if not points:
        return None
    # The fitted cost model applies to the dot_general loop; MXU-pipelined
    # builds use the standard selection path.
    if any(
        paged_uses_mxu_pipeline(block_sizes=block, head_dim=head_dim)
        for block in points
    ):
        return None
    kwargs = dict(
        total_q=total_q,
        nseqs=nseqs,
        max_seqlen_q=max_seqlen_q,
        max_seqlen_k=max_seqlen_k,
        page_size=page_size,
        num_q_heads=num_q_heads,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        causal=causal,
        has_window=has_window,
        capacity=capacity,
    )
    return best_config(
        points,
        cost=lambda block: model.cost(
            paged_expected_feature_terms(block=block, **kwargs)
        ),
    )


def choose_packed_kvcache_config(
    *,
    batch: int,
    page_size: int,
    capacity: int,
    num_query_heads: int,
    num_kv_heads: int,
    head_dim: int,
    dtype,
    append: bool,
    device_name: str,
    constants: KvcacheDecodeCostConstants | None = None,
    prior: tuple[LengthBase, ...] = WORKLOAD_PRIOR,
) -> KVCacheConfig | None:
    """The packed (block_kv, block_kv, 2, items_per_step), or None.

    None tells the caller to keep its analytic default: no constants exist
    for (device_name, cache dtype), the batch has no packed step, or every
    VMEM-legal candidate exceeds the 1 MiB SMEM limit. A candidate over the
    SMEM budget but under the limit is used only when no candidate meets the
    budget, with one warning.
    """
    if batch < 2:
        return None
    cache_dtype = jnp.dtype(dtype).name
    if constants is None:
        constants = packed.get_kvcache_decode_cost_constants(
            device_name, cache_dtype
        )
    if constants is None:
        return None
    candidates = packed.kvcache_candidate_configs(
        batch=batch,
        page_size=page_size,
        capacity=capacity,
        num_query_heads=num_query_heads,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        kv_itemsize=jnp.dtype(dtype).itemsize,
        constants=constants,
    )
    if not candidates:
        return None
    smem_bytes = {
        candidate: kvcache_smem_bytes(
            candidate[0],
            candidate[1],
            batch=batch,
            capacity=capacity,
            page_size=page_size,
            append=append,
        )
        for candidate in candidates
    }
    budget_bytes = int(
        constants.smem_budget_fraction * KVCACHE_SMEM_LIMIT_BYTES
    )
    fast = [
        candidate
        for candidate in candidates
        if smem_bytes[candidate] <= budget_bytes
    ]
    if fast:
        block_kv, items_per_step = best_config(
            fast,
            cost=lambda candidate: packed.kvcache_config_cost(
                candidate[0],
                candidate[1],
                batch=batch,
                capacity=capacity,
                num_kv_heads=num_kv_heads,
                head_dim=head_dim,
                constants=constants,
                bases=prior,
            ),
            tie_break=lambda candidate: (-candidate[0],),
        )
    else:
        feasible = [
            candidate
            for candidate in candidates
            if smem_bytes[candidate] <= KVCACHE_SMEM_LIMIT_BYTES
        ]
        if not feasible:
            return None
        block_kv, items_per_step = best_config(
            feasible,
            cost=lambda candidate: smem_bytes[candidate],
            tie_break=lambda candidate: (-candidate[0],),
        )
        _kvcache_warn_smem_fallback(device_name, cache_dtype, budget_bytes)
    return (block_kv, block_kv, KVCACHE_NUM_KV_STAGES, items_per_step)


def choose_contiguous_kvcache_config(
    *,
    batch: int,
    page_size: int | None,
    capacity: int,
    num_query_heads: int,
    num_kv_heads: int,
    head_dim: int,
    dtype,
    append: bool,
    device_name: str,
    sliding_window: int | None,
    constants: ContiguousKvcacheCostConstants | None = None,
    prior: tuple[LengthBase, ...] = WORKLOAD_PRIOR,
) -> KVCacheConfig | None:
    """The contiguous (block, compute, 2), or None.

    None tells the caller to keep its tuned or analytic default: the cache is
    not a contiguous pair, the build has a sliding window or lies outside the
    supported shape domain, no constants exist for (device_name, cache dtype),
    or every VMEM-legal candidate exceeds the 1 MiB SMEM limit. A candidate
    over the SMEM budget but under the limit is used only when none meets the
    budget, with one warning.
    """
    if page_size is not None or sliding_window is not None:
        return None
    if not contiguous.contiguous_in_measured_domain(
        batch=batch,
        capacity=capacity,
        num_query_heads=num_query_heads,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
    ):
        return None
    cache_dtype = jnp.dtype(dtype).name
    if constants is None:
        constants = contiguous.get_contiguous_kvcache_cost_constants(
            device_name, cache_dtype
        )
    if constants is None:
        return None
    candidates = contiguous.contiguous_candidate_configs(
        batch=batch,
        capacity=capacity,
        num_query_heads=num_query_heads,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        kv_itemsize=jnp.dtype(dtype).itemsize,
        constants=constants,
    )
    if not candidates:
        return None
    smem_bytes = {
        candidate: kvcache_smem_bytes(
            candidate[0],
            1,
            batch=batch,
            capacity=capacity,
            page_size=None,
            append=append,
        )
        for candidate in candidates
    }
    budget_bytes = int(
        constants.smem_budget_fraction * KVCACHE_SMEM_LIMIT_BYTES
    )
    fast = [
        candidate
        for candidate in candidates
        if smem_bytes[candidate] <= budget_bytes
    ]
    if fast:
        block_kv, compute_block = best_config(
            fast,
            cost=lambda candidate: contiguous.contiguous_config_cost(
                candidate[0],
                candidate[1],
                batch=batch,
                capacity=capacity,
                num_query_heads=num_query_heads,
                head_dim=head_dim,
                constants=constants,
                append=append,
                bases=prior,
                num_kv_heads=num_kv_heads,
                kv_itemsize=jnp.dtype(dtype).itemsize,
            ),
            tie_break=lambda candidate: (-candidate[0], -candidate[1]),
        )
    else:
        feasible = [
            candidate
            for candidate in candidates
            if smem_bytes[candidate] <= KVCACHE_SMEM_LIMIT_BYTES
        ]
        if not feasible:
            return None
        block_kv, compute_block = best_config(
            feasible,
            cost=lambda candidate: smem_bytes[candidate],
            tie_break=lambda candidate: (-candidate[0], -candidate[1]),
        )
        _kvcache_warn_smem_fallback(
            device_name, cache_dtype, budget_bytes, schedule="contiguous"
        )
    return (block_kv, compute_block, KVCACHE_NUM_KV_STAGES)


def choose_mla_decode_config(
    constants: MlaDecodeCostConstants,
    *,
    batch: int,
    page_size: int,
    pages_per_seq: int,
    num_query_rows: int,
    query_tokens: int,
    cache_dtype,
    return_lse: bool,
) -> MlaDecodeConfig | None:
    """The lowest-cost decode config under the chip constants and length prior.

    A batch's lengths are runtime data, so the cost is the prior's weighted
    average over its length distributions. The search covers each kernel-legal
    block up to the constants' maximum and the table's capacity, and each
    items count within the step budgets. Blocks without explicit table entries
    are skipped when the table has explicit entries. The cheapest candidate
    that fits the VMEM fraction and SMEM budget wins; a tie prefers the longer
    block. Returns None when no candidate fits, so the caller falls back to
    the tuned table and the max_seqlen rule with a warning.
    """
    # pylint: disable=import-outside-toplevel
    from flywheel_tpu.core.tpu import NUM_LANES
    from flywheel_tpu.softmax_attention.config import (
        next_pow2,
        smem_limit_bytes,
        vmem_limit_bytes,
    )
    from flywheel_tpu.softmax_attention.mla.kernels.decode_config import (
        MlaDecodeConfig,
        mla_smem_bytes,
        mla_vmem_bytes,
    )

    capacity = pages_per_seq * page_size
    shape = {
        "batch": batch,
        "num_query_rows": num_query_rows,
        "query_tokens": query_tokens,
        "cache_dtype": cache_dtype,
        "return_lse": return_lse,
    }
    vmem_budget = constants.vmem_fraction * vmem_limit_bytes()
    smem_budget = MLA_DECODE_SMEM_BUDGET_FRACTION * smem_limit_bytes()
    max_target = min(
        constants.max_block_kv, max(NUM_LANES, next_pow2(capacity))
    )
    priced = []
    for block_kv in mla_decode.mla_decode_legal_block_kv(page_size, max_target):
        if (
            constants.block_efficiency
            and constants.efficiency_with_source(block_kv, page_size)[1]
            == "unlisted"
        ):
            continue
        max_items = min(
            MLA_DECODE_MAX_ITEMS_PER_STEP,
            MLA_DECODE_TARGET_STEP_TOKENS // block_kv,
        )
        first_items = 3 if max_items >= 4 else 1
        for items_per_step in range(first_items, max_items + 1):
            config = MlaDecodeConfig(
                block_kv=block_kv, items_per_step=items_per_step
            )
            if mla_vmem_bytes(config, **shape) <= vmem_budget:
                fits_smem = (
                    mla_smem_bytes(
                        config,
                        batch=batch,
                        page_size=page_size,
                        pages_per_seq=pages_per_seq,
                    )
                    <= smem_budget
                )
                priced.append((
                    mla_decode.mla_decode_config_cost(
                        block_kv,
                        items_per_step,
                        batch=batch,
                        capacity=capacity,
                        constants=constants,
                        page_size=page_size,
                    ),
                    -block_kv,
                    items_per_step,
                    config,
                    fits_smem,
                ))
    candidates = [entry for entry in priced if entry[4]]
    if not candidates:
        if not priced:
            raise NotImplementedError(
                "flash_mla_decode fits no block in"
                f" {constants.vmem_fraction} of the"
                f" {vmem_limit_bytes()}-byte VMEM limit at one"
                f" {NUM_LANES}-token item a step (batch {batch},"
                f" {num_query_rows} query rows, {pages_per_seq} pages a"
                " request)."
            )
        # Every VMEM-feasible candidate exceeds the SMEM budget. Fall back
        # to the standard selection rule and warn about the performance cost.
        warnings.warn(
            "flash_mla_decode finds no block inside"
            f" {MLA_DECODE_SMEM_BUDGET_FRACTION:.0%} of the"
            f" {smem_limit_bytes()}-byte SMEM budget at batch {batch},"
            f" {pages_per_seq} pages a request; the tuned table and the"
            " max_seqlen rule pick the block, which past the SMEM cliff"
            " can run about 20x slower.",
            stacklevel=3,
        )
        return None
    best = best_config(
        candidates,
        cost=lambda entry: entry[0],
        tie_break=lambda entry: entry[1:3],
    )
    return best[3]


def choose_mla_prefill_config(
    constants: MlaPrefillCostConstants,
    *,
    num_heads: int,
    page_size: int,
    pages_per_seq: int,
    cache_dtype,
    return_lse: bool,
    max_seqlen_q: int,
    max_seqlen_k: int,
    batch: int,
    num_tokens: int,
) -> MlaPrefillConfig | None:
    """The lowest-cost prefill config under the workload prior.

    Candidate block_q values are capped at the longest chunk's next power of
    two, so a short-chunk batch does not price q blocks it cannot fill. For
    each (block_q, block_kv) the group_rows that fits VMEM with the least cost
    factor is kept: group_rows enters the model only through that factor. A
    lattice with no VMEM-feasible config, or a call whose static shapes the
    workload prior rejects, returns None and the caller keeps the max_seqlen
    rule.
    """
    # pylint: disable=import-outside-toplevel
    from flywheel_tpu.softmax_attention.config import (
        next_pow2,
        vmem_limit_bytes,
    )
    from flywheel_tpu.softmax_attention.mla.kernels.prefill_config import (
        MlaPrefillConfig,
        mla_prefill_vmem_bytes,
    )

    capacity = pages_per_seq * page_size
    try:
        workload = MlaPrefillWorkload(
            batch=batch,
            num_tokens=num_tokens,
            max_seqlen_q=max_seqlen_q,
            max_seqlen_k=max_seqlen_k,
            capacity=capacity,
        )
        samples = mla_prefill_workload_samples(workload)
    except ValueError:
        return None
    width_cap = max(32, next_pow2(max_seqlen_q))
    vmem_budget = constants.vmem_fraction * vmem_limit_bytes()
    # group_rows enters the cost only through its factor, so only the
    # least-factor VMEM-feasible group of a (block_q, block_kv) can win.
    groups = {}
    for block_q, block_kv, row_groups in mla_prefill_candidate_lattice(
        page_size=page_size,
        max_seqlen_k=max_seqlen_k,
        capacity=capacity,
        constants=constants,
        num_heads=num_heads,
    ):
        if block_q > width_cap:
            continue
        config = MlaPrefillConfig(
            block_q=block_q, block_kv=block_kv, row_groups=row_groups
        )
        if (
            mla_prefill_vmem_bytes(
                config,
                num_heads=num_heads,
                cache_dtype=cache_dtype,
                return_lse=return_lse,
            )
            > vmem_budget
        ):
            continue
        group_rows = (block_q // row_groups) * num_heads
        key = (block_q, block_kv)
        entry = (constants.group_rows_factor(group_rows), config)
        if key not in groups or entry[0] < groups[key][0]:
            groups[key] = entry
    if not groups:
        return None
    priced = []
    for (block_q, block_kv), (_, config) in groups.items():
        group_rows = (block_q // config.row_groups) * num_heads
        cost = mla_prefill_config_cost(
            block_q,
            block_kv,
            group_rows,
            samples=samples,
            constants=constants,
            num_heads=num_heads,
        )
        # Ties prefer the longer kv block, then the wider q block.
        priced.append((cost, -block_kv, -block_q, config))
    best = best_config(
        priced,
        cost=lambda entry: entry[0],
        tie_break=lambda entry: entry[1:3],
    )
    return best[3]
