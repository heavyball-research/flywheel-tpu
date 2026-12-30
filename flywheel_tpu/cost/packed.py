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

"""Cost model and candidate lattice for packed KV-cache decode."""

from __future__ import annotations

import dataclasses
import functools
import math
import warnings

from flywheel_tpu.core.tpu import NUM_SUBLANES
from flywheel_tpu.length_prior import WORKLOAD_PRIOR, LengthBase
from flywheel_tpu.softmax_attention.config import vmem_limit_bytes
from flywheel_tpu.softmax_attention.kernels.decode import (  # pylint: disable=unused-import
    kvcache_config_vmem_bytes,
    kvcache_smem_bytes,
)
from flywheel_tpu.softmax_attention.kv_layout import MIN_BLOCK_KV

from . import fitted_parameters

KVCACHE_CACHE_TILE_ROWS = NUM_SUBLANES
KVCACHE_MAX_BLOCK_KV = 2048
KVCACHE_SMEM_BUDGET_FRACTION = 0.59


@dataclasses.dataclass(frozen=True)
class KvcacheDecodeCostConstants:
    """The chip's call, load and step costs, in milliseconds.

    a is the cost of one (KV head · head_dim · staged token); c_step and
    c_call are the per-step and per-call fixed costs. max_block_kv bounds the
    candidate lattice, and the two fractions are the VMEM budget and the SMEM
    budget's share of the hard limit.
    """

    a: float
    c_step: float
    c_call: float
    max_block_kv: int = KVCACHE_MAX_BLOCK_KV
    vmem_fraction: float = 0.8
    smem_budget_fraction: float = KVCACHE_SMEM_BUDGET_FRACTION
    calibrated_on: str = ""


KVCACHE_CALIBRATION = {
    chip: {
        dtype: KvcacheDecodeCostConstants(**prices)
        for dtype, prices in table.items()
    }
    for chip, table in fitted_parameters.KVCACHE_CALIBRATION.items()
}


def get_kvcache_decode_cost_constants(
    device_name: str, cache_dtype: str
) -> KvcacheDecodeCostConstants | None:
    """The cost constants for (chip, cache dtype), or None.

    None means the analytic default applies unchanged; no warning is issued
    when no constants are available for the chip or dtype.
    """
    return KVCACHE_CALIBRATION.get(device_name, {}).get(cache_dtype)


def _kvcache_prior_component_means(
    block_kv: int,
    *,
    batch: int,
    capacity: int,
    bases: tuple[LengthBase, ...],
    quantile_count: int,
    cache_tile_rows: int,
    append: bool,
    compute_block: int | None,
) -> tuple[tuple[float, float, float, float], ...]:
    """Per-base prior means of (weight, staged tokens, items, fragments).

    A row stages its total length rounded up to the cache-tile granularity and
    splits it into ceil(total length / block_kv) items. With a compute block,
    each item is processed in ceil(item length / compute_block) fragments,
    which since compute_block divides block_kv is exactly
    ceil(total length / compute_block) per row. Fragments are zero when no
    compute block is given.
    """
    means = []
    for base in bases:
        base_load = 0.0
        base_items = 0.0
        base_fragments = 0.0
        for component in base.components:
            lengths = component.quantiles(
                capacity=capacity, count=quantile_count
            )
            total_lengths = [
                length + (1.0 if append else 0.0) for length in lengths
            ]
            base_load += (
                component.weight
                * sum(
                    math.ceil(length / cache_tile_rows) * cache_tile_rows
                    for length in total_lengths
                )
                / quantile_count
            )
            base_items += (
                component.weight
                * sum(math.ceil(length / block_kv) for length in total_lengths)
                / quantile_count
            )
            if compute_block is not None:
                base_fragments += (
                    component.weight
                    * sum(
                        math.ceil(length / compute_block)
                        for length in total_lengths
                    )
                    / quantile_count
                )
        means.append((
            base.weight,
            base.weight * batch * base_load,
            batch * base_items,
            base.weight * batch * base_fragments,
        ))
    return tuple(means)


def kvcache_prior_load_and_steps(
    block_kv: int,
    items_per_step: int,
    *,
    batch: int,
    capacity: int,
    bases: tuple[LengthBase, ...] = WORKLOAD_PRIOR,
    quantile_count: int = 128,
    cache_tile_rows: int = KVCACHE_CACHE_TILE_ROWS,
    append: bool = True,
) -> tuple[float, float]:
    """Prior-mean (staged tokens, steps) of one call.

    A row stages its cache length plus the appended token, rounded up to the
    kernel's cache-tile granularity. A step holds items_per_step items, and
    the step count is evaluated at the batch's mean item count, batch *
    E[ceil(total length / block_kv)]: the mean of ceil(items / items_per_step)
    is within one step of that at these item counts.
    """
    means = _kvcache_prior_component_means(
        block_kv,
        batch=batch,
        capacity=capacity,
        bases=bases,
        quantile_count=quantile_count,
        cache_tile_rows=cache_tile_rows,
        append=append,
        compute_block=None,
    )
    load = sum(base_load for _, base_load, _, _ in means)
    steps = sum(
        weight * max(1, math.ceil(items / items_per_step))
        for weight, _, items, _ in means
    )
    return load, steps


@functools.lru_cache(maxsize=32)
def _kvcache_prior_samples(
    capacity: int, quantile_count: int, bases: tuple[LengthBase, ...]
) -> tuple[tuple[float, float], ...]:
    """Every (traffic share, length) draw of the prior at one capacity.

    The flat tuple lets a chooser score many (block, compute) candidates
    without recomputing the prior's quantiles for each one. The bases are
    frozen dataclasses, so the cache key is hashable.
    """
    samples = []
    for base in bases:
        for component in base.components:
            share = base.weight * component.weight / quantile_count
            for length in component.quantiles(
                capacity=capacity, count=quantile_count
            ):
                samples.append((share, length))
    return tuple(samples)


def kvcache_config_cost(
    block_kv: int,
    items_per_step: int,
    *,
    batch: int,
    capacity: int,
    num_kv_heads: int,
    head_dim: int,
    constants: KvcacheDecodeCostConstants,
    bases: tuple[LengthBase, ...] = WORKLOAD_PRIOR,
) -> float:
    """The prior-weighted time of one (block, items per step), in ms."""
    load, steps = kvcache_prior_load_and_steps(
        block_kv,
        items_per_step,
        batch=batch,
        capacity=capacity,
        bases=bases,
    )
    return (
        constants.c_call
        + constants.a * num_kv_heads * head_dim * load
        + constants.c_step * steps
    )


KVCACHE_NUM_KV_STAGES = 2
KVCACHE_MAX_ITEMS_PER_STEP = 8
# SMEM budget and hard limit for the packed decode kernel. The budget keeps a
# margin below the cliff where the kernel becomes much slower.
KVCACHE_SMEM_LIMIT_BYTES = 1024 * 1024
# Supported candidate domain: blocks 512 through 1280 are preferred; smaller
# blocks enter only when VMEM forces them. Blocks from 1408 to 2048 are
# supported for a wide table (capacity >= 65536) on pages 128..512, or as
# page 1024's block 2048.
KVCACHE_MIN_MEASURED_BLOCK_KV = 512
KVCACHE_MAX_NARROW_BLOCK_KV = 1280
KVCACHE_WIDE_BLOCK_KV = 1408
KVCACHE_LARGE_CAPACITY = 65536


def kvcache_legal_block_kv(
    page_size: int, max_block_kv: int
) -> tuple[int, ...]:
    """Every block_kv a paged packed decode accepts up to max_block_kv.

    A paged block is whole pages and a whole 128-lane tile, so the lattice is
    the page multiples that are 128-aligned. A page past max_block_kv leaves
    the lattice empty; the caller's feasibility filters decide what to do.
    """
    if page_size <= 0:
        raise ValueError(f"page_size must be positive; got {page_size}.")
    return tuple(
        block
        for block in range(page_size, max_block_kv + 1, page_size)
        if block % MIN_BLOCK_KV == 0
    )


def kvcache_in_measured_domain(
    block_kv: int, *, page_size: int, capacity: int
) -> bool:
    """Whether block_kv is in the supported domain at this page and capacity.

    A page and capacity outside these rules keeps the caller's analytic
    default instead of extrapolating.
    """
    if KVCACHE_MIN_MEASURED_BLOCK_KV <= block_kv <= KVCACHE_MAX_NARROW_BLOCK_KV:
        return True
    if page_size <= 512 and capacity >= KVCACHE_LARGE_CAPACITY:
        return block_kv >= KVCACHE_WIDE_BLOCK_KV
    return page_size == 1024 and block_kv == KVCACHE_MAX_BLOCK_KV


def kvcache_max_fit_items(
    block_kv: int,
    *,
    num_query_heads: int,
    num_kv_heads: int,
    head_dim: int,
    kv_itemsize: int,
    batch: int,
    constants: KvcacheDecodeCostConstants,
) -> int | None:
    """Largest items_per_step in 2..8 whose exact VMEM fits the budget."""
    budget = constants.vmem_fraction * vmem_limit_bytes()
    for items_per_step in range(KVCACHE_MAX_ITEMS_PER_STEP, 1, -1):
        required = kvcache_config_vmem_bytes(
            block_kv,
            block_kv,
            KVCACHE_NUM_KV_STAGES,
            items_per_step,
            num_query_heads=num_query_heads,
            num_kv_heads=num_kv_heads,
            head_dim=head_dim,
            kv_itemsize=kv_itemsize,
            batch=batch,
        )
        if required <= budget:
            return items_per_step
    return None


def kvcache_candidate_configs(
    *,
    batch: int,
    page_size: int,
    capacity: int,
    num_query_heads: int,
    num_kv_heads: int,
    head_dim: int,
    kv_itemsize: int,
    constants: KvcacheDecodeCostConstants,
) -> tuple[tuple[int, int], ...]:
    """The VMEM-legal (block, items per step) candidates, in domain.

    Each block takes the largest items_per_step that fits VMEM. Blocks below
    512 enter only when no supported block does: at many KV heads a 512-token
    block at two items exceeds the VMEM budget while smaller blocks still
    fit, and the kernel still needs a packed config. Every candidate here has
    pages_per_item = block_kv // page_size and at least two items, so its
    SMEM is exact.
    """
    general = []
    small = []
    for block_kv in kvcache_legal_block_kv(
        page_size, min(constants.max_block_kv, capacity)
    ):
        items_per_step = kvcache_max_fit_items(
            block_kv,
            num_query_heads=num_query_heads,
            num_kv_heads=num_kv_heads,
            head_dim=head_dim,
            kv_itemsize=kv_itemsize,
            batch=batch,
            constants=constants,
        )
        if items_per_step is None:
            continue
        if block_kv < KVCACHE_MIN_MEASURED_BLOCK_KV:
            small.append((block_kv, items_per_step))
        elif kvcache_in_measured_domain(
            block_kv, page_size=page_size, capacity=capacity
        ):
            general.append((block_kv, items_per_step))
    return tuple(general if general else small)


_KVCACHE_WARNED: set[tuple[str, str, str]] = set()


def _kvcache_warn_smem_fallback(
    chip: str, cache_dtype: str, budget_bytes: int, *, schedule: str = "packed"
) -> None:
    key = (chip, cache_dtype, schedule)
    if key in _KVCACHE_WARNED:
        return
    _KVCACHE_WARNED.add(key)
    warnings.warn(
        f"{schedule} KV-cache decode on {chip} / {cache_dtype} has no"
        f" cost-model candidate under its {budget_bytes}-byte SMEM budget;"
        " using the smallest-SMEM candidate under the hard"
        f" {KVCACHE_SMEM_LIMIT_BYTES}-byte limit, which may run in the slow"
        " regime.",
        stacklevel=3,
    )
