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

"""Cost model and legal block lattice for MLA decode."""

from __future__ import annotations

import dataclasses
import math
import warnings

from flywheel_tpu.core.tpu import NUM_LANES
from flywheel_tpu.length_prior import WORKLOAD_PRIOR, LengthBase

from . import fitted_parameters


@dataclasses.dataclass(frozen=True)
class MlaDecodeCostConstants:
    """The chip's fixed costs, in units of computed columns.

    block_efficiency holds per-block multipliers, 1.0 where unlisted; a block
    that compiles to less efficient code gets a value above 1. block_floor
    holds per-block floor work fractions, 1.0 where unlisted. r_item sets
    the fixed per-item cost: predictions use efficiency(block_kv) *
    block_kv * work + r_item.

    page_efficiency holds (page_size, block_kv, value) overrides for pages
    other than base_page, the page the base table was fitted on. An exact
    (page, block) entry wins; otherwise the base entry serves and
    efficiency_source labels it "fallback" when the call's page differs
    from base_page. No value is interpolated: a block absent from both
    tables is unlisted and costs 1.0.

    page_r_step holds (page_size, value) and page_floor holds (page_size,
    block_kv, value) per-page overrides. An exact entry wins; otherwise the
    base scalar or block_floor entry serves. The page tables are not
    interpolated, and a page left out of them reuses the base page's costs.
    """

    r_item: float
    r_step: float
    block_efficiency: tuple[tuple[int, float], ...]
    max_block_kv: int
    vmem_fraction: float = 0.75
    calibrated_on: str = ""
    block_floor: tuple[tuple[int, float], ...] = ()
    page_efficiency: tuple[tuple[int, int, float], ...] = ()
    page_r_step: tuple[tuple[int, float], ...] = ()
    page_floor: tuple[tuple[int, int, float], ...] = ()
    base_page: int = 0

    def efficiency_with_source(
        self, block_kv: int, page_size: int | None = None
    ) -> tuple[float, str]:
        """The block's efficiency and where the value came from.

        "page" is a (page, block) override, "base" the table fitted on
        base_page (also what a call with no page size gets), "fallback" the
        base value reused on an unoverridden page, and "unlisted" the 1.0
        default. Neither fallback nor unlisted interpolates a neighbor.
        """
        if page_size is not None:
            for page, block, value in self.page_efficiency:
                if page == page_size and block == block_kv:
                    return value, "page"
        for block, value in self.block_efficiency:
            if block == block_kv:
                if (
                    page_size is not None
                    and self.base_page
                    and page_size != self.base_page
                ):
                    return value, "fallback"
                return value, "base"
        return 1.0, "unlisted"

    def efficiency(self, block_kv: int, page_size: int | None = None) -> float:
        return self.efficiency_with_source(block_kv, page_size)[0]

    def floor_fraction(
        self, block_kv: int, page_size: int | None = None
    ) -> float:
        if page_size is not None:
            for page, block, value in self.page_floor:
                if page == page_size and block == block_kv:
                    return value
        for block, value in self.block_floor:
            if block == block_kv:
                return value
        return 1.0

    def r_step_for_page(self, page_size: int | None = None) -> float:
        if page_size is not None:
            for page, value in self.page_r_step:
                if page == page_size:
                    return value
        return self.r_step


def mla_decode_config_cost(
    block_kv: int,
    items_per_step: int,
    *,
    batch: int,
    capacity: int,
    constants: MlaDecodeCostConstants,
    bases: tuple[LengthBase, ...] = WORKLOAD_PRIOR,
    quantile_count: int = 128,
    page_size: int | None = None,
) -> float:
    """The prior-weighted cost of one (block, items per step), in columns.

    page_size selects the page-aware efficiency and step-cost overrides when
    available; None uses the base table. The floor fraction likewise
    prefers a (page, block) entry.
    """
    if items_per_step < 1:
        raise ValueError(
            f"items_per_step must be positive; got {items_per_step}."
        )
    efficiency = constants.efficiency(block_kv, page_size)
    floor_fraction = constants.floor_fraction(block_kv, page_size)
    r_step = constants.r_step_for_page(page_size)
    total = 0.0
    for base in bases:
        items = batch * base.expected_ceil(
            block_kv, capacity=capacity, count=quantile_count
        )
        steps = max(1, math.ceil(items / items_per_step))
        work = base.expected_work_fraction(
            block_kv,
            floor_fraction,
            capacity=capacity,
            count=quantile_count,
        )
        total += base.weight * (
            efficiency * work * steps * items_per_step * block_kv
            + constants.r_item * steps * items_per_step
            + r_step * steps
        )
    return total


MLA_DECODE_CALIBRATION = {
    chip: {
        dtype: MlaDecodeCostConstants(max_block_kv=2048, **prices)
        for dtype, prices in table.items()
    }
    for chip, table in fitted_parameters.MLA_DECODE_CALIBRATION.items()
}


_MLA_DECODE_WARNED: set[tuple[str, str]] = set()


def _warn_mla_decode_once(chip: str, cache_dtype: str) -> None:
    key = (chip, cache_dtype)
    if key in _MLA_DECODE_WARNED:
        return
    _MLA_DECODE_WARNED.add(key)
    warnings.warn(
        f"MLA decode has no cost constants for {chip} / {cache_dtype};"
        " the tuned table or the max_seqlen-based rule picks the block.",
        stacklevel=3,
    )


def get_mla_cost_constants(
    chip: str, cache_dtype: str
) -> MlaDecodeCostConstants | None:
    """The chip's cost constants, or None when none are available.

    No warning is issued while MLA_DECODE_CALIBRATION is empty.
    """
    table = MLA_DECODE_CALIBRATION.get(chip)
    constants = None if table is None else table.get(cache_dtype)
    if constants is None and MLA_DECODE_CALIBRATION:
        _warn_mla_decode_once(chip, cache_dtype)
    return constants


# Target tokens per decode step and the maximum items packed into one step.
MLA_DECODE_TARGET_STEP_TOKENS = 16384
MLA_DECODE_MAX_ITEMS_PER_STEP = 8
# Fraction of SMEM available for the step schedule and block table, which
# are scalar prefetches; larger schedules slow decode substantially.
MLA_DECODE_SMEM_BUDGET_FRACTION = 0.55


def mla_decode_legal_block_kv(
    page_size: int, max_block_kv: int
) -> tuple[int, ...]:
    """Every block_kv the kernel accepts up to max_block_kv, increasing.

    The kernel's domain is B > 0, B a whole lane tile (B % NUM_LANES == 0),
    and either a whole multiple of a page or a whole fraction of one:
    B % page_size == 0 or page_size % B == 0. B is therefore at least
    NUM_LANES, so the lattice starts there. A page whose first legal block is
    past max_block_kv leaves the lattice empty; the kernel would reject every
    candidate, and the caller's feasibility filters decide what to do.
    """
    if page_size <= 0:
        raise ValueError(f"page_size must be positive; got {page_size}.")
    return tuple(
        block
        for block in range(NUM_LANES, max_block_kv + 1, NUM_LANES)
        if block % page_size == 0 or page_size % block == 0
    )
