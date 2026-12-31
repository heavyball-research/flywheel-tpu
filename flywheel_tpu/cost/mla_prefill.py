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

"""Cost model and candidate lattice for MLA prefill."""

from __future__ import annotations

import dataclasses
import math
import warnings

from flywheel_tpu.core.tpu import NUM_LANES
from flywheel_tpu.length_prior import WORKLOAD_PRIOR, LengthBase

from . import fitted_parameters

MLA_PREFILL_LIVE_TILE_COLUMNS = 256
MLA_PREFILL_MAX_BLOCK_KV = 2048
MLA_PREFILL_GROUP_ROWS_SET = (64, 128, 256, 512, 1024)


def mla_prefill_legal_block_kv(
    page_size: int, max_block_kv: int
) -> tuple[int, ...]:
    """Every whole-lane block that divides the page or is a multiple of it."""
    if page_size <= 0:
        raise ValueError(f"page_size must be positive; got {page_size}.")
    return tuple(
        block
        for block in range(NUM_LANES, max_block_kv + 1, NUM_LANES)
        if block % page_size == 0 or page_size % block == 0
    )


@dataclasses.dataclass(frozen=True)
class MlaPrefillWorkload:
    """The batch's static view: its mean chunk and its longest lengths."""

    batch: int
    num_tokens: int
    max_seqlen_q: int
    max_seqlen_k: int
    capacity: int

    @property
    def mean_chunk(self) -> float:
        return self.num_tokens / self.batch


def mla_prefill_workload_samples(
    workload: MlaPrefillWorkload,
    *,
    bases: tuple[LengthBase, ...] = WORKLOAD_PRIOR,
    count: int = 8,
) -> tuple[tuple[float, float, float], ...]:
    """Deterministic (weight, q, kv) samples fitting the static mean chunk."""
    if workload.batch < 1 or workload.num_tokens < 1:
        raise ValueError(
            "a prefill workload needs a positive batch and token count;"
            f" got {workload.batch} and {workload.num_tokens}."
        )
    if workload.mean_chunk > workload.max_seqlen_q:
        raise ValueError(
            f"the mean chunk {workload.mean_chunk} exceeds max_seqlen_q"
            f" {workload.max_seqlen_q}."
        )
    draws = []
    for base in bases:
        if base.weight <= 0.0:
            continue
        # Sample the unscaled component. The static bounds clip it below.
        far = 1 << 40
        for component in base.components:
            quantiles = component.quantiles(capacity=far, count=count)
            share = base.weight * component.weight / count
            for length in quantiles:
                draws.append((share, length))
    if not draws:
        raise ValueError("the workload prior has no positive-weight base.")
    total = sum(share for share, _ in draws)
    draws = [(share / total, length) for share, length in draws]
    target = workload.mean_chunk

    def clipped_mean(log_scale):
        return sum(
            share * min(math.exp(log_scale) * length, workload.max_seqlen_q)
            for share, length in draws
        )

    low, high = -40.0, 40.0
    for _ in range(80):
        middle = 0.5 * (low + high)
        if clipped_mean(middle) < target:
            low = middle
        else:
            high = middle
    log_scale = 0.5 * (low + high)
    scale = math.exp(log_scale)
    samples = []
    for share, length in draws:
        scaled = scale * length
        n = min(scaled, workload.max_seqlen_k, workload.capacity)
        q = min(scaled, workload.max_seqlen_q, n)
        samples.append((share, q, n))
    return tuple(samples)


def mla_prefill_request_terms(
    block_q: int, block_kv: int, q_len: float, kv_len: float
) -> tuple[int, float, float, float]:
    """Q blocks, computed columns, items and query tokens of one sample."""
    blocks = int(math.ceil(q_len / block_q))
    columns = 0.0
    items = 0.0
    q_tokens = 0.0
    for index in range(blocks):
        q_count = min(block_q, q_len - index * block_q)
        first = kv_len - q_len + index * block_q
        end = first + q_count
        num_items = max(int(math.ceil(end / block_kv)), 1)
        items += num_items
        columns += (num_items - 1) * block_kv
        span = end - (num_items - 1) * block_kv
        tile = MLA_PREFILL_LIVE_TILE_COLUMNS
        if block_kv % tile == 0 and block_kv > tile:
            columns += tile * int(math.ceil(span / tile))
        else:
            columns += block_kv
        q_tokens += q_count
    return blocks, columns, items, q_tokens


def mla_prefill_request_cost(
    block_q: int,
    block_kv: int,
    group_rows: int,
    q_len: float,
    kv_len: float,
    constants: MlaPrefillCostConstants,
    num_heads: int,
) -> float:
    """One request's fitted time under the cost constants."""
    blocks, columns, items, q_tokens = mla_prefill_request_terms(
        block_q, block_kv, q_len, kv_len
    )
    work = block_q * num_heads * columns
    efficiency = (
        constants.block_q_factor(block_q)
        * constants.group_rows_factor(group_rows)
        * constants.block_kv_efficiency(block_kv)
    )
    return (
        efficiency * work
        + constants.c_blocks * blocks
        + constants.c_rows * blocks * block_q
        + constants.c_qcopy * q_tokens * num_heads
        + constants.c_item_rows * items * block_q * num_heads
    )


def mla_prefill_config_cost(
    block_q: int,
    block_kv: int,
    group_rows: int,
    *,
    samples: tuple[tuple[float, float, float], ...],
    constants: MlaPrefillCostConstants,
    num_heads: int,
) -> float:
    """The prior-weighted mean request time of one config."""
    return sum(
        weight
        * mla_prefill_request_cost(
            block_q, block_kv, group_rows, q_len, kv_len, constants, num_heads
        )
        for weight, q_len, kv_len in samples
    )


@dataclasses.dataclass(frozen=True)
class MlaPrefillCostConstants:
    """The chip's prefill cost constants and candidate domain."""

    c_blocks: float
    c_rows: float
    c_qcopy: float
    c_item_rows: float
    block_efficiency: tuple[tuple[int, float], ...]
    group_efficiency: tuple[tuple[int, float], ...]
    block_q_efficiency: tuple[tuple[int, float], ...]
    block_qs: tuple[int, ...]
    large_kv_block_qs: tuple[int, ...]
    group_rows_set: tuple[int, ...]
    width_block_kv_caps: tuple[tuple[int, int], ...] = ()
    max_block_kv: int = MLA_PREFILL_MAX_BLOCK_KV
    large_kv_from: int = 1024
    vmem_fraction: float = 0.75
    calibrated_on: str = ""

    def block_kv_efficiency(self, block_kv: int) -> float:
        return dict(self.block_efficiency).get(block_kv, 1.0)

    def block_kv_is_listed(self, block_kv: int) -> bool:
        return any(block == block_kv for block, _ in self.block_efficiency)

    def group_rows_factor(self, group_rows: int) -> float:
        return dict(self.group_efficiency).get(group_rows, 1.0)

    def group_rows_is_listed(self, group_rows: int) -> bool:
        return any(group == group_rows for group, _ in self.group_efficiency)

    def block_q_factor(self, block_q: int) -> float:
        return dict(self.block_q_efficiency).get(block_q, 1.0)

    def block_q_is_listed(self, block_q: int) -> bool:
        return any(block == block_q for block, _ in self.block_q_efficiency)

    def block_q_candidates(self, block_kv: int) -> tuple[int, ...]:
        if block_kv >= self.large_kv_from:
            return self.large_kv_block_qs
        return self.block_qs

    def width_block_kv_cap(self, block_q: int) -> int | None:
        return dict(self.width_block_kv_caps).get(block_q)


def mla_prefill_row_groups_for(
    block_q: int, group_rows: int, num_heads: int
) -> int | None:
    """The divisor of block_q that gives the requested rows per group."""
    if group_rows <= 0 or block_q <= 0 or num_heads <= 0:
        return None
    if (block_q * num_heads) % group_rows:
        return None
    row_groups = block_q * num_heads // group_rows
    if row_groups < 1 or block_q % row_groups:
        return None
    return row_groups


def mla_prefill_candidate_lattice(
    *,
    page_size: int,
    max_seqlen_k: int,
    capacity: int,
    constants: MlaPrefillCostConstants,
    num_heads: int,
) -> tuple[tuple[int, int, int], ...]:
    """Every (block_q, block_kv, row_groups) before the VMEM filter."""
    length_bound = 1 << (int(min(max_seqlen_k, capacity)) - 1).bit_length()
    top = min(constants.max_block_kv, max(NUM_LANES, length_bound))
    lattice = []
    for block_kv in mla_prefill_legal_block_kv(page_size, top):
        if constants.block_efficiency and not constants.block_kv_is_listed(
            block_kv
        ):
            continue
        for block_q in constants.block_q_candidates(block_kv):
            if (
                constants.block_q_efficiency
                and not constants.block_q_is_listed(block_q)
            ):
                continue
            width_cap = constants.width_block_kv_cap(block_q)
            if width_cap is not None and block_kv > width_cap:
                continue
            for group_rows in constants.group_rows_set:
                if (
                    constants.group_efficiency
                    and not constants.group_rows_is_listed(group_rows)
                ):
                    continue
                row_groups = mla_prefill_row_groups_for(
                    block_q, group_rows, num_heads
                )
                if row_groups is not None:
                    lattice.append((block_q, block_kv, row_groups))
    return tuple(lattice)


MLA_PREFILL_CALIBRATION = {
    chip: {
        dtype: MlaPrefillCostConstants(
            block_qs=(32, 64, 96, 128, 192, 256),
            large_kv_block_qs=(128, 256),
            group_rows_set=MLA_PREFILL_GROUP_ROWS_SET,
            width_block_kv_caps=((256, 512), (192, 640)),
            **parameters,
        )
        for dtype, parameters in table.items()
    }
    for chip, table in fitted_parameters.MLA_PREFILL_CALIBRATION.items()
}


_MLA_PREFILL_WARNED: set[tuple[str, str]] = set()


def _warn_mla_prefill_once(chip: str, cache_dtype: str) -> None:
    key = (chip, cache_dtype)
    if key in _MLA_PREFILL_WARNED:
        return
    _MLA_PREFILL_WARNED.add(key)
    warnings.warn(
        f"MLA prefill has no cost constants for {chip} / {cache_dtype};"
        " the max_seqlen-based rule picks the config.",
        stacklevel=3,
    )


def get_mla_prefill_cost_constants(
    chip: str, cache_dtype: str
) -> MlaPrefillCostConstants | None:
    """The chip's cost constants, or None when none are available."""
    table = MLA_PREFILL_CALIBRATION.get(chip)
    constants = None if table is None else table.get(cache_dtype)
    if constants is None and MLA_PREFILL_CALIBRATION:
        _warn_mla_prefill_once(chip, cache_dtype)
    return constants
