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

"""Cost model and candidate lattice for contiguous KV-cache decode."""

from __future__ import annotations

import dataclasses
import math

from flywheel_tpu.length_prior import WORKLOAD_PRIOR, LengthBase
from flywheel_tpu.softmax_attention.config import vmem_limit_bytes
from flywheel_tpu.softmax_attention.kernels.decode import (
    kvcache_config_vmem_bytes,
)
from flywheel_tpu.softmax_attention.kv_layout import MIN_BLOCK_KV

from . import fitted_parameters
from .packed import KVCACHE_NUM_KV_STAGES, _kvcache_prior_samples

CONTIGUOUS_MAX_BLOCK_KV = 2048
CONTIGUOUS_SMEM_BUDGET_FRACTION = 0.59


@dataclasses.dataclass(frozen=True)
class ContiguousKvcacheCostConstants:
    """Cost constants for contiguous KV-cache decode, in milliseconds.

    c_item prices one batch row's item (one item is one step), c_full one
    fragment of a block whose keys all lie inside the row's length,
    c_partial one fragment of a row's last partial block, and c_key one
    (query head · head_dim · computed key) of MXU work. The staged cache load
    and dispatch floor are identical for every candidate of a build, so they
    do not enter a ranking. max_block_kv bounds the candidate lattice, and the
    two fractions are the VMEM and SMEM budget shares of the hard limits.

    c_occ_item and c_occ_stage add two occupancy terms: a per-row item count
    times the VMEM occupancy fraction, and a staged-token count times
    occupancy and KV heads. When both are zero, contiguous_config_cost uses
    the four-term model; otherwise it adds these terms.
    """

    c_item: float
    c_full_fragment: float
    c_partial_fragment: float
    c_key: float
    c_occ_item: float = 0.0
    c_occ_stage: float = 0.0
    max_block_kv: int = CONTIGUOUS_MAX_BLOCK_KV
    vmem_fraction: float = 0.8
    smem_budget_fraction: float = CONTIGUOUS_SMEM_BUDGET_FRACTION
    calibrated_on: str = ""

    @property
    def uses_occupancy(self) -> bool:
        """Whether the fitted constants price the VMEM-occupancy terms."""
        return self.c_occ_item != 0.0 or self.c_occ_stage != 0.0


CONTIGUOUS_KVCACHE_CALIBRATION = {
    chip: {
        dtype: ContiguousKvcacheCostConstants(**prices)
        for dtype, prices in table.items()
    }
    for chip, table in fitted_parameters.CONTIGUOUS_KVCACHE_CALIBRATION.items()
}


def get_contiguous_kvcache_cost_constants(
    device_name: str, cache_dtype: str
) -> ContiguousKvcacheCostConstants | None:
    """The contiguous constants for (chip, cache dtype), or None."""
    return CONTIGUOUS_KVCACHE_CALIBRATION.get(device_name, {}).get(cache_dtype)


def _kvcache_contiguous_row_terms(
    total_length: float, block_kv: int, compute_block: int
) -> tuple[float, float, float, float]:
    """One row's (items, full fragments, partial fragments, computed keys).

    An item is one block. A block is full when all block_kv of its keys lie
    inside the row's total length; the kernel runs its fragments in one
    straight-line pipeline. Only a row's last block is partial, and the
    kernel runs its live fragments in a dynamic loop that drains the
    pipeline per tile. Because compute_block divides block_kv, the computed
    key rows are exactly compute_block * ceil(total_length / compute_block).
    """
    items = math.ceil(total_length / block_kv)
    fragments = math.ceil(total_length / compute_block)
    remainder = total_length - (items - 1) * block_kv
    partial = math.ceil(remainder / compute_block)
    return items, fragments - partial, partial, compute_block * fragments


def prior_contiguous_feature_terms(
    block_kv: int,
    compute_block: int,
    *,
    batch: int,
    capacity: int,
    bases: tuple[LengthBase, ...] = WORKLOAD_PRIOR,
    quantile_count: int = 128,
    append: bool = True,
) -> tuple[float, float, float, float]:
    """Prior-mean (items, full fragments, partial fragments, computed keys).

    The one-item contiguous decode kernel runs one item per step and one
    fragment per pipeline pass, so these are its step and fragment counts.
    Each row's terms are linear in its length ceil functions, so the batch
    expectation is the sum of the per-draw means times batch.
    """
    items = 0.0
    full = 0.0
    partial = 0.0
    keys = 0.0
    for share, length in _kvcache_prior_samples(
        capacity, quantile_count, bases
    ):
        total_length = length + (1.0 if append else 0.0)
        row = _kvcache_contiguous_row_terms(
            total_length, block_kv, compute_block
        )
        items += share * row[0]
        full += share * row[1]
        partial += share * row[2]
        keys += share * row[3]
    return batch * items, batch * full, batch * partial, batch * keys


def prior_contiguous_occupancy_terms(
    block_kv: int,
    compute_block: int,
    *,
    batch: int,
    capacity: int,
    num_query_heads: int,
    num_kv_heads: int,
    head_dim: int,
    kv_itemsize: int,
    bases: tuple[LengthBase, ...] = WORKLOAD_PRIOR,
    quantile_count: int = 128,
    append: bool = True,
) -> tuple[float, float, float, float]:
    """Prior-mean occupancy terms of one (block, compute), in model units.

    Returns (items, full fragments, occ_item, occ_stage). The first two match
    prior_contiguous_feature_terms. The occupancy fraction is the kernel's
    VMEM scratch over the chip's limit; it is a compile-time function of the
    shape and the config.

        occ_item  = items · occ / batch
        occ_stage = block_kv · items · occ · num_kv_heads

    occ_item is the prior-mean per-row item count times occupancy, and
    occ_stage is the prior-mean staged-token count (block_kv per item) times
    occupancy and the KV head count. Both are zero-free for an in-domain
    build, so a nonzero fitted coefficient always contributes.
    """
    items, full, _, _ = prior_contiguous_feature_terms(
        block_kv,
        compute_block,
        batch=batch,
        capacity=capacity,
        bases=bases,
        quantile_count=quantile_count,
        append=append,
    )
    occurrence = (
        kvcache_config_vmem_bytes(
            block_kv,
            compute_block,
            KVCACHE_NUM_KV_STAGES,
            1,
            num_query_heads=num_query_heads,
            num_kv_heads=num_kv_heads,
            head_dim=head_dim,
            kv_itemsize=kv_itemsize,
            batch=batch,
        )
        / vmem_limit_bytes()
    )
    return (
        items,
        full,
        items * occurrence / batch,
        block_kv * items * occurrence * num_kv_heads,
    )


def contiguous_config_cost(
    block_kv: int,
    compute_block: int,
    *,
    batch: int,
    capacity: int,
    num_query_heads: int,
    head_dim: int,
    constants: ContiguousKvcacheCostConstants,
    append: bool = True,
    bases: tuple[LengthBase, ...] = WORKLOAD_PRIOR,
    num_kv_heads: int | None = None,
    kv_itemsize: int | None = None,
) -> float:
    """The prior-weighted selection cost of one (block, compute), in ms.

    Only the candidate-dependent terms are priced: the staged cache load and
    the per-call floor are the same for every candidate of a build. The
    computed keys are compute_block * ceil(T / compute_block) exactly, because
    compute_block divides block_kv divides the capacity.

    With occupancy constants (constants.uses_occupancy) the cost adds the
    occupancy terms, which need the KV head count and the cache element size;
    both are compile-time. When the occupancy constants are zero, the result
    is the four-term model and num_kv_heads and kv_itemsize are not needed.
    """
    items, full, partial, keys = prior_contiguous_feature_terms(
        block_kv,
        compute_block,
        batch=batch,
        capacity=capacity,
        bases=bases,
        append=append,
    )
    cost = (
        constants.c_item * items
        + constants.c_full_fragment * full
        + constants.c_partial_fragment * partial
        + constants.c_key * num_query_heads * head_dim * keys
    )
    if constants.uses_occupancy:
        if num_kv_heads is None or kv_itemsize is None:
            raise ValueError(
                "occupancy constants need num_kv_heads and kv_itemsize;"
                f" got {num_kv_heads=} and {kv_itemsize=}."
            )
        _, _, occ_item, occ_stage = prior_contiguous_occupancy_terms(
            block_kv,
            compute_block,
            batch=batch,
            capacity=capacity,
            num_query_heads=num_query_heads,
            num_kv_heads=num_kv_heads,
            head_dim=head_dim,
            kv_itemsize=kv_itemsize,
            bases=bases,
            append=append,
        )
        cost += constants.c_occ_item * occ_item
        cost += constants.c_occ_stage * occ_stage
    return cost


# Supported shape domain for contiguous KV-cache decode. A build outside it
# keeps the tuned table or the analytic default instead of extrapolating.
CONTIGUOUS_MIN_CAPACITY = 2048
CONTIGUOUS_MAX_CAPACITY = 32768
CONTIGUOUS_MAX_BATCH = 512
CONTIGUOUS_HEAD_DIMS = (128, 256)
CONTIGUOUS_MIN_KV_HEADS = 2
CONTIGUOUS_MAX_KV_HEADS = 16
CONTIGUOUS_MAX_QUERY_HEADS = 32
CONTIGUOUS_COMPUTE_BLOCKS = (128, 256, 512, 1024, 2048, 4096, 8192)


def contiguous_in_measured_domain(
    *,
    batch: int,
    capacity: int,
    num_query_heads: int,
    num_kv_heads: int,
    head_dim: int,
) -> bool:
    """Whether the supported domain covers this build's shape.

    The bounds are capacities 2048 through 32768, batches 2 through 512, head
    dimensions 128 and 256, and 2 through 16 KV heads. Query heads may exceed
    KV heads (GQA), up to CONTIGUOUS_MAX_QUERY_HEADS and as a whole multiple
    of them.
    """
    if not 2 <= batch <= CONTIGUOUS_MAX_BATCH:
        return False
    if not CONTIGUOUS_MIN_CAPACITY <= capacity <= CONTIGUOUS_MAX_CAPACITY:
        return False
    if capacity % MIN_BLOCK_KV:
        return False
    if head_dim not in CONTIGUOUS_HEAD_DIMS:
        return False
    if not CONTIGUOUS_MIN_KV_HEADS <= num_kv_heads <= CONTIGUOUS_MAX_KV_HEADS:
        return False
    if not num_kv_heads <= num_query_heads <= CONTIGUOUS_MAX_QUERY_HEADS:
        return False
    return num_query_heads % num_kv_heads == 0


def contiguous_candidate_configs(
    *,
    batch: int,
    capacity: int,
    num_query_heads: int,
    num_kv_heads: int,
    head_dim: int,
    kv_itemsize: int,
    constants: ContiguousKvcacheCostConstants,
) -> tuple[tuple[int, int], ...]:
    """The VMEM-legal (block_kv, block_kv_compute) candidates.

    Every VMEM-legal block is kept because a smaller block changes the item
    count, the number of partial blocks, and the staged buffer footprint, and
    can win at short or spiky lengths. Every block is 128-aligned and divides
    the capacity; every compute block is a 128-aligned power of two that
    divides the block. The kernel runs one item a step, so VMEM is exact at
    one item.
    """
    max_block = min(capacity, constants.max_block_kv)
    max_block -= max_block % MIN_BLOCK_KV
    budget = constants.vmem_fraction * vmem_limit_bytes()
    candidates = []
    for compute_block in CONTIGUOUS_COMPUTE_BLOCKS:
        if compute_block > max_block or capacity % compute_block:
            continue
        for block_kv in range(max_block, compute_block - 1, -MIN_BLOCK_KV):
            if capacity % block_kv or block_kv % compute_block:
                continue
            required = kvcache_config_vmem_bytes(
                block_kv,
                compute_block,
                KVCACHE_NUM_KV_STAGES,
                1,
                num_query_heads=num_query_heads,
                num_kv_heads=num_kv_heads,
                head_dim=head_dim,
                kv_itemsize=kv_itemsize,
                batch=batch,
            )
            if required <= budget:
                candidates.append((block_kv, compute_block))
    return tuple(candidates)
