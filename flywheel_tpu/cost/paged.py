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

"""Cost model and candidate lattice for paged variable-length attention."""

from __future__ import annotations

import dataclasses
import functools
import math

from flywheel_tpu.core.tiling import round_up
from flywheel_tpu.core.tpu import BF16_TILE_ROWS, NUM_LANES
from flywheel_tpu.length_prior import bases_at_mean
from flywheel_tpu.softmax_attention.config import (
    FWD_BLOCKS,
    FWD_KV_COMPUTE_BLOCKS,
    MIN_Q_TILES_PER_BLOCK,
    BlockSizes,
    next_pow2,
    pick_tile,
    vmem_limit_bytes,
)

from . import fitted_parameters

MAX_FRAGMENT_ROWS = 1024
MAX_PAGED_BLOCK_AREA = 2048 * 1024
PAGED_MAX_BLOCK_Q = 512
PAGED_KV_PER_Q_BLOCK = 4
PAGED_MAX_BLOCK_KV = 1024
PAGED_WINDOW_BLOCK = 512


def _paged_q_compute_cap(gqa_fold: int) -> int:
    head_tile_rows = MAX_FRAGMENT_ROWS // gqa_fold
    return max(BF16_TILE_ROWS, 1 << (head_tile_rows.bit_length() - 1))


def paged_q_bucket(max_seqlen_q: int, total_q: int) -> int:
    """The static q bound dispatch buckets the tile cache on."""
    return min(next_pow2(max_seqlen_q), round_up(total_q, NUM_LANES))


def paged_kv_bucket(max_seqlen_k: int, capacity: int) -> int:
    return min(next_pow2(max_seqlen_k), capacity)


def _paged_lattice(
    *,
    max_seqlen_q_bucket: int,
    max_seqlen_k_bucket: int,
    page_size: int,
    gqa_fold: int,
    has_window: bool,
    cap_area: bool = True,
) -> list[BlockSizes]:
    """Every build the constraints admit, before the VMEM filter."""
    block_cap = PAGED_WINDOW_BLOCK if has_window else FWD_BLOCKS[0]
    kv_block_cap = max(min(max_seqlen_k_bucket, block_cap), page_size)
    max_kv_pages = kv_block_cap // page_size
    kv_blocks = [
        page_size * (max_kv_pages >> shift)
        for shift in range(max_kv_pages.bit_length())
    ]
    min_kv_block = min(FWD_KV_COMPUTE_BLOCKS[0], kv_blocks[0])
    kv_blocks = [block_kv for block_kv in kv_blocks if block_kv >= min_kv_block]
    q_block_cap = min(max(max_seqlen_q_bucket, FWD_BLOCKS[-1]), block_cap)
    q_compute_cap = _paged_q_compute_cap(gqa_fold)
    return [
        BlockSizes(
            block_q=block_q,
            block_kv=block_kv,
            block_kv_compute=pick_tile(FWD_KV_COMPUTE_BLOCKS, block_kv),
            block_q_compute=min(
                q_compute_cap, block_q // MIN_Q_TILES_PER_BLOCK
            ),
        )
        for block_q in FWD_BLOCKS
        if block_q <= q_block_cap
        for block_kv in kv_blocks
        if not cap_area or gqa_fold * block_q * block_kv <= MAX_PAGED_BLOCK_AREA
    ]


def paged_candidates(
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
    return_lse: bool = False,
    rotary_dtype: str | None = None,
    kv_dtype: str = "bfloat16",
    capacity: int | None = None,
) -> tuple[BlockSizes, ...]:
    """Legal builds for one static shape, in lattice order."""
    del nseqs
    # pylint: disable=import-outside-toplevel
    from flywheel_tpu.softmax_attention.kernels.fwd_paged import (
        estimate_vmem_bytes,
    )
    from flywheel_tpu.softmax_attention.mxu.config import (
        paged_uses_mxu_pipeline,
    )

    if capacity is None:
        capacity = max(max_seqlen_k, page_size)
    gqa_fold = num_q_heads // num_kv_heads
    q_bound = paged_q_bucket(max_seqlen_q, total_q)
    kv_bound = paged_kv_bucket(max_seqlen_k, capacity)
    blocks = _paged_lattice(
        max_seqlen_q_bucket=q_bound,
        max_seqlen_k_bucket=kv_bound,
        page_size=page_size,
        gqa_fold=gqa_fold,
        has_window=has_window,
    )
    limit = vmem_limit_bytes()
    return tuple(
        block
        for block in blocks
        if estimate_vmem_bytes(
            block,
            head_dim=head_dim,
            return_lse=return_lse,
            rotary_dtype=rotary_dtype,
            gqa_fold=gqa_fold,
            kv_dtype=kv_dtype,
            uses_mxu_pipeline=paged_uses_mxu_pipeline(
                block_sizes=block, head_dim=head_dim
            ),
        )
        <= limit
    )


PAGED_HEAD_PAIRS = (
    (8, 8),
    (16, 16),
    (32, 32),
    (8, 1),
    (16, 2),
    (16, 4),
    (32, 4),
    (32, 8),
)
PAGED_HEAD_DIMS = (128,)
PAGED_PAGE_SIZES = (128,)


PAGED_FEATURE_KEYS = (
    "const",
    "program",
    "kv_stage",
    "qtiles",
    "pad",
    "fragments",
    "work",
)


@dataclasses.dataclass(frozen=True)
class PagedBlockHeuristic:
    """Fitted prices of the seven paged cost terms."""

    device: str
    dtype: str
    const: float
    program: float
    kv_stage: float
    qtiles: float
    pad: float
    fragments: float
    work: float

    def cost(self, terms: dict[str, float]) -> float:
        return sum(
            getattr(self, key) * terms[key] for key in PAGED_FEATURE_KEYS
        )


PAGED_TPU_V6_BF16 = PagedBlockHeuristic(**fitted_parameters.PAGED_TPU_V6_BF16)

PAGED_HEURISTICS: dict[tuple[str, str], PagedBlockHeuristic] = {
    (PAGED_TPU_V6_BF16.device, PAGED_TPU_V6_BF16.dtype): PAGED_TPU_V6_BF16,
}


def paged_fits_domain(
    *,
    num_q_heads: int,
    num_kv_heads: int,
    head_dim: int,
    page_size: int,
    device_name: str,
    dtype: str,
) -> bool:
    return (
        (device_name, dtype) in PAGED_HEURISTICS
        and (num_q_heads, num_kv_heads) in PAGED_HEAD_PAIRS
        and head_dim in PAGED_HEAD_DIMS
        and page_size in PAGED_PAGE_SIZES
    )


def _paged_feature_terms(
    *, visits: int, pad: int, program: int, block: BlockSizes
) -> dict[str, float]:
    q_tiles = block.block_q // block.block_q_compute
    kv_tiles = block.block_kv // block.block_kv_compute
    return {
        "const": 1.0,
        "program": float(program),
        "kv_stage": float(visits * block.block_kv),
        "qtiles": float(visits * q_tiles),
        "pad": float(pad),
        "fragments": float(visits * q_tiles * kv_tiles),
        "work": float(visits * block.block_q * block.block_kv),
    }


def _paged_prior_sample_terms(
    length: int, nseqs: int, num_kv_heads: int, block: BlockSizes, causal: bool
) -> dict[str, float]:
    q_blocks = math.ceil(length / block.block_q)
    pad = q_blocks * block.block_q - length
    visits = 0
    for j in range(q_blocks):
        seen = min((j + 1) * block.block_q, length) if causal else length
        kv_blocks = math.ceil(seen / block.block_kv)
        visits += kv_blocks
        pad += kv_blocks * block.block_kv - seen
    padded_total = round_up(length * nseqs, NUM_LANES)
    program = num_kv_heads * (padded_total // block.block_q + 2 * nseqs)
    return _paged_feature_terms(
        visits=visits * nseqs, pad=pad * nseqs, program=program, block=block
    )


@functools.lru_cache(maxsize=None)
def _paged_expected_terms_cached(
    total_q: int,
    nseqs: int,
    num_kv_heads: int,
    block: BlockSizes,
    causal: bool,
) -> dict[str, float]:
    mean = total_q / nseqs
    bases = bases_at_mean(mean)
    count = 64
    len_capacity = max(int(mean * 8), 1024)
    totals = {key: 0.0 for key in PAGED_FEATURE_KEYS}
    for base in bases:
        samples = tuple(
            max(
                int(
                    round(
                        base.quantile((k + 0.5) / count, capacity=len_capacity)
                    )
                ),
                1,
            )
            for k in range(count)
        )
        acc = {key: 0.0 for key in PAGED_FEATURE_KEYS}
        for length in samples:
            terms = _paged_prior_sample_terms(
                length, nseqs, num_kv_heads, block, causal
            )
            for key in PAGED_FEATURE_KEYS:
                acc[key] += terms[key]
        for key in PAGED_FEATURE_KEYS:
            totals[key] += base.weight * acc[key] / count
    return totals


def paged_expected_feature_terms(
    *,
    total_q: int,
    nseqs: int,
    max_seqlen_q: int,
    max_seqlen_k: int,
    page_size: int,
    num_q_heads: int,
    num_kv_heads: int,
    head_dim: int,
    block: BlockSizes,
    causal: bool = True,
    has_window: bool = False,
    capacity: int | None = None,
) -> dict[str, float]:
    """Deployment prices under the shared prior with equal q and k lengths."""
    del max_seqlen_q, max_seqlen_k, page_size, num_q_heads, head_dim
    del has_window, capacity
    return dict(
        _paged_expected_terms_cached(
            int(total_q), int(nseqs), int(num_kv_heads), block, bool(causal)
        )
    )
