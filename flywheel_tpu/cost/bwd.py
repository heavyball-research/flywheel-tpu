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

"""Cost model and candidate lattice for dense backward attention."""

from __future__ import annotations

import dataclasses

from flywheel_tpu.softmax_attention.config import MIN_NUM_STAGES, BlockSizes

from . import fitted_parameters

BWD_SCORE_TILE_ELEMENTS = 1024 * 1024
BWD_COST_SCALE = 1e9


@dataclasses.dataclass(frozen=True)
class BwdBlockHeuristic:
    """Cost weights for one (device, dtype) table."""

    device: str
    dtype: str
    underfill: float
    overflow: float
    fold_underfill: float
    fold_overflow: float
    d64_overflow: float
    d64_threshold: float
    vector: float
    mask: float
    dma: float
    step: float
    tile: float
    compute: float = 1.0

    def feature_terms(
        self,
        *,
        num_heads: int,
        seq_len: int,
        head_dim: int,
        causal: bool,
        fold: int,
        block_q: int,
        block_kv: int,
        block_kv_compute: int,
    ) -> dict[str, float]:
        """The nine cost-model terms of one candidate, before pricing."""
        num_q_blocks = seq_len // block_q
        num_kv_blocks = seq_len // block_kv
        steps, masked_steps = 0, 0
        for kv_block in range(num_kv_blocks):
            first_q = _first_visible_q_block(
                kv_block, block_q, block_kv, causal
            )
            steps += num_q_blocks - first_q
            if causal:
                for q_block in range(first_q, num_q_blocks):
                    if q_block * block_q < kv_block * block_kv + block_kv - 1:
                        masked_steps += 1
        groups = num_heads // fold
        compute = (
            num_heads * steps * block_q * block_kv * head_dim / BWD_COST_SCALE
        )
        vector = num_heads * steps * block_q * block_kv / BWD_COST_SCALE
        mask = num_heads * masked_steps * block_q * block_kv / BWD_COST_SCALE
        underfill = overflow = d64_overflow = 0.0
        if fold > 1:
            # Stage q, do, k and v, then write dq, dk and dv once per group.
            dma = (
                num_heads
                * (14 * seq_len * head_dim + 8 * seq_len)
                / BWD_COST_SCALE
            )
            schedule_steps = groups
            kv_tiles = groups
            size = fold * seq_len * head_dim / BWD_SCORE_TILE_ELEMENTS
            underfill = compute / size
            overflow = compute * max(0.0, size - 1.0) ** 2
        else:
            # Per step: q, do, lse and di. Per q block: dq. Per kv block:
            # k, v, dk and dv.
            bytes_per_group = (
                steps * block_q * (4 * head_dim + 8)
                + 8 * num_kv_blocks * block_kv * head_dim
                + 2 * num_q_blocks * block_q * head_dim
            )
            dma = groups * bytes_per_group / BWD_COST_SCALE
            schedule_steps = groups * steps
            kv_tiles = groups * steps * (block_kv / block_kv_compute)
            size = block_q * block_kv_compute / BWD_SCORE_TILE_ELEMENTS
            underfill = compute / size
            overflow = compute * max(0.0, size - 1.0) ** 2
            if head_dim == 64:
                d64_overflow = (
                    compute * max(0.0, size - self.d64_threshold) ** 2
                )
        return {
            "compute": compute,
            "compute_underfill": underfill,
            "compute_overflow": overflow,
            "compute_d64_overflow": d64_overflow,
            "vector": vector,
            "mask": mask,
            "dma": dma,
            "steps": schedule_steps,
            "tiles": kv_tiles,
        }

    def cost(
        self,
        *,
        num_heads: int,
        seq_len: int,
        head_dim: int,
        causal: bool,
        fold: int,
        block_q: int,
        block_kv: int,
        block_kv_compute: int,
    ) -> float:
        """The time-unit cost of one candidate. Lower is better."""
        terms = self.feature_terms(
            num_heads=num_heads,
            seq_len=seq_len,
            head_dim=head_dim,
            causal=causal,
            fold=fold,
            block_q=block_q,
            block_kv=block_kv,
            block_kv_compute=block_kv_compute,
        )
        return (
            self.compute * terms["compute"]
            + self.underfill * terms["compute_underfill"]
            + self.overflow * terms["compute_overflow"]
            + self.d64_overflow * terms["compute_d64_overflow"]
            + self.vector * terms["vector"]
            + self.mask * terms["mask"]
            + self.dma * terms["dma"]
            + self.step * terms["steps"]
            + self.tile * terms["tiles"]
        )


BWD_TPU_V6_BF16 = BwdBlockHeuristic(**fitted_parameters.BWD_TPU_V6_BF16)

BWD_HEURISTICS: dict[tuple[str, str], BwdBlockHeuristic] = {
    (BWD_TPU_V6_BF16.device, BWD_TPU_V6_BF16.dtype): BWD_TPU_V6_BF16,
}


def _first_visible_q_block(
    kv_block: int, block_q: int, block_kv: int, causal: bool
) -> int:
    """Smallest q block whose last row sees kv block kv_block."""
    if not causal:
        return 0
    return max(0, -((-(kv_block * block_kv - block_q + 1)) // block_q))


BWD_GENERAL_BLOCKS = (1024, 2048)
BWD_KV_COMPUTE_BLOCKS = (256, 512, 1024)
BWD_FOLD_SEQS = (512, 1024)
BWD_FOLD_BLOCKS = (8, 4)
BWD_FOLD_KV_COMPUTE = 256
BWD_NUM_STAGES = MIN_NUM_STAGES
# For d256 non-causal builds, switch to a 1024-token kv compute tile from
# this sequence-length midpoint.
BWD_D256_KVC_1024_SEQ = 8192


@dataclasses.dataclass(frozen=True)
class BwdBlockCandidate:
    """One candidate point in the lattice."""

    block_sizes: BlockSizes
    head_fold: int


def bwd_fits_domain(
    *,
    num_heads: int,
    q_seq_len: int,
    kv_seq_len: int,
    head_dim: int,
    head_dim_v: int,
    causal_offset: int,
    token_major: bool,
    device_name: str,
    dtype: str,
) -> bool:
    supported_devices = {device for device, _ in BWD_HEURISTICS}
    supported_dtypes = {dt for _, dt in BWD_HEURISTICS}
    return (
        device_name in supported_devices
        and dtype in supported_dtypes
        and not token_major
        and q_seq_len == kv_seq_len
        and causal_offset == 0
        and head_dim == head_dim_v
        and head_dim in (64, 128, 256)
        and 512 <= q_seq_len <= 16384
        and 1 <= num_heads <= 1024
    )


def _bwd_kv_compute_for(
    head_dim: int, block_q: int, seq_len: int, causal: bool
) -> int:
    """The kv compute tile rule for the general kernel."""
    if head_dim != 256:
        return 256
    if block_q > 1024 and not causal and seq_len >= BWD_D256_KVC_1024_SEQ:
        return 1024 if block_q % 1024 == 0 else 512
    target = BWD_SCORE_TILE_ELEMENTS // block_q
    legal = [
        tile
        for tile in BWD_KV_COMPUTE_BLOCKS
        if tile <= block_q and block_q % tile == 0
    ]
    return min(legal, key=lambda tile: (abs(tile - target), tile))


def bwd_candidates(
    *, num_heads: int, seq_len: int, head_dim: int, causal: bool = True
) -> list[BwdBlockCandidate]:
    """The reduced legal lattice points that fit this square shape."""
    if seq_len in BWD_FOLD_SEQS:
        for fold in BWD_FOLD_BLOCKS:
            if num_heads % fold:
                continue
            return [
                BwdBlockCandidate(
                    block_sizes=BlockSizes(
                        block_q=seq_len,
                        block_kv=seq_len,
                        block_kv_compute=BWD_FOLD_KV_COMPUTE,
                        block_q_compute=seq_len,
                        num_stages=BWD_NUM_STAGES,
                    ),
                    head_fold=fold,
                )
            ]
        return []
    out: list[BwdBlockCandidate] = []
    for block in BWD_GENERAL_BLOCKS:
        if seq_len % block or block % 128:
            continue
        out.append(
            BwdBlockCandidate(
                block_sizes=BlockSizes(
                    block_q=block,
                    block_kv=block,
                    block_kv_compute=_bwd_kv_compute_for(
                        head_dim, block, seq_len, causal
                    ),
                    block_q_compute=block,
                    num_stages=BWD_NUM_STAGES,
                ),
                head_fold=1,
            )
        )
    return out
