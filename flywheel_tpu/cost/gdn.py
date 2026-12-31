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

"""Cost model and candidate lattice for GDN prefill."""

from __future__ import annotations

import dataclasses
import math

from flywheel_tpu.core.tpu import NUM_SUBLANES
from flywheel_tpu.length_prior import bases_at_mean

from . import fitted_parameters

GDN_HALO_ROWS = 16
GDN_COST_SCALE = 1e9
# A sequence's start row is uniformly distributed modulo NUM_SUBLANES, so its
# expected misalignment is (NUM_SUBLANES - 1) / 2 rows. The runtime model has
# no per-sequence start, so expected costs add this mean offset to each sampled
# length.
GDN_EXPECTED_ALIGN_OFFSET = (NUM_SUBLANES - 1) / 2


def _gdn_linear_terms(
    *,
    num_tokens: int,
    nseqs: int,
    n_kq: int,
    n_v: int,
    d_k: int,
    d_v: int,
    kernel_size: int,
    chunk: int,
    tiles: float,
    steps: float,
    pad_rows: float,
) -> dict[str, float]:
    """The ten cost terms, given the tile, step and padding counts.

    Only `tiles`, `steps`, `halo` and `pad` depend on how the packed batch is
    cut; the rest are proportional to the token count, the sequence count or
    the shape. `pad_rows` is the rows inside partially used tiles: a 1024-row
    tile holding a 512-token sequence still pays for the other half.
    """
    dim = n_kq * d_k * 2 + n_v * d_v
    state_bytes = n_v * d_k * d_v * 4 + (kernel_size - 1) * dim * 4
    return {
        "const": 1.0,
        "program": nseqs,
        "step": steps,
        "tile": tiles,
        "dma": (
            (num_tokens * (dim + n_v * d_v) * 2 + nseqs * state_bytes * 2)
            / GDN_COST_SCALE
        ),
        "halo": tiles * GDN_HALO_ROWS * dim * 4 / GDN_COST_SCALE,
        "chunk_math": num_tokens * chunk * n_v * d_k / GDN_COST_SCALE,
        "state_math": num_tokens * n_v * d_k * d_v / GDN_COST_SCALE,
        "conv_math": num_tokens * kernel_size * dim / GDN_COST_SCALE,
        "pad": pad_rows * dim * 4 / GDN_COST_SCALE,
    }


def gdn_expected_feature_terms(
    *,
    num_tokens: int,
    nseqs: int,
    n_kq: int,
    n_v: int,
    d_k: int,
    d_v: int,
    kernel_size: int,
    tile: int,
    chunk: int,
) -> dict[str, float]:
    """The cost-model terms averaged over the shared length prior.

    The batch mean is a compile-time constant, the per-sequence split is not,
    so each base of flywheel_tpu/length_prior is evaluated at that mean (with
    the expected sublane misalignment added) and the per-sequence tile / step
    counts are weighted by the base's traffic share, then scaled by the
    sequence count. The prior and its scaling are fixed here: a caller cannot
    substitute a different distribution.
    """
    if nseqs <= 0:
        raise ValueError(f"nseqs must be positive; got {nseqs}.")
    mean = num_tokens / nseqs
    bases = bases_at_mean(mean)
    expected_tiles = 0.0
    expected_steps = 0.0
    expected_pad = 0.0
    for base in bases:
        base_tiles, base_steps = base.expected_tile_and_step(
            tile,
            chunk,
            offset=GDN_EXPECTED_ALIGN_OFFSET,
            capacity=num_tokens,
        )
        expected_tiles += base.weight * base_tiles
        expected_steps += base.weight * base_steps
        # Rows reserved past the sequence's own rows: tile * E[tiles] minus the
        # rows actually occupied (the sampled length plus its misalignment).
        base_pad = max(
            0.0, tile * base_tiles - (mean + GDN_EXPECTED_ALIGN_OFFSET)
        )
        expected_pad += base.weight * base_pad
    return _gdn_linear_terms(
        num_tokens=num_tokens,
        nseqs=nseqs,
        n_kq=n_kq,
        n_v=n_v,
        d_k=d_k,
        d_v=d_v,
        kernel_size=kernel_size,
        chunk=chunk,
        tiles=nseqs * expected_tiles,
        steps=nseqs * expected_steps,
        pad_rows=nseqs * expected_pad,
    )


@dataclasses.dataclass(frozen=True)
class GdnBlockHeuristic:
    """Cost weights and domain limits for one (device, dtype) table."""

    device: str
    dtype: str
    const: float
    program: float
    step: float
    tile: float
    dma: float
    halo: float
    chunk_math: float
    state_math: float
    conv_math: float
    pad: float = 0.0

    def feature_terms(
        self,
        *,
        num_tokens: int,
        nseqs: int,
        n_kq: int,
        n_v: int,
        d_k: int,
        d_v: int,
        kernel_size: int,
        tile: int,
        chunk: int,
    ) -> dict[str, float]:
        """The cost-model terms of one candidate, before pricing.

        Prices the unknown split averaged over the shared length prior scaled
        to the batch mean.
        """
        return gdn_expected_feature_terms(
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

    def cost(self, **kwargs) -> float:
        """The time-unit cost of one candidate; lower is better."""
        terms = self.feature_terms(**kwargs)
        return (
            self.const * terms["const"]
            + self.program * terms["program"]
            + self.step * terms["step"]
            + self.tile * terms["tile"]
            + self.dma * terms["dma"]
            + self.halo * terms["halo"]
            + self.chunk_math * terms["chunk_math"]
            + self.state_math * terms["state_math"]
            + self.conv_math * terms["conv_math"]
            + self.pad * terms["pad"]
        )


GDN_TPU_V6_BF16 = GdnBlockHeuristic(**fitted_parameters.GDN_TPU_V6_BF16)

GDN_HEURISTICS: dict[tuple[str, str], GdnBlockHeuristic] = {
    (GDN_TPU_V6_BF16.device, GDN_TPU_V6_BF16.dtype): GDN_TPU_V6_BF16,
}


GDN_PREFILL_TILES = (128, 256, 512, 1024)
# Supported (query, value) head pairs.
GDN_HEAD_PAIRS = frozenset(
    {(8, 8), (8, 16), (8, 32), (16, 16), (16, 32), (16, 64), (32, 32), (32, 64)}
)
GDN_DEFAULT_TILE = 128
GDN_DEFAULT_CHUNK = 64
# Value tiles narrower than two sublane rows of 128-element vectors underfill
# the per-chunk math, so the 8-value-head build uses chunk 128.
GDN_WIDE_CHUNK_NV_DV = 1024
# A 1024-row tile unrolls 16 math chunks and is enabled only for long
# sequences with enough packed tokens.
GDN_TILE_1024_MIN_SEQ = 8192
GDN_TILE_1024_MIN_TOKENS = 16384
# The 8-query / 32-value head build (dim 6144) needs enough packed tokens
# before using a 512-row tile.
GDN_V32_DIM6144_TILE512_TOKENS = 8192
# Wide-value tile gate: a 512-row tile needs at least 8192 packed tokens and
# is disabled for convolution kernels of size 8 or more.
GDN_WIDE_DIM = 8192
GDN_WIDE_TILE_TOKEN_FLOOR = 8192
GDN_WIDE_TILE_MAX = 256


def _gdn_round_up(value: float, multiple: int) -> int:
    return int(math.ceil(value / multiple) * multiple)


def _gdn_vmem_tile_cap(dim: int, n_v: int, chunk: int, kernel_size: int) -> int:
    """The PER_SEQ VMEM ceiling for one DMA tile.

    The ceiling is set mainly by the value-head count (the recurrent state
    lives in VMEM): 32 value heads cap at the 512 tile, 64 at 128. A 1024-row
    tile is allowed only for 8/16 value heads at kernel <= 4 and exceeds VMEM
    for 16 value heads at dim 6144 with an 8-tap conv or for 32 value heads at
    dim 6144.
    """
    if n_v >= 64:
        return 128
    if chunk > 64:
        if n_v >= 32:
            return 256 if dim >= 8192 else 512
        return 512
    if n_v >= 32:
        return 256 if dim >= 12288 else 512
    if n_v >= 16 and kernel_size >= 8:
        return 512
    return 1024


def _gdn_cap_len(*, num_tokens: int, nseqs: int) -> float:
    """The sequence length that caps the tile lattice: the batch mean.

    Tiles above the batch mean make short sequences pay for a full oversized
    tile, so the production lattice caps at the mean rather than the prior's
    99th percentile.
    """
    return num_tokens / nseqs


def gdn_fits_domain(
    *,
    num_tokens: int,
    nseqs: int,
    n_kq: int,
    n_v: int,
    d_k: int,
    d_v: int,
    kernel_size: int,
    device_name: str,
    dtype: str,
) -> bool:
    """Whether this prefill shape is inside the supported domain.

    Every argument is a compile-time constant. The supported domain requires
    d_k = d_v = 128, bf16, and one of the listed head pairs. Below an average
    sequence length of 1024, single-tile pipeline latency dominates, so the
    heuristic declines unless the packed batch has at least 4096 tokens.
    """
    if device_name not in {device for device, _ in GDN_HEURISTICS}:
        return False
    if dtype not in {dt for _, dt in GDN_HEURISTICS}:
        return False
    if d_k != 128 or d_v != 128:
        return False
    if (n_kq, n_v) not in GDN_HEAD_PAIRS:
        return False
    if kernel_size not in (2, 4, 8):
        return False
    if num_tokens <= 0 or nseqs <= 0:
        return False
    seq = num_tokens / nseqs
    if not (256 <= seq <= 131072 and (seq >= 1024 or num_tokens >= 4096)):
        return False
    return True


def _gdn_lattice(
    *,
    num_tokens: int,
    n_kq: int,
    n_v: int,
    d_k: int,
    d_v: int,
    kernel_size: int,
    cap_len: float,
) -> list[tuple[int, int]]:
    """The reduced lattice given the single-sequence length cap.

    `cap_len` is the only length input. Production passes the batch mean
    (`_gdn_cap_len`).
    """
    dim = n_kq * d_k * 2 + n_v * d_v
    chunk = 128 if n_v * d_v <= GDN_WIDE_CHUNK_NV_DV else GDN_DEFAULT_CHUNK
    out: list[tuple[int, int]] = []
    for tile in GDN_PREFILL_TILES:
        if tile % chunk:
            continue
        if tile > 512 and (
            cap_len < GDN_TILE_1024_MIN_SEQ
            or num_tokens < GDN_TILE_1024_MIN_TOKENS
        ):
            continue
        actual = min(
            tile,
            _gdn_round_up(num_tokens, chunk),
            _gdn_round_up(cap_len, chunk),
        )
        if actual > _gdn_vmem_tile_cap(dim, n_v, chunk, kernel_size):
            continue
        if (
            n_v >= 32
            and dim == 6144
            and actual > 256
            and num_tokens < GDN_V32_DIM6144_TILE512_TOKENS
        ):
            continue
        if (
            dim >= GDN_WIDE_DIM
            and actual > GDN_WIDE_TILE_MAX
            and (num_tokens < GDN_WIDE_TILE_TOKEN_FLOOR or kernel_size >= 8)
        ):
            continue
        if (actual, chunk) not in out:
            out.append((actual, chunk))
    return out


def gdn_candidates(
    *,
    num_tokens: int,
    nseqs: int,
    n_kq: int,
    n_v: int,
    d_k: int,
    d_v: int,
    kernel_size: int,
) -> list[tuple[int, int]]:
    """The reduced lattice points production may choose from.

    Static inputs only: the cap is the batch mean.
    """
    return _gdn_lattice(
        num_tokens=num_tokens,
        n_kq=n_kq,
        n_v=n_v,
        d_k=d_k,
        d_v=d_v,
        kernel_size=kernel_size,
        cap_len=_gdn_cap_len(num_tokens=num_tokens, nseqs=nseqs),
    )
