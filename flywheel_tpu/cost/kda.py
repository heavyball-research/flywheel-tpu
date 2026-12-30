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

"""Cost model and candidate lattice for KDA prefill."""

from __future__ import annotations

import dataclasses
import itertools

from flywheel_tpu.core.tpu import F32_BYTES, NUM_LANES, NUM_SUBLANES
from flywheel_tpu.length_prior import bases_at_mean

from . import fitted_parameters
from .fitted_parameters import KDA_SERIALIZED_FACTOR, KDA_TILE_STREAM_LIMIT

KDA_MIB = 2**20

# Legal DMA tiles: multiples of the 16-row bf16 stage tile. 64 is the narrowest
# tile and the only tile the 64-value-head build compiles at; 128 is the kernel
# default; 512 is the widest supported tile. A 1024 tile exceeds VMEM for the
# supported head counts.
KDA_PREFILL_TILES = (64, 128, 256, 512)
# Chunk lattice. 64 is the widest chunk that packs heads side by side along
# lanes (pack = 128 // chunk); 32 is lane-padded and still improves per-chunk
# math enough to remain legal; 16 is excluded because an additive per-chunk
# term cannot rank it without disturbing the tile ranking. 128 and 256 are
# single-head chunks.
KDA_PREFILL_CHUNKS = (32, 64, 128, 256)
KDA_DEFAULT_TILE = 128
KDA_DEFAULT_CHUNK = 64
# Supported domain: d_k = d_v = 128, bf16, and the (n_kq, n_v) pairs KDA
# prefill is built for. The cost model itself is shape-generic; these bounds
# state where a fitted weight table applies. The 64-query / 64-value build
# (dim 24576) is absent because no tile and chunk fits VMEM.
KDA_HEAD_PAIRS = frozenset({(8, 16), (16, 16), (16, 32), (32, 32), (32, 64)})
KDA_HALO_ROWS = 16
KDA_COST_SCALE = 1e9


def kda_vmem_tile_cap(
    *, dim: int, n_v: int, chunk: int, kernel_size: int = 4
) -> int:
    """The largest tile supported for this (n_v, dim, kernel, chunk) family.

    VMEM depends on (n_kq, n_v, kernel_size, tile, chunk), not on sequence
    length or count. The value heads set the scale because the recurrent state
    `[n_v, d_k, d_v]` and the inverse temporaries live in VMEM; the linear
    width and convolution history determine the rest.
    """
    if n_v >= 64:
        # dim 24576 (the 64-query build) fits no tile at any chunk. For dim
        # 16384, a 128-row tile is slower than 64 rows, so the ceiling stays at
        # 64 rows.
        if dim > 16384:
            return 0
        return 64
    if n_v >= 32:
        # dim 12288 (32 q-heads) fits the 256 tile only at chunk <= 64; the
        # narrower 8192 build allows 256 up to chunk 256.
        if chunk <= 64:
            return 256 if dim <= 12288 else 128
        # Kernel 8's conv history overflows the wide value head at large
        # chunks: (16 q, 32 v, d 128, k8) fits 256:64 but exceeds VMEM at
        # 256:128 and 256:256, while kernel 4 fits all three.
        if kernel_size >= 8 and dim > 4096:
            return 128
        return 256 if dim <= 8192 else 128
    if chunk > 128:
        # (16,16) 512:256 exceeds VMEM; the narrower 8-query / 16-value build
        # (dim 4096) allows it.
        return 512 if dim <= 4096 else 256
    return 512


def kda_round_up(value: float, multiple: int) -> int:
    # The length cap comes from the prior's q99 and is a float; the lattice
    # must still hand the kernel an integer tile.
    return int(-(-value // multiple) * multiple)


def kda_inverse_dots(chunk: int) -> int:
    """Batched MXU dots of one invert_triangular_matrix call.

    Mirrors compute_kda.invert_triangular_matrix: base 4x4 blocks, then levels
    that combine BLOCKS_PER_LEVEL (= 4) blocks at a time, each level being one
    product chain of length ceil(log2(4)) = 2 plus the two setup dots.
    """
    blocks_per_level = 4
    base = 4
    if chunk % KDA_HALO_ROWS:
        return 1  # chunk < 16: one HIGHEST-precision level
    level_sizes = [base]
    while level_sizes[-1] < chunk:
        level_sizes.append(min(level_sizes[-1] * blocks_per_level, chunk))

    def chain_levels(size: int) -> int:
        return max((size - 1).bit_length() - 1, 0)

    dots = chain_levels(level_sizes[0])
    dots = dots + 1 if dots else 0
    for lo, hi in itertools.pairwise(level_sizes):
        dots += chain_levels(hi // lo) + 2
    return dots


def kda_chunk_legal(chunk: int, kernel_size: int) -> bool:
    """The wrapper's launch checks on compute_chunk_size."""
    if chunk <= 0 or chunk % KDA_HALO_ROWS or chunk <= kernel_size - 1:
        return False
    block = KDA_HALO_ROWS * 4
    while block < chunk:
        if chunk % block:
            return False
        block *= 4
    return True


def kda_explicit_bytes(
    *,
    n_kq: int,
    n_v: int,
    d_k: int,
    d_v: int,
    kernel_size: int,
    tile: int,
) -> int:
    """The exact PER_SEQ scratch rings of one tile, in bytes.

    qkv / g / b / out are two-slot double buffers; the conv and recurrent
    checkpoints are five f32 buffers each (two in, two out, one carry). The b
    buffer is one f32 sublane row per linear row.
    """
    dim = 2 * n_kq * d_k + n_v * d_v
    gdim = n_v * d_k
    slots = 2
    vdim = n_v * d_v
    conv = (kernel_size - 1) * dim
    state = n_v * d_k * d_v
    aligned_nv = kda_round_up(n_v, NUM_LANES)
    out_rows = tile + KDA_HALO_ROWS
    return (
        slots * tile * dim * 2
        + slots * tile * gdim * 2
        + slots * tile * aligned_nv * F32_BYTES
        + slots * out_rows * vdim * 2
        + (2 * slots + 1) * conv * F32_BYTES
        + (2 * slots + 1) * state * F32_BYTES
    )


# A sequence's start row is uniformly distributed modulo NUM_SUBLANES, so its
# expected start misalignment is (NUM_SUBLANES - 1) / 2 rows. The runtime
# model has no per-sequence start, so expected costs add this mean offset to
# each sampled length.
KDA_EXPECTED_ALIGN_OFFSET = (NUM_SUBLANES - 1) / 2


def _kda_linear_terms(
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
    pad_rows: float = 0.0,
) -> dict[str, float]:
    """The cost terms, given the exact tile count.

    Only `tiles` depends on how the packed batch is cut; `program` counts
    sequences, and `dma`, `state`, `conv` and `math` are all proportional to
    the token count. `pad` prices the rows a per-sequence tile reserves past
    the sequence's own last row. On an equal-length batch it is collinear with
    `tiles`; on a ragged one a large tile wastes rows on every short sequence,
    and that waste is what separates 64 from 512.
    """
    dim = 2 * n_kq * d_k + n_v * d_v
    gdim = n_v * d_k
    vdim = n_v * d_v
    macs = (
        num_tokens
        * n_v
        * (
            chunk * (3 * d_k + 2 * d_v)
            + chunk * chunk * kda_inverse_dots(chunk)
        )
    )
    return {
        "const": 1.0,
        "program": nseqs / 1e3,
        "tiles": tiles / 1e3,
        "dma": num_tokens * (dim + gdim + vdim) * 2 / KDA_COST_SCALE,
        "state": num_tokens * n_v * d_k * d_v / 1e12,
        "conv": num_tokens * kernel_size * dim / KDA_COST_SCALE,
        "math": macs / 1e13,
        "pad": pad_rows * dim * 4 / KDA_COST_SCALE,
    }


def kda_expected_feature_terms(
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

    The batch mean is a compile-time constant but the per-sequence split is
    not, so each base of flywheel_tpu/length_prior is evaluated at that mean
    (with the expected sublane misalignment added) and the per-sequence tile
    count is weighted by the base's traffic share, then scaled by the sequence
    count. The prior and its scaling are fixed here: a caller cannot substitute
    a different distribution.
    """
    if nseqs <= 0:
        raise ValueError(f"nseqs must be positive; got {nseqs}.")
    mean = num_tokens / nseqs
    bases = bases_at_mean(mean)
    expected_tiles = 0.0
    expected_pad = 0.0
    for base in bases:
        base_tiles, _ = base.expected_tile_and_step(
            tile,
            chunk,
            offset=KDA_EXPECTED_ALIGN_OFFSET,
            capacity=num_tokens,
        )
        expected_tiles += base.weight * base_tiles
        # Rows reserved past the sequence's own rows: tile * E[tiles] minus
        # the rows actually occupied (the sampled length plus misalignment).
        base_pad = max(
            0.0, tile * base_tiles - (mean + KDA_EXPECTED_ALIGN_OFFSET)
        )
        expected_pad += base.weight * base_pad
    return _kda_linear_terms(
        num_tokens=num_tokens,
        nseqs=nseqs,
        n_kq=n_kq,
        n_v=n_v,
        d_k=d_k,
        d_v=d_v,
        kernel_size=kernel_size,
        chunk=chunk,
        tiles=nseqs * expected_tiles,
        pad_rows=nseqs * expected_pad,
    )


def _kda_cap_len(*, num_tokens: int, nseqs: int) -> float:
    """The sequence length that caps the tile lattice: the prior's 99th
    percentile, scaled to the batch mean.

    The cap is compile-time static because both the batch mean and the shared
    prior are static.
    """
    mean = num_tokens / nseqs
    return max(
        base.quantile(0.99, capacity=num_tokens) for base in bases_at_mean(mean)
    )


@dataclasses.dataclass(frozen=True)
class KdaBlockHeuristic:
    """Cost weights and domain limits for one (device, dtype) table."""

    device: str
    dtype: str
    const: float
    program: float
    tiles: float
    dma: float
    state: float
    conv: float
    math: float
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

        Static inputs only: prices the unknown split averaged over the shared
        length prior scaled to the batch mean.
        """
        return kda_expected_feature_terms(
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
        """The predicted time of one candidate; lower is better."""
        terms = self.feature_terms(**kwargs)
        total = (
            self.const * terms["const"]
            + self.program * terms["program"]
            + self.tiles * terms["tiles"]
            + self.dma * terms["dma"]
            + self.state * terms["state"]
            + self.conv * terms["conv"]
            + self.math * terms["math"]
            + self.pad * terms["pad"]
        )
        explicit = kda_explicit_bytes(
            n_kq=kwargs["n_kq"],
            n_v=kwargs["n_v"],
            d_k=kwargs["d_k"],
            d_v=kwargs["d_v"],
            kernel_size=kwargs["kernel_size"],
            tile=kwargs["tile"],
        )
        if explicit > KDA_TILE_STREAM_LIMIT:
            total *= KDA_SERIALIZED_FACTOR
        return total


KDA_TPU_V6_BF16 = KdaBlockHeuristic(**fitted_parameters.KDA_TPU_V6_BF16)

KDA_HEURISTICS: dict[tuple[str, str], KdaBlockHeuristic] = {
    (KDA_TPU_V6_BF16.device, KDA_TPU_V6_BF16.dtype): KDA_TPU_V6_BF16,
}


def kda_fits_domain(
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
    """Whether the fitted weight table covers this prefill shape.

    Static inputs only: every argument is a compile-time constant. The mean
    length must land in the 256..131072 band; the per-sequence split is device
    data and is not consulted.
    """
    if device_name not in {device for device, _ in KDA_HEURISTICS}:
        return False
    if dtype not in {dt for _, dt in KDA_HEURISTICS}:
        return False
    if d_k != 128 or d_v != 128:
        return False
    if (n_kq, n_v) not in KDA_HEAD_PAIRS:
        return False
    if not 2 <= kernel_size <= KDA_HALO_ROWS + 1:
        return False
    if num_tokens <= 0 or nseqs <= 0:
        return False
    seq = num_tokens / nseqs
    if not 256 <= seq <= 131072:
        return False
    return True


def _kda_lattice(
    *,
    num_tokens: int,
    n_kq: int,
    n_v: int,
    d_k: int,
    d_v: int,
    kernel_size: int,
    cap_len: float,
) -> list[tuple[int, int]]:
    """The legal, VMEM-feasible (tile, chunk) lattice given the length cap.

    `cap_len` is the only length input: the wrapper never needs a tile longer
    than one padded sequence. Production passes the prior's q99 scaled to the
    batch mean (`kda_candidates`).
    """
    dim = 2 * n_kq * d_k + n_v * d_v
    out: list[tuple[int, int]] = []
    for chunk in KDA_PREFILL_CHUNKS:
        if not kda_chunk_legal(chunk, kernel_size):
            continue
        cap = kda_vmem_tile_cap(
            dim=dim, n_v=n_v, chunk=chunk, kernel_size=kernel_size
        )
        for tile in KDA_PREFILL_TILES:
            if tile % chunk or tile > cap:
                continue
            actual = min(
                tile,
                kda_round_up(num_tokens, chunk),
                kda_round_up(cap_len, chunk),
            )
            if actual < chunk:
                continue
            if (actual, chunk) not in out:
                out.append((actual, chunk))
    return out


def kda_candidates(
    *,
    num_tokens: int,
    nseqs: int,
    n_kq: int,
    n_v: int,
    d_k: int,
    d_v: int,
    kernel_size: int,
) -> list[tuple[int, int]]:
    """The legal, VMEM-feasible (tile, chunk) lattice of one shape.

    Static inputs only: the length cap is the prior's q99 scaled to the batch
    mean (see `_kda_cap_len`).
    """
    return _kda_lattice(
        num_tokens=num_tokens,
        n_kq=n_kq,
        n_v=n_v,
        d_k=d_k,
        d_v=d_v,
        kernel_size=kernel_size,
        cap_len=_kda_cap_len(num_tokens=num_tokens, nseqs=nseqs),
    )
