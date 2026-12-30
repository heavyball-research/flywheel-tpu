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

"""Cost model and candidate lattice for ragged forward attention."""

from __future__ import annotations

import dataclasses
import math

from flywheel_tpu.core.tpu import NUM_SUBLANES
from flywheel_tpu.length_prior import LengthBase, bases_at_mean

from . import fitted_parameters
from .fitted_parameters import VARLEN_SPAN_BETA, VARLEN_WIDTH_BETA
from .fwd import FwdBlockConfig, fold_elems_limit

# Sequence alignment in HBM: v6e uses 8-row tiles, v7x uses 16.
VARLEN_SUBLANE_ALIGN = NUM_SUBLANES
# Sequence starts are uniform across the tile, so the expected offset is
# 3.5 rows.
VARLEN_EXPECTED_ALIGN_OFFSET = (VARLEN_SUBLANE_ALIGN - 1) / 2.0
# Spans below 512 cannot hold two 256-row compute tiles.
VARLEN_SPANS = (2048, 1024, 512)
VARLEN_Q_CBLOCKS = (512, 256)
VARLEN_KV_CBLOCKS = (512, 256)
# The 256-row KV tile is supported for head dimensions of 128 and above.
VARLEN_SMALL_KV_FROM_HEAD_DIM = 128
VARLEN_NUM_STAGES = 2
# Supported domain bounds; prices outside them are not supported, so the
# chooser declines.
VARLEN_MIN_MEAN = 512.0
VARLEN_MAX_MEAN = 8192.0
VARLEN_MIN_NSEQS = 4
VARLEN_MAX_NSEQS = 64
VARLEN_MAX_SEQLEN = 131072
VARLEN_MAX_TOKENS = 131072


# The shared fold table uses the TPU generation, while these costs target
# v6e. A fixed key keeps host plans and TPU runtime identical.
VARLEN_FOLD_DEVICE = "TPU v6"
# Causal folds for d64 and d256 at spans 512 and 1024.
VARLEN_MEASURED_FOLD = {
    (64, 512): 8,
    (64, 1024): 2,
    (256, 512): 8,
    (256, 1024): 2,
}


def _pow2_ceil(value: float) -> int:
    """Smallest power of two >= value (value > 0)."""
    integer = max(1, int(value))
    return 1 << (integer - 1).bit_length()


def varlen_fold_for(
    *,
    span: int,
    causal: bool,
    num_heads: int,
    head_dim: int,
    head_dim_v: int,
) -> int:
    """The varlen head fold for a square block of span rows."""
    # dispatch imports this module while loading, so this lookup stays local
    # to avoid that import cycle.
    # pylint: disable=import-outside-toplevel
    from flywheel_tpu.softmax_attention.dispatch import (
        TUNED_VARLEN_FWD_HEAD_FOLD,
    )

    if head_dim_v != head_dim:
        return 1
    device_table = TUNED_VARLEN_FWD_HEAD_FOLD.get(VARLEN_FOLD_DEVICE, {})
    fold = VARLEN_MEASURED_FOLD.get((head_dim, span), 0) if causal else 0
    if not fold:
        fold = device_table.get((head_dim, span, causal), 1)
    while fold > 1 and num_heads % fold:
        fold //= 2
    return fold


def varlen_candidates(
    *,
    num_heads: int,
    num_kv_heads: int,
    head_dim: int,
    head_dim_v: int,
    causal: bool,
    max_seqlen: int,
    padded_total: int,
) -> tuple[FwdBlockConfig, ...]:
    """The reduced varlen lattice of one shape, largest span first.

    Blocks stay square because folding requires it. The span cap follows the
    analytic default.
    """
    if max_seqlen <= 0 or padded_total <= 0:
        return ()
    span_cap = min(padded_total, _pow2_ceil(max_seqlen))
    kv_cblocks = (
        VARLEN_KV_CBLOCKS
        if head_dim >= VARLEN_SMALL_KV_FROM_HEAD_DIM
        else (VARLEN_KV_CBLOCKS[0],)
    )
    out: list[FwdBlockConfig] = []
    seen: set[tuple[int, int, int, int, int]] = set()
    for span in VARLEN_SPANS:
        if span > span_cap:
            continue
        fold = varlen_fold_for(
            span=span,
            causal=causal,
            num_heads=num_heads,
            head_dim=head_dim,
            head_dim_v=head_dim_v,
        )
        if fold > 1 and (
            num_kv_heads != num_heads
            or num_heads % fold
            or fold * span * head_dim > fold_elems_limit(head_dim)
        ):
            fold = 1
        for q_cblock in VARLEN_Q_CBLOCKS:
            if 2 * q_cblock > span or span % q_cblock:
                continue
            for kv_cblock in kv_cblocks:
                if span % kv_cblock:
                    continue
                key = (span, q_cblock, kv_cblock, fold, VARLEN_NUM_STAGES)
                if key in seen:
                    continue
                seen.add(key)
                out.append(
                    FwdBlockConfig(
                        block_q=span,
                        block_kv=span,
                        block_q_compute=q_cblock,
                        block_kv_compute=kv_cblock,
                        num_stages=VARLEN_NUM_STAGES,
                        head_fold=fold,
                        qkv_layout="head_dim_minor",
                        transposed_pv=False,
                    )
                )
    return tuple(out)


VARLEN_WEIGHT_SCALE = 1e9
VARLEN_MATH_SCALE = 1e11


def _varlen_seq_counts(
    *,
    length: float,
    delta: float,
    block_q: int,
    block_kv: int,
    block_kv_compute: int,
    causal: bool,
) -> tuple[float, float, float, float]:
    """One sequence's (q blocks, kv tiles, live compute tiles, q pad rows).

    Mirrors schedule.py's per-seq schedule. The sequence covers
    padded = length + delta rows in m = ceil(padded / block_q) q blocks.
    For causal masking, block j sees the sequence's kv frontier through row
    (j+1) * block_q - delta (relative to the sequence), so the first m-1
    blocks each load a whole multiple of the block and only the last load is
    partial; because block_q is a multiple of block_kv, that telescopes to
    g * m(m-1)/2 + ceil(padded / block_kv) with g = block_q / block_kv.
    Non-causal blocks all reach the sequence end.
    """
    if length <= 0:
        return 0.0, 0.0, 0.0, 0.0
    if block_q % block_kv or block_q % block_kv_compute:
        raise ValueError(
            f"block_q={block_q} must be a multiple of block_kv={block_kv}"
            f" and block_kv_compute={block_kv_compute}."
        )
    padded = length + delta
    blocks = math.ceil(padded / block_q)
    q_pad = blocks * block_q - padded
    if causal:
        g_kv = block_q // block_kv
        g_compute = block_q // block_kv_compute
        triangle = blocks * (blocks - 1) / 2.0
        tiles = g_kv * triangle + math.ceil(padded / block_kv)
        live = g_compute * triangle + math.ceil(padded / block_kv_compute)
    else:
        tiles = blocks * math.ceil(padded / block_kv)
        live = blocks * math.ceil(padded / block_kv_compute)
    return float(blocks), float(tiles), float(live), float(q_pad)


def _varlen_width(
    head_dim: int, block_q: int, q_cblock: int, kv_cblock: int
) -> float:
    """The compute-tile and span efficiency factor of one candidate.

    The two effects are separate: the tile-area term prices smaller compute
    tiles, the span term prices the block height. The reference tile is
    512 x 512 and the reference span 1024; the constants at the reference
    only shift the mma price, so they are harmless.
    """
    tile_log2 = math.log2(512.0 / q_cblock) + math.log2(512.0 / kv_cblock)
    span_log2 = math.log2(block_q / 1024.0)
    tile_beta = VARLEN_WIDTH_BETA.get(head_dim, 0.0)
    span_beta = VARLEN_SPAN_BETA.get(head_dim, 0.0)
    return math.exp(tile_beta * tile_log2 + span_beta * span_log2)


def _varlen_linear_terms(
    *,
    num_tokens: int,
    num_heads: int,
    num_kv_heads: int,
    head_dim: int,
    head_fold: int,
    block_q: int,
    block_kv: int,
    block_q_compute: int,
    block_kv_compute: int,
    q_blocks: float,
    tiles: float,
    live: float,
    q_pad: float,
) -> dict[str, float]:
    """The eight cost terms of one varlen candidate.

    Tiles are not divided by fold: the span choice already accounts for the
    fold benefit on small spans.
    """
    groups = num_heads / head_fold
    width = _varlen_width(head_dim, block_q, block_q_compute, block_kv_compute)
    return {
        "const": 1.0,
        "program": groups * q_blocks / 1e3,
        "tiles": num_heads * tiles / 1e3,
        "q_dma": num_tokens * num_heads * head_dim / VARLEN_WEIGHT_SCALE,
        "kv_dma": (
            tiles * block_kv * num_kv_heads * head_dim / VARLEN_WEIGHT_SCALE
        ),
        "mma": (
            2.0
            * num_heads
            * head_dim
            * block_q
            * block_kv_compute
            * live
            * width
            / VARLEN_MATH_SCALE
        ),
        "pad": q_pad * num_heads * head_dim / VARLEN_WEIGHT_SCALE,
        "processed": q_blocks * block_q * num_heads / VARLEN_WEIGHT_SCALE,
    }


def varlen_expected_feature_terms(
    *,
    num_tokens: int,
    nseqs: int,
    num_heads: int,
    num_kv_heads: int,
    head_dim: int,
    config: FwdBlockConfig,
    causal: bool,
    bases: tuple[LengthBase, ...] | None = None,
    count: int = 128,
) -> dict[str, float]:
    """The cost-model terms averaged over the shared length prior.

    The runtime knows only num_tokens and nseqs, so each prior shape is
    scaled to the batch mean and its 128 equal-mass quantiles are priced with
    the expected tile-grid misalignment, then scaled by the sequence count.
    """
    if nseqs <= 0 or num_tokens <= 0:
        raise ValueError(
            f"need positive num_tokens and nseqs; got {num_tokens=}, {nseqs=}."
        )
    mean = num_tokens / nseqs
    if bases is None:
        bases = bases_at_mean(mean)
    expected = [0.0, 0.0, 0.0, 0.0]
    for base in bases:
        base_counts = [0.0, 0.0, 0.0, 0.0]
        for component in base.components:
            quantiles = component.quantiles(capacity=num_tokens, count=count)
            component_counts = [0.0, 0.0, 0.0, 0.0]
            for length in quantiles:
                seq = _varlen_seq_counts(
                    length=length,
                    delta=VARLEN_EXPECTED_ALIGN_OFFSET,
                    block_q=config.block_q,
                    block_kv=config.block_kv,
                    block_kv_compute=config.block_kv_compute,
                    causal=causal,
                )
                for index in range(4):
                    component_counts[index] += seq[index] / count
            for index in range(4):
                base_counts[index] += component.weight * component_counts[index]
        for index in range(4):
            expected[index] += base.weight * base_counts[index]
    return _varlen_linear_terms(
        num_tokens=num_tokens,
        num_heads=num_heads,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        head_fold=config.head_fold,
        block_q=config.block_q,
        block_kv=config.block_kv,
        block_q_compute=config.block_q_compute,
        block_kv_compute=config.block_kv_compute,
        q_blocks=nseqs * expected[0],
        tiles=nseqs * expected[1],
        live=nseqs * expected[2],
        q_pad=nseqs * expected[3],
    )


def varlen_feature_terms(
    *,
    num_tokens: int,
    nseqs: int,
    num_heads: int,
    num_kv_heads: int,
    head_dim: int,
    config: FwdBlockConfig,
    causal: bool,
    bases: tuple[LengthBase, ...] | None = None,
    count: int = 128,
) -> dict[str, float]:
    """Price the static workload prior, or the equal-length mean fallback."""
    if bases is not None:
        return varlen_expected_feature_terms(
            num_tokens=num_tokens,
            nseqs=nseqs,
            num_heads=num_heads,
            num_kv_heads=num_kv_heads,
            head_dim=head_dim,
            config=config,
            causal=causal,
            bases=bases,
            count=count,
        )
    if nseqs <= 0 or num_tokens <= 0:
        raise ValueError(
            f"need positive num_tokens and nseqs; got {num_tokens=}, {nseqs=}."
        )
    seq = _varlen_seq_counts(
        length=num_tokens / nseqs,
        delta=0.0,
        block_q=config.block_q,
        block_kv=config.block_kv,
        block_kv_compute=config.block_kv_compute,
        causal=causal,
    )
    return _varlen_linear_terms(
        num_tokens=num_tokens,
        num_heads=num_heads,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        head_fold=config.head_fold,
        block_q=config.block_q,
        block_kv=config.block_kv,
        block_q_compute=config.block_q_compute,
        block_kv_compute=config.block_kv_compute,
        q_blocks=nseqs * seq[0],
        tiles=nseqs * seq[1],
        live=nseqs * seq[2],
        q_pad=nseqs * seq[3],
    )


@dataclasses.dataclass(frozen=True)
class VarlenFwdCostWeights:
    """Fitted additive weights of the ragged dense-forward cost model."""

    device: str
    dtype: str
    const: float
    program: float
    tiles: float
    q_dma: float
    kv_dma: float
    mma: float
    pad: float = 0.0
    processed: float = 0.0

    def cost(self, **kwargs) -> float:
        """The predicted time of one candidate; lower is better."""
        return self.cost_from_terms(varlen_feature_terms(**kwargs))

    def cost_from_terms(self, terms: dict[str, float]) -> float:
        return (
            self.const * terms["const"]
            + self.program * terms["program"]
            + self.tiles * terms["tiles"]
            + self.q_dma * terms["q_dma"]
            + self.kv_dma * terms["kv_dma"]
            + self.mma * terms["mma"]
            + self.pad * terms["pad"]
            + self.processed * terms["processed"]
        )


FWD_VARLEN_CALIBRATION = {
    chip: {
        dtype: VarlenFwdCostWeights(**prices) for dtype, prices in table.items()
    }
    for chip, table in fitted_parameters.FWD_VARLEN_CALIBRATION.items()
}


def varlen_fits_domain(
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
) -> bool:
    """Whether the ragged cost model's supported domain covers this build.

    Only causal builds are supported. The shape must be square packed
    self-attention: the features assume each sequence's q and kv lengths are
    equal.
    """
    if not causal:
        return False
    if num_tokens <= 0 or nseqs <= 0:
        return False
    if not VARLEN_MIN_NSEQS <= nseqs <= VARLEN_MAX_NSEQS:
        return False
    if head_dim != head_dim_v or head_dim not in (64, 128, 256):
        return False
    if num_heads < 1 or num_kv_heads < 1 or num_heads % num_kv_heads:
        return False
    mean = num_tokens / nseqs
    if not VARLEN_MIN_MEAN <= mean <= VARLEN_MAX_MEAN:
        return False
    if max_seqlen <= 0 or max_seqlen > VARLEN_MAX_SEQLEN:
        return False
    if not VARLEN_SPANS[-1] <= padded_total <= VARLEN_MAX_TOKENS:
        return False
    return True
