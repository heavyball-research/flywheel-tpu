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

"""Cost model and candidate lattice for dense forward attention."""

from __future__ import annotations

import dataclasses
import warnings

from flywheel_tpu.core.tpu import NUM_LANES

from . import fitted_parameters

# The analytic dense rule's largest q/kv block.
FWD_MAX_BLOCK = 2048
# Supported dense sequence-length domain, in padded tokens.
MIN_SEQ_LEN = 512
MAX_SEQ_LEN = 16384
# Head-major folding is limited to batches at or below this sequence length.
HEAD_MAJOR_FOLD_MAX_SEQ = 1024
# Compile-time VMEM envelope on fold * rows * head_dim (d64; d128/d256 use
# the 2^20 head-major envelope in fold_elems_limit).
TOKEN_MAJOR_FOLD_ELEMS = 1 << 19
# The long causal token-major d64 build halves its q block.
TOKEN_MAJOR_D64_HALVE_SEQ = 4096
# d64 folds above 8 exceed the accumulator envelope; non-causal token-major
# builds cap at fold 2 from 2048 tokens.
TOKEN_MAJOR_D64_FOLD_CAP = 8
TOKEN_MAJOR_D64_NONCAUSAL_CAP = 2
TOKEN_MAJOR_NONCAUSAL_CAP_SEQ = 2048
# Head-major d64 uses the seq_minor layout with a transposed PV.
SEQ_MINOR_HEAD_DIM = 64
# Candidate compute-tile lattice.
Q_CBLOCKS = (256, 512)
KV_CBLOCKS = (512,)
SMALL_KV_CBLOCKS = (256,)
SMALL_KV_FROM_HEAD_DIM = 128
FWD_NUM_STAGES = 2
FOLD_VALUES = (1, 2, 4, 8, 16)


@dataclasses.dataclass(frozen=True)
class FwdBlockConfig:
    """One dense forward build's tiles and physical layout."""

    block_q: int
    block_kv: int
    block_q_compute: int
    block_kv_compute: int
    num_stages: int
    head_fold: int
    qkv_layout: str
    transposed_pv: bool


def effect_family(token_major: bool, head_dim: int, causal: bool) -> str:
    """The config-effect family: causality at d64, dimension elsewhere.

    Non-causal d128/d256 builds are outside the supported domain.
    """
    if head_dim == SEQ_MINOR_HEAD_DIM:
        return (
            ("tm" if token_major else "hm")
            + ("_c1" if causal else "_c0")
            + "_d64"
        )
    return ("tm" if token_major else "hm") + f"_d{head_dim}"


def fold_elems_limit(head_dim: int) -> int:
    """The compile-time VMEM ceiling on fold * rows * head_dim."""
    return 1 << 19 if head_dim == SEQ_MINOR_HEAD_DIM else 1 << 20


def is_lane_paired(token_major: bool, head_dim: int) -> bool:
    """Token-major d64 pairs two heads on the 128-lane axis."""
    return token_major and head_dim % NUM_LANES != 0


def clamp_fold(value: int, heads: int) -> int:
    """Largest power-of-two fold at most value that divides heads."""
    fold = 1
    for candidate in FOLD_VALUES:
        if candidate <= value and heads % candidate == 0:
            fold = candidate
    return fold


def largest_block(seq_len: int, max_block: int = FWD_MAX_BLOCK) -> int:
    """The analytic dense q/kv block for one sequence axis.

    A dense axis no longer than max_block is one whole-axis block; a longer
    axis takes the largest usual FWD block dividing it. The kernel requires a
    multiple of 128 that divides the axis.
    """
    if seq_len <= max_block:
        if seq_len % NUM_LANES:
            raise ValueError(
                f"dense seq_len {seq_len} is not a multiple of {NUM_LANES}"
            )
        return seq_len
    for block in (2048, 1024, 512, 256, 128):
        if block <= max_block and seq_len % block == 0:
            return block
    raise ValueError(f"no block below {max_block} divides seq_len {seq_len}")


def dense_q_block(
    token_major: bool, seq_len: int, head_dim: int, causal: bool
) -> int:
    """The block pair both axes use: the analytic rule plus the d64 halving."""
    q_block = largest_block(seq_len)
    if (
        token_major
        and head_dim == SEQ_MINOR_HEAD_DIM
        and causal
        and seq_len >= TOKEN_MAJOR_D64_HALVE_SEQ
    ):
        q_block //= 2
    return q_block


def fold_is_legal(
    *,
    token_major: bool,
    head_dim: int,
    num_heads: int,
    num_kv_heads: int,
    heads_outer_batch: int | None,
    q_block: int,
    kv_block: int,
    seq_len: int,
    fold: int,
) -> bool:
    """The kernel's structural fold rules (dispatch.get_kernel).

    Upstream's dense kernel requires a folded build to run the whole sequence
    as one physical block (block_q == block_kv == seq_len) and applies no
    lane-pair exemption, so a token-major d64 build whose block was halved, or
    any long build with a smaller block, stays unfolded.
    """
    lane_paired = is_lane_paired(token_major, head_dim)
    if lane_paired and fold % 2:
        return False
    if fold <= 1:
        return True
    if num_kv_heads != num_heads:
        return False
    if heads_outer_batch is not None:
        return False
    if num_heads % fold:
        return False
    return q_block == kv_block == seq_len


def fold_for(
    *,
    token_major: bool,
    seq_len: int,
    head_dim: int,
    causal: bool,
    num_heads: int,
    num_kv_heads: int,
    heads_outer_batch: int | None,
    q_block: int,
) -> int:
    """The fold regime, clamped to structural and VMEM legality."""
    if token_major:
        want = min(
            TOKEN_MAJOR_D64_FOLD_CAP,
            TOKEN_MAJOR_FOLD_ELEMS // (seq_len * head_dim),
        )
        if head_dim == SEQ_MINOR_HEAD_DIM:
            want = max(want, 2)
            if not causal and seq_len >= TOKEN_MAJOR_NONCAUSAL_CAP_SEQ:
                want = min(want, TOKEN_MAJOR_D64_NONCAUSAL_CAP)
        fold = clamp_fold(want, num_heads)
        if is_lane_paired(token_major, head_dim) and fold % 2:
            # The kernel bumps an odd fold to the minimal pair.
            fold = 2 if num_heads % 2 == 0 else 1
    else:
        # Head-major folds fill the accumulator envelope: d64 up to 2^19,
        # d128/d256 up to 2^20. The structural q_block == seq_len rule limits
        # long sequences to fold 1. Above 1024 tokens only causal d64 and
        # d128 keep folding.
        if (
            seq_len <= HEAD_MAJOR_FOLD_MAX_SEQ
            or (head_dim == SEQ_MINOR_HEAD_DIM and causal)
            or head_dim == 128
        ):
            cap = (
                TOKEN_MAJOR_D64_FOLD_CAP
                if head_dim == SEQ_MINOR_HEAD_DIM
                else 16
            )
            want = min(cap, fold_elems_limit(head_dim) // (q_block * head_dim))
        else:
            want = 1
        fold = clamp_fold(want, num_heads)
    while fold > 1 and fold * q_block * head_dim > fold_elems_limit(head_dim):
        fold //= 2
    if not fold_is_legal(
        token_major=token_major,
        head_dim=head_dim,
        num_heads=num_heads,
        num_kv_heads=num_kv_heads,
        heads_outer_batch=heads_outer_batch,
        q_block=q_block,
        kv_block=q_block,
        seq_len=seq_len,
        fold=fold,
    ):
        return 1
    return fold


def fwd_candidate_configs(
    *,
    token_major: bool,
    num_heads: int,
    num_kv_heads: int,
    seq_len: int,
    head_dim: int,
    causal: bool,
    heads_outer_batch: int | None = None,
) -> tuple[FwdBlockConfig, ...]:
    """The rule's legal (block pair, fold, q tile, kv tile, layout) lattice.

    The block pair and layout are fixed by the shape, the fold by the
    fold regime rule, and only the compute tiles vary.
    """
    q_block = dense_q_block(token_major, seq_len, head_dim, causal)
    fold = fold_for(
        token_major=token_major,
        seq_len=seq_len,
        head_dim=head_dim,
        causal=causal,
        num_heads=num_heads,
        num_kv_heads=num_kv_heads,
        heads_outer_batch=heads_outer_batch,
        q_block=q_block,
    )
    layout = (
        "seq_minor"
        if not token_major and head_dim == SEQ_MINOR_HEAD_DIM
        else "head_dim_minor"
    )
    kv_cblocks = KV_CBLOCKS
    if head_dim >= SMALL_KV_FROM_HEAD_DIM:
        kv_cblocks = KV_CBLOCKS + SMALL_KV_CBLOCKS
    out: list[FwdBlockConfig] = []
    for q_cblock in Q_CBLOCKS:
        if 2 * q_cblock > q_block or q_block % q_cblock:
            continue
        for kv_cblock in kv_cblocks:
            if q_block % kv_cblock:
                continue
            out.append(
                FwdBlockConfig(
                    block_q=q_block,
                    block_kv=q_block,
                    block_q_compute=q_cblock,
                    block_kv_compute=kv_cblock,
                    num_stages=FWD_NUM_STAGES,
                    head_fold=fold,
                    qkv_layout=layout,
                    transposed_pv=layout == "seq_minor",
                )
            )
    return tuple(out)


@dataclasses.dataclass(frozen=True)
class FwdCostConstants:
    """The chip's fitted per-family compute-tile factors.

    qc_log_efficiency lists (family, log factor) for q_cblock=512 against
    q_cblock=256; kvc_log_efficiency lists (family, log factor) for
    kv_cblock=256 against kv_cblock=512. A family missing from the qc table
    has no cost constants and the heuristic declines it; a d>=128 family also
    needs its kvc entry because the small kv tile is a candidate there.
    """

    qc_log_efficiency: tuple[tuple[str, float], ...]
    kvc_log_efficiency: tuple[tuple[str, float], ...] = ()
    calibrated_on: str = ""

    def qc_log_factor(self, family: str) -> float:
        return dict(self.qc_log_efficiency).get(family, 0.0)

    def kvc_log_factor(self, family: str) -> float:
        return dict(self.kvc_log_efficiency).get(family, 0.0)

    def is_calibrated(self, family: str, head_dim: int) -> bool:
        if not any(name == family for name, _ in self.qc_log_efficiency):
            return False
        if head_dim >= SMALL_KV_FROM_HEAD_DIM:
            return any(name == family for name, _ in self.kvc_log_efficiency)
        return True


FWD_CALIBRATION = {
    chip: {dtype: FwdCostConstants(**prices) for dtype, prices in table.items()}
    for chip, table in fitted_parameters.FWD_CALIBRATION.items()
}


_FWD_WARNED: set[tuple[str, str]] = set()


def _warn_fwd_once(chip: str, dtype: str) -> None:
    key = (chip, dtype)
    if key in _FWD_WARNED:
        return
    _FWD_WARNED.add(key)
    warnings.warn(
        "the dense forward block heuristic has no cost constants for"
        f" {chip} / {dtype}; using the analytic block sizes.",
        stacklevel=3,
    )


def get_fwd_cost_constants(chip: str, dtype: str) -> FwdCostConstants | None:
    """The chip and dtype's fitted factors, or None for the analytic rule."""
    table = FWD_CALIBRATION.get(chip)
    constants = None if table is None else table.get(dtype)
    if constants is None and FWD_CALIBRATION:
        _warn_fwd_once(chip, dtype)
    return constants


def fwd_config_features(
    q_cblock: int, kv_cblock: int, family: str
) -> dict[str, float]:
    """Feature indicators for one candidate's non-default compute tiles."""
    features: dict[str, float] = {}
    if q_cblock == 512:
        features[f"qc|{family}"] = 1.0
    if kv_cblock == 256:
        features[f"kvc|{family}"] = 1.0
    return features


def fwd_config_score(
    config: FwdBlockConfig, family: str, constants: FwdCostConstants
) -> float:
    """The relative log cost of one candidate; the shape intercept cancels."""
    score = 0.0
    if config.block_q_compute == 512:
        score += constants.qc_log_factor(family)
    if config.block_kv_compute == 256:
        score += constants.kvc_log_factor(family)
    return score


def _fwd_in_domain(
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
    has_sinks: bool,
    varlen_max_seqlen_kv: int | None,
    window_size: tuple[int, int],
    causal_offset: int,
    softcap: float,
) -> bool:
    """Whether the supported domain covers this dense build."""
    if return_lse or has_sinks:
        return False
    if varlen_max_seqlen_kv is not None:
        return False
    if window_size != (-1, -1) or causal_offset != 0 or softcap != 0.0:
        return False
    if head_dim != head_dim_v or head_dim not in (64, 128, 256):
        return False
    if seqlen_q != seqlen_kv:
        return False
    if seqlen_q % NUM_LANES:
        return False
    if not MIN_SEQ_LEN <= seqlen_q <= MAX_SEQ_LEN:
        return False
    # Only d64 non-causal builds are supported.
    if not causal and head_dim != SEQ_MINOR_HEAD_DIM:
        return False
    if num_heads < 1 or num_kv_heads < 1:
        return False
    if token_major:
        if kernel_batch is None or kernel_batch < 1:
            return False
        if heads_outer_batch is not None:
            return False
        # The kernel's lane pairing bumps an odd fold to 2.
        if head_dim == SEQ_MINOR_HEAD_DIM and num_heads % 2:
            return False
        if num_heads != num_kv_heads:
            return False
        return True
    if heads_outer_batch is not None:
        # The only supported GQA family is head-major heads-outer d256.
        if num_heads == num_kv_heads or head_dim != 256:
            return False
        if heads_outer_batch < 1:
            return False
        if num_heads % heads_outer_batch or num_kv_heads % heads_outer_batch:
            return False
        return True
    # Plain GQA without the heads-outer fold is outside the supported domain.
    return num_heads == num_kv_heads
