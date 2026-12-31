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

"""Config of the MLA prefill kernel and the heuristics that choose it."""

# Dimensions.
#   T              query tokens of the chunk, packed token-major
#   H              query heads
#   page_size      tokens of a page
#   pages_per_seq  pages of a request's block_table row
#   block_q        query tokens of a q block: block_q * H score rows
#   block_kv       cache tokens of a kv block
#   row_groups     row groups an item splits a q block's rows into

from typing import Annotated

import jax
import jax.numpy as jnp
import pydantic
from jax.experimental import pallas as pl

from flywheel_tpu.block_heuristics_config import (
    choose_mla_prefill_config,
    get_mla_prefill_cost_constants,
)
from flywheel_tpu.core.tpu import (
    BF16_BYTES,
    BF16_TILE_ROWS,
    F32_BYTES,
    NUM_LANES,
    NUM_SUBLANES,
)
from flywheel_tpu.softmax_attention.config import next_pow2, vmem_limit_bytes
from flywheel_tpu.softmax_attention.dispatch import get_device_variant_name
from flywheel_tpu.softmax_attention.mla.kernels.decode import (
    CACHE_ROW_DIM,
    LATENT_DIM,
)
from flywheel_tpu.softmax_attention.mla.kernels.decode_config import (
    mla_block_kv,
)
from flywheel_tpu.softmax_attention.mla.kernels.prefill import (
    NUM_KV_STAGES,
    NUM_QUERY_SLOTS,
)

# Note (david): big q blocks amortize the fixed costs of an item and a q block;
# bigger kv blocks or row groups spill the scores, and smaller row groups
# starve the MXU.
TARGET_Q_BLOCK_ROWS = 4096
ROW_GROUP_ROWS = 256
MAX_TARGET_BLOCK_KV = 512
# Note (david): the rest of the VMEM limit is Mosaic's room for an item's
# score temporaries.
VMEM_BUDGET_FRACTION = 0.75


@pydantic.dataclasses.dataclass(frozen=True, kw_only=True, slots=True)
class MlaPrefillConfig:
    """Query tokens of a q block, cache tokens of a kv block, and the row
    groups an item splits the q block's rows into."""

    block_q: pydantic.PositiveInt
    block_kv: Annotated[int, pydantic.Field(gt=0, multiple_of=NUM_LANES)]
    row_groups: pydantic.PositiveInt

    def __post_init__(self):
        if self.block_q % self.row_groups:
            raise ValueError(
                f"block_q={self.block_q} must split into whole row groups;"
                f" got row_groups={self.row_groups}."
            )


def mla_prefill_vmem_bytes(
    config: MlaPrefillConfig,
    *,
    num_heads: int,
    cache_dtype: jnp.dtype,
    return_lse: bool,
) -> int:
    """VMEM bytes of mla_prefill_pallas's scratch at config, plus an item's
    score temporaries."""
    block_q, block_kv = config.block_q, config.block_kv
    itemsize = jnp.dtype(cache_dtype).itemsize
    num_rows = block_q * num_heads
    group_rows = num_rows // config.row_groups
    # Note (david): a bf16 (tokens, heads, lanes) buffer tiles its heads in
    # whole bf16 tiles.
    staged_rows = block_q * pl.cdiv(num_heads, BF16_TILE_ROWS) * BF16_TILE_ROWS
    kv_ring_bytes = NUM_KV_STAGES * block_kv * CACHE_ROW_DIM * itemsize
    if itemsize < BF16_BYTES:
        widened_bytes = block_kv * CACHE_ROW_DIM * BF16_BYTES
    else:
        widened_bytes = 0
    query_bytes = (
        NUM_QUERY_SLOTS
        * staged_rows
        * (CACHE_ROW_DIM + NUM_LANES + LATENT_DIM)
        * BF16_BYTES
    )
    state_bytes = (
        num_rows * (3 * NUM_LANES + LATENT_DIM) + NUM_SUBLANES * NUM_LANES
    ) * F32_BYTES
    if return_lse:
        lse_bytes = (
            NUM_QUERY_SLOTS
            * pl.cdiv(block_q, NUM_SUBLANES)
            * NUM_SUBLANES
            * NUM_LANES
            * F32_BYTES
        )
    else:
        lse_bytes = 0
    # Note (david): f32 scores, their f32 exponentials and the bf16
    # probabilities of two row groups are live at once.
    score_bytes = 2 * group_rows * block_kv * (2 * F32_BYTES + BF16_BYTES)
    return (
        kv_ring_bytes
        + widened_bytes
        + query_bytes
        + state_bytes
        + lse_bytes
        + score_bytes
    )


def _legacy_default_mla_prefill_config(
    *,
    num_heads: int,
    page_size: int,
    pages_per_seq: int,
    cache_dtype: jnp.dtype,
    return_lse: bool,
    max_seqlen_q: int,
    max_seqlen_k: int,
) -> MlaPrefillConfig:
    """A q block of about TARGET_Q_BLOCK_ROWS score rows, no longer than the
    longest chunk, in row groups of ROW_GROUP_ROWS rows, and a kv block of
    about MAX_TARGET_BLOCK_KV tokens fitted to the pages and the longest
    request; past the VMEM budget the q block halves, then the kv block."""
    target_block_kv = min(
        MAX_TARGET_BLOCK_KV, max(NUM_LANES, next_pow2(max_seqlen_k))
    )
    vmem_budget = VMEM_BUDGET_FRACTION * vmem_limit_bytes()
    block_q = min(
        max(1, TARGET_Q_BLOCK_ROWS // num_heads), next_pow2(max_seqlen_q)
    )
    bound_pages = pl.cdiv(
        min(max_seqlen_k, pages_per_seq * page_size), page_size
    )
    while True:
        block_kv = mla_block_kv(page_size, bound_pages, target_block_kv)
        config = MlaPrefillConfig(
            block_q=block_q,
            block_kv=block_kv,
            row_groups=max(1, block_q * num_heads // ROW_GROUP_ROWS),
        )
        shrunk_block_kv = mla_block_kv(
            page_size, bound_pages, target_block_kv // 2
        )
        if (
            mla_prefill_vmem_bytes(
                config,
                num_heads=num_heads,
                cache_dtype=cache_dtype,
                return_lse=return_lse,
            )
            <= vmem_budget
        ):
            return config
        elif block_q > 1:
            block_q //= 2
        elif shrunk_block_kv < block_kv:
            target_block_kv //= 2
        else:
            raise NotImplementedError(
                f"flash_mla_prefill needs more than {VMEM_BUDGET_FRACTION} of"
                f" the {vmem_limit_bytes()}-byte VMEM limit at a one-token q"
                f" block and a {block_kv}-token kv block."
            )


# The Pallas interpreter has no chip to query, so it uses v6e's constants, as
# vmem_limit_bytes uses v6e's limit.
INTERPRET_CHIP = "TPU v6e"


def _default_chip() -> str:
    """The chip the default config plans for."""
    if jax.default_backend() == "tpu":
        return get_device_variant_name()
    return INTERPRET_CHIP


def default_mla_prefill_config(
    *,
    num_heads: int,
    page_size: int,
    pages_per_seq: int,
    cache_dtype: jnp.dtype,
    return_lse: bool,
    max_seqlen_q: int,
    max_seqlen_k: int,
    batch: int | None = None,
    num_tokens: int | None = None,
) -> MlaPrefillConfig:
    """The config of one build: the (block_q, block_kv, row_groups) that the
    chip's cost model and the workload prior make average-optimal when cost
    constants are available, else the target block and row group of the
    max_seqlen rule.

    batch is the number of requests and num_tokens the call's total query
    tokens; both are static in a compiled call. Without them the cost model
    has no mean chunk and the max_seqlen rule picks the config, as it does
    for a chip or dtype with no cost constants.
    """
    if batch is not None and num_tokens is not None:
        constants = get_mla_prefill_cost_constants(
            _default_chip(), jnp.dtype(cache_dtype).name
        )
        if constants is not None:
            config = choose_mla_prefill_config(
                constants,
                num_heads=num_heads,
                page_size=page_size,
                pages_per_seq=pages_per_seq,
                cache_dtype=cache_dtype,
                return_lse=return_lse,
                max_seqlen_q=max_seqlen_q,
                max_seqlen_k=max_seqlen_k,
                batch=batch,
                num_tokens=num_tokens,
            )
            if config is not None:
                return config
    return _legacy_default_mla_prefill_config(
        num_heads=num_heads,
        page_size=page_size,
        pages_per_seq=pages_per_seq,
        cache_dtype=cache_dtype,
        return_lse=return_lse,
        max_seqlen_q=max_seqlen_q,
        max_seqlen_k=max_seqlen_k,
    )
