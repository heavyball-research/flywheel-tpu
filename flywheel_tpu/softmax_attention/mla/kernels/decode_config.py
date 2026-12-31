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

"""Config of the MLA decode kernel and the heuristics that choose it."""

# Dimensions.
#   B               requests
#   S               query tokens of a request (s_q)
#   H               query heads
#   R               query rows of a request: S * H
#   page_size       tokens of a page
#   pages_per_seq   pages of a request's block_table row
#   block_kv        tokens of an item: one kv block of one request
#   items_per_step  items one loop step computes

import math
from typing import Annotated

import jax
import jax.numpy as jnp
import pydantic
from jax.experimental import pallas as pl

from flywheel_tpu.block_heuristics_config import (
    MLA_DECODE_MAX_ITEMS_PER_STEP as MAX_ITEMS_PER_STEP,
    MLA_DECODE_TARGET_STEP_TOKENS as TARGET_STEP_TOKENS,
    choose_mla_decode_config,
    get_mla_cost_constants,
)
from flywheel_tpu.core.tpu import (
    BF16_BYTES,
    BF16_TILE_ROWS,
    F32_BYTES,
    NUM_LANES,
)
from flywheel_tpu.softmax_attention.config import next_pow2, vmem_limit_bytes
from flywheel_tpu.softmax_attention.dispatch import (
    get_device_variant_name,
    get_tuned_mla_config,
)
from flywheel_tpu.softmax_attention.mla.kernels.decode import (
    CACHE_ROW_DIM,
    LATENT_DIM,
    NUM_APPEND_BUFFERS,
    NUM_GROUPS,
    NUM_STAGES,
    OUTPUT_RING_STEPS,
    cache_tile_rows,
    max_append_tokens,
    mla_append_chunk,
)

# Note (david): an item computes all its block_kv columns whatever its
# request's length and pays a fixed cost of its own, so a block longer than
# most requests wastes columns and a short one multiplies the items. A batch
# whose max_seqlen_k fits WHOLE_REQUEST_TOKENS takes one item a request. Past
# it the bound sits past most of the batch's requests, so the block takes a
# BOUND_DIVISOR-th of it. A batch of fewer than MIN_ITEMS items takes shorter
# blocks, so that its steps' copies and compute still overlap.
WHOLE_REQUEST_TOKENS = 2048
BOUND_DIVISOR = 4
MIN_BLOCK_KV = 512
MIN_ITEMS = 64
# Note (david): v7x keeps longer blocks than v6e, as shorter ones slow down the
# long requests that take most of a batch's time there.
MAX_BLOCK_KV = {"TPU v6e": 1024, "TPU v7": 2048}
# Note (david): the Pallas interpreter has no chip to ask, so it takes v6e's
# blocks, as vmem_limit_bytes takes v6e's limit.
INTERPRET_CHIP = "TPU v6e"
# A row-bound single-request decode at many rows and a small block bound
# keeps the max_seqlen rule, since the cost model has no constants for that
# many rows.
SINGLE_REQUEST_MANY_ROWS = 64
SINGLE_REQUEST_LARGE_BLOCK_BOUND = 4096
# Note (david): the rest of the VMEM limit is Mosaic's room for a step's score
# temporaries.
VMEM_BUDGET_FRACTION = 0.75
# Note (david): Pallas double-buffers the lse output block.
LSE_BLOCK_BUFFERS = 2


@pydantic.dataclasses.dataclass(frozen=True, kw_only=True, slots=True)
class MlaDecodeConfig:
    """Tokens an item stages and items a step computes."""

    block_kv: Annotated[int, pydantic.Field(gt=0, multiple_of=NUM_LANES)]
    items_per_step: pydantic.PositiveInt


def mla_block_kv(
    page_size: int, pages_per_seq: int, target_block_kv: int
) -> int:
    """Tokens of one kv block: a whole fraction of a page when a page holds
    target_block_kv tokens whole, else whole pages and whole lane tiles about
    target_block_kv long, no more than a request's pages hold."""
    if page_size >= target_block_kv and page_size % target_block_kv == 0:
        return target_block_kv
    else:
        block_unit = math.lcm(page_size, NUM_LANES)
        max_units = pl.cdiv(pages_per_seq * page_size, block_unit)
        return block_unit * max(
            1, min(target_block_kv // block_unit, max_units)
        )


def mla_vmem_bytes(
    config: MlaDecodeConfig,
    *,
    batch: int,
    num_query_rows: int,
    query_tokens: int,
    cache_dtype: jnp.dtype,
    return_lse: bool,
) -> int:
    """VMEM bytes of mla_decode_pallas's scratch at config, plus a step's
    score temporaries."""
    block_kv, items_per_step = config.block_kv, config.items_per_step
    num_groups = min(NUM_GROUPS, items_per_step)
    itemsize = jnp.dtype(cache_dtype).itemsize
    tile_rows = cache_tile_rows(cache_dtype)
    padded_rows = pl.cdiv(num_query_rows, BF16_TILE_ROWS) * BF16_TILE_ROWS
    padded_tokens = pl.cdiv(query_tokens, tile_rows) * tile_rows
    append_rows = NUM_APPEND_BUFFERS * mla_append_chunk(batch, items_per_step)
    kv_ring_bytes = (
        NUM_STAGES * items_per_step * block_kv * CACHE_ROW_DIM * itemsize
    )
    query_ring_bytes = (
        NUM_STAGES
        * items_per_step
        * padded_rows
        * (CACHE_ROW_DIM + NUM_LANES)
        * BF16_BYTES
    )
    new_token_bytes = (
        (append_rows + 1) * padded_tokens * (LATENT_DIM + NUM_LANES) * itemsize
    )
    append_tile_bytes = (
        append_rows
        * max_append_tokens(query_tokens, cache_dtype)
        * CACHE_ROW_DIM
        * itemsize
    )
    output_ring_bytes = (
        OUTPUT_RING_STEPS
        * items_per_step
        * padded_rows
        * LATENT_DIM
        * BF16_BYTES
    )
    softmax_state_bytes = padded_rows * (3 * NUM_LANES + LATENT_DIM) * F32_BYTES
    if return_lse:
        lse_bytes = (
            LSE_BLOCK_BUFFERS
            * pl.cdiv(batch, NUM_LANES)
            * padded_rows
            * NUM_LANES
            * F32_BYTES
        )
    else:
        lse_bytes = 0
    # Note (david): a group's f32 scores and its probabilities are live at
    # once, and with more than one group the next group's too.
    live_items = pl.cdiv(items_per_step, num_groups) + int(num_groups > 1)
    score_bytes = live_items * padded_rows * block_kv * (F32_BYTES + itemsize)
    return (
        kv_ring_bytes
        + query_ring_bytes
        + new_token_bytes
        + append_tile_bytes
        + output_ring_bytes
        + softmax_state_bytes
        + lse_bytes
        + score_bytes
    )


def mla_smem_bytes(
    config: MlaDecodeConfig,
    *,
    batch: int,
    page_size: int,
    pages_per_seq: int,
) -> int:
    """SMEM bytes of the call's scalar prefetch arrays at config.

    The schedule (max_items + 1 int32), then kv_lens (batch int32), then the
    flat block table (batch * pages_per_seq int32) are the kernel's SMEM
    operands. The count leaves out Mosaic's small fixed SMEM use, which
    SMEM_BUDGET_FRACTION leaves room for.
    """
    block_kv, items_per_step = config.block_kv, config.items_per_step
    blocks_per_request = pl.cdiv(pages_per_seq * page_size, block_kv)
    max_items = (
        pl.cdiv(batch * blocks_per_request, items_per_step) * items_per_step
    )
    return 4 * (max_items + 1 + batch + batch * pages_per_seq)


def _default_chip() -> str:
    """The chip the default config plans for."""
    if jax.default_backend() == "tpu":
        return get_device_variant_name()
    return INTERPRET_CHIP


def _legacy_default_mla_config(
    *,
    batch: int,
    page_size: int,
    pages_per_seq: int,
    num_query_rows: int,
    query_tokens: int,
    cache_dtype: jnp.dtype,
    return_lse: bool,
    max_seqlen_k: int,
) -> MlaDecodeConfig:
    """The config of one build: the target block and items cap of its
    tuned_configs.json entry, else the chip's block for max_seqlen_k, the
    call's bound on kv_lens. The block is fitted to the pages, and a step
    holds TARGET_STEP_TOKENS tokens but no more items than the cap or than
    the batch can have; past the VMEM budget the step halves, then the block.
    """
    tuned = get_tuned_mla_config(
        cache_dtype=cache_dtype,
        num_query_rows=num_query_rows,
        batch=batch,
        max_seqlen_k=max_seqlen_k,
    )
    if tuned is not None:
        target_block_kv, max_items_per_step = tuned
    else:
        chip = _default_chip()
        if chip not in MAX_BLOCK_KV:
            raise NotImplementedError(
                f"flash_mla_decode has no default config for {chip}."
            )
        bound = max(MIN_BLOCK_KV, next_pow2(max_seqlen_k))
        if bound <= WHOLE_REQUEST_TOKENS:
            target_block_kv = bound
        else:
            target_block_kv = min(
                max(MIN_BLOCK_KV, bound // BOUND_DIVISOR), MAX_BLOCK_KV[chip]
            )
        while (
            target_block_kv > MIN_BLOCK_KV
            and batch * pl.cdiv(max_seqlen_k, target_block_kv) < MIN_ITEMS
        ):
            target_block_kv //= 2
        max_items_per_step = MAX_ITEMS_PER_STEP
    shape = {
        "batch": batch,
        "num_query_rows": num_query_rows,
        "query_tokens": query_tokens,
        "cache_dtype": cache_dtype,
        "return_lse": return_lse,
    }
    vmem_budget = VMEM_BUDGET_FRACTION * vmem_limit_bytes()
    bound_pages = pl.cdiv(
        min(max_seqlen_k, pages_per_seq * page_size), page_size
    )
    while True:
        block_kv = mla_block_kv(page_size, bound_pages, target_block_kv)
        # Note (david): a step computes every item it holds, the padding past
        # the schedule's last item too, so it holds no more items than the
        # batch can have.
        items_per_step = max(
            1,
            min(
                max_items_per_step,
                TARGET_STEP_TOKENS // block_kv,
                batch * pl.cdiv(max_seqlen_k, block_kv),
            ),
        )
        config = MlaDecodeConfig(
            block_kv=block_kv, items_per_step=items_per_step
        )
        while (
            config.items_per_step > 1
            and mla_vmem_bytes(config, **shape) > vmem_budget
        ):
            config = MlaDecodeConfig(
                block_kv=block_kv, items_per_step=config.items_per_step // 2
            )
        if mla_vmem_bytes(config, **shape) <= vmem_budget:
            return config
        # Note (david): a block is whole lane tiles.
        elif (
            target_block_kv // 2 < NUM_LANES
            or mla_block_kv(page_size, bound_pages, target_block_kv // 2)
            >= block_kv
        ):
            raise NotImplementedError(
                f"flash_mla_decode needs more than {VMEM_BUDGET_FRACTION} of"
                f" the {vmem_limit_bytes()}-byte VMEM limit at one"
                f" {block_kv}-token item a step (batch {batch},"
                f" {num_query_rows} query rows)."
            )
        else:
            target_block_kv //= 2


def _single_request_many_rows(
    *, batch: int, query_tokens: int, num_query_rows: int, bound: int
) -> bool:
    """Whether the call is a row-bound single-request decode."""
    return (
        batch == 1
        and query_tokens == 1
        and num_query_rows >= SINGLE_REQUEST_MANY_ROWS
        and bound <= SINGLE_REQUEST_LARGE_BLOCK_BOUND
    )


def default_mla_config(
    *,
    batch: int,
    page_size: int,
    pages_per_seq: int,
    num_query_rows: int,
    query_tokens: int,
    cache_dtype: jnp.dtype,
    return_lse: bool,
    max_seqlen_k: int,
) -> MlaDecodeConfig:
    """The config of one build: the block that minimizes the chip's
    prior-weighted cost when cost constants are available, else the target
    block and items cap of its tuned_configs.json entry, else the chip's
    block for max_seqlen_k, the call's bound on kv_lens.

    A batch's lengths are runtime data, so with cost constants the choice
    minimizes the prior's weighted average cost over them instead of one
    length's cost; the block is fitted to the pages and the constants' VMEM
    fraction. The tuned table serves a chip or dtype with no cost constants,
    where it still beats the max_seqlen rule. A single-request many-row
    decode keeps the max_seqlen rule.
    """
    bound = max(MIN_BLOCK_KV, next_pow2(max_seqlen_k))
    # A row-bound single-request decode keeps the max_seqlen rule without
    # consulting or warning about the cost model.
    if not _single_request_many_rows(
        batch=batch,
        query_tokens=query_tokens,
        num_query_rows=num_query_rows,
        bound=bound,
    ):
        constants = get_mla_cost_constants(
            _default_chip(), jnp.dtype(cache_dtype).name
        )
        if constants is not None:
            config = choose_mla_decode_config(
                constants,
                batch=batch,
                page_size=page_size,
                pages_per_seq=pages_per_seq,
                num_query_rows=num_query_rows,
                query_tokens=query_tokens,
                cache_dtype=cache_dtype,
                return_lse=return_lse,
            )
            if config is not None:
                return config
    return _legacy_default_mla_config(
        batch=batch,
        page_size=page_size,
        pages_per_seq=pages_per_seq,
        num_query_rows=num_query_rows,
        query_tokens=query_tokens,
        cache_dtype=cache_dtype,
        return_lse=return_lse,
        max_seqlen_k=max_seqlen_k,
    )
