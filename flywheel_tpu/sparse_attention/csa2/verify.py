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

"""Causal DSpark K5 verify on vLLM's shared KV pool."""

import jax
import jax.numpy as jnp

from flywheel_tpu.core.tpu import NUM_SUBLANES
from flywheel_tpu.sparse_attention.csa2.attention import call_params
from flywheel_tpu.sparse_attention.csa2.gather import (
    RECORD_WORDS,
    gather_verified,
)
from flywheel_tpu.sparse_attention.csa2.kernels.attention import (
    MAIN_NONE,
    MAIN_WORDS,
    ROPE_DIM,
    attend_chunk,
)
from flywheel_tpu.sparse_attention.csa2.kernels.schedule import (
    CHUNK_ROWS,
    HEAD_DIM,
    ONE_RUN,
    RECORD_SLOTS,
)

VERIFY_WIDTH = 6
VERIFY_HEADS = 64
SWA_WORD_ROWS = 2


def _verify(
    q,
    raw,
    high,
    starts,
    positions,
    sink,
    rope_rows,
    metadata,
    bounds,
    page_size,
    scale,
    non_causal,
    bq,
    words=None,
    scales=None,
    counts=None,
):
    # vLLM passes bounds for both modes. Causal windows use positions and
    # the per-request replay floor in metadata, never the block bounds.
    del bounds
    tokens = q.shape[0]
    batch = starts.shape[0] - 1
    if (
        high is not None
        or non_causal
        or bq != VERIFY_WIDTH
        or page_size != CHUNK_ROWS
    ):
        raise ValueError(
            "Verify expects causal K5 and single-bank 64-token SWA pages"
        )
    if q.shape != (tokens, VERIFY_HEADS, HEAD_DIM) or q.dtype != jnp.bfloat16:
        raise ValueError("Verify requires BF16 [T,64,512] queries")
    if (
        tokens < bq
        or tokens % NUM_SUBLANES
        or batch <= 0
        or starts.ndim != 1
        or starts.dtype != jnp.int32
    ):
        raise ValueError("Invalid verify bucket or request boundaries")
    if (
        raw.dtype != jnp.int32
        or raw.ndim != 2
        or raw.shape[1] != RECORD_WORDS
        or raw.shape[0] % (page_size * SWA_WORD_ROWS)
    ):
        raise ValueError("The SWA pool must be INT32 [rows,128]")
    if positions.shape != (tokens,) or positions.dtype != jnp.int32:
        raise ValueError("Verify requires an INT32 position per query")
    if (
        metadata.ndim != 2
        or metadata.shape[0] != batch
        or metadata.shape[1] < 3
        or metadata.dtype != jnp.int32
    ):
        raise ValueError("Missing compact SWA pages")
    if rope_rows.shape != (tokens, ROPE_DIM) or sink.shape != (VERIFY_HEADS,):
        raise ValueError("Invalid rotary rows or sink shape")
    if words is not None:
        if (
            words.shape != (tokens, RECORD_SLOTS, RECORD_WORDS)
            or words.dtype != jnp.int32
        ):
            raise ValueError(
                "Expected a packed INT32 row for every selected record"
            )
        if scales.shape != words.shape[:2] or scales.dtype != jnp.float32:
            raise ValueError("Expected FP32 scales for gathered records")
        if counts.shape != (tokens,) or counts.dtype != jnp.int32:
            raise ValueError("Expected an INT32 record count per query")
    main = MAIN_NONE if words is None else MAIN_WORDS
    params = call_params(q, batch, scale, None, main)._replace(
        group=bq,
        layout=ONE_RUN,
        is_verify=True,
        use_prefill_schedule=False,
    )
    rope = rope_rows.astype(jnp.float32)
    if tokens > rope.shape[1]:
        rope = rope.T
    return attend_chunk(
        None,
        starts,
        positions,
        None,
        sink.astype(jnp.float32),
        q,
        rope,
        raw.reshape(-1, page_size * SWA_WORD_ROWS, RECORD_WORDS),
        metadata.T,
        None if words is None else words.reshape(-1, RECORD_WORDS),
        scales,
        None,
        params=params,
        counts=counts,
    )[0]


def attend(
    q: jax.Array,
    words: jax.Array,
    scales: jax.Array,
    raw: jax.Array,
    high: jax.Array | None,
    starts: jax.Array,
    positions: jax.Array,
    sink: jax.Array,
    rope_rows: jax.Array,
    metadata: jax.Array,
    bounds: jax.Array,
    counts: jax.Array,
    page_size: int,
    ratio: int,
    scale: float,
    non_causal: bool,
    bq: int,
) -> jax.Array:
    """Attend to the previous gather's valid prefix and the causal window."""
    if ratio not in (1, 2) or words is None:
        raise ValueError(
            "Main verify requires gathered records with ratio 1 or 2"
        )
    return _verify(
        q,
        raw,
        high,
        starts,
        positions,
        sink,
        rope_rows,
        metadata,
        bounds,
        page_size,
        scale,
        non_causal,
        bq,
        words,
        scales,
        counts,
    )


def attend_swa(
    q: jax.Array,
    raw: jax.Array,
    high: jax.Array | None,
    starts: jax.Array,
    positions: jax.Array,
    sink: jax.Array,
    rope_rows: jax.Array,
    metadata: jax.Array,
    bounds: jax.Array,
    page_size: int,
    scale: float,
    non_causal: bool,
    bq: int,
) -> jax.Array:
    return _verify(
        q,
        raw,
        high,
        starts,
        positions,
        sink,
        rope_rows,
        metadata,
        bounds,
        page_size,
        scale,
        non_causal,
        bq,
    )


def gather_attend(
    q: jax.Array,
    raw: jax.Array,
    high: jax.Array | None,
    scales: jax.Array,
    high_scales: jax.Array | None,
    selected: jax.Array,
    pages: jax.Array,
    main_starts: jax.Array,
    swa: jax.Array,
    swa_high: jax.Array | None,
    starts: jax.Array,
    positions: jax.Array,
    sink: jax.Array,
    rope_rows: jax.Array,
    metadata: jax.Array,
    bounds: jax.Array,
    main_page_size: int,
    swa_page_size: int,
    ratio: int,
    scale: float,
    non_causal: bool,
    bq: int,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """Return BF16 attention and the packed words, FP32 scales and counts.

    As in vLLM, selected is a prefix of valid logical IDs followed by -1.
    Both main and SWA pages refer to single-bank INT32 pools.
    """
    if high is not None or high_scales is not None:
        raise ValueError("Verify expects a single main KV bank")
    if selected.shape != (q.shape[0], RECORD_SLOTS):
        raise ValueError("Verify expects 512 selected indices per token")
    # The producer has already mapped masked slots to -1. Gather only
    # valid rows, preserving the caller's order and its per-token counts.
    words, values, counts = gather_verified(
        raw, scales, selected, pages, main_starts, main_page_size
    )
    output = attend(
        q,
        words,
        values,
        swa,
        swa_high,
        starts,
        positions,
        sink,
        rope_rows,
        metadata,
        bounds,
        counts,
        swa_page_size,
        ratio,
        scale,
        non_causal,
        bq,
    )
    return output, words, values, counts
