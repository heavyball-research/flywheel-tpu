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

"""CSA2 attention (DeepSeek-V4.1 compressed sparse attention): each token
attends its selected compressed records, its sliding window of SWA rows and
a per-head sink, and the output's rope dims rotate back by its position.

Three call forms: the sliding window alone; with a selection, whose records
the SparseCore gathers in one or more chunks; or with the records a
selection call returned (Csa2Gathered).

With records, each request takes a mode (routing.py): sparse, as above, or
masked-dense (masked_dense.py), whose pass writes its requests' rows into
the sparse pass's output.
"""

import functools
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from flywheel_tpu.core.tpu import BF16_TILE_ROWS, NUM_LANES
from flywheel_tpu.softmax_attention.config import LOG2E
from flywheel_tpu.sparse_attention.common.utils import (
    FP8_DTYPE,
    after,
    chunk_starts,
    slot_indices,
    token_values,
)
from flywheel_tpu.sparse_attention.csa2.gather import (
    RECORD_DTYPE,
    RECORD_WORDS,
    Csa2Selection,
    GatherOperands,
    check_indices,
    check_requests,
    check_selection,
    gather_chunk,
    gather_operands,
    has_shared_copy,
    read_once,
    table_width,
    tiled_indices,
)
from flywheel_tpu.sparse_attention.csa2.kernels.attention import (
    MAIN_KEYS,
    MAIN_NONE,
    MAIN_PAGES,
    MAIN_WORDS,
    Csa2KernelParams,
    PagedRecords,
    attend_chunk,
)
from flywheel_tpu.sparse_attention.csa2.kernels.schedule import (
    ACCUMULATOR_ROWS,
    CHUNK_ROWS,
    HEAD_DIM,
    MAX_TOKENS_PER_STEP,
    ONE_RUN,
    RECORD_SLOTS,
    STEP_WORDS,
    WINDOW_WORDS,
    step_shape,
)
from flywheel_tpu.sparse_attention.csa2.masked_dense import (
    NO_BITMAP,
    bitmap_total_rows,
    csa2_selection_bitmap_pallas,
)
from flywheel_tpu.sparse_attention.csa2.routing import (
    has_masked_dense,
    request_routes,
)

__all__ = ["Csa2Gathered", "Csa2Selection", "csa2_attention"]

ROPE_DIM = 64
MAX_HEADS = 128
# H is a multiple of HEAD_MULTIPLE; the kernel pads it to a multiple of
# BF16_TILE_ROWS.
HEAD_MULTIPLE = 8
MIN_SWA_PAGE_SIZE = CHUNK_ROWS
QUERY_DTYPE = jnp.dtype(jnp.bfloat16)
# The default schedule overlaps a chunk's gather with the preceding
# chunk's attention. For this prefill bucket, concurrent gather and KV
# writeback contend for HBM. Keep that call in one chunk instead.
PREFILL_SHAPE = (2048, 16, 64)  # Tokens, padded requests, query heads.
PREFILL_PAGE_RECORDS = 128
ONE_CHUNK_TOKENS = 32
FOUR_CHUNK_TOKENS = 512
MAX_CHUNK_TOKENS = 512
# Note (david): a kernel call's SMEM holds, per token of its chunk, up to a
# step row of STEP_WORDS words, the token's window and its request and
# position; a call without records of more than MAX_KERNEL_TOKENS tokens,
# the largest power of two whose words fit in SMEM_BYTES, runs in chunks.
SMEM_BYTES = 1 << 20
WORD_BYTES = 4
TOKEN_TABLE_WORDS = 2
SMEM_TOKEN_WORDS = STEP_WORDS + WINDOW_WORDS + TOKEN_TABLE_WORDS
MAX_KERNEL_TOKENS = 1 << (
    (SMEM_BYTES // (WORD_BYTES * SMEM_TOKEN_WORDS)).bit_length() - 1
)


class Csa2Gathered(NamedTuple):
    """Opaque reusable records. A short sparse call can keep the original
    packed words instead of writing back a second copy in FP8 dimension
    order. Both layouts mark unused slots with a zero scale.
    """

    keys: (
        jax.Array
    )  # FP8 (T * K, HEAD_DIM) or packed INT32 (T, K, RECORD_WORDS)
    scales: jax.Array  # (T * K,) f32

    @property
    def packed(self) -> bool:
        return self.keys.dtype == RECORD_DTYPE


class CallOperands(NamedTuple):
    """The kernel operands every chunk of a call shares."""

    cu_q_lens: jax.Array
    kv_lens: jax.Array
    windows: jax.Array | None
    sink: jax.Array
    q: jax.Array
    cos_sin: jax.Array
    swa_cache: jax.Array
    swa_table: jax.Array

    def attend(
        self,
        params,
        first_token: int | jax.Array,
        records,
        scales,
        previous,
        **routed,
    ):
        """The kernel on the chunk of tokens from first_token, with the
        chunk's windows; routed: its routes and paged records."""
        windows = self.windows
        if windows is not None and params.chunk_tokens < self.q.shape[0]:
            windows = windows[
                WINDOW_WORDS
                * first_token : WINDOW_WORDS
                * (first_token + params.chunk_tokens)
            ]
        first = (
            jnp.asarray(np.full(1, first_token, np.int32))
            if isinstance(first_token, int)
            else jnp.broadcast_to(jnp.asarray(first_token, jnp.int32), (1,))
        )
        return attend_chunk(
            first,
            *self._replace(windows=windows),
            records,
            scales,
            previous,
            params=params,
            **routed,
        )


@functools.partial(jax.jit, static_argnames=("sm_scale", "return_gathered"))
def csa2_attention(
    q: jax.Array,
    swa_cache: jax.Array,
    swa_block_table: jax.Array,
    cu_q_lens: jax.Array,
    kv_lens: jax.Array,
    sink: jax.Array,
    cos_sin: jax.Array,
    *,
    sm_scale: float,
    selection: Csa2Selection | None = None,
    gathered: Csa2Gathered | None = None,
    swa_windows: jax.Array | None = None,
    return_gathered: bool = False,
) -> jax.Array | tuple[jax.Array, Csa2Gathered]:
    """CSA2 attention of T packed tokens.

    Args:
      q: (T, H, HEAD_DIM) bf16, H a multiple of 8 up to MAX_HEADS.
      swa_cache: (pages, page_size, HEAD_DIM) bf16, page_size a power of two
        of at least MIN_SWA_PAGE_SIZE rows.
      swa_block_table: (B * swa_pages_per_seq,) int32 SWA page of each
        request page, request r's row at [r * swa_pages_per_seq, ...); only
        the pages a token's window covers are read.
      cu_q_lens: (B + 1,) int32: request r's tokens are rows [cu_q_lens[r],
        cu_q_lens[r + 1]); rows past cu_q_lens[B] are padding, output 0.
      kv_lens: (B,) int32, the last token of request r at position
        kv_lens[r] - 1.
      sink: (H,) f32 per-head sink logits; a head at +inf attends nothing
        (output 0), one at -inf has no sink.
      cos_sin: (max_position * ROPE_DIM,) f32, position p's [cos | sin] at
        [ROPE_DIM p, ROPE_DIM (p + 1)).
      sm_scale: the logits' scale of q . k.
      selection: the records each token attends, gathered by the call;
        any top_k up to RECORD_SLOTS.
      gathered: the records a selection call with the same selection,
        record cache and requests returned.
      swa_windows: (WINDOW_WORDS * T,) int32, token t's window [lo, hi) at
        [WINDOW_WORDS t, WINDOW_WORDS (t + 1)), by default
        [max(0, p - SWA_WINDOW + 1), p + 1); within a request lo and hi
        never decrease, and hi - lo <= TILE_ROWS - CHUNK_ROWS.
      return_gathered: with a selection, also return its Csa2Gathered.

    Returns:
      out (T, H, HEAD_DIM) bf16, or (out, Csa2Gathered) with
      return_gathered.
    """
    check_operands(
        q,
        swa_cache,
        swa_block_table,
        cu_q_lens,
        kv_lens,
        sink,
        cos_sin,
        swa_windows,
    )
    check_records(
        q.shape[0], selection, gathered, return_gathered, cu_q_lens, kv_lens
    )
    operands = CallOperands(
        cu_q_lens=cu_q_lens,
        kv_lens=kv_lens,
        windows=swa_windows,
        sink=sink,
        q=q,
        cos_sin=cos_sin,
        swa_cache=swa_cache,
        swa_table=swa_block_table,
    )
    main = MAIN_NONE
    if selection is not None:
        main = MAIN_WORDS
    elif gathered is not None:
        main = MAIN_WORDS if gathered.packed else MAIN_KEYS
    params = call_params(q, kv_lens.shape[0], sm_scale, swa_windows, main=main)
    if q.shape[0] == 0:
        outputs = (
            jnp.zeros(q.shape, q.dtype),
            jnp.zeros((0, HEAD_DIM), FP8_DTYPE),
            jnp.zeros((0,), jnp.float32),
        )
    elif selection is not None:
        outputs = attend_routed_selection(
            operands, params, selection, return_gathered
        )
    elif gathered is not None:
        keys = gathered.keys
        if gathered.packed:
            keys = keys.reshape(-1, RECORD_WORDS)
        outputs = attend_records(operands, params, keys, gathered.scales)
    else:
        outputs = attend_records(operands, params, None, None)
    if return_gathered:
        return outputs[0], Csa2Gathered(*outputs[1:])
    return outputs[0]


def alloc_uninit(shapes, name: str):
    """Allocates uninitialized HBM buffer(s) without zeroing them."""
    hbm = pl.BlockSpec(memory_space=pltpu.HBM)
    out_specs = [hbm] * len(shapes) if isinstance(shapes, list) else hbm
    return pl.pallas_call(
        lambda *_: None,
        grid=(1,),
        out_specs=out_specs,
        out_shape=shapes,
        name=name,
    )()


def uninit_outputs(
    q: jax.Array, return_gathered: bool
) -> tuple[jax.Array, ...]:
    """Allocates output HBM buffers without zeroing for in-place writes."""
    shapes = [jax.ShapeDtypeStruct(q.shape, q.dtype)]
    if return_gathered:
        rows = q.shape[0] * RECORD_SLOTS
        shapes += [
            jax.ShapeDtypeStruct((rows, HEAD_DIM), FP8_DTYPE),
            jax.ShapeDtypeStruct((rows,), jnp.float32),
        ]
    return tuple(alloc_uninit(shapes, "csa2_alloc_outputs"))


def attend_routed_selection(
    operands: CallOperands,
    params: Csa2KernelParams,
    selection: Csa2Selection,
    return_gathered: bool,
) -> tuple[jax.Array, ...]:
    """A selection call: the sparse pass, then, when the call's shapes allow
    the mode, the masked-dense pass. When every real request routes
    masked-dense, skips sparse metadata, gathers, and sparse attention."""
    cu_q_lens, kv_lens, record_lens = read_once(
        operands.cu_q_lens, operands.kv_lens, selection.record_lens
    )
    selection = selection._replace(record_lens=record_lens)
    num_tokens = params.num_tokens
    if params.streaming:
        # The gather itself is the reusable buffer; no FP8 writeback.
        gather = gather_operands(selection, cu_q_lens, kv_lens, num_tokens)
        words, scales = gather_chunk(gather, 0)
        (out,) = operands.attend(params, 0, words, scales, None)
        if return_gathered:
            return (
                out,
                words.reshape(num_tokens, RECORD_SLOTS, RECORD_WORDS),
                scales,
            )
        return (out,)

    routes = None
    if has_masked_dense(
        selection.record_cache.shape[1],
        params.layout,
        params.num_tokens,
        kv_lens.shape[0],
    ):
        routes = request_routes(cu_q_lens, record_lens)
    num_requests = kv_lens.shape[0]
    single_prefill = (
        return_gathered
        and (num_tokens, num_requests, operands.q.shape[1]) == PREFILL_SHAPE
        and selection.record_cache.shape[1] == PREFILL_PAGE_RECORDS
        and not params.has_windows
        and params.layout == ONE_RUN
        and params.group == MAX_TOKENS_PER_STEP
    )
    # The sampled record directory and larger scale copy use the TPU7x
    # subcore's 512 KiB VMEM. Other shapes keep their whole-page plans.
    sampled_prefill = (
        single_prefill
        and pltpu.get_tpu_info().chip_version == pltpu.ChipVersion.TPU_7X
    )
    chunk = num_tokens if single_prefill else chunk_tokens(num_tokens)
    if routes is None:
        gather = gather_operands(selection, cu_q_lens, kv_lens, chunk)
        outputs, _ = attend_selection(
            operands, params, gather, return_gathered, None
        )
        return outputs
    largest = jnp.max(routes, keepdims=True)
    has_routed = largest[0] >= 0
    has_sparse = jnp.any((cu_q_lens[1:] > cu_q_lens[:-1]) & (routes < 0))
    kernel_routes = jnp.concatenate(
        [routes, largest, has_sparse.astype(jnp.int32).reshape(1)]
    )

    def _make_bitmap(idx):
        token = jnp.arange(num_tokens, dtype=jnp.int32)
        is_masked = (token_values(cu_q_lens, routes, num_tokens) >= 0) & (
            token < cu_q_lens[-1]
        )
        bitmap_lens = jnp.where(is_masked, selection.record_lens, NO_BITMAP)
        return csa2_selection_bitmap_pallas(idx, bitmap_lens)

    def _uninit_bitmap():
        return alloc_uninit(
            jax.ShapeDtypeStruct(
                (bitmap_total_rows(num_tokens), NUM_LANES), jnp.int32
            ),
            "csa2_alloc_bitmap",
        )

    def _run_sparse():
        gather = gather_operands(
            selection,
            cu_q_lens,
            kv_lens,
            chunk,
            routes,
            sampled=sampled_prefill,
        )
        outputs, first_words = attend_selection(
            operands, params, gather, return_gathered, kernel_routes
        )
        bitmap = lax.cond(
            has_routed,
            lambda: _make_bitmap(after(gather.indices, first_words)),
            _uninit_bitmap,
        )
        return tuple(outputs), bitmap

    def _skip_sparse():
        outputs = uninit_outputs(operands.q, return_gathered)
        indices = tiled_indices(
            slot_indices(selection.topk_indices, RECORD_SLOTS)
        )
        bitmap = lax.cond(
            has_routed, lambda: _make_bitmap(indices), _uninit_bitmap
        )
        return outputs, bitmap

    outputs, bitmap = lax.cond(has_sparse, _run_sparse, _skip_sparse)
    return tuple(
        attend_records(
            operands,
            params._replace(
                main=MAIN_PAGES,
                writes_keys=return_gathered,
                has_modes=True,
            ),
            selection.record_cache,
            selection.record_scales,
            outputs,
            routes=kernel_routes,
            paged=PagedRecords(selection.block_table, bitmap),
        )
    )


def attend_records(
    operands: CallOperands,
    params: Csa2KernelParams,
    records,
    scales,
    previous=None,
    **routed,
) -> tuple[jax.Array, ...]:
    """A kernel over every token of a call: one kernel call, or above
    MAX_KERNEL_TOKENS tokens chunks of at most that many, each writing its
    rows into the outputs before it (previous's, if given)."""
    num_tokens = params.num_tokens
    if num_tokens <= MAX_KERNEL_TOKENS:
        return operands.attend(
            params._replace(has_previous=previous is not None),
            0,
            records,
            scales,
            previous,
            **routed,
        )
    chunk = -(-num_tokens // -(-num_tokens // MAX_KERNEL_TOKENS))
    outputs = previous
    for first in chunk_starts(num_tokens, chunk):
        outputs = operands.attend(
            params._replace(
                chunk_tokens=chunk, has_previous=outputs is not None
            ),
            first,
            records,
            scales,
            outputs,
            **routed,
        )
    return outputs


def call_params(
    q: jax.Array, num_requests: int, sm_scale: float, windows, main: str
) -> Csa2KernelParams:
    """The kernel parameters of a call on q with the main records main, over
    all its tokens; the kernel pads the heads to a multiple of
    BF16_TILE_ROWS."""
    num_tokens, num_heads, _ = q.shape
    heads = -(-num_heads // BF16_TILE_ROWS) * BF16_TILE_ROWS
    streaming = num_tokens <= MAX_KERNEL_TOKENS and not has_shared_copy(
        num_tokens, num_requests
    )
    layout, group = step_shape(
        num_tokens=num_tokens,
        num_requests=num_requests,
        num_heads=heads,
        has_records=main != MAIN_NONE,
        streaming=streaming,
    )
    if (
        main == MAIN_NONE
        and layout == ONE_RUN
        and windows is None
        and num_tokens >= 2 * group * num_requests
        and group >= 2
        and group % 2 == 0
        and 2 * group * heads <= ACCUMULATOR_ROWS
    ):
        group *= 2
    return Csa2KernelParams(
        num_tokens=num_tokens,
        num_heads=heads,
        group=group,
        has_windows=windows is not None,
        layout=layout,
        streaming=streaming,
        main=main,
        writes_keys=False,
        chunk_tokens=num_tokens,
        sm_scale_log2=sm_scale * LOG2E,
        has_previous=False,
    )


def attend_selection(
    operands: CallOperands,
    params: Csa2KernelParams,
    gather: GatherOperands,
    return_gathered: bool,
    kernel_routes: jax.Array | None,
) -> tuple[tuple[jax.Array, ...], jax.Array]:
    """(outputs, the first chunk's gathered words): the call's sparse tokens
    (every token without routes; kernel_routes: the routes with their
    largest and has_sparse flag appended) gathered and attended chunk after
    chunk: chunk i + 1's gather depends on nothing of chunk i's attention, so
    the SparseCore runs it under that attention. The first chunk makes the
    outputs, the others write their rows into them. A top_k below
    RECORD_SLOTS reads unused slots past it."""
    chunk = gather.chunk_tokens
    params = params._replace(
        writes_keys=return_gathered,
        chunk_tokens=chunk,
        has_modes=kernel_routes is not None,
    )
    starts = chunk_starts(params.num_tokens, chunk)
    outputs = uninit_outputs(operands.q, return_gathered)
    first_words = None
    for first in starts:
        words, scales = gather_chunk(gather, first)
        first_words = words if first_words is None else first_words
        outputs = operands.attend(
            params._replace(has_previous=True),
            first,
            words,
            scales,
            outputs,
            routes=kernel_routes,
        )
    return outputs, first_words


def chunk_tokens(num_tokens: int) -> int:
    """Tokens a chunk of a call of num_tokens tokens holds."""
    if num_tokens <= ONE_CHUNK_TOKENS:
        num_chunks = 1
    elif num_tokens < FOUR_CHUNK_TOKENS:
        num_chunks = 2
    else:
        num_chunks = max(4, -(-num_tokens // MAX_CHUNK_TOKENS))
    return -(-num_tokens // num_chunks)


def check_operands(
    q,
    swa_cache,
    swa_block_table,
    cu_q_lens,
    kv_lens,
    sink,
    cos_sin,
    swa_windows,
) -> None:
    """Fails unless the operands have csa2_attention's shapes and dtypes."""
    table_width(
        swa_block_table,
        check_requests(cu_q_lens, kv_lens),
        "swa_block_table",
    )
    num_tokens, num_heads = q.shape[:2]
    if q.ndim != 3 or q.shape[2] != HEAD_DIM or q.dtype != QUERY_DTYPE:
        raise ValueError(
            f"q must be (T, H, {HEAD_DIM}) bf16; got {q.shape} {q.dtype}."
        )
    if num_heads % HEAD_MULTIPLE or num_heads > MAX_HEADS:
        raise NotImplementedError(
            f"H must be a multiple of {HEAD_MULTIPLE} up to {MAX_HEADS}; got"
            f" {num_heads}."
        )
    pages, page_size = swa_cache.shape[:2]
    if (
        swa_cache.shape[2:] != (HEAD_DIM,)
        or swa_cache.dtype != QUERY_DTYPE
        or pages == 0
        or page_size < MIN_SWA_PAGE_SIZE
        or page_size & (page_size - 1)
    ):
        raise ValueError(
            f"swa_cache must be (pages >= 1, page_size, {HEAD_DIM}) bf16 with"
            f" page_size a power of two >= {MIN_SWA_PAGE_SIZE}; got"
            f" {swa_cache.shape} {swa_cache.dtype}."
        )
    if sink.shape != (num_heads,) or sink.dtype != jnp.float32:
        raise ValueError(
            f"sink must be ({num_heads},) f32; got {sink.shape} {sink.dtype}."
        )
    if (
        cos_sin.ndim != 1
        or cos_sin.shape[0] == 0
        or cos_sin.shape[0] % ROPE_DIM
        or cos_sin.dtype != jnp.float32
    ):
        raise ValueError(
            f"cos_sin must be (max_position * {ROPE_DIM},) f32; got"
            f" {cos_sin.shape} {cos_sin.dtype}."
        )
    window_words = WINDOW_WORDS * num_tokens
    if swa_windows is not None and (
        swa_windows.shape != (window_words,) or swa_windows.dtype != jnp.int32
    ):
        raise ValueError(
            f"swa_windows must be ({window_words},) int32; got"
            f" {swa_windows.shape} {swa_windows.dtype}."
        )


def check_records(
    num_tokens, selection, gathered, return_gathered, cu_q_lens, kv_lens
) -> None:
    """Fails unless at most one of selection and gathered is given, with
    return_gathered only on a selection, and a selection has Csa2Selection's
    shapes and dtypes for the requests and the tokens (check_selection,
    check_indices)."""
    if selection is not None and gathered is not None:
        raise ValueError("Pass selection or gathered, not both.")
    if return_gathered and selection is None:
        raise ValueError("return_gathered needs a selection.")
    if selection is not None:
        check_selection(selection, cu_q_lens, kv_lens)
        check_indices(selection.topk_indices, num_tokens)
    if gathered is not None:
        rows = num_tokens * RECORD_SLOTS
        if gathered.packed:
            valid = num_tokens <= MAX_KERNEL_TOKENS and gathered.keys.shape == (
                num_tokens,
                RECORD_SLOTS,
                RECORD_WORDS,
            )
        else:
            valid = (
                gathered.keys.shape == (rows, HEAD_DIM)
                and gathered.keys.dtype == FP8_DTYPE
            )
        if (
            not valid
            or gathered.scales.shape != (rows,)
            or gathered.scales.dtype != jnp.float32
        ):
            raise ValueError(
                "gathered must come from a selection call on the same tokens;"
                f" got keys {gathered.keys.shape} and scales"
                f" {gathered.scales.shape}."
            )
