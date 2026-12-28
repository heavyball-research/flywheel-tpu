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

"""Read-only varlen forward kernel over a paged KV cache."""

# Each sequence attends its own cache prefix [0, seqused_k[r]), staged page by
# page through its block table row. The cache is one merged (num_pages,
# page_size, cache_heads, head_dim) pool whose token rows interleave the kv
# heads' K and V rows in kv_layout's merged order. Every head group is one kv
# head, which stages only the u32 word rows of each page that hold its K and V,
# and whose q heads are stacked over the rows of every score fragment.
#
# On a chip with MXU accumulators a head_dim 128 or 256 build runs its fragments
# on the explicit MXU pipeline instead (mxu/kernels/paged.py).


from functools import partial

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from flywheel_tpu.core.tiling import round_up, vmem_buffer_bytes
from flywheel_tpu.core.tpu import F32_BYTES, NUM_LANES
from flywheel_tpu.softmax_attention.config import (
    MIN_Q_TILES_PER_BLOCK,
    PAGE_SIZE_MULTIPLE,
    BlockSizes,
    PagedKVInfo,
    vmem_limit_bytes,
)
from flywheel_tpu.softmax_attention.fwd_blocks import (
    NUM_O_SLOTS,
    NUM_PENDING_FIELDS,
)
from flywheel_tpu.softmax_attention.fwd_call import (
    check_rotary_operands,
    rotary_fields,
)
from flywheel_tpu.softmax_attention.fwd_io import (
    NUM_KV_STAGES,
    NUM_SEMS,
    split_fwd_refs,
)
from flywheel_tpu.softmax_attention.kernels.fwd_varlen import packed_fwd_body
from flywheel_tpu.softmax_attention.kv_layout import (
    HEAD_DIM_PACKED_KV,
    is_head_dim_packed,
    kv_word_rows,
    resolve_merged_kv_heads,
    resolve_packed_kv_heads,
)
from flywheel_tpu.softmax_attention.mxu.config import (
    block_ring,
    mxu_row_layout,
    num_row_states,
    paged_mxu_block_sizes,
    paged_uses_mxu_pipeline,
    pivot_kept_rows,
)
from flywheel_tpu.softmax_attention.mxu.kernels.paged import (
    paged_mxu_fwd_body,
    stream_state_words,
)
from flywheel_tpu.softmax_attention.mxu.pipeline import FRAGMENT_ROWS
from flywheel_tpu.softmax_attention.mxu.row_state import NUM_CHECKPOINTS
from flywheel_tpu.softmax_attention.schedule import (
    ScheduleTableLayout,
    make_paged_fwd_schedule,
    paged_schedule_table,
)
from flywheel_tpu.softmax_attention.softmax import (
    overflow_guard_threshold,
    sink_logits,
)
from flywheel_tpu.softmax_attention.traits import FwdTraits
from flywheel_tpu.softmax_attention.variant import Variant, VariantOperands

# Note (david): the distance-1 fragment pipeline keeps five score-shaped f32
# temporaries live, plus a one-byte bounds mask per score.
SCORE_TEMPORARY_BYTES = 5 * F32_BYTES + 1
# Note (david): no per-head fold. The fragment pipeline is fully unrolled over
# head_fold * compute tiles, and folding a kv head's q heads that way measured
# 2.1x slower on v6e (h32 k4 d256, 1024-token chunks over 16K: 22.6 against
# 10.6 ms) with a 15x longer compile. The kv head's q heads are folded into the
# fragment rows instead (the paged gqa_fold).
PAGED_HEAD_FOLD = 1


def flash_fwd_varlen_paged_kernel(
    # Inputs.
    table_smem_ref: jax.Ref,  # [layout.size] i32 schedule table
    block_table_smem_ref: jax.Ref,  # flattened block table, i32
    kv_scales_smem_ref: jax.Ref,  # [2] f32 K and V descales
    # The sinks (with sinks), Q and cache operands, outputs and scratch.
    *refs: jax.Ref,
    traits: FwdTraits,
    variant: Variant,
    layout: ScheduleTableLayout,
) -> None:
    if variant.has_sinks:
        sinks_smem_ref, q_hbm_ref, kv_hbm_ref, *refs = refs
    else:
        sinks_smem_ref = None
        q_hbm_ref, kv_hbm_ref, *refs = refs
    window_left, window_right = variant.window
    schedule = make_paged_fwd_schedule(
        table_smem_ref,
        block_table_smem_ref,
        layout=layout,
        num_head_groups=traits.num_head_groups,
        q_heads_per_kv_head=traits.q_heads_per_kv_head,
        bq=traits.bq,
        bkv=traits.bkv,
        bkv_compute=traits.bkv_compute,
        page_size=traits.paged.page_size,
        pages_per_seq=traits.paged.pages_per_seq,
        causal=window_right == 0,
        left=window_left,
    )
    # Note (david): K and V share the one merged cache operand. The K and V
    # descales arrive in SMEM, so a new descale value compiles no new kernel.
    q_scale = variant.q_scale * kv_scales_smem_ref[0]
    v_scale = kv_scales_smem_ref[1]
    operands = VariantOperands(
        q_scale=q_scale, v_scale=v_scale, sinks_smem_ref=sinks_smem_ref
    )
    q_refs, kv_refs, out_refs, bounds, scratch = split_fwd_refs(
        traits, variant.return_lse, q_hbm_ref, kv_hbm_ref, None, refs
    )
    variant = variant.without_mask()
    if traits.uses_mxu_pipeline:
        paged_mxu_fwd_body(
            traits,
            variant,
            schedule,
            q_refs,
            kv_refs,
            out_refs,
            scratch,
            operands=operands,
        )
    else:
        (state,) = scratch
        packed_fwd_body(
            traits,
            variant,
            schedule,
            q_refs,
            kv_refs,
            out_refs,
            state,
            bounds,
            operands,
        )


def paged_scratch_shapes(
    block_sizes: BlockSizes,
    *,
    head_dim: int,
    return_lse: bool,
    rotary_dtype: jnp.dtype | None,
    gqa_fold: int,
    kv_dtype: jnp.dtype,
    uses_mxu_pipeline: bool,
) -> list[pl.MemoryRef]:
    """Every scratch buffer of one paged build, in the order the kernel
    unpacks them: Q stage, (K, V) word staging, K and V planes, bounds rows
    per kv compute tile, Q rotary coefficients, out stage, the row state
    (paged_row_state_buffers), the DMA semaphores and the lse stage.

    The kernel allocates them all, and estimate_vmem_bytes sums the VMEM
    ones. The Q, out, plane and pending V buffers are bf16, q's dtype
    (check_paged_inputs). An explicit MXU build stages kv in block_ring's
    slots of one block, plus one for a replay's tile, has no planes and no
    bounds rows, and stages a replayed row's Q in one more Q slot."""
    bq, bkv = block_sizes.block_q, block_sizes.block_kv
    bkv_compute = block_sizes.block_kv_compute
    num_stages = block_sizes.num_stages
    if uses_mxu_pipeline:
        num_kv_stages = block_ring(gqa_fold * bq, bkv).num_staging_slots
        num_q_slots = num_stages + 1
    else:
        num_kv_stages = NUM_KV_STAGES
        num_q_slots = num_stages
    bf16, f32 = jnp.dtype(jnp.bfloat16), jnp.dtype(jnp.float32)
    vmem = pltpu.VMEM
    head_shape = (gqa_fold, bq, head_dim) if gqa_fold > 1 else (bq, head_dim)
    if rotary_dtype is None:
        num_rotary_streams = 0
        rotary_buffers = []
    else:
        num_rotary_streams = 1
        # Note (david): prepare_rotary's one batch plane is shared by every
        # head, so one Q coefficient group is staged.
        rotary_buffers = [
            vmem((num_q_slots, 1, bq, head_dim), jnp.dtype(rotary_dtype))
        ]
    if return_lse:
        lse_buffers = [vmem((num_stages, bq, NUM_LANES), f32)]
    else:
        lse_buffers = []
    # Note (david): a paged block stages the u32 word rows holding one kv
    # head's K and V, then unpacks them into one bf16 K and one bf16 V
    # plane; a word's (kv_word_rows, head_dim) rows pad to nothing, so the
    # staging costs what two dense planes of the cache dtype would.
    word_buffer = vmem(
        (num_kv_stages, bkv, 1, kv_word_rows(kv_dtype), head_dim),
        kv_dtype,
    )
    if uses_mxu_pipeline:
        unpack_buffers = []
    else:
        # Note (david): the per-seq kernel synthesizes its bounds rows (the q
        # lower bound, plus the span under a left window) once per block
        # in-kernel, so it needs one block's rows, not a kv-stream ring. Both
        # rows share one (8, 128) int32 tile, so the span row costs no extra
        # VMEM.
        unpack_buffers = [
            vmem((2, bkv, head_dim), bf16),
            vmem((bkv // bkv_compute, 2, bkv_compute), jnp.int32),
        ]
    return [
        vmem((num_q_slots, *head_shape), bf16),
        word_buffer,
        *unpack_buffers,
        *rotary_buffers,
        vmem((num_stages, *head_shape), bf16),
        *paged_row_state_buffers(
            block_sizes,
            head_dim=head_dim,
            gqa_fold=gqa_fold,
            uses_mxu_pipeline=uses_mxu_pipeline,
        ),
        pltpu.SemaphoreType.DMA(
            (NUM_SEMS + num_rotary_streams, max(num_q_slots, num_kv_stages))
        ),
        *lse_buffers,
    ]


def paged_row_state_buffers(
    block_sizes: BlockSizes,
    *,
    head_dim: int,
    gqa_fold: int,
    uses_mxu_pipeline: bool,
) -> list[pl.MemoryRef]:
    """The row state scratch of a paged build. The dot_general loop keeps row
    max, the row sum pair, the f32 accumulator's NUM_O_SLOTS slots, pending
    probs, pending V tile, and SMEM guard flags, block parity and pending-PV
    fields. An explicit MXU build keeps num_row_states row states, the entry
    state of NUM_CHECKPOINTS check units, and in SMEM the kv block stream and
    the guard flags of a row and of a check unit."""
    group_bq = gqa_fold * block_sizes.block_q
    bf16, f32 = jnp.dtype(jnp.bfloat16), jnp.dtype(jnp.float32)
    vmem, smem = pltpu.VMEM, pltpu.SMEM
    if uses_mxu_pipeline:
        num_states = num_row_states(group_bq // FRAGMENT_ROWS)
        return [
            vmem((num_states, group_bq, NUM_LANES), f32),
            vmem((num_states, group_bq, NUM_LANES), f32),
            vmem((num_states, group_bq, head_dim), f32),
            vmem((NUM_CHECKPOINTS, group_bq, NUM_LANES), f32),
            vmem((NUM_CHECKPOINTS, group_bq, head_dim), f32),
            smem(
                (
                    stream_state_words(
                        block_ring(group_bq, block_sizes.block_kv)
                    ),
                ),
                jnp.int32,
            ),
            smem((PAGED_HEAD_FOLD,), jnp.int32),
            smem((1,), jnp.int32),
        ]
    bkv_compute = block_sizes.block_kv_compute
    return [
        vmem((group_bq, NUM_LANES), f32),
        vmem((2, group_bq, NUM_LANES), f32),
        vmem((NUM_O_SLOTS, group_bq, head_dim), f32),
        vmem((gqa_fold * block_sizes.block_q_compute, bkv_compute), f32),
        vmem((bkv_compute, head_dim), bf16),
        smem((PAGED_HEAD_FOLD,), jnp.int32),
        smem((1,), jnp.int32),
        smem((NUM_PENDING_FIELDS,), jnp.int32),
    ]


def estimate_vmem_bytes(
    block_sizes: BlockSizes,
    *,
    head_dim: int,
    return_lse: bool,
    rotary_dtype: jnp.dtype | None,
    gqa_fold: int,
    kv_dtype: jnp.dtype,
    uses_mxu_pipeline: bool,
) -> int:
    """Scoped VMEM bytes of one paged build: its VMEM scratch plus, on the
    dot_general loop, the score temporaries of one compute fragment."""
    scratch_bytes = sum(
        vmem_buffer_bytes(buffer.shape, buffer.dtype)
        for buffer in paged_scratch_shapes(
            block_sizes,
            head_dim=head_dim,
            return_lse=return_lse,
            rotary_dtype=rotary_dtype,
            gqa_fold=gqa_fold,
            kv_dtype=kv_dtype,
            uses_mxu_pipeline=uses_mxu_pipeline,
        )
        if buffer.memory_space == pltpu.VMEM
    )
    if uses_mxu_pipeline:
        return scratch_bytes
    temporary_bytes = (
        gqa_fold
        * block_sizes.block_q_compute
        * block_sizes.block_kv_compute
        * SCORE_TEMPORARY_BYTES
    )
    return scratch_bytes + temporary_bytes


def resolve_paged_kv_heads(
    head_dim: int, kv_cache: jax.Array, nheads_k: int | None
) -> tuple[int, bool]:
    """(KV heads, is_head_dim_packed) of a paged cache read with q of
    head_dim: merged, or at kv_layout.HEAD_DIM_PACKED_KV packed along
    head_dim, its rows twice q's width."""
    if is_head_dim_packed(head_dim):
        num_kv_heads = resolve_packed_kv_heads(
            kv_cache.shape, kv_cache.dtype, nheads_k
        )
        return num_kv_heads, True
    *_, cache_heads, cache_head_dim = kv_cache.shape
    if cache_head_dim != head_dim or head_dim % NUM_LANES:
        raise ValueError(
            f"head_dim must be a multiple of {NUM_LANES} shared by q and the"
            f" cache, or {HEAD_DIM_PACKED_KV} on a cache packed along"
            f" head_dim; got q {head_dim}, cache {cache_head_dim}."
        )
    num_kv_heads = resolve_merged_kv_heads(
        cache_heads, kv_cache.dtype, nheads_k
    )
    return num_kv_heads, False


def check_paged_inputs(
    q: jax.Array,
    kv_cache: jax.Array,
    cu_seqlens_q: jax.Array,
    seqused_k: jax.Array,
    block_table: jax.Array,
    sinks: jax.Array | None,
    *,
    nheads_k: int | None,
    block_sizes: BlockSizes | None,
) -> int:
    """Check flash_attn_varlen_paged's operands, and a pinned block_sizes,
    before dispatch picks the build's tiles; returns the pool's kv head count.

    The arguments are flash_attn_varlen_paged's; block_sizes is the caller's
    pinned one, None when dispatch picks it.
    """
    num_q_heads, total_q, head_dim = q.shape
    if q.dtype != jnp.bfloat16:
        raise NotImplementedError(
            f"paged attention takes a bfloat16 q; got {q.dtype}."
        )
    if kv_cache.ndim != 4:
        raise ValueError(
            "kv_cache must be one merged (num_pages, page_size, cache_heads,"
            f" head_dim) cache; got {kv_cache.shape}."
        )
    _, page_size, *_ = kv_cache.shape
    num_kv_heads, _ = resolve_paged_kv_heads(head_dim, kv_cache, nheads_k)
    # Note (david): each page is its own DMA, so smaller pages would leave the
    # kv stream descriptor-bound.
    if page_size % PAGE_SIZE_MULTIPLE:
        raise ValueError(
            f"page_size must be a multiple of {PAGE_SIZE_MULTIPLE}; got"
            f" {page_size}."
        )
    if num_q_heads % num_kv_heads:
        raise ValueError(
            f"nheads={num_q_heads} must be a multiple of"
            f" nheads_k={num_kv_heads}."
        )
    if total_q == 0:
        raise ValueError("q needs at least one token row.")
    if sinks is not None and sinks.shape != (num_q_heads,):
        raise ValueError(
            f"sinks must be ({num_q_heads},), one per q head; got"
            f" {sinks.shape}."
        )

    cu_seqlens_q = jnp.asarray(cu_seqlens_q)
    seqused_k = jnp.asarray(seqused_k)
    block_table = jnp.asarray(block_table)
    num_cu_entries, *_ = cu_seqlens_q.shape
    batch = num_cu_entries - 1
    if seqused_k.shape != (batch,) or not jnp.issubdtype(
        seqused_k.dtype, jnp.integer
    ):
        raise ValueError(
            f"seqused_k must be a ({batch},) integer array; got"
            f" {seqused_k.shape} {seqused_k.dtype}."
        )
    is_block_table_valid = block_table.ndim == 2
    if is_block_table_valid:
        table_batch, max_pages_per_seq = block_table.shape
        is_block_table_valid = (
            table_batch == batch
            and max_pages_per_seq > 0
            and jnp.issubdtype(block_table.dtype, jnp.integer)
        )
    if not is_block_table_valid:
        raise ValueError(
            f"block_table must be a (batch={batch}, max_pages_per_seq >= 1)"
            f" integer array; got {block_table.shape} {block_table.dtype}."
        )

    if block_sizes is not None and block_sizes.block_kv % page_size:
        raise ValueError(
            f"block_kv={block_sizes.block_kv} must be whole pages of"
            f" page_size={page_size}."
        )
    if block_sizes is not None and (
        block_sizes.block_q % block_sizes.block_q_compute
        or block_sizes.block_q // block_sizes.block_q_compute
        < MIN_Q_TILES_PER_BLOCK
    ):
        raise ValueError(
            "the static-anchor softmax needs block_q to hold >= 2 whole q"
            f" compute tiles; got block_q={block_sizes.block_q},"
            f" block_q_compute={block_sizes.block_q_compute}."
        )
    return num_kv_heads


def paged_pallas_call(
    smem_operands: list[jax.Array],
    q: jax.Array,
    kv_cache: jax.Array,
    traits: FwdTraits,
    variant: Variant,
    *,
    layout: ScheduleTableLayout,
    interpret: bool,
    rotary: tuple[jax.Array, None] | None,
) -> jax.Array | tuple[jax.Array, jax.Array]:
    """Run the paged kernel over q, its rows padded to whole q blocks.

    smem_operands are the kernel's SMEM inputs (schedule table, flat block
    table, K and V descales, then the sink logits under has_sinks), and
    rotary the padded (q coefficients, None) pair traits' rotary fields
    describe. Returns o shaped like q, or (o, lse) with a (num_q_heads,
    q_seq_len) float32 natural-log lse.
    """
    num_q_heads, q_seq_len, _ = q.shape
    assert q.dtype == jnp.bfloat16, q.dtype
    assert (rotary is None) == (traits.rotary_dim == 0), traits.rotary_dim
    if rotary is not None:
        _, rotary_k_coeff = rotary
        assert rotary_k_coeff is None and not traits.rotary_k, traits
    # A paged build rotates Q only, so the check never reads the kv length and
    # q_seq_len stands in for it.
    rotary_dtype, rotary_operands = check_rotary_operands(
        rotary, traits, q.dtype, q_seq_len, q_seq_len
    )
    scratch_shapes = paged_scratch_shapes(
        traits.block_sizes,
        head_dim=traits.head_dim_qk,
        return_lse=variant.return_lse,
        rotary_dtype=rotary_dtype,
        gqa_fold=traits.gqa_fold,
        kv_dtype=kv_cache.dtype,
        uses_mxu_pipeline=traits.uses_mxu_pipeline,
    )
    # Note (david): the pool is pinned to HBM because memory space
    # assignment otherwise moves a pool that fits its VMEM budget there and
    # back around every call, the whole pool however few pages the call
    # reads (v6e, 16 MB e5m2 pool: 0.369 against 0.339 ms a chunk). The spec
    # stays pl.ANY: a layout copy XLA inserts before the call escapes the
    # constraint and can land in VMEM, where DMAs compiled for an HBM
    # operand halt the chip.
    kernel_inputs = [
        q,
        pltpu.with_memory_space_constraint(kv_cache, pltpu.HBM),
        *rotary_operands,
    ]
    smem_spec = pl.BlockSpec(memory_space=pltpu.SMEM)
    any_spec = pl.BlockSpec(memory_space=pl.ANY)
    in_specs = [smem_spec] * len(smem_operands) + [any_spec] * len(
        kernel_inputs
    )
    o_shape = jax.ShapeDtypeStruct(
        (num_q_heads, q_seq_len, traits.head_dim_v), q.dtype
    )
    # Note (david): per-seq LSE gives every head group an explicit minor axis of
    # whole 128-lane tiles, so the kernel DMAs complete tiles at offset zero
    # and groups never alias in the physical layout; only the first
    # group_heads lanes are returned.
    group_heads = traits.group_heads
    lse_shape = jax.ShapeDtypeStruct(
        (num_q_heads // group_heads, q_seq_len, NUM_LANES), jnp.float32
    )
    if variant.return_lse:
        out_specs = [any_spec, any_spec]
        out_shape = [o_shape, lse_shape]
    else:
        out_specs = any_spec
        out_shape = o_shape

    kernel_name = "flash_attn_varlen_paged_fwd"
    with jax.named_scope(kernel_name):
        outputs = pl.pallas_call(
            partial(
                flash_fwd_varlen_paged_kernel,
                traits=traits,
                variant=variant,
                layout=layout,
            ),
            in_specs=in_specs,
            out_specs=out_specs,
            out_shape=out_shape,
            scratch_shapes=scratch_shapes,
            name=kernel_name,
            compiler_params=pltpu.CompilerParams(
                vmem_limit_bytes=vmem_limit_bytes()
            ),
            interpret=pltpu.InterpretParams() if interpret else False,
        )(*smem_operands, *kernel_inputs)
    if not variant.return_lse:
        return outputs
    o, lse_kernel = outputs
    return o, lse_kernel[:, :, :group_heads].swapaxes(1, 2).reshape(
        num_q_heads, q_seq_len
    )


def flash_attn_varlen_paged(
    q: jax.Array,
    kv_cache: jax.Array,
    cu_seqlens_q: jax.Array,
    seqused_k: jax.Array,
    block_table: jax.Array,
    sinks: jax.Array | None = None,
    *,
    block_sizes: BlockSizes,
    variant: Variant,
    interpret: bool,
    rotary: tuple[jax.Array, None] | None = None,
    rotary_interleaved: bool = False,
    nheads_k: int | None = None,
    k_scale: float | jax.Array = 1.0,
    v_scale: float | jax.Array = 1.0,
) -> jax.Array | tuple[jax.Array, jax.Array]:
    """Packed head-major attention over a paged KV cache, read-only.

    q is (nheads, total_q, head_dim) bf16 packed by cu_seqlens_q, whose first
    entry is 0. kv_cache is the merged (num_pages, page_size,
    merged_cache_heads(nheads_k), head_dim) pool, bf16 or fp8, whose token rows
    interleave the kv heads' K and V rows (kv_layout's merged order); nheads_k
    defaults to half its head axis, and an fp8 pool, which pads an odd head
    count, needs it. With q at head_dim 64 kv_cache is the head_dim-packed
    (num_pages, page_size, rows, 128) cache, which needs nheads_k; q is
    padded to the row width and out keeps q's head_dim. An fp8 pool is
    widened to bf16 once per staged block;
    k_scale multiplies every score and v_scale the output, both scalars that
    may be traced (variant.has_kv_scales). seqused_k is each sequence's kv
    length with its new tokens, which the cache must already hold; a
    block_table entry past those tokens' pages is only read through a clamp
    into the pool, and the rows it names are discarded.
    variant's mask aligns to the end of each sequence's keys, with a right
    bound of 0 (causal) or none, and no causal_offset; a left bound also hides
    the keys more than that many positions before that diagonal. Rows past
    cu_seqlens_q[-1] are out = 0, lse = -inf. rotary is prepare_rotary's (q
    coefficients, None) pair. sinks (None or (nheads,) float) adds
    exp(sinks[h]) to head h's softmax denominator, sink logits on the scale of
    the softcapped scores (gpt-oss attention sinks).

    The caller runs check_paged_inputs on the operands first, then takes
    block_sizes from dispatch.resolve_paged_block_sizes.
    """
    variant.check_paged_window()
    window_left, window_right = variant.window
    if variant.causal_offset or variant.runtime_causal_offset:
        raise ValueError(
            "a paged forward aligns its mask to each sequence's own keys; a"
            " kernel-wide causal_offset would be applied on top of it."
        )
    if not variant.has_kv_scales:
        raise ValueError(
            "the paged kernel always reads K and V descales; build its Variant"
            " with has_kv_scales=True."
        )
    variant.check_sinks_operand(sinks)
    causal = window_right == 0
    num_q_heads, total_q, out_head_dim = q.shape
    _, page_size, _, head_dim = kv_cache.shape
    num_kv_heads, is_packed_cache = resolve_paged_kv_heads(
        out_head_dim, kv_cache, nheads_k
    )
    if is_packed_cache:
        if rotary is not None:
            raise NotImplementedError(
                "fused RoPE rotates every lane of the packed (K | V) row width"
                " q is padded to; rotate q before the call."
            )
        # Note (david): q's zero upper lanes score the packed row's K half
        # alone, and the output's upper lanes are P @ V.
        q = jnp.pad(q, ((0, 0), (0, 0), (0, head_dim - out_head_dim)))
    cu_seqlens_q = jnp.asarray(cu_seqlens_q)
    seqused_k = jnp.asarray(seqused_k)
    block_table = jnp.asarray(block_table)
    _, pages_per_seq, *_ = block_table.shape
    capacity = pages_per_seq * page_size
    gqa_fold = num_q_heads // num_kv_heads
    bq = block_sizes.block_q
    uses_mxu_pipeline = not interpret and paged_uses_mxu_pipeline(
        block_sizes=block_sizes,
        head_dim=head_dim,
    )
    if uses_mxu_pipeline and block_sizes != paged_mxu_block_sizes(
        block_sizes, gqa_fold
    ):
        raise ValueError(
            "an explicit MXU build runs dispatch.resolve_paged_block_sizes's"
            f" block sizes; got {block_sizes}."
        )
    paged = PagedKVInfo(
        num_kv_heads=num_kv_heads,
        page_size=page_size,
        pages_per_seq=pages_per_seq,
        is_bitcast_load=not interpret,
        is_head_dim_packed=is_packed_cache,
    )

    padded_total_q = round_up(total_q, bq)
    num_pad_q = padded_total_q - total_q
    padded_q = jnp.pad(q, ((0, 0), (0, num_pad_q), (0, 0)))
    if rotary is None:
        padded_rotary = None
    else:
        padded_rotary = (
            jnp.pad(rotary[0], ((0, 0), (0, num_pad_q), (0, 0))),
            None,
        )

    # Note (david): resolving the schedule once per call spares every q block
    # a search of the cu_seqlens and its window arithmetic.
    table, layout = paged_schedule_table(
        cu_seqlens_q,
        seqused_k,
        padded_total_q=padded_total_q,
        bq=bq,
        bkv=block_sizes.block_kv,
        bkv_compute=block_sizes.block_kv_compute,
        page_size=page_size,
        pages_per_seq=pages_per_seq,
        causal=causal,
        left=window_left,
        max_kept_rows=(
            pivot_kept_rows(variant.window) if uses_mxu_pipeline else None
        ),
        mxu_groups=(
            mxu_row_layout(gqa_fold * bq // FRAGMENT_ROWS)
            if uses_mxu_pipeline
            else None
        ),
    )
    traits = FwdTraits(
        block_sizes=block_sizes,
        num_q_heads=num_q_heads,
        num_kv_heads=num_kv_heads,
        head_dim_qk=head_dim,
        head_dim_v=head_dim,
        head_fold=PAGED_HEAD_FOLD,
        transposed_pv=False,
        token_major=None,
        is_per_seq=True,
        guard_threshold=overflow_guard_threshold(capacity),
        **rotary_fields(padded_rotary, rotary_interleaved),
        uses_mxu_pipeline=uses_mxu_pipeline,
        paged=paged,
        gqa_fold=gqa_fold,
    )
    smem_operands = [
        table,
        block_table.astype(jnp.int32).reshape(-1),
        jnp.stack([
            jnp.asarray(scale, jnp.float32).reshape(())
            for scale in (k_scale, v_scale)
        ]),
    ]
    if sinks is not None:
        smem_operands.append(sink_logits(sinks))
    outputs = paged_pallas_call(
        smem_operands,
        padded_q,
        kv_cache,
        traits,
        # Note (david): as in make_flash_attn_mha, Q carries softmax_scale /
        # softcap, so log2(e) rides in the tanh output scale.
        variant,
        layout=layout,
        interpret=interpret,
        rotary=padded_rotary,
    )
    if variant.return_lse:
        out, lse = outputs
        return out[:, :total_q, head_dim - out_head_dim :], lse[:, :total_q]
    else:
        return outputs[:, :total_q, head_dim - out_head_dim :]
