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

"""HBM/VMEM staging, rotary, and row output for the forward kernels."""

# Dimensions of the ref comments below.
#   D, Dv      head_dim_qk and head_dim_v
#   bq, bkv    q rows and kv keys of a block (traits.bq, traits.bkv)
#   folded_bq  row-state rows of a q block: group_heads * bq
#   frag_rows, bkv_compute
#              q rows and kv keys of a compute fragment (traits.frag_rows,
#              traits.bkv_compute)
#   *G         a head-group axis, present when group_heads > 1
#   L          lanes of a row-state row (NUM_LANES): every lane holds the
#              row's value
#   slots      the slots of a staging ring, per build (num_stages for Q and
#              out, NUM_KV_STAGES for contiguous K and V)
# A staged shape lists the head-dim-minor order; QKVLayout.SEQ_MINOR swaps
# its last two axes.

import dataclasses
from collections.abc import Callable, Sequence
from typing import NamedTuple

import jax
import jax.numpy as jnp
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from flywheel_tpu.core.tpu import BF16_TILE_ROWS, NUM_LANES, NUM_SUBLANES
from flywheel_tpu.softmax_attention.config import QKVLayout, hbm_bf16_tile_rows
from flywheel_tpu.softmax_attention.dma import advance, fold_row, hbm_window
from flywheel_tpu.softmax_attention.kv_layout import (
    kv_heads_per_word,
    kv_word_halves,
    kv_word_rows,
    load_staged_words,
    packed_heads_per_word,
    staged_words,
)
from flywheel_tpu.softmax_attention.rotary import rotate_tile
from flywheel_tpu.softmax_attention.schedule import FwdSchedule, ScheduleRow
from flywheel_tpu.softmax_attention.softmax import (
    fold_sink,
    output_scale,
    row_lse,
)
from flywheel_tpu.softmax_attention.traits import FwdTraits
from flywheel_tpu.softmax_attention.variant import Variant, VariantOperands

SEM_Q = 0
SEM_K = 1
SEM_V = 2
SEM_OUT = 3
SEM_LSE = 4
NUM_SEMS = 5
SEM_ROTARY_Q = NUM_SEMS
SEM_ROTARY_K = NUM_SEMS + 1
# Note (david): the kv stream prefetches two blocks ahead, so its ring holds
# the running block, the next one and the one in flight.
NUM_KV_STAGES = 3
# The tokens a rolled loop step of a staged block's rotation rotates.
ROTARY_STEP_TOKENS = NUM_LANES


class RowFinish(NamedTuple):
    """A q block row's output finish, deferred until its last PV has run.

    prev_out_tok is the previous output block's q_tok, out_count the row's
    output copy index and parity that of its final row state. is_live 0 marks
    no row.
    """

    is_live: jax.Array
    si: jax.Array
    q_tok: jax.Array
    base_head: jax.Array
    num_blend_rows: jax.Array
    prev_out_tok: jax.Array
    out_count: jax.Array
    parity: jax.Array


def carried_finish(finish: RowFinish) -> RowFinish:
    """finish as a loop carry returns it, its q_tok back on the output grid."""
    # Note (david): a loop carry drops q_token's pl.multiple_of, and the
    # output DMA window must start on the hbm_bf16_tile_rows() grid, where
    # q_token put it.
    return finish._replace(
        q_tok=pl.multiple_of(finish.q_tok, hbm_bf16_tile_rows())
    )


def fold_lane(
    traits: FwdTraits,
    stage_ref: jax.Ref,
    g: jax.Array | int,
    block: int,
    width: int | None,
    layout: QKVLayout,
) -> jax.Ref:
    """Pipeline head g's window of a per-slot staging ref.

    width is the head's lane width under a lane fold, else None, and layout
    the ref's token axis order.
    """
    return fold_row(stage_ref, g, block, traits.head_fold, layout, width)


@dataclasses.dataclass(frozen=True, eq=False)
class QRefs:
    """The Q stream: the HBM operand, its staging ring, and under rotary the
    Q coefficient operand and its staging ring (else None), plus the kernel's
    DMA semaphores."""

    hbm_ref: jax.Ref  # Q operand, full array, pl.ANY
    vmem_ref: jax.Ref  # [slots, *G, bq, D] q dtype
    rotary_hbm_ref: jax.Ref | None  # Q coefficients, full array, pl.ANY
    rotary_vmem_ref: jax.Ref | None  # [slots, rotary_groups, bq, rotary_dim]
    dma_sems: jax.Ref  # [NUM_SEMS + rotary streams, slots] DMA


@dataclasses.dataclass(frozen=True, eq=False)
class KVRefs:
    """The contiguous K and V streams: the HBM operands, their staging rings
    and, under a rotary K, the K coefficient operand and its staging ring
    (else None), plus the kernel's DMA semaphores."""

    k_hbm_ref: jax.Ref  # K operand, full array, pl.ANY
    v_hbm_ref: jax.Ref  # V operand, full array, pl.ANY
    k_vmem_ref: jax.Ref  # [slots, *G, bkv, D] k dtype
    v_vmem_ref: jax.Ref  # [slots, *G, bkv, Dv] v dtype
    rotary_hbm_ref: jax.Ref | None  # K coefficients, full array, pl.ANY
    rotary_vmem_ref: jax.Ref | None  # [slots, rotary_groups, bkv, rotary_dim]
    dma_sems: jax.Ref  # [NUM_SEMS + rotary streams, slots] DMA


def q_copy(
    traits: FwdTraits,
    q_refs: QRefs,
    head: jax.Array | int,
    tok: jax.Array | int,
    slot: jax.Array | int,
):
    """The DMA of the q block at (head, tok) into Q staging slot slot."""
    return pltpu.make_async_copy(
        hbm_window(
            q_refs.hbm_ref,
            head,
            tok,
            traits.bq,
            width=traits.width_qk,
            heads_per_row=traits.q_heads_per_row,
            layout=traits.qkv_layout,
            token_major=traits.token_major,
            fold=traits.group_heads,
        ),
        q_refs.vmem_ref.at[slot],
        q_refs.dma_sems.at[SEM_Q, slot],
    )


def rotary_copies(
    traits: FwdTraits,
    refs: QRefs | KVRefs,
    head: jax.Array | int,
    tok: jax.Array | int,
    slot: jax.Array | int,
    *,
    is_key: bool,
):
    """Stage Q or K coefficients alongside the corresponding input."""
    block = traits.bkv if is_key else traits.bq
    heads_per_batch = traits.rotary_k_heads if is_key else traits.rotary_q_heads
    sem_plane = SEM_ROTARY_K if is_key else SEM_ROTARY_Q
    for g in range(traits.rotary_groups):
        batch_idx = (
            0 if traits.rotary_batch == 1 else (head + g) // heads_per_batch
        )
        rows = pl.ds(tok, block)
        coeff_hbm_ref = (
            refs.rotary_hbm_ref.at[batch_idx, rows, :]
            if traits.is_head_dim_minor
            else refs.rotary_hbm_ref.at[batch_idx, :, rows]
        )
        yield pltpu.make_async_copy(
            coeff_hbm_ref,
            refs.rotary_vmem_ref.at[slot, g],
            refs.dma_sems.at[sem_plane, slot],
        )


def rotate_token_rows(
    traits: FwdTraits,
    head_ref: jax.Ref,
    coeff_ref: jax.Ref,
    num_tokens: int,
) -> None:
    """Rotate the num_tokens token rows of head_ref, an explicit MXU build's
    head-dim-minor block, in place by the rows of coeff_ref,
    ROTARY_STEP_TOKENS a rolled loop step."""

    # Note (david): an explicit MXU build's block, read as one value, takes
    # more vector registers than a core has, and the compiler spills it at
    # every site that rotates one.
    def _rotate(rows):
        head_ref[rows, :] = rotate_tile(
            head_ref[rows, :],
            coeff_ref[rows, :],
            interleaved=traits.rotary_interleaved,
            head_dim_minor=True,
        )

    def _rotate_step(step, carry):
        start = pl.multiple_of(step * ROTARY_STEP_TOKENS, ROTARY_STEP_TOKENS)
        _rotate(pl.ds(start, ROTARY_STEP_TOKENS))
        return carry

    num_steps, num_tail_tokens = divmod(num_tokens, ROTARY_STEP_TOKENS)
    lax.fori_loop(0, num_steps, _rotate_step, None)
    if num_tail_tokens:
        _rotate(pl.ds(num_steps * ROTARY_STEP_TOKENS, num_tail_tokens))


def rotate_staged(
    traits: FwdTraits,
    stage_vmem_ref: jax.Ref,
    coeff_vmem_ref: jax.Ref,
    slot: jax.Array | int,
    block: int,
) -> None:
    """Rotate every folded head of staging slot slot of stage_vmem_ref in
    place by the coefficients of coeff_vmem_ref."""
    lane_width_qk = traits.lane_width_qk
    for g in range(traits.head_fold):
        head_ref = fold_lane(
            traits,
            stage_vmem_ref.at[slot],
            g,
            block,
            lane_width_qk,
            traits.qkv_layout,
        )
        coeff_group = 0 if traits.rotary_groups == 1 else g
        if traits.uses_mxu_pipeline:
            rotate_token_rows(
                traits, head_ref, coeff_vmem_ref.at[slot, coeff_group], block
            )
            continue
        head_ref[...] = rotate_tile(
            head_ref[...],
            coeff_vmem_ref[slot, coeff_group],
            interleaved=traits.rotary_interleaved,
            head_dim_minor=traits.is_head_dim_minor,
        )


def rotate_gqa_folded_q(
    traits: FwdTraits, q_refs: QRefs, slot: jax.Array | int
) -> None:
    """Rotate the gqa_fold heads of Q staging slot slot in place."""

    # Note (david): the gqa-folded heads share the paged build's one Q
    # coefficient plane, and a rolled loop keeps one copy of the rotation.
    def _rotate_head(h, carry):
        head_ref = q_refs.vmem_ref.at[slot, h]
        head_ref[...] = rotate_tile(
            head_ref[...],
            q_refs.rotary_vmem_ref[slot, 0],
            interleaved=traits.rotary_interleaved,
            head_dim_minor=traits.is_head_dim_minor,
        )
        return carry

    lax.fori_loop(0, traits.gqa_fold, _rotate_head, None)


def start_q_row(
    traits: FwdTraits,
    q_refs: QRefs,
    head: jax.Array | int,
    tok: jax.Array | int,
    slot: jax.Array | int,
) -> None:
    """Start the Q (and Q coefficient) DMAs of the row at (head, tok)."""
    q_copy(traits, q_refs, head, tok, slot).start()
    if traits.rotary_dim:
        for dma in rotary_copies(traits, q_refs, head, tok, slot, is_key=False):
            dma.start()


def wait_rotated_q_row(
    traits: FwdTraits, q_refs: QRefs, slot: jax.Array | int
) -> None:
    """Wait for staging slot slot's Q row, then rotate it in place."""
    q_copy(traits, q_refs, 0, 0, slot).wait()
    if traits.rotary_dim:
        for dma in rotary_copies(traits, q_refs, 0, 0, slot, is_key=False):
            dma.wait()
        if traits.gqa_fold > 1:
            rotate_gqa_folded_q(traits, q_refs, slot)
        else:
            rotate_staged(
                traits, q_refs.vmem_ref, q_refs.rotary_vmem_ref, slot, traits.bq
            )


def wait_q_row(
    traits: FwdTraits,
    variant: Variant,
    operands: VariantOperands,
    q_refs: QRefs,
    slot: jax.Array | int,
) -> None:
    """Wait for staging slot slot's Q row, then rotate and scale it in
    place."""
    wait_rotated_q_row(traits, q_refs, slot)
    # Note (david): each staged Q tile is waited on exactly once per
    # row, so scaling it here replaces an HBM pre-scaled Q copy with the
    # same f32 multiply and cast, leaving the logits unchanged.
    q_scale = variant.q_scale if operands.q_scale is None else operands.q_scale
    if isinstance(q_scale, jax.Array) or q_scale != 1.0:
        q_ref = q_refs.vmem_ref.at[slot]
        q = q_ref[...]
        q_ref[...] = (q.astype(jnp.float32) * q_scale).astype(q.dtype)


def advance_dense_q_row(
    traits: FwdTraits,
    schedule: FwdSchedule,
    q_refs: QRefs,
    wait: Callable[[jax.Array], None],
    row: tuple[jax.Array, jax.Array],
    next_row: tuple[jax.Array, jax.Array],
    q_carry: tuple[jax.Array, jax.Array, jax.Array],
) -> tuple[tuple[jax.Array, jax.Array], tuple[jax.Array, jax.Array, jax.Array]]:
    """Wait for the Q of a dense grid's row, prefetching next_row's. A row is
    (head group, row), wait takes the staging slot (wait_q_row or
    wait_rotated_q_row) and q_carry is the Q ring's (loaded, inflight, slot).
    Returns the row's (base_head, q_tok) and the ring's new state."""
    (g, si), (next_g, next_si) = row, next_row
    group_heads, bq = traits.group_heads, traits.bq
    base_head = g * group_heads
    next_head = next_g * group_heads
    q_tok = (schedule.first_row + si) * bq
    next_q_tok = (schedule.first_row + next_si) * bq
    q_carry = advance(
        g * schedule.num_rows + si,
        next_g * schedule.num_rows + next_si,
        lambda slot: start_q_row(traits, q_refs, base_head, q_tok, slot),
        lambda slot: start_q_row(traits, q_refs, next_head, next_q_tok, slot),
        wait,
        *q_carry,
        traits.num_stages,
    )
    return (base_head, q_tok), q_carry


def kv_copies(
    traits: FwdTraits,
    kv_refs: KVRefs,
    kv_head: jax.Array | int,
    tok: jax.Array | int,
    slot: jax.Array | int,
) -> list:
    """The K and V DMAs of the kv block at (kv_head, tok) into staging slot
    slot."""
    return [
        pltpu.make_async_copy(
            hbm_window(
                kv_refs.k_hbm_ref,
                kv_head,
                tok,
                traits.bkv,
                width=traits.width_qk,
                heads_per_row=traits.kv_heads_per_row,
                layout=traits.qkv_layout,
                token_major=traits.token_major,
                fold=traits.head_fold,
            ),
            kv_refs.k_vmem_ref.at[slot],
            kv_refs.dma_sems.at[SEM_K, slot],
        ),
        pltpu.make_async_copy(
            hbm_window(
                kv_refs.v_hbm_ref,
                kv_head,
                tok,
                traits.bkv,
                width=traits.width_v,
                heads_per_row=traits.kv_heads_per_row,
                layout=traits.qkv_layout,
                token_major=traits.token_major,
                fold=traits.head_fold,
            ),
            kv_refs.v_vmem_ref.at[slot],
            kv_refs.dma_sems.at[SEM_V, slot],
        ),
    ]


def start_kv_block(
    traits: FwdTraits,
    kv_refs: KVRefs,
    kv_head: jax.Array,
    kv_tok: jax.Array,
    slot: jax.Array | int,
) -> None:
    """Start the K and V (and K coefficient) DMAs of the kv block at (kv_head,
    kv_tok) into staging slot slot."""
    for dma in kv_copies(traits, kv_refs, kv_head, kv_tok, slot):
        dma.start()
    if traits.rotary_dim and traits.rotary_k:
        for dma in rotary_copies(
            traits, kv_refs, kv_head, kv_tok, slot, is_key=True
        ):
            dma.start()


def wait_kv_block(
    traits: FwdTraits, kv_refs: KVRefs, slot: jax.Array | int
) -> None:
    """Wait for staging slot slot's K and V (and K coefficient) block."""
    for dma in kv_copies(traits, kv_refs, 0, 0, slot):
        dma.wait()
    if traits.rotary_dim and traits.rotary_k:
        for dma in rotary_copies(traits, kv_refs, 0, 0, slot, is_key=True):
            dma.wait()


def wait_rotated_kv_block(
    traits: FwdTraits, kv_refs: KVRefs, slot: jax.Array | int
) -> None:
    """Wait for staging slot slot's kv block, then rotate its K in place
    under rotary_k."""
    wait_kv_block(traits, kv_refs, slot)
    if traits.rotary_dim and traits.rotary_k:
        rotate_staged(
            traits,
            kv_refs.k_vmem_ref,
            kv_refs.rotary_vmem_ref,
            slot,
            traits.bkv,
        )


# Note (david): a paged group is the gqa_fold q heads of one kv head, which
# read its (K, V) rows; those of one page are the u32 word window of the
# interleaved cache's head axis that holds them, one DMA: a bf16 head's
# [2 * kv_head, 2 * kv_head + 2), an fp8 head pair's 4 rows [k, v, k', v'].
@dataclasses.dataclass(frozen=True, eq=False)
class PagedKVRefs:
    """The paged K and V stream: the merged interleaved cache, the ring
    staging one kv head's word rows of a block, the K and V planes a staged
    block unpacks into (None on an explicit MXU build), and the kernel's DMA
    semaphores. is_head_dim_packed reads a head_dim-packed cache, whose word
    holds packed_heads_per_word heads' (K | V) rows."""

    # [num_pages, page_size, cache_heads, D] cache dtype, full array, pl.ANY
    cache_hbm_ref: jax.Ref
    pair_vmem_ref: jax.Ref  # [slots, bkv, 1, kv_word_rows, D] cache dtype
    planes_vmem_ref: jax.Ref | None  # [2, bkv, D] bf16
    dma_sems: jax.Ref  # [NUM_SEMS + rotary streams, slots] DMA
    is_head_dim_packed: bool

    @property
    def word_rows(self) -> int:
        return kv_word_rows(self.pair_vmem_ref.dtype)

    @property
    def heads_per_word(self) -> int:
        if self.is_head_dim_packed:
            return packed_heads_per_word(self.pair_vmem_ref.dtype)
        return kv_heads_per_word(self.pair_vmem_ref.dtype)

    @property
    def num_cache_pages(self) -> int:
        num_pages, *_ = self.cache_hbm_ref.shape
        return num_pages


def paged_buffer_tile(
    kv_refs: PagedKVRefs,
    slot: jax.Array | int,
    token_start: int,
    num_tokens: jax.Array | int,
) -> jax.Array:
    """Rows [token_start, token_start + num_tokens) of staging slot slot."""
    return kv_refs.pair_vmem_ref.at[
        slot, pl.ds(token_start, num_tokens), 0, :, :
    ]


def paged_kv_source(
    kv_refs: PagedKVRefs,
    physical_page: jax.Array,
    num_tokens: jax.Array,
    kv_head: jax.Array,
    first_token: jax.Array | int = 0,
) -> jax.Array:
    """The word rows of kv_head in num_tokens tokens of a cache page from
    first_token on."""
    word_rows = kv_refs.word_rows
    head_row = pl.multiple_of(
        kv_head // kv_refs.heads_per_word * word_rows, word_rows
    )
    return kv_refs.cache_hbm_ref.at[
        physical_page,
        pl.ds(first_token, num_tokens),
        pl.ds(head_row, word_rows),
        :,
    ]


def _page_rows(
    traits: FwdTraits, kv_load_end: jax.Array, kv: jax.Array
) -> list[jax.Array]:
    """The rows each page DMA of kv block kv moves."""
    page_size = traits.paged.page_size
    bkv = traits.bkv
    # Note (david): every page DMA of a block is issued, so its wait needs
    # no branch. A page past the load extent moves one sublane tile of a
    # clamped page, whose rows the unpack zeroes.
    num_load_rows = jnp.clip(kv_load_end - kv * bkv, 0, bkv)
    return [
        pl.multiple_of(
            jnp.clip(
                num_load_rows - page * page_size,
                NUM_SUBLANES,
                page_size,
            ),
            NUM_SUBLANES,
        )
        for page in range(bkv // page_size)
    ]


def start_paged_kv_block(
    traits: FwdTraits,
    schedule: FwdSchedule,
    kv_refs: PagedKVRefs,
    desc: tuple[jax.Array, ...],
    slot: jax.Array | int,
) -> None:
    """Start the page DMAs of kv_head's word rows of kv block kv, whose pages
    the block table row at page_base names, into staging slot slot."""
    page_base, kv_head, kv_load_end, _, kv = desc
    page_size = traits.paged.page_size
    for page, num_rows in enumerate(_page_rows(traits, kv_load_end, kv)):
        physical_page = jnp.clip(
            schedule.kv_page(page_base, kv, page),
            0,
            kv_refs.num_cache_pages - 1,
        )
        pltpu.make_async_copy(
            paged_kv_source(kv_refs, physical_page, num_rows, kv_head),
            paged_buffer_tile(kv_refs, slot, page * page_size, num_rows),
            kv_refs.dma_sems.at[SEM_K, slot],
        ).start()


def wait_paged_kv_block(
    traits: FwdTraits,
    kv_refs: PagedKVRefs,
    desc: tuple[jax.Array, ...],
    slot: jax.Array | int,
) -> None:
    """Wait for the page DMAs of kv block kv into staging slot slot."""
    _, _, kv_load_end, _, kv = desc
    # Note (david): every page signals the one semaphore by its size,
    # and a DMA wait only needs a destination of the awaited size, so
    # one wait on a window as long as all the pages together covers the
    # block.
    num_rows = pl.multiple_of(
        sum(_page_rows(traits, kv_load_end, kv)), NUM_SUBLANES
    )
    staged_window = paged_buffer_tile(kv_refs, slot, 0, num_rows)
    pltpu.make_async_copy(
        staged_window, staged_window, kv_refs.dma_sems.at[SEM_K, slot]
    ).wait()


def unpack_paged_block(
    traits: FwdTraits,
    kv_refs: PagedKVRefs,
    desc: tuple[jax.Array, ...],
    kv_slot: jax.Array,
) -> None:
    """Unpack one staged cache block, zeroing unused V rows before PV."""
    _, kv_head, kv_load_end, kv_used_end, kv = desc
    bkv, bkv_compute = traits.bkv, traits.bkv_compute
    pair_vmem_ref, planes_vmem_ref = (
        kv_refs.pair_vmem_ref,
        kv_refs.planes_vmem_ref,
    )
    heads_per_word = kv_refs.heads_per_word
    valid_rows = jnp.clip(
        jnp.minimum(
            kv_used_end - kv * bkv,
            jnp.clip(kv_load_end - kv * bkv, 0, bkv),
        ),
        0,
        bkv,
    )
    # Note (david): a staged word holds the kv head's K and V rows,
    # split into planes once per compute tile, not once per q tile.
    # Staged rows from valid_rows on may hold NaN (cache slots past
    # seqused_k or stale VMEM), and a zero probability times a NaN
    # value is still NaN, so they unpack as zero values; the keys
    # are masked and skip the select, which keeps it off the path to
    # the first QK.
    for tile in range(traits.num_k_compute_tiles):
        tile_rows = pl.ds(tile * bkv_compute, bkv_compute)

        def _valid_only(rows, tile=tile):
            row_ids = tile * bkv_compute + lax.broadcasted_iota(
                jnp.int32, rows.shape, 0
            )
            return jnp.where(row_ids < valid_rows, rows, jnp.zeros_like(rows))

        if traits.paged.is_bitcast_load:
            words = load_staged_words(
                staged_words(pair_vmem_ref, kv_slot),
                tile * bkv_compute,
                bkv_compute,
                1,
            )
            k_rows, _ = kv_word_halves(
                words,
                kv_head,
                pair_vmem_ref.dtype,
                is_packed=kv_refs.is_head_dim_packed,
            )
            _, v_rows = kv_word_halves(
                _valid_only(words),
                kv_head,
                pair_vmem_ref.dtype,
                is_packed=kv_refs.is_head_dim_packed,
            )
        else:
            # Note (david): a head_dim-packed word's rows are two heads' (K |
            # V) rows, each read as both.
            k_rows, v_rows = (
                pair_vmem_ref[
                    kv_slot,
                    tile_rows,
                    0,
                    (
                        kv_head % heads_per_word
                        if kv_refs.is_head_dim_packed
                        else 2 * (kv_head % heads_per_word) + kv_part
                    ),
                    :,
                ]
                for kv_part in range(2)
            )
            v_rows = _valid_only(v_rows)
        # Note (david): an fp8 block is widened to bf16 once per
        # staged block rather than fed to the MXU as fp8, which
        # makes Mosaic rescale every f32 score and output tile for
        # e4m3fn's bias (v6e: 0.356 against 0.349 ms a 1024-token
        # chunk).
        for kv_part, plane_rows in enumerate((k_rows, v_rows)):
            planes_vmem_ref[kv_part, tile_rows, :] = plane_rows.astype(
                planes_vmem_ref.dtype
            )


@dataclasses.dataclass(frozen=True, eq=False)
class RowStateRefs:
    """The softmax and output state of the q block row running.

    row_max_vmem_ref holds each row's anchor and row_sum_vmem_ref its parity
    pair of sums; o_vmem_ref is the f32 output accumulator's NUM_O_SLOTS
    slots, the parity pair plus TRASH_PARITY. A pipeline head g owns rows
    [g * group_bq, (g + 1) * group_bq). parity_smem_ref is the new parity of
    the block running (None on an explicit MXU row, which keeps one parity),
    and guard_smem_ref the overflow flags of its pipeline heads. The shapes
    below are a dot_general build's; an explicit MXU build hands in one row
    state of its own scratch (mxu.row_state.row_finish_state).
    """

    row_max_vmem_ref: jax.Ref  # [folded_bq, L] f32
    row_sum_vmem_ref: jax.Ref  # [2, folded_bq, L] f32
    o_vmem_ref: jax.Ref  # [NUM_O_SLOTS, folded_bq, Dv] f32, traits.o_layout
    parity_smem_ref: jax.Ref | None  # [1] i32
    guard_smem_ref: jax.Ref  # [head_fold] i32
    # Only the dot_general path hands the last PV to the next block in VMEM.
    pending_probs_vmem_ref: jax.Ref | None = None
    pending_v_vmem_ref: jax.Ref | None = None
    pending_fields_smem_ref: jax.Ref | None = None


def stage_bounds(
    traits: FwdTraits,
    schedule: FwdSchedule,
    bounds_vmem_ref: jax.Ref,
    ctx: ScheduleRow,
    kv: jax.Array,
    kv_tok: jax.Array,
) -> None:
    """Per-seq: write the bounds rows of kv block kv, whose first token is
    kv_tok, into bounds_vmem_ref, one slot per kv compute tile."""
    bkv, bkv_compute = traits.bkv, traits.bkv_compute
    # Note (david): synthesize the bounds rows once for the whole (1,
    # bkv) kv window; evaluated per fragment they spilled vector
    # registers the MXU then waited on (+13.4% on a 2048/256 prefill).
    k_ids = kv_tok + lax.broadcasted_iota(jnp.int32, (1, bkv), 1)
    q_lower, q_span = schedule.q_bounds(ctx, kv, k_ids)
    for tile in range(traits.num_k_compute_tiles):
        tile_lanes = slice(tile * bkv_compute, (tile + 1) * bkv_compute)
        bounds_vmem_ref[tile, 0:1, :] = q_lower[:, tile_lanes]
        if schedule.has_q_span:
            bounds_vmem_ref[tile, 1:2, :] = q_span[:, tile_lanes]


@dataclasses.dataclass(frozen=True, eq=False)
class OutRefs:
    """The output streams: the o operand and its staging ring, the lse
    operand and its stage when the variant returns lse (else None), and the
    kernel's DMA semaphores."""

    o_hbm_ref: jax.Ref  # o operand, full array, pl.ANY
    o_stage_vmem_ref: jax.Ref  # [slots, *G, bq, Dv] q dtype, traits.o_layout
    lse_hbm_ref: jax.Ref | None  # lse operand, f32, full array, pl.ANY
    lse_stage_vmem_ref: jax.Ref | None  # lse stage, f32, shaped per build
    dma_sems: jax.Ref  # [NUM_SEMS + rotary streams, slots] DMA


def split_fwd_refs(
    traits: FwdTraits,
    return_lse: bool,
    q_hbm: jax.Ref,
    k_hbm: jax.Ref,
    v_hbm: jax.Ref | None,
    refs: Sequence[jax.Ref],
) -> tuple[QRefs, KVRefs | PagedKVRefs, OutRefs, jax.Ref | None, tuple]:
    """Unpack the pallas_call operands and stages, then the row scratch.

    Dense and dot_general rows share an eight-ref state. Explicit packed
    MXU rows keep layout-specific checkpoint and replay buffers instead.
    """
    assert traits.is_paged == (v_hbm is None)
    refs = list(refs)
    rotate_q = traits.rotary_dim > 0
    rotate_k = rotate_q and traits.rotary_k
    q_coeff = refs.pop(0) if rotate_q else None
    k_coeff = refs.pop(0) if rotate_k else None
    out = refs.pop(0)
    lse = refs.pop(0) if return_lse else None

    q_stage, k_stage, *refs = refs
    if traits.is_paged:
        assert not rotate_k
        # K and V share one cache. Only dot_general unpacks the pair.
        planes = None if traits.uses_mxu_pipeline else refs.pop(0)
    else:
        v_stage = refs.pop(0)
    bounds = (
        refs.pop(0)
        if traits.is_per_seq and not traits.uses_mxu_pipeline
        else None
    )
    q_rotary = refs.pop(0) if rotate_q else None
    k_rotary = refs.pop(0) if rotate_k else None
    out_stage = refs.pop(0)
    lse_stage = refs.pop() if return_lse else None

    if traits.is_per_seq and traits.uses_mxu_pipeline:
        # Contiguous MXU replays have a second DMA semaphore after the main one.
        dma = refs.pop(-1 if traits.is_paged else -2)
        scratch = tuple(refs)
    else:
        (
            row_max,
            row_sum,
            acc,
            probs,
            value,
            guard,
            parity,
            fields,
            dma,
            *extra,
        ) = refs
        state = RowStateRefs(
            row_max_vmem_ref=row_max,
            row_sum_vmem_ref=row_sum,
            o_vmem_ref=acc,
            guard_smem_ref=guard,
            parity_smem_ref=parity,
            pending_probs_vmem_ref=probs,
            pending_v_vmem_ref=value,
            pending_fields_smem_ref=fields,
        )
        scratch = (state, *extra)

    q_refs = QRefs(q_hbm, q_stage, q_coeff, q_rotary, dma)
    if traits.is_paged:
        kv_refs = PagedKVRefs(
            k_hbm, k_stage, planes, dma, traits.paged.is_head_dim_packed
        )
    else:
        kv_refs = KVRefs(k_hbm, v_hbm, k_stage, v_stage, k_coeff, k_rotary, dma)
    out_refs = OutRefs(out, out_stage, lse, lse_stage, dma)
    return q_refs, kv_refs, out_refs, bounds, scratch


def o_copy(
    traits: FwdTraits,
    out_refs: OutRefs,
    head: jax.Array | int,
    tok: jax.Array | int,
    slot: jax.Array | int,
):
    """The DMA of output staging slot slot to the o block at (head, tok)."""
    return pltpu.make_async_copy(
        out_refs.o_stage_vmem_ref.at[slot],
        hbm_window(
            out_refs.o_hbm_ref,
            head,
            tok,
            traits.bq,
            width=traits.width_v,
            heads_per_row=traits.q_heads_per_row,
            layout=traits.o_layout,
            token_major=traits.token_major,
            fold=traits.group_heads,
        ),
        out_refs.dma_sems.at[SEM_OUT, slot],
    )


def blend_stage_rows(
    traits: FwdTraits, stage_ref: jax.Ref, finish: RowFinish
) -> None:
    """Per-seq: copy the rows of the row's stage slot that the previous
    output block owns from that block's slot."""
    num_stages = traits.num_stages
    *_, num_stage_rows, _ = stage_ref.shape
    # Note (david): a per-seq window sits on the hbm_bf16_tile_rows() grid
    # and may reach below blend_start into rows the previous output block
    # computed correctly. That stage is still resident (num_stages >= 2 and
    # only its outbound DMA reads it), so the rows are copied over from it.
    # The bf16 stage is accessed in whole 16-row tiles, but the two windows
    # can be only 8-aligned apart, so each own tile reads the two source
    # tiles it straddles and picks their 8-row halves in f32, where 8 rows
    # are one whole (8, 128) tile.
    out_slot = lax.rem(finish.out_count, num_stages)
    num_blend_rows = finish.num_blend_rows

    # Note (david): rows below a head group's first block belong to no
    # sequence, and the previous output block is the last group's, so the
    # first block never blends.
    @pl.when(jnp.logical_and(num_blend_rows > 0, finish.si > 0))
    def _blend_head_rows():
        prev_slot = lax.rem(finish.out_count + num_stages - 1, num_stages)
        src_row_offset = finish.q_tok - finish.prev_out_tok
        src_offset_in_tile = src_row_offset & (BF16_TILE_ROWS - 1)
        half_rows = BF16_TILE_ROWS // 2

        def _tile_index(slot, row_start):
            return (
                (slot,)
                + (slice(None),) * (len(stage_ref.shape) - 3)
                + (
                    pl.ds(
                        pl.multiple_of(row_start, BF16_TILE_ROWS),
                        BF16_TILE_ROWS,
                    ),
                    slice(None),
                )
            )

        def _blend_tile(tile, carry):
            own_index = _tile_index(out_slot, tile * BF16_TILE_ROWS)
            own_rows = stage_ref[own_index].astype(jnp.float32)
            src_lower_start = (
                src_row_offset - src_offset_in_tile + tile * BF16_TILE_ROWS
            )
            # Note (david): the upper source tile is used only when
            # src_offset_in_tile is 8 and this tile's upper half blends, and
            # then it lies inside the source stage; the clamp keeps the
            # unused read in bounds otherwise.
            src_upper_start = jnp.minimum(
                src_lower_start + BF16_TILE_ROWS,
                num_stage_rows - BF16_TILE_ROWS,
            )
            src_lower = stage_ref[
                _tile_index(prev_slot, src_lower_start)
            ].astype(jnp.float32)
            src_upper = stage_ref[
                _tile_index(prev_slot, src_upper_start)
            ].astype(jnp.float32)
            half_ids = lax.broadcasted_iota(
                jnp.int32,
                src_lower[..., :half_rows, :].shape,
                src_lower.ndim - 2,
            )
            is_src_on_tile = half_ids + src_offset_in_tile < half_rows
            prev_rows = jnp.concatenate(
                [
                    jnp.where(
                        is_src_on_tile,
                        src_lower[..., :half_rows, :],
                        src_lower[..., half_rows:, :],
                    ),
                    jnp.where(
                        is_src_on_tile,
                        src_lower[..., half_rows:, :],
                        src_upper[..., :half_rows, :],
                    ),
                ],
                axis=-2,
            )
            row_ids = tile * BF16_TILE_ROWS + lax.broadcasted_iota(
                jnp.int32, own_rows.shape, own_rows.ndim - 2
            )
            stage_ref[own_index] = jnp.where(
                row_ids < num_blend_rows, prev_rows, own_rows
            ).astype(stage_ref.dtype)
            return carry

        lax.fori_loop(
            0,
            (num_blend_rows + BF16_TILE_ROWS - 1) // BF16_TILE_ROWS,
            _blend_tile,
            None,
        )


def fill_packed_padding(
    traits: FwdTraits,
    packed_q_end: jax.Array,
    stage_ref: jax.Ref,
    finish: RowFinish,
    fill_value: float,
) -> None:
    """Per-seq: write fill_value into the rows of the row's stage slot at or
    past packed_q_end, cu_seqlens_q[-1]."""
    num_stages = traits.num_stages

    # Note (david): rows at or past cu_seqlens_q[-1] belong to no sequence
    # and read out = 0 (lse = -inf). A window reaching them fills them in
    # its stage, which covers the partial tile at the packed end; the fill
    # after the loop covers the whole tiles past it.
    @pl.when(finish.q_tok + traits.bq > packed_q_end)
    def _fill_rows():
        stage_slot = stage_ref.at[lax.rem(finish.out_count, num_stages)]
        staged = stage_slot[...]
        rows = finish.q_tok + lax.broadcasted_iota(
            jnp.int32, staged.shape, staged.ndim - 2
        )
        stage_slot[...] = jnp.where(
            rows < packed_q_end,
            staged,
            jnp.asarray(fill_value, staged.dtype),
        )


def finish_row_out(
    traits: FwdTraits,
    operands: VariantOperands,
    state: RowStateRefs,
    out_refs: OutRefs,
    finish: RowFinish,
    packed_q_end: jax.Array | None,
) -> None:
    """Normalize the row's output into its output stage slot and start its
    write; its last PV has run, and its final o and row_sum sit at
    finish.parity. packed_q_end is a per-seq build's cu_seqlens_q[-1], None
    on a dense one."""
    out_slot = row_out_slot(traits, finish)
    wait_row_out_slot(traits, out_refs, finish, out_slot)
    stage_row_out(traits, operands, state, out_refs, finish, out_slot)
    copy_row_out(traits, out_refs, finish, out_slot, packed_q_end)


def row_out_slot(traits: FwdTraits, finish: RowFinish) -> jax.Array:
    """The output stage slot of the row of finish."""
    return lax.rem(finish.out_count, traits.num_stages)


def wait_row_out_slot(
    traits: FwdTraits,
    out_refs: OutRefs,
    finish: RowFinish,
    out_slot: jax.Array,
) -> None:
    """Wait out the previous write of the row's output stage slot out_slot
    (row_out_slot)."""

    # Note (david): the output stage is one ring shared by the whole fold
    # group, so wait out the slot's previous DMA before any head writes into
    # it.
    @pl.when(finish.out_count >= traits.num_stages)
    def _wait_prev_out():
        o_copy(traits, out_refs, 0, 0, out_slot).wait()


def stage_row_out(
    traits: FwdTraits,
    operands: VariantOperands,
    state: RowStateRefs,
    out_refs: OutRefs,
    finish: RowFinish,
    out_slot: jax.Array,
) -> None:
    """Normalize the row's output into its output stage slot out_slot, whose
    previous write has landed (wait_row_out_slot)."""
    group_bq, frag_rows = traits.group_bq, traits.frag_rows
    bq_compute, gqa_fold = traits.bq_compute, traits.gqa_fold
    transposed_pv = traits.transposed_pv
    lane_width_v = traits.lane_width_v
    o_vmem_ref, o_stage_vmem_ref = state.o_vmem_ref, out_refs.o_stage_vmem_ref
    *_, o_width = o_vmem_ref.shape

    def _finalize_head(g):
        head_rows = pl.ds(g * group_bq, group_bq)
        row_sum_ref = state.row_sum_vmem_ref.at[finish.parity, head_rows]
        # Note (david): the output stage keeps an explicit fold axis
        # (leading on head-major, lanes on token-major) while the
        # accumulator stays flat-row addressed, so only the stage goes
        # through fold_lane. A gqa fold writes all of its heads at once.
        o_ref = (
            o_vmem_ref.at[finish.parity, :, head_rows]
            if transposed_pv
            else o_vmem_ref.at[finish.parity, head_rows]
        )
        if gqa_fold > 1:
            head_o_stage_vmem_ref = o_stage_vmem_ref.at[out_slot]
        else:
            head_o_stage_vmem_ref = fold_lane(
                traits,
                o_stage_vmem_ref.at[out_slot],
                g,
                traits.bq,
                lane_width_v,
                traits.o_layout,
            )

        def _finalize_fragment(q_compute_index, carry):
            slice_q = pl.ds(q_compute_index * frag_rows, frag_rows)
            row_sum = row_sum_ref[slice_q, :]
            if transposed_pv:
                tile_index = (slice(None), slice_q)
                inverse_row_sum = output_scale(
                    row_sum[:, 0:1], operands.v_scale
                ).T
            else:
                tile_index = (slice_q, slice(None))
                inverse_row_sum = jnp.tile(
                    output_scale(row_sum, operands.v_scale),
                    (1, traits.head_dim_v_repeats),
                )[..., :o_width]
            o_normalized = (o_ref[tile_index] * inverse_row_sum).astype(
                o_stage_vmem_ref.dtype
            )
            if gqa_fold > 1:
                *_, normalized_width = o_normalized.shape
                head_o_stage_vmem_ref[
                    :, pl.ds(q_compute_index * bq_compute, bq_compute), :
                ] = o_normalized.reshape(gqa_fold, bq_compute, normalized_width)
            else:
                head_o_stage_vmem_ref[tile_index] = o_normalized
            return carry

        lax.fori_loop(
            0,
            traits.num_q_compute_tiles,
            _finalize_fragment,
            None,
            unroll=True,
        )

    for g in range(traits.head_fold):
        _finalize_head(g)


def copy_row_out(
    traits: FwdTraits,
    out_refs: OutRefs,
    finish: RowFinish,
    out_slot: jax.Array,
    packed_q_end: jax.Array | None,
    fill_padding: Callable[..., None] = fill_packed_padding,
) -> None:
    """Start the write of the row's output staged in slot out_slot;
    packed_q_end as in finish_row_out. fill_padding takes
    fill_packed_padding's arguments."""
    o_stage_vmem_ref = out_refs.o_stage_vmem_ref
    if traits.is_per_seq:
        blend_stage_rows(traits, o_stage_vmem_ref, finish)
        fill_padding(traits, packed_q_end, o_stage_vmem_ref, finish, 0.0)
    # Note (david): the output copy starts only after the boundary blend has
    # repaired the rows shared with the previous block.
    o_copy(traits, out_refs, finish.base_head, finish.q_tok, out_slot).start()


def head_sinks(
    traits: FwdTraits,
    sinks_ref: jax.Ref,
    heads_outer_batch: int | None,
    base_head: jax.Array,
) -> list[jax.Array]:
    """The sink of each pipeline head of the group at base_head."""
    gqa_fold = traits.gqa_fold

    # Note (deepolar): the sinks hold one logit per sequence head: flat q
    # head f reads sinks[f % nheads], or sinks[f // B] heads-outer. Pipeline
    # head g is flat q head base_head + g * gqa_fold, and the rows of a q
    # tile run (folded head, token), so the tile below, built once per head,
    # gives each folded head's rows its own sink.
    def sink_of(flat_head):
        if heads_outer_batch is None:
            (num_sinks,) = sinks_ref.shape
            return sinks_ref[lax.rem(flat_head, num_sinks)]
        return sinks_ref[flat_head // heads_outer_batch]

    def head_sink(g):
        first_head = base_head + g * gqa_fold
        if gqa_fold == 1:
            return sink_of(first_head)
        return jnp.concatenate([
            jnp.full(
                (traits.bq_compute, NUM_LANES),
                sink_of(first_head + h),
                jnp.float32,
            )
            for h in range(gqa_fold)
        ])

    return [head_sink(g) for g in range(traits.head_fold)]


def fold_out_sinks(
    traits: FwdTraits,
    state: RowStateRefs,
    finish: RowFinish,
    sinks: list[jax.Array],
) -> None:
    """Fold the sinks into the row's final row_sum at finish.parity, which
    finish_row_out divides by; finish_row_lse reads it sink-free first."""
    group_bq, frag_rows = traits.group_bq, traits.frag_rows
    # Note (david): the row state stays sink-free while the row runs, as FA4
    # folds into its register row state only at the end. A deferred output
    # finish runs after the next row's first block has re-anchored
    # row_max_vmem_ref, so the fold that needs this row's row_max runs at its
    # row end. The slot takes 1 / out_scale: an overflowed sink term gives
    # inf, the output's limit 0, and so does a row with no key.
    for g in range(traits.head_fold):
        head_rows = pl.ds(g * group_bq, group_bq)
        row_sum_ref = state.row_sum_vmem_ref.at[finish.parity, head_rows]
        for q_compute_index in range(traits.num_q_compute_tiles):
            tile_rows = pl.ds(q_compute_index * frag_rows, frag_rows)
            _, _, out_scale = fold_sink(
                state.row_max_vmem_ref.at[head_rows][tile_rows, :],
                row_sum_ref[tile_rows, :],
                sinks[g],
            )
            row_sum_ref[tile_rows, :] = 1.0 / out_scale


def finish_row_lse(
    traits: FwdTraits,
    state: RowStateRefs,
    out_refs: OutRefs,
    group: jax.Array,
    finish: RowFinish,
    sinks: list[jax.Array] | None,
    packed_q_end: jax.Array | None,
) -> None:
    """Stage and write the lse of head group group's row; its last softmax
    has run, and its final row_sum sits at finish.parity. sinks is
    head_sinks's list, or None; packed_q_end as in finish_row_out."""
    out_slot = row_out_slot(traits, finish)
    stage_row_lse(traits, state, out_refs, finish, out_slot, sinks)
    copy_row_lse(traits, out_refs, group, finish, out_slot, packed_q_end)


def finish_row_lse_and_sinks(
    traits: FwdTraits,
    variant: Variant,
    operands: VariantOperands,
    schedule: FwdSchedule,
    state: RowStateRefs,
    out_refs: OutRefs,
    group: jax.Array,
    finish: RowFinish,
) -> None:
    """The lse of head group group's row (finish_row_lse), then its sinks
    folded into its final row_sum (fold_out_sinks)."""
    sinks = (
        head_sinks(
            traits,
            operands.sinks_smem_ref,
            schedule.heads_outer_batch,
            finish.base_head,
        )
        if variant.has_sinks
        else None
    )
    if variant.return_lse:
        finish_row_lse(
            traits,
            state,
            out_refs,
            group,
            finish,
            sinks,
            schedule.packed_q_end,
        )
    if sinks is not None:
        fold_out_sinks(traits, state, finish, sinks)


def select_head_lanes(tile_lse: jax.Array, lane_ids: jax.Array) -> jax.Array:
    """The (rows, NUM_LANES) tile whose lane h holds folded head h's rows of
    tile_lse, a (gqa_fold, rows, NUM_LANES) tile; lane_ids is each element's
    lane."""
    num_heads, *_ = tile_lse.shape
    head_lanes = tile_lse[0]
    for h in range(1, num_heads):
        head_lanes = jnp.where(lane_ids == h, tile_lse[h], head_lanes)
    return head_lanes


def stage_row_lse(
    traits: FwdTraits,
    state: RowStateRefs,
    out_refs: OutRefs,
    finish: RowFinish,
    out_slot: jax.Array,
    sinks: list[jax.Array] | None,
) -> None:
    """Stage the lse of the row in slot out_slot (row_out_slot); the other
    arguments are finish_row_lse's."""
    bq_compute = traits.bq_compute
    head_fold, gqa_fold = traits.head_fold, traits.gqa_fold
    group_bq, frag_rows = traits.group_bq, traits.frag_rows
    is_per_seq = traits.is_per_seq
    row_max_vmem_ref = state.row_max_vmem_ref
    lse_stage_vmem_ref = out_refs.lse_stage_vmem_ref
    for g in range(head_fold):
        head_rows = pl.ds(g * group_bq, group_bq)
        row_sum_ref = state.row_sum_vmem_ref.at[finish.parity, head_rows]
        sink = None if sinks is None else sinks[g]
        if gqa_fold > 1:
            # Note (david): every lane of a row state holds the row's value,
            # and the rows of a q tile run (folded head, token), so each
            # head's token rows reach its own lse lane through one lane
            # select per head.
            lane_ids = lax.broadcasted_iota(
                jnp.int32, (bq_compute, NUM_LANES), 1
            )
            for q_compute_index in range(traits.num_q_compute_tiles):
                tile_rows = pl.ds(q_compute_index * frag_rows, frag_rows)
                row_max = row_max_vmem_ref[tile_rows, :]
                row_sum = row_sum_ref[tile_rows, :]
                tile_lse = row_lse(row_max, row_sum, sink).reshape(
                    gqa_fold, bq_compute, NUM_LANES
                )
                lse_stage_vmem_ref[
                    out_slot,
                    pl.ds(q_compute_index * bq_compute, bq_compute),
                    :,
                ] = select_head_lanes(tile_lse, lane_ids)
        else:
            row_max = row_max_vmem_ref.at[head_rows][:, 0:1]
            row_sum = row_sum_ref[:, 0:1]
            lse_row = row_lse(row_max, row_sum, sink)
            if is_per_seq:
                lse_stage_vmem_ref[out_slot, :, g] = lse_row[:, 0]
            else:
                lse_stage_vmem_ref[g, :] = lse_row[:, 0]


def copy_row_lse(
    traits: FwdTraits,
    out_refs: OutRefs,
    group: jax.Array,
    finish: RowFinish,
    out_slot: jax.Array,
    packed_q_end: jax.Array | None,
    fill_padding: Callable[..., None] = fill_packed_padding,
) -> None:
    """Write the row's lse staged in slot out_slot; the other arguments are
    finish_row_lse's, and fill_padding copy_row_out's."""
    bq, head_fold = traits.bq, traits.head_fold
    lse_hbm_ref, lse_stage_vmem_ref = (
        out_refs.lse_hbm_ref,
        out_refs.lse_stage_vmem_ref,
    )
    if traits.is_per_seq:
        blend_stage_rows(traits, lse_stage_vmem_ref, finish)
        fill_padding(traits, packed_q_end, lse_stage_vmem_ref, finish, -jnp.inf)
        # Note (david): the head group is a leading untiled axis and its
        # 128-lane minor axis is copied whole, avoiding the rejected dynamic
        # minor-axis slice at the head offset.
        lse_copies = [(
            lse_stage_vmem_ref.at[out_slot],
            lse_hbm_ref.at[group, pl.ds(finish.q_tok, bq), :],
        )]
    elif head_fold % NUM_SUBLANES == 0:
        # Note (david): HBM's leading f32 tile is 8 rows, so an 8-aligned
        # fold is one group-wide copy; a smaller fold copies row by row,
        # since later groups start at h = 2 or 4 and would break tile
        # alignment.
        lse_copies = [(
            lse_stage_vmem_ref,
            lse_hbm_ref.at[
                pl.ds(finish.base_head, head_fold), pl.ds(finish.q_tok, bq)
            ],
        )]
    else:
        lse_copies = [
            (
                lse_stage_vmem_ref.at[pl.ds(local_head, 1), :],
                lse_hbm_ref.at[
                    pl.ds(finish.base_head + local_head, 1),
                    pl.ds(finish.q_tok, bq),
                ],
            )
            for local_head in range(head_fold)
        ]
    for lse_src, lse_dst in lse_copies:
        lse_copy = pltpu.make_async_copy(
            lse_src, lse_dst, out_refs.dma_sems.at[SEM_LSE, 0]
        )
        lse_copy.start()
        lse_copy.wait()


def fill_packed_tail(
    traits: FwdTraits,
    variant: Variant,
    out_refs: OutRefs,
    packed_q_end: jax.Array,
    num_head_groups: int,
) -> None:
    """Per-seq: once every output DMA has landed, write out = 0 (lse = -inf)
    into the packed padding rows past packed_q_end's HBM tile, for every
    head group."""
    bq = traits.bq
    token_major, group_heads = traits.token_major, traits.group_heads
    o_hbm_ref, o_stage_vmem_ref = out_refs.o_hbm_ref, out_refs.o_stage_vmem_ref
    lse_hbm_ref, lse_stage_vmem_ref = (
        out_refs.lse_hbm_ref,
        out_refs.lse_stage_vmem_ref,
    )
    return_lse = variant.return_lse
    # Note (david): packed padding rows own no q block, so once every output
    # DMA has landed they are written from a cleared stage. The last block
    # already zeroed its window's padding rows, so the fill starts at the
    # next HBM tile; with no block at all, cu_seqlens_q is all 0 and so is
    # that tile.
    *_, padded_total_q, _ = o_hbm_ref.shape
    tile_rows = hbm_bf16_tile_rows()
    fill_start = (packed_q_end + tile_rows - 1) // tile_rows * tile_rows
    num_fills = pl.cdiv(jnp.maximum(padded_total_q - fill_start, 0), bq)

    @pl.when(num_fills > 0)
    def _clear_fill_stage():
        o_stage_vmem_ref[0] = jnp.zeros(
            o_stage_vmem_ref.shape[1:], o_stage_vmem_ref.dtype
        )
        if return_lse:
            lse_stage_vmem_ref[0] = jnp.full(
                lse_stage_vmem_ref.shape[1:], -jnp.inf, jnp.float32
            )

    def _fill_rows(fill_index, carry):
        row_start = pl.multiple_of(fill_start + fill_index * bq, tile_rows)
        num_fill_rows = pl.multiple_of(
            jnp.minimum(padded_total_q - row_start, bq), tile_rows
        )
        fill_rows = pl.ds(0, num_fill_rows)
        # Note (david): only a head-major fold stages a leading fold axis; a
        # token-major fold rides the lanes.
        if token_major is None and group_heads > 1:
            o_fill_vmem_ref = o_stage_vmem_ref.at[0, :, fill_rows, :]
        else:
            o_fill_vmem_ref = o_stage_vmem_ref.at[0, fill_rows, :]
        for group in range(num_head_groups):
            o_fill_copy = (
                o_fill_vmem_ref,
                hbm_window(
                    o_hbm_ref,
                    group * group_heads,
                    row_start,
                    num_fill_rows,
                    width=traits.width_v,
                    heads_per_row=traits.q_heads_per_row,
                    layout=traits.o_layout,
                    token_major=token_major,
                    fold=group_heads,
                ),
                SEM_OUT,
            )
            if return_lse:
                fill_copies = [
                    o_fill_copy,
                    (
                        lse_stage_vmem_ref.at[0, fill_rows, :],
                        lse_hbm_ref.at[
                            group, pl.ds(row_start, num_fill_rows), :
                        ],
                        SEM_LSE,
                    ),
                ]
            else:
                fill_copies = [o_fill_copy]
            for fill_src, fill_dst, sem_index in fill_copies:
                fill_copy = pltpu.make_async_copy(
                    fill_src, fill_dst, out_refs.dma_sems.at[sem_index, 0]
                )
                fill_copy.start()
                fill_copy.wait()
        return carry

    lax.fori_loop(0, num_fills, _fill_rows, None)
