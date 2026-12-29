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

"""Flash Attention on a staged KV block, shared by dense, varlen and paged."""

import jax
import jax.numpy as jnp
from jax import lax
from jax.experimental import pallas as pl

from flywheel_tpu.core.tpu import NUM_LANES
from flywheel_tpu.softmax_attention.config import (
    DEFAULT_MASK_VALUE,
    NN_DIM_NUMBERS,
    NT_DIM_NUMBERS,
)
from flywheel_tpu.softmax_attention.fwd_io import (
    KVRefs,
    PagedKVRefs,
    QRefs,
    RowStateRefs,
    fold_lane,
)
from flywheel_tpu.softmax_attention.mask import apply_packed_bounds_mask
from flywheel_tpu.softmax_attention.schedule import WindowFragment
from flywheel_tpu.softmax_attention.softmax import (
    MASKED_ROW_BOUND,
    UNANCHORED_ROW_BOUND,
    UNANCHORED_ROW_MAX,
    apply_softcap,
)
from flywheel_tpu.softmax_attention.traits import FwdTraits
from flywheel_tpu.softmax_attention.variant import Variant

PENDING_WRITE_PARITY = 0
PENDING_READ_PARITY = 1
PENDING_ROW_START = 2
NUM_PENDING_FIELDS = 3
# Note (david): an empty pending PV reads and writes this trash o slot, so the
# next block issues the pending PV without a branch.
TRASH_PARITY = 2
NUM_O_SLOTS = 3


def attend_block(
    traits: FwdTraits,
    variant: Variant,
    q_refs: QRefs,
    kv_refs: KVRefs | PagedKVRefs,
    state: RowStateRefs,
    *,
    q_slot: jax.Array,
    kv_slot: jax.Array,
    q_tok: jax.Array,
    kv_tok: jax.Array,
    is_first: jax.Array,
    defer_pv: bool,
    causal_offset: int | jax.Array = 0,
    mask_window: bool = False,
    window_fragments: tuple[WindowFragment, ...] | None = None,
    bounds_vmem_ref: jax.Ref | None = None,
    has_q_span: bool = False,
    live_tiles: tuple[int | jax.Array, jax.Array] | None = None,
) -> None:
    """Score QK, mask, update the online softmax and accumulate P @ V.

    The current QK overlaps the previous PV. A full block visits all
    (head, kv_tile, q_tile) coordinates, a dense window visits a static
    band, and a packed boundary can restrict KV to [first, stop).
    Only the head that trips the overflow guard is replayed.
    """
    num_q_tiles = traits.num_q_compute_tiles
    num_k_tiles = traits.num_k_compute_tiles
    group_bq, frag_rows = traits.group_bq, traits.frag_rows
    # A left window can hide every key in the row's first fragment.
    defers_row_start = has_q_span or variant.window[0] is not None
    assert live_tiles is None or bounds_vmem_ref is not None
    assert bounds_vmem_ref is None or (
        not mask_window and window_fragments is None
    )
    assert window_fragments is None or (not defer_pv and live_tiles is None)

    def _qk_softmax(
        coords,
        replay,
        *,
        window=None,
        is_tile_zero=None,
        last_tile=num_k_tiles - 1,
    ):
        g, kv_tile, q_tile = coords
        q, k, dims = _load_qk(traits, q_refs, kv_refs, q_slot, kv_slot, coords)
        logits = lax.dot_general(q, k, dims, preferred_element_type=jnp.float32)
        assert logits.shape == (frag_rows, traits.bkv_compute)
        logits = apply_softcap(logits, variant.log2_softcap)

        head_rows = pl.ds(g * group_bq, group_bq)
        new_parity, old_parity = _block_parities(state)
        row_sum_new_ref = state.row_sum_vmem_ref.at[new_parity, head_rows]
        head_row_max_vmem_ref = state.row_max_vmem_ref.at[head_rows]

        slice_q = pl.ds(q_tile * frag_rows, frag_rows)
        scores = _mask_scores(
            traits,
            variant,
            logits,
            q_tok=q_tok,
            kv_tok=kv_tok,
            q_tile=q_tile,
            kv_tile=kv_tile,
            causal_offset=causal_offset,
            needs_mask=mask_window if window is None else window.needs_mask,
            bounds_vmem_ref=bounds_vmem_ref,
            has_q_span=has_q_span,
        )
        read_parity = tile_parity(kv_tile, is_tile_zero, new_parity, old_parity)
        row_sum_read_ref = state.row_sum_vmem_ref.at[read_parity, head_rows]

        state_shape = head_row_max_vmem_ref[slice_q, :].shape
        frag_row_max = lax.broadcast_in_dim(
            scores.max(axis=-1), state_shape, (0,)
        )
        if window is None:
            is_row_start = jnp.logical_and(
                is_first,
                kv_tile == 0 if is_tile_zero is None else is_tile_zero,
            )
        else:
            # Note (david): a band clipped at kv 0 starts at the row's first
            # block.
            is_row_start = jnp.logical_or(
                window.starts_band,
                jnp.logical_and(is_first, kv_tile == 0),
            )
        row_max_prev = head_row_max_vmem_ref[slice_q, :]
        if defers_row_start:
            # Note (david): a row whose fragments so far all lay before its
            # window holds UNANCHORED_ROW_MAX, which zeroes every
            # probability it scores, so its row_sum and o stay exactly 0
            # until its first visible key anchors it, and no rescale is due
            # then.
            was_unanchored = row_max_prev >= UNANCHORED_ROW_BOUND
            takes_frag_anchor = jnp.logical_or(is_row_start, was_unanchored)
            frag_anchor = jnp.where(
                frag_row_max > MASKED_ROW_BOUND,
                frag_row_max,
                UNANCHORED_ROW_MAX,
            )
        else:
            takes_frag_anchor = is_row_start
            frag_anchor = frag_row_max
        if replay:
            # Note (david): the recovery replay rebases the anchor onto the
            # overflowing fragment; the ordinary pass keeps the anchor it
            # first picked.
            should_rebase = frag_row_max - row_max_prev > traits.guard_threshold
            row_max = jnp.where(
                takes_frag_anchor,
                frag_anchor,
                jnp.where(
                    should_rebase,
                    jnp.maximum(row_max_prev, frag_row_max),
                    row_max_prev,
                ),
            )
        else:
            row_max = jnp.where(takes_frag_anchor, frag_anchor, row_max_prev)
        # Note (david): logits are in log2 units, so exp2 drops the
        # per-element multiply jnp.exp lowers to on TPU.
        probs = jnp.exp2(scores - jnp.tile(row_max, (1, traits.bkv_repeats)))
        frag_row_sum = lax.broadcast_in_dim(
            probs.sum(axis=-1), state_shape, (0,)
        )
        if replay and defers_row_start:
            # Note (david): an unanchored row's state is exactly 0, but
            # exp2(UNANCHORED_ROW_MAX - anchor) is inf, and inf * 0 is NaN.
            rescale = jnp.where(
                was_unanchored, 0.0, jnp.exp2(row_max_prev - row_max)
            )
            row_sum_prev = rescale * row_sum_read_ref[slice_q, :]
        elif replay:
            rescale = jnp.exp2(row_max_prev - row_max)
            row_sum_prev = rescale * row_sum_read_ref[slice_q, :]
        else:
            rescale = None
            row_sum_prev = row_sum_read_ref[slice_q, :]
        row_sum_new = jnp.where(
            is_row_start, frag_row_sum, row_sum_prev + frag_row_sum
        )
        row_sum_new_ref[slice_q, :] = row_sum_new
        head_row_max_vmem_ref[slice_q, :] = row_max
        if replay:
            # Note (david): the rescale rides the pipeline carry to this
            # fragment's PV. A per-q-tile scratch would race: once skipped
            # fragments make two fragments of one q tile adjacent, the later
            # softmax overwrites it before the earlier fragment's PV reads
            # it.
            rescale = jnp.where(is_row_start, 1.0, rescale)
        elif window is not None:
            flag_overflow_risk(
                traits, state, g, row_sum_new, window.checks_guard
            )
        elif last_tile is not None:
            flag_overflow_risk(
                traits,
                state,
                g,
                row_sum_new,
                kv_tile == last_tile,
            )
        return probs, is_row_start, rescale

    def _pv(coords, values, is_tile_zero=None, *, defer=False):
        g, kv_tile, q_tile = coords
        probs, is_row_start, rescale = values
        new_parity, old_parity = _block_parities(state)
        if defer:
            # Only the last (head, q_tile) can cross a block boundary.
            assert (g, q_tile) == (traits.head_fold - 1, num_q_tiles - 1)
            assert rescale is None
            state.pending_probs_vmem_ref[...] = probs
            state.pending_v_vmem_ref[...] = _load_v(
                traits, kv_refs, g, kv_tile, kv_slot
            )
            fields = state.pending_fields_smem_ref
            fields[PENDING_WRITE_PARITY] = new_parity
            fields[PENDING_READ_PARITY] = tile_parity(
                kv_tile, is_tile_zero, new_parity, old_parity
            )
            fields[PENDING_ROW_START] = jnp.asarray(is_row_start, jnp.int32)
            return
        _accumulate_pv(
            traits,
            state,
            g,
            q_tile,
            probs,
            _load_v(traits, kv_refs, g, kv_tile, kv_slot),
            is_row_start,
            rescale,
            write_parity=new_parity,
            read_parity=tile_parity(
                kv_tile, is_tile_zero, new_parity, old_parity
            ),
        )

    def _run_pass(replay_head=None):
        """Issue QK and softmax for tile i, then the PV of tile i - 1."""
        replay = replay_head is not None
        heads = (replay_head,) if replay else range(traits.head_fold)
        defer = defer_pv and not replay

        def _issue_previous_pv(previous):
            if previous is not None:
                _pv(*previous)
            elif not replay:
                issue_pending_pv(traits, state)
                if not defer:
                    cancel_pending_pv(state)

        if window_fragments is not None:
            previous = None
            for head in heads:
                for window in window_fragments:
                    coords = head, window.kv_tile, window.q_tile
                    values = _qk_softmax(coords, replay, window=window)
                    _issue_previous_pv(previous)
                    previous = coords, values
            _pv(*previous)
            return

        if live_tiles is not None:
            first, stop = live_tiles
            # With two tiles and at least one dead tile only the peeled
            # tile runs. A clamped varlen block need not start at tile 0.
            has_loop = num_k_tiles > 2
            last = stop - 1 if has_loop else first

            def _tile(head, kv_tile, at_start, previous):
                for q_tile in range(num_q_tiles):
                    coords = head, kv_tile, q_tile
                    values = _qk_softmax(
                        coords,
                        replay,
                        is_tile_zero=at_start,
                        last_tile=None if has_loop else first,
                    )
                    _issue_previous_pv(previous)
                    previous = coords, values, at_start
                return previous

            previous = None
            for head in heads:
                previous = _tile(head, first, True, previous)
                if has_loop:

                    def _tile_step(kv_tile, prev_values, head=head):
                        # A clamped start belongs to a single-block row:
                        # its first PV overwrites rather than reads old O.
                        prev_coords = head, kv_tile - 1, num_q_tiles - 1
                        _, values, _ = _tile(
                            head,
                            kv_tile,
                            False,
                            (prev_coords, prev_values, None),
                        )
                        return values

                    _, first_values, _ = previous
                    values = lax.fori_loop(
                        first + 1, stop, _tile_step, first_values
                    )
                    previous = (head, last, num_q_tiles - 1), values, None
            _pv(*previous, defer=defer)
            if has_loop and not replay:
                # Check the entire head once, after its last live tile.
                for head in heads:
                    parity, _ = _block_parities(state)
                    rows = pl.ds(head * group_bq, group_bq)
                    flag_overflow_risk(
                        traits,
                        state,
                        head,
                        state.row_sum_vmem_ref[parity, rows, :],
                        True,
                    )
            return

        # Full rectangle. One pipeline crosses head boundaries, including
        # the PV of head g overlapping the first QK of head g + 1.
        tiles_per_head = traits.num_compute_tiles

        def _coords(index):
            if replay:
                head = replay_head
                tile = index
            else:
                head = index // tiles_per_head
                tile = index % tiles_per_head
            return head, tile // num_q_tiles, tile % num_q_tiles

        def _pin_head(coords):
            # Sub-tile lane offsets require a Python int during replay.
            head, kv_tile, q_tile = coords
            return (replay_head if replay else head), kv_tile, q_tile

        first = tuple(jnp.int32(x) for x in _coords(0))
        first_values = _qk_softmax(_pin_head(first), replay)
        _issue_previous_pv(None)

        def _step(index, carry):
            previous_values, previous = carry
            current = _coords(index)
            values = _qk_softmax(_pin_head(current), replay)
            _pv(_pin_head(previous), previous_values)
            return values, current

        # Only contiguous varlen rolls the cold replay to limit code size.
        unroll = True
        if replay and traits.is_per_seq and not traits.is_paged:
            unroll = traits.guard_replay_unroll
        values, last = lax.fori_loop(
            1,
            len(heads) * tiles_per_head,
            _step,
            (first_values, first),
            unroll=unroll,
        )
        if defer:
            coords = traits.head_fold - 1, num_k_tiles - 1, num_q_tiles - 1
            _pv(coords, values, num_k_tiles == 1, defer=True)
        else:
            _pv(_pin_head(last), values)

    _run_pass()
    for head in range(traits.head_fold):

        @pl.when(state.guard_smem_ref[head] > 0)
        def _recover(head=head):
            _run_pass(replay_head=head)
            if head == traits.head_fold - 1:
                cancel_pending_pv(state)


def _block_parities(state: RowStateRefs) -> tuple[jax.Array, jax.Array]:
    # Read parity from SMEM at each use; carrying it lengthens the schedule.
    new_parity = state.parity_smem_ref[0]
    return new_parity, 1 - new_parity


def _load_v(
    traits: FwdTraits,
    kv_refs: KVRefs | PagedKVRefs,
    g: int | jax.Array,
    kv_tile: int | jax.Array,
    kv_slot: jax.Array,
) -> jax.Array:
    if traits.is_paged:
        return _paged_fragment(traits, kv_refs, kv_tile, 1)
    v_ref = fold_lane(
        traits,
        kv_refs.v_vmem_ref.at[kv_slot],
        g,
        traits.bkv,
        traits.lane_width_v,
        traits.qkv_layout,
    )
    bkv_compute = traits.bkv_compute
    slice_k = pl.ds(kv_tile * bkv_compute, bkv_compute)
    return v_ref[slice_k, :] if traits.is_head_dim_minor else v_ref[:, slice_k]


def _paged_fragment(
    traits: FwdTraits,
    kv_refs: PagedKVRefs,
    kv_tile: jax.Array | int,
    kv_part: int,
) -> jax.Array:
    """The (bkv_compute, head_dim) K (kv_part 0) or V (kv_part 1) plane tile
    of the unpacked paged block."""
    bkv_compute = traits.bkv_compute
    tile_start = pl.multiple_of(kv_tile * bkv_compute, NUM_LANES)
    return kv_refs.planes_vmem_ref[kv_part, pl.ds(tile_start, bkv_compute), :]


def _load_qk(
    traits: FwdTraits,
    q_refs: QRefs,
    kv_refs: KVRefs | PagedKVRefs,
    q_slot: jax.Array,
    kv_slot: jax.Array,
    coords: tuple,
) -> tuple[jax.Array, jax.Array, tuple]:
    """Return the staged Q and K tiles and their contraction dimensions."""
    bq_compute, bkv_compute = traits.bq_compute, traits.bkv_compute
    lane_width_qk = traits.lane_width_qk
    frag_rows = traits.frag_rows
    q_vmem_ref = q_refs.vmem_ref
    g, kv_tile, q_tile = coords
    slice_q = pl.ds(q_tile * bq_compute, bq_compute)
    if traits.is_paged:
        if traits.gqa_fold > 1:
            # Note (david): the q tile's tokens of every folded head,
            # stacked head-major over the fragment rows; bq_compute is
            # whole bf16 tiles, so the reshape moves no data.
            *_, q_width = q_vmem_ref.shape
            q = q_vmem_ref[q_slot, :, slice_q, :].reshape(frag_rows, q_width)
        else:
            q_ref = fold_lane(
                traits,
                q_vmem_ref.at[q_slot],
                g,
                traits.bq,
                lane_width_qk,
                traits.qkv_layout,
            )
            q = q_ref[slice_q, :]
        k = _paged_fragment(traits, kv_refs, kv_tile, 0)
        dim_numbers = NT_DIM_NUMBERS
    else:
        q_ref = fold_lane(
            traits,
            q_vmem_ref.at[q_slot],
            g,
            traits.bq,
            lane_width_qk,
            traits.qkv_layout,
        )
        k_ref = fold_lane(
            traits,
            kv_refs.k_vmem_ref.at[kv_slot],
            g,
            traits.bkv,
            lane_width_qk,
            traits.qkv_layout,
        )
        slice_k = pl.ds(kv_tile * bkv_compute, bkv_compute)
        if traits.is_head_dim_minor:
            q = q_ref[slice_q, :]
            k = k_ref[slice_k, :]
            dim_numbers = NT_DIM_NUMBERS
        else:
            q = q_ref[:, slice_q].T
            k = k_ref[:, slice_k]
            dim_numbers = NN_DIM_NUMBERS
    return q, k, dim_numbers


def _mask_scores(
    traits,
    variant,
    logits,
    *,
    q_tok,
    kv_tok,
    q_tile,
    kv_tile,
    causal_offset,
    needs_mask,
    bounds_vmem_ref,
    has_q_span,
):
    """Use a dense window or staged per-sequence bounds, never both."""
    bq_compute, bkv_compute = traits.bq_compute, traits.bkv_compute
    token_tile_shape = traits.token_tile_shape
    gqa_fold = traits.gqa_fold
    # Note (david): per-seq bounds live in unshifted q coordinates,
    # while the static window lives in coordinates shifted by
    # causal_offset.
    q_unshifted = q_tok + q_tile * bq_compute
    q_abs = q_unshifted + causal_offset
    k_abs = kv_tok + kv_tile * bkv_compute

    def _apply_window_mask(scores):
        left, right = variant.window
        q_ids = q_abs + lax.broadcasted_iota(jnp.int32, token_tile_shape, 0)
        k_ids = k_abs + lax.broadcasted_iota(jnp.int32, token_tile_shape, 1)
        if left is not None:
            scores = jnp.where(
                q_ids - left <= k_ids, scores, DEFAULT_MASK_VALUE
            )
        if right is not None:
            scores = jnp.where(
                k_ids <= q_ids + right, scores, DEFAULT_MASK_VALUE
            )
        return scores

    # Note (david): a mask depends on the row's token alone, so a gqa
    # fold masks the (gqa_fold, bq_compute, bkv_compute) view of the
    # fragment, and one token-plane comparison broadcasts over its
    # heads.
    if gqa_fold > 1:
        token_logits = logits.reshape(gqa_fold, *token_tile_shape)
    else:
        token_logits = logits
    window_masked = lax.cond(
        needs_mask,
        _apply_window_mask,
        lambda scores: scores,
        token_logits,
    )

    if bounds_vmem_ref is not None:
        # Interior blocks have no bounds ref and therefore never
        # trace these VPU ops per score tile. The bounds rows sit in one
        # slot per kv compute tile, since the tile loop indexes the tile
        # at runtime and Mosaic slices lanes only at static offsets; the
        # span row exists only under a left window, so every other build
        # keeps a single comparison.
        q_ids = q_unshifted + lax.broadcasted_iota(
            jnp.int32, token_tile_shape, 0
        )
        tile_bounds_vmem_ref = bounds_vmem_ref.at[kv_tile]
        if has_q_span:
            scores = apply_packed_bounds_mask(
                window_masked,
                DEFAULT_MASK_VALUE,
                q_ids,
                tile_bounds_vmem_ref[0:1, :],
                tile_bounds_vmem_ref[1:2, :],
            )
        else:
            scores = jnp.where(
                q_ids >= tile_bounds_vmem_ref[0:1, :],
                window_masked,
                DEFAULT_MASK_VALUE,
            )
    else:
        scores = window_masked
    return scores.reshape(logits.shape)


def tile_parity(
    kv_tile: jax.Array | int,
    is_tile_zero: bool | None,
    new_parity: jax.Array,
    old_parity: jax.Array,
) -> jax.Array:
    """The parity a kv tile reads the row state from, the old one at tile 0;
    is_tile_zero is a static bool where the caller knows, else None."""
    if is_tile_zero is None:
        return jnp.where(kv_tile == 0, old_parity, new_parity)
    else:
        return old_parity if is_tile_zero else new_parity


def flag_overflow_risk(
    traits: FwdTraits,
    state: RowStateRefs,
    g: jax.Array | int,
    row_sum: jax.Array,
    is_checked: jax.Array | bool,
) -> None:
    """Raise pipeline head g's guard flag if is_checked and a row of row_sum
    could hold a score past the overflow guard."""
    # Note (david): row_sum upper-bounds every single score of the row,
    # so this detector may request a needless replay but never misses a
    # score above the guard bound. Checking at the block's last live
    # tile is enough, since a tile past a q tile's own frontier adds
    # exactly 0 to every anchored row's sum.
    has_overflow_risk = jnp.any(
        jnp.logical_not(row_sum <= traits.guard_detect_bound)
    )
    state.guard_smem_ref[g] = jnp.maximum(
        state.guard_smem_ref[g],
        jnp.where(is_checked, has_overflow_risk.astype(jnp.int32), 0),
    )


def _accumulate_pv(
    traits: FwdTraits,
    state: RowStateRefs,
    g: jax.Array | int,
    q_tile: jax.Array | int,
    probs: jax.Array,
    v_tile: jax.Array,
    is_row_start: jax.Array,
    rescale: jax.Array | None,
    *,
    write_parity: jax.Array,
    read_parity: jax.Array,
) -> None:
    """Accumulate a fragment's probs @ V into pipeline head g's o rows of q
    compute tile q_tile.

    During replay, rescale the old accumulator before adding the current
    contribution. Read from read_parity and write to write_parity.
    """
    group_bq, frag_rows = traits.group_bq, traits.frag_rows
    transposed_pv = traits.transposed_pv
    o_vmem_ref = state.o_vmem_ref
    *_, o_width = o_vmem_ref.shape
    head_rows = pl.ds(g * group_bq, group_bq)

    if traits.is_head_dim_minor:
        o_curr = lax.dot_general(
            probs,
            v_tile,
            NN_DIM_NUMBERS,
            preferred_element_type=jnp.float32,
        )
    elif transposed_pv:
        # Note (david): contracting the SEQ_MINOR (head_dim, bkv_compute) v
        # slab against probs yields o^T and fills the MXU's K and N dims
        # with bkv_compute and bq_compute instead of capping N at head_dim.
        o_curr = lax.dot_general(
            v_tile,
            probs,
            NT_DIM_NUMBERS,
            preferred_element_type=jnp.float32,
        )
    else:
        o_curr = lax.dot_general(
            probs,
            v_tile,
            NT_DIM_NUMBERS,
            preferred_element_type=jnp.float32,
        )

    slice_q = pl.ds(q_tile * frag_rows, frag_rows)
    if transposed_pv:
        # Note (david): q is the lane axis of the transposed o scratch, and
        # Mosaic only slices lanes dynamically at an offset that is static
        # per unrolled copy, as q_tile is.
        o_new_ref = o_vmem_ref.at[write_parity, :, head_rows]
        o_read_ref = o_vmem_ref.at[read_parity, :, head_rows]
        tile_index = (slice(None), slice_q)
    else:
        o_new_ref = o_vmem_ref.at[write_parity, head_rows]
        o_read_ref = o_vmem_ref.at[read_parity, head_rows]
        tile_index = (slice_q, slice(None))
    o_read = o_read_ref[tile_index]
    if rescale is None:
        o_prev = o_read
    elif transposed_pv:
        # Note (david): every lane of the rescale holds the row value, so
        # lane 0 transposed to (1, bq_compute) broadcasts over the
        # head_dim_v sublanes without any lane tiling.
        o_prev = rescale[:, 0:1].T * o_read
    else:
        o_prev = (
            jnp.tile(rescale, (1, traits.head_dim_v_repeats))[..., :o_width]
            * o_read
        )
    o_new_ref[tile_index] = jnp.where(is_row_start, o_curr, o_prev + o_curr)


def issue_pending_pv(traits: FwdTraits, state: RowStateRefs) -> None:
    """Complete the previous block's last PV, or target the trash slot."""
    fields = state.pending_fields_smem_ref
    _accumulate_pv(
        traits,
        state,
        traits.head_fold - 1,
        traits.num_q_compute_tiles - 1,
        state.pending_probs_vmem_ref[...],
        state.pending_v_vmem_ref[...],
        fields[PENDING_ROW_START] > 0,
        None,
        write_parity=fields[PENDING_WRITE_PARITY],
        read_parity=fields[PENDING_READ_PARITY],
    )


def cancel_pending_pv(state: RowStateRefs) -> None:
    """Make the next unconditional PV read and write only the trash slot."""
    state.pending_fields_smem_ref[PENDING_WRITE_PARITY] = TRASH_PARITY
    state.pending_fields_smem_ref[PENDING_READ_PARITY] = TRASH_PARITY


def drain_pending_pv(traits: FwdTraits, state: RowStateRefs) -> None:
    """Finish the last PV before its output leaves the pipeline."""

    @pl.when(
        state.pending_fields_smem_ref[PENDING_WRITE_PARITY] != TRASH_PARITY
    )
    def _drain():
        issue_pending_pv(traits, state)

    cancel_pending_pv(state)
