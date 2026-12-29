# Copyright 2026 Google LLC
# Modifications copyright 2026 heavyball-research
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
"""Per-tile SMEM metadata for BATCHED and PER_SEQ tiling."""

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl

from flywheel_tpu.linear_attention.gdn import config, memory_ref


def compute_batched_seq_metadata(
    cfg: config.GDNConfig,
    seq_lens: jax.Array,
    query_start_loc: jax.Array,
    state_indices: jax.Array,
    read_offsets: jax.Array,
    end_seq: jax.Array,
    read_indices: jax.Array,
    replay_lens: jax.Array | None,
) -> memory_ref.MetadataRef:
    """Metadata for tiles holding several sequences, one record per sequence.

    A record holds all of a sequence's query tokens: a decode token or a
    speculative verify window of up to cfg.window_size tokens. The initial
    state is read from read_indices[s] + read_offsets[s] and window position t
    checkpoints to state_indices[s] + t.

    A replay decode reads the recurrent checkpoint from read_indices[s] alone
    with replay_lens[s] committed records, and plan_replay_step decides
    whether it is rewritten.
    """
    all_seqs = jnp.arange(seq_lens.size)

    # Note (david): callers must guarantee query_lens[i] <= cfg.window_size for
    # i < end_seq; it is not checked here.
    query_lens = query_start_loc[1:] - query_start_loc[:-1]
    is_valid_seq = all_seqs < end_seq
    valid_seq_ids = jnp.where(is_valid_seq, all_seqs, 0)
    has_initial_state = (seq_lens - query_lens) > 0

    if cfg.is_replay:
        replay_len, is_flush = plan_replay_step(
            replay_lens,
            query_lens,
            has_initial_state,
            read_indices,
            state_indices,
            cfg.replay_window,
        )
        flush = is_flush.astype(jnp.int32)
    else:
        replay_len = None
        flush = None

    return memory_ref.MetadataRef.create(
        cfg=cfg,
        num_tiles=pl.cdiv(end_seq, cfg.tile_size),
        p_id_to_s_idx=valid_seq_ids,
        p_id_to_r_base=query_start_loc[valid_seq_ids],
        p_id_to_r_size=jnp.where(is_valid_seq, query_lens, 0),
        p_id_is_first_tile=is_valid_seq,
        p_id_is_last_tile=is_valid_seq,
        s_idx_has_initial_state=has_initial_state,
        s_idx_to_state_indices=state_indices,
        s_idx_to_read_offset=read_offsets,
        s_idx_to_read_indices=read_indices,
        s_idx_to_replay_len=replay_len,
        s_idx_to_flush=flush,
    )


def plan_replay_step(
    replay_lens: jax.Array,
    query_lens: jax.Array,
    has_initial_state: jax.Array,
    read_indices: jax.Array,
    state_indices: jax.Array,
    replay_window: int,
) -> tuple[jax.Array, jax.Array]:
    """(committed records read, flush) of each replay sequence.

    A sequence flushes when its new records would not fit behind the
    committed ones, when it has no initial state (its slot must receive a
    zero checkpoint) and when it reads and writes different slots (the write
    slot must receive the whole state).
    """
    replay_len = jnp.where(has_initial_state, replay_lens, 0).astype(jnp.int32)
    is_flush = (
        (replay_len + query_lens > replay_window)
        | jnp.logical_not(has_initial_state)
        | (read_indices != state_indices)
    )
    return replay_len, is_flush


def compute_per_seq_metadata(
    cfg: config.GDNConfig,
    seq_lens: jax.Array,
    query_start_loc: jax.Array,
    state_indices: jax.Array,
    start_seq: jax.Array,
    end_seq: jax.Array,
    read_indices: jax.Array,
    snapshots: memory_ref.SnapshotPlan | None = None,
) -> memory_ref.MetadataRef:
    """Metadata for tiles holding one sequence each, on its sublane grid."""
    max_seqs = seq_lens.size
    # Note (david): the per-tile records live in SMEM (1 MiB on v6e), which one
    # record per token overflows from 128K tokens on. Each sequence rounds up to
    # at most one extra tile, and its sublane misalignment to at most one more,
    # which bounds the tile count.
    max_tiles = pl.cdiv(cfg.batch_size, cfg.chunk_size) + 2 * max_seqs
    if snapshots is not None:
        # Each checkpoint can split one more tile per sequence.
        max_tiles += max_seqs
    all_seqs = jnp.arange(max_seqs)
    all_p_ids = jnp.arange(max_tiles)

    query_start_loc = jnp.roll(query_start_loc, shift=-start_seq)
    seq_lens = jnp.roll(seq_lens, shift=-start_seq)
    state_indices = jnp.roll(state_indices, shift=-start_seq)
    read_indices = jnp.roll(read_indices, shift=-start_seq)

    query_lens = query_start_loc[1:] - query_start_loc[:-1]
    # Note (david): only query_lens and the start row misalignment need masking.
    # They set the tile count, and the other per-sequence arrays are never
    # visited past it.
    is_valid_seq = all_seqs < end_seq - start_seq
    query_lens = jnp.where(is_valid_seq, query_lens, 0)
    seq_start = query_start_loc[:-1]
    seq_delta = jnp.where(
        is_valid_seq, seq_start & (config.SUBLANE_ALIGN - 1), 0
    )
    seq_base = seq_start - seq_delta

    s_idx_to_num_tiles = pl.cdiv(query_lens + seq_delta, cfg.chunk_size)
    if snapshots is not None:
        snapshots = jax.tree.map(
            lambda x: jnp.roll(x, shift=-start_seq), snapshots
        )
        # Split only the tile containing an interior checkpoint. Keep its
        # two pieces on the original grid so both DMA windows still fit.
        offset = snapshots.end - seq_base
        split = (
            (snapshots.end > seq_start)
            & (snapshots.end < seq_start + query_lens)
            & (offset % cfg.chunk_size != 0)
        )
        split_tile = jnp.where(split, offset // cfg.chunk_size, max_tiles)
        s_idx_to_num_tiles += split.astype(jnp.int32)

    s_idx_to_start_p_id = jnp.cumulative_sum(
        s_idx_to_num_tiles, include_initial=True
    )
    # Note (david): total_repeat_length makes jnp.repeat jit compilable. It pads
    # p_id_to_s_idx past num_tiles with the last sequence index, which the
    # kernel never reads.
    p_id_to_s_idx = jnp.repeat(
        all_seqs, s_idx_to_num_tiles, total_repeat_length=max_tiles
    )
    p_id_to_t_id = all_p_ids - s_idx_to_start_p_id[p_id_to_s_idx]
    grid_tile = p_id_to_t_id
    if snapshots is not None:
        split_at = split_tile[p_id_to_s_idx]
        grid_tile = p_id_to_t_id - (p_id_to_t_id > split_at).astype(jnp.int32)
    # Clip each grid tile to the sequence, then cut its two pieces at the
    # same packed row. Only sequence boundaries reset or commit the carry.
    p_id_to_r_base = jnp.maximum(
        seq_base[p_id_to_s_idx] + grid_tile * cfg.chunk_size,
        seq_start[p_id_to_s_idx],
    )
    row_end = jnp.minimum(
        query_start_loc[p_id_to_s_idx + 1],
        seq_base[p_id_to_s_idx] + (grid_tile + 1) * cfg.chunk_size,
    )
    if snapshots is not None:
        end = snapshots.end[p_id_to_s_idx]
        p_id_to_r_base = jnp.where(
            p_id_to_t_id == split_at + 1, end, p_id_to_r_base
        )
        row_end = jnp.where(p_id_to_t_id == split_at, end, row_end)
    p_id_to_r_size = row_end - p_id_to_r_base
    p_id_is_first_tile = p_id_to_t_id == 0
    p_id_is_last_tile = p_id_to_t_id == (s_idx_to_num_tiles[p_id_to_s_idx] - 1)

    return memory_ref.MetadataRef.create(
        cfg=cfg,
        # Note (david): query_lens is 0 past the valid sequences, so this counts
        # only their tiles.
        num_tiles=s_idx_to_num_tiles.sum(),
        p_id_to_s_idx=p_id_to_s_idx,
        p_id_to_r_base=p_id_to_r_base,
        p_id_to_r_size=p_id_to_r_size,
        p_id_is_first_tile=p_id_is_first_tile,
        p_id_is_last_tile=p_id_is_last_tile,
        s_idx_has_initial_state=(seq_lens - query_lens) > 0,
        s_idx_to_state_indices=state_indices,
        # Note (david): prefill and mixed sequences always resume from the
        # group's base slot.
        s_idx_to_read_offset=jnp.zeros_like(state_indices),
        s_idx_to_read_indices=read_indices,
        snapshots=snapshots,
    )
