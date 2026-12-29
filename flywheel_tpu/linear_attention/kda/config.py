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
"""Static configuration and VMEM scratch layout of the KDA kernel."""

import dataclasses
import enum

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from flywheel_tpu.core.tiling import round_up, vmem_buffer_bytes
from flywheel_tpu.core.tpu import BF16_TILE_ROWS, NUM_SUBLANES

# Note (david): Mosaic requires every DMA offset and size along a tiled
# dimension to be provably a multiple of the sublane tile height, and the token
# axis of the native [batch, dim] layout is that tiled dimension.
SUBLANE_ALIGN = NUM_SUBLANES

# Note (david): Mosaic tiles a bf16 VMEM scratch ref whose row count is a
# multiple of 16 as (16, 128) (v7x does; v6e may keep (8, 128)), and a dynamic
# vector load or store must start on that tile. The bf16 output stage is
# therefore read and written in whole 16-row tiles, which is legal under either
# tiling; the HBM DMAs stay on SUBLANE_ALIGN.
STAGE_TILE_ROWS = BF16_TILE_ROWS

NUM_BUFFERS = 2

# Note (david): one DMA semaphore row per HBM <-> VMEM stream. The state streams
# keep their in and out rings on separate rows: during step t + 1 the prefetch
# of t + 2 (in ring) and the still-unwaited write-back of t (out ring) both sit
# on slot t % 2, and a DMA semaphore only counts bytes.
STREAM_QKV = 0
STREAM_B = 1
STREAM_G = 2
STREAM_CONV_IN = 3
STREAM_REC_IN = 4
STREAM_OUT = 5
STREAM_CONV_OUT = 6
STREAM_REC_OUT = 7
STREAM_REPLAY_IN = 8
STREAM_REPLAY_OUT = 9
STREAM_REPLAY_GATE_IN = 10
STREAM_REPLAY_GATE_OUT = 11
STREAM_REC_LO_IN = 12
NUM_STREAMS = 13


class KDAMode(enum.StrEnum):
    """How a kernel call tiles its sequences.

    BATCHED packs several sequences per tile, each wholly inside one tile with
    at most window_size tokens (a decode token or a speculative verify window).
    PER_SEQ spreads one sequence over as many tiles as it needs.
    """

    BATCHED = enum.auto()
    PER_SEQ = enum.auto()


@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True)
class Dtypes:
    act_in: jnp.dtype
    act_out: jnp.dtype
    compute: jnp.dtype
    recurrent_state: jnp.dtype
    conv_state: jnp.dtype
    replay_record: jnp.dtype


@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True)
class KDAConfig:
    """Shapes, dtypes and tiling of one KDA kernel build."""

    mode: KDAMode
    dtypes: Dtypes
    batch_size: int
    dim_size: int
    kernel_size: int
    tile_size: int
    num_kq_heads: int
    num_v_heads: int
    kq_head_dim: int
    v_head_dim: int
    # Note (david): tile_size is what one DMA moves, compute_chunk_size what one
    # delta-rule step sees. The [heads, chunk, chunk] triangular matrices cost
    # O(compute_chunk_size**2), so splitting the two lets a tile grow (fewer
    # DMA waits and metadata reads per token) while the math stays MXU-sized,
    # and the tile's chunks form a straight-line body whose state-independent
    # halves the LLO scheduler can overlap.
    compute_chunk_size: int
    num_buffers: int = NUM_BUFFERS
    # Note (david): max tokens per speculative verify window
    # (num_speculative_tokens + 1) and the number of state checkpoints kept per
    # sequence: rejected draft tokens roll back by checkpoint selection. It is 1
    # without speculative decoding, so shapes and loops size off it
    # unconditionally and the extra axis folds away.
    window_size: int = 1
    lower_bound: float | None = None
    beta_is_activated: bool = False
    # Note (david): ReplaySSM keeps up to replay_window records of recent
    # tokens beside the checkpoint, so a decode step writes the state only
    # when they overflow. 0 turns it off.
    replay_window: int = 0
    # Note (david): the replay API stores each f32 checkpoint as two 16-bit
    # planes, hi (its bf16, rounded half up on the bits) and lo (its low 16
    # bits), so a decode step reads only the hi plane and a flush or a PER_SEQ
    # tile rebuilds the f32 checkpoint exactly from both.
    split_checkpoint: bool = False
    # Note: the conv state cache arrives either as the [prev_kernel_size,
    # num_slots, dim_size] view of a slot-minor cache, or (True) as a
    # slot-major [num_slots, prev_kernel_size, 1, dim_size] pool, whose unit
    # axis keeps it in a (1, 128)-tiled layout that needs no relayout copy
    # around the kernel. The VMEM slots are [prev_kernel_size, dim_size]
    # either way; only the DMAs differ.
    conv_slot_major: bool = False
    # Number of sequences in the call's per-sequence arrays (for sizing the
    # in-kernel PER_SEQ SMEM tile table) and whether PER_SEQ zero-fills the
    # output tail past the last real token.
    max_seqs: int = 0
    zero_initialize_out: bool = True
    has_snapshots: bool = False

    def __post_init__(self) -> None:
        assert (
            self.split_checkpoint or not self.is_replay
        ), "a replay decode reads the hi plane of a split checkpoint"

    @property
    def is_replay(self) -> bool:
        return self.mode == KDAMode.BATCHED and self.replay_window > 0

    @property
    def chunk_size(self) -> int:
        if self.mode == KDAMode.PER_SEQ:
            return self.tile_size
        else:
            return self.window_size

    @property
    def num_compute_chunks(self) -> int:
        assert self.chunk_size % self.compute_chunk_size == 0, (
            f"chunk_size ({self.chunk_size}) must be a multiple of "
            f"compute_chunk_size ({self.compute_chunk_size})"
        )
        return self.chunk_size // self.compute_chunk_size

    @property
    def seq_tile_size(self) -> int:
        if self.mode == KDAMode.PER_SEQ:
            return 1
        else:
            return self.tile_size

    @property
    def prev_kernel_size(self) -> int:
        return self.kernel_size - 1

    @property
    def qkv_block_rows(self) -> int:
        # Note (deepolar): a tile's records are consecutive batch rows (see
        # memory_ref.out_window), so the tile fetches them as one DMA, widened
        # to the enclosing sublane-aligned window: up to SUBLANE_ALIGN - 1 rows
        # early and rounded up to whole tiles. A BATCHED decode tile of 4
        # sequences reads 8 or 16 rows instead of 8 per sequence.
        widened_rows = self.seq_tile_size * self.chunk_size + SUBLANE_ALIGN - 1
        return round_up(widened_rows, SUBLANE_ALIGN)

    @property
    def out_window_rows(self) -> int:
        # Note (david): the token-major output tiles its token axis, so a tile's
        # output DMA snaps to the SUBLANE_ALIGN grid and the tile's own rows
        # start r_base % SUBLANE_ALIGN into the window, so at most
        # tile_rows + SUBLANE_ALIGN - 1 rows are used. Rounding past that to
        # whole stage tiles keeps the 16-row tile holding the last used row,
        # and the DMA window, inside the stage.
        tile_rows = self.seq_tile_size * self.chunk_size
        return round_up(tile_rows + SUBLANE_ALIGN, STAGE_TILE_ROWS)

    @property
    def v_dim_size(self) -> int:
        return self.num_v_heads * self.v_head_dim

    @property
    def v_per_kq_head(self) -> int:
        return self.num_v_heads // self.num_kq_heads

    @property
    def aligned_num_v_heads(self) -> int:
        num_lanes = pltpu.get_tpu_info().num_lanes
        return round_up(self.num_v_heads, num_lanes)

    @property
    def record_k_offset(self) -> int:
        return self.v_dim_size

    @property
    def record_dim(self) -> int:
        """Lanes of one replay record [u | k].

        u is the token's delta-rule correction per value head and k its
        normalized key per kq head.
        """
        return self.record_k_offset + self.num_kq_heads * self.kq_head_dim

    @property
    def gate_dim(self) -> int:
        """Lanes of one replay gate row: the token's per-key-channel log
        decay per value head."""
        return self.num_v_heads * self.kq_head_dim

    @property
    def checkpoint_plane_shape(self) -> tuple[int, int, int]:
        """One plane of a split checkpoint, in int32 words."""
        return (self.num_v_heads, self.kq_head_dim // 2, self.v_head_dim)

    @property
    def stored_state_shape(self) -> tuple[int, ...]:
        """One recurrent state as HBM holds it: f32 [num_v_heads,
        kq_head_dim, v_head_dim], or the hi and lo planes of a split
        checkpoint."""
        if self.split_checkpoint:
            return (2, *self.checkpoint_plane_shape)
        else:
            return (self.num_v_heads, self.kq_head_dim, self.v_head_dim)

    def get_scratch_shape_dict(self) -> dict[str, pl.MemoryRef | None]:
        """VMEM rings, inter-tile carries and DMA semaphores of the pipeline.

        Keys are the scratch keyword names of wrapper.outer_kernel. Every ring
        is num_buffers slots deep; state inputs hold the initial checkpoint at
        window position 0, state outputs one checkpoint per window position.
        """
        slots = self.num_buffers
        tile_seqs = self.seq_tile_size
        b_shape = (
            slots,
            tile_seqs,
            self.chunk_size,
            1,
            self.aligned_num_v_heads,
        )
        g_dim_size = self.num_v_heads * self.kq_head_dim
        conv_state_shape = (self.prev_kernel_size, self.dim_size)
        rec_state_shape = (self.num_v_heads, self.kq_head_dim, self.v_head_dim)
        # Note (david): a replay tile writes at most one checkpoint per
        # sequence, the flushed one, whatever its window.
        num_rec_out = 1 if self.is_replay else self.window_size

        # Note (david): a BATCHED tile holds whole sequences, so only PER_SEQ
        # carries state from one tile to the next.
        if self.mode == KDAMode.PER_SEQ:
            carry_conv_scratch = pltpu.VMEM(
                (tile_seqs, *conv_state_shape), jnp.float32
            )
            carry_recurrent_scratch = pltpu.VMEM(
                (tile_seqs, *rec_state_shape), jnp.float32
            )
            max_tiles = max(
                1, pl.cdiv(self.batch_size, self.chunk_size) + 2 * self.max_seqs
            )
            if self.has_snapshots:
                # Each sequence can split one tile at its checkpoint.
                max_tiles += self.max_seqs
            per_seq_records_buf = pltpu.SMEM((max_tiles * 2,), jnp.int32)
            per_seq_num_tiles_buf = pltpu.SMEM((1,), jnp.int32)
        else:
            carry_conv_scratch = None
            carry_recurrent_scratch = None
            per_seq_records_buf = None
            per_seq_num_tiles_buf = None

        # Note (david): a replay tile reads the hi plane of every checkpoint
        # and, into its own ring, the lo plane of the ones it flushes. The
        # record axis is tiled, so record and gate DMAs move whole
        # SUBLANE_ALIGN-row windows and a slot holds the full buffer.
        if self.is_replay:
            rec_in_shape = self.checkpoint_plane_shape
            rec_lo_in_buf = pltpu.VMEM(
                (slots, tile_seqs, 1, *self.checkpoint_plane_shape),
                self.dtypes.recurrent_state,
            )
            replay_shape = (
                slots,
                tile_seqs,
                self.replay_window,
                self.record_dim,
            )
            gate_shape = (slots, tile_seqs, self.replay_window, self.gate_dim)
            replay_in_buf = pltpu.VMEM(replay_shape, self.dtypes.replay_record)
            replay_out_buf = pltpu.VMEM(replay_shape, self.dtypes.replay_record)
            replay_gate_in_buf = pltpu.VMEM(gate_shape, jnp.float32)
            replay_gate_out_buf = pltpu.VMEM(gate_shape, jnp.float32)
        else:
            rec_in_shape = self.stored_state_shape
            rec_lo_in_buf = None
            replay_in_buf = None
            replay_out_buf = None
            replay_gate_in_buf = None
            replay_gate_out_buf = None

        return {
            "qkv_buf": pltpu.VMEM(
                (slots, 1, self.qkv_block_rows, self.dim_size),
                self.dtypes.act_in,
            ),
            "b_buf": pltpu.VMEM(b_shape, jnp.float32),
            # Note (david): the per-key-channel gate is a native-layout
            # [batch, g_dim_size] stream like qkv, so it shares the qkv block
            # geometry and dtype.
            "g_buf": pltpu.VMEM(
                (slots, 1, self.qkv_block_rows, g_dim_size),
                self.dtypes.act_in,
            ),
            "conv_in_buf": pltpu.VMEM(
                (slots, tile_seqs, 1, *conv_state_shape), self.dtypes.conv_state
            ),
            "rec_in_buf": pltpu.VMEM(
                (slots, tile_seqs, 1, *rec_in_shape),
                self.dtypes.recurrent_state,
            ),
            "rec_lo_in_buf": rec_lo_in_buf,
            "conv_out_buf": pltpu.VMEM(
                (slots, tile_seqs, self.window_size, *conv_state_shape),
                self.dtypes.conv_state,
            ),
            "rec_out_buf": pltpu.VMEM(
                (slots, tile_seqs, num_rec_out, *self.stored_state_shape),
                self.dtypes.recurrent_state,
            ),
            "replay_in_buf": replay_in_buf,
            "replay_out_buf": replay_out_buf,
            "replay_gate_in_buf": replay_gate_in_buf,
            "replay_gate_out_buf": replay_gate_out_buf,
            "out_buf": pltpu.VMEM(
                (slots, self.out_window_rows, self.v_dim_size),
                self.dtypes.act_out,
            ),
            "carry_conv_scratch_ref": carry_conv_scratch,
            "carry_recurrent_scratch_ref": carry_recurrent_scratch,
            "conv_weight_buf": pltpu.VMEM(
                (self.kernel_size, self.dim_size), jnp.float32
            ),
            "weight_sems": pltpu.SemaphoreType.DMA((self.kernel_size,)),
            "per_seq_records_buf": per_seq_records_buf,
            "per_seq_num_tiles_buf": per_seq_num_tiles_buf,
            "sems": pltpu.SemaphoreType.DMA((NUM_STREAMS, slots)),
        }

    def scratch_vmem_bytes(self) -> int:
        """VMEM bytes of the scratch buffers, padded to Mosaic's tiles."""
        return sum(
            vmem_buffer_bytes(ref.shape, ref.dtype)
            for ref in self.get_scratch_shape_dict().values()
            if ref is not None and ref.memory_space == pltpu.VMEM
        )
