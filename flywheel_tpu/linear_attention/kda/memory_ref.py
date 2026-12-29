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
"""Weight and metadata refs of the kernel and its HBM <-> VMEM DMA helpers."""

import dataclasses
from collections.abc import Callable
from typing import NamedTuple, Protocol

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from flywheel_tpu.linear_attention.kda import config


@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True)
class ConvWeightsRef:
    weight: jax.Array
    bias: jax.Array | None = None


@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True)
class KDAWeightsRef:
    a_log: jax.Array
    dt_bias: jax.Array


@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True)
class WeightRefs:
    conv: ConvWeightsRef
    kda: KDAWeightsRef


@dataclasses.dataclass(frozen=True)
class PackedPIdRecord:
    """One p_id's record in the SMEM array of structs: [r_base, word].

    word packs is_first_tile (bit 0), is_last_tile (bit 1), r_size (bits 2-15)
    and s_idx (bits 16-31).
    """

    # Note (david): the four small fields share one word to save SMEM. Each
    # field masks after shifting, which also clears the sign bits that >>
    # extends on the signed int32 word.
    STRUCT_SIZE = 2
    WORD_BITS = 32
    FIRST_TILE_SHIFT = 0
    LAST_TILE_SHIFT = 1
    R_SIZE_SHIFT = 2
    S_IDX_SHIFT = 16
    FLAG_MASK = 1
    R_SIZE_MASK = (1 << (S_IDX_SHIFT - R_SIZE_SHIFT)) - 1
    S_IDX_MASK = (1 << (WORD_BITS - S_IDX_SHIFT)) - 1
    MAX_SEQS = S_IDX_MASK + 1

    records: jax.Array
    offset: int | jax.Array

    # Note (david): each field reads one dynamically indexed word rather than a
    # slice, since JAX cannot slice a range at a traced index.
    @property
    def r_base(self) -> jax.Array:
        return self.records[self.offset]

    @property
    def word(self) -> jax.Array:
        return self.records[self.offset + 1]

    @property
    def s_idx(self) -> jax.Array:
        return (self.word >> self.S_IDX_SHIFT) & self.S_IDX_MASK

    @property
    def r_size(self) -> jax.Array:
        return (self.word >> self.R_SIZE_SHIFT) & self.R_SIZE_MASK

    @property
    def is_first_tile(self) -> jax.Array:
        return (self.word & self.FLAG_MASK) != 0

    @property
    def is_last_tile(self) -> jax.Array:
        return ((self.word >> self.LAST_TILE_SHIFT) & self.FLAG_MASK) != 0


class SeqIndexed(Protocol):
    """An SMEM array, or a view computed per index, read at a sequence index."""

    def __getitem__(self, idx: int | jax.Array) -> jax.Array:
        ...


class MetadataRef(Protocol):
    """A call's tile records and per-sequence state indices, as the kernel
    reads them.

    DecodeMetadataRef derives them from DecodeSeqRefs and PerSeqMetadataRef
    builds them in SMEM from PerSeqRefs. s_idx_to_replay_len, s_idx_to_flush
    and replay_base apply to ReplaySSM calls only; the two are None otherwise.
    """

    refs: "DecodeSeqRefs | PerSeqRefs"
    records_per_tile: int
    num_tiles: SeqIndexed
    s_idx_has_initial_state: SeqIndexed
    s_idx_to_state_indices: SeqIndexed
    # Note (david): speculative decoding reads the initial state from
    # s_idx_to_read_indices[s] + s_idx_to_read_offset[s], the checkpoint of the
    # last accepted token. The offset is 0 without speculative decoding.
    s_idx_to_read_offset: SeqIndexed
    # Note (david): equals s_idx_to_state_indices unless mamba prefix caching
    # (align mode) resumes a sequence from the cached state block of the
    # previous block boundary while it checkpoints into a new block.
    s_idx_to_read_indices: SeqIndexed
    s_idx_to_replay_len: SeqIndexed | None
    s_idx_to_flush: SeqIndexed | None

    def get_record(
        self, p_id: int | jax.Array, idx: int
    ) -> "PackedPIdRecord | DecodeRecord":
        ...

    def replay_base(self, s_idx: jax.Array) -> jax.Array:
        ...


class SnapshotPlan(NamedTuple):
    """Destination slots and exclusive packed ends for radix checkpoints."""

    indices: jax.Array
    end: jax.Array

    def num_checkpoints(
        self, record: "PackedPIdRecord | DecodeRecord"
    ) -> jax.Array:
        """Padded decode records reuse sequence zero but never write."""
        at_end = record.r_base + record.r_size == self.end[record.s_idx]
        return ((record.r_size > 0) & at_end).astype(jnp.int32)


@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True)
class DecodeSeqRefs:
    """The caller's per-sequence arrays, as the BATCHED kernel reads them.

    The kernel derives its records from these (DecodeMetadataRef) instead of
    taking tile records built by XLA before the call, covering both
    conventional decode/verify and ReplaySSM.
    """

    seq_lens: jax.Array
    query_start_loc: jax.Array
    state_indices: jax.Array
    read_offsets: jax.Array | None
    read_indices: jax.Array
    distribution: jax.Array
    replay_lens: jax.Array | None = None
    snapshots: SnapshotPlan | None = None


@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True)
class PerSeqRefs:
    """The caller's per-sequence arrays, as the PER_SEQ kernel reads them.

    The kernel builds its SMEM tile records from these only when prefill or
    mixed sequences are present (distribution[0] < distribution[2]), avoiding
    all XLA metadata gather/scatter work on decode-only batches.
    """

    seq_lens: jax.Array
    query_start_loc: jax.Array
    state_indices: jax.Array
    read_indices: jax.Array
    distribution: jax.Array
    snapshots: SnapshotPlan | None = None


@dataclasses.dataclass(frozen=True)
class DecodeRecord:
    """A PackedPIdRecord's fields, computed instead of unpacked."""

    r_base: jax.Array
    s_idx: jax.Array
    r_size: jax.Array
    is_first_tile: jax.Array
    is_last_tile: jax.Array


@dataclasses.dataclass(frozen=True)
class _Derived:
    """An SMEM-array-like view whose element s is fn(s)."""

    fn: Callable[[jax.Array], jax.Array]

    def __getitem__(self, idx: jax.Array) -> jax.Array:
        return self.fn(idx)


def _has_initial_state(
    seq_lens: SeqIndexed, query_start_loc: SeqIndexed, s_idx: jax.Array
) -> jax.Array:
    """Whether the sequence holds tokens before this call's query tokens."""
    query_len = query_start_loc[s_idx + 1] - query_start_loc[s_idx]
    return seq_lens[s_idx] - query_len > 0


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
    slot must receive the whole state). Elementwise, so the kernel applies it
    to one sequence's scalars and the wrapper to whole arrays.
    """
    replay_len = jnp.where(has_initial_state, replay_lens, 0).astype(jnp.int32)
    is_flush = (
        (replay_len + query_lens > replay_window)
        | jnp.logical_not(has_initial_state)
        | (read_indices != state_indices)
    )
    return replay_len, is_flush


class DecodeMetadataRef:
    """MetadataRef of a BATCHED call, derived in-kernel from DecodeSeqRefs.

    Record idx of tile p_id is sequence p_id * records_per_tile + idx and
    covers that sequence's query tokens. Supports both standard decode/verify
    and ReplaySSM.
    """

    def __init__(self, refs: DecodeSeqRefs, cfg: config.KDAConfig):
        self.refs = refs
        self.records_per_tile = cfg.seq_tile_size
        qsl, seq_lens = refs.query_start_loc, refs.seq_lens
        self.num_tiles = _Derived(
            lambda _: (refs.distribution[0] + self.records_per_tile - 1)
            // self.records_per_tile
        )
        self.s_idx_has_initial_state = _Derived(
            lambda s: _has_initial_state(seq_lens, qsl, s)
        )
        self.s_idx_to_state_indices = refs.state_indices
        self.s_idx_to_read_offset = (
            _Derived(lambda _: jnp.int32(0))
            if refs.read_offsets is None
            else refs.read_offsets
        )
        self.s_idx_to_read_indices = refs.read_indices
        if refs.replay_lens is None:
            self.s_idx_to_replay_len = None
            self.s_idx_to_flush = None
        else:

            def _replay_step(s: jax.Array) -> tuple[jax.Array, jax.Array]:
                return plan_replay_step(
                    refs.replay_lens[s],
                    qsl[s + 1] - qsl[s],
                    self.s_idx_has_initial_state[s],
                    refs.read_indices[s],
                    refs.state_indices[s],
                    cfg.replay_window,
                )

            self.s_idx_to_replay_len = _Derived(lambda s: _replay_step(s)[0])
            self.s_idx_to_flush = _Derived(
                lambda s: _replay_step(s)[1].astype(jnp.int32)
            )

    def get_record(self, p_id: int | jax.Array, idx: int) -> DecodeRecord:
        qsl = self.refs.query_start_loc
        seq = p_id * self.records_per_tile + idx
        valid = seq < self.refs.distribution[0]
        s_idx = jnp.where(valid, seq, 0)
        r_size = jnp.where(valid, qsl[s_idx + 1] - qsl[s_idx], 0)
        return DecodeRecord(qsl[s_idx], s_idx, r_size, valid, valid)

    def replay_base(self, s_idx: jax.Array) -> jax.Array:
        """Record row the sequence's new tokens are written from."""
        return jnp.where(
            self.s_idx_to_flush[s_idx] != 0, 0, self.s_idx_to_replay_len[s_idx]
        )


class PerSeqMetadataRef:
    """MetadataRef of a PER_SEQ call, built in SMEM inside outer_kernel."""

    s_idx_to_replay_len = None
    s_idx_to_flush = None
    records_per_tile = 1

    def __init__(
        self,
        refs: PerSeqRefs,
        records_buf: jax.Ref,
        num_tiles_buf: jax.Ref,
    ):
        self.refs = refs
        self.records = records_buf
        self.num_tiles = _Derived(lambda _: num_tiles_buf[0])
        qsl, seq_lens = refs.query_start_loc, refs.seq_lens
        self.s_idx_has_initial_state = _Derived(
            lambda s: _has_initial_state(seq_lens, qsl, s)
        )
        self.s_idx_to_state_indices = refs.state_indices
        self.s_idx_to_read_offset = _Derived(lambda _: jnp.int32(0))
        self.s_idx_to_read_indices = refs.read_indices

    def get_record(self, p_id: int | jax.Array, idx: int) -> PackedPIdRecord:
        del idx
        return PackedPIdRecord(
            records=self.records,
            offset=p_id * PackedPIdRecord.STRUCT_SIZE,
        )


def validate_per_seq_packed_limits(num_seqs: int, tile_size: int) -> None:
    """Validate that PER_SEQ metadata fields fit in PackedPIdRecord."""
    if num_seqs > PackedPIdRecord.MAX_SEQS:
        raise ValueError(
            f"Number of sequences ({num_seqs}) exceeds"
            f" PackedPIdRecord limit ({PackedPIdRecord.MAX_SEQS})."
        )
    if tile_size > PackedPIdRecord.R_SIZE_MASK:
        raise ValueError(
            f"Tile size ({tile_size}) exceeds PackedPIdRecord limit"
            f" ({PackedPIdRecord.R_SIZE_MASK})."
        )


def build_per_seq_metadata(
    refs: PerSeqRefs,
    records_buf: jax.Ref,
    num_tiles_buf: jax.Ref,
    cfg: config.KDAConfig,
) -> PerSeqMetadataRef:
    """Populate PER_SEQ tile records in SMEM using scalar loops only when
    prefill or mixed sequences exist."""
    validate_per_seq_packed_limits(refs.seq_lens.shape[0], cfg.chunk_size)
    start_seq = refs.distribution[0]
    end_seq = refs.distribution[2]
    align = config.SUBLANE_ALIGN
    chunk = cfg.chunk_size
    num_tiles_buf[0] = jnp.int32(0)
    records_buf[0] = jnp.int32(0)
    records_buf[1] = jnp.int32(0)

    @pl.when(start_seq < end_seq)
    def _fill_records():
        def _seq_body(s, tile_cursor):
            seq_start = refs.query_start_loc[s]
            seq_end = refs.query_start_loc[s + 1]
            qlen = seq_end - seq_start
            delta = seq_start & (align - 1)
            seq_base = seq_start - delta
            n_tiles = jnp.where(
                qlen > 0, (qlen + delta + chunk - 1) // chunk, 0
            )
            if refs.snapshots is not None:
                end = refs.snapshots.end[s]
                offset = end - seq_base
                split = (
                    (seq_start < end) & (end < seq_end) & (offset % chunk != 0)
                )
                split_tile = jnp.where(split, offset // chunk, n_tiles)
                n_tiles += split.astype(jnp.int32)

            def _tile_body(t, p):
                # Both pieces of a cut tile use its original aligned DMA
                # window. Only the sequence boundaries reset or commit state.
                grid = t
                if refs.snapshots is not None:
                    grid = t - (t > split_tile).astype(jnp.int32)
                r_base = jnp.maximum(seq_base + grid * chunk, seq_start)
                r_end = jnp.minimum(seq_base + (grid + 1) * chunk, seq_end)
                if refs.snapshots is not None:
                    r_base = jnp.where(t == split_tile + 1, end, r_base)
                    r_end = jnp.where(t == split_tile, end, r_end)
                r_size = jnp.maximum(r_end - r_base, 0)
                is_first = (t == 0).astype(jnp.int32)
                is_last = (t == n_tiles - 1).astype(jnp.int32)
                word = (
                    (s << PackedPIdRecord.S_IDX_SHIFT)
                    | (r_size << PackedPIdRecord.R_SIZE_SHIFT)
                    | (is_last << PackedPIdRecord.LAST_TILE_SHIFT)
                    | (is_first << PackedPIdRecord.FIRST_TILE_SHIFT)
                )
                offset = p * PackedPIdRecord.STRUCT_SIZE
                records_buf[offset] = r_base
                records_buf[offset + 1] = word
                return p + 1

            return jax.lax.fori_loop(0, n_tiles, _tile_body, tile_cursor)

        total_tiles = jax.lax.fori_loop(
            start_seq, end_seq, _seq_body, jnp.int32(0)
        )
        num_tiles_buf[0] = total_tiles

    return PerSeqMetadataRef(refs, records_buf, num_tiles_buf)


def aligned_window(
    r_base: jax.Array, r_size: jax.Array
) -> tuple[jax.Array, jax.Array]:
    """Base and size of the smallest SUBLANE_ALIGN-aligned row window covering
    [r_base, r_base + r_size)."""
    # Note (david): the token axis of a native [batch, dim] array is its tiled
    # second-minor dimension, so Mosaic rejects any DMA whose offset or size it
    # cannot prove to be a sublane-tile multiple, which a ragged per-sequence
    # transfer never is. The window never leaves the tile-padded allocation: it
    # ends at ceil((r_base + r_size) / align) * align
    # <= ceil(batch / align) * align.
    align = config.SUBLANE_ALIGN
    delta = r_base & (align - 1)
    window_base = pl.multiple_of(r_base - delta, align)
    window_rows = pl.multiple_of(pl.cdiv(delta + r_size, align) * align, align)
    return window_base, window_rows


def wait_row_dma(buf_ref: jax.Ref, num_rows: jax.Array, sem: jax.Ref) -> None:
    # Note (david): a DMA semaphore counts bytes, so one wait sized to the sum
    # of a tile's transfers covers all of them. The self-copy descriptor is
    # never executed; with bounds checks disabled it may nominally exceed the
    # window row.
    wait_ref = buf_ref.at[0, pl.ds(0, num_rows)]
    pltpu.make_async_copy(wait_ref, wait_ref, sem).wait()


def qkv_copy(
    hbm_ref: jax.Ref,
    buf_ref: jax.Ref,
    sem: jax.Ref,
    p_id: int | jax.Array,
    metadata_ref: MetadataRef,
    cfg: config.KDAConfig,
):
    """The one DMA that fetches the tile's rows of a native [batch, dim]
    input, widened to their aligned window, the output's (out_window)."""
    window_base, window_rows, _, _ = out_window(p_id, metadata_ref, cfg)
    return pltpu.make_async_copy(
        hbm_ref.at[pl.ds(window_base, window_rows)],
        buf_ref.at[0, pl.ds(0, window_rows)],
        sem,
    )


def start_qkv_in(
    hbm_ref: jax.Ref,
    buf_ref: jax.Ref,
    sem: jax.Ref,
    p_id: int | jax.Array,
    metadata_ref: MetadataRef,
    cfg: config.KDAConfig,
) -> None:
    """Fetch the tile's rows of a native [batch, dim] input, widened to their
    aligned window.

    The tile's records are consecutive rows, so record idx's first row lands
    at row r_base - window_base of the block, and rows outside the records
    are not the tile's.
    """
    qkv_copy(hbm_ref, buf_ref, sem, p_id, metadata_ref, cfg).start()


def wait_qkv_in(
    hbm_ref: jax.Ref,
    buf_ref: jax.Ref,
    sem: jax.Ref,
    p_id: int | jax.Array,
    metadata_ref: MetadataRef,
    cfg: config.KDAConfig,
) -> None:
    # Note (david): the copy is waited on with its own descriptor, not
    # wait_row_dma sized to its rows. These rows are the block's tiled axis,
    # and where Mosaic tiles the block 16 rows deep (v7x, e.g. a verify
    # window's 16-row block) a self-copy of another size left the semaphore
    # nonzero at kernel exit and halted the core. A copy's own descriptor
    # takes back exactly what it added.
    qkv_copy(hbm_ref, buf_ref, sem, p_id, metadata_ref, cfg).wait()


def start_compact_in(
    hbm_ref: jax.Ref,
    buf_ref: jax.Ref,
    sem: jax.Ref,
    p_id: int | jax.Array,
    metadata_ref: MetadataRef,
    cfg: config.KDAConfig,
) -> None:
    """Fetch each record's rows of a compact [batch, 1, heads] input (b)."""
    for idx in range(cfg.seq_tile_size):
        record = metadata_ref.get_record(p_id, idx)
        # Note (david): the compact token axis is untiled, so the window needs
        # no tail rounding and never leaves the batch. PER_SEQ starts it at the
        # qkv block's aligned row, so row r of b gates block row r.
        if cfg.mode == config.KDAMode.PER_SEQ:
            delta = record.r_base & (config.SUBLANE_ALIGN - 1)
            window_base = record.r_base - delta
            window_rows = delta + record.r_size
        else:
            window_base = record.r_base
            window_rows = record.r_size
        pltpu.make_async_copy(
            hbm_ref.at[pl.ds(window_base, window_rows)],
            buf_ref.at[idx, pl.ds(0, window_rows)],
            sem,
        ).start()


def wait_compact_in(
    buf_ref: jax.Ref,
    sem: jax.Ref,
    p_id: int | jax.Array,
    metadata_ref: MetadataRef,
    cfg: config.KDAConfig,
) -> None:
    """Wait for a tile's compact transfers (b)."""
    num_rows = 0
    for idx in range(cfg.seq_tile_size):
        record = metadata_ref.get_record(p_id, idx)
        if cfg.mode == config.KDAMode.PER_SEQ:
            delta = record.r_base & (config.SUBLANE_ALIGN - 1)
            num_rows += delta + record.r_size
        else:
            num_rows += record.r_size
    wait_row_dma(buf_ref, num_rows, sem)


def out_window(
    p_id: int | jax.Array, metadata_ref: MetadataRef, cfg: config.KDAConfig
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """The tile's aligned output window: (hbm base, dma rows, delta, used rows).

    A tile's records are always consecutive batch rows (PER_SEQ: successive
    tiles of one sequence; BATCHED: successive sequences, padded records with
    r_size 0), so they form one window starting at the aligned first row, with
    the tile's own first row at delta. The head rows [base, base + delta)
    belong to the previous tile and are blended in from its still-resident ring
    slot; the rows past used are zeroed in the stage and the next tile's window
    overwrites them, since output DMAs issue in tile order on one stream.
    """
    first_row = metadata_ref.get_record(p_id, 0).r_base
    tile_rows = 0
    for idx in range(cfg.seq_tile_size):
        tile_rows += metadata_ref.get_record(p_id, idx).r_size
    window_base, window_rows = aligned_window(first_row, tile_rows)
    delta = first_row & (config.SUBLANE_ALIGN - 1)
    return window_base, window_rows, delta, delta + tile_rows


def out_copy(
    hbm_ref: jax.Ref,
    buf_ref: jax.Ref,
    sem: jax.Ref,
    p_id: int | jax.Array,
    metadata_ref: MetadataRef,
    cfg: config.KDAConfig,
):
    """The one DMA that writes the tile's whole aligned output window."""
    window_base, window_rows, _, _ = out_window(p_id, metadata_ref, cfg)
    return pltpu.make_async_copy(
        buf_ref.at[pl.ds(0, window_rows)],
        hbm_ref.at[pl.ds(window_base, window_rows)],
        sem,
    )


def start_out(
    hbm_ref: jax.Ref,
    buf_ref: jax.Ref,
    sem: jax.Ref,
    p_id: int | jax.Array,
    metadata_ref: MetadataRef,
    cfg: config.KDAConfig,
) -> None:
    out_copy(hbm_ref, buf_ref, sem, p_id, metadata_ref, cfg).start()


def wait_out(
    hbm_ref: jax.Ref,
    buf_ref: jax.Ref,
    sem: jax.Ref,
    p_id: int | jax.Array,
    metadata_ref: MetadataRef,
    cfg: config.KDAConfig,
) -> None:
    # Note (david): waited on with its own descriptor, for the reason
    # wait_qkv_in gives: the stage's rows are its tiled axis.
    out_copy(hbm_ref, buf_ref, sem, p_id, metadata_ref, cfg).wait()


def reads_state(
    record: PackedPIdRecord, metadata_ref: MetadataRef, only_flushing: bool
) -> jax.Array:
    """Whether the record's sequence fetches its initial state: on its first
    tile, if it has one, and with only_flushing only if it flushes."""
    s_idx = record.s_idx
    should_read = jnp.logical_and(
        record.is_first_tile, metadata_ref.s_idx_has_initial_state[s_idx]
    )
    if only_flushing:
        return jnp.logical_and(
            should_read, metadata_ref.s_idx_to_flush[s_idx] != 0
        )
    else:
        return should_read


def start_state_in(
    hbm_ref: jax.Ref,
    buf_ref: jax.Ref,
    sem: jax.Ref,
    p_id: int | jax.Array,
    metadata_ref: MetadataRef,
    cfg: config.KDAConfig,
    apply_read_offset: bool = True,
    only_flushing: bool = False,
    plane: int | None = None,
) -> None:
    """Fetch each sequence's initial checkpoint into window position 0.

    Only a sequence's first tile reads, and only if it has an initial state.
    A replay checkpoint has a single slot, so it ignores the read offset.
    plane picks one plane of a split checkpoint; with only_flushing only the
    flushing sequences read.
    """
    for idx in range(cfg.seq_tile_size):
        record = metadata_ref.get_record(p_id, idx)
        s_idx = record.s_idx
        if apply_read_offset:
            read_slot = (
                metadata_ref.s_idx_to_read_indices[s_idx]
                + metadata_ref.s_idx_to_read_offset[s_idx]
            )
        else:
            read_slot = metadata_ref.s_idx_to_read_indices[s_idx]
        num_states = jnp.where(
            reads_state(record, metadata_ref, only_flushing), 1, 0
        )
        if plane is None:
            state_ref = hbm_ref.at[pl.ds(read_slot, num_states)]
        else:
            state_ref = hbm_ref.at[pl.ds(read_slot, num_states), plane]
        pltpu.make_async_copy(
            state_ref,
            buf_ref.at[idx, pl.ds(0, num_states)],
            sem,
        ).start()


def wait_state_in(
    buf_ref: jax.Ref,
    sem: jax.Ref,
    p_id: int | jax.Array,
    metadata_ref: MetadataRef,
    cfg: config.KDAConfig,
    only_flushing: bool = False,
) -> None:
    num_states = 0
    for idx in range(cfg.seq_tile_size):
        record = metadata_ref.get_record(p_id, idx)
        num_states += jnp.where(
            reads_state(record, metadata_ref, only_flushing), 1, 0
        )
    wait_row_dma(buf_ref, num_states, sem)


def _state_writes(slot, count, record, snapshots):
    """An end at the final token writes both slots from the same buffer."""
    writes = [(slot, count)]
    if snapshots is not None:
        writes.append(
            (snapshots.indices[record.s_idx], snapshots.num_checkpoints(record))
        )
    return writes


def start_state_out_seq(
    hbm_ref: jax.Ref,
    buf_ref: jax.Ref,
    sem: jax.Ref,
    p_id: int | jax.Array,
    idx: int | jax.Array,
    metadata_ref: MetadataRef,
    cfg: config.KDAConfig,
) -> None:
    """Start sequence idx's state-out DMA (checkpoints [0, num_states))."""
    record = metadata_ref.get_record(p_id, idx)
    write_slot = metadata_ref.s_idx_to_state_indices[record.s_idx]
    # Note (david): r_size never exceeds window_size for windowed
    # sequences; the clamp is for PER_SEQ tiles, which hold many tokens but
    # keep only the final state.
    num_ckpts = jnp.minimum(record.r_size, cfg.window_size)
    num_states = jnp.where(record.is_last_tile, num_ckpts, 0)
    for slot, count in _state_writes(
        write_slot, num_states, record, metadata_ref.refs.snapshots
    ):
        pltpu.make_async_copy(
            buf_ref.at[idx, pl.ds(0, count)],
            hbm_ref.at[pl.ds(slot, count)],
            sem,
        ).start()


def start_state_out(
    hbm_ref: jax.Ref,
    buf_ref: jax.Ref,
    sem: jax.Ref,
    p_id: int | jax.Array,
    metadata_ref: MetadataRef,
    cfg: config.KDAConfig,
) -> None:
    """Write active states and any radix snapshot ending on this tile."""
    for idx in range(cfg.seq_tile_size):
        start_state_out_seq(hbm_ref, buf_ref, sem, p_id, idx, metadata_ref, cfg)


def wait_state_out(
    buf_ref: jax.Ref,
    sem: jax.Ref,
    p_id: int | jax.Array,
    metadata_ref: MetadataRef,
    cfg: config.KDAConfig,
) -> None:
    num_states = 0
    for idx in range(cfg.seq_tile_size):
        record = metadata_ref.get_record(p_id, idx)
        num_ckpts = jnp.minimum(record.r_size, cfg.window_size)
        num_states += jnp.where(record.is_last_tile, num_ckpts, 0)
        if metadata_ref.refs.snapshots is not None:
            num_states += metadata_ref.refs.snapshots.num_checkpoints(record)
    wait_row_dma(buf_ref, num_states, sem)


# Note (david): the conv state cache arrives as its [prev_kernel_size,
# num_slots, dim_size] view, whose slot axis is tiled. Mosaic rejects a traced
# row count there, so each conv checkpoint moves as its own pl.when-guarded
# DMA, waited on with its own descriptor.
# Note: a slot-major [num_slots, prev_kernel_size, 1, dim_size] pool
# (cfg.conv_slot_major) holds each of a checkpoint's rows as its own (1, 128)
# tiled row, so the checkpoint moves as prev_kernel_size row DMAs into the
# rows of its [prev_kernel_size, dim_size] VMEM slot.


def _conv_rows(hbm_ref, slot, vmem_ref, cfg):
    """(HBM, VMEM) ref pairs that move one conv checkpoint: its whole
    [prev_kernel_size, dim_size] slot of a slot-minor cache, or each row of a
    slot-major pool's slot."""
    if not cfg.conv_slot_major:
        return [(hbm_ref.at[:, slot], vmem_ref)]
    return [
        (hbm_ref.at[slot, row], vmem_ref.at[pl.ds(row, 1)])
        for row in range(cfg.prev_kernel_size)
    ]


def conv_in_copies(
    hbm_ref: jax.Ref,
    buf_ref: jax.Ref,
    sem: jax.Ref,
    p_id: int | jax.Array,
    metadata_ref: MetadataRef,
    cfg: config.KDAConfig,
):
    """(is_read, DMA) per sequence: its initial conv state from
    read_indices[s] + read_offset[s] into window position 0, read on its first
    tile if it has an initial state, as start_state_in."""
    copies = []
    for idx in range(cfg.seq_tile_size):
        record = metadata_ref.get_record(p_id, idx)
        s_idx = record.s_idx
        read_slot = (
            metadata_ref.s_idx_to_read_indices[s_idx]
            + metadata_ref.s_idx_to_read_offset[s_idx]
        )
        is_read = jnp.logical_and(
            record.is_first_tile, metadata_ref.s_idx_has_initial_state[s_idx]
        )
        for src, dst in _conv_rows(hbm_ref, read_slot, buf_ref.at[idx, 0], cfg):
            copies.append((is_read, pltpu.make_async_copy(src, dst, sem)))
    return copies


def start_conv_in(
    hbm_ref: jax.Ref,
    buf_ref: jax.Ref,
    sem: jax.Ref,
    p_id: int | jax.Array,
    metadata_ref: MetadataRef,
    cfg: config.KDAConfig,
) -> None:
    for is_read, copy in conv_in_copies(
        hbm_ref, buf_ref, sem, p_id, metadata_ref, cfg
    ):
        pl.when(is_read)(copy.start)


def wait_conv_in(
    hbm_ref: jax.Ref,
    buf_ref: jax.Ref,
    sem: jax.Ref,
    p_id: int | jax.Array,
    metadata_ref: MetadataRef,
    cfg: config.KDAConfig,
) -> None:
    for is_read, copy in conv_in_copies(
        hbm_ref, buf_ref, sem, p_id, metadata_ref, cfg
    ):
        pl.when(is_read)(copy.wait)


def conv_out_copies(
    hbm_ref: jax.Ref,
    buf_ref: jax.Ref,
    sem: jax.Ref,
    p_id: int | jax.Array,
    metadata_ref: MetadataRef,
    cfg: config.KDAConfig,
):
    """Conv checkpoints for the same destinations as start_state_out."""
    copies = []
    for idx in range(cfg.seq_tile_size):
        record = metadata_ref.get_record(p_id, idx)
        write_slot = metadata_ref.s_idx_to_state_indices[record.s_idx]
        num_ckpts = jnp.where(
            record.is_last_tile, jnp.minimum(record.r_size, cfg.window_size), 0
        )
        for slot, count in _state_writes(
            write_slot, num_ckpts, record, metadata_ref.refs.snapshots
        ):
            for pos in range(cfg.window_size):
                for dst, src in _conv_rows(
                    hbm_ref, slot + pos, buf_ref.at[idx, pos], cfg
                ):
                    copies.append(
                        (pos < count, pltpu.make_async_copy(src, dst, sem))
                    )
    return copies


def start_conv_out(
    hbm_ref: jax.Ref,
    buf_ref: jax.Ref,
    sem: jax.Ref,
    p_id: int | jax.Array,
    metadata_ref: MetadataRef,
    cfg: config.KDAConfig,
) -> None:
    for is_written, copy in conv_out_copies(
        hbm_ref, buf_ref, sem, p_id, metadata_ref, cfg
    ):
        pl.when(is_written)(copy.start)


def wait_conv_out(
    hbm_ref: jax.Ref,
    buf_ref: jax.Ref,
    sem: jax.Ref,
    p_id: int | jax.Array,
    metadata_ref: MetadataRef,
    cfg: config.KDAConfig,
) -> None:
    for is_written, copy in conv_out_copies(
        hbm_ref, buf_ref, sem, p_id, metadata_ref, cfg
    ):
        pl.when(is_written)(copy.wait)


def replay_in_copy(
    hbm_ref: jax.Ref,
    buf_ref: jax.Ref,
    sem: jax.Ref,
    p_id: int | jax.Array,
    idx: int,
    metadata_ref: MetadataRef,
):
    """The DMA that fetches record idx's committed replay rows, rounded up to
    whole SUBLANE_ALIGN-row tiles; none on a padded record."""
    record = metadata_ref.get_record(p_id, idx)
    s_idx = record.s_idx
    align = config.SUBLANE_ALIGN
    num_rows = jnp.where(
        record.is_first_tile,
        pl.cdiv(metadata_ref.s_idx_to_replay_len[s_idx], align) * align,
        0,
    )
    num_rows = pl.multiple_of(num_rows, align)
    read_slot = metadata_ref.s_idx_to_read_indices[s_idx]
    return pltpu.make_async_copy(
        hbm_ref.at[read_slot, pl.ds(0, num_rows)],
        buf_ref.at[idx, pl.ds(0, num_rows)],
        sem,
    )


def start_replay_in(
    hbm_ref: jax.Ref,
    buf_ref: jax.Ref,
    sem: jax.Ref,
    p_id: int | jax.Array,
    metadata_ref: MetadataRef,
    cfg: config.KDAConfig,
) -> None:
    for idx in range(cfg.seq_tile_size):
        replay_in_copy(hbm_ref, buf_ref, sem, p_id, idx, metadata_ref).start()


def wait_replay_in(
    hbm_ref: jax.Ref,
    buf_ref: jax.Ref,
    sem: jax.Ref,
    p_id: int | jax.Array,
    metadata_ref: MetadataRef,
    cfg: config.KDAConfig,
) -> None:
    # For f32 buffers (8-row tile height on all TPU generations), every
    # SUBLANE_ALIGN-rounded transfer is whole tiles, so one byte-counting wait
    # covers the whole tile; bf16 buffers on v7x tile 16 rows deep and wait per
    # copy descriptor.
    if buf_ref.dtype == jnp.float32:
        align = config.SUBLANE_ALIGN
        total_rows = jnp.int32(0)
        for idx in range(cfg.seq_tile_size):
            record = metadata_ref.get_record(p_id, idx)
            num_rows = jnp.where(
                record.is_first_tile,
                pl.cdiv(metadata_ref.s_idx_to_replay_len[record.s_idx], align)
                * align,
                0,
            )
            total_rows = total_rows + num_rows
        wait_row_dma(buf_ref, pl.multiple_of(total_rows, align), sem)
        return
    for idx in range(cfg.seq_tile_size):
        replay_in_copy(hbm_ref, buf_ref, sem, p_id, idx, metadata_ref).wait()


def replay_out_copy(
    hbm_ref: jax.Ref,
    buf_ref: jax.Ref,
    sem: jax.Ref,
    p_id: int | jax.Array,
    idx: int,
    metadata_ref: MetadataRef,
):
    """The DMA that writes the aligned row window holding record idx's new
    records [base, base + r_size); none on a padded record.

    The window's rows before base are committed records the step read, and
    its rows past base + r_size are never read again.
    """
    record = metadata_ref.get_record(p_id, idx)
    base = metadata_ref.replay_base(record.s_idx)
    window_base, window_rows = aligned_window(base, record.r_size)
    window_rows = jnp.where(record.is_last_tile, window_rows, 0)
    write_slot = metadata_ref.s_idx_to_state_indices[record.s_idx]
    return pltpu.make_async_copy(
        buf_ref.at[idx, pl.ds(window_base, window_rows)],
        hbm_ref.at[write_slot, pl.ds(window_base, window_rows)],
        sem,
    )


def start_replay_out(
    hbm_ref: jax.Ref,
    buf_ref: jax.Ref,
    sem: jax.Ref,
    p_id: int | jax.Array,
    metadata_ref: MetadataRef,
    cfg: config.KDAConfig,
) -> None:
    for idx in range(cfg.seq_tile_size):
        replay_out_copy(hbm_ref, buf_ref, sem, p_id, idx, metadata_ref).start()


def wait_replay_out(
    hbm_ref: jax.Ref,
    buf_ref: jax.Ref,
    sem: jax.Ref,
    p_id: int | jax.Array,
    metadata_ref: MetadataRef,
    cfg: config.KDAConfig,
) -> None:
    if buf_ref.dtype == jnp.float32:
        align = config.SUBLANE_ALIGN
        total_rows = jnp.int32(0)
        for idx in range(cfg.seq_tile_size):
            record = metadata_ref.get_record(p_id, idx)
            base = metadata_ref.replay_base(record.s_idx)
            _, window_rows = aligned_window(base, record.r_size)
            total_rows = total_rows + jnp.where(
                record.is_last_tile, window_rows, 0
            )
        wait_row_dma(buf_ref, pl.multiple_of(total_rows, align), sem)
        return
    for idx in range(cfg.seq_tile_size):
        replay_out_copy(hbm_ref, buf_ref, sem, p_id, idx, metadata_ref).wait()


def num_flushed_ckpts(
    record: PackedPIdRecord, metadata_ref: MetadataRef
) -> jax.Array:
    is_flush = metadata_ref.s_idx_to_flush[record.s_idx] != 0
    return jnp.where(jnp.logical_and(record.is_last_tile, is_flush), 1, 0)


def wait_flushed_ckpt_in(
    buf_ref: jax.Ref,
    sem: jax.Ref,
    p_id: int | jax.Array,
    idx: int,
    metadata_ref: MetadataRef,
    cfg: config.KDAConfig,
) -> None:
    """Wait, before record idx's flush reads its checkpoint's lo plane, for
    the tile's lo plane reads (start_state_in with only_flushing)."""
    # Note (david): the reads share one byte-counting semaphore, so a wait
    # sized to one record's read could return on another record's bytes; the
    # tile's first reading record waits for all of them.
    reads = [
        reads_state(
            metadata_ref.get_record(p_id, prev),
            metadata_ref,
            only_flushing=True,
        )
        for prev in range(idx + 1)
    ]
    is_first_read = reads[idx]
    for prev_reads in reads[:idx]:
        is_first_read = jnp.logical_and(
            is_first_read, jnp.logical_not(prev_reads)
        )

    @pl.when(is_first_read)
    def _wait():
        wait_state_in(buf_ref, sem, p_id, metadata_ref, cfg, only_flushing=True)


def start_flushed_ckpt_out(
    hbm_ref: jax.Ref,
    buf_ref: jax.Ref,
    sem: jax.Ref,
    p_id: int | jax.Array,
    idx: int,
    metadata_ref: MetadataRef,
) -> None:
    """Write record idx's new checkpoint to state_indices[s] if its sequence
    flushes; none on a padded record."""
    record = metadata_ref.get_record(p_id, idx)
    write_slot = metadata_ref.s_idx_to_state_indices[record.s_idx]
    num_states = num_flushed_ckpts(record, metadata_ref)
    pltpu.make_async_copy(
        buf_ref.at[idx, pl.ds(0, num_states)],
        hbm_ref.at[pl.ds(write_slot, num_states)],
        sem,
    ).start()


def wait_ckpt_out(
    buf_ref: jax.Ref,
    sem: jax.Ref,
    p_id: int | jax.Array,
    metadata_ref: MetadataRef,
    cfg: config.KDAConfig,
) -> None:
    num_states = 0
    for idx in range(cfg.seq_tile_size):
        record = metadata_ref.get_record(p_id, idx)
        num_states += num_flushed_ckpts(record, metadata_ref)
    wait_row_dma(buf_ref, num_states, sem)
