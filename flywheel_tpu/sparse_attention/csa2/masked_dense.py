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

"""Masked-dense CSA2 attention: a request whose tokens see few records
attends them read straight from its record pages, the tokens of a step
sharing one tile of them, each token masked to its selection by a bitmap
the SparseCore builds. A call that returns its gathered records writes each
token's tile and masked scales as its gathered rows, which a later layer's
call attends as a sparse token's.
"""

import functools

import jax
import jax.numpy as jnp
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu, tpu_sc as plsc

from flywheel_tpu.core.tpu import NUM_LANES, NUM_SUBLANES
from flywheel_tpu.sparse_attention.common.gather import sparse_core_mesh
from flywheel_tpu.sparse_attention.csa2.kernels.schedule import RECORD_SLOTS

# The bitmap row length of a token that needs no bitmap.
NO_BITMAP = -1
LANE_SHIFT = NUM_LANES.bit_length() - 1
TILE_BITMAP_ROWS = NUM_SUBLANES
TILE_CHUNK_SHIFT = (NUM_SUBLANES * NUM_LANES).bit_length() - 1
TILE_INDICES = NUM_SUBLANES * RECORD_SLOTS
NUM_BITMAP_BUFFERS = 4
BITMAP_PREFETCH_LEAD = 2
BITMAP_UNROLL = 4
SEM_INDEX = 0
SEM_WORDS = 1
NUM_BITMAP_SEMS = 2


def bitmap_total_rows(num_tokens: int) -> int:
    """Rows of a call's compact selection bitmap: 1 row per token (8x smaller
    HBM write than padded BITMAP_ROWS) with one extra NUM_SUBLANES-row guard
    tile so every unaligned 16-row TensorCore DMA stays in bounds."""
    return (pl.cdiv(num_tokens, NUM_SUBLANES) + 1) * TILE_BITMAP_ROWS


def csa2_selection_bitmap_kernel(
    indices_hbm: jax.Array,
    lengths_hbm: jax.Array,
    bitmap_hbm: jax.Array,
    index_vmem: jax.Array,
    word_vmem: jax.Array,
    length_vmem: jax.Array,
    sems: jax.Array,
    *,
    num_tiles: int,
    tiles_per_worker: int,
    num_subcores: int,
    num_lanes: int,
) -> None:
    """Builds CSA2 selection bitmaps on SparseCore in 8-token (NUM_SUBLANES)
    tile groups matching tiled_indices layout: one contiguous 4-16 KB input
    DMA (only up to ceil(max_len/128) chunks), one contiguous 32 KB output DMA
    (8x fewer output DMAs), and dynamic per-token chunk bounds with 4-slot
    ring pipelining."""
    worker = lax.axis_index("core") * num_subcores + lax.axis_index("subcore")
    first_tile = worker * tiles_per_worker
    local_tiles = jnp.clip(num_tiles - first_tile, 0, tiles_per_worker)
    lane_iota = lax.broadcasted_iota(jnp.int32, (num_lanes,), 0)
    ones = jnp.ones((num_lanes,), jnp.int32)
    zeros = jnp.zeros((num_lanes,), jnp.int32)

    def _len(tile_idx, local_r):
        return length_vmem[pl.ds(tile_idx * NUM_SUBLANES + local_r, num_lanes)][
            0
        ]

    def _tile_max_len(tile_idx):
        vec = length_vmem[pl.ds(tile_idx * NUM_SUBLANES, num_lanes)]
        return jnp.max(jnp.where(lane_iota < NUM_SUBLANES, vec, NO_BITMAP))

    def _idx_copy(tile_idx, slot, n_chunks):
        g = first_tile + tile_idx
        words = lax.shift_left(n_chunks, TILE_CHUNK_SHIFT)
        return pltpu.make_async_copy(
            indices_hbm.at[pl.ds(g * TILE_INDICES, words)],
            index_vmem.at[slot, pl.ds(0, words)],
            sems.at[SEM_INDEX, slot],
        )

    def _word_copy(tile_idx, slot):
        g = first_tile + tile_idx
        return pltpu.make_async_copy(
            word_vmem.at[slot],
            bitmap_hbm.at[pl.ds(g * TILE_BITMAP_ROWS, TILE_BITMAP_ROWS)],
            sems.at[SEM_WORDS, slot],
        )

    @pl.when(local_tiles > 0)
    def _work():
        pltpu.sync_copy(
            lengths_hbm.at[worker],
            length_vmem.at[pl.ds(0, lengths_hbm.shape[1])],
        )
        for k in range(BITMAP_PREFETCH_LEAD):

            @pl.when(k < local_tiles)
            def _prime(k=k):
                ml = _tile_max_len(k)

                @pl.when(ml > 0)
                def _start_prime():
                    nc = lax.shift_right_logical(
                        ml + (NUM_LANES - 1), LANE_SHIFT
                    )
                    _idx_copy(k, k, nc).start()

        @pl.loop(0, local_tiles)
        def _tile(t):
            slot = lax.bitwise_and(t, NUM_BITMAP_BUFFERS - 1)
            ml = _tile_max_len(t)

            @pl.when(t + BITMAP_PREFETCH_LEAD < local_tiles)
            def _prefetch():
                t_pf = t + BITMAP_PREFETCH_LEAD
                ml_pf = _tile_max_len(t_pf)

                @pl.when(ml_pf > 0)
                def _start_pf():
                    nc_pf = lax.shift_right_logical(
                        ml_pf + (NUM_LANES - 1), LANE_SHIFT
                    )
                    _idx_copy(
                        t_pf,
                        lax.bitwise_and(t_pf, NUM_BITMAP_BUFFERS - 1),
                        nc_pf,
                    ).start()

            former = t - NUM_BITMAP_BUFFERS

            @pl.when(
                (former >= 0) & (_tile_max_len(jnp.maximum(former, 0)) >= 0)
            )
            def _wait_former_words():
                _word_copy(former, slot).wait()

            @pl.when(ml > 0)
            def _wait_indices():
                nc = lax.shift_right_logical(ml + (NUM_LANES - 1), LANE_SHIFT)
                _idx_copy(t, slot, nc).wait()

            @pl.when(ml >= 0)
            def _write():
                @pl.loop(0, NUM_SUBLANES)
                def _clear_row(r):
                    @plsc.parallel_loop(
                        0, NUM_LANES // num_lanes, unroll=BITMAP_UNROLL
                    )
                    def _clear_vec(v):
                        word_vmem[slot, r, pl.ds(v * num_lanes, num_lanes)] = (
                            zeros
                        )

                @pl.when(ml > 0)
                def _scatter():
                    @pl.loop(0, NUM_SUBLANES)
                    def _tok(r):
                        length = _len(t, r)

                        @pl.when(length > 0)
                        def _do_tok():
                            row_vec = jnp.broadcast_to(r, (num_lanes,))
                            r_off = lax.shift_left(r, LANE_SHIFT)
                            n_chunks_r = lax.shift_right_logical(
                                length + (NUM_LANES - 1), LANE_SHIFT
                            )

                            @pl.loop(0, n_chunks_r)
                            def _chk(c):
                                rem = length - lax.shift_left(c, LANE_SHIFT)
                                chunk_base = (
                                    lax.shift_left(c, TILE_CHUNK_SHIFT) + r_off
                                )

                                @plsc.parallel_loop(
                                    0,
                                    NUM_LANES // num_lanes,
                                    unroll=BITMAP_UNROLL,
                                )
                                def _vec(v):
                                    idx = index_vmem[
                                        slot,
                                        pl.ds(
                                            chunk_base + v * num_lanes,
                                            num_lanes,
                                        ),
                                    ]
                                    is_kept = (
                                        lax.bitcast_convert_type(
                                            idx, jnp.uint32
                                        )
                                        < lax.bitcast_convert_type(
                                            length, jnp.uint32
                                        )
                                    ) & (v * num_lanes + lane_iota < rem)
                                    bit = lax.shift_right_logical(
                                        idx, LANE_SHIFT
                                    )
                                    plsc.addupdate_scatter(
                                        word_vmem.at[slot],
                                        [
                                            row_vec,
                                            lax.bitwise_and(idx, NUM_LANES - 1),
                                        ],
                                        lax.shift_left(ones, bit),
                                        mask=is_kept,
                                    )

                _word_copy(t, slot).start()

        for distance in range(NUM_BITMAP_BUFFERS, 0, -1):
            started = local_tiles - distance

            @pl.when(
                (started >= 0) & (_tile_max_len(jnp.maximum(started, 0)) >= 0)
            )
            def _wait_drain(started=started):
                _word_copy(
                    started, lax.bitwise_and(started, NUM_BITMAP_BUFFERS - 1)
                ).wait()


def csa2_selection_bitmap_pallas(
    tiled_topk_indices: jax.Array,
    row_lengths: jax.Array,
) -> jax.Array:
    """(bitmap_total_rows(T), NUM_LANES) int32 CSA2 selection bitmap built on
    SparseCore: row t lane l bit b (b in 0..3) flags record b * NUM_LANES + l
    of token t (RECORD_SLOTS = 512)."""
    num_tokens = row_lengths.shape[0]
    num_tiles = pl.cdiv(num_tokens, NUM_SUBLANES)
    sparse_core = pltpu.get_tpu_info().sparse_core
    num_workers = sparse_core.num_cores * sparse_core.num_subcores
    tiles_per_worker = pl.cdiv(num_tiles, num_workers)
    worker_tokens = tiles_per_worker * NUM_SUBLANES
    worker_lanes = (
        pl.cdiv(worker_tokens, sparse_core.num_lanes) * sparse_core.num_lanes
    )
    lengths = jnp.pad(
        jnp.clip(row_lengths, NO_BITMAP, RECORD_SLOTS),
        (0, num_workers * worker_tokens - num_tokens),
        constant_values=NO_BITMAP,
    ).reshape(num_workers, worker_tokens)
    lengths = jnp.pad(
        lengths,
        ((0, 0), (0, worker_lanes - worker_tokens)),
        constant_values=NO_BITMAP,
    )
    body = functools.partial(
        csa2_selection_bitmap_kernel,
        num_tiles=num_tiles,
        tiles_per_worker=tiles_per_worker,
        num_subcores=sparse_core.num_subcores,
        num_lanes=sparse_core.num_lanes,
    )
    return pl.kernel(
        body,
        out_type=jax.ShapeDtypeStruct(
            (bitmap_total_rows(num_tokens), NUM_LANES), jnp.int32
        ),
        mesh=sparse_core_mesh(),
        scratch_types=(
            pltpu.VMEM((NUM_BITMAP_BUFFERS, TILE_INDICES), jnp.int32),
            pltpu.VMEM(
                (NUM_BITMAP_BUFFERS, TILE_BITMAP_ROWS, NUM_LANES), jnp.int32
            ),
            pltpu.VMEM((worker_lanes + sparse_core.num_lanes,), jnp.int32),
            pltpu.SemaphoreType.DMA((NUM_BITMAP_SEMS, NUM_BITMAP_BUFFERS)),
        ),
        compiler_params=pltpu.CompilerParams(
            use_tc_tiling_on_sc=False,
            needs_layout_passes=False,
            disable_bounds_checks=True,
        ),
        name="csa2_selection_bitmap",
    )(tiled_topk_indices.reshape(-1), lengths)
