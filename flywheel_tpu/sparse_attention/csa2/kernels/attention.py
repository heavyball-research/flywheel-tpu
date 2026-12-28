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

"""The CSA2 attention TensorCore kernel, written with the explicit MXU
operations.

Each step attends G tokens (schedule.py). Per token and MXU, an accumulator
set of H rows holds the token's QK and another its P @ V; the two sets swap
roles every step. Step i, in program order:

- the SWA QK of step i (each tile pushed transposed, its dim half m on MXU
  m) and the P @ V of step i - 1 (the main records, value half m on MXU m,
  then the tiles);
- the SWA scores of step i pop into the softmax;
- per token: its main QK (two transposed fp8 pushes per MXU, record block m
  on MXU m), the byte transpose of step i + 1's keys, the output of step
  i - 1 and the main softmax two tokens back;
- the mask of step i + 1's tiles, and the copies that run ahead.

Without main records and with one run a step (LOGITS_PV_LAG), step i holds
the softmax of step i - 1 from its logits in VMEM, the SWA QK of step i,
whose scores pop into logits, and the P @ V and output of step i - 2.

The softmax takes one pass. Verify with main records uses an anchor of
zero, so neither stream waits for the other stream's row max. Other paths
anchor each row at the max of its sink and its SWA logits (log2 units).
In either case p = exp2(logit - anchor), P = bf16(p
* record scale) rounded once, an f32 denominator with exp2(sink - anchor),
the output normalized after P @ V by 1 / denominator, which the softmax
stores as lanes. Without main records the denominator sums the same bf16
weights as PV, plus the f32 sink term, and lies in [1, TILE_ROWS + 1].
A step with a row denominator outside [1, DEN_HIGH] is flagged. Its tokens
are recomputed after the stream with the row max over all keys (two passes).

The first lag steps (fill) run before the loop without the parts of the
steps before the first, the last step's P @ V and output (drain) after it.
The loop body holds LOOP_STEPS steps, one of each accumulator parity; its
last run skips the steps past the last.

With pages (masked-dense, one run a step), a step's tokens share one record
tile: the first RECORD_SLOTS records of its request read from its record
pages through the block table, its rows past the request's visible records
zero. Each token masks the tile to its selection: its scales are the
tile's where its selection bitmap sets the record's bit, else 0, and the
softmax runs on them as on gathered slots. With writes_keys, each token's
tile and masked scales are its gathered rows.
"""

import functools
from typing import NamedTuple

import jax
import jax.numpy as jnp
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from flywheel_tpu.core.tpu import NUM_LANES, NUM_SUBLANES
from flywheel_tpu.softmax_attention.config import LOG2E, vmem_limit_bytes
from flywheel_tpu.sparse_attention.common.utils import (
    FP8_DTYPE,
    SLAB_POSITIONS,
    bitmap_rows,
    byte_planes,
)
from flywheel_tpu.sparse_attention.csa2.kernels.schedule import (
    CHUNK_ROWS,
    HEAD_DIM,
    MXU_TILE,
    NUM_MXUS,
    ONE_RUN,
    RECORD_BLOCKS,
    RECORD_SLOTS,
    STEP_WORDS,
    SWA_WINDOW,
    TILE_CHUNKS,
    TILE_ROWS,
    TOKEN_TILES,
    Schedule,
    max_steps,
    max_tokens_per_step,
    tile_of,
    tiles_per_step,
)
from flywheel_tpu.sparse_attention.csa2.kernels.swa_tiles import (
    TABLE_BLOCK,
    SwaTiles,
    TableWindows,
    folded_swa_bias,
    folded_swa_in_window,
    swa_bias,
    swa_in_window,
    table_window,
    verify_swa_lanes,
    verify_window_origin,
    verify_window_rows,
)

# The kernel's main records: none (SWA alone), the gathered int32 words
# (byte transposed in the kernel), keys transposed before, or the words of
# the record pages (byte transposed in the kernel) as shared tiles.
MAIN_NONE = "none"
MAIN_WORDS = "words"
MAIN_KEYS = "keys"
MAIN_PAGES = "pages"
RECORD_WORDS = 128
WORD_BYTES = 4
# A token's selection bitmap rows: one slab covers a tile's records, bit k
# of lane l flagging record k * NUM_LANES + l.
BITMAP_SLABS = pl.cdiv(RECORD_SLOTS, SLAB_POSITIONS)
BITMAP_ROWS = bitmap_rows(BITMAP_SLABS)
# Each compact bitmap DMA loads two aligned NUM_SUBLANES tiles (16 rows) so
# any step of up to 8 consecutive tokens from an arbitrary start index fits.
BITMAP_TILE_ROWS = 2 * NUM_SUBLANES
SCALE_TILES = RECORD_SLOTS // NUM_LANES
SWA_LANE_TILES = TILE_ROWS // NUM_LANES
ROPE_DIM = 64
# Lanes of the output's last lane tile before its rope dims.
ROPE_LANE = NUM_LANES - ROPE_DIM
# cos_sin is copied in whole TABLE_BLOCK tiles (swa_tiles.py), each the
# [cos | sin] rows of ROPE_BLOCK_POSITIONS positions.
ROPE_BLOCK = TABLE_BLOCK
ROPE_BLOCK_POSITIONS = ROPE_BLOCK // ROPE_DIM
# The max-based anchor guarantees a denominator of at least one. With a
# zero anchor, check both limits before accepting the normalized result.
DEN_HIGH = 2.0**100
# Note (david): a sink past +-SINK_LIMIT attends as one at the limit, which
# takes a row's whole denominator, or none of it, exactly: an infinite sink
# then needs no case of its own in the softmax.
SINK_LIMIT = 2.0**100
# Note (david): the loop body's steps, the fewest the alternating
# accumulator sets allow: a longer body ran no faster and compiled longer.
LOOP_STEPS = 2
# Under three full K5 requests the pipeline costs more to fill than it saves.
SHORT_VERIFY_TOKENS = 16
# Note (david): steps from a step's QK to its P @ V. Without main records and
# with one run a step, a step's softmax runs in the next step from its logits
# in VMEM, beside that step's QK, and its P @ V a step later: measured faster
# there, and slower with two runs a step or a tile per token at 64 heads.
PV_LAG = 1
LOGITS_PV_LAG = 2
# For gathered prefill, issue the first PV block of each token in a group
# before the second blocks. Forward the last two tokens' probabilities.
PV_GROUP_TOKENS = 4
PV_FORWARD_TOKENS = 2
# Note (david): ring depths are powers of two so every slot index lowers to a
# single-cycle bitmask instead of sdivrem.u32. Prefetch leads give 2-4 full
# steps of HBM latency hiding so DMA waits never stall the VIF.
Q_LEAD = 6
KEY_SLOTS = 8
# A verify step writes its decoded keys and reads only the previous step's.
VERIFY_KEY_SLOTS = 2
WORDS_LEAD = 4
KEYS_LEAD = 6
CHUNK_LEAD = 4
SWA_CHUNK_LEAD = 5
TABLE_LEAD = 7
SWA_TABLE_LEAD = 8
TABLE_SLOTS = 8
OUT_SLOTS = 8
SWA_OUT_SLOTS = 16
# Steps from a step's writeback copies to their wait.
WRITEBACK_LAG = 2
# Note (david): with a tile per token and at most ROLLED_STEPS steps, a
# step's tile copies and masks run in loops over its real tokens: tiny calls
# stay compact, while real decode batches (T >= 32) unroll so every DMA and
# mask packs inside the MXU body with zero loop branches.
ROLLED_STEPS = 2
# Rows of the copy that primes an output slot's semaphore for its first wait.
PRIME_TOKENS = 1
MAX_SLOTS = max(
    KEY_SLOTS,
    TABLE_SLOTS,
    SWA_OUT_SLOTS,
    1 << (Q_LEAD + LOGITS_PV_LAG).bit_length(),
)
SEM_TABLE = 0
SEM_CHUNK = 1
SEM_TOKEN = 2
SEM_KEY = 3
SEM_OUT = 4
SEM_WRITEBACK = 5
SEM_PADDING = 6
SEM_RECOMPUTE = 7
SEM_REC_TABLE = 8
SEM_CHUNK_C2 = 9
NUM_SEMS = 10

# Layout of the 96-word SMEM cache/DMA-count state.
META_CUR_RAW_REQ = 0
META_CUR_RAW_FP = 1
META_CUR_RAW_SLOT = 2
META_CUR_TBL_ENTRY = 3
META_CUR_TBL_SLOT = 4
META_CUR_REC_ENTRY = 5
META_CUR_REC_SLOT = 6
META_CUR_PG_REQ = 7
META_LOADED_BASE = 8
META_RAW_SLOT_BASE = 16
META_DMA_COUNT_BASE = 24
META_TBL_SLOT_BASE = 32
META_TBL_STARTED_BASE = 40
META_REC_SLOT_BASE = 48
META_REC_STARTED_BASE = 56
META_PG_SLOT_BASE = 64
META_PG_DMA_BASE = 72
META_CUR_PG_RECS = 80
META_CUR_PG_SLOT = 81
SWA_CACHE_META_WORDS = 96


class RingConfig(NamedTuple):
    """Prefetch leads and power-of-two ring depths for one kernel mode."""

    q_lead: int
    chunk_lead: int
    table_lead: int
    out_slots: int
    q_slots: int
    swa_slots: int


class TokenTileDma(NamedTuple):
    """Per-step context for interleaved TOKEN_TILES prefetch DMAs."""

    q_view: object
    q_slot: object
    token_sem: object
    tbl_view: object
    tbl_slot: object
    chunk_idx: object
    chunk_view: object
    chunk_tbl_slot: object
    chunk_slot: object
    chunk_live: object


def pv_lag(main: str, layout: str) -> int:
    if main == MAIN_NONE or (main == MAIN_PAGES and layout == ONE_RUN):
        return LOGITS_PV_LAG
    return PV_LAG


def key_lead(main: str, layout: str) -> int:
    """Steps ahead a step's records start copying."""
    if layout == TOKEN_TILES:
        return 4
    return KEYS_LEAD if main == MAIN_KEYS else WORDS_LEAD


# Note (david): a pages step's record copies read their page ids from its
# record table window when they start, and a step waits the windows of the
# step CHUNK_LEAD ahead, so the records lead by no more than that.
if key_lead(MAIN_PAGES, ONE_RUN) > CHUNK_LEAD:
    raise ValueError(
        "The pages kernel's records lead by"
        f" {key_lead(MAIN_PAGES, ONE_RUN)} steps, past the {CHUNK_LEAD} by"
        " which their record table windows are waited: a page copy would"
        " read a table slot not yet waited."
    )


def ring_config(
    main: str, layout: str, lag: int, is_2g: bool = False
) -> RingConfig:
    """Prefetch leads and power-of-two ring depths for (main, layout, is_2g)."""
    if layout == TOKEN_TILES:
        q_lead, chunk_lead, table_lead, out_slots = 4, 5, 6, 8
    elif is_2g:
        q_lead, chunk_lead, table_lead, out_slots = 4, 4, 6, 8
    elif main == MAIN_NONE:
        q_lead, chunk_lead, table_lead, out_slots = (
            Q_LEAD,
            SWA_CHUNK_LEAD,
            SWA_TABLE_LEAD,
            SWA_OUT_SLOTS,
        )
    else:
        q_lead = 5 if (main == MAIN_PAGES and layout == ONE_RUN) else Q_LEAD
        chunk_lead, table_lead, out_slots = CHUNK_LEAD, TABLE_LEAD, OUT_SLOTS
    return RingConfig(
        q_lead=q_lead,
        chunk_lead=chunk_lead,
        table_lead=table_lead,
        out_slots=out_slots,
        q_slots=1 << (q_lead + lag).bit_length(),
        swa_slots=1 << (chunk_lead + min(lag, 2)).bit_length(),
    )


def rope_run_blocks(group: int) -> int:
    """The most ROPE_BLOCKs a run of up to group positions spans."""
    return group // ROPE_BLOCK_POSITIONS + 1


def pairs_swa_of(params: "Csa2KernelParams") -> bool:
    """True when TOKEN_TILES folds each token's <=128-row SWA window into
    128 rows and pairs two tokens per (256, 512) MXU tile, halving SWA QK
    and SWA PV MXU pushes and p_swa size."""
    return (
        params.layout == TOKEN_TILES
        and not params.has_windows
        and SWA_WINDOW <= 2 * CHUNK_ROWS
        and params.group >= 2
        and params.group % 2 == 0
        and max_steps(params.chunk_tokens, params.group, params.layout)
        > ROLLED_STEPS
    )


def is_2g_swa_of(params: "Csa2KernelParams") -> bool:
    """True when MAIN_NONE ONE_RUN packs 2*G tokens per step using two
    half-group accumulator banks with split SWA QK ping-pong."""
    return (
        params.main == MAIN_NONE
        and params.layout == ONE_RUN
        and not params.has_windows
        and params.group > max_tokens_per_step(params.num_heads)
    )


class Csa2KernelParams(NamedTuple):
    """Static parameters of one kernel call. num_heads is padded to a
    multiple of 16; chunk_tokens are the tokens from the traced first token
    the call attends; has_modes: the call takes routes and attends the
    requests of its main's mode only."""

    num_tokens: int
    num_heads: int
    group: int
    has_windows: bool
    layout: str
    main: str
    writes_keys: bool
    chunk_tokens: int
    sm_scale_log2: float
    has_previous: bool
    has_modes: bool = False
    swa_page_size: int = 0
    record_page_size: int = 0
    is_flat_q: bool = False
    caches_full_table: bool = False
    has_swa_pages: bool = True
    use_prefill_schedule: bool = False
    is_verify: bool = False


FULL_TABLE_MAX_ENTRIES = 32768


def expand_verify_rope(params: Csa2KernelParams) -> bool:
    """Move RoPE permutations out of the SWA-only verify loop."""
    return params.is_verify and params.main == MAIN_NONE


def keep_folded_swa(params: Csa2KernelParams) -> bool:
    """Keep only one 128-column weight tile across SWA-only verify steps."""
    return (
        params.is_verify
        and params.main == MAIN_NONE
        and params.num_tokens > SHORT_VERIFY_TOKENS
    )


def verify_run_rows(table, view, tokens: int, base: int = 0) -> jax.Array:
    """Align one contiguous verify run from two adjacent VMEM tiles.

    A run has at most six rows. Keep the first tile's suffix and the next
    tile's prefix, then rotate the run to sublane zero. In the last tile
    the second read repeats the first, never crossing the table boundary.
    Only the first view.count rows belong to this run. Later slots have
    independent accumulators, and are excluded from stores and replay flags.
    """
    width = NUM_SUBLANES
    first = pl.multiple_of(view.first & -width, width)
    second = pl.multiple_of(jnp.minimum(first + width, tokens - width), width)
    offset = view.first & (width - 1)
    top = table[pl.ds(first + base, width), :]
    bottom = table[pl.ds(second + base, width), :]
    lane = lax.broadcasted_iota(jnp.int32, top.shape, 0)
    joined = jnp.where(lane < offset, bottom, top)
    return pltpu.roll(joined, (-offset) & (width - 1), 0)


class PagedRecords(NamedTuple):
    """A pages call's flat record block table and each token's selection
    bitmap (BITMAP_ROWS rows of NUM_LANES)."""

    block_table: jax.Array  # (B * pages_per_seq,) int32
    bitmap: jax.Array  # (T * BITMAP_ROWS, NUM_LANES) int32


class Csa2Refs(NamedTuple):
    """The kernel's operands, outputs and scratch; None when absent."""

    first_token: jax.Array | None
    cu_q_lens: jax.Array
    kv_lens: jax.Array
    windows: jax.Array | None
    counts: jax.Array | None
    routes: jax.Array | None
    sink: jax.Array
    q: jax.Array
    cos_sin: jax.Array
    swa_cache: jax.Array
    swa_table: jax.Array
    records: jax.Array | None
    scales: jax.Array | None
    record_table: jax.Array | None
    bitmap: jax.Array | None
    out: jax.Array
    keys_out: jax.Array | None
    scales_out: jax.Array | None
    q_ring: jax.Array
    rope_ring: jax.Array
    swa_ring: jax.Array
    swa_raw: jax.Array | None
    swa_cache_meta: jax.Array | None
    table_ring: jax.Array
    p_swa: jax.Array
    inv_den: jax.Array
    out_ring: jax.Array
    zeros: jax.Array
    steps: jax.Array
    token_requests: jax.Array
    token_positions: jax.Array
    sink_rows: jax.Array
    sink_exp: jax.Array | None
    part_sum: jax.Array | None
    anchors: jax.Array | None
    flags: jax.Array | None
    prev_flag: jax.Array | None
    keys_ring: jax.Array | None
    verify_keys: tuple[jax.Array, ...] | None
    scales_ring: jax.Array | None
    token_scales: jax.Array | None
    p_main: jax.Array | None
    words_ring: jax.Array | None
    bitmap_ring: jax.Array | None
    record_table_ring: jax.Array | None
    sems: jax.Array


def grouped_pv_items(items: list) -> list:
    """Issue PV block-major within each group, preserving per-token order."""
    stride = RECORD_BLOCKS * PV_GROUP_TOKENS
    assert len(items) % RECORD_BLOCKS == 0
    return [
        items[first + token * RECORD_BLOCKS + block]
        for first in range(0, len(items), stride)
        for block in range(RECORD_BLOCKS)
        for token in range(
            min(PV_GROUP_TOKENS, (len(items) - first) // RECORD_BLOCKS)
        )
    ]


def issue(items) -> None:
    """items: (rhs0, rhs1, transpose, [(lhs0, acc0, lhs1, acc1)]) of thunks;
    an item pushes once on each MXU, the next item's pushes going ahead of
    this item's matmuls; lhs1 None reuses lhs0's value."""

    def push(index: int) -> None:
        rhs0, rhs1, transpose, _ = items[index]
        register = index % 2
        pltpu.matmul_push_rhs(rhs0(), register, 0, transpose=transpose)
        pltpu.matmul_push_rhs(rhs1(), register, 1, transpose=transpose)

    push(0)
    for index, (_, _, _, matmuls) in enumerate(items):
        if index + 1 < len(items):
            push(index + 1)
        for position, (lhs0, acc0, lhs1, acc1) in enumerate(matmuls):
            load = index % 2 if position == 0 else None
            value0 = lhs0()
            value1 = value0 if lhs1 is None else lhs1()
            pltpu.matmul_acc_lhs(acc0, value0, load_staged_rhs=load)
            pltpu.matmul_acc_lhs(acc1, value1, load_staged_rhs=load)


def rope_lanes(
    rows: jax.Array, shifts: jax.Array
) -> tuple[jax.Array, jax.Array]:
    """(cos, sin) (k, NUM_LANES) of k tokens' ROPE_BLOCK rows (k, NUM_LANES)
    that hold each token's cos_sin row [cos | sin] from lane shifts (k,
    NUM_LANES): the factors of each lane of the output's last lane tile, 1
    and 0 before the rope dims, the sin signed for the pair's first (+) and
    second (-) value."""
    count = rows.shape[0]
    padded = -(-count // NUM_SUBLANES) * NUM_SUBLANES
    rows = jnp.pad(rows, ((0, padded - count), (0, 0)))
    shifts = jnp.pad(shifts, ((0, padded - count), (0, 0)))
    lane = lax.broadcasted_iota(jnp.int32, rows.shape, 1)
    pair = jnp.maximum(lane - ROPE_LANE, 0) // 2 + shifts
    cos = jnp.take_along_axis(rows, pair, axis=1)
    sin = jnp.take_along_axis(rows, pair + ROPE_DIM // 2, axis=1)
    is_rope = lane >= ROPE_LANE
    sign = jnp.where((lane & 1) == 0, 1.0, -1.0)
    cos = jnp.where(is_rope, cos, 1.0)[:count]
    return cos, jnp.where(is_rope, sin * sign, 0.0)[:count]


def rotate_rope(tail: jax.Array, cos: jax.Array, sin: jax.Array) -> jax.Array:
    """The inverse RoPE of the output's last lane tile by a token's (1,
    NUM_LANES) rope_lanes: pair (re, im) at lanes (2 i, 2 i + 1) of its
    rope dims becomes (re c + im s, im c - re s)."""
    lane = lax.broadcasted_iota(jnp.int32, tail.shape, 1)
    partner = jnp.take_along_axis(tail, lane ^ 1, axis=1)
    return tail * cos + partner * sin


def lane_tiles(lanes: jax.Array, count: int) -> jax.Array:
    """(rows, count * NUM_LANES): count copies of (rows, NUM_LANES) lanes."""
    return jnp.concatenate([lanes] * count, axis=1)


def exp2_in_lane0(logits: jax.Array) -> jax.Array:
    """exp2 of (rows, NUM_LANES) lanes that repeat a row's value, kept in
    lane 0 only, so that a row's lane sum counts it once."""
    lane = lax.broadcasted_iota(jnp.int32, logits.shape, 1)
    return jnp.where(lane == 0, jnp.exp2(logits), 0.0)


def swa_only_sum_terms(weights: jax.Array) -> jax.Array:
    """Round each weight as for PV before any folding or f32 reduction."""
    return weights.astype(jnp.bfloat16).astype(jnp.float32)


def inverse_lanes(lanes: jax.Array) -> jax.Array:
    """(rows, NUM_LANES) lanes of 1 / each row's lane sum."""
    return jnp.broadcast_to(1.0 / lanes.sum(axis=1, keepdims=True), lanes.shape)


class Csa2Kernel:
    """One kernel call over the call's tokens [first, first + chunk)."""

    def __init__(self, params: Csa2KernelParams, refs: Csa2Refs, accs):
        self.params = params
        self.refs = refs
        self.is_2g_swa = is_2g_swa_of(params)
        group = params.group
        half_g = group // 2
        it = iter(accs)
        if self.is_2g_swa:
            self.banks = [
                [[next(it) for _ in range(half_g)] for _ in range(NUM_MXUS)]
                for _ in range(2)
            ]
            self.sets = self.banks
            self.qk_sets = self.banks
        else:
            self.sets = [
                [[next(it) for _ in range(group)] for _ in range(NUM_MXUS)]
                for _ in range(2)
            ]
            self.qk_sets = [
                [
                    self.sets[1][0][:half_g] + [None] * (group - half_g),
                    [None] * half_g + self.sets[1][1][half_g:],
                ],
                [
                    self.sets[1][0][half_g:] + [None] * (group - half_g),
                    [None] * half_g + self.sets[1][1][:half_g],
                ],
            ]
        self.cur_q_slot_ref = None
        self.cur_out_slot_ref = None
        self.first = jnp.int32(0) if params.is_verify else refs.first_token[0]
        self.end = self.first + params.chunk_tokens
        num_real = refs.cu_q_lens[refs.cu_q_lens.shape[0] - 1]
        self.end_real = jnp.clip(num_real, self.first, self.end)
        self.is_paged = params.main == MAIN_PAGES
        self.is_paged_qp = self.is_paged and params.layout == ONE_RUN
        self.has_routed = False
        self.has_sparse_pass = True
        if params.has_modes:
            self.has_routed = refs.routes[refs.kv_lens.shape[0]] >= 0
            self.has_sparse_pass = refs.routes[refs.kv_lens.shape[0] + 1] != 0
        self.schedule = self.make_schedule()
        self.short_run = (
            params.is_verify and params.num_tokens <= SHORT_VERIFY_TOKENS
        )
        self.init_swa_tiles()
        # The heads of q and out, fewer than num_heads when it is padded.
        self.is_flat_q = params.is_flat_q
        real_heads = params.num_heads if self.is_flat_q else refs.q.shape[1]
        self.heads = (
            () if real_heads == params.num_heads else (pl.ds(0, real_heads),)
        )
        self.init_records()
        self.score_scale = params.sm_scale_log2
        self.last_real = None
        nd = functools.partial(pltpu.annotate, no_hazard_no_deps=True)
        ns = functools.partial(pltpu.annotate, no_store=True)
        self.q_nd = ns(refs.q_ring)
        self.transpose_rope = params.is_verify and params.num_tokens > ROPE_DIM
        self.expand_rope = expand_verify_rope(params)
        # Verify stores into these buffers. Keep true dependencies, even
        # for a value that the compiler can rematerialize after spilling.
        prior = (
            functools.partial(pltpu.annotate, no_hazard=True)
            if params.is_verify
            else ns
        )
        if params.is_verify:
            self.rope_nd = (
                refs.rope_ring
                if self.transpose_rope or self.expand_rope
                else ns(refs.cos_sin)
            )
            self.inv_den_nd = refs.inv_den
            self.sink_nd = refs.sink_rows
        else:
            self.rope_nd = ns(refs.rope_ring)
            self.inv_den_nd = ns(refs.inv_den)
            self.sink_nd = ns(refs.sink_rows)
        self.swa_nd = prior(refs.swa_ring)
        self.p_swa_nd = prior(refs.p_swa)
        if self.has_main:
            if self.verify_main:
                self.keys_nh = refs.keys_ring
            else:
                self.keys_nd = (
                    ns(refs.keys_ring)
                    if params.main == MAIN_KEYS
                    else nd(refs.keys_ring)
                )
                self.keys_nh = nd(refs.keys_ring)
            self.scales_nd = ns(
                refs.scales if params.is_verify else refs.scales_ring
            )
            self.p_main_nd = prior(refs.p_main)
            if self.stages_words or self.verify_main:
                self.words_nd = ns(refs.words_ring)
            if self.is_paged:
                self.bitmap_nd = ns(refs.bitmap_ring)

    def make_schedule(self) -> Schedule:
        """The call's steps: of every request, or with pages of the
        masked-dense ones, or without them when the call routes any."""
        params, refs = self.params, self.refs
        return Schedule(
            refs.cu_q_lens,
            refs.kv_lens,
            refs.windows,
            refs.token_requests,
            refs.token_positions,
            refs.steps,
            first=self.first,
            end_real=self.end_real,
            group=params.group,
            layout=params.layout,
            routes=refs.routes,
            attends_routed=self.is_paged,
            skips=True if self.is_paged else self.has_routed,
            swa_metadata=refs.swa_table if params.is_verify else None,
        )

    def init_swa_tiles(self) -> None:
        """The fields of the SWA tiles, the rope rows and the step lag."""
        params, refs = self.params, self.refs
        self.num_swa_tiles = self.schedule.num_tiles
        self.pairs_swa = pairs_swa_of(params)
        self.caches_full_table = params.caches_full_table
        self.swa_tiles = SwaTiles(
            refs.swa_cache,
            refs.swa_table,
            refs.table_ring,
            refs.swa_ring,
            refs.sems.at[SEM_TABLE],
            refs.sems.at[SEM_CHUNK],
            page_size=params.swa_page_size,
            num_requests=refs.cu_q_lens.shape[0] - 1,
            num_tiles=self.num_swa_tiles,
            swa_c2=refs.swa_raw if self.pairs_swa else None,
            full_table=self.caches_full_table,
        )
        num_rope_blocks = pl.cdiv(refs.cos_sin.shape[0], ROPE_BLOCK)
        self.rope_read_blocks = min(
            rope_run_blocks(params.group), num_rope_blocks
        )
        self.last_rope_block = num_rope_blocks - self.rope_read_blocks
        self.rolls_tiles = (
            params.layout == TOKEN_TILES
            and max_steps(params.chunk_tokens, params.group, params.layout)
            <= ROLLED_STEPS
        )
        self.lag = pv_lag(params.main, params.layout)
        rings = ring_config(
            params.main, params.layout, self.lag, self.is_2g_swa
        )
        self.q_lead = rings.q_lead
        self.chunk_lead = rings.chunk_lead
        self.table_lead = rings.table_lead
        self.out_slots = rings.out_slots
        self.q_ring_slots = rings.q_slots
        self.swa_ring_slots = rings.swa_slots
        self.caches_swa = params.layout == ONE_RUN
        # In TOKEN_TILES with default SWA_WINDOW=128, a single token's window
        # spans at most 3 chunks (lo % 64 <= 63, hi - lo <= 128 => <= 191 rows).
        self.active_swa_chunks = (
            3
            if (
                params.layout == TOKEN_TILES
                and not params.has_windows
                and SWA_WINDOW <= 2 * CHUNK_ROWS
            )
            else TILE_CHUNKS
        )
        # When every token's SWA window has width <= NUM_LANES (128), at most
        # one of tile columns l and l + 128 is in-window, so SWA softmax folds
        # (H, 256) -> (H, 128), halving exp2, vpop.eup, vmul, vmax, vadd, and
        # peak live logits registers bit-for-bit identically.
        self.folds_swa_logits = (
            not params.has_windows and SWA_WINDOW <= NUM_LANES
        )
        self.folded_swa_p = keep_folded_swa(params)
        # Split SWA QK across MXU0 (tokens 0..G/2-1) and MXU1 (tokens G/2..G-1)
        # only in paired TOKEN_TILES (group % 4 == 0), where it incurs zero
        # extra pushes. (2G SWA uses its own logits_step_2g ping-pong path.)
        self.splits_swa_qk = self.pairs_swa and (params.group % 4 == 0)
        self.double_buf_qk = (
            params.main == MAIN_NONE and self.pairs_swa and self.splits_swa_qk
        )
        chunk_dst = refs.swa_raw if self.caches_swa else refs.swa_ring
        max_wait_rows = (
            self.num_swa_tiles
            * self.active_swa_chunks
            * CHUNK_ROWS
            * self.swa_tiles.rows_per_token
        )
        self.collapses_chunk_waits = (
            refs.swa_cache.shape[0] >= max_wait_rows
            and chunk_dst.shape[0] >= max_wait_rows
        )
        # Verify passes over different requests: there is no cross-request
        # SWA cache hit to offset the tag and replacement bookkeeping.
        self.stream_swa = params.is_verify and self.collapses_chunk_waits
        self.swa_rows = (
            verify_window_rows(params.group)
            if self.stream_swa and self.folded_swa_p
            else TILE_ROWS
        )
        # Clipping edge pages frees bandwidth for main KV and shortens the
        # first window's critical path. The long SWA-only pipeline can hide
        # its full-page reads and is faster without the extra address work.
        self.trim_swa = self.stream_swa and (
            params.main != MAIN_NONE or self.short_run
        )
        self.fast_aligned_swa = (
            self.pairs_swa
            and self.collapses_chunk_waits
            and not self.caches_swa
            and not self.rolls_tiles
            and params.has_swa_pages
            and self.swa_ring_slots <= 8
        )
        self.hot_swa_chunks = (
            2 if self.fast_aligned_swa else self.active_swa_chunks
        )
        self.static_chunk_dma = self.fast_aligned_swa
        self.static_first_chunk = (
            self.collapses_chunk_waits
            and not self.caches_swa
            and not self.rolls_tiles
            and not self.static_chunk_dma
            and params.has_swa_pages
        )
        self.collapses_table_waits = (
            not self.caches_full_table
            and params.layout == TOKEN_TILES
            and refs.swa_table.shape[0]
            >= self.num_swa_tiles * self.swa_tiles.windows.size
        )
        self.collapses_rope_waits = (
            params.layout == TOKEN_TILES
            and refs.cos_sin.shape[0] >= self.num_swa_tiles * ROPE_BLOCK
            and refs.rope_ring.shape[2] >= self.num_swa_tiles * ROPE_BLOCK
        )

    def init_records(self) -> None:
        """The fields of the main records: their tiles and rings, and with
        pages the record pages and table windows."""
        params, refs = self.params, self.refs
        self.has_main = params.main != MAIN_NONE
        self.verify_main = params.is_verify and params.main == MAIN_WORDS
        self.use_grouped_pv = (
            params.main == MAIN_KEYS and params.use_prefill_schedule
        ) or self.verify_main
        if self.is_paged_qp:
            self.tail_count = 0
        elif self.is_paged:
            self.tail_count = params.group
        else:
            self.tail_count = 4 if params.group >= 6 else min(2, params.group)
        # Verify unpacks one block at its first QK push. Other word and
        # page paths stage the entire next step in advance.
        self.stages_words = (
            params.main in (MAIN_WORDS, MAIN_PAGES) and not self.verify_main
        )
        self.caches_pages = self.is_paged and self.caches_swa
        self.fast_paged_dmas = (
            self.is_paged_qp
            and self.caches_swa
            and self.caches_pages
            and self.collapses_chunk_waits
        )
        self.record_tiles = 1 if self.is_paged else params.group
        if self.is_paged:
            self.record_page_records = params.record_page_size
            self.page_rows = min(self.record_page_records, RECORD_SLOTS)
            self.tile_pages = RECORD_SLOTS // self.page_rows
            num_entries = refs.record_table.shape[0]
            self.pages_per_seq = num_entries // refs.kv_lens.shape[0]
            self.record_windows = TableWindows(
                refs.record_table, refs.record_table_ring
            )
        self.key_lead = key_lead(params.main, params.layout)
        self.join_verify_dmas = self.stream_swa and not self.short_run
        if self.join_verify_dmas:
            assert self.is_flat_q
            assert self.q_lead < self.swa_ring_slots
            if self.verify_main:
                # Step i consumes records i, but masks window i + 1. Issue
                # both for the same consumer, including during the fill.
                self.chunk_lead = self.key_lead + 1
                assert self.chunk_lead + self.lag < self.swa_ring_slots
                assert self.out_slots == self.swa_ring_slots == KEY_SLOTS
                assert self.trim_swa
        # Steps ahead whose keys a step writes back: the next step's keys
        # once staged, or with pages the step's own once its tokens' scales
        # are masked.
        self.writeback_ahead = 0 if self.is_paged else 1
        # Words are the chunk's own rows; transposed keys the call's.
        self.key_base = self.first if params.main == MAIN_WORDS else 0

    # ------------------------------------------------------------- scalars
    def pg_key_slot(self, index):
        """The keys_ring / scales_ring slot for step index."""
        step_slot = index & (KEY_SLOTS - 1)
        if self.caches_pages:
            return self.refs.swa_cache_meta[META_PG_SLOT_BASE + step_slot]
        return step_slot

    def view(self, index):
        return self.schedule.view(jnp.minimum(index, self.last_real))

    def swa_tile_tokens(self, swa_tile: int) -> list[int]:
        """The slots whose LHS rows meet SWA tile swa_tile."""
        if self.params.layout == TOKEN_TILES:
            return [swa_tile]
        return list(range(self.params.group))

    def member_row(self, view, swa_tile: int, slot: int):
        """Slot's q / P row for the SWA tile: its own, or the zero row G."""
        if self.params.layout == TOKEN_TILES:
            return slot
        if self.params.is_verify:
            return jnp.minimum(slot, view.count - 1)
        return jnp.where(
            view.is_member(swa_tile, slot), slot, self.params.group
        )

    def record_tile_tokens(self, record_tile: int) -> list[int]:
        """The slots whose rows meet record tile record_tile: its token, or
        with pages every slot."""
        if self.is_paged:
            return list(range(self.params.group))
        return [record_tile]

    def tile_records(self, view, index):
        """Records step index's pages record tile holds: its request's visible
        records, 0 past the last step."""
        records = self.refs.routes[view.tile(0).request]
        return jnp.where(index <= self.last_real, records, 0)

    # ------------------------------------------------------------- copies
    def rope_copy(self, first_block, num_blocks: int, slot, lane: int, sem):
        """num_blocks ROPE_BLOCKs of cos_sin from first_block into the rope
        row of slot from lane."""
        size = num_blocks * ROPE_BLOCK
        start = pl.multiple_of(first_block * ROPE_BLOCK, ROPE_BLOCK)
        return pltpu.make_async_copy(
            self.refs.cos_sin.at[pl.ds(start, size)],
            self.refs.rope_ring.at[slot, 0, pl.ds(lane, size)],
            sem,
        )

    def run_block(self, position):
        """The first ROPE_BLOCK of a run copy from position."""
        return jnp.minimum(
            lax.shift_right_logical(position, 1), self.last_rope_block
        )

    def run_firsts(self, view) -> list:
        """The first slot of each run region of a shared-tile step (the
        second repeats the last token when the step has one run)."""
        if self.params.layout == ONE_RUN:
            return [0]
        return [0, jnp.minimum(view.split, view.count - 1)]

    def token_rope_copy(self, view, token, slot, sem):
        """With a tile per token, the block of the token's position."""
        return self.rope_copy(
            lax.shift_right_logical(view.position(token), 1),
            1,
            slot,
            pl.multiple_of(token * ROPE_BLOCK, ROPE_BLOCK),
            sem,
        )

    def run_rope_copies(self, view, slot, sem) -> list:
        """With shared tiles, the blocks of each run, whose positions are
        consecutive, in its region."""
        region = rope_run_blocks(self.params.group) * ROPE_BLOCK
        return [
            self.rope_copy(
                self.run_block(view.position(first)),
                self.rope_read_blocks,
                slot,
                run * region,
                sem,
            )
            for run, first in enumerate(self.run_firsts(view))
        ]

    def rope_lanes_of(self, view) -> list:
        """The lane of each slot's cos_sin row in its step's rope row."""
        group = self.params.group
        positions = [view.position(slot) for slot in range(group)]
        if self.params.layout == TOKEN_TILES:
            return [
                slot * ROPE_BLOCK
                + (position & (ROPE_BLOCK_POSITIONS - 1)) * ROPE_DIM
                for slot, position in enumerate(positions)
            ]
        region = rope_run_blocks(group) * ROPE_BLOCK
        bases = [
            run * region
            - self.run_block(view.position(first))
            * ROPE_BLOCK_POSITIONS
            * ROPE_DIM
            for run, first in enumerate(self.run_firsts(view))
        ]
        lanes = []
        for slot, position in enumerate(positions):
            base = bases[0]
            if len(bases) > 1:
                is_second = jnp.minimum(slot, view.count - 1) >= view.split
                base = jnp.where(is_second, bases[1], base)
            lanes.append(base + position * ROPE_DIM)
        return lanes

    def rope_rows(self, slot, lanes: list):
        """rope_lanes of the cos_sin rows at lanes of slot's rope row."""
        blocks = [
            self.rope_nd[
                slot,
                :,
                pl.ds(
                    pl.multiple_of(lane & -ROPE_BLOCK, ROPE_BLOCK), ROPE_BLOCK
                ),
            ]
            for lane in lanes
        ]
        shifts = [
            jnp.full((1, NUM_LANES), lane & (ROPE_BLOCK - 1), jnp.int32)
            for lane in lanes
        ]
        return rope_lanes(
            jnp.concatenate(blocks, axis=0), jnp.concatenate(shifts, axis=0)
        )

    def q_rows(self, ref, slot, rows):
        """ref's token rows at rows of slot (None: ref has no slot axis), on
        the heads of q."""
        index = (rows,) if slot is None else (slot, rows)
        return ref.at[(*index, *self.heads)]

    def q_hbm_copy(self, src_token, dst_slot, dst_token, count, sem):
        refs, heads = self.refs, self.params.num_heads
        if self.is_flat_q:
            stride = (self.params.group + 1) * heads
            return pltpu.make_async_copy(
                refs.q.at[
                    pl.ds(
                        pl.multiple_of(src_token * heads, heads),
                        pl.multiple_of(count * heads, heads),
                    )
                ],
                refs.q_ring.at[
                    pl.ds(
                        pl.multiple_of(
                            dst_slot * stride + dst_token * heads, heads
                        ),
                        pl.multiple_of(count * heads, heads),
                    )
                ],
                sem,
            )
        return pltpu.make_async_copy(
            refs.q.at[pl.ds(src_token, count)],
            self.q_rows(refs.q_ring, dst_slot, pl.ds(dst_token, count)),
            sem,
        )

    def out_hbm_copy(self, src_slot, dst_token, count, sem):
        refs, heads = self.refs, self.params.num_heads
        if self.is_flat_q:
            stride = self.params.group * heads
            return pltpu.make_async_copy(
                refs.out_ring.at[
                    pl.ds(
                        pl.multiple_of(src_slot * stride, heads),
                        pl.multiple_of(count * heads, heads),
                    )
                ],
                refs.out.at[
                    pl.ds(
                        pl.multiple_of(dst_token * heads, heads),
                        pl.multiple_of(count * heads, heads),
                    )
                ],
                sem,
            )
        return pltpu.make_async_copy(
            self.q_rows(refs.out_ring, src_slot, pl.ds(0, count)),
            refs.out.at[pl.ds(dst_token, count)],
            sem,
        )

    def for_swa_tiles(self, index, action) -> None:
        """action(view, swa_tile, reads_chunks) on each SWA tile of step
        index; with rolled tiles, a loop over the step's tokens when it has
        an output."""
        view = self.view(index)
        if self.rolls_tiles:
            count = jnp.where(index <= self.last_real, view.count, 0)
            pl.loop(0, count)(lambda swa_tile: action(view, swa_tile, True))
            return
        for swa_tile in range(self.num_swa_tiles):
            action(view, swa_tile, self.reads_chunks(view, index, swa_tile))

    def move_tokens(self, index, start: bool) -> None:
        """Starts or waits step index's q rows and its tokens' cos_sin
        rows."""
        refs, view = self.refs, self.view(index)
        slot = index & (self.q_ring_slots - 1)
        sem = (
            self.verify_step_sem(index)
            if self.join_verify_dmas
            else refs.sems.at[SEM_TOKEN, slot]
        )
        count = self.copy_count(index, view)
        copies = [self.q_hbm_copy(view.first, slot, 0, count, sem)]
        if self.params.layout != TOKEN_TILES and not self.params.is_verify:
            copies += self.run_rope_copies(view, slot, sem)
        for copy in copies:
            (copy.start if start else copy.wait)()
        if self.params.layout == TOKEN_TILES:
            if not start and self.collapses_rope_waits:
                if self.rolls_tiles:
                    rope_count = jnp.where(
                        index <= self.last_real, view.count, 0
                    )

                    @pl.when(rope_count > 0)
                    def _wait_ropes():
                        size = pl.multiple_of(
                            rope_count * ROPE_BLOCK, ROPE_BLOCK
                        )
                        pltpu.make_async_copy(
                            refs.cos_sin.at[pl.ds(0, size)],
                            refs.rope_ring.at[slot, 0, pl.ds(0, size)],
                            sem,
                        ).wait()

                else:
                    size = self.num_swa_tiles * ROPE_BLOCK
                    pltpu.make_async_copy(
                        refs.cos_sin.at[pl.ds(0, size)],
                        refs.rope_ring.at[slot, 0, pl.ds(0, size)],
                        sem,
                    ).wait()
            else:

                def rope(view, token, reads_chunks):
                    del reads_chunks
                    copy = self.token_rope_copy(view, token, slot, sem)
                    (copy.start if start else copy.wait)()

                self.for_swa_tiles(index, rope)

    def record_rows(self, first, count):
        """(start, rows) of tokens [first, first + count) in the record
        operands."""
        start = (first - self.key_base) * RECORD_SLOTS
        return (
            pl.multiple_of(start, RECORD_SLOTS),
            pl.multiple_of(count * RECORD_SLOTS, RECORD_SLOTS),
        )

    def record_copies(self, first, count, slot, sem) -> tuple:
        """The copies of the records and scales of tokens [first, first +
        count) into key slot."""
        refs = self.refs
        start, rows = self.record_rows(first, count)
        if self.params.is_verify:
            return (
                pltpu.make_async_copy(
                    refs.records.at[pl.ds(start, rows)],
                    refs.words_ring.at[slot, pl.ds(0, rows)],
                    sem,
                ),
            )
        scales_copy = pltpu.make_async_copy(
            refs.scales.at[pl.ds(start, rows)],
            refs.scales_ring.at[slot, 0, pl.ds(0, rows)],
            sem,
        )
        ring = (
            refs.words_ring
            if self.params.main == MAIN_WORDS
            else refs.keys_ring
        )
        return (
            pltpu.make_async_copy(
                refs.records.at[pl.ds(start, rows)],
                ring.at[slot, pl.ds(0, rows)],
                sem,
            ),
            scales_copy,
        )

    def record_table_copy(self, request, table_slot, sem):
        """The request's record table window into its table ring slot."""
        return self.record_windows.copy(
            request * self.pages_per_seq, table_slot, sem
        )

    def page_copies(self, request, records, slot, table_slot, sem) -> list:
        """(is_read, (words copy, scales copy)) of each page of the request's
        record tile into key slot, its table window in table_slot: read if it
        holds one of the request's first records."""
        refs = self.refs
        page_records = self.record_page_records
        windows = self.record_windows
        first_entry = windows.first(request * self.pages_per_seq)
        base = table_slot * windows.size - first_entry
        copies = []
        for page in range(self.tile_pages):
            column = min(page, self.pages_per_seq - 1)
            entry = refs.record_table_ring[
                base + request * self.pages_per_seq + column
            ]
            rows = pl.ds(page * self.page_rows, self.page_rows)
            first = pl.multiple_of(entry * page_records, self.page_rows)
            copies.append((
                page * self.page_rows < records,
                (
                    pltpu.make_async_copy(
                        refs.records.at[pl.ds(first, self.page_rows)],
                        refs.words_ring.at[slot, rows],
                        sem,
                    ),
                    pltpu.make_async_copy(
                        refs.scales.at[pl.ds(first, self.page_rows)],
                        refs.scales_ring.at[slot, 0, rows],
                        sem,
                    ),
                ),
            ))
        return copies

    def bitmap_copy(self, token, count, slot, sem):
        """Copies the aligned BITMAP_TILE_ROWS slice of the compact 1-row/token
        selection bitmap covering tokens [token, token + count) into slot."""
        del count
        first = pl.multiple_of(token & ~(NUM_SUBLANES - 1), NUM_SUBLANES)
        dst = pl.multiple_of(slot * BITMAP_TILE_ROWS, NUM_SUBLANES)
        return pltpu.make_async_copy(
            self.refs.bitmap.at[pl.ds(first, BITMAP_TILE_ROWS)],
            self.refs.bitmap_ring.at[pl.ds(dst, BITMAP_TILE_ROWS)],
            sem,
        )

    def move_paged_bitmap(self, index, start: bool) -> None:
        """Starts or waits step index's paged selection bitmap DMA."""
        view = self.view(index)
        step_slot = index & (KEY_SLOTS - 1)
        sem = self.refs.sems.at[SEM_KEY, step_slot]
        copy = self.bitmap_copy(
            view.first, self.copy_count(index, view), step_slot, sem
        )
        (copy.start if start else copy.wait)()

    def check_paged_cache(self, step_slot, req, recs, is_real):
        """Checks the SMEM paged-record cache and records slot/DMA metadata."""
        meta = self.refs.swa_cache_meta
        hit = (
            is_real
            & (req == meta[META_CUR_PG_REQ])
            & (recs == meta[META_CUR_PG_RECS])
        )
        need_pg = is_real & jnp.logical_not(hit)
        cur_slot = meta[META_CUR_PG_SLOT]
        pg_slot = jnp.where(need_pg, (cur_slot + 1) & (KEY_SLOTS - 1), cur_slot)
        meta[META_PG_SLOT_BASE + step_slot] = pg_slot
        meta[META_PG_DMA_BASE + step_slot] = need_pg.astype(jnp.int32)
        return need_pg, pg_slot

    def move_records(self, index, start: bool) -> None:
        """Starts or waits step index's records: its tokens' gathered rows,
        or with pages its record tile's pages and its tokens' bitmap rows."""
        view = self.view(index)
        step_slot = index & (KEY_SLOTS - 1)
        sem = (
            self.verify_step_sem(index)
            if self.join_verify_dmas
            else self.refs.sems.at[SEM_KEY, step_slot]
        )
        if not self.is_paged:
            for copy in self.record_copies(
                view.first, self.copy_count(index, view), step_slot, sem
            ):
                (copy.start if start else copy.wait)()
            return
        bitmap = self.bitmap_copy(
            view.first, self.copy_count(index, view), step_slot, sem
        )
        (bitmap.start if start else bitmap.wait)()
        if self.caches_pages:
            meta = self.refs.swa_cache_meta
            if start:
                req = view.tile(0).request
                recs = self.tile_records(view, index)
                need_pg, pg_slot = self.check_paged_cache(
                    step_slot, req, recs, index <= self.last_real
                )

                @pl.when(need_pg)
                def _start_pg():
                    tslot = meta[
                        META_REC_SLOT_BASE + (index & (TABLE_SLOTS - 1))
                    ]
                    for is_read, copies in self.page_copies(
                        req, recs, pg_slot, tslot, sem
                    ):
                        for copy in copies:
                            pl.when(is_read)(copy.start)
                    meta[META_CUR_PG_REQ] = req
                    meta[META_CUR_PG_RECS] = recs
                    meta[META_CUR_PG_SLOT] = pg_slot

            else:
                need_pg = meta[META_PG_DMA_BASE + step_slot] != 0

                @pl.when(need_pg)
                def _wait_pg():
                    pg_slot = meta[META_PG_SLOT_BASE + step_slot]
                    recs = self.tile_records(view, index)
                    for is_read, copies in self.page_copies(
                        view.tile(0).request, recs, pg_slot, 0, sem
                    ):
                        for copy in copies:
                            pl.when(is_read)(copy.wait)

            return
        for is_read, copies in self.page_copies(
            view.tile(0).request,
            self.tile_records(view, index),
            step_slot,
            step_slot & (TABLE_SLOTS - 1),
            sem,
        ):
            for copy in copies:
                pl.when(is_read)(copy.start if start else copy.wait)

    def writeback_copies(self, index) -> list:
        """(is_written, copy) of step index's keys and scales into its
        tokens' gathered rows: their own, or with pages the step's record
        tile and each token's scales masked to its selection."""
        refs, view = self.refs, self.view(index)
        step_slot = index & (KEY_SLOTS - 1)
        key_slot = self.pg_key_slot(index)
        sem = refs.sems.at[SEM_WRITEBACK, step_slot]
        first = pl.multiple_of(view.first * RECORD_SLOTS, RECORD_SLOTS)
        rows = pl.multiple_of(
            self.copy_count(index, view) * RECORD_SLOTS, RECORD_SLOTS
        )
        is_step, scales, scale_slot = True, refs.scales_ring, key_slot
        spans = [(is_step, 0, first, rows)]
        if self.is_paged:
            is_step = (index >= 0) & (index <= self.last_real)
            scales, scale_slot = refs.token_scales, step_slot
            spans = [
                (
                    is_step & (token < view.count),
                    0,
                    first + token * RECORD_SLOTS,
                    RECORD_SLOTS,
                )
                for token in range(self.params.group)
            ]
        copies = [
            (
                is_written,
                pltpu.make_async_copy(
                    refs.keys_ring.at[key_slot, pl.ds(ring_row, size)],
                    refs.keys_out.at[pl.ds(start, size)],
                    sem,
                ),
            )
            for is_written, ring_row, start, size in spans
        ]
        return copies + [(
            is_step,
            pltpu.make_async_copy(
                scales.at[scale_slot, 0, pl.ds(0, rows)],
                refs.scales_out.at[pl.ds(first, rows)],
                sem,
            ),
        )]

    def move_writebacks(self, index, start: bool) -> None:
        for is_written, copy in self.writeback_copies(index):
            pl.when(is_written)(copy.start if start else copy.wait)

    def out_copy(self, index):
        """Step index's output rows; a step before the first waits for the
        copy that primed its slot."""
        refs = self.refs
        is_step = index >= 0
        view = self.view(jnp.maximum(index, 0))
        count = jnp.where(
            is_step, view.count, 0 if self.params.is_verify else PRIME_TOKENS
        )
        first = jnp.where(is_step, view.first, 0)
        slot = index & (self.out_slots - 1)
        sem = (
            self.verify_step_sem(index + self.lag)
            if self.join_verify_dmas and self.verify_main
            else refs.sems.at[SEM_OUT, slot]
        )
        return self.out_hbm_copy(slot, first, count, sem)

    def prime_out_copies(self) -> None:
        """A copy into each output slot, which the first waits on the slot
        take. Those waits name the slot's output copy, so the copy has an
        HBM side as it has (q rows): one between VMEM refs counts on the
        semaphore as an output copy does only on whole tiles of heads."""
        refs, heads = self.refs, self.params.num_heads
        for slot in range(self.out_slots):
            if self.is_flat_q:
                stride = self.params.group * heads
                pltpu.make_async_copy(
                    refs.q.at[pl.ds(0, PRIME_TOKENS * heads)],
                    refs.out_ring.at[
                        pl.ds(slot * stride, PRIME_TOKENS * heads)
                    ],
                    refs.sems.at[SEM_OUT, slot],
                ).start()
            else:
                rows = pl.ds(0, PRIME_TOKENS)
                pltpu.make_async_copy(
                    refs.q.at[rows],
                    self.q_rows(refs.out_ring, slot, rows),
                    refs.sems.at[SEM_OUT, slot],
                ).start()

    def check_table_cache(
        self,
        start_slot,
        is_real,
        entry,
        cur_entry_idx: int,
        cur_slot_idx: int,
        slot_base: int,
        started_base: int,
    ):
        """Checks a block-table SMEM window cache and updates slot metadata."""
        meta = self.refs.swa_cache_meta
        need = is_real & (entry != meta[cur_entry_idx])
        cur_slot = meta[cur_slot_idx]
        next_slot = jnp.where(
            need, (cur_slot + 1) & (TABLE_SLOTS - 1), cur_slot
        )
        meta[slot_base + start_slot] = next_slot
        meta[started_base + start_slot] = need.astype(jnp.int32)
        return need, next_slot

    def check_swa_cache(
        self, step_slot, tile, is_needed, *, count_bits: bool = True
    ):
        """Checks the ONE_RUN SWA raw cache and writes per-slot DMA metadata."""
        meta = self.refs.swa_cache_meta
        hit = (
            is_needed
            & (tile.request == meta[META_CUR_RAW_REQ])
            & (tile.first_position == meta[META_CUR_RAW_FP])
        )
        cur_slot = meta[META_CUR_RAW_SLOT]
        raw_slot = jnp.where(
            is_needed & jnp.logical_not(hit),
            (cur_slot + 1) & (self.swa_ring_slots - 1),
            cur_slot,
        )
        already = jnp.where(hit, meta[META_LOADED_BASE + raw_slot], 0)
        want_mask = jnp.int32(0)
        for chunk in range(TILE_CHUNKS):
            want_mask = want_mask | lax.shift_left(
                (is_needed & self.swa_tiles.is_read(tile, chunk)).astype(
                    jnp.int32
                ),
                chunk,
            )
        need_mask = want_mask & (~already)
        if count_bits:
            dma_meta = (
                (need_mask & 1)
                + (lax.shift_right_logical(need_mask, 1) & 1)
                + (lax.shift_right_logical(need_mask, 2) & 1)
                + (lax.shift_right_logical(need_mask, 3) & 1)
            )
        else:
            dma_meta = need_mask
        meta[META_RAW_SLOT_BASE + step_slot] = raw_slot
        meta[META_DMA_COUNT_BASE + step_slot] = dma_meta
        miss = is_needed & (jnp.logical_not(hit) | (need_mask != 0))
        return raw_slot, already, need_mask, miss

    def start_cached_swa_chunks(
        self, step_slot, tbl_slot, tile, raw_slot, already, need_mask
    ) -> None:
        """Starts missing chunk DMAs into swa_raw[raw_slot] and updates
        cache."""
        meta = self.refs.swa_cache_meta
        tslot = (
            0 if self.caches_full_table else meta[META_TBL_SLOT_BASE + tbl_slot]
        )
        sem = self.refs.sems.at[SEM_CHUNK, step_slot]
        raw_base = raw_slot * TILE_ROWS
        for chunk in range(TILE_CHUNKS):
            page = self.swa_tiles.page(tile, tslot, 0, chunk)
            pl.when((need_mask & (1 << chunk)) != 0)(
                self.swa_tiles.chunk_copy_to(
                    tile, self.refs.swa_raw, raw_base, chunk, page, sem
                ).start
            )
        meta[META_LOADED_BASE + raw_slot] = already | need_mask
        meta[META_CUR_RAW_REQ] = tile.request
        meta[META_CUR_RAW_FP] = tile.first_position
        meta[META_CUR_RAW_SLOT] = raw_slot

    def move_tables(self, index, start: bool) -> None:
        """Starts or waits step index's table windows: its SWA tiles', and
        with pages its record tile's. In ONE_RUN, caches identical table
        windows in SMEM so repeated steps skip both DMA and sfence."""
        if self.caches_swa:
            meta = self.refs.swa_cache_meta
            step_slot = index & (TABLE_SLOTS - 1)
            if start:
                is_real = index <= self.last_real
                tile = self.view(index).tile(0)
                if not self.caches_full_table:
                    entry = self.swa_tiles.first_entry(tile)
                    need, tslot = self.check_table_cache(
                        step_slot,
                        is_real,
                        entry,
                        META_CUR_TBL_ENTRY,
                        META_CUR_TBL_SLOT,
                        META_TBL_SLOT_BASE,
                        META_TBL_STARTED_BASE,
                    )

                    @pl.when(need)
                    def _start_tbl():
                        self.swa_tiles.table_copy(tile, tslot, 0).start()
                        meta[META_CUR_TBL_ENTRY] = entry
                        meta[META_CUR_TBL_SLOT] = tslot

                if self.is_paged:
                    req = tile.request
                    rentry = self.record_windows.first(req * self.pages_per_seq)
                    rneed, rslot = self.check_table_cache(
                        step_slot,
                        is_real,
                        rentry,
                        META_CUR_REC_ENTRY,
                        META_CUR_REC_SLOT,
                        META_REC_SLOT_BASE,
                        META_REC_STARTED_BASE,
                    )

                    @pl.when(rneed)
                    def _start_rec_tbl():
                        self.record_table_copy(
                            req, rslot, self.refs.sems.at[SEM_REC_TABLE, rslot]
                        ).start()
                        meta[META_CUR_REC_ENTRY] = rentry
                        meta[META_CUR_REC_SLOT] = rslot

            else:
                if not self.caches_full_table:
                    started = meta[META_TBL_STARTED_BASE + step_slot] != 0

                    @pl.when(started)
                    def _wait_tbl():
                        tslot = meta[META_TBL_SLOT_BASE + step_slot]
                        self.swa_tiles.windows.copy(
                            0, tslot, self.swa_tiles.table_sems.at[tslot]
                        ).wait()

                if self.is_paged:
                    rstarted = meta[META_REC_STARTED_BASE + step_slot] != 0

                    @pl.when(rstarted)
                    def _wait_rec_tbl():
                        rslot = meta[META_REC_SLOT_BASE + step_slot]
                        self.record_windows.copy(
                            0, rslot, self.refs.sems.at[SEM_REC_TABLE, rslot]
                        ).wait()

            return

        slot = index & (TABLE_SLOTS - 1)
        if not self.caches_full_table:
            if not start and self.collapses_table_waits:
                win_size = self.swa_tiles.windows.size
                sem = self.swa_tiles.table_sems.at[slot]
                if self.rolls_tiles:
                    view = self.view(index)
                    tbl_count = jnp.where(
                        index <= self.last_real, view.count, 0
                    )

                    @pl.when(tbl_count > 0)
                    def _wait_tbls():
                        size = pl.multiple_of(tbl_count * win_size, TABLE_BLOCK)
                        pltpu.make_async_copy(
                            self.refs.swa_table.at[pl.ds(0, size)],
                            self.refs.table_ring.at[pl.ds(0, size)],
                            sem,
                        ).wait()

                else:
                    size = self.num_swa_tiles * win_size
                    pltpu.make_async_copy(
                        self.refs.swa_table.at[pl.ds(0, size)],
                        self.refs.table_ring.at[pl.ds(0, size)],
                        sem,
                    ).wait()
                return

            def table(view, swa_tile, reads_chunks):
                del reads_chunks
                copy = self.swa_tiles.table_copy(
                    view.tile(swa_tile), slot, swa_tile
                )
                (copy.start if start else copy.wait)()

            self.for_swa_tiles(index, table)
        if self.is_paged:
            request = self.view(index).tile(0).request
            sem = self.refs.sems.at[SEM_REC_TABLE, slot]
            copy = self.record_table_copy(request, slot, sem)
            (copy.start if start else copy.wait)()

    def copy_count(self, index, view):
        """Tokens whose q rows and records step index copies: its own
        tokens, or zero for a step past the last (zero-size predicated DMA)."""
        return jnp.where(index <= self.last_real, view.count, 0)

    def reads_chunks(self, view, index, swa_tile: int):
        """Whether step index has an output and, with a tile per token,
        swa_tile is one of its tokens': other tiles read no chunk (their
        slots' outputs are not written)."""
        is_read = index <= self.last_real
        if self.params.layout == TOKEN_TILES:
            is_read = is_read & (swa_tile < view.count)
        return is_read

    def start_first_window(self) -> None:
        """Prefetch the first live SWA tile while building the other steps."""
        zero = jnp.int32(0)
        request, size = self.schedule.run_from(zero, zero, self.params.group)
        tile = self.schedule.verify_tile(
            request, self.schedule.position(zero, request), size
        )
        self.refs.swa_cache_meta[META_DMA_COUNT_BASE] = (
            self.swa_tiles.start_compact(
                tile, zero, self.refs.swa_raw, True, trim=self.trim_swa
            )
        )

    def start_chunks(self, index) -> None:
        meta = self.refs.swa_cache_meta
        if self.stream_swa:
            slot = index & (self.swa_ring_slots - 1)
            count = self.swa_tiles.start_compact(
                self.view(index).tile(0),
                slot,
                self.refs.swa_raw,
                index <= self.last_real,
                trim=self.trim_swa,
            )
            meta[META_DMA_COUNT_BASE + slot] = count
            return
        if self.caches_swa:
            step_slot = index & (self.swa_ring_slots - 1)
            tile = self.view(index).tile(0)
            raw_slot, already, need_mask, miss = self.check_swa_cache(
                step_slot,
                tile,
                index <= self.last_real,
                count_bits=self.collapses_chunk_waits,
            )

            @pl.when(miss)
            def _dma_and_upd_swa():
                self.start_cached_swa_chunks(
                    step_slot,
                    index & (TABLE_SLOTS - 1),
                    tile,
                    raw_slot,
                    already,
                    need_mask,
                )

            return

        table_slot = index & (TABLE_SLOTS - 1)
        slot = index & (self.swa_ring_slots - 1)
        view = self.view(index)
        if self.rolls_tiles:
            count = jnp.where(index <= self.last_real, view.count, 0)
            total = lax.fori_loop(
                0,
                count,
                lambda swa_tile, acc: acc
                + self.swa_tiles.start_chunks(
                    view.tile(swa_tile),
                    table_slot,
                    slot,
                    swa_tile,
                    True,
                    self.active_swa_chunks,
                    static_size=self.static_chunk_dma,
                ),
                jnp.int32(0),
            )
            meta[META_DMA_COUNT_BASE + slot] = total
        else:
            step_live = index <= self.last_real
            total = jnp.int32(0)
            for swa_tile in range(self.num_swa_tiles):
                total = total + self.swa_tiles.start_chunks(
                    view.tile(swa_tile),
                    table_slot,
                    slot,
                    swa_tile,
                    self.reads_chunks(view, index, swa_tile),
                    self.hot_swa_chunks,
                    static_size=self.static_chunk_dma,
                    static_first=self.static_first_chunk,
                    batch_lookups=not self.has_main,
                    step_live=step_live,
                )
            if self.fast_aligned_swa:
                self.start_c2_if_needed(index, view, table_slot, slot)
            elif not self.static_chunk_dma:
                meta[META_DMA_COUNT_BASE + slot] = total

    def step_needs_c2(self, view, index) -> jax.Array:
        """True if any tile of step index reads chunk 2 (unaligned SWA)."""
        any_c2 = jnp.bool_(False)
        for t in range(self.num_swa_tiles):
            tile = view.tile(t)
            need = self.reads_chunks(view, index, t)
            any_c2 = any_c2 | (
                need
                & (tile.lo < tile.hi)
                & (tile.first_position + 2 * CHUNK_ROWS < tile.hi)
            )
        return any_c2

    def start_c2_if_needed(
        self, index, view, table_slot, slot, any_c2=None
    ) -> None:
        """Cold chunk-2 DMA starts on SEM_CHUNK_C2 for unaligned SWA tiles."""
        if any_c2 is None:
            any_c2 = self.step_needs_c2(view, index)

        @pl.when(any_c2)
        def _start_c2():
            c2_sem = self.refs.sems.at[SEM_CHUNK_C2, slot]
            c2_cnt = lax.fori_loop(
                0,
                self.num_swa_tiles,
                lambda t, acc: acc
                + self.swa_tiles.start_chunk_c2(
                    view.tile(t),
                    table_slot,
                    slot,
                    t,
                    self.reads_chunks(view, index, t),
                    c2_sem,
                ),
                jnp.int32(0),
            )
            self.refs.swa_cache_meta[META_DMA_COUNT_BASE + slot] = c2_cnt

    def wait_c2_if_needed(self, index) -> None:
        """Cold chunk-2 DMA wait matching start_c2_if_needed(index)."""
        view = self.view(index)
        any_c2 = self.step_needs_c2(view, index)

        @pl.when(any_c2)
        def _wait_c2():
            slot = index & (self.swa_ring_slots - 1)
            cnt = self.refs.swa_cache_meta[META_DMA_COUNT_BASE + slot]
            rows = pl.multiple_of(cnt * CHUNK_ROWS, CHUNK_ROWS)
            pltpu.make_async_copy(
                self.refs.swa_cache.at[pl.ds(0, rows)],
                self.swa_tiles.swa_c2.at[pl.ds(0, rows)],
                self.refs.sems.at[SEM_CHUNK_C2, slot],
            ).wait()

    def wait_chunks(self, index) -> None:
        meta = self.refs.swa_cache_meta
        slot = index & (self.swa_ring_slots - 1)
        if self.collapses_chunk_waits:
            if self.trim_swa:
                # One semaphore counts all the clipped transfers in this slot.
                rows = pl.multiple_of(
                    meta[META_DMA_COUNT_BASE + slot], NUM_SUBLANES
                )
            elif self.static_chunk_dma and not self.rolls_tiles:
                rows = pl.multiple_of(
                    jnp.where(
                        index <= self.last_real,
                        self.num_swa_tiles * self.hot_swa_chunks * CHUNK_ROWS,
                        0,
                    ),
                    CHUNK_ROWS,
                )
                rows *= self.swa_tiles.rows_per_token
            else:
                cnt = meta[META_DMA_COUNT_BASE + slot]
                rows = pl.multiple_of(cnt * CHUNK_ROWS, CHUNK_ROWS)
                rows *= self.swa_tiles.rows_per_token
            dst = self.refs.swa_raw if self.caches_swa else self.refs.swa_ring
            pltpu.make_async_copy(
                self.refs.swa_cache.at[pl.ds(0, rows)],
                dst.at[pl.ds(0, rows)],
                self.refs.sems.at[SEM_CHUNK, slot],
            ).wait()
            return

        if self.caches_swa:
            dma_mask = meta[META_DMA_COUNT_BASE + slot]

            @pl.when(dma_mask != 0)
            def _wait_swa():
                tile = self.view(index).tile(0)
                raw_base = meta[META_RAW_SLOT_BASE + slot] * TILE_ROWS
                sem = self.refs.sems.at[SEM_CHUNK, slot]
                for chunk in range(TILE_CHUNKS):
                    pl.when((dma_mask & (1 << chunk)) != 0)(
                        self.swa_tiles.chunk_copy_to(
                            tile, self.refs.swa_raw, raw_base, chunk, 0, sem
                        ).wait
                    )

            return

        self.for_swa_tiles(
            index,
            lambda view, swa_tile, reads: self.swa_tiles.wait_chunks(
                view.tile(swa_tile),
                slot,
                swa_tile,
                reads,
                self.active_swa_chunks,
                static_size=self.static_chunk_dma,
            ),
        )

    def mask_folded_cold(self, mask_idx, mask_slot, all_aligned_full) -> None:
        """Cold fallback for fast_aligned_swa: waits chunk-2 DMAs if any tile
        is unaligned, folds chunk 0/2 on full unaligned tiles, and masks
        chunk 0/1 on short/padding tiles. Hot aligned-full steps skip this
        entirely with zero VMEM reads/writes."""
        skip = all_aligned_full | (mask_idx > self.last_real)

        @pl.when(jnp.logical_not(skip))
        def _mask_unaligned_short_or_pad():
            self.wait_c2_if_needed(mask_idx)
            cold_view = self.view(mask_idx)

            @pl.loop(0, self.num_swa_tiles)
            def _tile(t):
                tile_t = cold_view.tile(t)
                need_t = self.reads_chunks(cold_view, mask_idx, t)
                full_t = need_t & ((tile_t.hi - tile_t.lo) == NUM_LANES)
                aligned_t = full_t & ((tile_t.lo & (CHUNK_ROWS - 1)) == 0)

                @pl.when(jnp.logical_not(aligned_t))
                def _fix_tile():
                    @pl.when(full_t)
                    def _fold_full():
                        self.swa_tiles.fast_mask_folded_c0_c2(
                            tile_t, mask_slot, t
                        )

                    @pl.when(jnp.logical_not(full_t))
                    def _mask_short():
                        tile_eff = tile_t._replace(
                            hi=jnp.where(need_t, tile_t.hi, tile_t.lo)
                        )
                        self.swa_tiles.mask_chunk(tile_eff, mask_slot, t, 0)
                        self.swa_tiles.mask_chunk(tile_eff, mask_slot, t, 1)

    def mask_swa_tiles(self, index) -> None:
        slot = index & (self.swa_ring_slots - 1)
        if self.fast_aligned_swa:
            view = self.view(index)
            all_aligned_full = jnp.bool_(True)
            for t in range(self.num_swa_tiles):
                tile_t = view.tile(t)
                need_t = self.reads_chunks(view, index, t)
                all_aligned_full = (
                    all_aligned_full
                    & need_t
                    & ((tile_t.hi - tile_t.lo) == NUM_LANES)
                    & ((tile_t.lo & (CHUNK_ROWS - 1)) == 0)
                )
            self.mask_folded_cold(index, slot, all_aligned_full)
            return
        if self.caches_swa:
            raw_slot = (
                slot
                if self.stream_swa
                else self.refs.swa_cache_meta[META_RAW_SLOT_BASE + slot]
            )
            raw_base = raw_slot * TILE_ROWS
            self.swa_tiles.mask_from(
                self.view(index).tile(0),
                self.refs.swa_raw,
                raw_base,
                slot,
                0,
                rows=self.swa_rows,
            )
            return
        self.for_swa_tiles(
            index,
            lambda view, swa_tile, reads: self.swa_tiles.mask(
                view.tile(swa_tile),
                slot,
                swa_tile,
                self.active_swa_chunks,
                is_needed=reads,
            ),
        )

    def padding_copy(self, index):
        refs, heads = self.refs, self.params.num_heads
        zero_tokens = self.params.group
        first = self.end_real + index * zero_tokens
        count = jnp.minimum(zero_tokens, self.end - first)
        if self.is_flat_q:
            return pltpu.make_async_copy(
                refs.zeros.at[pl.ds(0, pl.multiple_of(count * heads, heads))],
                refs.out.at[
                    pl.ds(
                        pl.multiple_of(first * heads, heads),
                        pl.multiple_of(count * heads, heads),
                    )
                ],
                refs.sems.at[SEM_PADDING, 0],
            )
        return pltpu.make_async_copy(
            self.q_rows(refs.zeros, None, pl.ds(0, count)),
            refs.out.at[pl.ds(first, count)],
            refs.sems.at[SEM_PADDING, 0],
        )

    # ------------------------------------------------------------- MXU work
    def q_half(self, slot, row, half: int):
        if self.cur_q_slot_ref is not None:
            heads = self.params.num_heads
            return self.cur_q_slot_ref[
                pl.ds(pl.multiple_of(row * heads, heads), heads),
                pl.ds(half * MXU_TILE, MXU_TILE),
            ]
        if self.is_flat_q:
            heads = self.params.num_heads
            base = (slot * (self.params.group + 1) + row) * heads
            return self.q_nd[
                pl.ds(pl.multiple_of(base, heads), heads),
                pl.ds(half * MXU_TILE, MXU_TILE),
            ]
        return self.q_nd[slot, row, :, pl.ds(half * MXU_TILE, MXU_TILE)]

    def swa_tile_half(self, slot, swa_tile: int, half: int):
        base = (slot * self.num_swa_tiles + swa_tile) * TILE_ROWS
        block = self.swa_nd[
            pl.ds(pl.multiple_of(base, TILE_ROWS), self.swa_rows),
            pl.ds(half * MXU_TILE, MXU_TILE),
        ]
        if self.swa_rows < TILE_ROWS:
            # Supply zeros at the MXU input without writing or reloading
            # the part of the tile no query can see.
            tail = jnp.zeros(
                (TILE_ROWS - self.swa_rows, MXU_TILE), jnp.bfloat16
            )
            return jnp.concatenate([block, tail], axis=0)
        return block

    def swa_pair_half(self, slot, pair: int, half: int):
        num_pairs = self.num_swa_tiles // 2
        base = (slot * num_pairs + pair) * TILE_ROWS
        return self.swa_nd[
            pl.ds(pl.multiple_of(base, TILE_ROWS), TILE_ROWS),
            pl.ds(half * MXU_TILE, MXU_TILE),
        ]

    def paired_swa_pv_lhs(self, parity: int, token: int):
        p = self.p_swa_nd[parity, token]
        zeros = jnp.zeros(p.shape, p.dtype)
        if (token & 1) == 0:
            return jnp.concatenate([p, zeros], axis=1)
        return jnp.concatenate([zeros, p], axis=1)

    def key_tile(self, slot, record_tile: int, block: int, half: int):
        if self.verify_main:
            return self.refs.verify_keys[record_tile][
                slot & (VERIFY_KEY_SLOTS - 1),
                pl.ds(block * MXU_TILE, MXU_TILE),
                pl.ds(half * MXU_TILE, MXU_TILE),
            ]
        return self.keys_nd[
            slot,
            pl.ds(record_tile * RECORD_SLOTS + block * MXU_TILE, MXU_TILE),
            pl.ds(half * MXU_TILE, MXU_TILE),
        ]

    def swa_qk_items(self, index, view, xset) -> list:
        slot = index & (self.swa_ring_slots - 1)
        q_slot = index & (self.q_ring_slots - 1)
        items = []
        if self.pairs_swa:
            num_pairs = self.params.group // 2
            if self.splits_swa_qk:
                half_pairs = num_pairs // 2
                for k in range(half_pairs):
                    p0, p1 = k, k + half_pairs
                    for half in range(NUM_MXUS):
                        matmuls = [
                            (
                                functools.partial(
                                    self.q_half, q_slot, 2 * p0 + sub, half
                                ),
                                xset[0][2 * p0 + sub],
                                functools.partial(
                                    self.q_half, q_slot, 2 * p1 + sub, half
                                ),
                                xset[1][2 * p1 + sub],
                            )
                            for sub in range(2)
                        ]
                        items.append((
                            functools.partial(
                                self.swa_pair_half, slot, p0, half
                            ),
                            functools.partial(
                                self.swa_pair_half, slot, p1, half
                            ),
                            True,
                            matmuls,
                        ))
                return items
            for pair in range(num_pairs):
                matmuls = [
                    (
                        functools.partial(
                            self.q_half, q_slot, 2 * pair + sub, 0
                        ),
                        xset[0][2 * pair + sub],
                        functools.partial(
                            self.q_half, q_slot, 2 * pair + sub, 1
                        ),
                        xset[1][2 * pair + sub],
                    )
                    for sub in range(2)
                ]
                items.append((
                    functools.partial(self.swa_pair_half, slot, pair, 0),
                    functools.partial(self.swa_pair_half, slot, pair, 1),
                    True,
                    matmuls,
                ))
            return items
        for swa_tile in range(self.num_swa_tiles):
            matmuls = []
            for token in self.swa_tile_tokens(swa_tile):
                row = self.member_row(view, swa_tile, token)
                matmuls.append((
                    functools.partial(self.q_half, q_slot, row, 0),
                    xset[0][token],
                    functools.partial(self.q_half, q_slot, row, 1),
                    xset[1][token],
                ))
            items.append((
                functools.partial(self.swa_tile_half, slot, swa_tile, 0),
                functools.partial(self.swa_tile_half, slot, swa_tile, 1),
                True,
                matmuls,
            ))
        return items

    def record_pv_items(
        self, index, yset, parity: int, tiles=None, forwarded=None
    ) -> list:
        """Main P @ V, with optional same-step probabilities by token."""
        key_slot = self.pg_key_slot(index)
        tile_indices = range(self.record_tiles) if tiles is None else tiles
        tail_start = self.params.group - self.tail_count

        def probability(token, block):
            if forwarded is not None and token in forwarded:
                return forwarded[token][block]
            ref = self.p_main_nd if token < tail_start else self.refs.p_main
            return ref[parity, token, :, pl.ds(block * MXU_TILE, MXU_TILE)]

        items = []
        for record_tile in tile_indices:
            for block in range(RECORD_BLOCKS):
                matmuls = [
                    (
                        functools.partial(probability, token, block),
                        yset[0][token],
                        None,
                        yset[1][token],
                    )
                    for token in self.record_tile_tokens(record_tile)
                ]
                items.append((
                    functools.partial(
                        self.key_tile, key_slot, record_tile, block, 0
                    ),
                    functools.partial(
                        self.key_tile, key_slot, record_tile, block, 1
                    ),
                    False,
                    matmuls,
                ))
        return items

    def swa_pv_items(self, index, view, yset, parity: int) -> list:
        """The P @ V of step index's SWA tiles."""
        slot = index & (self.swa_ring_slots - 1)
        items = []
        if self.pairs_swa:
            for pair in range(self.params.group // 2):
                matmuls = [
                    (
                        functools.partial(
                            self.paired_swa_pv_lhs, parity, 2 * pair + sub
                        ),
                        yset[0][2 * pair + sub],
                        None,
                        yset[1][2 * pair + sub],
                    )
                    for sub in range(2)
                ]
                items.append((
                    functools.partial(self.swa_pair_half, slot, pair, 0),
                    functools.partial(self.swa_pair_half, slot, pair, 1),
                    False,
                    matmuls,
                ))
            return items

        def probability(row):
            weights = self.p_swa_nd[parity, row]
            if not self.folded_swa_p:
                return weights
            # The two candidates are 128 rows apart. If the later one
            # precedes the causal end, the earlier one cannot be visible.
            # Softmax already zeroed lanes excluded by the replay floor.
            lane = lax.broadcasted_iota(jnp.int32, (1, NUM_LANES), 1)
            first = self.tile_first_position(view, row)
            low = lane + NUM_LANES >= (view.position(row) + 1) - first
            zero = jnp.zeros_like(weights)
            return jnp.concatenate(
                [jnp.where(low, weights, zero), jnp.where(~low, weights, zero)],
                axis=1,
            )

        for swa_tile in range(self.num_swa_tiles):
            # Short verify reads P in the same iteration that writes it.
            # Q needs a clamped row in a partial run, but softmax writes all
            # six P rows. A static slot lets the compiler forward each one.
            matmuls = [
                (
                    functools.partial(
                        probability,
                        token
                        if self.short_run or self.folded_swa_p
                        else self.member_row(view, swa_tile, token),
                    ),
                    yset[0][token],
                    None,
                    yset[1][token],
                )
                for token in self.swa_tile_tokens(swa_tile)
            ]
            items.append((
                functools.partial(self.swa_tile_half, slot, swa_tile, 0),
                functools.partial(self.swa_tile_half, slot, swa_tile, 1),
                False,
                matmuls,
            ))
        return items

    def key_planes(
        self, slot, base: int, rows: int, offset: int = 0, records=None
    ) -> tuple[jax.Array, ...]:
        """Unpack each word's four FP8 bytes into 128-column planes."""
        words = []
        height = rows // WORD_BYTES
        for byte in range(WORD_BYTES):
            packed = self.words_nd.at[slot][
                pl.ds(base + offset + byte, height, stride=WORD_BYTES)
            ]
            if records is not None:
                row = lax.broadcasted_iota(jnp.int32, packed.shape, 0)
                valid = offset + WORD_BYTES * row + byte < records
                packed = jnp.where(valid, packed, 0)
            words.append(packed)
        return tuple(pltpu.bitcast(x, FP8_DTYPE) for x in byte_planes(words))

    def prepare_qk_halves(self, slot, tile: int, block: int) -> list[jax.Array]:
        """Feed QK from the unpack and store only for the subsequent PV."""
        base = tile * RECORD_SLOTS + block * MXU_TILE
        planes = self.key_planes(slot, base, MXU_TILE)
        width = MXU_TILE // RECORD_WORDS
        halves = []
        for i in range(NUM_MXUS):
            values = jnp.concatenate(
                planes[i * width : (i + 1) * width], axis=1
            )
            # A spilled QK operand may reload from this very store. Keep
            # the store ordered and isolate independent tokens by ref.
            self.refs.verify_keys[tile][
                slot & (VERIFY_KEY_SLOTS - 1),
                pl.ds(block * MXU_TILE, MXU_TILE),
                pl.ds(i * MXU_TILE, MXU_TILE),
            ] = values
            halves.append(values)
        return halves

    def main_qk_items(self, index, view, record_tile: int, xset) -> list:
        """The QK of record tile (record block m on MXU m) with its slots' q
        rows; with pages a slot past the step's tokens takes the zero row, as
        its own may be unwritten."""
        key_slot = self.pg_key_slot(index)
        q_slot = index & (self.q_ring_slots - 1)
        rows = {token: token for token in self.record_tile_tokens(record_tile)}
        if self.is_paged:
            rows = {token: self.member_row(view, 0, token) for token in rows}
        # Delay the unpack until this block's first RHS push. The second
        # push consumes the other half without going through VMEM.
        halves = {}

        def keys(block, half):
            if not self.verify_main:
                return self.key_tile(key_slot, record_tile, block, half)
            if block not in halves:
                halves[block] = self.prepare_qk_halves(
                    key_slot, record_tile, block
                )
            return halves[block][half]

        return [
            (
                functools.partial(keys, 0, half),
                functools.partial(keys, 1, half),
                True,
                [
                    (
                        functools.partial(self.q_half, q_slot, row, half),
                        xset[0][token],
                        None,
                        xset[1][token],
                    )
                    for token, row in rows.items()
                ],
            )
            for half in range(NUM_MXUS)
        ]

    # ------------------------------------------------------------- vector work
    def stage_keys(self, slot, record_tile: int, records=None) -> None:
        """Byte transposes record tile's words in key slot into its keys in
        32-word strips to avoid register spills; with records, rows from
        records on zero."""
        refs = self.refs
        strip_rows = 32 * WORD_BYTES
        keys_dst = (
            self.keys_nh
            if self.params.main == MAIN_WORDS and self.params.group == 6
            else refs.keys_ring
        )
        base = record_tile * RECORD_SLOTS
        for offset in range(0, RECORD_SLOTS, strip_rows):
            planes = self.key_planes(slot, base, strip_rows, offset, records)
            for byte, plane in enumerate(planes):
                keys_dst[
                    slot,
                    pl.ds(base + offset, strip_rows),
                    pl.ds(byte * RECORD_WORDS, RECORD_WORDS),
                ] = plane

    def stage_step_keys(self, index, record_tile: int) -> None:
        """Byte transposes step index's record tile."""
        step_slot = index & (KEY_SLOTS - 1)
        if not self.is_paged:
            self.stage_keys(step_slot, record_tile)
            return
        if self.caches_pages:
            meta = self.refs.swa_cache_meta

            @pl.when(meta[META_PG_DMA_BASE + step_slot] != 0)
            def _stage_pg():
                pg_slot = meta[META_PG_SLOT_BASE + step_slot]
                self.stage_keys(
                    pg_slot,
                    record_tile,
                    self.tile_records(self.view(index), index),
                )

            return
        self.stage_keys(
            step_slot, record_tile, self.tile_records(self.view(index), index)
        )

    def record_scale_tiles(
        self,
        key_slot,
        token: int,
        count=1,
        bitmap_slot=None,
        bitmap_offset=0,
        query=None,
    ) -> list[jax.Array]:
        """List of SCALE_TILES (1, NUM_LANES) record scale tiles for token."""
        if self.params.is_verify:
            # A row of [T, 512] shares each vector with seven other queries.
            # Read that vector in-place rather than transposing the scale table.
            first = pl.multiple_of(query & -NUM_SUBLANES, NUM_SUBLANES)
            rotation = (-query) & (NUM_SUBLANES - 1)
            block = self.scales_nd[pl.ds(first, NUM_SUBLANES), :]
            return [
                pltpu.roll(block[:, col : col + NUM_LANES], rotation, 0)[:1]
                for col in range(0, RECORD_SLOTS, NUM_LANES)
            ]
        if self.is_paged:
            bslot = key_slot if bitmap_slot is None else bitmap_slot
            row = bslot * BITMAP_TILE_ROWS + bitmap_offset + token
            bits = self.bitmap_nd[pl.ds(row, 1), :]
            bits = jnp.where(token < count, bits, 0)
        record_tile = 0 if self.is_paged else token
        scales = []
        for lanes in range(SCALE_TILES):
            first = record_tile * RECORD_SLOTS + lanes * NUM_LANES
            scale = self.scales_nd[key_slot, 0, pl.ds(first, NUM_LANES)]
            scale = scale.reshape(1, NUM_LANES)
            if self.is_paged:
                is_selected = lax.shift_right_logical(bits, lanes) & 1
                scale = jnp.where(is_selected != 0, scale, 0.0)
            scales.append(scale)
        return scales

    def pop_swa_scores(self, token: int, xset) -> jax.Array:
        if self.splits_swa_qk:
            mxu = 0 if token < self.params.group // 2 else 1
            return pltpu.matmul_pop(xset[mxu][token])
        return pltpu.matmul_pop(xset[0][token]) + pltpu.matmul_pop(
            xset[1][token]
        )

    def swa_softmax(
        self, logits, parity: int, token: int, sink
    ) -> tuple[jax.Array, jax.Array]:
        """Store SWA weights for PV and return the row anchor and sum terms."""
        refs = self.refs
        anchor = jnp.maximum(sink, logits.max(axis=1, keepdims=True))
        p = jnp.exp2(logits - lane_tiles(anchor, SWA_LANE_TILES))
        refs.p_swa[parity, token] = p.astype(jnp.bfloat16)
        if not self.has_main:
            p = swa_only_sum_terms(p)
        sums = p[:, :NUM_LANES] + p[:, NUM_LANES:]
        return anchor, sums

    def swa_softmax_folded(
        self, view, parity: int, token: int, xset, sink, score_scale=None
    ) -> tuple[jax.Array, jax.Array]:
        """Bit-exact folded SWA softmax for window width <= NUM_LANES: folds
        the (H, 256) tile scores into (H, 128) using mutual exclusivity of
        columns l and l + 128, halving EUP ops and live logits registers."""
        refs = self.refs
        scores = self.pop_swa_scores(token, xset)
        lo, hi = view.window(token)
        scale = self.score_scale if score_scale is None else score_scale
        first_pos = self.tile_first_position(view, token)
        if self.pairs_swa:
            half_scores = (
                scores[:, :NUM_LANES]
                if (token & 1) == 0
                else scores[:, NUM_LANES:]
            )
            in_win = folded_swa_in_window(first_pos, lo, hi)
            logits = jnp.where(in_win, half_scores * scale, -jnp.inf)
            anchor = jnp.maximum(sink, logits.max(axis=1, keepdims=True))
            p_folded = jnp.exp2(logits - anchor)
            refs.p_swa[parity, token] = p_folded.astype(jnp.bfloat16)
        else:
            low, high = scores[:, :NUM_LANES], scores[:, NUM_LANES:]
            if (
                self.params.is_verify
                and self.score_scale >= jnp.finfo(jnp.float32).tiny
            ):
                # A positive scale preserves -inf. Select the score and
                # sentinel before multiplying, so only one half stays live.
                # Invalid lanes have zero weight in both halves after exp2.
                in_lo, valid = verify_swa_lanes(first_pos, lo, hi)
                in_hi = ~in_lo
                logits = (
                    jnp.where(
                        valid & in_hi,
                        high,
                        jnp.where(valid & in_lo, low, -jnp.inf),
                    )
                    * scale
                )
            else:
                in_win = swa_in_window(first_pos, lo, hi)
                in_lo = in_win[:, :NUM_LANES]
                in_hi = in_win[:, NUM_LANES:]
                folded_scores = jnp.where(in_lo, low, high)
                logits = jnp.where(
                    in_lo | in_hi, folded_scores * scale, -jnp.inf
                )
            # With main records, verify can use the existing row-max replay
            # for out-of-range sums. Skip the per-query SWA reduction and
            # the dependent shift of every record logit in the common case.
            if self.verify_main:
                anchor = jnp.zeros_like(sink)
            else:
                anchor = jnp.maximum(sink, logits.max(axis=1, keepdims=True))
            p_folded = jnp.exp2(logits - anchor)
            # Verify can round once before expanding the two masked halves.
            # The denominator with main records still uses the FP32 weights.
            weights = (
                p_folded.astype(jnp.bfloat16)
                if self.params.is_verify
                else p_folded
            )
            if self.folded_swa_p:
                refs.p_swa[parity, token] = weights
                return anchor, swa_only_sum_terms(p_folded)
            p_lo = jnp.where(in_lo, weights, jnp.zeros_like(weights))
            p_hi = jnp.where(in_hi, weights, jnp.zeros_like(weights))
            refs.p_swa[parity, token] = jnp.concatenate(
                [p_lo, p_hi], axis=1
            ).astype(jnp.bfloat16)
        if not self.has_main:
            p_folded = swa_only_sum_terms(p_folded)
        return anchor, p_folded

    def swa_softmax_step(self, view, parity: int, xset) -> None:
        """Runs SWA softmax for all tokens in the step. With main records,
        waves tokens via a non-negative dependency so completed logits
        registers free before the next wave pops."""
        sink = self.sink_nd[...]
        lane = lax.broadcasted_iota(jnp.int32, sink.shape, 1)
        packed_sink = None
        prev_sums = None
        if self.params.group >= 6:
            wave = (
                self.params.group
                if self.is_paged_qp
                else (4 if self.params.main == MAIN_WORDS else 2)
            )
        else:
            wave = 2 if self.folds_swa_logits else 1
        scale_v = None
        for token in range(self.params.group):
            if self.has_main and token > 0 and (token % wave == 0):
                # sums >= 0 (or NaN), so sums < -1.0 is always False; this
                # orders wave k+1's logits after wave k's exp2 frees vregs.
                base_scale = jnp.where(prev_sums < -1.0, 0.0, self.score_scale)
                scale_v = (
                    base_scale
                    if self.folds_swa_logits
                    else lane_tiles(base_scale, SWA_LANE_TILES)
                )
            if self.folds_swa_logits:
                anchor, prev_sums = self.swa_softmax_folded(
                    view, parity, token, xset, sink, score_scale=scale_v
                )
            else:
                scores = self.pop_swa_scores(token, xset)
                lo, hi = view.window(token)
                scale = self.score_scale if scale_v is None else scale_v
                logits = jnp.where(
                    swa_in_window(
                        self.tile_first_position(view, token), lo, hi
                    ),
                    scores * scale,
                    -jnp.inf,
                )
                anchor, prev_sums = self.swa_softmax(
                    logits, parity, token, sink
                )
            sums = prev_sums
            diff = sink - anchor
            if self.params.is_verify:
                # Avoid a cross-token dependency through the packed sink.
                # Keep its original lane so the FP32 reduction order is
                # unchanged, even when the SWA-only sum never reaches VMEM.
                sums = sums + jnp.where(lane == token, jnp.exp2(diff), 0.0)
            if self.has_main:
                self.refs.part_sum[parity, token] = sums
                if not self.verify_main:
                    self.refs.anchors[parity, token] = anchor
            elif self.params.is_verify:
                self.refs.inv_den[parity, token] = inverse_lanes(sums)
            else:
                self.refs.inv_den[parity, token] = sums
            if self.params.is_verify:
                continue
            packed_sink = (
                diff
                if packed_sink is None
                else jnp.where(lane == token, diff, packed_sink)
            )
        if self.params.is_verify:
            return
        sink_exp = jnp.exp2(packed_sink)
        if self.has_main:
            self.refs.sink_exp[parity] = sink_exp
        else:
            for token in range(self.params.group):
                lanes = self.refs.inv_den[parity, token] + jnp.where(
                    lane == token, sink_exp, 0.0
                )
                self.refs.inv_den[parity, token] = inverse_lanes(lanes)

    def tile_first_position(self, view, token: int):
        if self.params.is_verify:
            # Verify has one run, so all queries use the same tile.
            tile = view.tile(0)
            if self.swa_rows < TILE_ROWS:
                return verify_window_origin(tile)
            return tile.first_position
        if self.params.layout == TOKEN_TILES:
            return view.tile(token).first_position
        return jnp.where(
            token < view.split,
            view.tile(0).first_position,
            view.tile(1).first_position,
        )

    def main_softmax(
        self,
        index,
        view,
        parity: int,
        token: int,
        xset,
        sink_exp,
        step_flag=None,
        forward_to=None,
        *,
        before_swa=False,
    ):
        """The token's main scores into P and 1 / den, tiled per MXU/128-lane
        strip to cut peak live registers 4x; folds its (1, 128) row-reduced
        overflow flag into step_flag and returns the updated flag. Before
        SWA, return the record sum instead and finish the denominator
        only after the window sum becomes available."""
        refs = self.refs
        step_slot = index & (KEY_SLOTS - 1)
        key_slot = self.pg_key_slot(index)
        if self.verify_main and not self.short_run:
            # Adjacent tokens share a scale vector. Align it once per view
            # rather than loading and rotating all four strips per token.
            rows = view.cached(
                ("verify_scales",),
                lambda: verify_run_rows(
                    self.scales_nd, view, self.params.num_tokens
                ),
            )
            scale_tiles = [
                rows[token : token + 1, col : col + NUM_LANES]
                for col in range(0, RECORD_SLOTS, NUM_LANES)
            ]
        else:
            scale_tiles = self.record_scale_tiles(
                key_slot,
                token,
                view.count,
                bitmap_slot=step_slot,
                bitmap_offset=view.first & (NUM_SUBLANES - 1),
                query=view.token(token) if self.params.is_verify else None,
            )
        if self.is_paged and self.params.writes_keys:
            refs.token_scales[
                step_slot,
                pl.ds(0, 1),
                pl.ds(token * RECORD_SLOTS, RECORD_SLOTS),
            ] = jnp.concatenate(scale_tiles, axis=1)
        neg_anchor = 0.0 if self.verify_main else -refs.anchors[parity, token]
        lane = lax.broadcasted_iota(
            jnp.int32, (self.params.num_heads, NUM_LANES), 1
        )
        if before_swa:
            assert self.short_run and self.verify_main
            terms = []
        else:
            lanes = refs.part_sum[parity, token]
            if not self.verify_main:
                lanes = lanes + jnp.where(lane == token, sink_exp, 0.0)
        scores_pair = (
            pltpu.matmul_pop(xset[0][token]),
            pltpu.matmul_pop(xset[1][token]),
        )
        for m in range(NUM_MXUS):
            scores_m = scores_pair[m]
            strips = []
            for sub in range(2):
                tile_idx = m * 2 + sub
                s_tile = scale_tiles[tile_idx]
                if self.params.is_verify:
                    n = refs.counts[view.token(token)]
                    is_used = tile_idx * NUM_LANES + lane < n
                    factor = s_tile * self.score_scale
                else:
                    is_used = s_tile > 0.0
                    factor = jnp.where(is_used, s_tile * self.score_scale, 0.0)
                sc = scores_m[:, sub * NUM_LANES : (sub + 1) * NUM_LANES]
                p_tile = jnp.exp2(
                    jnp.where(is_used, sc * factor + neg_anchor, -jnp.inf)
                )
                if before_swa:
                    terms.append(p_tile)
                else:
                    lanes = lanes + p_tile
                part = (p_tile * s_tile).astype(jnp.bfloat16)
                if forward_to is not None:
                    strips.append(part)
                else:
                    refs.p_main[
                        parity, token, :, pl.ds(tile_idx * NUM_LANES, NUM_LANES)
                    ] = part
            if forward_to is not None:
                forward_to.append(jnp.concatenate(strips, axis=1))
        if before_swa:
            return (terms[0] + terms[1]) + (terms[2] + terms[3])
        return self.finish_denominator(view, parity, token, lanes, step_flag)

    def finish_denominator(self, view, parity, token, lanes, step_flag):
        """Normalize the combined FP32 sum and update the replay flag."""
        inverse = inverse_lanes(lanes)
        self.refs.inv_den[parity, token] = inverse
        in_range = inverse >= 1.0 / DEN_HIGH
        if self.verify_main:
            # A zero or subunit denominator gives an infinite or large
            # inverse. Ordered comparisons also reject a nonfinite result.
            in_range = in_range & (inverse <= 1.0)
        tok_flag = jnp.where(in_range, 0.0, 1.0).max(axis=0, keepdims=True)
        tok_flag = jnp.where(token < view.count, tok_flag, 0.0)
        return (
            tok_flag if step_flag is None else jnp.maximum(step_flag, tok_flag)
        )

    def step_rope(self, index) -> tuple[jax.Array, jax.Array]:
        """rope_lanes of step index's slots, (G, NUM_LANES) each."""
        if self.params.is_verify:
            view = self.view(index)
            if self.expand_rope:
                tokens = self.params.num_tokens
                group = self.params.group
                cos = verify_run_rows(self.rope_nd, view, tokens)
                sin = verify_run_rows(self.rope_nd, view, tokens, base=tokens)
                return cos[:group], sin[:group]
            return self.compact_rope(
                [view.token(i) for i in range(self.params.group)]
            )
        slot = index & (self.q_ring_slots - 1)
        return self.rope_rows(slot, self.rope_lanes_of(self.view(index)))

    def compact_rope(self, tokens):
        rows = jnp.concatenate(
            [self.rope_nd[pl.ds(token, 1), :] for token in tokens], axis=0
        )
        rows = jnp.pad(rows, ((0, 0), (0, NUM_LANES - ROPE_DIM)))
        return rope_lanes(rows, jnp.zeros(rows.shape, jnp.int32))

    def bind_q_slot(self, q_index):
        if not self.is_flat_q:
            return None
        heads = self.params.num_heads
        stride = (self.params.group + 1) * heads
        slot = q_index & (self.q_ring_slots - 1)
        return self.q_nd.at[pl.ds(pl.multiple_of(slot * stride, heads), stride)]

    def bind_out_slot(self, out_index):
        if not self.is_flat_q:
            return None
        heads = self.params.num_heads
        stride = self.params.group * heads
        slot = out_index & (self.out_slots - 1)
        return self.refs.out_ring.at[
            pl.ds(pl.multiple_of(slot * stride, heads), stride)
        ]

    def store_out_strip(self, out_slot, token, col: int, strip) -> None:
        packed = strip.astype(self.refs.out_ring.dtype)
        cols = pl.ds(col, NUM_LANES)
        if self.cur_out_slot_ref is not None:
            heads = self.params.num_heads
            self.cur_out_slot_ref[pl.ds(token * heads, heads), cols] = packed
        elif self.is_flat_q:
            heads = self.params.num_heads
            base = (out_slot * self.params.group + token) * heads
            self.refs.out_ring[
                pl.ds(pl.multiple_of(base, heads), heads), cols
            ] = packed
        else:
            self.refs.out_ring[out_slot, token, :, cols] = packed

    def store_output_half(
        self, out_slot, token, inverse, col: int, half, rope=None
    ) -> None:
        """Normalizes and stores one MXU half (two 128-lane strips), rotating
        the second strip with inverse RoPE when rope is given."""
        s0 = half[:, :NUM_LANES] * inverse
        s1 = half[:, NUM_LANES:] * inverse
        self.store_out_strip(out_slot, token, col, s0)
        if rope is not None:
            s1 = rotate_rope(s1, *rope)
        self.store_out_strip(out_slot, token, col + NUM_LANES, s1)

    def output(self, index, parity: int, token: int, acc0, acc1, rope) -> None:
        """Pops (acc0, acc1), normalizes, rotates, and stores step index's
        token output, popping and storing o0 before popping o1 to cut vregs."""
        out_slot = index & (self.out_slots - 1)
        inverse = self.inv_den_nd[parity, token]
        rows = tuple(lanes[token : token + 1] for lanes in rope)
        self.store_output_half(
            out_slot, token, inverse, 0, pltpu.matmul_pop(acc0)
        )
        self.store_output_half(
            out_slot,
            token,
            inverse,
            2 * NUM_LANES,
            pltpu.matmul_pop(acc1),
            rows,
        )

    def store_flags(self, index, flag) -> None:
        """Step index's flag: the (1, NUM_LANES) max over its tokens' rows."""
        block = lax.shift_right_logical(index, 3)
        sublane = index & (NUM_SUBLANES - 1)
        rows = self.refs.flags[block]
        is_row = lax.broadcasted_iota(jnp.int32, rows.shape, 0) == sublane
        self.refs.flags[block] = jnp.where(
            is_row, jnp.maximum(rows, flag), rows
        )

    # ------------------------------------------------------------- steps
    def verify_step_sem(self, index):
        """One counter per consumer step, indexed by its window slot.

        Q and record prefetch leads are shorter than the ring. With records
        the output ring has the same depth: after the step consumes the
        counter, its store is the first credit for the next trip around.
        """
        slot = (index + 1) & (self.swa_ring_slots - 1)
        return self.refs.sems.at[SEM_CHUNK, slot]

    def wait_verify_step(self, index):
        """Wait once for all transfers due at this step, counting bytes."""
        refs = self.refs
        slot = (index + 1) & (self.swa_ring_slots - 1)
        window = refs.swa_cache_meta[META_DMA_COUNT_BASE + slot]
        count = self.copy_count(index, self.view(index))
        heads = self.params.num_heads
        if self.verify_main:
            # The clipped window and records are in 128-word rows. Each
            # BF16 head of Q and O spans two such rows. The first traversal
            # does not have an earlier output to retire.
            old = index - self.lag - self.out_slots
            written = self.view(jnp.maximum(old, 0)).count
            head_rows = self.swa_tiles.rows_per_token * heads
            rows = (RECORD_SLOTS + head_rows) * count + window
            rows += jnp.where(old >= 0, written * head_rows, 0)
            rows = pl.multiple_of(rows, NUM_SUBLANES)
            # As in wait_chunks, the descriptor specifies only the wait
            # size. No data is copied here.
            src = refs.records.at[pl.ds(0, rows)]
            dst = refs.words_ring.reshape(-1, RECORD_WORDS).at[pl.ds(0, rows)]
        else:
            # SWA-only streams read full pages and have a deeper output ring.
            assert not self.trim_swa
            rows = pl.multiple_of(
                count * heads + window * CHUNK_ROWS, CHUNK_ROWS
            )
            src = refs.q.at[pl.ds(0, rows)]
            dst = refs.q_ring.at[pl.ds(0, rows)]
        pltpu.make_async_copy(src, dst, self.verify_step_sem(index)).wait()

    def wait_dmas(self, index, stage: int) -> None:
        """Unconditional DMA waits at the top of step/logits_step so data is
        ready before compute without delaying push(0) behind DMA starts."""
        if self.join_verify_dmas and stage > 0:
            self.wait_verify_step(index)
            if stage >= self.lag and not self.verify_main:
                self.out_copy(index - self.lag - self.out_slots).wait()
            return
        if self.params.is_verify:
            # QK reads Q and records for i, while masking needs SWA for
            # i+1. The prologue already waited for the first Q and records.
            if stage > 0:
                if self.has_main:
                    self.move_records(index, start=False)
                self.move_tokens(index, start=False)
        else:
            if self.has_main and not self.is_paged:
                self.move_records(index + 1, start=False)
            self.move_tokens(index + 1, start=False)
        if self.fast_paged_dmas:
            self.move_paged_bitmap(index + 2, start=False)
        if not self.caches_swa:
            self.move_tables(index + self.chunk_lead, start=False)
        if self.stream_swa or not self.caches_swa:
            self.wait_chunks(index + (1 if self.params.is_verify else 2))
        if stage >= self.lag:
            self.out_copy(index - self.lag - self.out_slots).wait()
            if self.params.writes_keys:
                if not self.is_paged:
                    self.move_writebacks(
                        index - WRITEBACK_LAG + self.writeback_ahead,
                        start=False,
                    )
                elif self.fast_paged_dmas:
                    self.move_writebacks(index - WRITEBACK_LAG, start=False)

    def start_token_tile_dmas(self, index) -> TokenTileDma:
        """Starts the non-per-tile prefetch DMAs (records + q) for an unrolled
        TOKEN_TILES step and returns context for per-tile interleaving."""
        refs = self.refs
        if self.has_main and not self.is_paged:
            self.move_records(index + self.key_lead, start=True)
        q_idx = index + self.q_lead
        q_view = self.view(q_idx)
        q_slot = q_idx & (self.q_ring_slots - 1)
        token_sem = refs.sems.at[SEM_TOKEN, q_slot]
        self.q_hbm_copy(
            q_view.first, q_slot, 0, self.copy_count(q_idx, q_view), token_sem
        ).start()
        tbl_idx = index + self.table_lead
        tbl_slot = tbl_idx & (TABLE_SLOTS - 1)
        tbl_view = None if self.caches_full_table else self.view(tbl_idx)
        chunk_idx = index + self.chunk_lead
        chunk_tbl_slot = chunk_idx & (TABLE_SLOTS - 1)
        chunk_slot = chunk_idx & (self.swa_ring_slots - 1)
        chunk_view = self.view(chunk_idx)
        return TokenTileDma(
            q_view=q_view,
            q_slot=q_slot,
            token_sem=token_sem,
            tbl_view=tbl_view,
            tbl_slot=tbl_slot,
            chunk_idx=chunk_idx,
            chunk_view=chunk_view,
            chunk_tbl_slot=chunk_tbl_slot,
            chunk_slot=chunk_slot,
            chunk_live=chunk_idx <= self.last_real,
        )

    def emit_token_tile_dmas(
        self,
        index,
        dma_ctx: TokenTileDma,
        mask_view,
        mask_slot,
        start_tok: int,
        end_tok: int,
        chunk_total,
        all_full_mask,
        any_c2_next,
    ):
        """Starts per-token rope, table, and SWA chunk DMAs and masks (or
        collects fast_aligned_swa flags for) tokens [start_tok, end_tok)."""
        stop = min(end_tok, self.num_swa_tiles)
        for dma_tok in range(start_tok, stop):
            self.token_rope_copy(
                dma_ctx.q_view, dma_tok, dma_ctx.q_slot, dma_ctx.token_sem
            ).start()
            if not self.caches_full_table:
                self.swa_tiles.table_copy(
                    dma_ctx.tbl_view.tile(dma_tok), dma_ctx.tbl_slot, dma_tok
                ).start()
            c_tile = dma_ctx.chunk_view.tile(dma_tok)
            c_need = self.reads_chunks(
                dma_ctx.chunk_view, dma_ctx.chunk_idx, dma_tok
            )
            chunk_total = chunk_total + self.swa_tiles.start_chunks(
                c_tile,
                dma_ctx.chunk_tbl_slot,
                dma_ctx.chunk_slot,
                dma_tok,
                c_need,
                self.hot_swa_chunks,
                static_size=self.static_chunk_dma,
                static_first=self.static_first_chunk,
                batch_lookups=not self.stages_words,
                step_live=dma_ctx.chunk_live,
            )
            m_tile = mask_view.tile(dma_tok)
            m_need = self.reads_chunks(mask_view, index + 1, dma_tok)
            if self.fast_aligned_swa:
                any_c2_next = any_c2_next | (
                    c_need
                    & (c_tile.lo < c_tile.hi)
                    & (c_tile.first_position + 2 * CHUNK_ROWS < c_tile.hi)
                )
                all_full_mask = (
                    all_full_mask
                    & m_need
                    & ((m_tile.hi - m_tile.lo) == NUM_LANES)
                    & ((m_tile.lo & (CHUNK_ROWS - 1)) == 0)
                )
            else:
                self.swa_tiles.mask(
                    m_tile,
                    mask_slot,
                    dma_tok,
                    self.active_swa_chunks,
                    is_needed=m_need,
                )
        return max(start_tok, stop), chunk_total, all_full_mask, any_c2_next

    def start_dmas(self, index) -> None:
        """Prefetch DMA starts issued mid-step so their scalar address
        calculations pack 100% inside the MXU stream instead of stalling
        push(0) at the top or out_copy.start() at the bottom."""
        if self.has_main and not self.is_paged:
            self.move_records(index + self.key_lead, start=True)
        self.move_tokens(index + self.q_lead, start=True)
        if not self.caches_swa:
            self.move_tables(index + self.table_lead, start=True)
        if self.stream_swa or not self.caches_swa:
            self.start_chunks(index + self.chunk_lead)

    def prepare_cold_swa_dmas(self, index):
        """Computes SWA/table cache check metadata before out_copy.start() so
        all scalar checks overlap the compute body instead of stalling behind
        out_copy.start()."""
        if self.stream_swa or not (
            self.caches_swa and not self.is_paged and self.collapses_chunk_waits
        ):
            return None
        meta = self.refs.swa_cache_meta
        tbl_wait_slot = (index + self.chunk_lead) & (TABLE_SLOTS - 1)
        chunk_wait_slot = (index + 2) & (self.swa_ring_slots - 1)
        chunk_cnt = meta[META_DMA_COUNT_BASE + chunk_wait_slot]

        if self.caches_full_table:
            tbl_started = jnp.bool_(False)
            tbl_tile = tbl_entry = next_tslot = None
            tbl_need = jnp.bool_(False)
        else:
            tbl_started = meta[META_TBL_STARTED_BASE + tbl_wait_slot] != 0
            tbl_start_idx = index + self.table_lead
            tbl_tile = self.view(tbl_start_idx).tile(0)
            tbl_entry = self.swa_tiles.first_entry(tbl_tile)
            tbl_need, next_tslot = self.check_table_cache(
                tbl_start_idx & (TABLE_SLOTS - 1),
                tbl_start_idx <= self.last_real,
                tbl_entry,
                META_CUR_TBL_ENTRY,
                META_CUR_TBL_SLOT,
                META_TBL_SLOT_BASE,
                META_TBL_STARTED_BASE,
            )

        swa_start_idx = index + self.chunk_lead
        swa_start_slot = swa_start_idx & (self.swa_ring_slots - 1)
        swa_tile = self.view(swa_start_idx).tile(0)
        raw_slot, already, need_mask, swa_miss = self.check_swa_cache(
            swa_start_slot, swa_tile, swa_start_idx <= self.last_real
        )
        return (
            tbl_wait_slot,
            tbl_started,
            chunk_wait_slot,
            chunk_cnt,
            tbl_tile,
            tbl_entry,
            tbl_need,
            next_tslot,
            swa_start_slot,
            swa_tile,
            raw_slot,
            already,
            need_mask,
            swa_miss,
        )

    def end_dmas(self, index, has_output: bool, *, cold_swa=None) -> None:
        """End-of-step writeback/out_copy.start + SWA/table DMAs. For cached
        ONE_RUN non-paged steps, cache checks are hoisted before
        out_copy.start() so the 85%+ hot path has zero scalar-only tail."""
        if self.params.writes_keys and not self.is_paged:
            self.move_writebacks(index + self.writeback_ahead, start=True)
        if has_output:
            self.out_copy(index - self.lag).start()
        if self.stream_swa:
            return
        if not (
            self.caches_swa and not self.is_paged and self.collapses_chunk_waits
        ):
            if not self.caches_swa:
                return
            self.move_tables(index + self.chunk_lead, start=False)
            if self.is_paged:
                self.move_records(index + 2, start=False)
            self.wait_chunks(index + 2)
            if has_output and self.is_paged and self.params.writes_keys:
                wb_idx = (
                    index - WRITEBACK_LAG
                    if self.is_paged_qp
                    else index - 1 - WRITEBACK_LAG
                )
                self.move_writebacks(wb_idx, start=False)
            self.move_tables(index + self.table_lead, start=True)
            if self.is_paged:
                self.move_records(index + self.key_lead, start=True)
            self.start_chunks(index + self.chunk_lead)
            return

        if cold_swa is None:
            cold_swa = self.prepare_cold_swa_dmas(index)
        (
            tbl_wait_slot,
            tbl_started,
            chunk_wait_slot,
            chunk_cnt,
            tbl_tile,
            tbl_entry,
            tbl_need,
            next_tslot,
            swa_start_slot,
            swa_tile,
            raw_slot,
            already,
            need_mask,
            swa_miss,
        ) = cold_swa
        meta = self.refs.swa_cache_meta

        cold_cond = (
            (chunk_cnt > 0) | swa_miss
            if self.caches_full_table
            else tbl_started | (chunk_cnt > 0) | tbl_need | swa_miss
        )

        @pl.when(cold_cond)
        def _cold_swa_dmas():
            if not self.caches_full_table:

                @pl.when(tbl_started)
                def _wt_tbl():
                    tslot = meta[META_TBL_SLOT_BASE + tbl_wait_slot]
                    self.swa_tiles.windows.copy(
                        0, tslot, self.swa_tiles.table_sems.at[tslot]
                    ).wait()

            @pl.when(chunk_cnt > 0)
            def _wt_chunks():
                rows = pl.multiple_of(chunk_cnt * CHUNK_ROWS, CHUNK_ROWS)
                rows *= self.swa_tiles.rows_per_token
                pltpu.make_async_copy(
                    self.refs.swa_cache.at[pl.ds(0, rows)],
                    self.refs.swa_raw.at[pl.ds(0, rows)],
                    self.refs.sems.at[SEM_CHUNK, chunk_wait_slot],
                ).wait()

            if not self.caches_full_table:

                @pl.when(tbl_need)
                def _st_tbl():
                    self.swa_tiles.table_copy(tbl_tile, next_tslot, 0).start()
                    meta[META_CUR_TBL_ENTRY] = tbl_entry
                    meta[META_CUR_TBL_SLOT] = next_tslot

            @pl.when(swa_miss)
            def _st_chunks():
                self.start_cached_swa_chunks(
                    swa_start_slot,
                    tbl_wait_slot,
                    swa_tile,
                    raw_slot,
                    already,
                    need_mask,
                )

    def prepare_cold_paged_dmas(self, index):
        """Computes all paged/SWA/table/stage cache checks during Phase 3
        (hidden behind main_qk MXU work) and updates per-slot SMEM metadata so
        the ~90% hot path needs only one branch after Phase 4."""
        meta = self.refs.swa_cache_meta
        need_stage = (
            meta[META_PG_DMA_BASE + ((index + 1) & (KEY_SLOTS - 1))] != 0
        )
        tbl_wait_slot = (index + self.chunk_lead) & (TABLE_SLOTS - 1)
        pg_wait_slot = (index + 2) & (KEY_SLOTS - 1)
        chunk_wait_slot = (index + 2) & (self.swa_ring_slots - 1)

        rec_started = meta[META_REC_STARTED_BASE + tbl_wait_slot] != 0
        need_pg_wait = meta[META_PG_DMA_BASE + pg_wait_slot] != 0
        chunk_cnt = meta[META_DMA_COUNT_BASE + chunk_wait_slot]

        tbl_start_idx = index + self.table_lead
        tbl_start_slot = tbl_start_idx & (TABLE_SLOTS - 1)
        tbl_is_real = tbl_start_idx <= self.last_real
        tbl_tile = self.view(tbl_start_idx).tile(0)
        if self.caches_full_table:
            tbl_started = tbl_need = jnp.bool_(False)
        else:
            tbl_started = meta[META_TBL_STARTED_BASE + tbl_wait_slot] != 0
            tbl_need, _ = self.check_table_cache(
                tbl_start_slot,
                tbl_is_real,
                self.swa_tiles.first_entry(tbl_tile),
                META_CUR_TBL_ENTRY,
                META_CUR_TBL_SLOT,
                META_TBL_SLOT_BASE,
                META_TBL_STARTED_BASE,
            )

        rec_need, _ = self.check_table_cache(
            tbl_start_slot,
            tbl_is_real,
            self.record_windows.first(tbl_tile.request * self.pages_per_seq),
            META_CUR_REC_ENTRY,
            META_CUR_REC_SLOT,
            META_REC_SLOT_BASE,
            META_REC_STARTED_BASE,
        )

        pg_start_idx = index + self.key_lead
        pg_view = self.view(pg_start_idx)
        pg_tile = pg_view.tile(0)
        pg_is_real = pg_start_idx <= self.last_real
        need_pg_start, _ = self.check_paged_cache(
            pg_start_idx & (KEY_SLOTS - 1),
            pg_tile.request,
            self.tile_records(pg_view, pg_start_idx),
            pg_is_real,
        )

        swa_start_idx = index + self.chunk_lead
        if self.key_lead == self.chunk_lead:
            swa_is_needed, swa_tile = pg_is_real, pg_tile
        else:
            swa_is_needed = swa_start_idx <= self.last_real
            swa_tile = self.view(swa_start_idx).tile(0)
        _, already, need_mask, swa_miss = self.check_swa_cache(
            swa_start_idx & (self.swa_ring_slots - 1), swa_tile, swa_is_needed
        )

        cold_cond = (
            need_stage
            | rec_started
            | need_pg_wait
            | (chunk_cnt > 0)
            | rec_need
            | need_pg_start
            | swa_miss
        )
        if not self.caches_full_table:
            cold_cond = cold_cond | tbl_started | tbl_need
        return (cold_cond, swa_miss, already, need_mask)

    def end_paged_cold_dmas(self, index, cold_paged) -> None:
        """Executes all cold paged/SWA/table DMAs and key staging behind one
        branch so hot steps have zero scalar-only tail after out_copy.start."""
        cold_cond, swa_miss, already, need_mask = cold_paged
        meta = self.refs.swa_cache_meta

        @pl.when(cold_cond)
        def _cold_paged():
            stage_slot = (index + 1) & (KEY_SLOTS - 1)

            @pl.when(meta[META_PG_DMA_BASE + stage_slot] != 0)
            def _stage_pg():
                pg_slot = meta[META_PG_SLOT_BASE + stage_slot]
                self.stage_keys(
                    pg_slot,
                    0,
                    self.tile_records(self.view(index + 1), index + 1),
                )

            tbl_wait_slot = (index + self.chunk_lead) & (TABLE_SLOTS - 1)
            if not self.caches_full_table:

                @pl.when(meta[META_TBL_STARTED_BASE + tbl_wait_slot] != 0)
                def _wt_tbl():
                    tslot = meta[META_TBL_SLOT_BASE + tbl_wait_slot]
                    self.swa_tiles.windows.copy(
                        0, tslot, self.swa_tiles.table_sems.at[tslot]
                    ).wait()

            @pl.when(meta[META_REC_STARTED_BASE + tbl_wait_slot] != 0)
            def _wt_rec_tbl():
                rslot = meta[META_REC_SLOT_BASE + tbl_wait_slot]
                self.record_windows.copy(
                    0, rslot, self.refs.sems.at[SEM_REC_TABLE, rslot]
                ).wait()

            pg_wait_slot = (index + 2) & (KEY_SLOTS - 1)

            @pl.when(meta[META_PG_DMA_BASE + pg_wait_slot] != 0)
            def _wt_pg():
                pg_slot = meta[META_PG_SLOT_BASE + pg_wait_slot]
                wview = self.view(index + 2)
                recs = self.tile_records(wview, index + 2)
                sem = self.refs.sems.at[SEM_KEY, pg_wait_slot]
                for is_read, copies in self.page_copies(
                    wview.tile(0).request, recs, pg_slot, 0, sem
                ):
                    for copy in copies:
                        pl.when(is_read)(copy.wait)

            chunk_wait_slot = (index + 2) & (self.swa_ring_slots - 1)
            chunk_cnt = meta[META_DMA_COUNT_BASE + chunk_wait_slot]

            @pl.when(chunk_cnt > 0)
            def _wt_chunks():
                rows = pl.multiple_of(chunk_cnt * CHUNK_ROWS, CHUNK_ROWS)
                rows *= self.swa_tiles.rows_per_token
                pltpu.make_async_copy(
                    self.refs.swa_cache.at[pl.ds(0, rows)],
                    self.refs.swa_raw.at[pl.ds(0, rows)],
                    self.refs.sems.at[SEM_CHUNK, chunk_wait_slot],
                ).wait()

            tbl_start_idx = index + self.table_lead
            tbl_start_slot = tbl_start_idx & (TABLE_SLOTS - 1)
            if not self.caches_full_table:

                @pl.when(meta[META_TBL_STARTED_BASE + tbl_start_slot] != 0)
                def _st_tbl():
                    tbl_tile = self.view(tbl_start_idx).tile(0)
                    tslot = meta[META_TBL_SLOT_BASE + tbl_start_slot]
                    self.swa_tiles.table_copy(tbl_tile, tslot, 0).start()
                    meta[META_CUR_TBL_ENTRY] = self.swa_tiles.first_entry(
                        tbl_tile
                    )
                    meta[META_CUR_TBL_SLOT] = tslot

            @pl.when(meta[META_REC_STARTED_BASE + tbl_start_slot] != 0)
            def _st_rec_tbl():
                req = self.view(tbl_start_idx).tile(0).request
                rslot = meta[META_REC_SLOT_BASE + tbl_start_slot]
                self.record_table_copy(
                    req, rslot, self.refs.sems.at[SEM_REC_TABLE, rslot]
                ).start()
                meta[META_CUR_REC_ENTRY] = self.record_windows.first(
                    req * self.pages_per_seq
                )
                meta[META_CUR_REC_SLOT] = rslot

            pg_start_idx = index + self.key_lead
            pg_start_slot = pg_start_idx & (KEY_SLOTS - 1)

            @pl.when(meta[META_PG_DMA_BASE + pg_start_slot] != 0)
            def _start_pg():
                pview = self.view(pg_start_idx)
                req = pview.tile(0).request
                recs = self.tile_records(pview, pg_start_idx)
                pg_slot = meta[META_PG_SLOT_BASE + pg_start_slot]
                rslot = meta[
                    META_REC_SLOT_BASE + (pg_start_idx & (TABLE_SLOTS - 1))
                ]
                sem = self.refs.sems.at[SEM_KEY, pg_start_slot]
                for is_read, copies in self.page_copies(
                    req, recs, pg_slot, rslot, sem
                ):
                    for copy in copies:
                        pl.when(is_read)(copy.start)
                meta[META_CUR_PG_REQ] = req
                meta[META_CUR_PG_RECS] = recs
                meta[META_CUR_PG_SLOT] = pg_slot

            @pl.when(swa_miss)
            def _st_chunks():
                swa_start_idx = index + self.chunk_lead
                swa_start_slot = swa_start_idx & (self.swa_ring_slots - 1)
                swa_tile = self.view(swa_start_idx).tile(0)
                raw_slot = meta[META_RAW_SLOT_BASE + swa_start_slot]
                self.start_cached_swa_chunks(
                    swa_start_slot,
                    tbl_wait_slot,
                    swa_tile,
                    raw_slot,
                    already,
                    need_mask,
                )

    def finish_tail_main(
        self, prev_index, previous, prev_parity: int, yset, forwarded=None
    ):
        """Finishes the last tail_count tokens' main_softmax of prev_index and
        stores its step flag (and starts paged writeback if enabled)."""
        group = self.params.group
        sink_exp = None if self.verify_main else self.refs.sink_exp[prev_parity]
        step_flag = (
            None
            if self.tail_count >= group
            else self.refs.prev_flag[pl.ds(0, 1)]
        )
        for token in range(group - self.tail_count, group):
            step_flag = self.main_softmax(
                prev_index,
                previous,
                prev_parity,
                token,
                yset,
                sink_exp,
                step_flag,
                forward_to=None if forwarded is None else forwarded.get(token),
            )
        if step_flag is not None:
            self.store_flags(prev_index, step_flag)
        if self.is_paged and self.params.writes_keys:
            self.move_writebacks(prev_index, start=True)

    def step(self, index, parity: int, stage: int = PV_LAG) -> None:
        """Unified zero-cliff continuous MXU stream for has_main=True:
        contiguous Main PV -> Main QK avoids PDN droop resonance, and
        separating output (vperm) before main_softmax (vadd.xlane) avoids
        XLU mode-change stalls and tail latency."""
        view = self.view(index)
        previous = self.view(index - 1) if stage else None
        xset, yset = (
            self.sets
            if self.verify_main
            else (self.sets[parity], self.sets[1 - parity])
        )
        group = self.params.group
        main_sm_count = group - self.tail_count
        # Build the PV thunks now. finish_tail_main fills these lists before
        # run_item reads them. Fill and drain use the regular VMEM path.
        forwarded = None
        if self.use_grouped_pv and previous is not None:
            forwarded = {t: [] for t in range(group - PV_FORWARD_TOKENS, group)}
        self.cur_q_slot_ref = self.bind_q_slot(index)
        self.cur_out_slot_ref = (
            self.bind_out_slot(index - 1) if previous is not None else None
        )

        # For H=64 (group >= 6), Main QK is push-bound so contiguous Main PV ->
        # Main QK minimizes PPM braking. For H=128 (group < 6), Main QK is
        # matmul-bound so pv_lead interleaving minimizes CRITPATH.
        interleave_pv = (not self.is_paged) and (group < 6) and (group >= 2)
        pv_lead = min(3, group - 1)
        # SWA PV first halves cold push latency (64 vs 128 cyc) and eliminates
        # Decile-0 MXU starvation whenever finish_tail_main is smaller than G.
        swa_pv_first = (not self.is_paged) and (self.tail_count < group)
        early_push_0 = self.caches_swa and swa_pv_first and previous is not None
        if self.verify_main:
            assert swa_pv_first
        if early_push_0:
            swa_prev_slot = (index - 1) & (self.swa_ring_slots - 1)
            pltpu.matmul_push_rhs(
                self.swa_tile_half(swa_prev_slot, 0, 0), 0, 0, transpose=False
            )
            pltpu.matmul_push_rhs(
                self.swa_tile_half(swa_prev_slot, 0, 1), 0, 1, transpose=False
            )

        if self.caches_swa:
            self.wait_dmas(index, stage)
        cold_swa = None if early_push_0 else self.prepare_cold_swa_dmas(index)

        swa_qk = self.swa_qk_items(index, view, xset)
        swa_pv = (
            self.swa_pv_items(index - 1, previous, yset, 1 - parity)
            if previous is not None
            else []
        )
        swa_front = (swa_pv + swa_qk) if swa_pv_first else swa_qk
        if self.is_paged:
            rec_pv = (
                self.record_pv_items(index - 1, yset, 1 - parity)
                if previous is not None
                else []
            )
            main_qk = self.main_qk_items(index, view, 0, xset)
            all_items = swa_qk + swa_pv + rec_pv + main_qk
        elif interleave_pv:
            pv_toks = [
                (
                    self.record_pv_items(
                        index - 1, yset, 1 - parity, tiles=(t,)
                    )
                    if previous is not None
                    else []
                )
                for t in range(group)
            ]
            qk_toks = [
                self.main_qk_items(index, view, t, xset) for t in range(group)
            ]
            interleaved = [item for t in range(pv_lead) for item in pv_toks[t]]
            for t in range(group):
                if t + pv_lead < group:
                    interleaved += pv_toks[t + pv_lead]
                interleaved += qk_toks[t]
            all_items = (
                swa_pv + swa_qk if swa_pv_first else swa_qk + swa_pv
            ) + interleaved
        else:
            rec_pv = (
                self.record_pv_items(
                    index - 1, yset, 1 - parity, forwarded=forwarded
                )
                if previous is not None
                else []
            )
            qk_toks = [
                self.main_qk_items(index, view, t, xset) for t in range(group)
            ]
            if self.use_grouped_pv:
                rec_pv = grouped_pv_items(rec_pv)
            all_items = (
                (swa_pv + swa_qk if swa_pv_first else swa_qk + swa_pv)
                + rec_pv
                + [item for items in qk_toks for item in items]
            )
        num_items = len(all_items)

        phase_lock_start = (
            len(swa_front) + (0 if swa_pv_first else len(swa_pv)) + len(rec_pv)
            if (
                not self.is_paged
                and self.params.layout != TOKEN_TILES
                and not interleave_pv
                and group >= 6
                and previous is not None
            )
            else num_items
        )

        # Start main QK with MXU0 leading. In verify the two streams
        # converge again, so let MXU1 lead halfway through the QK pushes.
        # Each switch reuses one MSR: its old RHS must be consumed before
        # the new push. The other MXU can already push into its free MSR.
        switch_at = (
            (phase_lock_start + num_items) // 2
            if self.verify_main
            else num_items,
            phase_lock_start,
        )

        def register(item_idx: int, mxu: int) -> int:
            return (item_idx + int(item_idx >= switch_at[mxu])) & 1

        def push(item_idx: int, mxu: int) -> None:
            item = all_items[item_idx]
            pltpu.matmul_push_rhs(
                item[mxu](), register(item_idx, mxu), mxu, transpose=item[2]
            )

        def run_item(item_idx: int) -> None:
            next_idx = item_idx + 1
            if next_idx < num_items:
                for mxu in range(NUM_MXUS):
                    if next_idx != switch_at[mxu]:
                        push(next_idx, mxu)
            _, _, _, matmuls = all_items[item_idx]
            for position, (lhs0, acc0, lhs1, acc1) in enumerate(matmuls):
                load0 = register(item_idx, 0) if position == 0 else None
                load1 = register(item_idx, 1) if position == 0 else None
                value0 = lhs0()
                value1 = value0 if lhs1 is None else lhs1()
                pltpu.matmul_acc_lhs(acc0, value0, load_staged_rhs=load0)
                pltpu.matmul_acc_lhs(acc1, value1, load_staged_rhs=load1)
            if next_idx < num_items:
                for mxu in range(NUM_MXUS):
                    if next_idx == switch_at[mxu]:
                        push(next_idx, mxu)

        # Phase A: SWA QK(i) [preceded by SWA PV(i-1) when swa_pv_first] ||
        # finish_tail_main(i-1) (+ first quarter of stage_step_keys).
        stage_a = (
            group // 4
            if (self.stages_words and not self.is_paged and self.caches_swa)
            else 0
        )
        if not early_push_0:
            for mxu in range(NUM_MXUS):
                push(0, mxu)
        cursor = 0
        if swa_pv_first:
            if previous is not None:
                self.finish_tail_main(
                    index - 1,
                    previous,
                    1 - parity,
                    xset if self.verify_main else yset,
                    forwarded=forwarded,
                )
            for _ in range(len(swa_front)):
                run_item(cursor)
                cursor += 1
        else:
            for _ in range(len(swa_front)):
                run_item(cursor)
                cursor += 1
            if previous is not None:
                self.finish_tail_main(index - 1, previous, 1 - parity, yset)
        for st_tok in range(stage_a):
            self.stage_step_keys(index + 1, st_tok)
        interleave_dmas = (
            self.params.layout == TOKEN_TILES
            and not self.rolls_tiles
            and not self.is_paged
            and previous is not None
        )
        if not self.caches_swa:
            self.wait_dmas(index, stage)
        if interleave_dmas:
            dma_ctx = self.start_token_tile_dmas(index)
        elif not self.is_paged:
            self.start_dmas(index)

        # Phase B: [SWA PV(i-1) if not swa_pv_first] + Main PV(i-1) [or lead
        # tokens] || swa_softmax(i) (+ next quarter of stage_step_keys).
        swa_pv_in_b = 0 if swa_pv_first else len(swa_pv)
        phase_b_items = (
            swa_pv_in_b + sum(len(pv_toks[t]) for t in range(pv_lead))
            if interleave_pv
            else swa_pv_in_b + len(rec_pv)
        )
        stage_b = (
            (3 * group) // 4
            if (self.stages_words and interleave_dmas)
            else (
                group // 2 if (self.stages_words and not self.is_paged) else 0
            )
        )
        mask_done_in_b = False
        all_full_mask = None
        if interleave_dmas:
            for _ in range(swa_pv_in_b):
                run_item(cursor)
                cursor += 1
            rec_b_items = phase_b_items - swa_pv_in_b
            # Spread per-token rope, table, SWA chunk DMAs, mask(i+1), and
            # stage_step_keys(0..stage_b-1) across rec_pv (which reads only
            # keys_ring/p_main) so every scalar DMA and vector op hides behind
            # MXU work with zero swa_ring aliasing or Phase C tail spills.
            mask_view = self.view(index + 1)
            mask_slot = (index + 1) & (self.swa_ring_slots - 1)
            all_full_mask = jnp.bool_(True) if self.fast_aligned_swa else None
            any_c2_next = jnp.bool_(False) if self.fast_aligned_swa else None
            dma_tok = 0
            chunk_total = jnp.int32(0)
            st_tok_b = stage_a
            for rec_i in range(rec_b_items):
                run_item(cursor)
                cursor += 1
                target_tok = ((rec_i + 1) * self.num_swa_tiles) // rec_b_items
                dma_tok, chunk_total, all_full_mask, any_c2_next = (
                    self.emit_token_tile_dmas(
                        index,
                        dma_ctx,
                        mask_view,
                        mask_slot,
                        dma_tok,
                        target_tok,
                        chunk_total,
                        all_full_mask,
                        any_c2_next,
                    )
                )
                if self.stages_words and st_tok_b < stage_b:
                    target_st_b = (
                        stage_a
                        + ((rec_i + 1) * (stage_b - stage_a)) // rec_b_items
                    )
                    while st_tok_b < target_st_b:
                        self.stage_step_keys(index + 1, st_tok_b)
                        st_tok_b += 1
            if not self.static_chunk_dma:
                self.refs.swa_cache_meta[
                    META_DMA_COUNT_BASE + dma_ctx.chunk_slot
                ] = chunk_total
            while st_tok_b < stage_b:
                self.stage_step_keys(index + 1, st_tok_b)
                st_tok_b += 1
            mask_done_in_b = True
            self.swa_softmax_step(view, parity, xset)
        else:
            for _ in range(phase_b_items):
                run_item(cursor)
                cursor += 1
            self.swa_softmax_step(view, parity, xset)
            for st_tok in range(stage_a, stage_b):
                self.stage_step_keys(index + 1, st_tok)

        # Phase C: Main QK(i) || all output(i-1) [vperm only]
        # -> mask(i+1) -> main_softmax(i, 0..G-tail-1) [vadd.xlane only].
        rope = None if previous is None else self.step_rope(index - 1)
        sink_exp = None if self.verify_main else self.refs.sink_exp[parity]
        step_flag = None
        if self.is_paged:
            # Non-ONE_RUN paged steps have tail_count == group
            # (main_sm_count == 0).
            run_item(cursor)
            cursor += 1
            if previous is not None:
                for token in range(group):
                    self.output(
                        index - 1,
                        1 - parity,
                        token,
                        yset[0][token],
                        yset[1][token],
                        rope,
                    )
            self.mask_swa_tiles(index + 1)
            for _ in range(1, len(main_qk)):
                run_item(cursor)
                cursor += 1
            self.stage_step_keys(index + 1, 0)
        else:
            out_qk_end = max(1, (group + 1) // 2)
            out_cursor = 0
            sm_cursor = 0
            stage_cursor = stage_b
            for token in range(group):
                if interleave_pv and token + pv_lead < group:
                    for _ in range(len(pv_toks[token + pv_lead])):
                        run_item(cursor)
                        cursor += 1
                for _ in range(len(qk_toks[token])):
                    run_item(cursor)
                    cursor += 1
                if self.stages_words and stage_cursor < group:
                    target_st = (
                        stage_b + ((token + 1) * (group - stage_b)) // group
                    )
                    while stage_cursor < target_st:
                        self.stage_step_keys(index + 1, stage_cursor)
                        stage_cursor += 1
                if token < out_qk_end:
                    if previous is not None:
                        target_out = ((token + 1) * group) // out_qk_end
                        while out_cursor < target_out:
                            self.output(
                                index - 1,
                                1 - parity,
                                out_cursor,
                                yset[0][out_cursor],
                                yset[1][out_cursor],
                                rope,
                            )
                            out_cursor += 1
                    if token == out_qk_end - 1:
                        if not mask_done_in_b:
                            self.mask_swa_tiles(index + 1)
                        if early_push_0:
                            cold_swa = self.prepare_cold_swa_dmas(index)
                else:
                    rem = group - out_qk_end
                    done_idx = token - out_qk_end + 1
                    target_sm = (done_idx * main_sm_count) // rem
                    while sm_cursor < target_sm and sm_cursor <= token:
                        step_flag = self.main_softmax(
                            index,
                            view,
                            parity,
                            sm_cursor,
                            xset,
                            sink_exp,
                            step_flag,
                        )
                        sm_cursor += 1
            while sm_cursor < main_sm_count:
                step_flag = self.main_softmax(
                    index, view, parity, sm_cursor, xset, sink_exp, step_flag
                )
                sm_cursor += 1
            if early_push_0 and cold_swa is None:
                cold_swa = self.prepare_cold_swa_dmas(index)
            if main_sm_count > 0:
                self.refs.prev_flag[pl.ds(0, 1)] = (
                    step_flag
                    if step_flag is not None
                    else jnp.zeros((1, NUM_LANES), jnp.float32)
                )

        if self.is_paged:
            self.start_dmas(index)
        self.end_dmas(index, previous is not None, cold_swa=cold_swa)
        if all_full_mask is not None:
            self.mask_folded_cold(index + 1, mask_slot, all_full_mask)
            self.start_c2_if_needed(
                dma_ctx.chunk_idx,
                dma_ctx.chunk_view,
                dma_ctx.chunk_tbl_slot,
                dma_ctx.chunk_slot,
                any_c2_next,
            )
        self.cur_q_slot_ref = None
        self.cur_out_slot_ref = None

    def paged_step_qp(
        self, index, parity: int, stage: int = LOGITS_PV_LAG
    ) -> None:
        """4-phase QSET/PSET symmetric pipeline (lag=2) for MAIN_PAGES ONE_RUN:
        sets[0] always holds QK and sets[1] always holds PV, eliminating
        finish_tail_main completely so all 8 main_softmax ops hide cleanly
        behind rec_pv(i-1) with ~50% fewer register spills and flat MXU load."""
        qset, pset = self.sets[0], self.sets[1]
        group = self.params.group
        view = self.view(index)
        has_pv = stage >= 1
        has_out = stage >= LOGITS_PV_LAG
        pv_view = self.view(index - 1) if has_pv else None
        out_idx = index - LOGITS_PV_LAG

        self.cur_q_slot_ref = self.bind_q_slot(index)
        self.cur_out_slot_ref = self.bind_out_slot(out_idx) if has_out else None

        self.wait_dmas(index, stage)
        if self.fast_paged_dmas:
            self.move_tokens(index + self.q_lead, start=True)
            self.move_paged_bitmap(index + self.key_lead, start=True)
        cold_swa = self.prepare_cold_swa_dmas(index)

        swa_qk = self.swa_qk_items(index, view, qset)
        swa_pv = (
            self.swa_pv_items(index - 1, pv_view, pset, 1 - parity)
            if has_pv
            else []
        )
        main_qk = self.main_qk_items(index, view, 0, qset)
        rec_pv = (
            self.record_pv_items(index - 1, pset, 1 - parity) if has_pv else []
        )
        all_items = swa_qk + swa_pv + main_qk + rec_pv
        num_items = len(all_items)

        def push(item_idx: int) -> None:
            rhs0, rhs1, transpose, _ = all_items[item_idx]
            register = item_idx & 1
            pltpu.matmul_push_rhs(rhs0(), register, 0, transpose=transpose)
            pltpu.matmul_push_rhs(rhs1(), register, 1, transpose=transpose)

        def run_item(item_idx: int) -> None:
            _, _, _, matmuls = all_items[item_idx]
            push_pos = max(0, len(matmuls) // 2 - 1)
            for position, (lhs0, acc0, lhs1, acc1) in enumerate(matmuls):
                load = (item_idx & 1) if position == 0 else None
                value0 = lhs0()
                value1 = value0 if lhs1 is None else lhs1()
                pltpu.matmul_acc_lhs(acc0, value0, load_staged_rhs=load)
                pltpu.matmul_acc_lhs(acc1, value1, load_staged_rhs=load)
                if position == push_pos and item_idx + 1 < num_items:
                    push(item_idx + 1)

        # Phase 1: swa_qk(i) -> QSET || output(i-2) popping PSET.
        push(0)
        cursor = 0
        for _ in range(len(swa_qk)):
            run_item(cursor)
            cursor += 1
        if has_out:
            rope = self.step_rope(out_idx)
            for token in range(group):
                self.output(
                    out_idx, parity, token, pset[0][token], pset[1][token], rope
                )

        # Phase 2: swa_pv(i-1) -> PSET || swa_softmax(i) popping QSET.
        for _ in range(len(swa_pv)):
            run_item(cursor)
            cursor += 1
        self.swa_softmax_step(view, parity, qset)

        # Phase 3: main_qk(i) -> QSET (2 items = 512 MXU cyc): overlap
        # mask(i+1) + hoisted cache checks with main_qk[0], and split
        # main_softmax(0..half_g-1) into main_qk[1] so Phase 3 & Phase 4
        # balance VPU/MXU cleanly with zero mid-step DMA barriers.
        sink_exp = self.refs.sink_exp[parity]
        step_flag = None
        sm_cur = 0
        cold_paged = None
        half_g = group // 2
        for item_i in range(len(main_qk)):
            if item_i == 1 and half_g > 0 and len(main_qk) == 2:
                _, _, _, matmuls = all_items[cursor]
                push_pos = max(0, half_g - 1)
                for position, (lhs0, acc0, lhs1, acc1) in enumerate(matmuls):
                    load = (cursor & 1) if position == 0 else None
                    value0 = lhs0()
                    value1 = value0 if lhs1 is None else lhs1()
                    pltpu.matmul_acc_lhs(acc0, value0, load_staged_rhs=load)
                    pltpu.matmul_acc_lhs(acc1, value1, load_staged_rhs=load)
                    if position == push_pos and cursor + 1 < num_items:
                        push(cursor + 1)
                    if position >= half_g and sm_cur < half_g:
                        step_flag = self.main_softmax(
                            index,
                            view,
                            parity,
                            sm_cur,
                            qset,
                            sink_exp,
                            step_flag,
                        )
                        sm_cur += 1
                cursor += 1
            else:
                run_item(cursor)
                cursor += 1
                if item_i == 0:
                    self.mask_swa_tiles(index + 1)
                    if self.fast_paged_dmas:
                        cold_paged = self.prepare_cold_paged_dmas(index)
                elif (
                    item_i == 1 and self.fast_paged_dmas and cold_paged is None
                ):
                    cold_paged = self.prepare_cold_paged_dmas(index)

        # Phase 4: rec_pv(i-1) -> PSET || remaining main_softmax popping QSET.
        n_rec = len(rec_pv)
        if n_rec > 0:
            rem_sm = group - sm_cur
            sm_start = sm_cur
            for ri in range(n_rec):
                run_item(cursor)
                cursor += 1
                target_sm = sm_start + ((ri + 1) * rem_sm) // n_rec
                while sm_cur < target_sm:
                    step_flag = self.main_softmax(
                        index, view, parity, sm_cur, qset, sink_exp, step_flag
                    )
                    sm_cur += 1
        while sm_cur < group:
            step_flag = self.main_softmax(
                index, view, parity, sm_cur, qset, sink_exp, step_flag
            )
            sm_cur += 1
        if step_flag is not None:
            safe_idx = jnp.minimum(index, self.last_real)
            safe_flag = jnp.where(index <= self.last_real, step_flag, 0.0)
            self.store_flags(safe_idx, safe_flag)
        if self.params.writes_keys:
            self.move_writebacks(index, start=True)
        if self.fast_paged_dmas:
            if has_out:
                self.out_copy(out_idx).start()
            self.end_paged_cold_dmas(index, cold_paged)
        else:
            self.stage_step_keys(index + 1, 0)
            self.start_dmas(index)
            self.end_dmas(index, has_out, cold_swa=cold_swa)
        self.cur_q_slot_ref = None
        self.cur_out_slot_ref = None

    def swa_softmax_2g(self, view, parity: int, bank_prev) -> None:
        """Two-pass batched-XLU SWA softmax for 2G split-QK ping-pong: Pass 1
        runs all vmax + exp2, Pass 2 runs all vadd.xlane + vrcp in one batch."""
        group = self.params.group
        half_g = group // 2
        sink = self.sink_nd[...]
        lane = lax.broadcasted_iota(jnp.int32, sink.shape, 1)
        packed_sink = None
        for t in range(group):
            mxu = 0 if t < half_g else 1
            k = t if t < half_g else t - half_g
            scores = pltpu.matmul_pop(bank_prev[mxu][k])
            lo, hi = view.window(t)
            in_win = swa_in_window(self.tile_first_position(view, t), lo, hi)
            in_lo = in_win[:, :NUM_LANES]
            in_hi = in_win[:, NUM_LANES:]
            folded = jnp.where(
                in_lo, scores[:, :NUM_LANES], scores[:, NUM_LANES:]
            )
            logits = jnp.where(
                in_lo | in_hi, folded * self.score_scale, -jnp.inf
            )
            anchor = jnp.maximum(sink, logits.max(axis=1, keepdims=True))
            pf = jnp.exp2(logits - anchor)
            p_lo = jnp.where(in_lo, pf, 0.0)
            p_hi = jnp.where(in_hi, pf, 0.0)
            self.refs.p_swa[parity, t] = jnp.concatenate(
                [p_lo, p_hi], axis=1
            ).astype(jnp.bfloat16)
            self.refs.inv_den[parity, t] = swa_only_sum_terms(pf)
            diff = sink - anchor
            packed_sink = (
                diff
                if packed_sink is None
                else jnp.where(lane == t, diff, packed_sink)
            )
        sink_exp = jnp.exp2(packed_sink)
        for t in range(group):
            lanes = self.refs.inv_den[parity, t] + jnp.where(
                lane == t, sink_exp, 0.0
            )
            self.refs.inv_den[parity, t] = inverse_lanes(lanes)

    def logits_step_2g(
        self, index, parity: int, stage: int = LOGITS_PV_LAG
    ) -> None:
        """2G split-QK ping-pong step for MAIN_NONE ONE_RUN: 2*G tokens share
        one SWA tile across 4 zero-conflict accumulator bank phases, with
        per-pair interleaved PV(B)/softmax and output/QK to minimize spills."""
        half_g = self.params.group // 2
        bank_prev = self.banks[parity]
        bank_cur = self.banks[1 - parity]
        has_output = stage == LOGITS_PV_LAG
        view = self.view(index)
        pv_idx = index - LOGITS_PV_LAG
        pv_view = self.view(pv_idx) if has_output else None
        sm_view = self.view(index - 1) if stage else None

        self.wait_dmas(index, stage)

        swa_slot_pv = pv_idx & (self.swa_ring_slots - 1)
        swa_slot_qk = index & (self.swa_ring_slots - 1)
        q_slot_qk = index & (self.q_ring_slots - 1)
        self.cur_q_slot_ref = self.bind_q_slot(index)
        self.cur_out_slot_ref = (
            self.bind_out_slot(pv_idx) if has_output else None
        )

        if has_output:
            # Fire PV(T_{k-2}) push right after wait_dmas (never before
            # wait_dmas, which causes cross-iteration MSR_PATH_RESERVED stalls).
            pltpu.matmul_push_rhs(
                self.swa_tile_half(swa_slot_pv, 0, 0), 0, 0, transpose=False
            )
            pltpu.matmul_push_rhs(
                self.swa_tile_half(swa_slot_pv, 0, 1), 0, 1, transpose=False
            )

            # Phase 1: PV(A) -> bank_cur; push QK h0/h1 + start prefetch DMAs
            # right after k=0 loads reg 0 into GMR.
            for k in range(half_g):
                r = self.member_row(pv_view, 0, k)
                lhs = self.p_swa_nd[parity, r]
                load = 0 if k == 0 else None
                pltpu.matmul_acc_lhs(bank_cur[0][k], lhs, load_staged_rhs=load)
                pltpu.matmul_acc_lhs(bank_cur[1][k], lhs, load_staged_rhs=load)
                if k == 0:
                    pltpu.matmul_push_rhs(
                        self.swa_tile_half(swa_slot_qk, 0, 0),
                        1,
                        0,
                        transpose=True,
                    )
                    pltpu.matmul_push_rhs(
                        self.swa_tile_half(swa_slot_qk, 0, 1),
                        1,
                        1,
                        transpose=True,
                    )
                    self.start_dmas(index)
                    cold_swa = self.prepare_cold_swa_dmas(index)

            # Phase 1b/2: Pop bank_prev in pairs for softmax Pass 1 (vmax +
            # exp2 -> inv_den only; p_swa bf16 packing deferred to Pass 2 to
            # cut Pass 1 spills) interleaved with PV(B)[k] -> bank_prev.
            sink = self.sink_nd[...]
            lane = lax.broadcasted_iota(jnp.int32, sink.shape, 1)
            packed_sink = None
            for k in range(half_g):
                for mxu in range(NUM_MXUS):
                    t = k if mxu == 0 else k + half_g
                    scores = pltpu.matmul_pop(bank_prev[mxu][k])
                    lo, hi = sm_view.window(t)
                    in_win = swa_in_window(
                        self.tile_first_position(sm_view, t), lo, hi
                    )
                    in_lo = in_win[:, :NUM_LANES]
                    in_hi = in_win[:, NUM_LANES:]
                    folded = jnp.where(
                        in_lo, scores[:, :NUM_LANES], scores[:, NUM_LANES:]
                    )
                    logits = jnp.where(
                        in_lo | in_hi, folded * self.score_scale, -jnp.inf
                    )
                    anchor = jnp.maximum(
                        sink, logits.max(axis=1, keepdims=True)
                    )
                    pf = jnp.exp2(logits - anchor)
                    self.refs.inv_den[1 - parity, t] = swa_only_sum_terms(pf)
                    diff = sink - anchor
                    packed_sink = (
                        diff
                        if packed_sink is None
                        else jnp.where(lane == t, diff, packed_sink)
                    )
                r = self.member_row(pv_view, 0, k + half_g)
                lhs = self.p_swa_nd[parity, r]
                pltpu.matmul_acc_lhs(bank_prev[0][k], lhs, load_staged_rhs=None)
                pltpu.matmul_acc_lhs(bank_prev[1][k], lhs, load_staged_rhs=None)
            sink_exp = jnp.exp2(packed_sink)

            # Push bank-disjoint second half of QK(T_k) to reg 0 ahead of
            # Pass 2 so Phase 4 loads reg 0 with zero stall.
            pltpu.matmul_push_rhs(
                self.swa_tile_half(swa_slot_qk, 0, 1), 0, 0, transpose=True
            )
            pltpu.matmul_push_rhs(
                self.swa_tile_half(swa_slot_qk, 0, 0), 0, 1, transpose=True
            )

            # Batch Pass 2 (p_swa bf16 packing + vadd.xlane + vrcp) ahead of
            # Phase 3 so vadd.xlane does not interleave with output's vperm
            # (cuts XLU_OPERATION_CHANGE_RESERVED and spills simultaneously).
            for t in range(self.params.group):
                pf = self.refs.inv_den[1 - parity, t]
                lo, hi = sm_view.window(t)
                in_win = swa_in_window(
                    self.tile_first_position(sm_view, t), lo, hi
                )
                in_lo = in_win[:, :NUM_LANES]
                in_hi = in_win[:, NUM_LANES:]
                self.refs.p_swa[1 - parity, t] = jnp.concatenate(
                    [jnp.where(in_lo, pf, 0.0), jnp.where(in_hi, pf, 0.0)],
                    axis=1,
                ).astype(jnp.bfloat16)
                lanes = pf + jnp.where(lane == t, sink_exp, 0.0)
                self.refs.inv_den[1 - parity, t] = inverse_lanes(lanes)

            rope = self.step_rope(pv_idx)

            # Phase 3: Interleave output(A)[k] and QK first half -> bank_cur[k].
            for k in range(half_g):
                self.output(
                    pv_idx, parity, k, bank_cur[0][k], bank_cur[1][k], rope
                )
                r0 = self.member_row(view, 0, k)
                r1 = self.member_row(view, 0, k + half_g)
                load = 1 if k == 0 else None
                pltpu.matmul_acc_lhs(
                    bank_cur[0][k],
                    self.q_half(q_slot_qk, r0, 0),
                    load_staged_rhs=load,
                )
                pltpu.matmul_acc_lhs(
                    bank_cur[1][k],
                    self.q_half(q_slot_qk, r1, 1),
                    load_staged_rhs=load,
                )

            # Phase 4: Interleave output(B)[k] and QK second half ->
            # bank_cur[k]. Overlap mask_swa_tiles(i+1) at k=0 so the last QK
            # finishes tail-free.
            for k in range(half_g):
                self.output(
                    pv_idx,
                    parity,
                    k + half_g,
                    bank_prev[0][k],
                    bank_prev[1][k],
                    rope,
                )
                r0 = self.member_row(view, 0, k)
                r1 = self.member_row(view, 0, k + half_g)
                load = 0 if k == 0 else None
                pltpu.matmul_acc_lhs(
                    bank_cur[0][k],
                    self.q_half(q_slot_qk, r0, 1),
                    load_staged_rhs=load,
                )
                pltpu.matmul_acc_lhs(
                    bank_cur[1][k],
                    self.q_half(q_slot_qk, r1, 0),
                    load_staged_rhs=load,
                )
                if k == 0:
                    self.mask_swa_tiles(index + 1)
        else:
            self.start_dmas(index)
            cold_swa = self.prepare_cold_swa_dmas(index)
            if stage:
                self.swa_softmax_2g(sm_view, 1 - parity, bank_prev)
            pltpu.matmul_push_rhs(
                self.swa_tile_half(swa_slot_qk, 0, 0), 0, 0, transpose=True
            )
            pltpu.matmul_push_rhs(
                self.swa_tile_half(swa_slot_qk, 0, 1), 0, 1, transpose=True
            )
            pltpu.matmul_push_rhs(
                self.swa_tile_half(swa_slot_qk, 0, 1), 1, 0, transpose=True
            )
            pltpu.matmul_push_rhs(
                self.swa_tile_half(swa_slot_qk, 0, 0), 1, 1, transpose=True
            )
            for half in range(NUM_MXUS):
                for k in range(half_g):
                    r0 = self.member_row(view, 0, k)
                    r1 = self.member_row(view, 0, k + half_g)
                    load = half if k == 0 else None
                    pltpu.matmul_acc_lhs(
                        bank_cur[0][k],
                        self.q_half(q_slot_qk, r0, half),
                        load_staged_rhs=load,
                    )
                    pltpu.matmul_acc_lhs(
                        bank_cur[1][k],
                        self.q_half(q_slot_qk, r1, 1 - half),
                        load_staged_rhs=load,
                    )
            self.mask_swa_tiles(index + 1)

        self.end_dmas(index, has_output, cold_swa=cold_swa)
        self.cur_q_slot_ref = None
        self.cur_out_slot_ref = None

    def drain_2g(self, last, parity: int) -> None:
        """Drains the last 2G split-QK ping-pong step."""
        view = self.view(last)
        half_g = self.params.group // 2
        bank_junk = self.banks[parity]
        bank_pv = self.banks[1 - parity]
        for k in range(half_g):
            _ = pltpu.matmul_pop(bank_junk[0][k])
            _ = pltpu.matmul_pop(bank_junk[1][k])
        swa_slot = last & (self.swa_ring_slots - 1)
        pltpu.matmul_push_rhs(
            self.swa_tile_half(swa_slot, 0, 0), 0, 0, transpose=False
        )
        pltpu.matmul_push_rhs(
            self.swa_tile_half(swa_slot, 0, 1), 0, 1, transpose=False
        )
        self.out_copy(last - self.out_slots).wait()
        self.cur_out_slot_ref = self.bind_out_slot(last)
        rope = self.step_rope(last)
        for k in range(half_g):
            r = self.member_row(view, 0, k)
            lhs = self.p_swa_nd[parity, r]
            load = 0 if k == 0 else None
            pltpu.matmul_acc_lhs(bank_pv[0][k], lhs, load_staged_rhs=load)
            pltpu.matmul_acc_lhs(bank_pv[1][k], lhs, load_staged_rhs=load)
        for k in range(half_g):
            r = self.member_row(view, 0, k + half_g)
            lhs = self.p_swa_nd[parity, r]
            pltpu.matmul_acc_lhs(bank_junk[0][k], lhs, load_staged_rhs=None)
            pltpu.matmul_acc_lhs(bank_junk[1][k], lhs, load_staged_rhs=None)
        for k in range(half_g):
            self.output(last, parity, k, bank_pv[0][k], bank_pv[1][k], rope)
        for k in range(half_g):
            self.output(
                last, parity, half_g + k, bank_junk[0][k], bank_junk[1][k], rope
            )
        self.cur_out_slot_ref = None
        self.out_copy(last).start()
        for back in range(self.out_slots):
            self.out_copy(last - back).wait()
        self.wait_ahead(last + self.lag - 1)

    def logits_step(self, index, parity: int, stage: int = LOGITS_PV_LAG):
        """Schedule Y for MAIN_NONE (lag=2): top-of-step unconditional DMAs,
        single unbroken chained PV + QK MXU stream, and hoisted SWA cache
        checks before out_copy.start()."""
        group = self.params.group
        acc_pv = self.sets[0]
        acc_qk_cur = (
            self.qk_sets[parity] if self.double_buf_qk else self.sets[1]
        )
        acc_qk_prev = (
            self.qk_sets[1 - parity] if self.double_buf_qk else self.sets[1]
        )
        has_output = stage == LOGITS_PV_LAG
        view = self.view(index)
        self.cur_q_slot_ref = self.bind_q_slot(index)
        self.cur_out_slot_ref = (
            self.bind_out_slot(index - LOGITS_PV_LAG) if has_output else None
        )
        self.wait_dmas(index, stage)
        if self.caches_swa:
            self.start_dmas(index)
            cold_swa = self.prepare_cold_swa_dmas(index)
        else:
            cold_swa = None

        pv = (
            self.swa_pv_items(
                index - LOGITS_PV_LAG,
                self.view(index - LOGITS_PV_LAG),
                acc_pv,
                parity,
            )
            if has_output
            else []
        )
        qk = self.swa_qk_items(index, view, acc_qk_cur)
        all_items = pv + qk
        num_items = len(all_items)

        def push(item_idx: int) -> None:
            rhs0, rhs1, transpose, _ = all_items[item_idx]
            register = item_idx & 1
            pltpu.matmul_push_rhs(rhs0(), register, 0, transpose=transpose)
            pltpu.matmul_push_rhs(rhs1(), register, 1, transpose=transpose)

        def run_item(item_idx: int) -> None:
            if item_idx + 1 < num_items:
                push(item_idx + 1)
            _, _, _, matmuls = all_items[item_idx]
            for position, (lhs0, acc0, lhs1, acc1) in enumerate(matmuls):
                load = (item_idx & 1) if position == 0 else None
                value0 = lhs0()
                value1 = value0 if lhs1 is None else lhs1()
                pltpu.matmul_acc_lhs(acc0, value0, load_staged_rhs=load)
                pltpu.matmul_acc_lhs(acc1, value1, load_staged_rhs=load)

        interleave_tt = (
            self.params.layout == TOKEN_TILES and not self.rolls_tiles
        )
        push(0)
        cursor = 0
        if interleave_tt:
            mask_view = self.view(index + 1)
            mask_slot = (index + 1) & (self.swa_ring_slots - 1)
            all_full_mask = jnp.bool_(True) if self.fast_aligned_swa else None
            any_c2_next = jnp.bool_(False) if self.fast_aligned_swa else None
            dma_tok = 0
            chunk_total = jnp.int32(0)
            spread_dma_in_pv = self.pairs_swa and len(pv) > 0
            total_dma_slots = max(
                1, len(pv) if spread_dma_in_pv else (len(qk) - 1)
            )
            dma_ctx = None

            for pv_i in range(len(pv)):
                run_item(cursor)
                cursor += 1
                if spread_dma_in_pv and pv_i == 0:
                    dma_ctx = self.start_token_tile_dmas(index)
                if spread_dma_in_pv:
                    target_tok = (
                        (pv_i + 1) * self.num_swa_tiles
                    ) // total_dma_slots
                    dma_tok, chunk_total, all_full_mask, any_c2_next = (
                        self.emit_token_tile_dmas(
                            index,
                            dma_ctx,
                            mask_view,
                            mask_slot,
                            dma_tok,
                            target_tok,
                            chunk_total,
                            all_full_mask,
                            any_c2_next,
                        )
                    )
            if stage:
                self.swa_softmax_step(
                    self.view(index - 1), 1 - parity, acc_qk_prev
                )
            rope = self.step_rope(index - LOGITS_PV_LAG) if has_output else None
            out_tok = 0
            qk_len = len(qk)
            # Spread output, mask, and DMAs across QK items 0..qk_len-2 so the
            # final QK item finishes cleanly with zero post-matmul tail.
            work_slots = max(1, qk_len - 1)
            for qk_i in range(qk_len):
                run_item(cursor)
                cursor += 1
                if dma_ctx is None and qk_i == 0:
                    dma_ctx = self.start_token_tile_dmas(index)
                if qk_i < work_slots:
                    if has_output:
                        target_out = ((qk_i + 1) * group) // work_slots
                        while out_tok < target_out:
                            self.output(
                                index - LOGITS_PV_LAG,
                                parity,
                                out_tok,
                                acc_pv[0][out_tok],
                                acc_pv[1][out_tok],
                                rope,
                            )
                            out_tok += 1
                    slot_i = (len(pv) + qk_i) if spread_dma_in_pv else qk_i
                    target_tok = (
                        (slot_i + 1) * self.num_swa_tiles
                    ) // total_dma_slots
                    dma_tok, chunk_total, all_full_mask, any_c2_next = (
                        self.emit_token_tile_dmas(
                            index,
                            dma_ctx,
                            mask_view,
                            mask_slot,
                            dma_tok,
                            target_tok,
                            chunk_total,
                            all_full_mask,
                            any_c2_next,
                        )
                    )
            if dma_tok < self.num_swa_tiles:
                dma_tok, chunk_total, all_full_mask, any_c2_next = (
                    self.emit_token_tile_dmas(
                        index,
                        dma_ctx,
                        mask_view,
                        mask_slot,
                        dma_tok,
                        self.num_swa_tiles,
                        chunk_total,
                        all_full_mask,
                        any_c2_next,
                    )
                )
            if not self.static_chunk_dma:
                self.refs.swa_cache_meta[
                    META_DMA_COUNT_BASE + dma_ctx.chunk_slot
                ] = chunk_total
        else:
            for _ in range(len(pv)):
                run_item(cursor)
                cursor += 1
            if not self.caches_swa:
                self.start_dmas(index)
            if stage:
                self.swa_softmax_step(
                    self.view(index - 1), 1 - parity, acc_qk_prev
                )
            self.mask_swa_tiles(index + 1)
            for _ in range(len(qk)):
                run_item(cursor)
                cursor += 1
            if has_output:
                rope = self.step_rope(index - LOGITS_PV_LAG)
                for token in range(group):
                    self.output(
                        index - LOGITS_PV_LAG,
                        parity,
                        token,
                        acc_pv[0][token],
                        acc_pv[1][token],
                        rope,
                    )

        self.end_dmas(index, has_output, cold_swa=cold_swa)
        if interleave_tt and all_full_mask is not None:
            self.mask_folded_cold(index + 1, mask_slot, all_full_mask)
            self.start_c2_if_needed(
                dma_ctx.chunk_idx,
                dma_ctx.chunk_view,
                dma_ctx.chunk_tbl_slot,
                dma_ctx.chunk_slot,
                any_c2_next,
            )
        self.cur_q_slot_ref = None
        self.cur_out_slot_ref = None

    def prime_stream(self) -> None:
        """Launch the initial window, Q and record reads in step order."""
        for index in range(self.table_lead):
            self.move_tables(index, start=True)
        max_lead = max(
            self.chunk_lead,
            self.q_lead,
            self.key_lead if self.has_main else 0,
        )
        for index in range(max_lead):
            if index < self.chunk_lead:
                self.move_tables(index, start=False)
                if index or not self.stream_swa:
                    self.start_chunks(index)
            if not self.params.is_verify or index:
                if index < self.q_lead:
                    self.move_tokens(index, start=True)
                if self.has_main and index < self.key_lead:
                    self.move_records(index, start=True)

    def prologue(self) -> None:
        """Stage step zero, masking its SWA tile while records are in flight."""
        if not self.join_verify_dmas:
            self.prime_stream()
        if not self.params.is_verify:
            self.prime_out_copies()
        self.wait_chunks(0)
        self.mask_swa_tiles(0)
        if self.params.is_verify:
            for copy in verify_first_copies(self.refs, self.params):
                copy.wait()
        elif self.has_main:
            self.move_records(0, start=False)
        if self.stages_words:
            for record_tile in range(self.record_tiles):
                self.stage_step_keys(0, record_tile)
        if not self.params.is_verify:
            self.move_tokens(0, start=False)
        if self.params.writes_keys and self.writeback_ahead:
            self.move_writebacks(0, start=True)
        # A verify stream waits for tile i+1 at the top of step i.
        # The other paths need the second tile here.
        if self.is_paged:
            self.move_records(1, start=False)
        if not self.stream_swa:
            self.wait_chunks(1)

    def drain(self, last, parity: int) -> None:
        """The last step's (parity its parity) tail softmax, P @ V and output,
        then every copy in flight."""
        if self.is_2g_swa:
            self.drain_2g(last, parity)
            return
        if self.is_paged_qp:
            # PSET already holds PV(last) from step last + 1.
            yset = self.sets[1]
        else:
            view = self.view(last)
            if self.has_main:
                xset, yset = (
                    self.sets
                    if self.verify_main
                    else (self.sets[parity], self.sets[1 - parity])
                )
                if self.is_paged and self.params.writes_keys:
                    self.move_writebacks(last - WRITEBACK_LAG, start=False)
                self.finish_tail_main(last, view, parity, xset)
            else:
                yset = self.sets[0]
                acc_qk = (
                    self.qk_sets[1 - parity]
                    if self.double_buf_qk
                    else self.sets[1]
                )
                if self.splits_swa_qk:
                    half_g = self.params.group // 2
                    for token in range(self.params.group):
                        _ = pltpu.matmul_pop(
                            acc_qk[0 if token < half_g else 1][token]
                        )
                else:
                    for token in range(self.params.group):
                        _ = pltpu.matmul_pop(acc_qk[0][token])
                        _ = pltpu.matmul_pop(acc_qk[1][token])
            items = (
                self.record_pv_items(last, yset, parity)
                if self.has_main
                else []
            ) + self.swa_pv_items(last, view, yset, parity)
            issue(items)
        self.out_copy(last - self.out_slots).wait()
        self.cur_out_slot_ref = self.bind_out_slot(last)
        rope = self.step_rope(last)
        for token in range(self.params.group):
            self.output(
                last, parity, token, yset[0][token], yset[1][token], rope
            )
        self.cur_out_slot_ref = None
        self.out_copy(last).start()
        for back in range(self.out_slots):
            self.out_copy(last - back).wait()
        self.wait_ahead(last + self.lag - 1)

    def wait_ahead(self, last) -> None:
        """Waits the copies started for steps past the last."""
        # The streaming verify path has no table or key writebacks.
        # Beyond last_real all Q, record and window copies have zero size.
        if self.stream_swa:
            return
        unread = 1 if self.params.is_verify else 2
        for ahead in range(unread, self.q_lead + 1):
            self.move_tokens(last + ahead, start=False)
        if self.has_main:
            rec_start = 3 if self.is_paged else unread
            for ahead in range(rec_start, self.key_lead + 1):
                self.move_records(last + ahead, start=False)
        first_swa = 2 if self.stream_swa else 3
        for ahead in range(first_swa, self.chunk_lead + 1):
            self.wait_chunks(last + ahead)
        if self.fast_aligned_swa:
            for ahead in range(2, self.chunk_lead + 1):
                self.wait_c2_if_needed(last + ahead)
        for ahead in range(self.chunk_lead + 1, self.table_lead + 1):
            self.move_tables(last + ahead, start=False)
        if self.params.writes_keys:
            for back in reversed(range(WRITEBACK_LAG)):
                self.move_writebacks(
                    last - back + self.writeback_ahead, start=False
                )

    def short_verify(self, num_steps):
        """Schedule QK and PV for one request in the same loop iteration.

        The two accumulator sets hold SWA QK and main QK independently.
        Reuse the first set for PV once its SWA scores have been consumed.
        """
        self.last_real = num_steps - 1
        if not self.stream_swa:
            self.start_chunks(0)
        # These reads consume values produced in this same loop iteration.
        self.swa_nd = self.refs.swa_ring
        self.p_swa_nd = self.refs.p_swa
        self.inv_den_nd = self.refs.inv_den
        if self.has_main:
            self.p_main_nd = self.refs.p_main

        @pl.loop(0, num_steps)
        def _step(index):
            view = self.view(index)
            first, second = self.sets
            group = self.params.group

            @pl.when(index + 1 < num_steps)
            def _next():
                self.start_chunks(index + 1)
                self.move_tokens(index + 1, start=True)
                if self.has_main:
                    self.move_records(index + 1, start=True)

            @pl.when(index == 0)
            def _first():
                for copy in verify_first_copies(self.refs, self.params):
                    copy.wait()

            @pl.when(index > 0)
            def _wait():
                self.move_tokens(index, start=False)
                if self.has_main:
                    self.move_records(index, start=False)

            # The fixed origin makes the record weights independent of SWA.
            # Finish two tokens' record QK and PV while waiting for the
            # indirect window reads. Their PV stays in the second bank.
            early = 2
            output_set = first
            remaining = []
            if self.has_main:
                self.cur_q_slot_ref = self.bind_q_slot(index)
                records = [
                    self.main_qk_items(index, view, t, second)
                    for t in range(group)
                ]
                issue([item for pair in records[:early] for item in pair])
                partials = [
                    self.main_softmax(
                        index, view, 0, t, second, None, before_swa=True
                    )
                    for t in range(early)
                ]
                issue(
                    self.record_pv_items(index, second, 0, tiles=range(early))
                )
                output_set = tuple(
                    b[:early] + a[early:]
                    for a, b in zip(first, second, strict=True)
                )
                for pair in records[early:]:
                    remaining.extend(pair)

            self.wait_chunks(index)
            self.mask_swa_tiles(index)
            if not self.has_main:
                self.cur_q_slot_ref = self.bind_q_slot(index)
            issue(self.swa_qk_items(index, view, first) + remaining)
            self.swa_softmax_step(view, 0, first)
            issue(self.swa_pv_items(index, view, output_set, 0))
            if self.has_main:
                step_flag = None
                for token, partial in enumerate(partials):
                    lanes = self.refs.part_sum[0, token] + partial
                    step_flag = self.finish_denominator(
                        view, 0, token, lanes, step_flag
                    )
                for token in range(early, group):
                    step_flag = self.main_softmax(
                        index, view, 0, token, second, None, step_flag
                    )
                self.store_flags(index, step_flag)
                issue(
                    self.record_pv_items(
                        index, first, 0, tiles=range(early, group)
                    )
                )
                pl.when(index > 0)(self.out_copy(index - 1).wait)
            self.cur_out_slot_ref = self.bind_out_slot(index)
            rope = self.step_rope(index)
            for token in range(group):
                self.output(
                    index,
                    0,
                    token,
                    output_set[0][token],
                    output_set[1][token],
                    rope,
                )
            self.cur_q_slot_ref = None
            self.cur_out_slot_ref = None
            self.out_copy(index).start()
            if not self.has_main:
                # The shorter SWA-only body exposes the previous write.
                # Adjacent steps use different slots, so enqueue this one
                # first. At index zero the previous wait counts zero bytes.
                self.out_copy(index - 1).wait()

        self.out_copy(self.last_real).wait()

    def stream(self, num_steps) -> None:
        """Steps 0 to last + lag - 1, the first lag of them filling the
        pipeline, then the drain of the last step. The loop body holds
        LOOP_STEPS steps, one of each parity; its last run takes its later
        steps only if they exist, and the drain the last step's parity."""
        last = num_steps - 1
        self.last_real = last
        self.prologue()
        if self.is_2g_swa:
            run = self.logits_step_2g
        elif self.is_paged_qp:
            run = self.paged_step_qp
        elif self.lag == LOGITS_PV_LAG:
            run = self.logits_step
        else:
            run = self.step
        for stage in range(self.lag):
            run(jnp.int32(stage), stage % 2, stage)

        if self.verify_main:
            # The pending QK tail is popped before SWA QK. This lets all
            # steps use bank 0 for QK and bank 1 for PV. Only VMEM rotates.
            @pl.loop(1, num_steps)
            def _verify_step(index):
                self.step(index, index & 1)

            self.drain(last, last & 1)
            return

        uncond_first = self.caches_swa

        def _body(body, carry):
            first = self.lag + body * LOOP_STEPS
            start = 0
            if uncond_first:
                run(first, self.lag % 2)
                start = 1
            for offset in range(start, LOOP_STEPS):
                pl.when(body * LOOP_STEPS + offset < last)(
                    functools.partial(
                        run, first + offset, (self.lag + offset) % 2
                    )
                )
            return carry

        lax.fori_loop(0, pl.cdiv(last, LOOP_STEPS), _body, 0)
        for parity in range(2):
            pl.when((last & 1) == parity)(
                functools.partial(self.drain, last, parity)
            )

    # ------------------------------------------------------------- recompute
    def recompute_copies(self, view, slot) -> list:
        """(is_read, copy) of the q row, cos_sin block and records of the
        token in slot, into slot 0 of each ring."""
        refs = self.refs
        sem = refs.sems.at[SEM_RECOMPUTE, 0]
        token = view.token(slot)
        copies = [self.q_hbm_copy(token, 0, 0, 1, sem)]
        if not self.params.is_verify:
            copies.append(
                self.rope_copy(
                    lax.shift_right_logical(view.position(slot), 1),
                    1,
                    0,
                    0,
                    sem,
                )
            )
        if not self.is_paged:
            copies += self.record_copies(token, 1, 0, sem)
            return [(True, copy) for copy in copies]
        request = view.request(slot)
        # The page copies read their entries when they start.
        table = self.record_table_copy(request, 0, sem)
        table.start()
        table.wait()
        copies.append(self.bitmap_copy(token, 1, 0, sem))
        pages = self.page_copies(request, refs.routes[request], 0, 0, sem)
        return [(True, copy) for copy in copies] + [
            (is_read, copy) for is_read, pair in pages for copy in pair
        ]

    def recompute_scores(self, swa_tile, token, bitmap_offset=0):
        """The token's SWA and main logits (log2 units), one push at a time."""
        refs, acc = self.refs, self.sets[0]
        q = [self.q_half(0, 0, h) for h in range(NUM_MXUS)]
        for half in range(NUM_MXUS):
            pltpu.matmul_push_rhs(
                refs.swa_ring[
                    pl.ds(0, TILE_ROWS), pl.ds(half * MXU_TILE, MXU_TILE)
                ],
                0,
                half,
                transpose=True,
            )
            pltpu.matmul_acc_lhs(acc[half][0], q[half], load_staged_rhs=0)
        scores = pltpu.matmul_pop(acc[0][0]) + pltpu.matmul_pop(acc[1][0])
        if self.pairs_swa:
            swa = scores[:, :NUM_LANES] * self.score_scale + folded_swa_bias(
                swa_tile.first_position, swa_tile.lo, swa_tile.hi
            )
        else:
            swa = scores * self.score_scale + swa_bias(
                swa_tile.first_position, swa_tile.lo, swa_tile.hi
            )
        for mxu in range(NUM_MXUS):
            for half in range(NUM_MXUS):
                pltpu.matmul_push_rhs(
                    refs.keys_ring[
                        0,
                        pl.ds(mxu * MXU_TILE, MXU_TILE),
                        pl.ds(half * MXU_TILE, MXU_TILE),
                    ],
                    0,
                    mxu,
                    transpose=True,
                )
                pltpu.matmul_acc_lhs(acc[mxu][0], q[half], load_staged_rhs=0)
        scores = jnp.concatenate(
            [pltpu.matmul_pop(acc[m][0]) for m in range(NUM_MXUS)], axis=1
        )
        scale = jnp.concatenate(
            self.record_scale_tiles(
                0, 0, bitmap_offset=bitmap_offset, query=token
            ),
            axis=1,
        )
        if self.params.is_verify:
            is_used = (
                jnp.arange(RECORD_SLOTS)[None, :] < self.refs.counts[token]
            )
        else:
            is_used = scale > 0.0
        factor = jnp.where(is_used, scale * self.score_scale, 0.0)
        return swa, jnp.where(is_used, scores * factor, -jnp.inf), scale

    def recompute_values(self, p_swa, p_main):
        """(o0, o1): P @ V of the token's SWA tile and records, half m on MXU
        m."""
        refs, acc = self.refs, self.sets[1]
        if self.pairs_swa:
            p_swa = jnp.concatenate(
                [p_swa, jnp.zeros(p_swa.shape, p_swa.dtype)], axis=1
            )
        outputs = []
        for mxu in range(NUM_MXUS):
            values = pl.ds(mxu * MXU_TILE, MXU_TILE)
            pltpu.matmul_push_rhs(
                refs.swa_ring[pl.ds(0, TILE_ROWS), values], 0, mxu
            )
            pltpu.matmul_acc_lhs(acc[mxu][0], p_swa, load_staged_rhs=0)
            for block in range(RECORD_BLOCKS):
                pltpu.matmul_push_rhs(
                    refs.keys_ring[
                        0, pl.ds(block * MXU_TILE, MXU_TILE), values
                    ],
                    0,
                    mxu,
                )
                pltpu.matmul_acc_lhs(
                    acc[mxu][0],
                    p_main[:, block * MXU_TILE : (block + 1) * MXU_TILE],
                    load_staged_rhs=0,
                )
            outputs.append(pltpu.matmul_pop(acc[mxu][0]))
        return outputs[0], outputs[1]

    def recompute_softmax(self, swa, main, scale):
        """(P SWA, P main, 1 / den lanes) of a token's logits with the row
        max over its keys and sink."""
        sink = self.sink_nd[...]
        peak = jnp.maximum(
            jnp.maximum(sink, swa.max(axis=1, keepdims=True)),
            main.max(axis=1, keepdims=True),
        )
        if self.pairs_swa:
            p_swa = jnp.exp2(swa - peak)
            lanes = p_swa + exp2_in_lane0(sink - peak)
        else:
            p_swa = jnp.exp2(swa - lane_tiles(peak, SWA_LANE_TILES))
            lanes = (
                p_swa[:, :NUM_LANES]
                + p_swa[:, NUM_LANES:]
                + exp2_in_lane0(sink - peak)
            )
        p = jnp.exp2(main - lane_tiles(peak, SCALE_TILES))
        for block in range(SCALE_TILES):
            lanes = lanes + p[:, block * NUM_LANES : (block + 1) * NUM_LANES]
        return (
            p_swa.astype(jnp.bfloat16),
            (p * scale).astype(jnp.bfloat16),
            inverse_lanes(lanes),
        )

    def recompute_token(self, view, slot) -> None:
        """Recomputes the step's token in slot with the row max, in its own
        SWA tile."""
        refs = self.refs
        swa_tile = tile_of(view.request(slot), *view.window(slot))
        if not self.caches_full_table:
            table = self.swa_tiles.table_copy(swa_tile, 0, 0)
            table.start()
        copies = self.recompute_copies(view, slot)
        for is_read, copy in copies:
            pl.when(is_read)(copy.start)
        if not self.caches_full_table:
            table.wait()
        if self.params.is_verify:
            for chunk in range(TILE_CHUNKS):
                page = self.swa_tiles.page(swa_tile, 0, 0, chunk)
                read = self.swa_tiles.is_read(swa_tile, chunk)
                copy = self.swa_tiles.chunk_copy_to(
                    swa_tile,
                    refs.swa_raw,
                    0,
                    chunk,
                    page,
                    refs.sems.at[SEM_CHUNK, 0],
                )
                pl.when(read)(copy.start)
                copies.append((read, copy))
        else:
            self.swa_tiles.start_chunks(
                swa_tile, 0, 0, 0, True, self.active_swa_chunks
            )
        for is_read, copy in copies:
            pl.when(is_read)(copy.wait)
        if self.params.is_verify:
            self.swa_tiles.mask_from(swa_tile, refs.swa_raw, 0, 0, 0)
        else:
            self.swa_tiles.wait_chunks(
                swa_tile, 0, 0, True, self.active_swa_chunks
            )
            self.swa_tiles.mask(swa_tile, 0, 0, self.active_swa_chunks)
        if self.pairs_swa:
            refs.swa_ring[pl.ds(NUM_LANES, NUM_LANES)] = jnp.zeros(
                (NUM_LANES, HEAD_DIM), refs.swa_ring.dtype
            )
        if self.is_paged:
            self.stage_keys(0, 0, refs.routes[view.request(slot)])
        elif self.params.main == MAIN_WORDS:
            self.stage_keys(0, 0)
        p_swa, p_main, inverse = self.recompute_softmax(
            *self.recompute_scores(
                swa_tile,
                view.token(slot),
                view.token(slot) & (NUM_SUBLANES - 1),
            )
        )
        o0, o1 = self.recompute_values(p_swa, p_main)
        if self.params.is_verify:
            cos, sin = self.compact_rope([view.token(slot)])
        else:
            parity = view.position(slot) & (ROPE_BLOCK_POSITIONS - 1)
            cos, sin = self.rope_rows(0, [parity * ROPE_DIM])
        self.store_output_half(0, 0, inverse, 0, o0)
        self.store_output_half(0, 0, inverse, 2 * NUM_LANES, o1, (cos, sin))
        copy = self.out_hbm_copy(
            0, view.token(slot), 1, refs.sems.at[SEM_RECOMPUTE, 0]
        )
        copy.start()
        copy.wait()

    def recompute(self, num_steps) -> None:
        """Recomputes the tokens of every flagged step."""
        flags = self.refs.flags

        @pl.when(jnp.max(flags[...]) > 0.0)
        def _flagged():
            @pl.loop(0, num_steps)
            def _step(index):
                rows = flags[lax.shift_right_logical(index, 3)]
                is_row = lax.broadcasted_iota(jnp.int32, rows.shape, 0) == (
                    index & (NUM_SUBLANES - 1)
                )

                @pl.when(jnp.max(jnp.where(is_row, rows, 0.0)) > 0.0)
                def _tokens():
                    view = self.schedule.view(index)
                    pl.loop(0, view.count)(
                        lambda slot: self.recompute_token(view, slot)
                    )

    # ------------------------------------------------------------- call
    def prepare_verify_rope(self) -> None:
        """Stage the verify RoPE rows in token order before the first step."""
        refs = self.refs
        if self.transpose_rope:
            tokens = self.params.num_tokens
            width = pl.cdiv(tokens, NUM_LANES) * NUM_LANES
            tile = jnp.pad(
                refs.cos_sin[...],
                ((0, NUM_LANES - ROPE_DIM), (0, width - tokens)),
            )
            if not self.expand_rope:
                refs.rope_ring[...] = tile.T[:tokens, :ROPE_DIM]
                return
            rows = tile.T[:tokens, :]
        elif self.expand_rope:
            rows = jnp.pad(
                refs.cos_sin[...], ((0, 0), (0, NUM_LANES - ROPE_DIM))
            )
        else:
            return
        cos, sin = rope_lanes(rows, jnp.zeros(rows.shape, jnp.int32))
        refs.rope_ring[...] = jnp.concatenate([cos, sin], axis=0)

    def initialize(self) -> None:
        refs, group = self.refs, self.params.group
        if not self.params.is_verify:
            if self.heads:
                # The padded heads' q rows are never copied: zeros throughout.
                refs.q_ring[...] = jnp.zeros(
                    refs.q_ring.shape, refs.q_ring.dtype
                )
            elif self.is_flat_q:
                heads = self.params.num_heads
                stride = (group + 1) * heads
                zero_row = jnp.zeros((heads, HEAD_DIM), refs.q_ring.dtype)
                for slot in range(self.q_ring_slots):
                    refs.q_ring[pl.ds(slot * stride + group * heads, heads)] = (
                        zero_row
                    )
            else:
                refs.q_ring[:, group] = jnp.zeros(
                    (self.q_ring_slots, *refs.q_ring.shape[2:]),
                    refs.q_ring.dtype,
                )
            refs.p_swa[:, group] = jnp.zeros(
                (2, *refs.p_swa.shape[2:]), refs.p_swa.dtype
            )
        if self.active_swa_chunks < TILE_CHUNKS and not self.pairs_swa:
            # Zero unused tail chunks of every SWA ring slot once.
            tail_rows = (TILE_CHUNKS - self.active_swa_chunks) * CHUNK_ROWS
            zero_tail = jnp.zeros((tail_rows, HEAD_DIM), refs.swa_ring.dtype)
            total_tiles = self.swa_ring_slots * self.num_swa_tiles

            @pl.loop(0, total_tiles)
            def _zero_swa_tail(t):
                base = pl.multiple_of(
                    t * TILE_ROWS + self.active_swa_chunks * CHUNK_ROWS,
                    CHUNK_ROWS,
                )
                refs.swa_ring[pl.ds(base, tail_rows)] = zero_tail

        meta = refs.swa_cache_meta
        # Preserve the row counts of every window already in flight.
        primed = (
            self.chunk_lead if self.join_verify_dmas else int(self.stream_swa)
        )
        for s in range(primed, self.swa_ring_slots):
            meta[META_DMA_COUNT_BASE + s] = 0
        if self.caches_swa and not self.stream_swa:
            meta[META_CUR_RAW_REQ] = -1
            meta[META_CUR_RAW_FP] = -1
            meta[META_CUR_RAW_SLOT] = self.swa_ring_slots - 1
            meta[META_CUR_TBL_ENTRY] = -1
            meta[META_CUR_TBL_SLOT] = TABLE_SLOTS - 1
            meta[META_CUR_REC_ENTRY] = -1
            meta[META_CUR_REC_SLOT] = TABLE_SLOTS - 1
            meta[META_CUR_PG_REQ] = -1
            meta[META_CUR_PG_RECS] = -1
            meta[META_CUR_PG_SLOT] = KEY_SLOTS - 1
            for s in range(self.swa_ring_slots):
                meta[META_LOADED_BASE + s] = 0
            for s in range(TABLE_SLOTS):
                meta[META_TBL_STARTED_BASE + s] = 0
                meta[META_REC_STARTED_BASE + s] = 0
            for s in range(KEY_SLOTS):
                meta[META_PG_DMA_BASE + s] = 0
                meta[META_PG_SLOT_BASE + s] = 0
        if self.has_main:
            refs.flags[...] = jnp.zeros(refs.flags.shape, refs.flags.dtype)
        if self.params.is_verify:
            self.prepare_verify_rope()
            # Read the complete sink vector in one operation instead of
            # materializing one scalar broadcast per attention head.
            heads = self.params.num_heads
            values = jnp.clip(refs.sink[...], -SINK_LIMIT, SINK_LIMIT) * LOG2E
            values = jnp.pad(values, (0, NUM_LANES - heads))
            shape = (heads, NUM_LANES)
            indices = lax.broadcasted_iota(jnp.int32, shape, 0)
            refs.sink_rows[...] = jnp.take_along_axis(
                jnp.broadcast_to(values[None, :], shape), indices, axis=1
            )
            return
        for head in range(refs.sink.shape[0]):
            val = jnp.clip(refs.sink[head], -SINK_LIMIT, SINK_LIMIT) * LOG2E
            refs.sink_rows[pl.ds(head, 1), :] = jnp.full((1, NUM_LANES), val)
        if refs.sink.shape[0] < self.params.num_heads:
            pad_h = self.params.num_heads - refs.sink.shape[0]
            refs.sink_rows[pl.ds(refs.sink.shape[0], pad_h), :] = jnp.zeros(
                (pad_h, NUM_LANES), jnp.float32
            )

    def run(self, pending_inputs) -> None:
        group = self.params.group
        num_pad = (self.end - self.end_real + group - 1) // group
        writes_pad = (
            jnp.logical_not(self.has_sparse_pass) & (num_pad > 0)
            if self.is_paged
            else num_pad > 0
        )
        if self.stream_swa:
            pl.when(self.end_real > 0)(self.start_first_window)
        num_steps = 0 if self.is_paged else self.schedule.build()
        if self.join_verify_dmas:
            # The schedule alone determines these reads. Queue them before
            # padding writes and overlap them with sink and RoPE setup.
            self.last_real = num_steps - 1
            pl.when(num_steps > 0)(self.prime_stream)
        # Drain the remaining inputs even when every request is empty.
        for copy in pending_inputs:
            copy.wait()
        if self.params.is_verify:

            @pl.when(num_steps == 0)
            def _empty():
                for copy in verify_first_copies(self.refs, self.params):
                    copy.wait()

        @pl.when(writes_pad)
        def _start_pad():
            self.refs.zeros[...] = jnp.zeros(
                self.refs.zeros.shape, self.refs.zeros.dtype
            )
            pl.loop(0, num_pad)(lambda index: self.padding_copy(index).start())

        if self.is_paged:

            @pl.when(self.has_routed)
            def _paged():
                self.initialize()
                paged_steps = self.schedule.build()

                @pl.when(paged_steps > 0)
                def _attend():
                    self.stream(paged_steps)
                    self.recompute(paged_steps)

        else:

            @pl.when(num_steps > 0)
            def _run_steps():
                self.initialize()
                if self.short_run:
                    self.short_verify(num_steps)
                else:
                    self.stream(num_steps)
                if self.has_main:
                    self.recompute(num_steps)

        @pl.when(writes_pad)
        def _wait_pad():
            pl.loop(0, num_pad)(lambda index: self.padding_copy(index).wait())


def ref_fields(params: Csa2KernelParams) -> list[str]:
    """The Csa2Refs fields the pallas_call passes, in order."""
    has_main = params.main != MAIN_NONE
    outputs = ["out"] + (
        ["keys_out", "scales_out"] if params.writes_keys else []
    )
    is_paged = params.main == MAIN_PAGES
    fields = [] if params.is_verify else ["first_token"]
    fields += ["cu_q_lens", "kv_lens"]
    if params.is_verify and has_main:
        fields.append("counts")
    fields += ["windows"] if params.has_windows else []
    fields += ["routes"] if params.has_modes else []
    fields += ["sink", "q", "cos_sin", "swa_cache", "swa_table"]
    if has_main:
        fields += ["records", "scales"]
    if is_paged:
        fields += ["record_table", "bitmap"]
    if params.has_previous:
        fields += [f"previous_{name}" for name in outputs]
    fields += outputs
    fields += [
        "q_ring",
        "rope_ring",
        "swa_ring",
    ]
    if params.layout == ONE_RUN or pairs_swa_of(params):
        fields += ["swa_raw"]
    fields += ["swa_cache_meta"]
    fields += [
        "table_ring",
        "p_swa",
        "inv_den",
        "out_ring",
        "zeros",
        "steps",
        "token_requests",
        "token_positions",
        "sink_rows",
    ]
    if has_main:
        if not params.is_verify:
            fields.append("sink_exp")
        fields += [
            "part_sum",
            *([] if params.is_verify else ["anchors"]),
            "flags",
            "prev_flag",
            "verify_keys" if params.is_verify else "keys_ring",
            *([] if params.is_verify else ["scales_ring"]),
            "p_main",
        ]
    if params.main in (MAIN_WORDS, MAIN_PAGES):
        fields.append("words_ring")
    if is_paged:
        fields += ["bitmap_ring", "record_table_ring"]
    if is_paged and params.writes_keys:
        fields.append("token_scales")
    return fields + ["sems"]


def verify_first_copies(refs: Csa2Refs, params: Csa2KernelParams):
    """The first run starts at row zero. Extra bucket rows are never stored."""
    rows = pl.ds(0, params.group * params.num_heads)
    yield pltpu.make_async_copy(
        refs.q.at[rows], refs.q_ring.at[rows], refs.sems.at[SEM_TOKEN, 0]
    )
    if params.main == MAIN_WORDS:
        count = params.group * RECORD_SLOTS
        yield pltpu.make_async_copy(
            refs.records.at[pl.ds(0, count)],
            refs.words_ring.at[0],
            refs.sems.at[SEM_KEY, 0],
        )


VERIFY_SCHEDULE_FIELDS = ("cu_q_lens", "kv_lens", "swa_table")


def verify_prefetch_fields(main: str):
    scalars = list(VERIFY_SCHEDULE_FIELDS)
    vectors = ["sink", "cos_sin"]
    if main == MAIN_WORDS:
        scalars.append("counts")
        vectors.append("scales")
    return scalars, vectors


def prefetch_verify(
    names, refs, params: Csa2KernelParams
) -> tuple[Csa2Refs, list]:
    """Overlap the small SMEM and VMEM operands with the first Q and KV.

    VMEM BlockSpecs would make the pipeline emitter wait on the entire
    scale and RoPE tables before issuing even the request boundaries.
    """
    named = dict(zip(names, refs[: len(names)], strict=True))
    *buffers, sems = refs[len(names) :]
    scalars, vectors = verify_prefetch_fields(params.main)
    copies = []
    for i, (name, dest) in enumerate(
        zip(scalars + vectors, buffers, strict=True)
    ):
        copy = pltpu.make_async_copy(named[name], dest, sems.at[i])
        copy.start()
        copies.append(copy)
        named[name] = dest
    if params.main == MAIN_WORDS:
        # Recompute runs only after the stream has drained, one token at
        # a time, so it can reuse the first token's buffer.
        named["keys_ring"] = named["verify_keys"][0]
    kernel_refs = Csa2Refs(*(named.get(field) for field in Csa2Refs._fields))
    for copy in verify_first_copies(kernel_refs, params):
        copy.start()
    schedule_inputs = len(VERIFY_SCHEDULE_FIELDS)
    for copy in copies[:schedule_inputs]:
        copy.wait()
    return kernel_refs, copies[schedule_inputs:]


def csa2_kernel(*refs, params: Csa2KernelParams) -> None:
    names = ref_fields(params)
    if params.is_verify:
        kernel_refs, pending_inputs = prefetch_verify(names, refs, params)
    else:
        pending_inputs = ()
        named = dict(zip(names, refs, strict=True))
        kernel_refs = Csa2Refs(
            *(named.get(field) for field in Csa2Refs._fields)
        )
    acc_tokens = params.group // 2 if is_2g_swa_of(params) else params.group
    accs = [
        pltpu.ACC(mxu)((params.num_heads, MXU_TILE), jnp.float32)
        for _ in range(2)
        for mxu in range(NUM_MXUS)
        for _ in range(acc_tokens)
    ]
    pl.run_scoped(
        lambda *acc_refs: Csa2Kernel(params, kernel_refs, acc_refs).run(
            pending_inputs
        ),
        *accs,
    )


def scratch_shapes(
    params: Csa2KernelParams, table_entries: int, record_entries: int
) -> list:
    """The kernel's scratch, in ref_fields order, on flat SWA and (with
    pages) record block tables of table_entries and record_entries."""
    group, heads = params.group, params.num_heads
    num_swa_tiles = tiles_per_step(params.layout, group)
    window = table_window(table_entries)
    steps = max_steps(params.chunk_tokens, group, params.layout)
    lag = pv_lag(params.main, params.layout)
    is_paged = params.main == MAIN_PAGES
    record_rows = (1 if is_paged else group) * RECORD_SLOTS
    row_lanes = pltpu.VMEM((2, group, heads, NUM_LANES), jnp.float32)
    token_table = pltpu.SMEM(
        (params.chunk_tokens if params.layout == TOKEN_TILES else 1,),
        jnp.int32,
    )
    rings = ring_config(params.main, params.layout, lag, is_2g_swa_of(params))
    q_ring_shape = (
        (rings.q_slots * (group + 1) * heads, HEAD_DIM)
        if params.is_flat_q
        else (rings.q_slots, group + 1, heads, HEAD_DIM)
    )
    out_ring_shape = (
        (rings.out_slots * group * heads, HEAD_DIM)
        if params.is_flat_q
        else (rings.out_slots, group, heads, HEAD_DIM)
    )
    zeros_shape = (
        (group * heads, HEAD_DIM)
        if params.is_flat_q
        else (group, heads, HEAD_DIM)
    )
    pairs_swa = pairs_swa_of(params)
    swa_ring_tiles = num_swa_tiles // 2 if pairs_swa else num_swa_tiles
    if params.layout == TOKEN_TILES:
        rope_lanes_count = group * ROPE_BLOCK
    else:
        num_runs = 1 if params.layout == ONE_RUN else 2
        rope_lanes_count = num_runs * rope_run_blocks(group) * ROPE_BLOCK
    # Keep every VMEM scratch allocation a multiple of 16 KiB (0x4000 bytes) so
    # all subsequent ring buffers (swa_ring, keys_ring, p_main) and spill slots
    # stay 16 KiB-aligned, eliminating TPU v7x VMEM_LOAD_SLOT_CONFLICT stalls.
    rope_align = max(NUM_LANES, 16384 // (rings.q_slots * WORD_BYTES))
    rope_lanes_aligned = pl.cdiv(rope_lanes_count, rope_align) * rope_align
    if expand_verify_rope(params):
        rope_shape = (2 * params.num_tokens, NUM_LANES)
    elif params.is_verify:
        rope_shape = (params.num_tokens, ROPE_DIM)
    else:
        rope_shape = (rings.q_slots, 1, rope_lanes_aligned)
    shapes = [
        pltpu.VMEM(q_ring_shape, jnp.bfloat16),
        pltpu.VMEM(rope_shape, jnp.float32),
        pltpu.VMEM(
            (rings.swa_slots * swa_ring_tiles * TILE_ROWS, HEAD_DIM),
            jnp.bfloat16,
        ),
    ]
    if params.is_verify:
        shapes.append(
            pltpu.VMEM(
                (rings.swa_slots * TILE_ROWS * 2, RECORD_WORDS), jnp.int32
            )
        )
    elif params.layout == ONE_RUN:
        shapes.append(
            pltpu.VMEM((rings.swa_slots * TILE_ROWS, HEAD_DIM), jnp.bfloat16)
        )
    elif pairs_swa:
        shapes.append(
            pltpu.VMEM(
                (rings.swa_slots * num_swa_tiles * CHUNK_ROWS, HEAD_DIM),
                jnp.bfloat16,
            )
        )
    shapes.append(pltpu.SMEM((SWA_CACHE_META_WORDS,), jnp.int32))
    p_swa_cols = (
        NUM_LANES if pairs_swa or keep_folded_swa(params) else TILE_ROWS
    )
    table_ring_size = (
        1 if params.caches_full_table else TABLE_SLOTS * num_swa_tiles * window
    )
    shapes += [
        pltpu.SMEM((table_ring_size,), jnp.int32),
        pltpu.VMEM((2, group + 1, heads, p_swa_cols), jnp.bfloat16),
        row_lanes,
        pltpu.VMEM(out_ring_shape, jnp.bfloat16),
        pltpu.VMEM(zeros_shape, jnp.bfloat16),
        pltpu.SMEM((steps * STEP_WORDS,), jnp.int32),
        token_table,
        token_table,
        pltpu.VMEM((heads, NUM_LANES), jnp.float32),
    ]
    if params.main != MAIN_NONE:
        flag_blocks = pl.cdiv(-(-steps // NUM_SUBLANES), 4) * 4
        if params.is_verify:
            keys = tuple(
                pltpu.VMEM(
                    (VERIFY_KEY_SLOTS, RECORD_SLOTS, HEAD_DIM), FP8_DTYPE
                )
                for _ in range(group)
            )
        else:
            keys = pltpu.VMEM((KEY_SLOTS, record_rows, HEAD_DIM), FP8_DTYPE)
            shapes.append(pltpu.VMEM((2, heads, NUM_LANES), jnp.float32))
        shapes += [
            row_lanes,
            *([] if params.is_verify else [row_lanes]),
            pltpu.VMEM(
                (flag_blocks, NUM_SUBLANES, NUM_LANES),
                jnp.float32,
            ),
            pltpu.VMEM((4 * NUM_SUBLANES, NUM_LANES), jnp.float32),
            keys,
            *(
                []
                if params.is_verify
                else [pltpu.VMEM((KEY_SLOTS, 1, record_rows), jnp.float32)]
            ),
            pltpu.VMEM((2, group, heads, HEAD_DIM), jnp.bfloat16),
        ]
    if params.main in (MAIN_WORDS, MAIN_PAGES):
        shapes.append(
            pltpu.VMEM((KEY_SLOTS, record_rows, RECORD_WORDS), jnp.int32)
        )
    if is_paged:
        shapes += [
            pltpu.VMEM((KEY_SLOTS * BITMAP_TILE_ROWS, NUM_LANES), jnp.int32),
            pltpu.SMEM(
                (TABLE_SLOTS * table_window(record_entries),), jnp.int32
            ),
        ]
    if is_paged and params.writes_keys:
        shapes.append(
            pltpu.VMEM((KEY_SLOTS, 1, group * RECORD_SLOTS), jnp.float32)
        )
    return shapes + [pltpu.SemaphoreType.DMA((NUM_SEMS, MAX_SLOTS))]


def csa2_attention_pallas(
    first_token: jax.Array | None,
    cu_q_lens: jax.Array,
    kv_lens: jax.Array,
    windows: jax.Array | None,
    sink: jax.Array,
    q: jax.Array,
    cos_sin: jax.Array,
    swa_cache: jax.Array,
    swa_table: jax.Array,
    records: jax.Array | None,
    scales: jax.Array | None,
    previous: tuple[jax.Array, ...] | None,
    *,
    params: Csa2KernelParams,
    counts: jax.Array | None = None,
    routes: jax.Array | None = None,
    paged: PagedRecords | None = None,
) -> tuple[jax.Array, ...]:
    """The kernel's pallas_call over tokens [first, first + chunk_tokens).

    Args:
      first_token: (1,) int32, the first token the call attends; traced, so
        chunks of one size share one kernel. None for unchunked verify.
      cu_q_lens, kv_lens: (B + 1,) and (B,) int32 requests.
      windows: (T * WINDOW_WORDS,) int32 windows [lo, hi), or None for the
        default ones.
      sink: (H,) f32 sink logits, infinite ones included.
      q: (T, H, HEAD_DIM) bf16, H up to num_heads.
      cos_sin: (max_position * ROPE_DIM,) f32, position p's [cos | sin] at
        [ROPE_DIM p, ROPE_DIM (p + 1)).
      swa_cache: (pages, page_size, HEAD_DIM) bf16.
      swa_table: (B * width,) int32 flat SWA block table.
      records: the chunk's gathered words (chunk_tokens * RECORD_SLOTS,
        RECORD_WORDS) int32, or the call's transposed keys (T *
        RECORD_SLOTS, HEAD_DIM) fp8, or with pages the record cache
        (num_pages, page_records, RECORD_WORDS) int32; None without main
        records.
      scales: their (rows,) f32 scales, 0 in an unused slot; with pages
        the record scales (num_pages * page_records,) f32.
      previous: (out, [keys_out, scales_out]) the call's rows are written
        into in place, or None.
      routes: with has_modes, (B + 1,) int32: each request's visible
        records if it takes masked-dense, else negative, then their
        largest.
      paged: a pages call's PagedRecords.

    Returns:
      (out, [keys_out, scales_out]): the attended rows, zeros in the padding
      rows of the chunk, and with writes_keys the transposed keys and scales
      of the chunk's tokens; other rows are previous's, or unspecified.
    """
    is_flat_q = q.shape[1] == params.num_heads
    record_page_size = records.shape[1] if params.main == MAIN_PAGES else 0
    caches_full_table = (
        0 < swa_table.shape[0] <= FULL_TABLE_MAX_ENTRIES
        and params.chunk_tokens <= 16384
    )
    if params.is_verify:
        assert params.layout == ONE_RUN and caches_full_table
        assert not params.has_windows and not params.has_modes
        assert (counts is not None) == (params.main == MAIN_WORDS)
    params = params._replace(
        swa_page_size=swa_cache.shape[1] // (2 if params.is_verify else 1),
        record_page_size=record_page_size,
        is_flat_q=is_flat_q,
        caches_full_table=caches_full_table,
        has_swa_pages=swa_cache.shape[0] > 0,
    )
    out_shape = (q.shape[0] * q.shape[1], HEAD_DIM) if is_flat_q else q.shape
    out_shapes = [jax.ShapeDtypeStruct(out_shape, q.dtype)]
    if params.writes_keys:
        rows = q.shape[0] * RECORD_SLOTS
        out_shapes += [
            jax.ShapeDtypeStruct((rows, HEAD_DIM), FP8_DTYPE),
            jax.ShapeDtypeStruct((rows,), jnp.float32),
        ]
    q_in = q.reshape(-1, HEAD_DIM) if is_flat_q else q
    swa_cache_in = swa_cache.reshape(
        -1, RECORD_WORDS if params.is_verify else HEAD_DIM
    )
    records_in = (
        records.reshape(-1, RECORD_WORDS)
        if params.main == MAIN_PAGES
        else records
    )
    previous_in = previous
    if previous is not None and is_flat_q:
        previous_in = (previous[0].reshape(-1, HEAD_DIM), *previous[1:])
    scalars = [] if params.is_verify else [first_token]
    scalars += [cu_q_lens, kv_lens]
    if params.is_verify and counts is not None:
        scalars.append(counts)
    if params.has_windows:
        scalars.append(windows)
    if params.has_modes:
        scalars.append(routes)
    inputs = [sink, q_in, cos_sin, swa_cache_in, swa_table]
    if params.main != MAIN_NONE:
        inputs += [records_in, scales]
    if params.main == MAIN_PAGES:
        inputs += list(paged)
    if params.has_previous:
        inputs += list(previous_in)
    aliases = {}
    if params.has_previous:
        first_previous = len(scalars) + len(inputs) - len(previous_in)
        aliases = {first_previous + i: i for i in range(len(previous_in))}
    record_entries = (
        paged.block_table.shape[0] if params.main == MAIN_PAGES else 0
    )
    hbm = pl.BlockSpec(memory_space=pltpu.HBM)
    smem = pl.BlockSpec(memory_space=pltpu.SMEM)
    scratch = scratch_shapes(params, swa_table.shape[0], record_entries)
    if params.is_verify:
        scalar_prefetch = 0
        in_specs = [hbm] * (len(scalars) + len(inputs))
        fields = ref_fields(params)
        operands = dict(
            zip(fields[: len(in_specs)], scalars + inputs, strict=True)
        )
        scalar_names, vector_names = verify_prefetch_fields(params.main)
        for space, names in (
            (pltpu.SMEM, scalar_names),
            (pltpu.VMEM, vector_names),
        ):
            for name in names:
                operand = operands[name]
                scratch.append(space(operand.shape, operand.dtype))
        scratch.append(
            pltpu.SemaphoreType.DMA((len(scalar_names) + len(vector_names),))
        )
    else:
        scalar_prefetch = len(scalars)
        in_specs = [smem, hbm, hbm, hbm, smem if caches_full_table else hbm]
        in_specs += [hbm] * (len(inputs) - 5)
    outputs = pl.pallas_call(
        functools.partial(csa2_kernel, params=params),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=scalar_prefetch,
            grid=(1,),
            in_specs=in_specs,
            out_specs=[hbm] * len(out_shapes),
            scratch_shapes=scratch,
        ),
        out_shape=out_shapes,
        input_output_aliases=aliases,
        compiler_params=compiler_params(params),
        name="csa2_attention",
    )(*scalars, *inputs)
    if is_flat_q:
        outputs = (outputs[0].reshape(q.shape), *outputs[1:])
    return tuple(outputs)


def compiler_params(params: Csa2KernelParams) -> pltpu.CompilerParams:
    # Note (david): the DMA bounds checks are off. The addresses they covered
    # (SWA table windows, record and scale rows, cos_sin rows) follow from
    # cu_q_lens and kv_lens, which the caller keeps in range (csa2_attention's
    # contract).
    flags = None
    if is_2g_swa_of(params) and params.num_heads > 64:
        flags = {"XLA_TPU_EXTRA_HOISTING_RANGE_FOR_REGISTER_PRODUCERS": 16}
    elif params.main == MAIN_KEYS and params.layout != TOKEN_TILES:
        flags = {
            "XLA_TPU_EVENLY_DISTRIBUTE_CRITICAL_NODES": True,
            "XLA_TPU_THRESHOLD_FOR_LONG_LIVE_RANGE_IN_FLOWDOWN": (
                512 if params.num_heads > 64 else 1024
            ),
        }
    elif (
        params.main in (MAIN_KEYS, MAIN_WORDS) and params.layout == TOKEN_TILES
    ):
        flags = {
            "XLA_TPU_EVENLY_DISTRIBUTE_CRITICAL_NODES": True,
            "XLA_TPU_THRESHOLD_FOR_LONG_LIVE_RANGE_IN_FLOWDOWN": 1024,
        }
    elif params.main == MAIN_WORDS and params.group == 6:
        flags = {"XLA_TPU_THRESHOLD_FOR_LONG_LIVE_RANGE_IN_FLOWDOWN": 512}
    elif params.main == MAIN_PAGES:
        flags = {"XLA_TPU_THRESHOLD_FOR_LONG_LIVE_RANGE_IN_FLOWDOWN": 1024}
    return pltpu.CompilerParams(
        dimension_semantics=("arbitrary",),
        vmem_limit_bytes=vmem_limit_bytes(),
        disable_bounds_checks=True,
        disable_semaphore_checks=True,
        flags=flags,
    )


# Note (david): a call's chunks share one lowering per chunk size.
attend_chunk = jax.jit(csa2_attention_pallas, static_argnames=("params",))
