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

"""Union attention for TPUs without MXU accumulators (v6e): the operands,
schedule and output of dsa_union_attention_pallas, with each union's
scores and P @ V as plain matmuls and the softmax state in VMEM.

The grid runs (union, kv block): a union's gathered rows arrive a kv block
of UNION_BLOCK_KV keys at a time through the pallas pipeline, which copies
the next block while one computes; a block the union does not reach maps to
the block before it, so it copies nothing. Each block's keys are staged and
masked as the masked-dense kernel's are (stage_keys, selected_keys), and the
union's rows update by online softmax, so no union needs the replay of the
accumulator kernel's fixed anchor.

Score rows are a union's tokens times its heads, token-major (row t * H + h);
scores are in log2 units.
"""

import functools
from typing import NamedTuple

import jax
import jax.numpy as jnp
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from flywheel_tpu.core.tpu import NUM_LANES
from flywheel_tpu.softmax_attention.config import (
    LOG2E,
    NT_DIM_NUMBERS,
    vmem_limit_bytes,
)
from flywheel_tpu.softmax_attention.kernels.decode import lane_broadcast
from flywheel_tpu.softmax_attention.mla.kernels.decode import (
    LATENT_DIM,
    ROPE_DIM,
)
from flywheel_tpu.sparse_attention.dsa.kernels.gather import (
    NOPE_WORDS,
    QUAD_TOKENS,
    ROPE_TOKENS_PER_ROW,
)
from flywheel_tpu.sparse_attention.dsa.kernels.masked_dense import (
    FLAG_QUERY,
    FP8_DTYPE,
    KEY_ROW_DIM,
    MASKED_KEY,
    MAX_BLOCK_Q,
    NO_KEY_MAX,
    ROPE_LANES,
    bitmap_rows,
    lane_sums,
    selected_keys,
    stage_keys,
)
from flywheel_tpu.sparse_attention.dsa.kernels.union_attention import (
    HEADER_FIRST_UNION,
    HEADER_LAST_UNION,
    HEADER_NUM_REAL,
    HEADER_ROW,
    ROW_FIRST_ROW,
    ROW_FIRST_TOKEN,
    ROW_NUM_PERIODS,
    ROW_NUM_TOKENS,
    ROW_SIZE,
    UNION_BLOCK_KV,
)

BLOCK_KV = UNION_BLOCK_KV
ROPE_BLOCK_ROWS = BLOCK_KV // ROPE_TOKENS_PER_ROW
# Note (deepolar): two row groups let the vector units run one group's
# softmax while the MXUs run the other's matmuls.
ROW_GROUPS = 2
NUM_UNION_SLOTS = 2
NUM_OUTPUT_SLOTS = 2
SEM_QUERY = 0
SEM_OUTPUT = 1
NUM_SEMS = 2
# Words of the SMEM state: the unions finished so far, the union whose
# copies are in flight into the next slot (-1 for none), and each output
# slot's pending copy, its first token and tokens (0 tokens for none).
STATE_ORDINAL = 0
STATE_PREFETCHED = 1
STATE_PENDING = 2
PENDING_WORDS = 2
STATE_WORDS = STATE_PENDING + NUM_OUTPUT_SLOTS * PENDING_WORDS


class VmemUnionParams(NamedTuple):
    """Static parameters of one call. has_previous_out: out aliases an
    earlier call's out; else the call zeros the rows past its real tokens."""

    union_tokens: int
    num_heads: int
    num_unions: int
    num_blocks: int
    num_slabs: int
    bitmap_rows: int
    sm_scale_log2: float
    has_previous_out: bool


class VmemUnionRefs(NamedTuple):
    """The kernel's operands, outputs and scratch."""

    schedule: jax.Array
    kv_scale: jax.Array
    q_nope: jax.Array
    q_pe_t: jax.Array
    nope_rows: jax.Array
    rope_rows: jax.Array
    bitmap: jax.Array
    previous_out: jax.Array | None
    out: jax.Array
    keys: jax.Array
    rope_words: jax.Array
    query_buffer: jax.Array
    q_pe_stage: jax.Array
    bitmap_stage: jax.Array
    out_stage: jax.Array
    row_max: jax.Array
    row_sum: jax.Array
    accumulator: jax.Array
    state: jax.Array
    sems: jax.Array


def schedule_lane(schedule: jax.Array, union: jax.Array, lane: int):
    return schedule[HEADER_ROW + 1 + union, lane]


def has_tokens(schedule: jax.Array, union: jax.Array) -> jax.Array:
    """Whether the union holds tokens; the schedule writes the rows of its
    first to last union only, so the rows of the others are stale."""
    first = schedule[HEADER_ROW, HEADER_FIRST_UNION]
    last = schedule[HEADER_ROW, HEADER_LAST_UNION]
    return (
        (union >= first)
        & (union <= last)
        & (schedule_lane(schedule, union, ROW_NUM_PERIODS) > 0)
    )


def union_blocks(schedule: jax.Array, union: jax.Array) -> jax.Array:
    """The kv blocks a union's size spans, at least one."""
    size = schedule_lane(schedule, union, ROW_SIZE)
    return jnp.maximum(pl.cdiv(size, BLOCK_KV), 1)


def row_block(
    union: jax.Array,
    block: jax.Array,
    schedule: jax.Array,
    num_unions: int,
    num_blocks: int,
) -> jax.Array:
    """The gathered-row block grid step (union, block) holds: the union's
    block, its last past its size; a union without tokens holds the first
    union's first block before it and the last union's last block after
    it, which a neighbouring step holds too, so the step copies nothing.
    num_blocks: each union's slot of blocks."""
    first = schedule[HEADER_ROW, HEADER_FIRST_UNION]
    last = schedule[HEADER_ROW, HEADER_LAST_UNION]
    is_held = has_tokens(schedule, union)
    held = jnp.where(is_held, union, jnp.where(union < first, first, last))
    held = jnp.clip(held, 0, num_unions - 1)
    last_block = union_blocks(schedule, held) - 1
    block = jnp.where(
        is_held,
        jnp.minimum(block, last_block),
        jnp.where(union < first, 0, last_block),
    )
    first_block = schedule_lane(schedule, held, ROW_FIRST_ROW) // BLOCK_KV
    # Note (deepolar): the rows of a union without tokens may be stale, so
    # the block stays within the gathered rows.
    return jnp.clip(first_block + block, 0, num_unions * num_blocks - 1)


class VmemUnionKernel:
    """One grid step (union, kv block) of the call."""

    def __init__(self, params: VmemUnionParams, refs: VmemUnionRefs):
        self.params = params
        self.refs = refs
        self.num_rows = params.union_tokens * params.num_heads
        self.group_tokens = params.union_tokens // ROW_GROUPS
        self.group_rows = self.group_tokens * params.num_heads
        self.kv_scale = refs.kv_scale[0]
        # Note (deepolar): K and V share the cache's kv_scale, so it folds
        # into the score scale and the output normalization, as in the
        # accumulator kernel.
        self.score_scale = self.kv_scale * params.sm_scale_log2

    def union_copies(self, union: jax.Array, slot: jax.Array) -> tuple:
        """The union's query and bitmap copies into its union slot."""
        refs = self.refs
        first_token = schedule_lane(refs.schedule, union, ROW_FIRST_TOKEN)
        num_tokens = schedule_lane(refs.schedule, union, ROW_NUM_TOKENS)
        sem = refs.sems.at[SEM_QUERY, slot]
        tokens = pl.ds(first_token, num_tokens)
        staged = pl.ds(0, num_tokens)
        rows = self.params.bitmap_rows
        return (
            pltpu.make_async_copy(
                refs.q_nope.at[tokens],
                refs.query_buffer.at[slot, staged, :, pl.ds(0, LATENT_DIM)],
                sem,
            ),
            pltpu.make_async_copy(
                refs.q_pe_t.at[tokens], refs.q_pe_stage.at[slot, staged], sem
            ),
            pltpu.make_async_copy(
                refs.bitmap.at[pl.ds(first_token * rows, num_tokens * rows)],
                refs.bitmap_stage.at[slot, pl.ds(0, num_tokens * rows)],
                sem,
            ),
        )

    def output_copy(self, first_token: jax.Array, num_tokens: jax.Array, slot):
        return pltpu.make_async_copy(
            self.refs.out_stage.at[slot, pl.ds(0, num_tokens)],
            self.refs.out.at[pl.ds(first_token, num_tokens)],
            self.refs.sems.at[SEM_OUTPUT, slot],
        )

    def wait_output(self, slot) -> None:
        """Waits the output copy in flight from slot, if any."""
        state = self.refs.state
        pending = STATE_PENDING + slot * PENDING_WORDS
        num_tokens = state[pending + 1]

        @pl.when(num_tokens > 0)
        def _wait():
            self.output_copy(state[pending], num_tokens, slot).wait()
            state[pending + 1] = 0

    def initialize(self) -> None:
        """Static lanes of the query buffer: token t's rows hold FLAG_QUERY
        in mask lane t and zeros in the other mask lanes; stale scratch could
        hold NaN, which a zero key lane turns into NaN."""
        refs = self.refs
        refs.query_buffer[...] = jnp.zeros(
            refs.query_buffer.shape, refs.query_buffer.dtype
        )
        shape = refs.query_buffer.shape[1:-1] + (MAX_BLOCK_Q,)
        flags = jnp.where(
            lax.broadcasted_iota(jnp.int32, shape, 0)
            == lax.broadcasted_iota(jnp.int32, shape, 2),
            FLAG_QUERY,
            0.0,
        ).astype(refs.query_buffer.dtype)
        for slot in range(NUM_UNION_SLOTS):
            refs.query_buffer[
                slot, :, :, pl.ds(LATENT_DIM + ROPE_LANES, MAX_BLOCK_Q)
            ] = flags
        refs.state[STATE_ORDINAL] = 0
        refs.state[STATE_PREFETCHED] = -1
        for slot in range(NUM_OUTPUT_SLOTS):
            refs.state[STATE_PENDING + slot * PENDING_WORDS + 1] = 0

    def start_union(self, union: jax.Array, slot: jax.Array) -> None:
        """Waits for the union's copies, starting them first unless the
        union before started them, puts its rope queries in their lanes and
        starts the next union's copies if it has tokens."""
        refs = self.refs
        state = refs.state

        @pl.when(state[STATE_PREFETCHED] != union)
        def _start():
            for copy in self.union_copies(union, slot):
                copy.start()

        for copy in self.union_copies(union, slot):
            copy.wait()
        next_union = union + 1
        has_next = next_union < self.params.num_unions
        next_lane = jnp.minimum(next_union, self.params.num_unions - 1)
        has_next &= has_tokens(refs.schedule, next_lane)
        state[STATE_PREFETCHED] = jnp.where(has_next, next_union, -1)

        @pl.when(has_next)
        def _prefetch():
            for copy in self.union_copies(next_lane, 1 - slot):
                copy.start()

        # Note (deepolar): the rope queries arrive heads minor and narrower
        # than a lane tile; a transpose and vector stores place them.
        q_pe = jnp.swapaxes(refs.q_pe_stage[slot].astype(jnp.float32), 1, 2)
        refs.query_buffer[slot, :, :, pl.ds(LATENT_DIM, ROPE_DIM)] = (
            q_pe.astype(refs.query_buffer.dtype)
        )

    def stage(self, union: jax.Array, block: jax.Array, slot) -> None:
        """The block's keys into keys, each token masked to its bitmap;
        keys past the union's size are zero."""
        refs = self.refs
        first_key = block * BLOCK_KV

        def _mask_lanes():
            is_selected = selected_keys(
                refs.bitmap_stage.at[slot],
                first_key,
                block_q=self.params.union_tokens,
                block_kv=BLOCK_KV,
                num_slabs=self.params.num_slabs,
                rows_per_token=self.params.bitmap_rows,
            )
            lane = lax.broadcasted_iota(jnp.int32, is_selected.shape, 1)
            return jnp.where(
                lane >= ROPE_LANES, jnp.where(is_selected, 0.0, MASKED_KEY), 0.0
            )

        stage_keys(
            refs.nope_rows,
            refs.rope_rows,
            refs.keys,
            refs.rope_words,
            schedule_lane(refs.schedule, union, ROW_SIZE) - first_key,
            _mask_lanes,
        )

    def softmax(self, slot, group: int, is_first: jax.Array) -> tuple:
        """Row group group's online-softmax update by the staged block:
        returns its rows, fp8 probabilities and the rescale of its earlier
        sums."""
        refs = self.refs
        rows = pl.ds(group * self.group_rows, self.group_rows)
        tokens = pl.ds(group * self.group_tokens, self.group_tokens)
        queries = refs.query_buffer[slot, tokens].reshape(
            self.group_rows, KEY_ROW_DIM
        )
        scores = lax.dot_general(
            queries,
            refs.keys[...],
            NT_DIM_NUMBERS,
            preferred_element_type=jnp.float32,
        )
        scores = scores * self.score_scale
        previous_max = jnp.where(is_first, NO_KEY_MAX, refs.row_max[rows])
        row_max = jnp.maximum(
            previous_max,
            lane_broadcast(scores.max(axis=1, keepdims=True), NUM_LANES),
        )
        rescale = jnp.exp2(previous_max - row_max)
        probabilities = jnp.exp2(scores - lane_broadcast(row_max, BLOCK_KV))
        refs.row_max[rows] = row_max
        previous_sum = jnp.where(is_first, 0.0, refs.row_sum[rows])
        refs.row_sum[rows] = rescale * previous_sum + lane_sums(probabilities)
        # Note (deepolar): probabilities round to fp8 for P @ V, as the
        # accumulator kernel's do; each is at most 1, so none overflows.
        return rows, probabilities.astype(FP8_DTYPE), rescale

    def accumulate(self, rows, probabilities, rescale, is_first) -> None:
        refs = self.refs
        pv = jnp.dot(
            probabilities,
            refs.keys[:, pl.ds(0, LATENT_DIM)],
            preferred_element_type=jnp.float32,
        )
        previous = jnp.where(is_first, 0.0, refs.accumulator[rows])
        refs.accumulator[rows] = (
            lane_broadcast(rescale, LATENT_DIM) * previous + pv
        )

    def attend(self, slot, is_first: jax.Array) -> None:
        """The union's update by the staged block, each row group's P @ V
        after the next group's softmax."""
        pending = self.softmax(slot, 0, is_first)
        for group in range(1, ROW_GROUPS):
            current = self.softmax(slot, group, is_first)
            self.accumulate(*pending, is_first)
            pending = current
        self.accumulate(*pending, is_first)

    def finish_union(self, union: jax.Array, slot) -> None:
        """The union's normalized rows into its output slot, whose copy
        starts; a row that saw no key gets 0."""
        refs = self.refs
        self.wait_output(slot)
        row_max = refs.row_max[...]
        row_sum = lane_broadcast(
            refs.row_sum[...].sum(axis=1, keepdims=True), NUM_LANES
        )
        has_keys = row_max > 0.5 * NO_KEY_MAX
        inverse = jnp.where(has_keys, self.kv_scale / row_sum, 0.0)
        refs.out_stage[slot] = (
            (refs.accumulator[...] * lane_broadcast(inverse, LATENT_DIM))
            .reshape(
                self.params.union_tokens, self.params.num_heads, LATENT_DIM
            )
            .astype(refs.out_stage.dtype)
        )
        first_token = schedule_lane(refs.schedule, union, ROW_FIRST_TOKEN)
        num_tokens = schedule_lane(refs.schedule, union, ROW_NUM_TOKENS)
        self.output_copy(first_token, num_tokens, slot).start()
        pending = STATE_PENDING + slot * PENDING_WORDS
        refs.state[pending] = first_token
        refs.state[pending + 1] = num_tokens

    def zero_padding(self) -> None:
        """Zero the output rows past the call's real tokens, which no union
        holds."""
        refs = self.refs
        num_tokens = refs.out.shape[0]
        union_tokens = self.params.union_tokens
        first_padding = refs.schedule[HEADER_ROW, HEADER_NUM_REAL]
        num_chunks = (
            num_tokens - first_padding + union_tokens - 1
        ) // union_tokens

        @pl.when(num_chunks > 0)
        def _zero():
            refs.out_stage[0] = jnp.zeros(
                refs.out_stage.shape[1:], refs.out_stage.dtype
            )

            def _chunk(chunk, carry):
                start = first_padding + chunk * union_tokens
                copy = self.output_copy(
                    start, jnp.minimum(union_tokens, num_tokens - start), 0
                )
                copy.start()
                copy.wait()
                return carry

            lax.fori_loop(0, num_chunks, _chunk, 0)

    def run(self) -> None:
        refs = self.refs
        params = self.params
        union = pl.program_id(0)
        block = pl.program_id(1)
        pl.when((union == 0) & (block == 0))(self.initialize)
        num_blocks = union_blocks(refs.schedule, union)

        @pl.when(has_tokens(refs.schedule, union) & (block < num_blocks))
        def _attend():
            ordinal = refs.state[STATE_ORDINAL]
            slot = lax.rem(ordinal, NUM_UNION_SLOTS)
            pl.when(block == 0)(
                functools.partial(self.start_union, union, slot)
            )
            self.stage(union, block, slot)
            self.attend(slot, block == 0)

            @pl.when(block == num_blocks - 1)
            def _finish():
                self.finish_union(union, lax.rem(ordinal, NUM_OUTPUT_SLOTS))
                refs.state[STATE_ORDINAL] = ordinal + 1

        @pl.when(
            (union == params.num_unions - 1) & (block == params.num_blocks - 1)
        )
        def _end():
            for slot in range(NUM_OUTPUT_SLOTS):
                self.wait_output(slot)
            if not params.has_previous_out:
                self.zero_padding()


def split_refs(refs: tuple, params: VmemUnionParams) -> VmemUnionRefs:
    """The pallas_call's refs, in dsa_union_attention_vmem_pallas's order,
    as VmemUnionRefs; previous_out None when absent."""
    refs = list(refs)
    if not params.has_previous_out:
        refs.insert(VmemUnionRefs._fields.index("previous_out"), None)
    return VmemUnionRefs(*refs)


def union_attention_vmem_kernel(
    *refs: jax.Array, params: VmemUnionParams
) -> None:
    VmemUnionKernel(params, split_refs(refs, params)).run()


def scratch_shapes(params: VmemUnionParams, q_dtype: jnp.dtype) -> list:
    """The kernel's scratch, in VmemUnionRefs order."""
    union_tokens, num_heads = params.union_tokens, params.num_heads
    num_rows = union_tokens * num_heads
    return [
        pltpu.VMEM((BLOCK_KV, KEY_ROW_DIM), FP8_DTYPE),
        pltpu.VMEM((BLOCK_KV // QUAD_TOKENS, NUM_LANES), jnp.int32),
        pltpu.VMEM(
            (NUM_UNION_SLOTS, union_tokens, num_heads, KEY_ROW_DIM), q_dtype
        ),
        pltpu.VMEM(
            (NUM_UNION_SLOTS, union_tokens, ROPE_DIM, num_heads), q_dtype
        ),
        pltpu.VMEM(
            (NUM_UNION_SLOTS, union_tokens * params.bitmap_rows, NUM_LANES),
            jnp.int32,
        ),
        pltpu.VMEM(
            (NUM_OUTPUT_SLOTS, union_tokens, num_heads, LATENT_DIM), q_dtype
        ),
        pltpu.VMEM((num_rows, NUM_LANES), jnp.float32),
        pltpu.VMEM((num_rows, NUM_LANES), jnp.float32),
        pltpu.VMEM((num_rows, LATENT_DIM), jnp.float32),
        pltpu.SMEM((STATE_WORDS,), jnp.int32),
        pltpu.SemaphoreType.DMA((NUM_SEMS, NUM_UNION_SLOTS)),
    ]


@functools.partial(
    jax.jit,
    static_argnames=(
        "union_tokens",
        "num_unions",
        "sm_scale",
        "num_slabs",
        "force_replay",
    ),
)
def dsa_union_attention_vmem_pallas(
    q_nope: jax.Array,
    q_pe_t: jax.Array,
    nope_rows: jax.Array,
    rope_rows: jax.Array,
    bitmap: jax.Array,
    schedule: jax.Array,
    kv_scale: jax.Array,
    *,
    union_tokens: int,
    num_unions: int,
    sm_scale: float,
    num_slabs: int,
    previous_out: jax.Array | None,
    force_replay: bool = False,
) -> jax.Array:
    """dsa_union_attention_pallas without MXU accumulators: the same
    operands and output. force_replay is accepted for the same signature
    and has no effect: the online softmax has no replay.

    nope_rows holds num_unions slots of whole UNION_BLOCK_KV blocks, union
    u's rows from its schedule row's first row.
    """
    del force_replay  # Unused: no union replays.
    num_rows = nope_rows.shape[0]
    if num_rows % (num_unions * BLOCK_KV) or union_tokens % ROW_GROUPS:
        raise ValueError(
            f"nope_rows ({num_rows}) must hold {num_unions} unions of whole "
            f"{BLOCK_KV}-row blocks, and union_tokens ({union_tokens}) whole "
            f"row groups of {ROW_GROUPS}."
        )
    num_heads = q_nope.shape[1]
    params = VmemUnionParams(
        union_tokens=union_tokens,
        num_heads=num_heads,
        num_unions=num_unions,
        num_blocks=num_rows // num_unions // BLOCK_KV,
        num_slabs=num_slabs,
        bitmap_rows=bitmap_rows(num_slabs),
        sm_scale_log2=sm_scale * LOG2E,
        has_previous_out=previous_out is not None,
    )

    def _nope_map(union, block, schedule):
        return (
            row_block(union, block, schedule, num_unions, params.num_blocks),
            0,
        )

    hbm_spec = pl.BlockSpec(memory_space=pltpu.HBM)
    inputs = [kv_scale, q_nope, q_pe_t, nope_rows, rope_rows, bitmap]
    in_specs = [
        pl.BlockSpec(memory_space=pltpu.SMEM),
        hbm_spec,
        hbm_spec,
        pl.BlockSpec((BLOCK_KV, NOPE_WORDS), _nope_map),
        pl.BlockSpec((ROPE_BLOCK_ROWS, NOPE_WORDS), _nope_map),
        hbm_spec,
    ]
    aliases = {}
    if previous_out is not None:
        aliases = {1 + len(inputs): 0}
        inputs.append(previous_out)
        in_specs.append(hbm_spec)
    return pl.pallas_call(
        functools.partial(union_attention_vmem_kernel, params=params),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=1,
            grid=(num_unions, params.num_blocks),
            in_specs=in_specs,
            out_specs=hbm_spec,
            scratch_shapes=scratch_shapes(params, q_nope.dtype),
        ),
        out_shape=jax.ShapeDtypeStruct(q_nope.shape, q_nope.dtype),
        input_output_aliases=aliases,
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("arbitrary", "arbitrary"),
            vmem_limit_bytes=vmem_limit_bytes(),
        ),
        name="dsa_union_attention",
    )(schedule, *inputs)
