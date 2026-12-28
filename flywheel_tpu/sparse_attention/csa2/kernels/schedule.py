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

"""The CSA2 attention kernel's steps: which tokens a step attends and the
SWA tiles they read, worked out by the kernel's scalar core from cu_q_lens,
kv_lens and, when given, the windows.

A step attends up to G consecutive tokens of the call. Its SWA rows come in
tiles of TILE_ROWS positions, TILE_CHUNKS chunks of CHUNK_ROWS from the
first position of the tile's window rounded down to CHUNK_ROWS. A run is
consecutive tokens of one request whose windows join (each starts by the
end of the one before) and fit in one tile: default windows of up to G
tokens always do; given windows are checked token by token. Three layouts,
chosen with G from the shapes (step_shape):

- TOKEN_TILES, a tile per token: step k holds tokens [first + k G,
  first + (k + 1) G); tables map each token to its request and position;
- TWO_RUNS: a step holds at most G tokens in at most two runs, each with
  its tile; a token's matmuls on the other run's tile take a zero row;
- ONE_RUN: a step holds one run and reads one tile.

The shared-tile steps are packed greedily into a table before the stream
starts. A one-run call that routes its requests (routes given) attends
those of one mode only: its steps skip the other requests' tokens.

Slots past a step's tokens repeat its last token; their outputs are not
written.
"""

from typing import NamedTuple

import jax
import jax.numpy as jnp
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

HEAD_DIM = 512
MXU_TILE = 256
NUM_MXUS = 2
# A token's gathered record slots, two MXU blocks.
RECORD_SLOTS = 512
RECORD_BLOCKS = RECORD_SLOTS // MXU_TILE
SWA_WINDOW = 128
CHUNK_ROWS = 64
TILE_CHUNKS = 4
TILE_ROWS = CHUNK_ROWS * TILE_CHUNKS
# Note (david): an MXU holds ACCUMULATOR_ROWS f32 rows of MXU_TILE lanes; a
# token takes 2 H rows of each (its QK and its P @ V, the two sets
# alternating by step), so a step attends at most ACCUMULATOR_ROWS / (2 H)
# tokens. The main softmax runs two slots behind its QK, so a step has at
# least MIN_TOKENS_PER_STEP slots.
ACCUMULATOR_ROWS = 1024
MAX_TOKENS_PER_STEP = 8
MIN_TOKENS_PER_STEP = 2
# Lanes of a shared-tile step's row: its first token, its tokens, the tokens
# of its first run and the requests of its two runs.
STEP_FIRST = 0
STEP_COUNT = 1
STEP_SPLIT = 2
STEP_REQUEST_A = 3
STEP_REQUEST_B = 4
STEP_POS_BASE_A = 5
STEP_POS_BASE_B = 6
STEP_WORDS = 8
# Words of a token's window [lo, hi) in the flat windows.
WINDOW_WORDS = 2


def max_tokens_per_step(num_heads: int) -> int:
    """The most slots a step has at num_heads (a multiple of 16) heads."""
    return min(MAX_TOKENS_PER_STEP, ACCUMULATOR_ROWS // (2 * num_heads))


TOKEN_TILES = "token_tiles"
TWO_RUNS = "two_runs"
ONE_RUN = "one_run"


class StepCost(NamedTuple):
    """Nanoseconds of a step: fixed[layout], plus for each of its slots,
    whether a token fills it or not, slot and slot_head a head."""

    fixed: dict[str, float]
    slot: float
    slot_head: float


# Note (david): two runs add a second tile's copies, table walk and MXU work
# to a step; a slot with main records also pushes their RECORD_SLOTS keys,
# whatever its heads. Measured on v7x at 64 and 128 heads.
RECORD_STEP_COST = StepCost(
    fixed={ONE_RUN: 460, TWO_RUNS: 905}, slot=55, slot_head=1.41
)
SWA_STEP_COST = StepCost(
    fixed={ONE_RUN: 510, TWO_RUNS: 820}, slot=0, slot_head=0.57
)


def packed_steps(lengths: list[int], group: int, layout: str) -> int:
    """The steps Schedule.pack_steps packs requests of lengths tokens into,
    with default windows."""
    steps, request, taken = 0, 0, 0
    while request < len(lengths):
        room = group
        for _ in range(2 if layout == TWO_RUNS else 1):
            if room == 0 or request == len(lengths):
                break
            run = min(room, lengths[request] - taken)
            room, taken = room - run, taken + run
            if taken == lengths[request]:
                request, taken = request + 1, 0
        steps += 1
    return steps


def step_shape(
    num_tokens: int, num_requests: int, num_heads: int, has_records: bool
) -> tuple[str, int]:
    """The static (layout, slots per step G) rule: a tile per token when a
    call has no more tokens than requests (decode); else the shared-tile
    layout and G of the least cost over the call's steps, each request
    holding the call's mean tokens. Ties take the larger G, then one run."""
    largest = max_tokens_per_step(num_heads)
    if num_tokens <= num_requests:
        return TOKEN_TILES, largest
    per_request, extra = divmod(num_tokens, num_requests)
    lengths = [per_request + 1] * extra + [per_request] * (num_requests - extra)
    cost = RECORD_STEP_COST if has_records else SWA_STEP_COST
    slot = cost.slot + num_heads * cost.slot_head

    def _cost(shape):
        layout, group = shape
        steps = packed_steps(lengths=lengths, group=group, layout=layout)
        return steps * (cost.fixed[layout] + group * slot)

    return min(
        (
            (layout, group)
            for group in range(largest, MIN_TOKENS_PER_STEP - 1, -1)
            for layout in (ONE_RUN, TWO_RUNS)
        ),
        key=_cost,
    )


def tiles_per_step(layout: str, group: int) -> int:
    return {TOKEN_TILES: group, TWO_RUNS: 2, ONE_RUN: 1}[layout]


def max_steps(num_tokens: int, group: int, layout: str) -> int:
    """The most steps num_tokens tokens take. A two-run step holds two
    tokens unless it is the last."""
    if layout == TOKEN_TILES:
        return -(-num_tokens // group)
    if layout == TWO_RUNS:
        return num_tokens // 2 + 1
    return num_tokens


class Tile(NamedTuple):
    """An SWA tile: its request, its first position (a multiple of
    CHUNK_ROWS) and the window [lo, hi) its rows serve."""

    request: jax.Array
    first_position: jax.Array
    lo: jax.Array
    hi: jax.Array


def tile_of(request, lo, hi) -> Tile:
    return Tile(request, lo & ~(CHUNK_ROWS - 1), lo, hi)


class Schedule:
    """The steps of one kernel call over its tokens [first, end); end_real
    is where the call's real tokens end within them.

    cu_q_lens, kv_lens: SMEM; windows: the flat SMEM windows of the call's
    chunk tokens [first, first + chunk) or None for the default ones;
    token_requests, token_positions, steps: SMEM scratch of the chunk's
    tokens and steps; routes: (B,) SMEM, negative for a request of the
    sparse mode, or None to attend every request; attends_routed: the call
    attends the other requests; skips: whether a request takes the other
    mode.
    """

    def __init__(
        self,
        cu_q_lens,
        kv_lens,
        windows,
        token_requests,
        token_positions,
        steps,
        *,
        first,
        end_real,
        group: int,
        layout: str,
        routes=None,
        attends_routed: bool = False,
        skips=False,
        swa_metadata=None,
    ):
        assert routes is None or layout == ONE_RUN, layout
        self.cu_q_lens = cu_q_lens
        self.kv_lens = kv_lens
        self.windows = windows
        self.token_requests = token_requests
        self.token_positions = token_positions
        self.steps = steps
        self.token_requests_ro = pltpu.annotate(token_requests, no_store=True)
        self.token_positions_ro = pltpu.annotate(token_positions, no_store=True)
        self.steps_ro = (
            steps
            if swa_metadata is not None
            else pltpu.annotate(steps, no_store=True)
        )
        self.first = first
        self.end_real = end_real
        self.group = group
        self.is_token_tiles = layout == TOKEN_TILES
        self.has_two_runs = layout == TWO_RUNS
        self.num_tiles = tiles_per_step(layout, group)
        self.num_requests = cu_q_lens.shape[0] - 1
        self.swa_metadata = swa_metadata
        if swa_metadata is not None:
            assert layout == ONE_RUN and windows is None
        self.routes = routes
        self.attends_routed = attends_routed
        self.skips = skips

    def attends(self, request) -> jax.Array:
        return (self.routes[request] >= 0) == self.attends_routed

    def position(self, token, request):
        if self.swa_metadata is not None:
            # In the compact layout the scalar operand is per-token positions.
            return self.kv_lens[token]
        return self.kv_lens[request] - self.cu_q_lens[request + 1] + token

    def window(self, token, request):
        """The token's window [lo, hi)."""
        return self.window_at(
            token, lambda: self.position(token, request), request
        )

    def default_window_start(self, position, request):
        """Causal lower bound with the replay floor, before clipping to hi."""
        lo = jnp.maximum(position - (SWA_WINDOW - 1), 0)
        if self.swa_metadata is not None:
            lo = jnp.maximum(lo, self.swa_metadata[1, request])
        return lo

    def verify_tile(self, request, first_position, count) -> Tile:
        """Union of a contiguous run's causal windows on the compact table."""
        # The first queries may have empty windows. Clipping the floor to
        # the first query's end would expose stale KV rows to the shared PV.
        hi = first_position + count
        lo = jnp.minimum(self.default_window_start(first_position, request), hi)
        return tile_of(request, lo, hi)

    def window_at(self, token, position, request):
        """The token's given window, or the default one at position()."""
        if self.windows is not None:
            row = (token - self.first) * WINDOW_WORDS
            return self.windows[row], self.windows[row + 1]
        at = position()
        lo = self.default_window_start(at, request)
        if self.swa_metadata is not None:
            lo = jnp.minimum(lo, at + 1)
        return lo, at + 1

    def build(self) -> jax.Array:
        """Writes the token table or the step rows; returns the steps."""
        if self.swa_metadata is not None:
            return self.pack_verify()
        if self.is_token_tiles:
            self.map_requests()
            num_tokens = jnp.maximum(self.end_real - self.first, 0)
            return (num_tokens + self.group - 1) // self.group
        if isinstance(self.skips, bool):
            return self.pack_steps(self.skips)
        # A call whose requests all take its mode packs as one without routes.
        return lax.cond(
            self.skips,
            lambda: self.pack_steps(True),
            lambda: self.pack_steps(False),
        )

    def map_requests(self) -> None:
        """token_requests and token_positions [t - first] = the request
        and the position of each real token t."""

        @pl.loop(0, self.num_requests)
        def _request(request):
            start = jnp.maximum(self.cu_q_lens[request], self.first)
            stop = jnp.minimum(self.cu_q_lens[request + 1], self.end_real)
            offset = self.position(0, request)

            @pl.when(stop > start)
            def _nonempty():
                self.token_requests[start - self.first] = request
                self.token_positions[start - self.first] = offset + start

                @pl.when(stop > start + 1)
                def _rest():
                    @pl.loop(start + 1, stop)
                    def _token(token):
                        self.token_requests[token - self.first] = request
                        self.token_positions[token - self.first] = (
                            offset + token
                        )

    def run_length(self, token, request, limit):
        """The tokens from token on, up to limit (at most G), whose windows
        join (each starts by the end of the one before, so that the run's
        tile serves only positions some window covers) and fit in one tile
        from the token's window's first chunk: the prefix of the next G - 1
        tokens for which both hold. A request's windows never move back."""
        if self.windows is None:
            return limit
        lo, previous_hi = self.window(token, request)
        capacity = (lo & ~(CHUNK_ROWS - 1)) + TILE_ROWS
        last_row = self.windows.shape[0] // WINDOW_WORDS - 1
        length = jnp.int32(1)
        joined = jnp.bool_(True)
        for offset in range(1, self.group):
            row = jnp.minimum(token - self.first + offset, last_row)
            next_lo = self.windows[row * WINDOW_WORDS]
            next_hi = self.windows[row * WINDOW_WORDS + 1]
            joined = (
                joined
                & (offset < limit)
                & (next_lo <= previous_hi)
                & (next_hi <= capacity)
            )
            length = length + joined.astype(jnp.int32)
            previous_hi = next_hi
        return length

    def run_from(self, token, request, limit):
        """(request, length) of the run that starts at token, within limit."""
        request = lax.while_loop(
            lambda r: self.cu_q_lens[r + 1] <= token, lambda r: r + 1, request
        )
        limit = jnp.minimum(limit, self.cu_q_lens[request + 1] - token)
        return request, self.run_length(token, request, limit)

    def next_attended(self, position, request, skips: bool):
        """(token, request): with skips the first token from position on of
        a request the call attends, or a token at or past end_real; request
        walks from the given one, at or before the token's."""
        if not skips:
            return position, request
        last_request = self.num_requests - 1

        def _is_skipped(carry):
            position, request = carry
            request = jnp.minimum(request, last_request)
            holds = self.cu_q_lens[request + 1] > position
            return (position < self.end_real) & jnp.logical_not(
                holds & self.attends(request)
            )

        def _skip(carry):
            position, request = carry
            end = self.cu_q_lens[request + 1]
            return jnp.maximum(position, end), request + 1

        return lax.while_loop(_is_skipped, _skip, (position, request))

    def pack_verify(self) -> jax.Array:
        """Build one-run steps without a nested search for the next request."""

        def _step(carry):
            position, request, index = carry
            stop = jnp.minimum(self.cu_q_lens[request + 1], self.end_real)
            following = jnp.minimum(stop, position + self.group)
            # Empty requests advance only the request cursor. Their provisional
            # row is overwritten by the next live run before it can be read.
            row = index * STEP_WORDS
            self.steps[row + STEP_FIRST] = position
            self.steps[row + STEP_COUNT] = following - position
            self.steps[row + STEP_REQUEST_A] = request
            self.steps[row + STEP_POS_BASE_A] = self.kv_lens[position]
            return (
                following,
                request + (following == stop).astype(jnp.int32),
                index + (position < stop).astype(jnp.int32),
            )

        _, _, num_steps = lax.while_loop(
            lambda carry: carry[0] < self.end_real,
            _step,
            (self.first, jnp.int32(0), jnp.int32(0)),
        )
        return num_steps

    def pack_steps(self, skips: bool) -> jax.Array:
        """Greedy shared-tile steps: a run from the step's first token, then
        a second run if the step has room; with skips, runs of attended
        requests only."""

        def _step(carry):
            position, request, index = carry
            request_a, run_a = self.run_from(
                position,
                request,
                jnp.minimum(self.group, self.end_real - position),
            )
            second = position + run_a
            request_b, run_b = request_a, jnp.int32(0)
            if self.has_two_runs:
                room = jnp.minimum(self.group - run_a, self.end_real - second)
                request_b, run_b = self.run_from(
                    jnp.minimum(second, self.end_real - 1),
                    request_a,
                    jnp.maximum(room, 1),
                )
                run_b = jnp.where(room > 0, run_b, 0)
                request_b = jnp.where(room > 0, request_b, request_a)
            row = index * STEP_WORDS
            self.steps[row + STEP_FIRST] = position
            self.steps[row + STEP_COUNT] = run_a + run_b
            self.steps[row + STEP_SPLIT] = run_a
            self.steps[row + STEP_REQUEST_A] = request_a
            self.steps[row + STEP_REQUEST_B] = request_b
            self.steps[row + STEP_POS_BASE_A] = self.position(
                position, request_a
            )
            if self.has_two_runs:
                self.steps[row + STEP_POS_BASE_B] = self.position(
                    position, request_b
                )
            return (
                *self.next_attended(second + run_b, request_a, skips),
                index + 1,
            )

        _, _, num_steps = lax.while_loop(
            lambda carry: carry[0] < self.end_real,
            _step,
            (
                *self.next_attended(self.first, jnp.int32(0), skips),
                jnp.int32(0),
            ),
        )
        return num_steps

    def view(self, index) -> "StepView":
        return StepView(self, index)


class StepView:
    """One step's tokens and tiles; index must be a built step. A view
    reads each slot's request and window and each tile once."""

    def __init__(self, schedule: Schedule, index):
        self.schedule = schedule
        self.cache = {}
        group = schedule.group
        if schedule.is_token_tiles:
            self.first = schedule.first + index * group
            self.count = jnp.minimum(group, schedule.end_real - self.first)
            self.split = self.count
        else:
            row = index * STEP_WORDS
            self.first = schedule.steps_ro[row + STEP_FIRST]
            self.count = schedule.steps_ro[row + STEP_COUNT]
            self.request_a = schedule.steps_ro[row + STEP_REQUEST_A]
            self.pos_base_a = schedule.steps_ro[row + STEP_POS_BASE_A]
            if schedule.has_two_runs:
                self.split = schedule.steps_ro[row + STEP_SPLIT]
                self.request_b = schedule.steps_ro[row + STEP_REQUEST_B]
                self.pos_base_b = schedule.steps_ro[row + STEP_POS_BASE_B]
            else:
                self.split = self.count
                self.request_b = self.request_a
                self.pos_base_b = self.pos_base_a

    def token(self, slot) -> jax.Array:
        """The token of slot: the step's last token past its count."""
        return self.first + jnp.minimum(slot, self.count - 1)

    def cached(self, key, compute):
        """compute() once per key; a key with a traced slot is not kept."""
        if not all(isinstance(part, (int, str)) for part in key):
            return compute()
        if key not in self.cache:
            self.cache[key] = compute()
        return self.cache[key]

    def request(self, slot) -> jax.Array:
        if not self.schedule.is_token_tiles and not self.schedule.has_two_runs:
            return self.request_a
        return self.cached(("request", slot), lambda: self.read_request(slot))

    def read_request(self, slot) -> jax.Array:
        if self.schedule.is_token_tiles:
            return self.schedule.token_requests_ro[
                self.token(slot) - self.schedule.first
            ]
        return jnp.where(
            jnp.minimum(slot, self.count - 1) < self.split,
            self.request_a,
            self.request_b,
        )

    def position(self, slot) -> jax.Array:
        return self.cached(("position", slot), lambda: self.read_position(slot))

    def read_position(self, slot) -> jax.Array:
        if self.schedule.is_token_tiles:
            return self.schedule.token_positions_ro[
                self.token(slot) - self.schedule.first
            ]
        offset = jnp.minimum(slot, self.count - 1)
        if not self.schedule.has_two_runs:
            return self.pos_base_a + offset
        base = jnp.where(offset < self.split, self.pos_base_a, self.pos_base_b)
        return base + offset

    def window(self, slot) -> tuple[jax.Array, jax.Array]:
        return self.cached(
            ("window", slot),
            lambda: self.schedule.window_at(
                self.token(slot),
                lambda: self.position(slot),
                self.request_a
                if self.schedule.swa_metadata is not None
                else None,
            ),
        )

    def tile(self, index: int) -> Tile:
        return self.cached(("tile", index), lambda: self.read_tile(index))

    def read_tile(self, index: int) -> Tile:
        """Tile index: slot index's own, or a shared run's; the second
        shared tile serves no position when the step has one run."""
        if self.schedule.is_token_tiles:
            return tile_of(self.request(index), *self.window(index))
        if self.schedule.swa_metadata is not None and index == 0:
            return self.schedule.verify_tile(
                self.request_a, self.pos_base_a, self.count
            )
        if index == 0:
            first, last = 0, self.split - 1
        else:
            first, last = self.split, self.count - 1
        lo = self.window(first)[0]
        hi = self.window(last)[1]
        if index:
            hi = jnp.where(self.split < self.count, hi, lo)
        return tile_of(self.request(first), lo, hi)

    def is_member(self, tile: int, slot: int):
        """Whether slot is a token of shared tile."""
        if tile == 0:
            return slot < self.split
        return (slot >= self.split) & (slot < self.count)
