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

"""Numerical and cache contracts of the public KDA entry points."""

import dataclasses

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from flywheel_tpu.linear_attention.kda import wrapper
from tests.linear_attention.harness import TPU_ONLY
from tests.linear_attention.reference import (
    assert_close,
    naive_recurrent_kda,
    randn,
    uniform,
)

F32 = jnp.dtype(jnp.float32)
BF16 = jnp.dtype(jnp.bfloat16)
REPLAY_WINDOW = 16


def test_replay_checkpoint_wire_layout() -> None:
    """Check both checkpoint conversions against an independent wire image."""
    bits = np.uint32(0x3F000001) + np.arange(16 * 128, dtype=np.uint32).reshape(
        1, 16, 128
    ) * np.uint32(193)
    hi = (bits + np.uint32(0x8000)) >> np.uint32(16)
    lo = bits & np.uint32(0xFFFF)
    expected = np.stack([
        halves[:, :8] | (halves[:, 8:] << np.uint32(16)) for halves in (hi, lo)
    ]).view(np.int32)
    state = jnp.asarray(bits.view(np.float32))

    actual = wrapper.split_checkpoint(state)
    assert actual.shape == expected.shape and actual.dtype == jnp.int32
    np.testing.assert_array_equal(actual, expected)
    decoded = wrapper.merge_checkpoint(jnp.asarray(expected))
    np.testing.assert_array_equal(np.asarray(decoded).view(np.uint32), bits)


@TPU_ONLY
def test_unbounded_gate_preserves_small_softplus() -> None:
    """A tiny softplus can still make an order-one state update."""
    n_kq = n_v = 1
    d = 128
    dim = 3 * d
    query_lens = jnp.array([1, 65], jnp.int32)
    slots = jnp.array([1, 2], jnp.int32)
    (conv, state), out = wrapper.fused_conv1d_kda(
        jnp.zeros((66, dim), BF16),
        jnp.zeros((66, n_v), F32),
        jnp.full((66, n_v * d), -20, BF16),
        jnp.zeros((3, 3, dim), F32),
        jnp.ones((3, n_v, d, d), F32),
        jnp.zeros((dim, 1, 4), F32),
        None,
        jnp.full((n_v,), 20, F32),
        jnp.zeros((n_v * d,), F32),
        jnp.array([0, 1, 66], jnp.int32),
        slots,
        jnp.array([1, 1, 2], jnp.int32),
        query_lens + 1,
        slots,
        n_kq=n_kq,
        n_v=n_v,
        d_k=d,
        d_v=d,
        kernel_size=4,
        beta_is_activated=True,
    )
    # Use independent f64 arithmetic, with a short-lived decay in prefill.
    decay = np.exp(-np.exp(20.0) * np.logaddexp(0.0, -20.0))
    np.testing.assert_allclose(state[1], decay, rtol=1e-5, atol=0)
    np.testing.assert_allclose(state[2], decay**65, rtol=1e-4, atol=0)
    np.testing.assert_array_equal(conv, 0)
    np.testing.assert_array_equal(out, 0)
    np.testing.assert_array_equal(state[0], 1)


@dataclasses.dataclass(frozen=True)
class Case:
    """The public call shape and storage options for one packed batch."""

    query_lens: tuple[int, ...]
    num_decode: int
    window: int = 1
    n_kq: int = 2
    n_v: int = 4
    d: int = 128
    chunk: int = 64
    kernel_size: int = 4
    compute_dtype: jnp.dtype = F32
    cache_dtype: jnp.dtype = F32
    record_dtype: jnp.dtype | None = None
    lower_bound: float | None = None
    beta_is_activated: bool = False
    conv_bias: bool = True


CASES = [
    pytest.param(Case((1, 1, 1, 1, 1, 257, 37), 5), id="decode-prefill-ring"),
    pytest.param(
        Case(
            (4, 2, 1, 145),
            3,
            window=4,
            d=64,
            chunk=32,
            lower_bound=-5.0,
            beta_is_activated=True,
            cache_dtype=BF16,
        ),
        id="ragged-verify-bf16-cache",
    ),
    pytest.param(
        Case((1, 1, 57), 2, n_v=2, d=64, chunk=32, compute_dtype=BF16),
        id="bf16-compute-unbounded",
    ),
    pytest.param(
        Case(
            (1, 1, 57),
            2,
            n_v=2,
            d=64,
            chunk=32,
            compute_dtype=BF16,
            lower_bound=-5.0,
        ),
        id="bf16-compute-bounded",
    ),
    pytest.param(
        Case((1, 1, 1), 3, n_kq=8, n_v=24),
        id="decode-gqa-ratio-3",
    ),
    pytest.param(Case((33,), 0, n_kq=1, n_v=2, d=64), id="narrow-prefill"),
    pytest.param(
        Case(
            (1, 1, 137),
            2,
            n_kq=16,
            n_v=32,
            d=64,
            kernel_size=5,
            conv_bias=False,
        ),
        id="grouped-prefill-and-decode",
    ),
    pytest.param(
        Case((4, 2, 1, 145), 3, window=4, record_dtype=F32),
        id="replay-f32-packed-verify",
    ),
    pytest.param(
        Case((3, 2, 1, 145), 3, window=3, record_dtype=BF16, lower_bound=-5.0),
        id="replay-bf16-ragged-verify",
    ),
    pytest.param(
        Case(
            (4, 2, 1, 145), 3, window=4, n_kq=8, n_v=16, d=64, record_dtype=BF16
        ),
        id="replay-bf16-grouped-flush",
    ),
]


def _assert_heads_close(
    name: str, ref: np.ndarray, actual: np.ndarray, head_axis: int, tol: float
) -> None:
    ref = np.moveaxis(np.asarray(ref, dtype=np.float64), head_axis, 0)
    actual = np.moveaxis(np.asarray(actual, dtype=np.float64), head_axis, 0)
    axes = tuple(range(1, ref.ndim))
    rms = np.sqrt(np.mean(ref**2, axis=axes))
    err = np.sqrt(np.mean((actual - ref) ** 2, axis=axes))
    np.testing.assert_array_less(
        err, tol * rms + 2e-6, err_msg=f"{name}: RMS per head"
    )


def _fold(
    state: np.ndarray,
    records: np.ndarray,
    gates: np.ndarray,
    case: Case,
) -> np.ndarray:
    state = state.astype(np.float64)
    for record, gate in zip(records, gates, strict=True):
        u = record[: case.n_v * case.d].reshape(case.n_v, case.d)
        key = record[case.n_v * case.d :].reshape(case.n_kq, case.d)
        key = np.repeat(key, case.n_v // case.n_kq, axis=0)
        state *= np.exp(gate.astype(np.float64).reshape(case.n_v, case.d))[
            ..., None
        ]
        state += key.astype(np.float64)[..., None] * u[:, None, :]
    return state


def _reference_activations(
    history: jax.Array,
    tokens: jax.Array,
    weight: jax.Array,
    bias: jax.Array | None,
    case: Case,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    rows = jnp.concatenate([history, tokens.astype(jnp.float32)])
    length = tokens.shape[0]
    conv = sum(
        rows[tap : tap + length] * weight[:, 0, tap]
        for tap in range(case.kernel_size)
    )
    if bias is not None:
        conv = conv + bias
    z = jax.nn.silu(conv)
    split = case.n_kq * case.d
    q, k, v = z[:, :split], z[:, split : 2 * split], z[:, 2 * split :]

    def norm(x: jax.Array) -> jax.Array:
        return x * jax.lax.rsqrt(jnp.sum(x * x, axis=-1, keepdims=True) + 1e-6)

    return (
        norm(q.reshape(1, length, case.n_kq, case.d)),
        norm(k.reshape(1, length, case.n_kq, case.d)),
        v.reshape(1, length, case.n_v, case.d),
        rows,
    )


def _reference_scan(
    rows: tuple[jax.Array, ...], initial: jax.Array, length: int
) -> tuple[jax.Array, jax.Array]:
    return naive_recurrent_kda(
        *(row[:, :length] for row in rows),
        initial_state=initial,
        output_final_state=True,
    )


@TPU_ONLY
@pytest.mark.parametrize("case", CASES)
def test_packed_io_and_cache_contract(case: Case) -> None:
    """Compare packed mixed/verify calls to independent per-sequence scans."""
    rng = np.random.default_rng(109)
    n_kq, n_v, d = case.n_kq, case.n_v, case.d
    is_replay = case.record_dtype is not None
    num_seqs = len(case.query_lens)
    num_tokens = sum(case.query_lens)
    padded_tokens = (num_tokens + 15) // 8 * 8
    num_slots = 2 + 2 * num_seqs * case.window
    dim = (2 * n_kq + n_v) * d
    prev = case.kernel_size - 1
    qkv = randn(rng, (padded_tokens, dim)).astype(BF16)
    raw_g = randn(rng, (padded_tokens, n_v, d)).astype(BF16)
    beta = jax.nn.sigmoid(randn(rng, (padded_tokens, n_v)))
    b = beta if case.beta_is_activated else jnp.log(beta) - jnp.log1p(-beta)
    weight = (
        uniform(rng, (dim, 1, case.kernel_size), -0.5, 0.5)
        .astype(BF16)
        .astype(F32)
    )
    bias = randn(rng, (dim,)) * 0.1 if case.conv_bias else None
    a_log = randn(rng, (n_v,)) * 0.2
    dt_bias = randn(rng, (n_v, d)) * 0.2
    starts = np.concatenate(([0], np.cumsum(case.query_lens))).astype(np.int32)
    slots = 1 + np.arange(num_seqs, dtype=np.int32) * case.window
    reads = slots + num_seqs * case.window
    offsets = np.arange(num_seqs, dtype=np.int32) % case.window
    has_initial = np.arange(num_seqs) % 3 != 2
    if is_replay:
        # An append crossing row 8, a capacity flush, and a reset.
        reads[:2] = slots[:2]
        lens = np.array(
            [7, REPLAY_WINDOW - 1, REPLAY_WINDOW] + [0] * (num_seqs - 3),
            np.int32,
        )
    else:
        lens = np.zeros((num_seqs,), np.int32)
    offsets[case.num_decode :] = 0
    seq_lens = (
        np.asarray(case.query_lens, np.int32)
        + has_initial.astype(np.int32) * 40
    )
    conv_in = (randn(rng, (num_slots, prev, dim)) * 0.25).astype(
        case.cache_dtype
    )
    state_in = (randn(rng, (num_slots, n_v, d, d)) * 0.1).astype(
        case.cache_dtype
    )
    state_wire = wrapper.split_checkpoint(state_in) if is_replay else state_in
    conv_orig = np.asarray(conv_in).copy()
    state_fp_orig = np.asarray(state_in).copy()
    state_orig = np.asarray(state_wire).copy()

    kwargs = dict(
        qkv=qkv,
        b=b,
        g=raw_g.reshape(padded_tokens, n_v * d),
        conv_state=conv_in,
        recurrent_state=state_wire,
        conv_weight=weight,
        conv_bias=bias,
        a_log=a_log,
        dt_bias=dt_bias.reshape(-1),
        query_start_loc=jnp.asarray(starts),
        state_indices=jnp.asarray(slots),
        distribution=jnp.array(
            [case.num_decode, case.num_decode, num_seqs], jnp.int32
        ),
        seq_lens=jnp.asarray(seq_lens),
        read_state_indices=jnp.asarray(reads),
        read_offsets=jnp.asarray(offsets) if case.window > 1 else None,
        n_kq=n_kq,
        n_v=n_v,
        d_k=d,
        d_v=d,
        kernel_size=case.kernel_size,
        num_spec_tokens=case.window - 1,
        compute_precision=case.compute_dtype,
        lower_bound=case.lower_bound,
        beta_is_activated=case.beta_is_activated,
        compute_chunk_size=case.chunk,
        mixed_tile_size=2 * case.chunk,
    )
    if is_replay:
        record_dim = (n_v + n_kq) * d
        rec = (randn(rng, (num_slots, REPLAY_WINDOW, record_dim)) * 0.1).astype(
            case.record_dtype
        )
        gates = uniform(rng, (num_slots, REPLAY_WINDOW, n_v * d), -0.4, 0.0)
        rec_orig, gate_orig = np.asarray(rec).copy(), np.asarray(gates).copy()
        (conv, state, rec, gates), out = wrapper.fused_conv1d_kda_replay(
            **kwargs,
            replay_state=rec,
            replay_gates=gates,
            replay_lens=jnp.asarray(lens),
            replay_window=REPLAY_WINDOW,
        )
        assert rec.shape == rec_orig.shape and rec.dtype == case.record_dtype
        assert gates.shape == gate_orig.shape and gates.dtype == F32
        materialized = np.asarray(wrapper.merge_checkpoint(state))
    else:
        (conv, state), out = wrapper.fused_conv1d_kda(**kwargs)
        materialized = np.asarray(state)
    assert out.shape == (padded_tokens, n_v * d) and out.dtype == BF16
    assert conv.shape == conv_orig.shape and conv.dtype == case.cache_dtype
    assert state.shape == state_orig.shape and state.dtype == (
        jnp.int32 if is_replay else case.cache_dtype
    )
    out = np.asarray(out).reshape(padded_tokens, n_v, d)
    conv = np.asarray(conv)
    state = np.asarray(state)
    if is_replay:
        rec, gates = np.asarray(rec), np.asarray(gates)
    np.testing.assert_array_equal(out[num_tokens:], 0)

    conv_writes, state_writes = set(), set()
    tol = 0.04 if case.compute_dtype == BF16 else 0.02
    for s, (start, end) in enumerate(zip(starts[:-1], starts[1:], strict=True)):
        read, offset, slot = reads[s], offsets[s], slots[s]
        length = end - start
        decode = s < case.num_decode
        replay_decode = is_replay and decode
        conv_history = (
            conv_orig[read + offset]
            if has_initial[s]
            else np.zeros_like(conv_orig[0])
        )
        state_base = (
            state_fp_orig[read if replay_decode else read + offset]
            if has_initial[s]
            else np.zeros_like(state_fp_orig[0])
        )
        q, k, v, conv_rows = _reference_activations(
            jnp.asarray(conv_history), qkv[start:end], weight, bias, case
        )
        raw = raw_g[start:end].astype(F32) + dt_bias
        scale = jnp.exp(a_log)[:, None]
        log_decay = (
            -scale * jax.nn.softplus(raw)
            if case.lower_bound is None
            else case.lower_bound * jax.nn.sigmoid(scale * raw)
        )
        if replay_decode:
            num_old = int(lens[s]) if has_initial[s] else 0
            initial = _fold(
                np.asarray(state_base),
                rec_orig[read, :num_old],
                gate_orig[read, :num_old],
                case,
            )
        else:
            initial = state_base

        scan_rows = q, k, v, log_decay[None], beta[None, start:end]
        initial_state = jnp.asarray(initial, F32)[None]
        ref_out, ref_state = _reference_scan(scan_rows, initial_state, length)
        _assert_heads_close(
            f"output seq {s}", ref_out[0].astype(BF16), out[start:end], 1, tol
        )
        for t in (range(length) if decode else [length - 1]):
            dest = slot + t if decode else slot
            conv_writes.add(dest)
            np.testing.assert_array_equal(
                conv[dest], np.asarray(conv_rows[t + 1 : t + 1 + prev])
            )
            if not replay_decode:
                state_writes.add(dest)
                target = (
                    ref_state
                    if t == length - 1
                    else _reference_scan(scan_rows, initial_state, t + 1)[1]
                )
                _assert_heads_close(
                    f"slot {dest}", target[0], materialized[dest], 0, tol
                )
        if replay_decode:
            flush = (
                not has_initial[s]
                or num_old + length > REPLAY_WINDOW
                or read != slot
            )
            base = 0 if flush else num_old
            rows = slice(base, base + length)
            if flush:
                state_writes.add(slot)
                _assert_heads_close(
                    f"flushed checkpoint {slot}",
                    initial,
                    materialized[slot],
                    0,
                    tol,
                )
            else:
                np.testing.assert_array_equal(
                    rec[slot, :num_old], rec_orig[read, :num_old]
                )
                np.testing.assert_array_equal(
                    gates[slot, :num_old], gate_orig[read, :num_old]
                )

            np.testing.assert_allclose(
                gates[slot, rows],
                log_decay.reshape(length, -1),
                rtol=3e-5,
                atol=3e-6,
            )
            new_k = rec[slot, rows, n_v * d :].reshape(length, n_kq, d)
            _assert_heads_close(f"record keys {slot}", k[0], new_k, 1, tol)
            folded = _fold(
                materialized[slot],
                rec[slot, : base + length],
                gates[slot, : base + length],
                case,
            )
            _assert_heads_close(
                f"replayed state {slot}", ref_state[0], folded, 0, tol
            )

    untouched_conv = sorted(set(range(num_slots)) - conv_writes)
    untouched_state = sorted(set(range(num_slots)) - state_writes)
    np.testing.assert_array_equal(
        conv[untouched_conv], conv_orig[untouched_conv]
    )
    np.testing.assert_array_equal(
        state[untouched_state], state_orig[untouched_state]
    )
    if is_replay:
        untouched_replay = sorted(
            set(range(num_slots)) - set(slots[: case.num_decode])
        )
        np.testing.assert_array_equal(
            rec[untouched_replay], rec_orig[untouched_replay]
        )
        np.testing.assert_array_equal(
            gates[untouched_replay], gate_orig[untouched_replay]
        )


@TPU_ONLY
@pytest.mark.parametrize("record_dtype", [None, BF16], ids=["fused", "replay"])
def test_tiny_model_cached_logits(record_dtype: jnp.dtype | None) -> None:
    """A random one-block language model agrees with its cached decode."""
    rng = np.random.default_rng(21)
    batch, vocab, hidden, head_dim = 2, 41, 128, 64
    n_kq, n_v, prefill, steps = 2, 4, 73, REPLAY_WINDOW + 3
    mix_dim = (2 * n_kq + n_v) * head_dim
    v_dim = n_v * head_dim
    gate_dim = n_v * head_dim
    slots = jnp.arange(1, batch + 1, dtype=jnp.int32)
    token_ids = jnp.asarray(rng.integers(vocab, size=(batch, prefill + steps)))
    embedding = randn(rng, (vocab, hidden))
    input_proj = randn(rng, (hidden, mix_dim + n_v + gate_dim)) / hidden**0.5
    lm_head = randn(rng, (v_dim, vocab)) / v_dim**0.5
    taps = jnp.array([0.125, 0.25, 0.5, 1.0], F32)
    conv_weight = jnp.broadcast_to(taps, (mix_dim, 1, taps.size))

    def new_cache():
        conv = jnp.zeros((batch + 1, taps.size - 1, mix_dim), F32)
        state = jnp.zeros((batch + 1, n_v, head_dim, head_dim), F32)
        if record_dtype is None:
            return conv, state
        layout = wrapper.replay_layout(n_kq, n_v, head_dim, head_dim)
        return (
            conv,
            wrapper.split_checkpoint(state),
            jnp.zeros(
                (batch + 1, REPLAY_WINDOW, layout.record_dim), record_dtype
            ),
            jnp.zeros((batch + 1, REPLAY_WINDOW, layout.gate_dim), F32),
        )

    def forward(tokens, cache, past, replay_lens, *, decode):
        length = tokens.shape[1]
        x = (embedding[tokens] @ input_proj).reshape(batch * length, -1)
        qkv = x[:, :mix_dim].astype(BF16)
        beta = x[:, mix_dim : mix_dim + n_v]
        gate = (x[:, mix_dim + n_v :] - 1.8).astype(BF16)
        starts = length * jnp.arange(batch + 1, dtype=jnp.int32)
        seq_lens = jnp.full((batch,), past + length, jnp.int32)
        num_decode = batch if decode else 0
        distribution = jnp.array([num_decode, num_decode, batch], jnp.int32)
        args = (qkv, beta, gate, *cache, conv_weight, None)
        metadata = (
            jnp.zeros((n_v,), F32),
            jnp.zeros((gate_dim,), F32),
            starts,
            slots,
            distribution,
            seq_lens,
            slots,
        )
        dims = dict(
            n_kq=n_kq,
            n_v=n_v,
            d_k=head_dim,
            d_v=head_dim,
            kernel_size=taps.size,
        )
        if record_dtype is None:
            cache, out = wrapper.fused_conv1d_kda(*args, *metadata, **dims)
        else:
            cache, out = wrapper.fused_conv1d_kda_replay(
                *args,
                *metadata,
                replay_lens,
                replay_window=REPLAY_WINDOW,
                **dims,
            )
            if decode:
                replay_lens = wrapper.next_replay_lens(
                    replay_lens,
                    starts,
                    seq_lens,
                    slots,
                    slots,
                    distribution,
                    jnp.ones_like(replay_lens),
                    REPLAY_WINDOW,
                )
        logits = out.astype(F32) @ lm_head
        return logits.reshape(batch, length, vocab), cache, replay_lens

    empty_lens = jnp.zeros((batch,), jnp.int32)
    full_logits, full_cache, _ = forward(
        token_ids, new_cache(), 0, empty_lens, decode=False
    )
    prefix_logits, cache, lens = forward(
        token_ids[:, :prefill], new_cache(), 0, empty_lens, decode=False
    )
    assert_close(
        "prefill logits", full_logits[:, :prefill], prefix_logits, 0.015
    )
    for pos in range(prefill, prefill + steps):
        logits, cache, lens = forward(
            token_ids[:, pos : pos + 1], cache, pos, lens, decode=True
        )
        assert_close(
            f"decode logits {pos}", full_logits[:, pos : pos + 1], logits, 0.02
        )

    np.testing.assert_array_equal(full_cache[0], cache[0])
    if record_dtype is None:
        expected, actual = full_cache[1][1:], cache[1][1:]
    else:
        expected = wrapper.merge_checkpoint(full_cache[1])[1:]
        checkpoint = np.asarray(wrapper.merge_checkpoint(cache[1]))
        records, gates, committed = (
            np.asarray(cache[2]),
            np.asarray(cache[3]),
            np.asarray(lens),
        )
        np.testing.assert_array_equal(committed, steps - REPLAY_WINDOW)
        shape = Case((prefill,), 0, n_kq=n_kq, n_v=n_v, d=head_dim)
        actual = np.stack([
            _fold(checkpoint[s], records[s, :length], gates[s, :length], shape)
            for s, length in enumerate(committed, start=1)
        ])
    _assert_heads_close("final recurrent state", expected, actual, 1, 0.02)


def _radix_inputs(tokens: int, slot_major: bool) -> dict:
    """Active slots 1..3, snapshots 4..6, null slot 0."""
    rng = np.random.default_rng(101)
    n_kq, n_v, d, kernel = 2, 4, 128, 4
    dim = (2 * n_kq + n_v) * d
    conv = randn(rng, (7, kernel - 1, dim))
    active = jnp.arange(1, 4, dtype=jnp.int32)
    return dict(
        qkv=randn(rng, (tokens, dim)).astype(BF16),
        b=randn(rng, (tokens, n_v)),
        g=randn(rng, (tokens, n_v * d)).astype(BF16),
        conv_state=conv[:, :, None] if slot_major else conv,
        recurrent_state=randn(rng, (7, n_v, d, d)) * 0.1,
        conv_weight=uniform(rng, (dim, 1, kernel), -0.5, 0.5),
        conv_bias=None,
        a_log=jnp.zeros(n_v),
        dt_bias=jnp.zeros(n_v * d),
        state_indices=active,
        read_state_indices=active,
        track_indices=jnp.array([5, 4, 6], jnp.int32),
        n_kq=n_kq,
        n_v=n_v,
        d_k=d,
        d_v=d,
        kernel_size=kernel,
    )


@TPU_ONLY
@pytest.mark.parametrize(
    ("starts", "ends", "decodes", "slot_major"),
    [
        ((0, 193, 322, 322), (128, 321, -1), 0, True),
        ((0, 1, 320, 450), (1, 129, 450), 1, False),
    ],
    ids=["unaligned-prefix", "mixed-final"],
)
def test_radix_snapshots(starts, ends, decodes, slot_major):
    """Cut one row past a DMA boundary, then resume from the saved slot.

    A separate call stopping at the cut must produce the exact snapshot.
    Only the suffix may differ numerically when the cut splits a math chunk.
    """
    inputs = _radix_inputs(starts[-1] + 6, slot_major)
    targets = inputs.pop("track_indices")
    active = inputs["state_indices"]
    initial = inputs.pop("conv_state"), inputs.pop("recurrent_state")

    def run(bounds, *, cuts=None, resume=None):
        lengths = np.diff(bounds)
        pools = initial
        num_decode = decodes
        args = inputs.copy()
        if resume is not None:
            pools, offset, source = resume
            num_decode = 0
            args["read_state_indices"] = active.at[0].set(source)
            for name in ("qkv", "b", "g"):
                args[name] = jnp.roll(args[name], -offset, axis=0)
        if cuts is not None:
            args.update(
                track_indices=targets, track_end=jnp.asarray(cuts, jnp.int32)
            )
        live = np.count_nonzero(lengths)
        return wrapper.fused_conv1d_kda(
            **args,
            conv_state=jnp.array(pools[0]),
            recurrent_state=jnp.array(pools[1]),
            query_start_loc=jnp.asarray(bounds, jnp.int32),
            distribution=jnp.array([num_decode, num_decode, live], jnp.int32),
            seq_lens=jnp.asarray(lengths + 64, jnp.int32),
        )

    full, expected = run(starts)
    disabled, plain = run(starts, cuts=(-1, -1, -1))
    for before, after in zip(
        (*full, expected), (*disabled, plain), strict=True
    ):
        np.testing.assert_array_equal(before, after)
    pools, output = run(starts, cuts=ends)
    assert_close("radix output", expected, output, 0.005)
    np.testing.assert_array_equal(full[0][active], pools[0][active])
    _assert_heads_close(
        "active state", full[1][active], pools[1][active], 1, 0.005
    )
    for seq, end in enumerate(ends):
        if end == -1:
            for original, actual in zip(initial, pools, strict=True):
                np.testing.assert_array_equal(
                    original[targets[seq]], actual[targets[seq]]
                )
            continue
        prefix, _ = run(np.minimum(starts, end))
        for stopped, actual in zip(prefix, pools, strict=True):
            np.testing.assert_array_equal(
                stopped[active[seq]], actual[targets[seq]]
            )

    offset = ends[decodes]
    tail = starts[decodes + 1] - offset
    branch, suffix = run(
        (0, tail, tail, tail), resume=(pools, offset, targets[decodes])
    )
    assert_close(
        "resumed output", expected[offset : offset + tail], suffix[:tail], 0.005
    )
    for before, after in zip(pools, branch, strict=True):
        np.testing.assert_array_equal(before[targets], after[targets])
    np.testing.assert_array_equal(branch[0][1], full[0][active[decodes]])
    assert_close("resumed state", full[1][active[decodes]], branch[1][1], 0.005)


def _radix_decode_inputs() -> dict:
    return dict(
        **_radix_inputs(3, slot_major=True),
        query_start_loc=jnp.arange(4, dtype=jnp.int32),
        seq_lens=jnp.full(3, 129, jnp.int32),
        distribution=jnp.full(3, 3, jnp.int32),
        track_end=jnp.array([1, -1, 3], jnp.int32),
        decode_tile_size=2,
    )


@TPU_ONLY
def test_radix_decode() -> None:
    """A partial decode tile must not write its padding or a disabled slot."""
    inputs = _radix_decode_inputs()
    initial = (
        np.asarray(inputs["conv_state"]).copy(),
        np.asarray(inputs["recurrent_state"]).copy(),
    )
    pools, _ = wrapper.fused_conv1d_kda(**inputs)
    for before, after in zip(initial, pools, strict=True):
        np.testing.assert_array_equal(after[5], after[1])
        np.testing.assert_array_equal(after[6], after[3])
        np.testing.assert_array_equal(after[4], before[4])
        np.testing.assert_array_equal(after[0], before[0])


@pytest.mark.parametrize(
    ("override", "error", "message"),
    [
        ({"track_indices": None}, ValueError, "supplied together"),
        ({"track_end": np.zeros(2, np.int32)}, ValueError, "one entry"),
        ({"track_indices": np.zeros(3, np.float32)}, TypeError, "int32"),
        ({"num_spec_tokens": 1}, ValueError, "verify windows"),
    ],
)
def test_radix_snapshot_contract(override, error, message):
    with pytest.raises(error, match=message):
        wrapper.fused_conv1d_kda(**(_radix_decode_inputs() | override))


def test_slot_major_conv_pool_shape_is_checked() -> None:
    rng = np.random.default_rng(0)
    dim, n_v, d = 1024, 4, 128
    with pytest.raises(ValueError, match="slot-major conv state"):
        wrapper.fused_conv1d_kda(
            randn(rng, (8, dim)).astype(jnp.bfloat16),
            randn(rng, (8, n_v)).astype(jnp.bfloat16),
            randn(rng, (8, n_v * d)).astype(jnp.bfloat16),
            jnp.zeros((9, 3, 2, dim), jnp.float32),
            jnp.zeros((9, n_v, d, d), jnp.float32),
            jnp.zeros((dim, 1, 4), jnp.float32),
            None,
            jnp.zeros((n_v,), jnp.float32),
            jnp.zeros((n_v * d,), jnp.float32),
            jnp.arange(9, dtype=jnp.int32),
            jnp.arange(1, 9, dtype=jnp.int32),
            jnp.asarray([8, 8, 8], jnp.int32),
            jnp.full((8,), 5, jnp.int32),
            jnp.arange(1, 9, dtype=jnp.int32),
            n_kq=2,
            n_v=n_v,
            d_k=d,
            d_v=d,
            kernel_size=4,
        )
