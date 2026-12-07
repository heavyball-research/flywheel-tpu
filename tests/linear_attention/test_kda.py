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

"""fused_conv1d_kda and fused_conv1d_kda_replay against a naive KDA.

The chunk tests run one prefill call and the fused_recurrent tests decode
steps, through the fused kernel and its ReplaySSM variant (see harness).
q, k, v are the input of a random short conv, whose output the reference
sees. An activated beta enters with beta_is_activated; a log decay g enters
through encode_gate, and a raw gate (use_gate_in_kernel) as the kernel's
bf16 gate. test_fused_recurrent_gate_in_kernel checks the in-kernel gate
against the same kernel on the naive gate's log decay, and
test_fused_recurrent_use_beta_sigmoid_in_kernel checks raw beta logits
against the activated beta. The grids hold only rows whose conv width
(2 * H + HV) * D is a multiple of 128, since the kernels' conv works on
whole 128-lane slabs of qkv.

The packed tests make one call of decodes, prefills or verify windows over
standard normal inputs and check o and the whole conv and state pools
against a per-sequence f64 reference.
"""

# The shape letters (B, T, H, HV, D) and A_log name tensors as the gated
# delta rule's math does.
# pylint: disable=invalid-name

import math

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from flywheel_tpu.linear_attention.kda import wrapper as kda_wrapper
from tests.linear_attention.harness import (
    DECODE,
    KDA,
    KERNEL_SIZE,
    TPU_ONLY,
    Fused,
    bf16_values,
    encode_gate,
    logit,
    param_grid,
)
from tests.linear_attention.reference import (
    assert_close,
    logsigmoid,
    naive_kda_gate,
    naive_kda_lowerbound_gate,
    naive_recurrent_kda,
    normalize,
    rand,
    randn,
    uniform,
)

pytestmark = TPU_ONLY

SAFE_GATE_LOWER_BOUND = -5.0
# Note (david): beta = 2 * sigmoid(x) spans (0, 2), the range in which
# I - beta k k^T can take negative eigenvalues.
NEG_EIGVAL_BETA_SCALE = 2.0
VERIFY_WINDOW = 8
# Note (david): tokens a resumed sequence of the packed tests has seen before
# the call.
CONTEXT_LEN = 64
# Note (david): the resumed states of test_mixed_batch_neg_eigval are
# N(0, 0.01).
RESUMED_STATE_SCALE = 0.1
# Note (david): elementwise bounds of the packed tests, for o and conv rows,
# and for recurrent states, which accumulate the delta rule without the
# output's L2 norm and scale.
ACTIVATION_TOLERANCE = dict(rtol=2e-2, atol=5e-3)
STATE_TOLERANCE = dict(rtol=2e-2, atol=1e-2)
GATES = [
    pytest.param(None, id="softplus"),
    pytest.param(SAFE_GATE_LOWER_BOUND, id="bounded"),
]


def reference(
    fused: Fused, g: jax.Array, beta: jax.Array, initial_state: jax.Array
) -> tuple[jax.Array, jax.Array]:
    """The naive KDA on the conv's activated q, k, v, sequence by sequence
    when packed. o is rounded to the kernel's bf16 output dtype."""
    inputs = (normalize(fused.q), normalize(fused.k), fused.v, g, beta)
    if not fused.varlen:
        out, state = naive_recurrent_kda(
            *inputs, initial_state=initial_state, output_final_state=True
        )
        return bf16_values(out), state
    outs, states = [], []
    for seq, (bos, eos) in enumerate(
        zip(fused.cu_seqlens[:-1], fused.cu_seqlens[1:])
    ):
        out, state = naive_recurrent_kda(
            *(x[:, bos:eos] for x in inputs),
            initial_state=initial_state[seq : seq + 1],
            output_final_state=True,
        )
        outs.append(out)
        states.append(state)
    return bf16_values(jnp.concatenate(outs, axis=1)), jnp.concatenate(states)


def gate_inputs(
    g: jax.Array,
    use_gate_in_kernel: bool,
    lower_bound: float | None = None,
    A_log: jax.Array | None = None,
    dt_bias: jax.Array | None = None,
) -> tuple[jax.Array, jax.Array, dict]:
    """The kernel's bf16 raw gate and gate kwargs for g, and the log decay
    the reference sees.

    With use_gate_in_kernel g is the raw gate, which the reference activates
    with naive_kda_gate, or naive_kda_lowerbound_gate under lower_bound;
    otherwise g is the log decay itself.
    """
    if not use_gate_in_kernel:
        raw_g, g_ref = encode_gate(KDA, g, lower_bound)
        return raw_g, g_ref, dict(lower_bound=lower_bound)
    raw_g = g.astype(jnp.bfloat16)
    if lower_bound is None:
        g_ref = naive_kda_gate(raw_g, A_log, dt_bias)
    else:
        g_ref = naive_kda_lowerbound_gate(raw_g, A_log, dt_bias, lower_bound)
    return (
        raw_g,
        g_ref,
        dict(A_log=A_log, dt_bias=dt_bias, lower_bound=lower_bound),
    )


def test_chunk_invalid_chunk_size() -> None:
    rng = np.random.default_rng(42)
    B, T, H, D = 1, 64, 1, 64
    q = randn(rng, (B, T, H, D))
    k = randn(rng, (B, T, H, D))
    v = randn(rng, (B, T, H, D))
    g = randn(rng, (B, T, H, D))
    beta = randn(rng, (B, T, H))
    fused = Fused(KDA, rng, q, k, v)

    with pytest.raises(
        ValueError, match="compute_chunk_size must be a positive multiple of 16"
    ):
        fused.chunk(g.astype(jnp.bfloat16), beta, chunk_size=24)


@DECODE
@pytest.mark.parametrize(
    ("B", "T", "H", "HV", "D", "gate_logit_normalizer"),
    param_grid(
        "B{}-T{}-H{}-HV{}-D{}-gate_logit_normalizer{}",
        [
            (4, 1024, 4, 4, 128, 1),
            (2, 1024, 2, 8, 128, 1),
        ],
    ),
)
def test_fused_recurrent(
    B: int,
    T: int,
    H: int,
    HV: int,
    D: int,
    gate_logit_normalizer: float,
    record_dtype: jnp.dtype | None,
) -> None:
    rng = np.random.default_rng(42)
    q = rand(rng, (B, T, H, D))
    k = rand(rng, (B, T, H, D))
    v = rand(rng, (B, T, HV, D))
    g = logsigmoid(randn(rng, (B, T, HV, D))) / gate_logit_normalizer
    beta = jax.nn.sigmoid(randn(rng, (B, T, HV)))
    h0 = randn(rng, (B, HV, D, D))
    fused = Fused(KDA, rng, q, k, v, initial_state=h0)
    raw_g, g = encode_gate(KDA, g)

    ref, ref_ht = reference(fused, g, beta, h0)
    tri, tri_ht = fused.recurrent(
        raw_g, beta, record_dtype, beta_is_activated=True
    )
    assert_close("o", ref, tri, 0.005)
    assert_close("ht", ref_ht, tri_ht, 0.005)


@DECODE
@pytest.mark.parametrize(
    ("B", "T", "H", "D"),
    param_grid(
        "B{}-T{}-H{}-D{}",
        [
            (2, 256, 4, 64),
        ],
    ),
)
def test_fused_recurrent_use_beta_sigmoid_in_kernel(
    B: int, T: int, H: int, D: int, record_dtype: jnp.dtype | None
) -> None:
    """Raw beta logits with the in-kernel sigmoid match the activated beta."""
    rng = np.random.default_rng(42)
    q = rand(rng, (B, T, H, D))
    k = rand(rng, (B, T, H, D))
    v = rand(rng, (B, T, H, D))
    g = logsigmoid(randn(rng, (B, T, H, D)))
    beta_post = jax.nn.sigmoid(randn(rng, (B, T, H)))
    beta_raw = logit(jnp.clip(beta_post, 1e-4, 1 - 1e-4))
    h0 = randn(rng, (B, H, D, D))
    fused = Fused(KDA, rng, q, k, v, initial_state=h0)
    raw_g, _ = encode_gate(KDA, g)

    ref, ref_ht = fused.recurrent(
        raw_g, beta_post, record_dtype, beta_is_activated=True
    )
    tri, tri_ht = fused.recurrent(raw_g, beta_raw, record_dtype)
    assert_close("o", ref, tri, 0.005)
    assert_close("ht", ref_ht, tri_ht, 0.005)


@DECODE
@pytest.mark.parametrize(
    ("B", "T", "H", "HV", "D", "has_a_log", "has_dt_bias", "safe_gate"),
    param_grid(
        "B{}-T{}-H{}-HV{}-D{}-has_a_log{}-has_dt_bias{}-safe_gate{}",
        [
            (2, 256, 2, 2, 64, True, True, False),
            (2, 512, 2, 4, 64, True, True, True),
            (3, 1000, 2, 8, 128, True, False, False),
            (4, 1024, 4, 4, 128, True, True, True),
            (2, 256, 2, 4, 64, False, True, True),
        ],
    ),
)
def test_fused_recurrent_gate_in_kernel(
    B: int,
    T: int,
    H: int,
    HV: int,
    D: int,
    has_a_log: bool,
    has_dt_bias: bool,
    safe_gate: bool,
    record_dtype: jnp.dtype | None,
) -> None:
    """The in-kernel gate matches the manual gate path."""
    rng = np.random.default_rng(42)
    q = rand(rng, (B, T, H, D))
    k = rand(rng, (B, T, H, D))
    v = rand(rng, (B, T, HV, D))
    beta = jax.nn.sigmoid(rand(rng, (B, T, HV)))
    g_raw = randn(rng, (B, T, HV, D))
    A_log = jnp.log(uniform(rng, (HV,), 1, 16)) if has_a_log else None
    dt_bias = randn(rng, (HV * D,)) if has_dt_bias else None
    h0 = randn(rng, (B, HV, D, D))
    fused = Fused(KDA, rng, q, k, v, initial_state=h0)

    lower_bound = -5.0 if safe_gate else None
    raw_g, g_ref, gate_kwargs = gate_inputs(
        g_raw, True, lower_bound, A_log, dt_bias
    )
    raw_g_ref, _ = encode_gate(KDA, g_ref)
    ref, ref_ht = fused.recurrent(
        raw_g_ref, beta, record_dtype, beta_is_activated=True
    )
    tri, tri_ht = fused.recurrent(
        raw_g, beta, record_dtype, beta_is_activated=True, **gate_kwargs
    )
    assert_close("o", ref, tri, 0.005)
    assert_close("ht", ref_ht, tri_ht, 0.005)


@DECODE
@pytest.mark.parametrize(
    ("B", "H", "D", "gate_logit_normalizer", "use_gate_in_kernel", "safe_gate"),
    param_grid(
        "B{}-H{}-D{}-norm{}-gate{}-safe_gate{}",
        [
            (16, 16, 128, 1.0, False, False),
            (32, 8, 64, 1.0, False, False),
            (7, 32, 128, 0.5, False, False),
            (16, 16, 128, 1.0, True, False),
            (32, 8, 64, 1.0, True, False),
            (7, 32, 128, 0.5, True, True),
        ],
    ),
)
def test_fused_recurrent_vllm_decode(
    B: int,
    H: int,
    D: int,
    gate_logit_normalizer: float,
    use_gate_in_kernel: bool,
    safe_gate: bool,
    record_dtype: jnp.dtype | None,
) -> None:
    """vLLM-style decoding with continuous batching and paged state
    storage."""
    rng = np.random.default_rng(42)
    max_cache_slots = B * 3
    # Note (david): slot 0 is the kernels' null block, so the pool keeps it
    # in front of the max_cache_slots slots.
    state_indices = 1 + rng.permutation(max_cache_slots)[:B]
    h0 = randn(rng, (B, H, D, D))

    # fill unaccessed slots with a huge value to detect out-of-bounds access.
    HUGE_VALUE = 1e30
    dim = 3 * H * D
    state_pool = np.full((1 + max_cache_slots, H, D, D), HUGE_VALUE, np.float32)
    conv_pool = np.full((1 + max_cache_slots, 3, dim), HUGE_VALUE, np.float32)

    T = 1
    total_tokens = B * T
    q = rand(rng, (1, total_tokens, H, D))
    k = rand(rng, (1, total_tokens, H, D))
    v = rand(rng, (1, total_tokens, H, D))
    g = randn(rng, (1, total_tokens, H, D))
    if use_gate_in_kernel:
        A_log = jnp.log(uniform(rng, (H,), 1, 16))
        dt_bias = randn(rng, (H * D,))
        lower_bound = -5.0 if safe_gate else None
    else:
        g = logsigmoid(g) / gate_logit_normalizer
        A_log = None
        dt_bias = None
        lower_bound = None
    beta = jax.nn.sigmoid(randn(rng, (1, total_tokens, H)))

    cu_seqlens = list(range(0, total_tokens + 1, T))
    fused = Fused(
        KDA,
        rng,
        q,
        k,
        v,
        cu_seqlens=cu_seqlens,
        initial_state=h0,
        state_indices=state_indices,
        state_pool=state_pool,
        conv_pool=conv_pool,
    )
    raw_g, g_ref, gate_kwargs = gate_inputs(
        g, use_gate_in_kernel, lower_bound, A_log, dt_bias
    )
    ref_out, ref_ht = reference(fused, g_ref, beta, h0)
    tri_out, tri_ht = fused.recurrent(
        raw_g, beta, record_dtype, beta_is_activated=True, **gate_kwargs
    )

    assert_close("o", ref_out, tri_out, 0.005)
    assert_close("ht", ref_ht, tri_ht, 0.005)

    mask = np.ones(1 + max_cache_slots, dtype=bool)
    mask[state_indices] = False
    mask[0] = False
    assert_close(
        "Untouched ht",
        fused.state_pool[mask],
        fused.final_state_pool[mask],
        0.0,
    )
    assert_close(
        "Untouched conv",
        fused.conv_pool[mask],
        fused.final_conv_pool[mask],
        0.0,
    )


# OLMo 3.5 at TP2: ReplaySSM decode of four 256-wide-key, 512-wide-value
# heads with beta in (0, 2). test_mixed_batch_neg_eigval runs the fused
# kernel at these widths.
@pytest.mark.parametrize(
    "record_dtype",
    [jnp.float32, jnp.bfloat16],
    ids=["replay_f32", "replay_bf16"],
)
@pytest.mark.parametrize(
    ("B", "T", "H", "K", "V", "safe_gate"),
    param_grid("B{}-T{}-H{}-K{}-V{}-safe_gate{}", [(2, 24, 4, 256, 512, True)]),
)
def test_fused_recurrent_neg_eigval(
    B: int,
    T: int,
    H: int,
    K: int,
    V: int,
    safe_gate: bool,
    record_dtype: jnp.dtype,
) -> None:
    """The in-kernel sigmoid has no scale, so beta enters activated."""
    rng = np.random.default_rng(42)
    q = rand(rng, (B, T, H, K))
    k = rand(rng, (B, T, H, K))
    v = rand(rng, (B, T, H, V))
    g = randn(rng, (B, T, H, K))
    A_log = jnp.log(uniform(rng, (H,), 1, 16))
    dt_bias = randn(rng, (H * K,))
    beta = NEG_EIGVAL_BETA_SCALE * jax.nn.sigmoid(randn(rng, (B, T, H)))
    h0 = randn(rng, (B, H, K, V))
    fused = Fused(KDA, rng, q, k, v, initial_state=h0)
    lower_bound = SAFE_GATE_LOWER_BOUND if safe_gate else None
    raw_g, g_ref, gate_kwargs = gate_inputs(
        g, True, lower_bound, A_log, dt_bias
    )

    ref, ref_ht = reference(fused, g_ref, beta, h0)
    tri, tri_ht = fused.recurrent(
        raw_g, beta, record_dtype, beta_is_activated=True, **gate_kwargs
    )
    assert_close("o", ref, tri, 0.005)
    assert_close("ht", ref_ht, tri_ht, 0.005)


def packed_inputs(
    draws: dict,
    query_lens: tuple[int, ...],
    distribution: tuple[int, int, int],
    state_indices: np.ndarray,
    has_context: bool,
    lower_bound: float | None,
    beta_scale: float | None = None,
    read_offsets: tuple[int, ...] | None = None,
) -> dict:
    """fused_conv1d_kda arguments of one packed call from draws: qkv, b, the
    raw gate a, conv_state, recurrent_state, conv_weight, conv_bias, a_log
    and dt_bias [H, K].

    qkv and a enter as bf16, the conv operands as their bf16 values: the
    precision the kernel reads them in. With beta_scale b holds the
    activated beta beta_scale * sigmoid(b). With has_context every sequence
    continues CONTEXT_LEN earlier tokens.
    """
    H, K = draws["dt_bias"].shape
    b = draws["b"]
    if beta_scale is not None:
        b = beta_scale * jax.nn.sigmoid(b.astype(jnp.float32))
    conv_bias = draws["conv_bias"]
    return dict(
        qkv=draws["qkv"].astype(jnp.bfloat16),
        b=b,
        g=draws["a"].astype(jnp.bfloat16),
        conv_state=np.asarray(bf16_values(draws["conv_state"])),
        recurrent_state=np.asarray(draws["recurrent_state"], np.float32),
        conv_weight=bf16_values(draws["conv_weight"]),
        conv_bias=None if conv_bias is None else bf16_values(conv_bias),
        a_log=draws["a_log"],
        dt_bias=draws["dt_bias"].reshape(-1),
        query_start_loc=np.cumsum((0,) + query_lens, dtype=np.int32),
        state_indices=state_indices,
        distribution=np.asarray(distribution, np.int32),
        seq_lens=np.asarray(query_lens, np.int32) + CONTEXT_LEN * has_context,
        read_state_indices=state_indices,
        read_offsets=(
            None if read_offsets is None else np.asarray(read_offsets, np.int32)
        ),
        n_kq=H,
        n_v=H,
        d_k=K,
        d_v=draws["recurrent_state"].shape[-1],
        kernel_size=KERNEL_SIZE,
        lower_bound=lower_bound,
        beta_is_activated=beta_scale is not None,
    )


def conv_reference(
    window: np.ndarray, inputs: dict
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """q and k L2-normalized, and v, of silu(conv1d) in f32 over a window of
    conv history rows and qkv rows; [T, H, D] each, in f64."""
    H, K, V = inputs["n_v"], inputs["d_k"], inputs["d_v"]
    num_rows = window.shape[0] - (KERNEL_SIZE - 1)
    weight = np.asarray(inputs["conv_weight"])[:, 0]
    conv = sum(
        window[tap : tap + num_rows] * weight[:, tap]
        for tap in range(KERNEL_SIZE)
    )
    if inputs["conv_bias"] is not None:
        conv = conv + np.asarray(inputs["conv_bias"])
    acts = jax.nn.silu(jnp.asarray(conv, jnp.float32))
    q = normalize(acts[:, : H * K].reshape(num_rows, H, K))
    k = normalize(acts[:, H * K : 2 * H * K].reshape(num_rows, H, K))
    v = acts[:, 2 * H * K :].reshape(num_rows, H, V)
    return tuple(np.asarray(x, np.float64) for x in (q, k, v))


def recurrence_steps(
    q: np.ndarray,
    k: np.ndarray,
    v: np.ndarray,
    g: np.ndarray,
    beta: np.ndarray,
    state: np.ndarray,
):
    """KDA token by token in f64 from state [H, K, V]: yields o_t [H, V] and
    the state after token t."""
    scale = q.shape[-1] ** -0.5
    for q_t, k_t, v_t, g_t, beta_t in zip(q, k, v, g, beta):
        state = state * np.exp(g_t)[:, :, None]
        delta = beta_t[:, None] * (v_t - np.einsum("hk,hkv->hv", k_t, state))
        state = state + k_t[:, :, None] * delta[:, None, :]
        yield scale * np.einsum("hk,hkv->hv", q_t, state), state


def packed_reference(
    inputs: dict,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The conv pool, the state pool and o [num_tokens, H * V] of one packed
    call, sequence by sequence.

    Sequence s reads read_state_indices[s] + read_offsets[s] and, with read
    offsets, leaves its conv rows and state after token t in
    state_indices[s] + t; without, after its last token in state_indices[s].
    A sequence with no earlier tokens starts from zero.
    """
    H, K, V = inputs["n_v"], inputs["d_k"], inputs["d_v"]
    num_tokens = inputs["qkv"].shape[0]
    qkv = np.asarray(inputs["qkv"].astype(jnp.float32))
    b = np.asarray(inputs["b"].astype(jnp.float32), np.float64)
    beta = b if inputs["beta_is_activated"] else 1.0 / (1.0 + np.exp(-b))
    _, g, _ = gate_inputs(
        inputs["g"].reshape(num_tokens, H, K),
        True,
        inputs["lower_bound"],
        inputs["a_log"],
        inputs["dt_bias"],
    )
    g = np.asarray(g, np.float64)
    read_offsets = inputs["read_offsets"]
    conv_pool = np.array(inputs["conv_state"])
    state_pool = np.array(inputs["recurrent_state"], np.float64)
    out = np.zeros((num_tokens, H * V))
    bounds = inputs["query_start_loc"]
    for seq in range(int(inputs["distribution"][2])):
        start, end = int(bounds[seq]), int(bounds[seq + 1])
        slot = int(inputs["state_indices"][seq])
        read_slot = int(inputs["read_state_indices"][seq])
        if read_offsets is not None:
            read_slot += int(read_offsets[seq])
        history = inputs["conv_state"][read_slot]
        state = inputs["recurrent_state"][read_slot].astype(np.float64)
        if inputs["seq_lens"][seq] == end - start:
            history, state = np.zeros_like(history), np.zeros_like(state)
        window = np.concatenate([history, qkv[start:end]])
        steps = recurrence_steps(
            *conv_reference(window, inputs),
            g[start:end],
            beta[start:end],
            state,
        )
        for t, (o_t, state) in enumerate(steps):
            out[start + t] = o_t.reshape(-1)
            if read_offsets is not None:
                conv_pool[slot + t] = window[t + 1 : t + KERNEL_SIZE]
                state_pool[slot + t] = state
        if read_offsets is None:
            conv_pool[slot] = window[1 - KERNEL_SIZE :]
            state_pool[slot] = state
    return conv_pool, state_pool, out


def assert_packed_call(inputs: dict, **kernel_kwargs) -> None:
    """fused_conv1d_kda on inputs matches packed_reference: o, then the whole
    conv and state pools."""
    conv_ref, state_ref, out_ref = packed_reference(inputs)
    (conv_pool, state_pool), out = KDA.fused(**inputs, **kernel_kwargs)
    out = np.asarray(out.astype(jnp.float32))
    np.testing.assert_allclose(out, out_ref, **ACTIVATION_TOLERANCE)
    np.testing.assert_allclose(conv_pool, conv_ref, **ACTIVATION_TOLERANCE)
    np.testing.assert_allclose(state_pool, state_ref, **STATE_TOLERANCE)


# OLMo 3.5's 256-wide keys and 512-wide values with beta in (0, 2), decodes
# and prefills in one call: at TP8 one head per chip from zero pools, at TP2
# four heads per chip resuming from their slots.
@pytest.mark.parametrize("lower_bound", GATES)
@pytest.mark.parametrize(
    ("H", "query_lens", "distribution", "has_context"),
    [
        pytest.param(1, (1, 128, 71), (1, 3, 3), False, id="H1-decode1"),
        pytest.param(4, (1, 1, 128), (2, 3, 3), True, id="H4-decode2-resume"),
    ],
)
def test_mixed_batch_neg_eigval(
    H: int,
    query_lens: tuple[int, ...],
    distribution: tuple[int, int, int],
    has_context: bool,
    lower_bound: float | None,
) -> None:
    K, V = 256, 512
    num_tokens = sum(query_lens)
    num_slots = len(query_lens) + 1
    dim = 2 * H * K + H * V
    keys = iter(jax.random.split(jax.random.key(0), 10))
    draws = dict(
        qkv=jax.random.normal(next(keys), (num_tokens, dim)),
        b=jax.random.normal(next(keys), (num_tokens, H)),
        a=jax.random.normal(next(keys), (num_tokens, H * K)),
    )
    if has_context:
        draws["conv_state"] = jax.random.normal(
            next(keys), (num_slots, KERNEL_SIZE - 1, dim)
        )
        draws["recurrent_state"] = RESUMED_STATE_SCALE * jax.random.normal(
            next(keys), (num_slots, H, K, V)
        )
    else:
        draws["conv_state"] = jnp.zeros((num_slots, KERNEL_SIZE - 1, dim))
        draws["recurrent_state"] = jnp.zeros((num_slots, H, K, V))
    draws.update(
        conv_weight=jax.random.normal(next(keys), (dim, 1, KERNEL_SIZE)),
        conv_bias=jax.random.normal(next(keys), (dim,)),
        a_log=jax.random.normal(next(keys), (H,)),
        dt_bias=jax.random.normal(next(keys), (H, K)),
    )
    assert_packed_call(
        packed_inputs(
            draws,
            query_lens,
            distribution,
            np.arange(1, num_slots, dtype=np.int32),
            has_context,
            lower_bound,
            beta_scale=NEG_EIGVAL_BETA_SCALE,
        )
    )


# Kimi K3's verify windows of up to 8 tokens, ragged and read from non-zero
# checkpoints: at TP32, three heads per chip and enough sequences for several
# decode tiles; at TP8, twelve heads, the largest f32 window of states.
@pytest.mark.parametrize(
    ("H", "query_lens", "read_offsets"),
    [
        pytest.param(
            3, (1, 6, 3, 8, 5, 2, 7, 4) * 4, (0, 2, 4, 6) * 8, id="H3-seqs32"
        ),
        pytest.param(
            12, (1, 6, 3, 8, 5, 2, 7, 4), (0, 2, 4, 6) * 2, id="H12-seqs8"
        ),
    ],
)
def test_fused_recurrent_verify_window(
    H: int, query_lens: tuple[int, ...], read_offsets: tuple[int, ...]
) -> None:
    """One call verifies every window from slot + read offset. Token t of a
    sequence writes its conv rows and state to slot + t; every other slot
    stays untouched."""
    D = 128
    num_seqs = len(query_lens)
    num_tokens = sum(query_lens)
    num_slots = 1 + num_seqs * VERIFY_WINDOW
    dim = 3 * H * D
    keys = iter(jax.random.split(jax.random.key(11), 8))
    draws = dict(
        qkv=jax.random.normal(next(keys), (num_tokens, dim), jnp.bfloat16),
        b=jax.random.normal(next(keys), (num_tokens, H), jnp.bfloat16),
        a=jax.random.normal(next(keys), (num_tokens, H * D), jnp.bfloat16),
        conv_state=jax.random.normal(
            next(keys), (num_slots, KERNEL_SIZE - 1, dim)
        ),
        recurrent_state=jax.random.normal(next(keys), (num_slots, H, D, D)),
        conv_weight=jax.random.normal(
            next(keys), (dim, 1, KERNEL_SIZE), jnp.bfloat16
        ),
        conv_bias=None,
        a_log=jax.random.normal(next(keys), (H,)),
        dt_bias=jax.random.normal(next(keys), (H, D)),
    )
    inputs = packed_inputs(
        draws,
        query_lens,
        (num_seqs, num_seqs, num_seqs),
        (1 + VERIFY_WINDOW * np.arange(num_seqs)).astype(np.int32),
        True,
        SAFE_GATE_LOWER_BOUND,
        read_offsets=read_offsets,
    )
    assert_packed_call(inputs, num_spec_tokens=VERIFY_WINDOW - 1)


# A prefill of two 128-row chunks, each mixed tile one chunk: Kimi K3 at TP32
# (three heads per chip) and Kimi-Linear at TP8 (four). A chunk of 128
# doubles the range of the in-chunk decay sums.
@pytest.mark.parametrize("lower_bound", GATES)
@pytest.mark.parametrize("H", [3, 4])
def test_chunk_size128_small_heads(H: int, lower_bound: float | None) -> None:
    D = chunk_size = 128
    num_tokens = 2 * chunk_size
    num_slots = 2
    dim = 3 * H * D
    # Note (david): one seed per row.
    seed = 10 * H + (lower_bound is not None)
    keys = iter(jax.random.split(jax.random.key(seed), 8))
    draws = dict(
        conv_state=jax.random.normal(
            next(keys), (num_slots, KERNEL_SIZE - 1, dim)
        ),
        recurrent_state=jax.random.normal(next(keys), (num_slots, H, D, D)),
        qkv=jax.random.normal(next(keys), (num_tokens, dim), jnp.bfloat16),
        b=jax.random.normal(next(keys), (num_tokens, H), jnp.bfloat16),
        a=jax.random.normal(next(keys), (num_tokens, H * D), jnp.bfloat16),
        conv_weight=jax.random.normal(
            next(keys), (dim, 1, KERNEL_SIZE), jnp.bfloat16
        ),
        conv_bias=None,
        a_log=jax.random.normal(next(keys), (H,)),
        dt_bias=jax.random.normal(next(keys), (H, D)),
    )
    inputs = packed_inputs(
        draws,
        (num_tokens,),
        (0, 1, 1),
        np.array([1], np.int32),
        True,
        lower_bound,
    )
    assert_packed_call(inputs, compute_chunk_size=chunk_size)


@pytest.mark.parametrize(
    (
        "B",
        "T",
        "H",
        "HV",
        "D",
        "gate_logit_normalizer",
        "mask_p",
        "use_gate_in_kernel",
        "safe_gate",
        "chunk_size",
    ),
    param_grid(
        "B{}-T{}-H{}-HV{}-D{}-gate_logit_normalizer{}-mask_p{}"
        "-use_gate{}-safe_gate{}-chunk_size{}",
        [
            (4, 1024, 4, 4, 128, 1, 0, False, True, 64),
            (2, 1500, 4, 4, 128, 10, 0, True, False, 64),
            (4, 2048, 8, 8, 64, 1, 0, True, True, 64),
            (2, 1024, 2, 4, 64, 1, 0, False, False, 64),
            (2, 1024, 2, 8, 64, 1, 0, True, False, 64),
            (2, 1024, 4, 8, 128, 1, 0, True, False, 64),
            (2, 160, 2, 4, 64, 1, 0, True, True, 32),
            (2, 1024, 2, 4, 64, 1, 0, True, True, 64),
            (2, 1024, 2, 8, 128, 1, 0, True, False, 64),
            # 32 value heads at head_dim 128 must fit v7x's VMEM.
            (2, 1024, 32, 32, 128, 1, 0, True, False, 64),
        ],
    ),
)
def test_chunk(
    B: int,
    T: int,
    H: int,
    HV: int,
    D: int,
    gate_logit_normalizer: float,
    mask_p: float,
    use_gate_in_kernel: bool,
    safe_gate: bool,
    chunk_size: int,
) -> None:
    rng = np.random.default_rng(42)
    q = rand(rng, (B, T, H, D))
    k = rand(rng, (B, T, H, D))
    v = rand(rng, (B, T, HV, D))
    g = randn(rng, (B, T, HV, D))
    if use_gate_in_kernel:
        A_log = randn(rng, (HV,))
        dt_bias = randn(rng, (HV * D,))
    else:
        A_log = dt_bias = None
        g = logsigmoid(g) / gate_logit_normalizer
        g = g * (rand(rng, g.shape) > mask_p)
    if safe_gate:
        lower_bound = -5.0
        if not use_gate_in_kernel:
            g = jnp.clip(g, -5, 0)
    else:
        lower_bound = None

    beta = jax.nn.sigmoid(randn(rng, (B, T, HV)))
    h0 = randn(rng, (B, HV, D, D))
    fused = Fused(KDA, rng, q, k, v, initial_state=h0)
    raw_g, g_ref, gate_kwargs = gate_inputs(
        g, use_gate_in_kernel, lower_bound, A_log, dt_bias
    )

    ref, ref_ht = reference(fused, g_ref, beta, h0)
    tri, tri_ht = fused.chunk(
        raw_g,
        beta,
        chunk_size=chunk_size,
        beta_is_activated=True,
        **gate_kwargs,
    )
    assert_close("o", ref, tri, 0.005)
    assert_close("ht", ref_ht, tri_ht, 0.005)


@pytest.mark.parametrize(
    ("T", "P", "H", "D", "chunk_size", "use_gate_in_kernel"),
    param_grid(
        "T{}-P{}-H{}-D{}-chunk_size{}-use_gate{}",
        [
            (*test, use_gate_in_kernel)
            for use_gate_in_kernel in [False, True]
            for test in [
                (16, 6, 2, 64, 64),
                (32, 6, 2, 64, 32),
                (22, 21, 4, 128, 64),
                (40, 33, 2, 64, 32),
                (70, 65, 2, 64, 64),
            ]
        ],
    ),
)
def test_chunk_causality(
    T: int, P: int, H: int, D: int, chunk_size: int, use_gate_in_kernel: bool
) -> None:
    """Future gates must leave prefix outputs unchanged."""
    rng = np.random.default_rng(42)
    shape = (1, T, H, D)
    q = normalize(randn(rng, shape))
    k = normalize(randn(rng, shape))
    v = 0.5 * randn(rng, shape)
    beta = jnp.ones(shape[:-1])
    g = bf16_values(-0.7 * (0.75 + 0.25 * rand(rng, shape)))
    A_log = jnp.log(uniform(rng, (H,), 1.0, 16.0))
    dt_bias = 0.1 * rand(rng, (H * D,)) - 0.05
    fused = Fused(KDA, rng, q, k, v)

    if use_gate_in_kernel:
        gate_logit = math.log(0.99 / 0.01)
        g_edited = g.at[:, P:].set(
            bf16_values(
                gate_logit / jnp.exp(A_log).reshape(1, 1, H, 1)
                - dt_bias.reshape(1, 1, H, D)
            )
        )
    else:
        g_edited = g.at[:, P:].set(-4.95)
    assert not np.array_equal(g[:, P:], g_edited[:, P:])

    outputs = []
    for g_i in (g, g_edited):
        raw_g, _, gate_kwargs = gate_inputs(
            g_i, use_gate_in_kernel, -5.0, A_log, dt_bias
        )
        o, _ = fused.chunk(
            raw_g,
            beta,
            chunk_size=chunk_size,
            beta_is_activated=True,
            **gate_kwargs,
        )
        outputs.append(np.asarray(o[:, :P]))

    ref, tri = outputs  # pylint: disable=unbalanced-tuple-unpacking
    assert np.isfinite(ref).all() and np.isfinite(tri).all()
    assert np.array_equal(ref, tri), "future gates changed prefix outputs"


@pytest.mark.parametrize(
    ("lower_bound", "use_gate_in_kernel", "cu_seqlens", "gate_pattern"),
    [
        pytest.param(
            lower_bound,
            use_gate_in_kernel,
            cu_seqlens,
            gate_pattern,
            id=(
                f"lower_bound{lower_bound}-use_gate{use_gate_in_kernel}"
                f"-cu_seqlens{cu_seqlens}-{gate_pattern}"
            ),
        )
        for cu_seqlens in [None, [0, 1, 17, 38]]
        for use_gate_in_kernel in [False, True]
        for lower_bound in [-5.0, -2.0, -0.01]
        for gate_pattern in (
            ["random", "lower_bound", "zero", "mixed"]
            if not use_gate_in_kernel and lower_bound == -5.0
            else ["random"]
        )
    ],
)
def test_chunk_lower_bound(
    lower_bound: float,
    use_gate_in_kernel: bool,
    cu_seqlens: list[int] | None,
    gate_pattern: str,
) -> None:
    rng = np.random.default_rng(42)
    B, T, H, D = 1, 38, 2, 64
    shape = (B, T, H, D)
    q = normalize(randn(rng, shape))
    k = normalize(randn(rng, shape))
    v = randn(rng, shape)
    g = bf16_values(10 * randn(rng, shape))
    if not use_gate_in_kernel:
        g = lower_bound * jax.nn.sigmoid(g)
        if gate_pattern == "lower_bound":
            g = jnp.full_like(g, lower_bound)
        elif gate_pattern == "zero":
            g = jnp.zeros_like(g)
        elif gate_pattern == "mixed":
            g = g.at[..., ::2].set(lower_bound).at[..., 1::2].set(0.0)
    beta = jax.nn.sigmoid(randn(rng, (B, T, H)))
    A_log = jnp.zeros((H,))
    dt_bias = 0.1 * randn(rng, (H * D,))
    N = len(cu_seqlens) - 1 if cu_seqlens is not None else B
    h0 = randn(rng, (N, H, D, D))
    fused = Fused(KDA, rng, q, k, v, cu_seqlens=cu_seqlens, initial_state=h0)
    raw_g, g_ref, gate_kwargs = gate_inputs(
        g, use_gate_in_kernel, lower_bound, A_log, dt_bias
    )

    ref, ref_ht = reference(fused, g_ref, beta, h0)
    tri, tri_ht = fused.chunk(
        raw_g, beta, beta_is_activated=True, **gate_kwargs
    )
    for name, ref_value, tri_value in (("o", ref, tri), ("ht", ref_ht, tri_ht)):
        assert np.isfinite(np.asarray(tri_value)).all(), name
        assert_close(name, ref_value, tri_value, 0.005)


def varlen_inputs(
    rng: np.random.Generator,
    H: int,
    D: int,
    mask_p: float,
    cu_seqlens: list[int],
    use_gate_in_kernel: bool,
    safe_gate: bool,
) -> tuple[Fused, jax.Array, jax.Array, jax.Array, dict, jax.Array]:
    """The varlen chunk inputs: the Fused run, the raw gate, the reference's
    log decay, beta, the gate kwargs and h0."""
    T = cu_seqlens[-1]
    N = len(cu_seqlens) - 1

    q = randn(rng, (1, T, H, D))
    k = normalize(randn(rng, (1, T, H, D)))
    v = randn(rng, (1, T, H, D))
    g = randn(rng, (1, T, H, D))
    if use_gate_in_kernel:
        A_log = jnp.log(uniform(rng, (1, 1, H, 1), 1, 16))
        dt_bias = randn(rng, (H * D,))
    else:
        A_log = dt_bias = None
        g = logsigmoid(g)
        g = g * (rand(rng, g.shape) > mask_p)
    mask = rand(rng, g.shape) > mask_p
    g = jnp.where(mask, g, -1000.0)
    lower_bound = None
    if safe_gate:
        assert use_gate_in_kernel is False
        g = jnp.clip(g, -5, 0)
        lower_bound = -5.0

    beta = jax.nn.sigmoid(rand(rng, (1, T, H)))
    h0 = randn(rng, (N, H, D, D))
    fused = Fused(KDA, rng, q, k, v, cu_seqlens=cu_seqlens, initial_state=h0)
    raw_g, g_ref, gate_kwargs = gate_inputs(
        g, use_gate_in_kernel, lower_bound, A_log, dt_bias
    )
    return fused, raw_g, g_ref, beta, gate_kwargs, h0


# Note (david): ratio bounds both o and ht. Rows above 0.005 carry the
# kernel's measured bf16 error plus margin; mask_p = 0.9 leaves most of g
# zero, the case decay damps least.
@pytest.mark.parametrize(
    (
        "H",
        "D",
        "mask_p",
        "cu_seqlens",
        "use_gate_in_kernel",
        "safe_gate",
        "chunk_size",
        "ratio",
    ),
    param_grid(
        "H{}-D{}-mask_p{}-cu_seqlens{}-gate{}-safe_gate{}-chunk_size{}",
        [
            (4, 64, 0.9, [0, 256, 500, 1000], True, False, 64, 0.0065),
            (4, 128, 0.5, [0, 256, 500, 1000], False, False, 64, 0.005),
            (
                4,
                256,
                0,
                [0, 100, 300, 1200, 3000, 4096],
                False,
                True,
                64,
                0.005,
            ),
        ],
    ),
)
def test_chunk_varlen(
    H: int,
    D: int,
    mask_p: float,
    cu_seqlens: list[int],
    use_gate_in_kernel: bool,
    safe_gate: bool,
    chunk_size: int,
    ratio: float,
) -> None:
    rng = np.random.default_rng(42)
    fused, raw_g, g_ref, beta, gate_kwargs, h0 = varlen_inputs(
        rng, H, D, mask_p, cu_seqlens, use_gate_in_kernel, safe_gate
    )

    tri, tri_ht = fused.chunk(
        raw_g,
        beta,
        chunk_size=chunk_size,
        beta_is_activated=True,
        **gate_kwargs,
    )
    ref, ref_ht = reference(fused, g_ref, beta, h0)
    assert_close("o", ref, tri, ratio)
    assert_close("ht", ref_ht, tri_ht, ratio)


# Note (david): ratio bounds both o and ht. Rows above 0.005 carry the
# kernel's measured bf16 error plus margin; mask_p = 0.9 leaves most of g
# zero, the case decay damps least.
@pytest.mark.parametrize(
    (
        "H",
        "D",
        "mask_p",
        "cu_seqlens",
        "use_gate_in_kernel",
        "safe_gate",
        "ratio",
    ),
    param_grid(
        "H{}-D{}-mask_p{}-cu_seqlens{}-gate{}-safe_gate{}",
        [
            (4, 64, 0.9, [0, 256, 500, 1000], True, False, 0.0065),
            (4, 128, 0.5, [0, 256, 500, 1000], False, False, 0.005),
            (4, 256, 0, [0, 100, 300, 1200, 3000, 4096], False, True, 0.005),
        ],
    ),
)
def test_chunk_varlen_prefill(
    H: int,
    D: int,
    mask_p: float,
    cu_seqlens: list[int],
    use_gate_in_kernel: bool,
    safe_gate: bool,
    ratio: float,
) -> None:
    rng = np.random.default_rng(42)
    fused, raw_g, g_ref, beta, gate_kwargs, h0 = varlen_inputs(
        rng, H, D, mask_p, cu_seqlens, use_gate_in_kernel, safe_gate
    )

    tri, tri_ht = fused.chunk(
        raw_g, beta, beta_is_activated=True, **gate_kwargs
    )
    ref, ref_ht = reference(fused, g_ref, beta, h0)
    assert_close("o", ref, tri, ratio)
    assert_close("ht", ref_ht, tri_ht, ratio)


# Note (david): the wrapper caps the decode tile by the token count and the
# mixed tile by the padded batch, so 128 tokens let both reach their defaults.
COMPILE_NUM_TOKENS = 128


def test_verify_window_tile_compiles() -> None:
    """Kimi-Linear at DP8 holds 32 heads per chip with 4-token verify
    windows: the decode tile the wrapper sizes from its VMEM estimate
    compiles."""
    H, D, window = 32, 128, 4
    num_seqs = COMPILE_NUM_TOKENS // window
    num_slots = 1 + num_seqs * window
    dim = 3 * H * D

    def abstract(
        shape: tuple[int, ...], dtype: jnp.dtype
    ) -> jax.ShapeDtypeStruct:
        return jax.ShapeDtypeStruct(shape, dtype)

    per_seq = abstract((num_seqs,), jnp.int32)
    KDA.fused.lower(
        qkv=abstract((COMPILE_NUM_TOKENS, dim), jnp.bfloat16),
        b=abstract((COMPILE_NUM_TOKENS, H), jnp.float32),
        g=abstract((COMPILE_NUM_TOKENS, H * D), jnp.bfloat16),
        conv_state=abstract((num_slots, KERNEL_SIZE - 1, dim), jnp.float32),
        recurrent_state=abstract((num_slots, H, D, D), jnp.float32),
        conv_weight=abstract((dim, 1, KERNEL_SIZE), jnp.float32),
        conv_bias=None,
        a_log=abstract((H,), jnp.float32),
        dt_bias=abstract((H * D,), jnp.float32),
        query_start_loc=abstract((num_seqs + 1,), jnp.int32),
        state_indices=per_seq,
        distribution=abstract((3,), jnp.int32),
        seq_lens=per_seq,
        read_state_indices=per_seq,
        read_offsets=per_seq,
        n_kq=H,
        n_v=H,
        d_k=D,
        d_v=D,
        kernel_size=KERNEL_SIZE,
        num_spec_tokens=window - 1,
    ).compile()


def _slot_major_runs(run):
    """run(slot_major_conv) twice on the same draws: the [N, K - 1, dim]
    cache, then the slot-major [N, K - 1, 1, dim] pool."""
    return [run(slot_major) for slot_major in (False, True)]


def _assert_bitwise(name, cache_result, pool_result):
    for i, (x, y) in enumerate(zip(cache_result, pool_result)):
        np.testing.assert_array_equal(
            np.asarray(x, np.float32), np.asarray(y, np.float32), f"{name}[{i}]"
        )


def test_chunk_slot_major_conv_pool() -> None:
    """A prefill on the slot-major conv pool gives the [N, K - 1, dim] cache's
    output, states and conv pool bit for bit, across mixed tiles."""

    def run(slot_major):
        rng = np.random.default_rng(7)
        cu_seqlens = [0, 15, 100, 300, 600]
        q = randn(rng, (1, 600, 2, 128))
        k = randn(rng, (1, 600, 2, 128))
        v = randn(rng, (1, 600, 4, 128))
        beta = jax.nn.sigmoid(randn(rng, (1, 600, 4)))
        g = logsigmoid(randn(rng, (1, 600, 4, 128)))
        h0 = randn(rng, (4, 4, 128, 128))
        fused = Fused(
            KDA,
            rng,
            q,
            k,
            v,
            cu_seqlens=cu_seqlens,
            initial_state=h0,
            slot_major_conv=slot_major,
        )
        raw_g, _ = encode_gate(KDA, g)
        out, final = fused.chunk(raw_g, beta, beta_is_activated=True)
        return out, final, fused.final_conv_pool, fused.final_state_pool

    _assert_bitwise("chunk", *_slot_major_runs(run))


@DECODE
def test_fused_recurrent_slot_major_conv_pool(
    record_dtype: jnp.dtype | None,
) -> None:
    """Decode steps on the slot-major conv pool give the [N, K - 1, dim]
    cache's outputs, states and conv pool bit for bit."""

    def run(slot_major):
        rng = np.random.default_rng(11)
        q = randn(rng, (5, 6, 2, 128))
        k = randn(rng, (5, 6, 2, 128))
        v = randn(rng, (5, 6, 4, 128))
        beta = jax.nn.sigmoid(randn(rng, (5, 6, 4)))
        g = logsigmoid(randn(rng, (5, 6, 4, 128)))
        h0 = randn(rng, (5, 4, 128, 128))
        fused = Fused(
            KDA, rng, q, k, v, initial_state=h0, slot_major_conv=slot_major
        )
        raw_g, _ = encode_gate(KDA, g)
        out, final = fused.recurrent(
            raw_g, beta, record_dtype, beta_is_activated=True
        )
        return out, final, fused.final_conv_pool, fused.final_state_pool

    _assert_bitwise("recurrent", *_slot_major_runs(run))


@pytest.mark.parametrize(
    ("query_lens", "num_spec_tokens", "num_decode"),
    [
        ((4, 4, 4), 3, 3),
        ((1, 1, 37, 300), 0, 2),
    ],
    ids=["verify_windows", "decode_then_prefill"],
)
def test_slot_major_conv_pool_windows(
    query_lens: tuple[int, ...], num_spec_tokens: int, num_decode: int
) -> None:
    """fused_conv1d_kda on the slot-major conv pool against the [N, K - 1,
    dim] cache, bit for bit, where each verify window writes one conv
    checkpoint per position and decode rows precede prefill rows."""
    n_kq, n_v, d = 2, 4, 128
    dim = (2 * n_kq + n_v) * d
    kernel_size = 4
    window = num_spec_tokens + 1
    num_seqs = len(query_lens)
    num_slots = 1 + num_seqs * window
    rng = np.random.default_rng(3)
    num_tokens = sum(query_lens)
    qkv = randn(rng, (num_tokens, dim)).astype(jnp.bfloat16)
    b = randn(rng, (num_tokens, n_v)).astype(jnp.bfloat16)
    g = randn(rng, (num_tokens, n_v * d)).astype(jnp.bfloat16)
    conv_cache = randn(rng, (num_slots, kernel_size - 1, dim))
    recurrent = randn(rng, (num_slots, n_v, d, d)) * 0.1
    bound = kernel_size**-0.5
    conv_weight = uniform(rng, (dim, 1, kernel_size), -bound, bound)
    a_log = randn(rng, (n_v,)) * 0.1
    dt_bias = randn(rng, (n_v * d,)) * 0.1
    state_indices = jnp.asarray(1 + np.arange(num_seqs) * window, jnp.int32)
    query_start_loc = jnp.asarray(
        np.concatenate([[0], np.cumsum(query_lens)]), jnp.int32
    )
    seq_lens = jnp.asarray(np.asarray(query_lens) + 50, jnp.int32)
    distribution = jnp.asarray([num_decode, num_decode, num_seqs], jnp.int32)
    read_offsets = (
        jnp.asarray(rng.integers(0, window, num_seqs), jnp.int32)
        if num_spec_tokens
        else None
    )

    def run(slot_major):
        conv = conv_cache[:, :, None] if slot_major else conv_cache
        (conv, rec), out = kda_wrapper.fused_conv1d_kda(
            qkv,
            b,
            g,
            jnp.array(conv),
            jnp.array(recurrent),
            conv_weight,
            None,
            a_log,
            dt_bias,
            query_start_loc,
            state_indices,
            distribution,
            seq_lens,
            state_indices,
            read_offsets,
            n_kq=n_kq,
            n_v=n_v,
            d_k=d,
            d_v=d,
            kernel_size=kernel_size,
            num_spec_tokens=num_spec_tokens,
            lower_bound=-5.0,
        )
        return out, conv[:, :, 0] if slot_major else conv, rec

    _assert_bitwise("windows", *_slot_major_runs(run))


def test_slot_major_conv_pool_shape_is_checked() -> None:
    rng = np.random.default_rng(0)
    dim, n_v, d = 1024, 4, 128
    with pytest.raises(ValueError, match="slot-major conv state"):
        kda_wrapper.fused_conv1d_kda(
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
