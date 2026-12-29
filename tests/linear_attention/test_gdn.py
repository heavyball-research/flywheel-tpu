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

"""fused_conv1d_gdn and fused_conv1d_gdn_replay against a naive gated delta
rule.

The chunk tests run one prefill call and the fused_recurrent tests decode
steps, through the fused kernel and its ReplaySSM variant (see harness).
q, k, v are the input of a random short conv, whose output the reference
sees; log decays g enter through encode_gate, and beta is drawn as the
logits the kernel takes. The gate_in_kernel tests check the in-kernel gate
against the same kernel on naive_gdn_gate's log decay. The grids hold only
rows whose conv width (2 * H + HV) * D is a multiple of 128, since the
kernels' conv works on whole 128-lane slabs of qkv.
"""

# The shape letters (B, T, H, HV, D) and A_log name tensors as the gated
# delta rule's math does.
# pylint: disable=invalid-name

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from flywheel_tpu.linear_attention.gdn import wrapper as gdn_wrapper
from tests.linear_attention.harness import (
    DECODE,
    GDN,
    TPU_ONLY,
    Fused,
    bf16_values,
    encode_gate,
    param_grid,
)
from tests.linear_attention.reference import (
    assert_close,
    logsigmoid,
    naive_gdn_gate,
    naive_recurrent_gated_delta_rule,
    normalize,
    rand,
    randn,
    repeat_heads,
    uniform,
)

pytestmark = TPU_ONLY


def reference(
    fused: Fused, beta: jax.Array, g: jax.Array, initial_state: jax.Array | None
) -> tuple[jax.Array, jax.Array]:
    """The naive recurrence on the conv's activated q, k, v, sequence by
    sequence when packed; beta is the kernel's logits. o is rounded to the
    kernel's bf16 output dtype."""
    num_groups = fused.n_v // fused.n_kq
    inputs = (
        normalize(repeat_heads(fused.q, num_groups)),
        normalize(repeat_heads(fused.k, num_groups)),
        fused.v,
        jax.nn.sigmoid(beta),
        g,
    )
    if not fused.varlen:
        out, state = naive_recurrent_gated_delta_rule(
            *inputs, initial_state=initial_state, output_final_state=True
        )
        return bf16_values(out), state
    outs, states = [], []
    for seq, (bos, eos) in enumerate(
        zip(fused.cu_seqlens[:-1], fused.cu_seqlens[1:])
    ):
        out, state = naive_recurrent_gated_delta_rule(
            *(x[:, bos:eos] for x in inputs),
            initial_state=initial_state[seq : seq + 1],
            output_final_state=True,
        )
        outs.append(out)
        states.append(state)
    return bf16_values(jnp.concatenate(outs, axis=1)), jnp.concatenate(states)


@DECODE
@pytest.mark.parametrize(
    ("B", "T", "H", "HV", "D", "gate_logit_normalizer"),
    param_grid(
        "B{}-T{}-H{}-HV{}-D{}-gate_logit_normalizer{}",
        [
            (2, 1000, 2, 8, 128, 0.1),
            (3, 1024, 2, 2, 128, 1),
            (4, 1024, 3, 3, 128, 10),
            (4, 2048, 4, 4, 64, 1),
            (2, 1024, 4, 4, 128, 0.1),
            (2, 1024, 4, 8, 128, 10),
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
    q = randn(rng, (B, T, H, D))
    k = randn(rng, (B, T, H, D))
    v = randn(rng, (B, T, HV, D))
    beta = rand(rng, (B, T, HV))
    g = logsigmoid(rand(rng, (B, T, HV))) / gate_logit_normalizer
    h0 = randn(rng, (B, HV, D, D))
    fused = Fused(GDN, rng, q, k, v, initial_state=h0)
    raw_g, g = encode_gate(GDN, g)

    ref, ref_ht = reference(fused, beta, g, h0)
    tri, tri_ht = fused.recurrent(raw_g, beta, record_dtype)
    assert_close("o", ref, tri, 0.005)
    assert_close("ht", ref_ht, tri_ht, 0.005)


@pytest.mark.parametrize(
    ("B", "H", "HV", "D", "decode_tile_size"),
    param_grid(
        "B{}-H{}-HV{}-D{}-decode_tile_size{}",
        [
            (3, 4, 4, 128, None),
            (9, 4, 4, 128, 8),
            (5, 2, 8, 128, None),
            (4, 4, 8, 64, 2),
        ],
    ),
)
def test_fused_recurrent_batched_only(
    B: int, H: int, HV: int, D: int, decode_tile_size: int | None
) -> None:
    """Decode-only calls that skip the prefill kernel: equal and grouped
    heads, both decode math paths, automatic and explicit tiles."""
    T = 256
    rng = np.random.default_rng(7)
    q = randn(rng, (B, T, H, D))
    k = randn(rng, (B, T, H, D))
    v = randn(rng, (B, T, HV, D))
    beta = rand(rng, (B, T, HV))
    g = logsigmoid(rand(rng, (B, T, HV)))
    h0 = randn(rng, (B, HV, D, D))
    fused = Fused(GDN, rng, q, k, v, initial_state=h0)
    raw_g, g = encode_gate(GDN, g)

    ref, ref_ht = reference(fused, beta, g, h0)
    tri, tri_ht = fused.recurrent(
        raw_g,
        beta,
        None,
        batched_only=True,
        decode_tile_size=decode_tile_size,
    )
    assert_close("o", ref, tri, 0.005)
    assert_close("ht", ref_ht, tri_ht, 0.005)


def test_batched_only_zeroes_unowned_rows() -> None:
    """Rows past the decode tokens come back zero, as from the prefill
    kernel's fill."""
    n_kq, n_v, d = 2, 2, 128
    num_seqs, num_rows = 3, 24
    dim = (2 * n_kq + n_v) * d
    rng = np.random.default_rng(3)
    qkv = jnp.asarray(rng.standard_normal((num_rows, dim)), jnp.bfloat16)
    b = jnp.asarray(rng.standard_normal((num_rows, n_v)), jnp.bfloat16)
    a = jnp.asarray(rng.standard_normal((num_rows, n_v)), jnp.bfloat16)
    slots = jnp.arange(1, num_seqs + 1, dtype=jnp.int32)
    (_, _), out = gdn_wrapper.fused_conv1d_gdn(
        qkv,
        b,
        a,
        jnp.zeros((num_seqs + 1, 3, dim), jnp.float32),
        jnp.zeros((num_seqs + 1, n_v, d, d), jnp.float32),
        jnp.asarray(rng.standard_normal((dim, 1, 4)), jnp.float32),
        None,
        jnp.zeros((n_v,), jnp.float32),
        jnp.zeros((n_v,), jnp.float32),
        jnp.arange(num_seqs + 1, dtype=jnp.int32),
        slots,
        jnp.full((3,), num_seqs, jnp.int32),
        jnp.full((num_seqs,), 5, jnp.int32),
        slots,
        n_kq=n_kq,
        n_v=n_v,
        d_k=d,
        d_v=d,
        kernel_size=4,
        batched_only=True,
    )
    assert bool(jnp.all(out[num_seqs:] == 0))
    assert bool(jnp.any(out[:num_seqs] != 0))


# Note (david): ratio bounds both o and ht. Rows above 0.005 carry their
# measured error plus margin; that error is the kernel's bf16 rounding of
# conv tap products, of the dots that invert T and of its MXU operands.
# mask_p = 1.0 keeps g = 0, so no decay damps T and its inversion loses most.
@pytest.mark.parametrize(
    ("B", "T", "H", "HV", "D", "gate_logit_normalizer", "mask_p", "ratio"),
    param_grid(
        "B{}-T{}-H{}-HV{}-D{}-gate_logit_normalizer{}-mask_p{}",
        [
            (4, 1024, 4, 4, 128, 1, 1.0, 0.012),
            (2, 75, 4, 4, 64, 0.01, 0, 0.005),
            (4, 1024, 4, 4, 128, 1, 0, 0.006),
            (2, 1500, 4, 4, 128, 10, 0, 0.005),
            (4, 2048, 8, 8, 64, 1, 0, 0.005),
            (2, 256, 2, 4, 64, 1, 0, 0.007),
            (2, 512, 2, 8, 64, 0.1, 0, 0.0065),
            (2, 1024, 4, 8, 128, 1, 0, 0.005),
            # 48 value heads at head_dim 128 must fit v7x's VMEM.
            (2, 1024, 16, 48, 128, 1, 0, 0.005),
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
    ratio: float,
) -> None:
    rng = np.random.default_rng(42)
    q = rand(rng, (B, T, H, D))
    k = rand(rng, (B, T, H, D))
    v = rand(rng, (B, T, HV, D))
    beta = rand(rng, (B, T, HV))
    g = logsigmoid(rand(rng, (B, T, HV))) / gate_logit_normalizer
    g = g * (rand(rng, g.shape) > mask_p)
    h0 = jnp.zeros((B, HV, D, D))
    fused = Fused(GDN, rng, q, k, v, initial_state=h0)
    raw_g, g = encode_gate(GDN, g)

    tri, tri_ht = fused.chunk(raw_g, beta)
    ref, ref_ht = reference(fused, beta, g, h0)
    assert_close("o", ref, tri, ratio)
    assert_close("ht", ref_ht, tri_ht, ratio)


@pytest.mark.parametrize(
    ("B", "T", "H", "HV", "D", "gate_logit_normalizer", "chunk_size"),
    param_grid(
        "B{}-T{}-H{}-HV{}-D{}-gate{}-chunk{}",
        [(1, 64, 2, 4, 32, 1.0, chunk_size) for chunk_size in [16, 32, 64]],
    ),
)
def test_chunk_with_chunk_size(
    B: int,
    T: int,
    H: int,
    HV: int,
    D: int,
    gate_logit_normalizer: float,
    chunk_size: int,
) -> None:
    rng = np.random.default_rng(42)
    q = rand(rng, (B, T, H, D))
    k = rand(rng, (B, T, H, D))
    v = rand(rng, (B, T, HV, D))
    beta = rand(rng, (B, T, HV))
    g = logsigmoid(rand(rng, (B, T, HV))) / gate_logit_normalizer
    h0 = jnp.zeros((B, HV, D, D))
    fused = Fused(GDN, rng, q, k, v, initial_state=h0)
    raw_g, g = encode_gate(GDN, g)

    ref_o, ref_ht = reference(fused, beta, g, h0)
    tri_o, tri_ht = fused.chunk(raw_g, beta, chunk_size=chunk_size)
    assert_close(f"o@{chunk_size}", ref_o, tri_o, 0.005)
    assert_close(f"ht@{chunk_size}", ref_ht, tri_ht, 0.005)


@pytest.mark.parametrize(
    ("B", "T", "H", "HV", "D"),
    param_grid(
        "B{}-T{}-H{}-HV{}-D{}",
        [
            (2, 500, 4, 4, 64),
            (4, 2048, 8, 8, 64),
        ],
    ),
)
def test_chunk_beta_sigmoid_in_kernel(
    B: int, T: int, H: int, HV: int, D: int
) -> None:
    """The kernel's in-kernel sigmoid of raw beta logits matches the
    reference's manual sigmoid."""
    rng = np.random.default_rng(42)
    q = rand(rng, (B, T, H, D))
    k = rand(rng, (B, T, H, D))
    v = rand(rng, (B, T, HV, D))
    beta = randn(rng, (B, T, HV))
    g = logsigmoid(rand(rng, (B, T, HV)))
    h0 = jnp.zeros((B, HV, D, D))
    fused = Fused(GDN, rng, q, k, v, initial_state=h0)
    raw_g, g = encode_gate(GDN, g)

    tri, tri_ht = fused.chunk(raw_g, beta)
    ref, ref_ht = reference(fused, beta, g, h0)
    assert_close("o", ref, tri, 0.005)
    assert_close("ht", ref_ht, tri_ht, 0.005)


@DECODE
@pytest.mark.parametrize(
    ("B", "T", "H", "HV", "D", "has_dt_bias"),
    param_grid(
        "B{}-T{}-H{}-HV{}-D{}-has_dt_bias{}",
        [
            (2, 256, 2, 2, 64, True),
            (2, 512, 2, 4, 64, True),
            (3, 1000, 2, 8, 128, False),
            (4, 1024, 4, 4, 128, True),
        ],
    ),
)
def test_fused_recurrent_gate_in_kernel(
    B: int,
    T: int,
    H: int,
    HV: int,
    D: int,
    has_dt_bias: bool,
    record_dtype: jnp.dtype | None,
) -> None:
    """The in-kernel gate matches the manual gate path."""
    rng = np.random.default_rng(42)
    q = randn(rng, (B, T, H, D))
    k = randn(rng, (B, T, H, D))
    v = randn(rng, (B, T, HV, D))
    beta = rand(rng, (B, T, HV))
    g_raw = randn(rng, (B, T, HV))
    A_log = jnp.log(uniform(rng, (HV,), 1, 16))
    dt_bias = randn(rng, (HV,)) if has_dt_bias else None
    h0 = randn(rng, (B, HV, D, D))
    fused = Fused(GDN, rng, q, k, v, initial_state=h0)

    g_ref, _ = encode_gate(GDN, naive_gdn_gate(g_raw, A_log, dt_bias))
    ref, ref_ht = fused.recurrent(g_ref, beta, record_dtype)
    tri, tri_ht = fused.recurrent(
        g_raw, beta, record_dtype, A_log=A_log, dt_bias=dt_bias
    )
    assert_close("o", ref, tri, 0.005)
    assert_close("ht", ref_ht, tri_ht, 0.005)


@DECODE
@pytest.mark.parametrize(
    ("B", "T", "H", "HV", "D"),
    param_grid(
        "B{}-T{}-H{}-HV{}-D{}",
        [
            (4, 1024, 4, 4, 128),
        ],
    ),
)
def test_fused_recurrent_beta_sigmoid_in_kernel(
    B: int, T: int, H: int, HV: int, D: int, record_dtype: jnp.dtype | None
) -> None:
    """The in-kernel sigmoid of raw beta logits matches the reference's
    manual sigmoid."""
    rng = np.random.default_rng(42)
    q = randn(rng, (B, T, H, D))
    k = randn(rng, (B, T, H, D))
    v = randn(rng, (B, T, HV, D))
    beta = randn(rng, (B, T, HV))
    g = logsigmoid(rand(rng, (B, T, HV)))
    h0 = randn(rng, (B, HV, D, D))
    fused = Fused(GDN, rng, q, k, v, initial_state=h0)
    raw_g, g = encode_gate(GDN, g)

    ref, ref_ht = reference(fused, beta, g, h0)
    tri, tri_ht = fused.recurrent(raw_g, beta, record_dtype)
    assert_close("o", ref, tri, 0.005)
    assert_close("ht", ref_ht, tri_ht, 0.005)


@DECODE
@pytest.mark.parametrize(
    ("H", "HV", "D", "has_dt_bias", "cu_seqlens"),
    param_grid(
        "H{}-HV{}-D{}-has_dt_bias{}-cu_seqlens{}",
        [
            (2, 2, 64, True, [0, 15, 100, 300]),
            (2, 4, 64, False, [0, 256, 500, 1000]),
            (4, 4, 128, True, [0, 15, 100, 300, 1200, 2000]),
        ],
    ),
)
def test_fused_recurrent_gate_in_kernel_varlen(
    H: int,
    HV: int,
    D: int,
    has_dt_bias: bool,
    cu_seqlens: list[int],
    record_dtype: jnp.dtype | None,
) -> None:
    """Varlen decode with the in-kernel gate."""
    rng = np.random.default_rng(42)
    T = cu_seqlens[-1]
    N = len(cu_seqlens) - 1

    q = randn(rng, (1, T, H, D))
    k = randn(rng, (1, T, H, D))
    v = randn(rng, (1, T, HV, D))
    beta = rand(rng, (1, T, HV))
    g_raw = randn(rng, (1, T, HV))
    A_log = jnp.log(uniform(rng, (HV,), 1, 16))
    dt_bias = randn(rng, (HV,)) if has_dt_bias else None
    h0 = randn(rng, (N, HV, D, D))
    fused = Fused(GDN, rng, q, k, v, cu_seqlens=cu_seqlens, initial_state=h0)

    g_ref, _ = encode_gate(GDN, naive_gdn_gate(g_raw, A_log, dt_bias))
    ref, ref_ht = fused.recurrent(g_ref, beta, record_dtype)
    tri, tri_ht = fused.recurrent(
        g_raw, beta, record_dtype, A_log=A_log, dt_bias=dt_bias
    )
    assert_close("o", ref, tri, 0.005)
    assert_close("ht", ref_ht, tri_ht, 0.005)


@pytest.mark.parametrize(
    ("H", "HV", "D", "mask_p", "cu_seqlens"),
    param_grid(
        "H{}-HV{}-D{}-mask_p{}-cu_seqlens{}",
        [
            (4, 4, 64, 0, [0, 256, 500, 1000]),
            (4, 4, 64, 0.5, [0, 256, 500, 1000]),
            (2, 4, 64, 0, [0, 256, 500, 1000]),
            (2, 8, 64, 0, [0, 256, 500, 1000]),
        ],
    ),
)
def test_chunk_varlen(
    H: int, HV: int, D: int, mask_p: float, cu_seqlens: list[int]
) -> None:
    rng = np.random.default_rng(42)
    T = cu_seqlens[-1]
    N = len(cu_seqlens) - 1

    q = randn(rng, (1, T, H, D))
    k = normalize(randn(rng, (1, T, H, D)))
    v = randn(rng, (1, T, HV, D))
    g = logsigmoid(rand(rng, (1, T, HV)))
    g = g * (rand(rng, g.shape) > mask_p)
    beta = rand(rng, (1, T, HV))
    h0 = randn(rng, (N, HV, D, D))
    fused = Fused(GDN, rng, q, k, v, cu_seqlens=cu_seqlens, initial_state=h0)
    raw_g, g = encode_gate(GDN, g)

    tri, tri_ht = fused.chunk(raw_g, beta)
    ref, ref_ht = reference(fused, beta, g, h0)
    assert_close("o", ref, tri, 0.005)
    assert_close("ht", ref_ht, tri_ht, 0.005)


@pytest.mark.parametrize(
    ("H", "D", "mask_p", "cu_seqlens"),
    param_grid(
        "H{}-D{}-mask_p{}-cu_seqlens{}",
        [
            (4, 64, 0, [0, 256, 500, 1000]),
            (4, 64, 0.5, [0, 256, 500, 1000]),
        ],
    ),
)
def test_chunk_varlen_prefill(
    H: int, D: int, mask_p: float, cu_seqlens: list[int]
) -> None:
    rng = np.random.default_rng(42)
    T = cu_seqlens[-1]
    N = len(cu_seqlens) - 1

    q = randn(rng, (1, T, H, D))
    k = normalize(randn(rng, (1, T, H, D)))
    v = randn(rng, (1, T, H, D))
    g = logsigmoid(rand(rng, (1, T, H)))
    g = g * (rand(rng, g.shape) > mask_p)
    beta = rand(rng, (1, T, H))
    h0 = randn(rng, (N, H, D, D))
    fused = Fused(GDN, rng, q, k, v, cu_seqlens=cu_seqlens, initial_state=h0)
    raw_g, g = encode_gate(GDN, g)

    tri, tri_ht = fused.chunk(raw_g, beta)
    ref, ref_ht = reference(fused, beta, g, h0)
    assert_close("o", ref, tri, 0.005)
    assert_close("ht", ref_ht, tri_ht, 0.005)


@pytest.mark.parametrize(
    ("B", "T", "H", "D", "has_dt_bias"),
    param_grid(
        "B{}-T{}-H{}-D{}-has_dt_bias{}",
        [
            (2, 75, 4, 64, True),
            (4, 1024, 4, 128, False),
            (4, 2048, 8, 64, True),
        ],
    ),
)
def test_chunk_gate_in_kernel(
    B: int, T: int, H: int, D: int, has_dt_bias: bool
) -> None:
    """The in-kernel gate matches the manual gate path."""
    rng = np.random.default_rng(42)
    q = rand(rng, (B, T, H, D))
    k = rand(rng, (B, T, H, D))
    v = rand(rng, (B, T, H, D))
    beta = rand(rng, (B, T, H))
    g_raw = randn(rng, (B, T, H))
    A_log = randn(rng, (H,))
    dt_bias = randn(rng, (H,)) if has_dt_bias else None
    h0 = jnp.zeros((B, H, D, D))
    fused = Fused(GDN, rng, q, k, v, initial_state=h0)

    tri, tri_ht = fused.chunk(g_raw, beta, A_log=A_log, dt_bias=dt_bias)
    g_ref, _ = encode_gate(GDN, naive_gdn_gate(g_raw, A_log, dt_bias))
    ref, ref_ht = fused.chunk(g_ref, beta)
    assert_close("o", ref, tri, 0.005)
    assert_close("ht", ref_ht, tri_ht, 0.005)


@pytest.mark.parametrize(
    ("B", "T", "Hq", "H", "D", "has_dt_bias"),
    param_grid(
        "B{}-T{}-Hq{}-H{}-D{}-has_dt_bias{}",
        [
            (2, 256, 2, 4, 64, True),
            (2, 512, 1, 4, 64, False),
            (2, 512, 2, 8, 64, True),
            (2, 1024, 4, 8, 128, True),
        ],
    ),
)
def test_chunk_gate_in_kernel_gqa(
    B: int, T: int, Hq: int, H: int, D: int, has_dt_bias: bool
) -> None:
    """The in-kernel gate with grouped value heads (H > Hq)."""
    rng = np.random.default_rng(42)
    q = rand(rng, (B, T, Hq, D))
    k = rand(rng, (B, T, Hq, D))
    v = rand(rng, (B, T, H, D))
    beta = rand(rng, (B, T, H))
    g_raw = randn(rng, (B, T, H))
    A_log = randn(rng, (H,))
    dt_bias = randn(rng, (H,)) if has_dt_bias else None
    h0 = jnp.zeros((B, H, D, D))
    fused = Fused(GDN, rng, q, k, v, initial_state=h0)

    tri, tri_ht = fused.chunk(g_raw, beta, A_log=A_log, dt_bias=dt_bias)
    g_ref, _ = encode_gate(GDN, naive_gdn_gate(g_raw, A_log, dt_bias))
    ref, ref_ht = fused.chunk(g_ref, beta)
    assert_close("o", ref, tri, 0.005)
    assert_close("ht", ref_ht, tri_ht, 0.005)


@pytest.mark.parametrize(
    ("H", "D", "has_dt_bias", "cu_seqlens"),
    param_grid(
        "H{}-D{}-has_dt_bias{}-cu_seqlens{}",
        [
            (4, 64, False, [0, 256, 500, 1000]),
            (4, 64, True, [0, 256, 500, 1000]),
        ],
    ),
)
def test_chunk_gate_in_kernel_varlen(
    H: int, D: int, has_dt_bias: bool, cu_seqlens: list[int]
) -> None:
    """The in-kernel gate with variable-length sequences."""
    rng = np.random.default_rng(42)
    T = cu_seqlens[-1]
    N = len(cu_seqlens) - 1

    q = randn(rng, (1, T, H, D))
    k = randn(rng, (1, T, H, D))
    v = randn(rng, (1, T, H, D))
    beta = rand(rng, (1, T, H))
    g_raw = randn(rng, (1, T, H))
    A_log = randn(rng, (H,))
    dt_bias = randn(rng, (H,)) if has_dt_bias else None
    h0 = randn(rng, (N, H, D, D))
    fused = Fused(GDN, rng, q, k, v, cu_seqlens=cu_seqlens, initial_state=h0)

    tri, tri_ht = fused.chunk(g_raw, beta, A_log=A_log, dt_bias=dt_bias)
    g_ref, _ = encode_gate(GDN, naive_gdn_gate(g_raw, A_log, dt_bias))
    ref, ref_ht = fused.chunk(g_ref, beta)
    assert_close("o", ref, tri, 0.005)
    assert_close("ht", ref_ht, tri_ht, 0.005)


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
        beta = rand(rng, (1, 600, 4))
        g = logsigmoid(rand(rng, (1, 600, 4)))
        h0 = randn(rng, (4, 4, 128, 128))
        fused = Fused(
            GDN,
            rng,
            q,
            k,
            v,
            cu_seqlens=cu_seqlens,
            initial_state=h0,
            slot_major_conv=slot_major,
        )
        raw_g, _ = encode_gate(GDN, g)
        out, final = fused.chunk(raw_g, beta)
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
        beta = rand(rng, (5, 6, 4))
        g = logsigmoid(rand(rng, (5, 6, 4)))
        h0 = randn(rng, (5, 4, 128, 128))
        fused = Fused(
            GDN, rng, q, k, v, initial_state=h0, slot_major_conv=slot_major
        )
        raw_g, _ = encode_gate(GDN, g)
        out, final = fused.recurrent(raw_g, beta, record_dtype)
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
    """fused_conv1d_gdn on the slot-major conv pool against the [N, K - 1,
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
    a = randn(rng, (num_tokens, n_v)).astype(jnp.bfloat16)
    conv_cache = randn(rng, (num_slots, kernel_size - 1, dim))
    recurrent = randn(rng, (num_slots, n_v, d, d)) * 0.1
    bound = kernel_size**-0.5
    conv_weight = uniform(rng, (dim, 1, kernel_size), -bound, bound)
    a_log = randn(rng, (n_v,)) * 0.1
    dt_bias = randn(rng, (n_v,)) * 0.1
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
        (conv, rec), out = gdn_wrapper.fused_conv1d_gdn(
            qkv,
            b,
            a,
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
        )
        return out, conv[:, :, 0] if slot_major else conv, rec

    _assert_bitwise("windows", *_slot_major_runs(run))


@pytest.mark.parametrize(
    (
        "query_lens",
        "num_spec_tokens",
        "num_decode",
        "n_kq",
        "n_v",
        "num_tokens",
    ),
    [
        ((1, 1, 37, 300), 0, 2, 2, 4, 344),
        ((4, 4, 4), 3, 3, 2, 4, 16),
        ((1,) * 9 + (600, 13), 0, 9, 4, 8, 1024),
    ],
    ids=["decode_then_prefill", "verify_windows", "serving_tiles_padded"],
)
def test_split_out_heads(
    query_lens: tuple[int, ...],
    num_spec_tokens: int,
    num_decode: int,
    n_kq: int,
    n_v: int,
    num_tokens: int,
) -> None:
    """split_out_heads gives the [T, n_v * d_v] output as [T, n_v, d_v] and
    the same states, bit for bit, padded rows past the last token included;
    the last case runs serving's tiles (8 decodes, 256-row tiles of 128-token
    chunks) at serving's head counts."""
    d = 128
    dim = (2 * n_kq + n_v) * d
    kernel_size = 4
    window = num_spec_tokens + 1
    num_seqs = len(query_lens)
    num_slots = 1 + num_seqs * window
    rng = np.random.default_rng(5)
    qkv = randn(rng, (num_tokens, dim)).astype(jnp.bfloat16)
    b = randn(rng, (num_tokens, n_v)).astype(jnp.bfloat16)
    a = randn(rng, (num_tokens, n_v)).astype(jnp.bfloat16)
    conv_pool = randn(rng, (num_slots, kernel_size - 1, 1, dim))
    recurrent = randn(rng, (num_slots, n_v, d, d)) * 0.1
    bound = kernel_size**-0.5
    conv_weight = uniform(rng, (dim, 1, kernel_size), -bound, bound)
    a_log = randn(rng, (n_v,)) * 0.1
    dt_bias = randn(rng, (n_v,)) * 0.1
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
    tiles = (
        {
            "decode_tile_size": 8,
            "mixed_tile_size": 256,
            "compute_chunk_size": 128,
        }
        if n_v == 8
        else {}
    )

    def run(split):
        (conv, rec), out = gdn_wrapper.fused_conv1d_gdn(
            qkv,
            b,
            a,
            jnp.array(conv_pool),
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
            split_out_heads=split,
            **tiles,
        )
        expected_shape = (
            (num_tokens, n_v, d) if split else (num_tokens, n_v * d)
        )
        assert out.shape == expected_shape
        return out.reshape(num_tokens, n_v * d), conv, rec

    _assert_bitwise("split_out_heads", run(False), run(True))


def test_slot_major_conv_pool_shape_is_checked() -> None:
    rng = np.random.default_rng(0)
    dim, n_v, d = 1024, 4, 128
    with pytest.raises(ValueError, match="slot-major conv state"):
        gdn_wrapper.fused_conv1d_gdn(
            randn(rng, (8, dim)).astype(jnp.bfloat16),
            randn(rng, (8, n_v)).astype(jnp.bfloat16),
            randn(rng, (8, n_v)).astype(jnp.bfloat16),
            jnp.zeros((9, 3, 2, dim), jnp.float32),
            jnp.zeros((9, n_v, d, d), jnp.float32),
            jnp.zeros((dim, 1, 4), jnp.float32),
            None,
            jnp.zeros((n_v,), jnp.float32),
            jnp.zeros((n_v,), jnp.float32),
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


def _radix_inputs(tokens, slot_major):
    """Three active slots, three snapshot slots and two untouched slots."""
    rng = np.random.default_rng(12)
    n_kq, n_v, d, kernel_size = 2, 4, 128, 4
    dim = (2 * n_kq + n_v) * d
    slots = 8
    qkv = randn(rng, (tokens, dim)).astype(jnp.bfloat16)
    b = randn(rng, (tokens, n_v)).astype(jnp.bfloat16)
    a = randn(rng, (tokens, n_v)).astype(jnp.bfloat16)
    weight = uniform(rng, (dim, 1, kernel_size), -0.5, 0.5)
    conv = randn(rng, (slots, kernel_size - 1, dim))
    return dict(
        qkv=qkv,
        b=b,
        a=a,
        conv_state=conv[:, :, None] if slot_major else conv,
        recurrent_state=randn(rng, (slots, n_v, d, d)) * 0.1,
        conv_weight=weight,
        conv_bias=None,
        a_log=jnp.zeros(n_v),
        dt_bias=jnp.zeros(n_v),
        state_indices=jnp.asarray([1, 2, 3], jnp.int32),
        n_kq=n_kq,
        n_v=n_v,
        d_k=d,
        d_v=d,
        kernel_size=kernel_size,
    )


@pytest.mark.parametrize(
    ("num_decode", "starts", "ends", "slot_major"),
    [
        (0, (0, 193, 322, 322), (128, 321, -1), True),
        (1, (0, 1, 194, 322), (1, 129, 322), False),
    ],
    ids=["ragged_branch", "mixed_final"],
)
def test_radix_snapshots(num_decode, starts, ends, slot_major):
    """Snapshots equal independently stopped prefixes, including a cut one
    token past a tile boundary. Resume a branch without changing its prefix.
    """
    inputs = _radix_inputs(tokens=336, slot_major=slot_major)
    initial = (inputs["conv_state"], inputs["recurrent_state"])
    active = inputs["state_indices"]
    tracked = jnp.asarray([5, 6, 7], jnp.int32)

    def run(boundaries, *, cuts=None, resume=None):
        lengths = np.diff(boundaries)
        live = np.count_nonzero(lengths)
        step = inputs.copy()
        pools, reads, decodes = initial, active, num_decode
        if resume is not None:
            pools, source, offset = resume
            decodes = 0
            reads = active.at[0].set(source)
            for name in ("qkv", "a", "b"):
                step[name] = jnp.roll(inputs[name], -offset, axis=0)
        step["conv_state"], step["recurrent_state"] = map(jnp.array, pools)
        if cuts is not None:
            step.update(
                track_indices=tracked, track_end=jnp.asarray(cuts, jnp.int32)
            )
        return gdn_wrapper.fused_conv1d_gdn(
            query_start_loc=jnp.asarray(boundaries, jnp.int32),
            distribution=jnp.asarray([decodes, decodes, live], jnp.int32),
            seq_lens=jnp.asarray(lengths + 64, jnp.int32),
            read_state_indices=reads,
            **step,
        )

    baseline, output = run(starts)
    disabled, unchanged = run(starts, cuts=(-1, -1, -1))
    _assert_bitwise("disabled", (*baseline, output), (*disabled, unchanged))
    result, actual = run(starts, cuts=ends)
    assert_close("output", output, actual, 0.005)
    assert_close("active", baseline[1][active], result[1][active], 0.005)
    np.testing.assert_array_equal(baseline[0][active], result[0][active])
    for seq, end in enumerate(ends):
        if end == -1:
            for state, original in zip(result, initial):
                np.testing.assert_array_equal(
                    state[tracked[seq]], original[tracked[seq]]
                )
            continue
        prefix, _ = run(np.minimum(starts, end))
        for state, expected in zip(result, prefix):
            np.testing.assert_array_equal(
                state[tracked[seq]], expected[active[seq]]
            )

    # Resume the first prefill from the snapshot, not its active slot.
    seq = num_decode
    offset = ends[seq]
    remaining = starts[seq + 1] - offset
    resumed, branch = run(
        (0, remaining, remaining, remaining),
        resume=(result, tracked[seq], offset),
    )
    assert_close(
        "branch", output[offset : offset + remaining], branch[:remaining], 0.005
    )
    for state, original in zip(resumed, result):
        np.testing.assert_array_equal(state[tracked], original[tracked])


def _radix_decode_inputs():
    inputs = _radix_inputs(tokens=3, slot_major=True)
    inputs.update(
        query_start_loc=jnp.arange(4, dtype=jnp.int32),
        distribution=jnp.asarray([3, 3, 3], jnp.int32),
        seq_lens=jnp.full(3, 129, jnp.int32),
        read_state_indices=inputs["state_indices"],
        batched_only=True,
        decode_tile_size=2,
        track_indices=jnp.asarray([5, 6, 7], jnp.int32),
        track_end=jnp.asarray([1, -1, 3], jnp.int32),
    )
    return inputs


def test_radix_decode():
    """A partial decode tile writes active slots and only enabled snapshots."""
    inputs = _radix_decode_inputs()
    original = (inputs["conv_state"], inputs["recurrent_state"])
    inputs["conv_state"], inputs["recurrent_state"] = map(jnp.array, original)
    updated, _ = gdn_wrapper.fused_conv1d_gdn(**inputs)
    for before, after in zip(original, updated):
        np.testing.assert_array_equal(after[5], after[1])
        np.testing.assert_array_equal(after[6], before[6])
        np.testing.assert_array_equal(after[7], after[3])
        np.testing.assert_array_equal(after[0], before[0])


@pytest.mark.parametrize(
    ("overrides", "error", "message"),
    [
        ({"track_indices": None}, ValueError, "supplied together"),
        ({"track_end": np.zeros(2, np.int32)}, ValueError, "one entry"),
        ({"track_indices": np.zeros(3, np.float32)}, TypeError, "int32"),
        ({"num_spec_tokens": 1}, ValueError, "verify windows"),
    ],
)
def test_radix_snapshot_contract(overrides, error, message):
    with pytest.raises(error, match=message):
        gdn_wrapper.fused_conv1d_gdn(**(_radix_decode_inputs() | overrides))
