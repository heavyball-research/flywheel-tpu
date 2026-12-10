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

"""The experimental kv-major forward against an f32 reference, including
inputs whose scores overflow the static anchor and force the guarded replay."""

import math

import jax
import jax.numpy as jnp
import pytest

from flywheel_tpu import flash_attn_func
from flywheel_tpu.softmax_attention import dispatch
from flywheel_tpu.softmax_attention.kernels.fwd_kvmajor import (
    MAX_SCHEDULE_BYTES,
    SMEM_BYTES_PER_PAIR,
    kvmajor_attention,
    replay_fragment,
    schedule_bytes,
)

INTERPRET = jax.default_backend() != "tpu"
# Note (deepolar): interpret mode only affords short sequences and small tiles.
SEQ, BLOCKS = (
    (512, (256, 256, 128, 64)) if INTERPRET else (4096, (2048, 2048, 512, 256))
)
SMALL_BLOCKS = (128, 128, 128, 64) if INTERPRET else (1024, 1024, 512, 256)


def reference(q, k, v, causal, scale=None):
    group = q.shape[1] // k.shape[1]
    k = jnp.repeat(k, group, axis=1).astype(jnp.float32)
    v = jnp.repeat(v, group, axis=1).astype(jnp.float32)
    s = jnp.einsum("bhqd,bhkd->bhqk", q.astype(jnp.float32), k)
    s = s * (1.0 / math.sqrt(q.shape[-1]) if scale is None else scale)
    if causal:
        sq, sk = s.shape[-2:]
        visible = jnp.arange(sk)[None, :] <= jnp.arange(sq)[:, None]
        s = jnp.where(visible, s, -jnp.inf)
    return jnp.einsum("bhqk,bhkd->bhqd", jax.nn.softmax(s, axis=-1), v)


def inputs(batch, hq, hkv, seq, d, spike=False):
    kq, kk, kv = jax.random.split(jax.random.PRNGKey(1), 3)
    q = jax.random.normal(kq, (batch, hq, seq, d), jnp.float32)
    k = jax.random.normal(kk, (batch, hkv, seq, d), jnp.float32)
    v = jax.random.normal(kv, (batch, hkv, seq, d), jnp.float32)
    if spike:
        # Keys a third of the way in align with every query: their scores sit
        # hundreds of log2 units above the first-chunk anchor.
        boost = jnp.zeros((seq,)).at[seq // 3 : seq // 3 + 50].set(1.0)
        direction = jnp.sign(q.mean(axis=(1, 2)))[:, None, None, :]
        k = k + 40.0 * boost[None, None, :, None] * direction
        q = q + 2.0 * direction
    return tuple(x.astype(jnp.bfloat16) for x in (q, k, v))


@pytest.mark.parametrize(
    "batch,hq,hkv,seq,d,causal,blocks",
    [
        (1, 2, 2, SEQ, 128, False, BLOCKS),
        (1, 2, 2, SEQ, 128, True, BLOCKS),
        (1, 4, 2, SEQ, 128, True, SMALL_BLOCKS),
        (1, 4, 2, SEQ - 112, 128, False, SMALL_BLOCKS),
        (1, 2, 2, SEQ - 112, 128, True, SMALL_BLOCKS),
        (1, 2, 2, SEQ, 64, False, BLOCKS),
        (1, 2, 2, 2 * SEQ, 128, True, (BLOCKS[0], BLOCKS[0] // 2) + BLOCKS[2:]),
        # The default tiles, which clamp to short sequences.
        (1, 4, 2, SEQ, 128, False, None),
        (2, 4, 2, SEQ - 112, 128, True, None),
    ],
)
def test_matches_reference(batch, hq, hkv, seq, d, causal, blocks):
    q, k, v = inputs(batch, hq, hkv, seq, d)
    tiles = {}
    if blocks is not None:
        tiles = dict(
            zip(
                ("block_q", "block_kv", "block_kv_compute", "block_kv_inner"),
                blocks,
            )
        )
    out = kvmajor_attention(
        q, k, v, causal=causal, interpret=INTERPRET, **tiles
    ).astype(jnp.float32)
    ref = reference(q, k, v, causal)
    err = jnp.linalg.norm(out - ref) / jnp.linalg.norm(ref)
    assert float(err) < 1e-2


@pytest.mark.parametrize(
    "causal,blocks,seq",
    # None: the default tiles, one diagonal block per causal row; 4 * SEQ
    # puts the spike past the first 512-key softmax chunk in interpret mode.
    # 2560 is a 2560-query diagonal block, which the replay covers in five
    # 512-query steps: with 2048-query steps it skipped the last 512.
    [
        (False, BLOCKS, SEQ),
        (True, SMALL_BLOCKS, SEQ),
        (True, None, 4 * SEQ),
        (True, None, 2560),
    ],
)
def test_guarded_replay_survives_overflow(causal, blocks, seq):
    q, k, v = inputs(1, 2, 2, seq, 128, spike=True)
    kwargs = dict(causal=causal, interpret=INTERPRET)
    if blocks is not None:
        kwargs.update(
            zip(
                ("block_q", "block_kv", "block_kv_compute", "block_kv_inner"),
                blocks,
            )
        )
    ref = reference(q, k, v, causal)
    out = kvmajor_attention(q, k, v, guard=True, **kwargs).astype(jnp.float32)
    assert bool(jnp.isfinite(out).all())
    err = jnp.linalg.norm(out - ref) / jnp.linalg.norm(ref)
    assert float(err) < 1e-2
    # Without the guard the same inputs overflow the static anchor.
    unguarded = kvmajor_attention(q, k, v, guard=False, **kwargs)
    assert not bool(jnp.isfinite(unguarded.astype(jnp.float32)).all())


@pytest.mark.parametrize(
    "block_q,lanes", [(2048, 2048), (2560, 512), (4608, 512), (8192, 2048)]
)
def test_replay_fragment_divides_block_q(block_q, lanes):
    assert replay_fragment(block_q) == lanes


def test_schedule_fits_smem():
    # The tables hold one query head's pairs: 256K causal tokens on 2048
    # tiles is 128 * 129 / 2 pairs for any number of query heads.
    pairs = 128 * 129 // 2
    vmem = 128 * 1024 * 1024
    assert schedule_bytes(262144, 262144, 128, True, vmem) == (
        pairs * SMEM_BYTES_PER_PAIR
    )
    assert schedule_bytes(1 << 20, 1 << 20, 128, True, vmem) > (
        MAX_SCHEDULE_BYTES
    )
    assert schedule_bytes(8192, 8192, 128, True, vmem) == 0
    assert schedule_bytes(32768, 32768, 128, False, vmem) == 0


MIN_CAUSAL = dispatch.KVMAJOR_MIN_CAUSAL_SEQLEN.get(
    dispatch.get_device_name(), 4096
)


@pytest.mark.skipif(
    dispatch.get_device_name() not in dispatch.KVMAJOR_MIN_CAUSAL_SEQLEN,
    reason="flash_attn_func picks the kv-major kernel on v6e and v7x only",
)
@pytest.mark.parametrize(
    "hq,hkv,seq,d,causal,picked",
    [
        (4, 2, MIN_CAUSAL, 128, True, True),
        # Padded to a multiple of 128 in flash_attn_func.
        (2, 2, MIN_CAUSAL + 100, 128, True, True),
        (2, 2, MIN_CAUSAL - 128, 128, True, False),
        (4, 2, dispatch.KVMAJOR_MIN_SEQLEN, 128, False, True),
        (2, 2, dispatch.KVMAJOR_MIN_SEQLEN, 64, False, True),
    ],
)
def test_flash_attn_func_dispatch(hq, hkv, seq, d, causal, picked):
    q, k, v = inputs(2, hq, hkv, seq, d)

    def attn(q, k, v):
        return flash_attn_func(q, k, v, causal=causal)

    hlo = jax.jit(attn).lower(q, k, v).as_text()
    assert ("flash_attn_kvmajor_fwd" in hlo) == picked
    ref = reference(q, k, v, causal)
    out = jax.jit(attn)(q, k, v).astype(jnp.float32)
    err = jnp.linalg.norm(out - ref) / jnp.linalg.norm(ref)
    assert float(err) < 1e-2
    # Gradients run the q-major forward, whose lse the backward needs.
    grad_hlo = (
        jax.jit(
            jax.grad(lambda q, k, v: attn(q, k, v).astype(jnp.float32).sum())
        )
        .lower(q, k, v)
        .as_text()
    )
    assert "flash_attn_kvmajor_fwd" not in grad_hlo


@pytest.mark.skipif(
    dispatch.get_device_name() not in dispatch.KVMAJOR_MIN_CAUSAL_SEQLEN,
    reason="flash_attn_func picks the kv-major kernel on v6e and v7x only",
)
@pytest.mark.parametrize(
    "kwargs,picked",
    [
        # The kernel has no window or softcap, so these stay q-major.
        (dict(window_size=(256, 0)), False),
        (dict(window_size=(256, 256)), False),
        (dict(softcap=30.0), False),
        # make_variant turns a 0-d array into the float the kernel's jit
        # takes as a static argument.
        (dict(softmax_scale=jnp.array(0.125)), True),
    ],
)
def test_flash_attn_func_dispatch_options(kwargs, picked):
    q, k, v = inputs(1, 2, 2, MIN_CAUSAL, 128)

    def attn(q, k, v):
        return flash_attn_func(q, k, v, causal=True, **kwargs)

    hlo = jax.jit(attn).lower(q, k, v).as_text()
    assert ("flash_attn_kvmajor_fwd" in hlo) == picked
    out = jax.jit(attn)(q, k, v).astype(jnp.float32)
    assert bool(jnp.isfinite(out).all())
    if picked:
        ref = reference(q, k, v, True, kwargs.get("softmax_scale"))
        err = jnp.linalg.norm(out - ref) / jnp.linalg.norm(ref)
        assert float(err) < 1e-2


@pytest.mark.skipif(
    dispatch.get_device_name() not in dispatch.KVMAJOR_MIN_CAUSAL_SEQLEN,
    reason="flash_attn_func picks the kv-major kernel on v6e and v7x only",
)
def test_dispatch_skips_oversized_schedule():
    # A 1M-token causal row's pair tables exceed the SMEM bound.
    assert not dispatch.uses_kvmajor(
        seqlen_q=1 << 20,
        seqlen_kv=1 << 20,
        head_dim=128,
        head_dim_v=128,
        causal=True,
        window_size=(-1, -1),
        softcap=0.0,
        interpret=False,
    )
