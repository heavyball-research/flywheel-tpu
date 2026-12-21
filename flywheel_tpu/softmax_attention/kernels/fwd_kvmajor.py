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

"""kv-major dense forward for head_dim <= 128; flash_attn_func runs it
where dispatch.uses_kvmajor says so.

The q-major kernels compute S = Q K^T and O += P V. At head_dim 128 the PV
product has only 128 output columns, so it fills half of a 256-wide MXU. This
kernel computes S^T = K Q^T (kv on sublanes, q on lanes) and O^T += V^T P^T:
the stationary MXU operand of the PV product is then a full (kv, q) tile of
P^T, and head_dim becomes the number of streamed rows.

Note (deepolar): the kv-major layout follows maxdiffusion's
custom_splash_attention.py (AI-Hypercomputer/maxdiffusion#392, from Yuyan
Peng's Wan 2.2 torchax kernel), and dropping the per-block running max
follows the fixed-m softmax of maxdiffusion#436/#477 and CLiS
(arXiv:2611.00444). Instead of their Cauchy-Schwarz bound, the softmax here
keeps FlyWheel's static anchor (the max of each query's first key chunk)
and its checked row sum: a kv block whose row sums exceed the overflow guard
is replayed from the state before the block with a raised anchor.
"""

import functools
import math

import jax
import jax.numpy as jnp
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from flywheel_tpu.softmax_attention.config import vmem_limit_bytes as default_vmem
from flywheel_tpu.softmax_attention.softmax import overflow_guard_threshold

LOG2E = math.log2(math.e)
# Note (deepolar): finite stand-in for -inf; exp2 of it minus any real anchor
# is exactly 0, and it never wins a max against a real score.
MASK = -1e30
# A row of at most this many tokens in one kv block takes a 128-key anchor
# and finishes in its block's step (see _kernel).
SHORT_ROW = 4096
# Note (deepolar): the causal grid's two int32 pair tables sit in SMEM next
# to the scalars Mosaic keeps there. Half of the 1 MiB a core has is the
# bound; a call over it raises, and dispatch keeps it on the q-major kernels
# (one query head of a 1M-token causal row on 2048 tiles is 131328 pairs).
SMEM_BYTES_PER_PAIR = 8
MAX_SCHEDULE_BYTES = 512 * 1024
NT_DIMS = (((1,), (1,)), ((), ()))  # a @ b^T
TN_DIMS = (((0,), (0,)), ((), ()))  # a^T @ b


def _kernel(
    qi_ref,
    kj_ref,
    q_ref,
    k_ref,
    v_ref,
    o_ref,
    qs_ref,
    anchor_ref,
    sum_ref,
    acc_ref,
    flag_ref,
    *,
    scale,
    compact,
    replay_rows,
    replay_lanes,
    bq,
    bkv,
    fkv,
    fin,
    q_len,
    kv_len,
    causal,
    guard,
    tau,
    short,
):
    if compact:
        # Note (deepolar): a causal grid walks only the live (query tile, kv
        # block) pairs listed in qi_ref / kj_ref; a grid over every pair spent
        # a step on each block above the diagonal. The tables hold one query
        # head's pairs, walked once per head of the group (grid axis 1), and
        # i is that head's tile, which is all q_start needs.
        t = pl.program_id(2)
        i, j = qi_ref[t], kj_ref[t]
    else:
        i, j = pl.program_id(1), pl.program_id(2)
    write = j % 2
    read = 1 - write
    q_start = (i * bq) % q_len  # token of the tile's first query lane
    kv_start = j * bkv
    last_block = (kv_len - 1) // bkv
    if causal:
        last_block = jnp.minimum(last_block, (q_start + bq - 1) // bkv)
    detect = 2.0**tau  # a row sum above this may hold a score past the guard

    def scores_wide(c):
        """(fkv, bq) scores of compute chunk c in one matmul."""
        # Note (deepolar): one matmul per fkv keys, sliced by fin for the
        # softmax, as CustomSplash does: the stationary q^T tiles then load
        # once per fkv keys instead of once per fin. 1-4% faster on v6e
        # (Wan 1.3B 23.70 -> 23.53 ms, causal 8K GQA 1.15 -> 1.10 ms).
        k = k_ref[pl.ds(c * fkv, fkv), :]
        return lax.dot_general(
            k, qs_ref[...], NT_DIMS, preferred_element_type=jnp.float32
        )

    def mask(s, off, masked):
        if not masked:
            return s
        kv_idx = kv_start + off + lax.broadcasted_iota(jnp.int32, s.shape, 0)
        ok = kv_idx < kv_len
        if causal:
            q_idx = q_start + lax.broadcasted_iota(jnp.int32, s.shape, 1)
            ok = jnp.logical_and(ok, kv_idx <= q_idx)
        return jnp.where(ok, s, MASK)

    @pl.when(j == 0)
    def _init():
        # Note (deepolar): q is scaled by softmax_scale * log2(e) once per
        # query tile here, so the wrapper does not spend a pass over q on it.
        qs_ref[...] = (q_ref[...].astype(jnp.float32) * scale).astype(
            qs_ref.dtype
        )
        # Note (deepolar): the anchor is each query's max over the first fin
        # keys, or the first 128 on a short row. Under causal masking key 0 is
        # visible to every query, so the anchor is always a real score and its
        # own term keeps row sum >= 1. This K Q^T is extra work, and on a
        # short row it is a large share: 32 heads, 1K causal on v6e, 56.1 us
        # with a 512-key anchor, 47.4 with 128 keys and the early finish
        # below, 51.4 with the early finish alone. Taking the anchor from the
        # first chunk's own scores instead made the softmax wait on that max
        # and saved nothing (55.3 us), and cost 20% at 1K non-causal.
        rows = min(128, fin) if short else fin
        s = lax.dot_general(
            k_ref[pl.ds(0, rows), :],
            qs_ref[...],
            NT_DIMS,
            preferred_element_type=jnp.float32,
        )
        s = mask(s, 0, True)
        anchor_ref[...] = jnp.broadcast_to(
            s.max(axis=0, keepdims=True), anchor_ref.shape
        )
        sum_ref[1] = jnp.zeros(sum_ref.shape[1:], jnp.float32)
        acc_ref[1] = jnp.zeros(acc_ref.shape[1:], jnp.float32)
        flag_ref[0] = 0

    def fixed_pass(masked):
        anchor = anchor_ref[0:1, :]
        row_sum = sum_ref[read, 0:1, :]
        acc = acc_ref[read]
        for c in range(bkv // fkv):
            wide = scores_wide(c)
            for sub in range(fkv // fin):
                s, off = wide[sub * fin : (sub + 1) * fin], c * fkv + sub * fin
                s = mask(s, off, masked)
                p = jnp.exp2(s - anchor)
                row_sum = row_sum + p.sum(axis=0, keepdims=True)
                v = v_ref[pl.ds(off, fin), :]
                acc = acc + lax.dot_general(
                    v,
                    p.astype(v.dtype),
                    TN_DIMS,
                    preferred_element_type=jnp.float32,
                )
        sum_ref[write, 0:1, :] = row_sum
        acc_ref[write] = acc
        return row_sum

    def diag_pass():
        # Note (deepolar): on the diagonal block (block_q == block_kv), kv
        # rows [off, off + fin) are invisible to the query lanes before off,
        # so each step scores only lanes [off, bq). The first step starts at
        # lane 0 and carries every lane over from the read slot.
        anchor = anchor_ref[0:1, :]
        for c in range(bkv // fkv):
            for sub in range(fkv // fin):
                off = c * fkv + sub * fin
                lo = off
                k = k_ref[pl.ds(off, fin), :]
                s = lax.dot_general(
                    k,
                    qs_ref[pl.ds(lo, bq - lo), :],
                    NT_DIMS,
                    preferred_element_type=jnp.float32,
                )
                kv_idx = (
                    kv_start + off + lax.broadcasted_iota(jnp.int32, s.shape, 0)
                )
                q_idx = (
                    q_start + lo + lax.broadcasted_iota(jnp.int32, s.shape, 1)
                )
                ok = jnp.logical_and(kv_idx <= q_idx, kv_idx < kv_len)
                s = jnp.where(ok, s, MASK)
                p = jnp.exp2(s - anchor[:, lo:])
                v = v_ref[pl.ds(off, fin), :]
                pv = lax.dot_general(
                    v,
                    p.astype(v.dtype),
                    TN_DIMS,
                    preferred_element_type=jnp.float32,
                )
                src = read if off == 0 else write
                sum_ref[write, 0:1, lo:] = sum_ref[src, 0:1, lo:] + p.sum(
                    axis=0, keepdims=True
                )
                acc_ref[write, :, lo:] = acc_ref[src, :, lo:] + pv
        return sum_ref[write, 0:1, :]

    def replay_pass(masked):
        # Note (deepolar): FlyWheel's guarded replay: rerun the block from
        # the state before it, raising a query's anchor only when its chunk
        # max passes it by more than tau, so every exp2 stays <= 2^tau. It
        # is rare, so it runs as a rolled loop over replay_rows keys and
        # replay_lanes queries at a time; replay_lanes divides block_q,
        # so the steps cover every query of the tile. Full-width f32
        # temporaries here took VMEM from the common path: at block_q 8192
        # that path ran 2.7x slower with the replay compiled in, even though
        # it never ran.
        sum_ref[write, 0:1, :] = sum_ref[read, 0:1, :]
        acc_ref[write] = acc_ref[read]
        lanes = replay_lanes
        rows_steps = bkv // replay_rows

        def step(t, carry):
            r, l = t % rows_steps, t // rows_steps
            off = pl.multiple_of(r * replay_rows, replay_rows)
            lo = pl.multiple_of(l * lanes, lanes)
            k = k_ref[pl.ds(off, replay_rows), :]
            s = lax.dot_general(
                k,
                qs_ref[pl.ds(lo, lanes), :],
                NT_DIMS,
                preferred_element_type=jnp.float32,
            )
            if masked:
                kv_idx = (
                    kv_start + off + lax.broadcasted_iota(jnp.int32, s.shape, 0)
                )
                ok = kv_idx < kv_len
                if causal:
                    q_idx = (
                        q_start
                        + lo
                        + lax.broadcasted_iota(jnp.int32, s.shape, 1)
                    )
                    ok = jnp.logical_and(ok, kv_idx <= q_idx)
                s = jnp.where(ok, s, MASK)
            anchor = anchor_ref[0:1, pl.ds(lo, lanes)]
            chunk_max = s.max(axis=0, keepdims=True)
            raised = jnp.where(chunk_max - anchor > tau, chunk_max, anchor)
            rescale = jnp.exp2(anchor - raised)
            p = jnp.exp2(s - raised)
            v = v_ref[pl.ds(off, replay_rows), :]
            pv = lax.dot_general(
                v,
                p.astype(v.dtype),
                TN_DIMS,
                preferred_element_type=jnp.float32,
            )
            sum_ref[write, 0:1, pl.ds(lo, lanes)] = rescale * sum_ref[
                write, 0:1, pl.ds(lo, lanes)
            ] + p.sum(axis=0, keepdims=True)
            acc_ref[write, :, pl.ds(lo, lanes)] = (
                rescale * acc_ref[write, :, pl.ds(lo, lanes)] + pv
            )
            anchor_ref[:, pl.ds(lo, lanes)] = jnp.broadcast_to(
                raised, (anchor_ref.shape[0], lanes)
            )
            return carry

        lax.fori_loop(0, rows_steps * (bq // lanes), step, 0)

    def finish():
        out = acc_ref[write] / sum_ref[write, 0:1, :]
        o_ref[...] = out.T.astype(o_ref.dtype)

    def run_block(masked, diagonal=False):
        row_sum = diag_pass() if diagonal else fixed_pass(masked)
        if guard:
            risk = jnp.logical_not(row_sum <= detect)
            flag_ref[0] = jnp.max(risk.astype(jnp.int32))
        if short:
            # Note (deepolar): a short row is one block, so it finishes in the
            # same step: before the guard's branch, where the finish overlaps
            # the check's reduction to a scalar, and again after a replay.
            # 32 heads on v6e: 1K causal 56.1 -> 51.4 us, 2K 122.1 -> 113.0;
            # at 8K it cost 5% (1052.6 -> 1103.5 us).
            finish()
        if guard:

            @pl.when(flag_ref[0] > 0)
            def _replay():
                replay_pass(True if diagonal else masked)
                if short:
                    finish()

    split_diagonal = causal and bq == bkv and bkv % fin == 0
    if split_diagonal:
        # With block_q == block_kv only the diagonal block crosses the
        # diagonal; the kv tail can still need a mask on other blocks.
        is_diag = j == q_start // bkv
        tail = kv_start + bkv > kv_len
        off_diag = jnp.logical_not(is_diag)
        pl.when(jnp.logical_and(off_diag, jnp.logical_not(tail)))(
            lambda: run_block(False)
        )
        pl.when(jnp.logical_and(off_diag, tail))(lambda: run_block(True))
        pl.when(is_diag)(lambda: run_block(True, diagonal=True))
    else:
        # A block needs masks when it holds the kv tail or crosses the
        # diagonal.
        needs_mask = kv_start + bkv > kv_len
        if causal:
            needs_mask = jnp.logical_or(
                needs_mask, kv_start + bkv - 1 > q_start
            )
        pl.when(jnp.logical_not(needs_mask))(lambda: run_block(False))
        pl.when(needs_mask)(lambda: run_block(True))

    if not short:
        pl.when(j == last_block)(finish)


def choose_tiles(sq, skv, d, causal, vmem, blocks=(None, None, None, None)):
    """(block_q, block_kv, block_kv_compute, block_kv_inner) of a call; a
    None entry of blocks takes the default."""
    block_q, block_kv, block_kv_compute, block_kv_inner = blocks
    # Note (deepolar): defaults are the fastest tiles measured on v6e by
    # kernel device time: long non-causal rows amortize the per-step cost
    # over wide query tiles, causal rows keep block_q == block_kv for the
    # diagonal split (one block per row up to 16K, below). A tile halves
    # while padding the sequence to it would add more than 1/16 (Wan 2.1 at
    # 480p, 32760 tokens: 8192 -> 4096).
    #
    # With 64 MiB of VMEM (v7x) the tiles shrink: at head_dim 128 a 8192
    # query tile ran 2.6x slower than 4096 (Wan 1.3B, 61.8 vs 23.4 ms;
    # head_dim 64 kept 8192), and a whole 16K causal row did not fit.
    small_vmem = vmem < 96 * 1024 * 1024
    wide_q = 4096 if small_vmem and d > 64 else 8192
    default = (2048, 2048, 512, 256) if causal else (wide_q, 2048, 1024, 512)

    def fit(n, tile):
        while tile > 128 and -(-n // tile) * tile * 16 > n * 17:
            tile //= 2
        return tile

    bq = block_q or fit(sq, default[0])
    bkv = block_kv or fit(skv, default[1])
    if causal and not (block_q or block_kv):
        bq = bkv = min(bq, bkv)
        # Note (deepolar): up to 16K tokens a causal row is one diagonal
        # block (one grid step per query head), which beat every multi-block
        # tiling on v6e: 32 heads, 4K 488 -> 329 us, 8K 1473 -> 1054 us,
        # 16K 4943 -> 4333 us. Larger diagonal blocks run out of VMEM, and
        # tiles over 2048 with several kv blocks per row ran 3-6x slower.
        # Short rows take 512-key softmax chunks (1K 66.8 -> 56.3 us).
        whole = -(-sq // 512) * 512 if sq > 512 else -(-sq // 128) * 128
        if whole <= (8192 if small_vmem else 16384):
            bq = bkv = whole
            default = default[:3] + ((512,) if whole <= 2048 else default[3:])
    fkv = min(block_kv_compute or default[2], bkv)
    fin = min(block_kv_inner or default[3], fkv)
    if bkv % fkv or fkv % fin:
        raise ValueError(f"{bkv=} {fkv=} {fin=} must nest.")
    return bq, bkv, fkv, fin


def live_pairs(sq_pad, skv, bq, bkv, causal):
    """The (query tile, kv block) pairs of one query head that hold a
    visible key, in grid order."""
    last = (skv - 1) // bkv
    return [
        (i, j)
        for i in range(sq_pad // bq)
        for j in range(
            1 + (min(last, (i * bq + bq - 1) // bkv) if causal else last)
        )
    ]


def replay_fragment(bq):
    """Query lanes per replay step: the widest of 2048 down to 128 that
    divides block_q, so the steps cover the whole query tile."""
    lanes = 2048
    while bq % lanes:
        lanes //= 2
    return lanes


def schedule_bytes(seqlen_q, seqlen_kv, head_dim, causal, vmem=None):
    """SMEM bytes of the causal pair tables of a call with the default
    tiles; 0 when the kernel runs the plain grid."""
    vmem = vmem or default_vmem()
    bq, bkv, _, _ = choose_tiles(seqlen_q, seqlen_kv, head_dim, causal, vmem)
    sq_pad = -(-seqlen_q // bq) * bq
    num_pairs = len(live_pairs(sq_pad, seqlen_kv, bq, bkv, causal))
    if num_pairs == (sq_pad // bq) * (1 + (seqlen_kv - 1) // bkv):
        return 0
    return num_pairs * SMEM_BYTES_PER_PAIR


@functools.partial(
    jax.jit,
    static_argnames=(
        "softmax_scale",
        "causal",
        "block_q",
        "block_kv",
        "block_kv_compute",
        "block_kv_inner",
        "guard",
        "vmem_limit_bytes",
        "interpret",
    ),
)
def kvmajor_attention(
    q,
    k,
    v,
    *,
    softmax_scale=None,
    causal=False,
    block_q=None,
    block_kv=None,
    block_kv_compute=None,
    block_kv_inner=None,
    guard=True,
    vmem_limit_bytes=None,
    interpret=False,
):
    """Head-major dense attention: q (B, Hq, Sq, D), k and v (B, Hkv, Skv, D),
    out (B, Hq, Sq, D). D <= 128; Hq % Hkv == 0; causal needs Sq == Skv.

    The query heads that share a KV head are stacked along the lane axis, so
    each kv tile serves group * block_q queries per load.
    """
    batch, hq, sq, d = q.shape
    _, hkv, skv, _ = k.shape
    if d > 128:
        raise ValueError(f"kv-major path is for head_dim <= 128, got {d}.")
    if hq % hkv:
        raise ValueError(f"{hq=} must be a multiple of {hkv=}.")
    if causal and sq != skv:
        raise ValueError(
            "causal kv-major attention needs seqlen_q == seqlen_k."
        )
    scale = 1.0 / math.sqrt(d) if softmax_scale is None else softmax_scale
    group = hq // hkv
    vmem = vmem_limit_bytes or default_vmem()
    bq, bkv, fkv, fin = choose_tiles(
        sq,
        skv,
        d,
        causal,
        vmem,
        (block_q, block_kv, block_kv_compute, block_kv_inner),
    )
    sq_pad = -(-sq // bq) * bq
    skv_pad = -(-skv // bkv) * bkv
    qs = jnp.pad(q, ((0, 0), (0, 0), (0, sq_pad - sq), (0, 0)))
    k = jnp.pad(k, ((0, 0), (0, 0), (0, skv_pad - skv), (0, 0)))
    v = jnp.pad(v, ((0, 0), (0, 0), (0, skv_pad - skv), (0, 0)))
    # Note (deepolar): the GQA heads of a kv head are consecutive query tiles
    # of one grid row. The index maps pick them from the head-major q, which
    # the kernel takes as it is: reshaping q to (B * Hkv, group * Sq, D)
    # here made XLA write the q projection in another layout and transpose
    # it (GQA 32:8, 4K: +0.26 ms in the projection, +0.04 ms copy).
    tiles_per_head = sq_pad // bq
    last = (skv - 1) // bkv
    pairs = live_pairs(sq_pad, skv, bq, bkv, causal)
    num_pairs = len(pairs)
    # Note (deepolar): the pair grid only when it skips steps: with every
    # pair live (one kv block per query tile) it measured 1.5x slower than
    # the plain grid on v6e (causal, 2K, GQA 24:8, batch 4). The tables list
    # one query head's pairs, which each head of the group walks in turn, so
    # their size does not grow with the group.
    compact = num_pairs < tiles_per_head * (last + 1)
    if compact and num_pairs * SMEM_BYTES_PER_PAIR > MAX_SCHEDULE_BYTES:
        raise ValueError(
            f"the kv-major schedule of {num_pairs} pairs takes more than"
            f" {MAX_SCHEDULE_BYTES} bytes of SMEM; check schedule_bytes first."
        )
    if not compact:
        pairs = [(0, 0)]
    qi = jnp.asarray([p[0] for p in pairs], jnp.int32)
    kj = jnp.asarray([p[1] for p in pairs], jnp.int32)

    kernel = functools.partial(
        _kernel,
        scale=scale * LOG2E,
        compact=compact,
        replay_rows=min(fin, 128),
        replay_lanes=replay_fragment(bq),
        bq=bq,
        bkv=bkv,
        fkv=fkv,
        fin=fin,
        q_len=sq_pad,
        kv_len=skv,
        causal=causal,
        guard=guard,
        tau=overflow_guard_threshold(skv),
        short=last == 0 and bq <= SHORT_ROW,
    )

    def q_block(b, i):
        """Block index in q (B, Hq, Sq, D) of query tile i of grid row b."""
        head = (b % hkv) * group + i // tiles_per_head
        return (b // hkv, head, i % tiles_per_head, 0)

    if compact:
        # Note (deepolar): the group as its own grid axis keeps the index
        # maps free of a division by num_pairs, which cost 0.3% at causal
        # 32K and 64K (GQA 32:8 on v6e).
        grid = (batch * hkv, group, num_pairs)
        semantics = ("parallel", "arbitrary", "arbitrary")

        def q_map(b, g, t, qi_ref, kj_ref):
            del kj_ref  # Unused.
            return q_block(b, g * tiles_per_head + qi_ref[t])

        def kv_map(b, g, t, qi_ref, kj_ref):
            del g, qi_ref  # Unused.
            return (b // hkv, b % hkv, kj_ref[t], 0)

    else:
        grid = (batch * hkv, group * tiles_per_head, last + 1)
        semantics = ("parallel", "parallel", "arbitrary")

        def q_map(b, i, j, qi_ref, kj_ref):
            del j, qi_ref, kj_ref  # Unused.
            return q_block(b, i)

        def kv_map(b, i, j, qi_ref, kj_ref):
            del i, qi_ref, kj_ref  # Unused.
            return (b // hkv, b % hkv, j, 0)

    grid_spec = pltpu.PrefetchScalarGridSpec(
        num_scalar_prefetch=2,
        grid=grid,
        in_specs=[
            pl.BlockSpec((None, None, bq, d), q_map),
            pl.BlockSpec((None, None, bkv, d), kv_map),
            pl.BlockSpec((None, None, bkv, d), kv_map),
        ],
        out_specs=pl.BlockSpec((None, None, bq, d), q_map),
        scratch_shapes=[
            pltpu.VMEM((bq, d), q.dtype),
            pltpu.VMEM((8, bq), jnp.float32),
            pltpu.VMEM((2, 8, bq), jnp.float32),
            pltpu.VMEM((2, d, bq), jnp.float32),
            pltpu.SMEM((1,), jnp.int32),
        ],
    )
    out = pl.pallas_call(
        kernel,
        grid_spec=grid_spec,
        out_shape=jax.ShapeDtypeStruct(qs.shape, q.dtype),
        name="flash_attn_kvmajor_fwd",
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=semantics,
            vmem_limit_bytes=vmem,
        ),
        interpret=interpret,
    )(qi, kj, qs, k, v)
    return out[:, :, :sq]
