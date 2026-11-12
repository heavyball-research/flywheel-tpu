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

"""Per-commit MLIR gate: snapshot the IR of every generated kernel.

A fixed set of representative configurations of every kernel package
(softmax attention, MLA, DSA, linear attention, MoE, top-k) is lowered
through the public API (jax.vjp of flash_attn_func for the backward, plus
the internal entry points listed below). Every tpu_custom_call the lowered
program reaches, TensorCore or SparseCore, has its serialized Mosaic module
decoded back to text, and the XLA program around the kernels (pads, schedule
tables, rotary gathers, masks) is kept as well. A commit that only moves code
must leave every file byte-identical.

    PYTHONPATH=. uv run --no-sync python scripts/mlir_snapshot.py dump \
        --out results/mlir_baseline
    PYTHONPATH=. uv run --no-sync python scripts/mlir_snapshot.py compare \
        --baseline results/mlir_baseline --out /tmp/mlir_candidate

dump writes, per configuration, <config>.mlir (its kernels) and
<config>.wrapper.mlir (the lowered program, each kernel's body replaced by
its call index), plus index.json: the environment, the source the snapshot
was taken from, and per configuration the label of every call (kernel_name
and the frontend attributes, i.e. kernel_metadata) and every tuned-table
lookup with its outcome (hit, miss, or rejected with the reason). dump
refuses a flywheel_tpu/ with uncommitted changes, so a baseline always names
a commit. compare dumps afresh into --out from any tree, then exits 1 if any
configuration's kernels, wrapper, labels or tuned lookups differ from
--baseline, printing what differs and the head of a unified diff (SSA value
names shown as %_, since one inserted op renumbers every later value).
compare --changed FILE also writes the configurations that differ, with
their api, as JSON: the TPU CI picks a pull request's tests from it.
Lowering only: no kernel runs, but the builds read the chip (tuned configs,
VMEM size, SparseCores), so it runs on a TPU host. A configuration that needs
MXU result accumulators (the union attention kernel) is skipped on a chip
without them, such as the v6e; the others lower there for that chip.

Each configuration lowers from cleared caches (jax.clear_caches() and every
functools cache in flywheel_tpu), so its IR and its tuned lookups do not
depend on the configurations lowered before it.

Normalization, i.e. everything a pure code move can change:
- MLIR locations are dropped (the modules are printed without debug info),
  and with them source file paths, line numbers, named scopes and the Python
  argument names of the kernel refs.
- Every symbol a Mosaic module defines (its kernel function, named after the
  pallas_call name or the Python kernel function, and its index-map functions)
  is renamed to @sym0, @sym1, ... in definition order, references included.
  A module named after its kernel function shares that function's symbol.
  The wrapper's module and private functions (named after jitted Python
  functions) are renamed the same way; @main keeps its name.
- The Mosaic ops' source locations that jax stores in the backend config
  (debug_locations) are dropped.
- kernel_name and the frontend attributes move from the IR files to
  index.json, so compare reports a relabeled kernel apart from a changed one.
A module text that still holds a loc( or a .py path after this raises.
Everything else is kept verbatim: op order, attributes and types, and per
call the operand and result types, the custom call attributes (layouts,
aliases, side effects) and the rest of the backend config. The wrapper
is not inlined, so wrapping a helper in jax.jit (or unwrapping one) shows up
as a wrapper difference.

Internal entry points (no public wrapper; a commit that moves them updates
the imports here): softmax_attention.prefill._flash_attn_func_pcp_causal_offset
(the runtime-offset kernel tpu-inference's PCP attention calls),
softmax_attention.page.write_kv_cache_pages, the pinned-config MLA kernels
softmax_attention.mla.kernels.{decode.mla_decode_pallas,
prefill.mla_prefill_pallas, cache_write.mla_cache_write_pallas}, the MoE
kernels moe.kernels.{sc_permute.sc_permute, combine.combine, sc_topk.sc_topk}
at shapes fused_moe does not reach, and
softmax_attention.dispatch.lookup / _warn_untuned_once, which the tuned
lookup record wraps.

Out of reach by construction: interpret=True (plain XLA, no
tpu_custom_call); the dense head_fold % 8 == 0 group lse copy, since a dense
head fold comes only from a tuned entry and no entry has return_lse; and
rotary_groups > 1 or a rotary batch other than 1, since prepare_rotary always
returns one shared table.
"""

import argparse
import base64
import dataclasses
import difflib
import functools
import hashlib
import importlib.metadata
import itertools
import json
import math
import os
import pathlib
import re
import subprocess
import sys
import time
import warnings
from collections.abc import Callable, Iterator
from typing import Any

import jax
import jax.numpy as jnp
from jax.experimental.pallas import tpu as pltpu
from jax.interpreters import mlir as jax_mlir
from jaxlib.mlir import ir, passmanager
from jaxlib.mosaic.python import tpu as mosaic_tpu

import flywheel_tpu
from flywheel_tpu import linear_attention, moe, topk
from flywheel_tpu.moe.kernels.combine import combine
from flywheel_tpu.moe.kernels.sc_permute import sc_permute
from flywheel_tpu.moe.kernels.sc_topk import sc_topk
from flywheel_tpu.softmax_attention import dispatch, prefill
from flywheel_tpu.softmax_attention.mla.cache_write import mla_cache_write
from flywheel_tpu.softmax_attention.mla.decode import (
    flash_mla_decode,
    mla_cache_shape,
)
from flywheel_tpu.softmax_attention.mla.kernels.cache_write import (
    mla_cache_write_pallas,
)
from flywheel_tpu.softmax_attention.mla.kernels.decode import (
    LATENT_DIM as MLA_LATENT_DIM,
    ROPE_DIM as MLA_ROPE_DIM,
    mla_decode_pallas,
)
from flywheel_tpu.softmax_attention.mla.kernels.prefill import (
    mla_prefill_pallas,
)
from flywheel_tpu.softmax_attention.mla.prefill import flash_mla_prefill

# Note: the page writer has no public wrapper.
from flywheel_tpu.softmax_attention.page import write_kv_cache_pages
from flywheel_tpu.sparse_attention.dsa import (
    attention as dsa_attention,
    cache_write as dsa_cache,
    index_cache_write as dsa_index_write,
    indexer as dsa_indexer,
    masked_dense as dsa_masked,
    sparse_mla as dsa_sparse,
)
from flywheel_tpu.sparse_attention.dsa.kernels.indexer import (
    INDEX_HEAD_DIM as DSA_INDEX_HEAD_DIM,
)
from flywheel_tpu.topk.kernels.sparse_core_topk import (
    TILE_COLUMNS as TOPK_TILE_COLUMNS,
)

FORMAT_VERSION = 2
INDEX_FILE = "index.json"
REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
PACKAGE_DIR = "flywheel_tpu"
BF16 = jnp.bfloat16
F32 = jnp.float32
I32 = jnp.int32
FP8_E4M3 = jnp.float8_e4m3fn
FP8_E5M2 = jnp.float8_e5m2
U8 = jnp.uint8
# A symbol reference: @bare_id or @"quoted".
SYMBOL_REF = re.compile(r'@(?:"((?:[^"\\]|\\.)*)"|([A-Za-z_][\w$.]*))')
# Source information that must not survive normalization.
SOURCE_LEAK = re.compile(r"\bloc\(|\.py\b")
# A call section header of a config file; a repeated call names its first.
CALL_HEADER = re.compile(
    r"// ===== call (\d+)(?:: identical to call (\d+))? ====="
)
# The backend config a wrapper's tpu_custom_call holds in place of its kernel.
CALL_MARKER = re.compile(r"call (\d+)")
# An SSA value other than a kernel argument, anonymized in printed diffs.
SSA_VALUE = re.compile(r"%(?!arg\d+\b)[\w$.\-]+")
# A tpu_custom_call attribute that is a label, not part of the kernel.
LABEL_ATTRIBUTES = ("kernel_name", "mhlo.frontend_attributes")
# The custom call's identity and its serialized kernel, rendered apart.
SKIPPED_ATTRIBUTES = ("call_target_name", "backend_config")
# JAX flags that change what a program lowers to.
LOWERING_FLAGS = (
    "jax_enable_x64",
    "jax_default_matmul_precision",
    "jax_numpy_dtype_promotion",
    "jax_use_shardy_partitioner",
    "jax_pallas_enable_debug_checks",
    "jax_mosaic_allow_hlo",
    "jax_enable_checks",
)
# Environment variables that change what a program lowers to.
LOWERING_ENV_VARS = (
    "LIBTPU_INIT_ARGS",
    "XLA_FLAGS",
    "GDN_PROFILE_SCOPES",
    "KDA_PROFILE_SCOPES",
)
# Outcome of every tuned-table lookup of the lowering in progress, by key.
TUNED_LOOKUPS: dict[str, str] = {}


@dataclasses.dataclass(frozen=True)
class Case:
    """One configuration: jax.jit(entry) lowered at arrays, with static bound.

    api names the entry point for index.json; static values bind as keyword
    arguments, arrays as abstract keyword arguments. A configuration that
    needs_mxu_accumulators lowers a kernel written with the explicit MXU
    pipeline wherever it runs, so only a chip with MXU result accumulators
    lowers it.
    """

    name: str
    api: str
    entry: Callable[..., Any]
    arrays: dict[str, jax.ShapeDtypeStruct]
    static: dict[str, Any]
    needs_mxu_accumulators: bool = False


@dataclasses.dataclass(frozen=True)
class KernelCall:
    """One tpu_custom_call: its labels and its normalized IR section."""

    labels: dict[str, str]
    section: str


@dataclasses.dataclass(frozen=True)
class Snapshot:
    """One configuration lowered: its kernel calls in execution order, the
    normalized wrapper program and its tuned lookups."""

    calls: list[KernelCall]
    wrapper: str
    tuned: dict[str, str]


def spec(shape: tuple[int, ...], dtype: Any = BF16) -> jax.ShapeDtypeStruct:
    return jax.ShapeDtypeStruct(shape, dtype)


def merged_pool(
    num_pages: int, page_size: int, kv_heads: int, head_dim: int, dtype: Any
) -> jax.ShapeDtypeStruct:
    """A merged paged KV pool: bf16 holds 2 * kv_heads rows per token, fp8
    rounds them up to a multiple of 4 (an odd head count gets a zero pad)."""
    if dtype == BF16:
        cache_heads = 2 * kv_heads
    else:
        cache_heads = -(-2 * kv_heads // 4) * 4
    return spec((num_pages, page_size, cache_heads, head_dim), dtype)


def head_major_qkv(
    batch: int,
    heads: int,
    kv_heads: int,
    seqlen_q: int,
    seqlen_k: int,
    head_dim: int,
    head_dim_v: int | None = None,
) -> dict[str, jax.ShapeDtypeStruct]:
    head_dim_v = head_dim if head_dim_v is None else head_dim_v
    return dict(
        q=spec((batch, heads, seqlen_q, head_dim)),
        k=spec((batch, kv_heads, seqlen_k, head_dim)),
        v=spec((batch, kv_heads, seqlen_k, head_dim_v)),
    )


def heads_outer_qkv(
    heads: int, kv_heads: int, batch: int, seqlen: int, head_dim: int
) -> dict[str, jax.ShapeDtypeStruct]:
    """Heads-outer operands: (nheads, batch, seqlen, head_dim)."""
    return dict(
        q=spec((heads, batch, seqlen, head_dim)),
        k=spec((kv_heads, batch, seqlen, head_dim)),
        v=spec((kv_heads, batch, seqlen, head_dim)),
    )


def token_major_qkv(
    batch: int, seqlen: int, heads: int, kv_heads: int, head_dim: int
) -> dict[str, jax.ShapeDtypeStruct]:
    """Token-major operands: (batch, seqlen, nheads * head_dim)."""
    return dict(
        q=spec((batch, seqlen, heads * head_dim)),
        k=spec((batch, seqlen, kv_heads * head_dim)),
        v=spec((batch, seqlen, kv_heads * head_dim)),
    )


def packed_qkv(
    heads: int, kv_heads: int, total: int, head_dim: int, num_seqs: int
) -> dict[str, jax.ShapeDtypeStruct]:
    return dict(
        q=spec((heads, total, head_dim)),
        k=spec((kv_heads, total, head_dim)),
        v=spec((kv_heads, total, head_dim)),
        cu_seqlens_q=spec((num_seqs + 1,), I32),
        cu_seqlens_k=spec((num_seqs + 1,), I32),
    )


def rotary_tables(seqlen: int, head_dim: int) -> dict[str, Any]:
    return dict(
        rotary_cos=spec((seqlen, head_dim // 2)),
        rotary_sin=spec((seqlen, head_dim // 2)),
    )


def sinks(heads: int) -> dict[str, jax.ShapeDtypeStruct]:
    return dict(learnable_sink=spec((heads,), F32))


def flash_attn_func_vjp(
    q: jax.Array, k: jax.Array, v: jax.Array, dout: jax.Array, **static: Any
) -> tuple[jax.Array, ...]:
    """(dq, dk, dv) of flash_attn_func at cotangent dout."""
    _, vjp_fn = jax.vjp(
        functools.partial(flywheel_tpu.flash_attn_func, **static), q, k, v
    )
    return vjp_fn(dout)


def dense_cases() -> list[Case]:
    """flash_attn_func forward configurations."""
    api = "flash_attn_func"
    entry = flywheel_tpu.flash_attn_func
    mha = head_major_qkv(2, 4, 4, 512, 512, 128)
    gqa = head_major_qkv(2, 8, 2, 512, 512, 128)
    long_mha = head_major_qkv(1, 4, 4, 1024, 1024, 128)
    rotary_gqa = head_major_qkv(1, 4, 2, 512, 512, 128) | rotary_tables(
        512, 128
    )
    return [
        Case("fwd_causal_mha_d128", api, entry, mha, dict(causal=True)),
        Case("fwd_causal_gqa_d128", api, entry, gqa, dict(causal=True)),
        Case("fwd_full_mha_d128", api, entry, mha, dict(causal=False)),
        # Note: q pads 100 -> 128 rows and the causal diagonal sits at 284.
        Case(
            "fwd_causal_rect_short_q",
            api,
            entry,
            head_major_qkv(1, 4, 4, 100, 384, 128),
            dict(causal=True),
        ),
        Case(
            "fwd_causal_mha_d64",
            api,
            entry,
            head_major_qkv(2, 4, 4, 512, 512, 64),
            dict(causal=True),
        ),
        # Note: 1024 flat heads of d64 at 512 hit the tuned table's seq_minor
        # layout with transposed PV and a 16-head fold.
        Case(
            "fwd_causal_mha_d64_tuned_seq_minor",
            api,
            entry,
            head_major_qkv(32, 32, 32, 512, 512, 64),
            dict(causal=True),
        ),
        # Note: 256 flat heads of d64 at 2048 hit seq_minor and transposed PV
        # with no head fold; Q and K rotate on that layout.
        Case(
            "fwd_causal_mha_d64_tuned_seq_minor_fold1_rotary",
            api,
            entry,
            head_major_qkv(8, 32, 32, 2048, 2048, 64) | rotary_tables(2048, 64),
            dict(causal=True),
        ),
        # Note: 512 flat heads of d128 at 512 hit a tuned 16-head fold.
        Case(
            "fwd_causal_mha_d128_tuned_fold",
            api,
            entry,
            head_major_qkv(16, 32, 32, 512, 512, 128),
            dict(causal=True),
        ),
        Case(
            "fwd_causal_gqa_d256",
            api,
            entry,
            head_major_qkv(1, 4, 2, 512, 512, 256),
            dict(causal=True),
        ),
        Case(
            "fwd_causal_mla_d192_v128",
            api,
            entry,
            head_major_qkv(1, 4, 4, 512, 512, 192, 128),
            dict(causal=True),
        ),
        Case(
            "fwd_causal_softcap",
            api,
            entry,
            mha,
            dict(causal=True, softcap=30.0),
        ),
        # Note: a left-bounded dense window runs the static band copies.
        Case(
            "fwd_window_band_causal",
            api,
            entry,
            long_mha,
            dict(causal=True, window_size=(256, -1)),
        ),
        Case(
            "fwd_window_band_two_sided",
            api,
            entry,
            long_mha,
            dict(window_size=(192, 64)),
        ),
        Case(
            "fwd_window_right_only",
            api,
            entry,
            long_mha,
            dict(window_size=(-1, 128)),
        ),
        # Note: the only window shape whose right bound is unbounded.
        Case(
            "fwd_window_left_only_full",
            api,
            entry,
            long_mha,
            dict(window_size=(256, -1)),
        ),
        Case(
            "fwd_causal_sink_gqa",
            api,
            entry,
            gqa | sinks(8),
            dict(causal=True),
        ),
        Case(
            "fwd_causal_sink_gqa_return_lse",
            api,
            entry,
            gqa | sinks(8),
            dict(causal=True, return_softmax_lse=True),
        ),
        Case(
            "fwd_causal_rotary_qk",
            api,
            entry,
            rotary_gqa,
            dict(causal=True),
        ),
        Case(
            "fwd_causal_rotary_q_only_interleaved",
            api,
            entry,
            rotary_gqa,
            dict(causal=True, rotary_k=False, rotary_interleaved=True),
        ),
        Case(
            "fwd_full_rotary_qk_interleaved_sink",
            api,
            entry,
            rotary_gqa | sinks(4),
            dict(rotary_interleaved=True),
        ),
        Case(
            "fwd_token_major_causal_gqa_d128",
            api,
            entry,
            token_major_qkv(2, 512, 8, 2, 128),
            dict(causal=True, token_major=True, head_dim=128),
        ),
        Case(
            "fwd_token_major_causal_mha_d64_paired",
            api,
            entry,
            token_major_qkv(2, 512, 4, 4, 64),
            dict(causal=True, token_major=True, head_dim=64),
        ),
        # Note: 16 heads of d128 per row at 512 hit a tuned 16-head lane fold;
        # Q and K rotate inside the fold.
        Case(
            "fwd_token_major_causal_mha_d128_tuned_fold16_rotary",
            api,
            entry,
            token_major_qkv(32, 512, 16, 16, 128) | rotary_tables(512, 128),
            dict(causal=True, token_major=True, head_dim=128),
        ),
        # Note: 32 heads of d64 per row at 1024 hit a tuned fold of 4 (two
        # lane tiles of paired heads) with 4 stages.
        Case(
            "fwd_token_major_full_mha_d64_tuned_fold4_stages4",
            api,
            entry,
            token_major_qkv(16, 1024, 32, 32, 64),
            dict(token_major=True, head_dim=64),
        ),
        Case(
            "fwd_token_major_window_softcap_sink_lse_gqa",
            api,
            entry,
            token_major_qkv(2, 512, 8, 2, 128) | sinks(8),
            dict(
                window_size=(128, 0),
                softcap=30.0,
                return_softmax_lse=True,
                token_major=True,
                head_dim=128,
            ),
        ),
        Case(
            "fwd_causal_return_lse",
            api,
            entry,
            mha,
            dict(causal=True, return_softmax_lse=True),
        ),
        Case(
            "fwd_heads_outer_causal",
            api,
            entry,
            heads_outer_qkv(4, 4, 2, 512, 128),
            dict(causal=True, heads_outer_fold=True),
        ),
        Case(
            "fwd_heads_outer_causal_rotary_q_only",
            api,
            entry,
            heads_outer_qkv(4, 4, 2, 512, 128) | rotary_tables(512, 128),
            dict(causal=True, rotary_k=False, heads_outer_fold=True),
        ),
        # Note: 3 q heads per kv head over 4 rows of 16K tokens hit a tuned
        # heads-outer GQA entry with 4 stages.
        Case(
            "fwd_heads_outer_gqa_d256_tuned_stages4_sink",
            api,
            entry,
            heads_outer_qkv(3, 1, 4, 16384, 256) | sinks(3),
            dict(causal=True, heads_outer_fold=True),
        ),
    ]


def runtime_offset_cases() -> list[Case]:
    """The PCP forward with a traced causal offset (the runtime-offset kernel
    tpu-inference calls); internal, so it is not reached from the API."""
    api = "_flash_attn_func_pcp_causal_offset"
    # pylint: disable-next=protected-access
    entry = prefill._flash_attn_func_pcp_causal_offset
    offset = dict(causal_offset=spec((), I32))
    return [
        Case(
            "fwd_pcp_runtime_offset_gqa_lse",
            api,
            entry,
            head_major_qkv(1, 8, 2, 512, 2048, 128) | offset,
            dict(return_softmax_lse=True),
        ),
        Case(
            "fwd_pcp_runtime_offset_heads_outer",
            api,
            entry,
            heads_outer_qkv(8, 2, 1, 512, 128)
            | dict(
                k=spec((2, 1, 2048, 128)),
                v=spec((2, 1, 2048, 128)),
            )
            | offset,
            dict(heads_outer_fold=True),
        ),
    ]


def backward_cases() -> list[Case]:
    """jax.vjp of flash_attn_func: the lse forward plus the backward kernels."""
    api = "jax.vjp(flash_attn_func)"
    entry = flash_attn_func_vjp

    def _with_dout(
        qkv: dict[str, jax.ShapeDtypeStruct],
    ) -> dict[str, jax.ShapeDtypeStruct]:
        q_shape = qkv["q"].shape
        if len(q_shape) == 4:
            dout_shape = (*q_shape[:-1], qkv["v"].shape[-1])
        else:
            dout_shape = q_shape
        return qkv | dict(dout=spec(dout_shape))

    return [
        # Note: GQA folds each kv head's q heads in the general kernel.
        Case(
            "bwd_causal_gqa_d128",
            api,
            entry,
            _with_dout(head_major_qkv(1, 8, 2, 512, 512, 128)),
            dict(causal=True),
        ),
        # Note: square MHA in one 512 block runs the single-block fold kernel.
        Case(
            "bwd_causal_mha_single_block_fold",
            api,
            entry,
            _with_dout(head_major_qkv(2, 4, 4, 512, 512, 128)),
            dict(causal=True),
        ),
        Case(
            "bwd_full_mha_single_block_fold",
            api,
            entry,
            _with_dout(head_major_qkv(2, 4, 4, 512, 512, 128)),
            dict(causal=False),
        ),
        # Note: two 1024 q blocks keep MHA on the unfolded general kernel.
        Case(
            "bwd_full_mha_multi_block",
            api,
            entry,
            _with_dout(head_major_qkv(1, 2, 2, 2048, 2048, 128)),
            dict(causal=False),
        ),
        # Note: 128 flat heads at 2048 hit a tuned entry with 2048 blocks.
        Case(
            "bwd_full_mha_tuned_block2048",
            api,
            entry,
            _with_dout(head_major_qkv(1, 128, 128, 2048, 2048, 128)),
            dict(causal=False),
        ),
        Case(
            "bwd_causal_rect_gqa",
            api,
            entry,
            _with_dout(head_major_qkv(1, 4, 2, 256, 512, 128)),
            dict(causal=True),
        ),
        # Note: seqlen_q > seqlen_k gives a negative causal offset: the
        # leading q rows see no key, so the backward guards their lse.
        Case(
            "bwd_causal_q_longer_than_kv",
            api,
            entry,
            _with_dout(head_major_qkv(1, 4, 4, 512, 256, 128)),
            dict(causal=True),
        ),
        Case(
            "bwd_causal_mla_d192_v128",
            api,
            entry,
            _with_dout(head_major_qkv(1, 4, 4, 512, 512, 192, 128)),
            dict(causal=True),
        ),
        # Note: an 8-head group's f32 dq at 16K tokens passes half the VMEM
        # limit, so the backward runs as two q-row chunks.
        Case(
            "bwd_causal_gqa_q_chunked",
            api,
            entry,
            _with_dout(head_major_qkv(1, 8, 1, 16384, 16384, 128)),
            dict(causal=True),
        ),
        Case(
            "bwd_token_major_causal_mha_d64_paired",
            api,
            entry,
            _with_dout(token_major_qkv(2, 512, 4, 4, 64)),
            dict(causal=True, token_major=True, head_dim=64),
        ),
        # Note: square token-major MHA in one block runs the folded kernel.
        Case(
            "bwd_token_major_causal_mha_d128_folded",
            api,
            entry,
            _with_dout(token_major_qkv(2, 512, 4, 4, 128)),
            dict(causal=True, token_major=True, head_dim=128),
        ),
        Case(
            "bwd_token_major_causal_gqa_d128",
            api,
            entry,
            _with_dout(token_major_qkv(2, 512, 8, 2, 128)),
            dict(causal=True, token_major=True, head_dim=128),
        ),
    ]


def varlen_cases() -> list[Case]:
    """flash_attn_varlen_func over packed and paged K/V."""
    api = "flash_attn_varlen_func"
    entry = flywheel_tpu.flash_attn_varlen_func
    packed_bounds = dict(max_seqlen_q=512, max_seqlen_k=512)
    gqa = packed_qkv(8, 2, 1000, 128, 4)
    token_major_gqa = dict(
        q=spec((1000, 8 * 128)),
        k=spec((1000, 2 * 128)),
        v=spec((1000, 2 * 128)),
        cu_seqlens_q=spec((5,), I32),
        cu_seqlens_k=spec((5,), I32),
    )
    # Note: paged sequences of up to 4 pages of 128 tokens, 300 packed q rows.
    paged_static = dict(
        v=None, cu_seqlens_k=None, max_seqlen_q=128, max_seqlen_k=512
    )

    def _paged(
        heads: int, kv_heads: int, dtype: Any
    ) -> dict[str, jax.ShapeDtypeStruct]:
        return dict(
            q=spec((heads, 300, 128)),
            k=merged_pool(12, 128, kv_heads, 128, dtype),
            cu_seqlens_q=spec((4,), I32),
            block_table=spec((3, 4), I32),
            seqused_k=spec((3,), I32),
        )

    fp8_static = dict(k_descale=0.5, v_descale=0.25)
    return [
        Case(
            "varlen_causal_gqa",
            api,
            entry,
            gqa,
            packed_bounds | dict(causal=True),
        ),
        # Note: 2048-token buckets split each kv block into 4 compute tiles,
        # so the per-sequence copy runs its dead-tile loop.
        Case(
            "varlen_causal_gqa_tile_loop",
            api,
            entry,
            packed_qkv(8, 2, 8192, 128, 4),
            dict(max_seqlen_q=2048, max_seqlen_k=2048, causal=True),
        ),
        Case(
            "varlen_causal_rotary_qk",
            api,
            entry,
            gqa | rotary_tables(512, 128),
            packed_bounds | dict(causal=True),
        ),
        Case(
            "varlen_causal_rotary_q_only",
            api,
            entry,
            gqa | rotary_tables(512, 128),
            packed_bounds | dict(causal=True, rotary_k=False),
        ),
        Case(
            "varlen_window_return_lse",
            api,
            entry,
            gqa,
            packed_bounds | dict(window_size=(128, 0), return_softmax_lse=True),
        ),
        # Note: 1024-token buckets give two compute tiles per kv block, the
        # first peeled, with no tile loop.
        Case(
            "varlen_window_lse_two_tiles",
            api,
            entry,
            packed_qkv(8, 2, 4096, 128, 4),
            dict(
                max_seqlen_q=1024,
                max_seqlen_k=1024,
                window_size=(256, 0),
                return_softmax_lse=True,
            ),
        ),
        Case(
            "varlen_window_left_only",
            api,
            entry,
            gqa,
            packed_bounds | dict(window_size=(128, -1)),
        ),
        # Note: MHA on square 512 blocks takes the varlen fold table's 8.
        Case(
            "varlen_causal_mha_head_fold",
            api,
            entry,
            packed_qkv(16, 16, 2048, 128, 4),
            packed_bounds | dict(causal=True),
        ),
        Case(
            "varlen_causal_mha_head_fold_return_lse",
            api,
            entry,
            packed_qkv(16, 16, 2048, 128, 4),
            packed_bounds | dict(causal=True, return_softmax_lse=True),
        ),
        Case(
            "varlen_token_major_causal_gqa",
            api,
            entry,
            token_major_gqa,
            packed_bounds | dict(causal=True, token_major=True, head_dim=128),
        ),
        Case(
            "varlen_token_major_window_lse_gqa",
            api,
            entry,
            token_major_gqa,
            packed_bounds
            | dict(
                window_size=(128, 0),
                return_softmax_lse=True,
                token_major=True,
                head_dim=128,
            ),
        ),
        Case(
            "varlen_full_sink_softcap",
            api,
            entry,
            gqa | sinks(8),
            packed_bounds | dict(softcap=30.0),
        ),
        Case(
            "varlen_paged_bf16_causal_gqa",
            api,
            entry,
            _paged(8, 2, BF16),
            paged_static | dict(causal=True),
        ),
        Case(
            "varlen_paged_fp8_e4m3_causal_gqa",
            api,
            entry,
            _paged(8, 2, FP8_E4M3),
            paged_static | fp8_static | dict(causal=True, nheads_k=2),
        ),
        # Note: 3 kv heads pad to 8 merged fp8 rows.
        Case(
            "varlen_paged_fp8_e5m2_causal_odd_kv_heads",
            api,
            entry,
            _paged(6, 3, FP8_E5M2),
            paged_static | fp8_static | dict(causal=True, nheads_k=3),
        ),
        Case(
            "varlen_paged_window_rotary_q_num_active",
            api,
            entry,
            _paged(8, 2, BF16)
            | rotary_tables(512, 128)
            | dict(num_active=spec((), I32)),
            paged_static
            | dict(causal=True, window_size=(256, 0), rotary_k=False),
        ),
        Case(
            "varlen_paged_window_left_only",
            api,
            entry,
            _paged(8, 2, BF16),
            paged_static | dict(window_size=(128, -1)),
        ),
        Case(
            "varlen_paged_full_mha_softcap_sink",
            api,
            entry,
            _paged(4, 4, BF16) | sinks(4),
            paged_static | dict(softcap=30.0),
        ),
        # Note: 2048-token kv buckets stage 1024-token blocks of two compute
        # tiles; GQA 8:2 with sinks folds 4 q heads into each lse row.
        Case(
            "varlen_paged_causal_gqa_sink_lse_two_tiles",
            api,
            entry,
            dict(
                q=spec((8, 1024, 128)),
                k=merged_pool(64, 128, 2, 128, BF16),
                cu_seqlens_q=spec((4,), I32),
                block_table=spec((3, 16), I32),
                seqused_k=spec((3,), I32),
            )
            | sinks(8),
            dict(
                v=None,
                cu_seqlens_k=None,
                max_seqlen_q=512,
                max_seqlen_k=2048,
                causal=True,
                return_softmax_lse=True,
            ),
        ),
    ]


def kvcache_cases() -> list[Case]:
    """flash_attn_with_kvcache: decode, verify windows and packed appends."""
    api = "flash_attn_with_kvcache"
    entry = flywheel_tpu.flash_attn_with_kvcache
    decode_q = spec((4, 1, 8, 128))
    contiguous_gqa = dict(
        q=decode_q,
        k_cache=spec((4, 1024, 2, 128)),
        v_cache=spec((4, 1024, 2, 128)),
        cache_seqlens=spec((4,), I32),
    )
    fp8_static = dict(k_descale=0.5, v_descale=0.25)

    def _paged(
        q_shape: tuple[int, ...],
        dtype: Any,
        num_seqs: int = 4,
        kv_heads: int = 2,
    ) -> dict[str, jax.ShapeDtypeStruct]:
        return dict(
            q=spec(q_shape),
            k_cache=merged_pool(32, 128, kv_heads, 128, dtype),
            block_table=spec((num_seqs, 8), I32),
            cache_seqlens=spec((num_seqs,), I32),
        )

    def _new_kv(
        shape: tuple[int, ...], dtype: Any = BF16
    ) -> dict[str, jax.ShapeDtypeStruct]:
        return dict(k=spec(shape, dtype), v=spec(shape, dtype))

    return [
        Case(
            "kvcache_decode_contiguous_gqa",
            api,
            entry,
            contiguous_gqa,
            {},
        ),
        # Note: one kv head takes the head-major MQA view of the cache.
        Case(
            "kvcache_decode_contiguous_mqa_append",
            api,
            entry,
            dict(
                q=decode_q,
                k_cache=spec((4, 1024, 1, 128)),
                v_cache=spec((4, 1024, 1, 128)),
                cache_seqlens=spec((4,), I32),
            )
            | _new_kv((4, 1, 1, 128)),
            {},
        ),
        Case(
            "kvcache_decode_contiguous_window_lse",
            api,
            entry,
            contiguous_gqa,
            dict(window_size=(256, -1), return_softmax_lse=True),
        ),
        # Note: the tuned entry stages 2048 tokens in two 1024 compute tiles
        # over 4 stages, and the append writes the token-major cache in place.
        Case(
            "kvcache_decode_contiguous_mha_d256_append_tuned",
            api,
            entry,
            dict(
                q=spec((128, 1, 8, 256)),
                k_cache=spec((128, 2048, 8, 256)),
                v_cache=spec((128, 2048, 8, 256)),
                cache_seqlens=spec((128,), I32),
            )
            | _new_kv((128, 1, 8, 256)),
            {},
        ),
        # Note: 8 q heads per kv head load each kv head on its own.
        Case(
            "kvcache_decode_contiguous_gqa16x2_sink_lse",
            api,
            entry,
            dict(
                q=spec((4, 1, 16, 128)),
                k_cache=spec((4, 1024, 2, 128)),
                v_cache=spec((4, 1024, 2, 128)),
                cache_seqlens=spec((4,), I32),
            )
            | sinks(16),
            dict(return_softmax_lse=True),
        ),
        Case(
            "kvcache_decode_contiguous_gqa_d64",
            api,
            entry,
            dict(
                q=spec((4, 1, 8, 64)),
                k_cache=spec((4, 1024, 2, 64)),
                v_cache=spec((4, 1024, 2, 64)),
                cache_seqlens=spec((4,), I32),
            ),
            {},
        ),
        Case(
            "kvcache_decode_paged_bf16_append",
            api,
            entry,
            _paged((4, 1, 8, 128), BF16) | _new_kv((4, 1, 2, 128)),
            dict(v_cache=None),
        ),
        Case(
            "kvcache_decode_paged_fp8_e4m3",
            api,
            entry,
            _paged((4, 1, 8, 128), FP8_E4M3),
            dict(v_cache=None, nheads_k=2) | fp8_static,
        ),
        # Note: 2 q heads per odd kv head leave the fp8 pair-word fragment.
        Case(
            "kvcache_decode_paged_fp8_e5m2_odd_kv_heads_append",
            api,
            entry,
            _paged((4, 1, 6, 128), FP8_E5M2, kv_heads=3)
            | _new_kv((4, 1, 3, 128), FP8_E5M2),
            dict(v_cache=None, nheads_k=3) | fp8_static,
        ),
        # Note: 384-token pages give 768-token blocks of two 384 compute
        # tiles, so a left window starts mid-block.
        Case(
            "kvcache_decode_paged_page384_d256_window_lse",
            api,
            entry,
            dict(
                q=spec((4, 1, 8, 256)),
                k_cache=merged_pool(16, 384, 2, 256, BF16),
                block_table=spec((4, 4), I32),
                cache_seqlens=spec((4,), I32),
            )
            | _new_kv((4, 1, 2, 256)),
            dict(v_cache=None, window_size=(512, -1), return_softmax_lse=True),
        ),
        Case(
            "kvcache_decode_paged_softcap",
            api,
            entry,
            _paged((4, 1, 8, 128), BF16),
            dict(v_cache=None, softcap=30.0),
        ),
        Case(
            "kvcache_decode_paged_sink",
            api,
            entry,
            _paged((4, 1, 8, 128), BF16) | sinks(8),
            dict(v_cache=None),
        ),
        # Note: 4 tokens of 4 q heads per kv head fold into the decode kernel,
        # after the ragged append writes the window.
        Case(
            "kvcache_verify_window_append_causal",
            api,
            entry,
            _paged((4, 4, 8, 128), BF16)
            | _new_kv((4, 4, 2, 128))
            | dict(num_active=spec((), I32)),
            dict(v_cache=None, causal=True, return_softmax_lse=True),
        ),
        Case(
            "kvcache_verify_window_append_full",
            api,
            entry,
            _paged((4, 4, 8, 128), BF16) | _new_kv((4, 4, 2, 128)),
            dict(v_cache=None),
        ),
        Case(
            "kvcache_varlen_append_causal",
            api,
            entry,
            _paged((300, 8, 128), BF16, num_seqs=3)
            | _new_kv((300, 2, 128))
            | dict(cu_seqlens_q=spec((4,), I32)),
            dict(v_cache=None, causal=True, max_seqlen_q=128),
        ),
        Case(
            "kvcache_varlen_append_fp8_e4m3_causal",
            api,
            entry,
            _paged((300, 8, 128), FP8_E4M3, num_seqs=3)
            | _new_kv((300, 2, 128), FP8_E4M3)
            | dict(cu_seqlens_q=spec((4,), I32)),
            dict(v_cache=None, causal=True, max_seqlen_q=128, nheads_k=2)
            | fp8_static,
        ),
        # Note: a left window keeps a multi-token call off the decode kernel.
        Case(
            "kvcache_multitoken_window_fp8_e4m3",
            api,
            entry,
            _paged((2, 64, 8, 128), FP8_E4M3, num_seqs=2),
            dict(
                v_cache=None,
                causal=True,
                window_size=(128, -1),
                nheads_k=2,
            )
            | fp8_static,
        ),
    ]


def kv_write_cases() -> list[Case]:
    """write_kv_cache_pages, the host-sliced page writer."""
    api = "write_kv_cache_pages"

    def _write(kv_heads: int, dtype: Any) -> dict[str, jax.ShapeDtypeStruct]:
        return dict(
            k=spec((300, kv_heads, 128), dtype),
            v=spec((300, kv_heads, 128), dtype),
            kv_cache=merged_pool(6, 128, kv_heads, 128, dtype),
            slices=spec((3, 8), I32),
            num_slices=spec((1,), I32),
        )

    return [
        Case("kv_write_bf16", api, write_kv_cache_pages, _write(2, BF16), {}),
        Case(
            "kv_write_fp8_e4m3_odd_kv_heads",
            api,
            write_kv_cache_pages,
            _write(3, FP8_E4M3),
            {},
        ),
    ]


def linear_attention_case(
    name: str,
    kernel: str,
    *,
    replay_dtype: Any = None,
    num_spec_tokens: int = 0,
    has_conv_bias: bool = True,
    **static: Any,
) -> Case:
    """A fused conv1d GDN / KDA call over 256 tokens of 4 sequences.

    Both kernels of a call are always emitted: the BATCHED decode segment
    and the PER_SEQ prefill / mixed segment.
    """
    n_kq, n_v, d_k, d_v, kernel_size = 2, 4, 128, 128, 4
    num_tokens, num_seqs = 256, 4
    replay_window = 16
    dim = n_kq * d_k * 2 + n_v * d_v
    num_slots = 1 + num_seqs * (num_spec_tokens + 1)
    is_kda = kernel == "kda"
    # Note: KDA gates per key channel, GDN per value head.
    gate_width = n_v * d_k if is_kda else n_v
    arrays = dict(
        qkv=spec((num_tokens, dim)),
        b=spec((num_tokens, n_v)),
        conv_state=spec((num_slots, kernel_size - 1, dim), F32),
        conv_weight=spec((dim, 1, kernel_size), F32),
        a_log=spec((n_v,), F32),
        dt_bias=spec((gate_width,), F32),
        query_start_loc=spec((num_seqs + 1,), I32),
        state_indices=spec((num_seqs,), I32),
        distribution=spec((3,), I32),
        seq_lens=spec((num_seqs,), I32),
        read_state_indices=spec((num_seqs,), I32),
    )
    arrays["g" if is_kda else "a"] = spec((num_tokens, gate_width))
    static = dict(
        n_kq=n_kq,
        n_v=n_v,
        d_k=d_k,
        d_v=d_v,
        kernel_size=kernel_size,
        num_spec_tokens=num_spec_tokens,
        **static,
    )
    if has_conv_bias:
        arrays["conv_bias"] = spec((dim,), F32)
    else:
        static["conv_bias"] = None
    if num_spec_tokens:
        arrays["read_offsets"] = spec((num_seqs,), I32)
    if replay_dtype is None:
        arrays["recurrent_state"] = spec((num_slots, n_v, d_k, d_v), F32)
        api = f"fused_conv1d_{kernel}"
    else:
        # Note: the replay layouts as replay_layout(n_kq, n_v, d_k, d_v) gives
        # them: GDN pads its per-head gate row to a whole lane tile.
        gate_dim = n_v * d_k if is_kda else -(-n_v // 128) * 128
        arrays |= dict(
            recurrent_state=spec((num_slots, 2, n_v, d_k // 2, d_v), I32),
            replay_state=spec(
                (num_slots, replay_window, n_v * d_v + n_kq * d_k),
                replay_dtype,
            ),
            replay_gates=spec((num_slots, replay_window, gate_dim), F32),
            replay_lens=spec((num_seqs,), I32),
        )
        static["replay_window"] = replay_window
        api = f"fused_conv1d_{kernel}_replay"
    return Case(name, api, getattr(linear_attention, api), arrays, static)


def linear_attention_cases() -> list[Case]:
    bf16_precision = dict(compute_precision=jnp.dtype(BF16))
    return [
        linear_attention_case("gdn_prefill_decode", "gdn"),
        linear_attention_case(
            "gdn_prefill_decode_bf16_precision", "gdn", **bf16_precision
        ),
        # Note: split_out_heads changes the kernel's output stage, which no
        # other configuration reaches.
        linear_attention_case(
            "gdn_prefill_decode_split_out_heads", "gdn", split_out_heads=True
        ),
        linear_attention_case(
            "gdn_spec_tokens_no_conv_bias",
            "gdn",
            num_spec_tokens=3,
            has_conv_bias=False,
        ),
        linear_attention_case("gdn_replay_f32", "gdn", replay_dtype=F32),
        linear_attention_case("gdn_replay_bf16", "gdn", replay_dtype=BF16),
        # Note: verify windows with replay checkpoints are a kernel of their
        # own, its replay ring sized by num_spec_tokens.
        linear_attention_case(
            "gdn_replay_spec_tokens_bf16",
            "gdn",
            replay_dtype=BF16,
            num_spec_tokens=3,
        ),
        linear_attention_case("kda_prefill_decode", "kda"),
        linear_attention_case(
            "kda_prefill_decode_bf16_precision_no_zero_init",
            "kda",
            zero_initialize_out=False,
            **bf16_precision,
        ),
        linear_attention_case(
            "kda_spec_tokens_lower_bound_beta_activated",
            "kda",
            num_spec_tokens=3,
            lower_bound=-5.0,
            beta_is_activated=True,
        ),
        linear_attention_case("kda_replay_f32", "kda", replay_dtype=F32),
        linear_attention_case("kda_replay_bf16", "kda", replay_dtype=BF16),
        linear_attention_case(
            "kda_replay_spec_tokens_f32",
            "kda",
            replay_dtype=F32,
            num_spec_tokens=3,
        ),
    ]


def topk_cases() -> list[Case]:
    """The SparseCore top-k: one kernel body, built per score layout (rows,
    bf16 row pairs, flat), output transform, row lengths, and whether a row
    is split across subcores (fewer rows than the chip's 32 workers)."""
    flat_k = 2048
    flat_stride = 10 * flat_k + 1024
    long_stride = 64 * flat_k

    def _scores(rows: int, columns: int, dtype: Any = F32) -> dict[str, Any]:
        return dict(scores=spec((rows, columns), dtype))

    def _flat(rows: int, stride: int) -> dict[str, Any]:
        columns = stride // TOPK_TILE_COLUMNS
        return dict(scores=spec((rows, columns, TOPK_TILE_COLUMNS), F32))

    def _lengths(rows: int) -> dict[str, Any]:
        return dict(row_lengths=spec((rows,), I32))

    def _offsets(rows: int) -> dict[str, Any]:
        return dict(offsets=spec((rows,), I32))

    def _paged(
        rows: int,
        columns: int,
        page_size: int,
        num_batches: int | None = None,
        dtype: Any = F32,
    ) -> dict[str, Any]:
        # Note: without row_to_batch, row t reads page table row t.
        num_pages = -(-columns // page_size)
        arrays = _scores(rows, columns, dtype) | _lengths(rows)
        arrays["page_table"] = spec((num_batches or rows, num_pages), I32)
        if num_batches is not None:
            arrays["row_to_batch"] = spec((rows,), I32)
        return arrays

    top_k = topk.top_k
    ragged = topk.top_k_ragged_transform
    page_table = topk.top_k_page_table_transform
    return [
        Case(
            "topk_rows_single_row_k1",
            "top_k",
            top_k,
            _scores(1, 151936),
            dict(k=1),
        ),
        Case(
            "topk_rows_k2048",
            "top_k",
            top_k,
            _scores(40, 32768),
            dict(k=2048),
        ),
        Case(
            "topk_rows_lengths",
            "top_k",
            top_k,
            _scores(5, 20480) | _lengths(5),
            dict(k=64),
        ),
        Case(
            "topk_rows_lengths_long",
            "top_k",
            top_k,
            _scores(40, 65536) | _lengths(40),
            dict(k=2048),
        ),
        # Note: bf16 with an odd row count widens to f32 rows.
        Case(
            "topk_rows_bf16_odd_lengths",
            "top_k",
            top_k,
            _scores(33, 9000, BF16) | _lengths(33),
            dict(k=300),
        ),
        Case(
            "topk_rows_k_past_columns",
            "top_k",
            top_k,
            _scores(4, 300) | _lengths(4),
            dict(k=512),
        ),
        Case(
            "topk_rows_return_values",
            "top_k",
            top_k,
            _scores(5, 20480) | _lengths(5),
            dict(k=64, return_values=True),
        ),
        Case(
            "topk_row_pairs_bf16",
            "top_k",
            top_k,
            _scores(40, 32768, BF16),
            dict(k=2048),
        ),
        Case(
            "topk_row_pairs_bf16_lengths",
            "top_k",
            top_k,
            _scores(40, 32768, BF16) | _lengths(40),
            dict(k=2048),
        ),
        Case(
            "topk_flat",
            "top_k",
            top_k,
            _flat(40, long_stride),
            dict(k=flat_k),
        ),
        Case(
            "topk_flat_lengths_split",
            "top_k",
            top_k,
            _flat(17, flat_stride) | _lengths(17),
            dict(k=flat_k),
        ),
        Case(
            "topk_flat_lengths_long",
            "top_k",
            top_k,
            _flat(40, long_stride) | _lengths(40),
            dict(k=flat_k),
        ),
        Case(
            "topk_flat_single_row",
            "top_k",
            top_k,
            _flat(1, long_stride) | _lengths(1),
            dict(k=flat_k),
        ),
        # Note: more rows than one subcore holds lengths for, so the lengths
        # load in blocks.
        Case(
            "topk_flat_many_rows",
            "top_k",
            top_k,
            _flat(32768, 3072) | _lengths(32768),
            dict(k=flat_k),
        ),
        Case(
            "topk_ragged",
            "top_k_ragged_transform",
            ragged,
            _scores(3, 5000) | _lengths(3) | _offsets(3),
            dict(k=50),
        ),
        Case(
            "topk_ragged_bf16_row_pairs",
            "top_k_ragged_transform",
            ragged,
            _scores(4, 5000, BF16) | _lengths(4) | _offsets(4),
            dict(k=50),
        ),
        # Note: a page table row longer than the candidate list, so it is
        # read from the flat table.
        Case(
            "topk_page_table_flat_row_to_batch",
            "top_k_page_table_transform",
            page_table,
            _paged(8, 32768, 1, num_batches=4),
            dict(k=64, page_size=1),
        ),
        Case(
            "topk_page_table_page16",
            "top_k_page_table_transform",
            page_table,
            _paged(3, 5000, 16),
            dict(k=50, page_size=16),
        ),
        Case(
            "topk_page_table_bf16_row_pairs",
            "top_k_page_table_transform",
            page_table,
            _paged(4, 5000, 16, dtype=BF16),
            dict(k=50, page_size=16),
        ),
    ]


def fused_moe_prepared(
    hidden_states: jax.Array,
    topk_weights: jax.Array,
    topk_ids: jax.Array,
    w_gate: jax.Array,
    w_up: jax.Array,
    w2: jax.Array,
    **static: Any,
) -> jax.Array:
    """fused_moe on the weights prepare_expert_weights builds."""
    w1, w2 = moe.prepare_expert_weights(w_gate, w_up, w2)
    return moe.fused_moe(
        hidden_states, topk_weights, topk_ids, w1, w2, **static
    )


def moe_case(
    name: str,
    api: str,
    tokens: int,
    hidden: int,
    intermediate: int,
    experts: int,
    top_k: int,
    **static: Any,
) -> Case:
    """A routed MoE layer, w1 and w2 as prepare_expert_weights returns them
    (intermediate padded to 128) except for fused_moe_prepared, which builds
    them from the unpadded weights."""
    padded = -(-intermediate // 128) * 128
    arrays = dict(hidden_states=spec((tokens, hidden)))
    if api == "fused_moe_softmax_topk":
        arrays["router_logits"] = spec((tokens, experts))
        static["top_k"] = top_k
    else:
        arrays["topk_weights"] = spec((tokens, top_k), F32)
        arrays["topk_ids"] = spec((tokens, top_k), I32)
    if api == "fused_moe_prepared":
        arrays |= dict(
            w_gate=spec((experts, hidden, intermediate)),
            w_up=spec((experts, hidden, intermediate)),
            w2=spec((experts, intermediate, hidden)),
        )
        entry = fused_moe_prepared
    else:
        arrays |= dict(
            w1=spec((experts, hidden, 2 * padded)),
            w2=spec((experts, padded, hidden)),
        )
        entry = getattr(moe, api)
    return Case(name, api, entry, arrays, static)


def moe_cases() -> list[Case]:
    """fused_moe, fused_moe_softmax_topk and the kernels behind them.

    On v7x every fused_moe reaches sc_permute and the fused MLP; the combine
    is the TensorCore kernel at a few tokens and sc_combine from a few
    hundred; the routing is sc_topk from tokens * experts >= 2048 * 128, XLA
    below. The direct kernel calls reach shapes fused_moe does not.
    """
    fused = "fused_moe"
    prepared = "fused_moe_prepared"
    routed = "fused_moe_softmax_topk"
    num_pairs = 65536 * 8
    return [
        moe_case("moe_tc_combine", fused, 3, 2048, 768, 128, 8),
        moe_case("moe_sc_combine", fused, 777, 2048, 768, 128, 8),
        moe_case("moe_prepared_tc_combine", prepared, 3, 2048, 192, 128, 8),
        moe_case("moe_prepared_pad_96", prepared, 777, 2048, 96, 128, 8),
        # Note: top_k 10 gathers 8 tokens per indirect DMA, not 16.
        moe_case("moe_top_k10_e512", fused, 256, 2048, 512, 512, 10),
        # Note: two whole experts do not fit VMEM, so the weights stream in
        # column blocks.
        moe_case("moe_wide_h7168", fused, 512, 7168, 2048, 8, 8),
        moe_case("moe_wide_h4096_top_k2", fused, 64, 4096, 1792, 8, 2),
        moe_case("moe_gelu", fused, 777, 2048, 768, 128, 8, activation="gelu"),
        moe_case(
            "moe_no_tail_bucket",
            fused,
            777,
            2048,
            768,
            128,
            8,
            tail_bucket=False,
        ),
        moe_case(
            "moe_weight_blocks",
            fused,
            777,
            2048,
            768,
            128,
            8,
            weight_block_columns=256,
        ),
        moe_case(
            "moe_weight_block_segments",
            fused,
            777,
            2048,
            768,
            128,
            8,
            weight_block_columns=256,
            weight_block_segment_rows=128,
        ),
        # Note: 3 weight blocks of 256 columns match 3 row segments of 128.
        moe_case(
            "moe_gather_pipeline",
            fused,
            777,
            2048,
            768,
            128,
            8,
            weight_block_columns=256,
            tile_m=384,
            gather_pipeline_rows=128,
        ),
        moe_case(
            "moe_no_prefetch",
            fused,
            777,
            2048,
            192,
            128,
            8,
            pipeline_depths=moe.PipelineDepths(
                lhs_depth=2,
                lhs_ahead=0,
                w1_depth=1,
                w1_ahead=0,
                w2_depth=1,
                w2_ahead=0,
                out_depth=1,
            ),
        ),
        moe_case("moe_routed_xla_top_k", routed, 777, 2048, 768, 128, 8),
        moe_case("moe_routed_sc_top_k", routed, 4096, 2048, 768, 128, 8),
        # Note: 512 experts over 4096 tokens pair the rows of a word.
        moe_case(
            "moe_routed_sc_top_k_paired", routed, 4096, 2048, 512, 512, 10
        ),
        # Note: more pairs than one block per subcore.
        Case(
            "moe_sc_permute_blocks",
            "sc_permute",
            sc_permute,
            dict(
                topk_ids=spec((num_pairs,), I32),
                topk_weights=spec((num_pairs,), F32),
            ),
            dict(num_experts=128, top_k=8),
        ),
        Case(
            "moe_tc_combine_tiles",
            "combine",
            combine,
            dict(src=spec((6272, 2, 1024)), inv_perm=spec((6272,), I32)),
            dict(top_k=8, num_tokens=777),
        ),
        # Note: wide rows halve the token tile until it fits VMEM.
        Case(
            "moe_tc_combine_wide",
            "combine",
            combine,
            dict(src=spec((4096, 2, 3584)), inv_perm=spec((4096,), I32)),
            dict(top_k=8, num_tokens=512),
        ),
        # Note: 777 tokens and 100 experts both pad.
        Case(
            "moe_sc_top_k_padded",
            "sc_topk",
            sc_topk,
            dict(router_logits=spec((777, 100))),
            dict(top_k=8),
        ),
    ]


MLA_SM_SCALE = (MLA_LATENT_DIM + MLA_ROPE_DIM) ** -0.5


def mla_paged(
    batch: int, pages_per_seq: int, page_size: int, dtype: Any
) -> dict[str, jax.ShapeDtypeStruct]:
    """The latent cache in MLA v2's word layout, each request owning
    pages_per_seq pages of it."""
    num_pages = batch * pages_per_seq
    return dict(
        kv_cache=spec(mla_cache_shape(num_pages, page_size, dtype), dtype),
        kv_lens=spec((batch,), I32),
        block_table=spec((batch, pages_per_seq), I32),
    )


def mla_kv_scale(dtype: Any) -> dict[str, jax.ShapeDtypeStruct]:
    return {} if dtype == BF16 else dict(kv_scale=spec((), F32))


def mla_decode_arrays(
    batch: int,
    query_tokens: int,
    heads: int,
    pages_per_seq: int,
    page_size: int,
    dtype: Any = BF16,
) -> dict[str, jax.ShapeDtypeStruct]:
    return (
        dict(
            q_nope=spec((batch, query_tokens, heads, MLA_LATENT_DIM)),
            q_pe=spec((batch, query_tokens, heads, MLA_ROPE_DIM)),
            new_kv_c=spec((batch, query_tokens, MLA_LATENT_DIM), dtype),
            new_k_pe=spec((batch, query_tokens, MLA_ROPE_DIM), dtype),
        )
        | mla_paged(batch, pages_per_seq, page_size, dtype)
        | mla_kv_scale(dtype)
    )


def mla_prefill_arrays(
    tokens: int,
    batch: int,
    heads: int,
    pages_per_seq: int,
    page_size: int,
    dtype: Any = BF16,
) -> dict[str, jax.ShapeDtypeStruct]:
    return (
        dict(
            q_nope=spec((tokens, heads, MLA_LATENT_DIM)),
            q_pe=spec((tokens, heads, MLA_ROPE_DIM)),
            cu_q_lens=spec((batch + 1,), I32),
        )
        | mla_paged(batch, pages_per_seq, page_size, dtype)
        | mla_kv_scale(dtype)
    )


def mla_write_arrays(
    tokens: int, batch: int, pages_per_seq: int, page_size: int, dtype: Any
) -> dict[str, jax.ShapeDtypeStruct]:
    return dict(
        new_kv_c=spec((tokens, MLA_LATENT_DIM), dtype),
        new_k_pe=spec((tokens, MLA_ROPE_DIM), dtype),
        cu_q_lens=spec((batch + 1,), I32),
    ) | mla_paged(batch, pages_per_seq, page_size, dtype)


def mla_cases() -> list[Case]:
    """MLA decode, chunked prefill and the latent cache write. A request of
    the decode cases owns 4 pages of 64 unless noted; the prefill cases run
    4 requests, q_lens (37, 0, 1, 130) plus 5 padding rows on prefixes
    (300, 50, 0, 1000), unless noted."""
    decode_api = "flash_mla_decode"
    prefill_api = "flash_mla_prefill"
    write_api = "mla_cache_write"
    decode_static = dict(sm_scale=MLA_SM_SCALE, return_lse=True)
    prefill_static = dict(
        sm_scale=MLA_SM_SCALE,
        return_lse=True,
        max_seqlen_q=130,
        max_seqlen_k=1130,
    )
    prefill_tokens = 173

    def _decode(name: str, arrays: dict[str, Any], **static: Any) -> Case:
        return Case(
            name, decode_api, flash_mla_decode, arrays, decode_static | static
        )

    def _prefill(
        name: str,
        heads: int,
        page_size: int,
        pages_per_seq: int,
        dtype: Any = BF16,
        tokens: int = prefill_tokens,
        **static: Any,
    ) -> Case:
        arrays = mla_prefill_arrays(
            tokens, 4, heads, pages_per_seq, page_size, dtype
        )
        return Case(
            name,
            prefill_api,
            flash_mla_prefill,
            arrays,
            prefill_static | static,
        )

    def _write(
        name: str,
        tokens: int,
        batch: int,
        pages_per_seq: int,
        page_size: int,
        dtype: Any = BF16,
    ) -> Case:
        arrays = mla_write_arrays(
            tokens, batch, pages_per_seq, page_size, dtype
        )
        return Case(name, write_api, mla_cache_write, arrays, {})

    return [
        _decode("mla_decode", mla_decode_arrays(2, 1, 128, 4, 64)),
        _decode("mla_decode_causal", mla_decode_arrays(2, 4, 128, 4, 64)),
        _decode(
            "mla_decode_full",
            mla_decode_arrays(2, 4, 128, 4, 64),
            causal=False,
        ),
        _decode(
            "mla_decode_bf16_scores",
            mla_decode_arrays(2, 4, 128, 4, 64),
            s_dtype=BF16,
        ),
        _decode(
            "mla_decode_no_lse",
            mla_decode_arrays(2, 1, 128, 4, 64),
            return_lse=False,
        ),
        _decode(
            "mla_decode_fp8_causal",
            mla_decode_arrays(2, 4, 128, 4, 64, FP8_E4M3),
        ),
        _decode("mla_decode_few_heads", mla_decode_arrays(2, 1, 16, 4, 64)),
        # Note: a page of one tile.
        _decode("mla_decode_page16_sq16", mla_decode_arrays(3, 16, 16, 16, 16)),
        # Note: a page of three tiles, so a KV block of 384 tokens.
        _decode("mla_decode_page48", mla_decode_arrays(5, 4, 16, 48, 48)),
        # Note: the append runs in chunks of 64 requests and the lse spans
        # two lane tiles.
        _decode("mla_decode_batch130", mla_decode_arrays(130, 4, 128, 4, 64)),
        _decode("mla_decode_batch1", mla_decode_arrays(1, 1, 128, 4, 64)),
        # Note: a page holds two KV blocks.
        _decode("mla_decode_page1024", mla_decode_arrays(2, 1, 128, 4, 1024)),
        # Note: a tuned entry, its KV block 4096 tokens.
        _decode("mla_decode_tuned", mla_decode_arrays(16, 1, 128, 64, 64)),
        # Note: a pinned block of 640 tokens replays its chunk in one step.
        Case(
            "mla_decode_pallas_block640",
            "mla_decode_pallas",
            mla_decode_pallas,
            mla_decode_arrays(2, 4, 16, 64, 64),
            dict(
                sm_scale=MLA_SM_SCALE,
                kv_scale=None,
                s_dtype=jnp.dtype(F32),
                causal=True,
                return_lse=True,
                interpret=False,
                block_kv=640,
                items_per_step=2,
            ),
        ),
        _prefill("mla_prefill", 16, 64, 20),
        _prefill("mla_prefill_full", 16, 64, 20, causal=False),
        _prefill("mla_prefill_no_lse", 16, 64, 20, return_lse=False),
        _prefill("mla_prefill_fp8", 16, 64, 20, FP8_E4M3),
        _prefill("mla_prefill_h8", 8, 64, 20, tokens=168),
        _prefill("mla_prefill_h128_page512", 128, 512, 3),
        # Note: 32 pages in a KV block.
        _prefill("mla_prefill_page16", 16, 16, 80),
        # Note: a KV block of half a page.
        _prefill("mla_prefill_fp8_page1024", 16, 1024, 2, FP8_E4M3),
        # Note: 2 requests, q_lens (37, 5) on prefixes (1500, 300), and a
        # pinned KV block of 128 tokens, half a lane tile of 256.
        Case(
            "mla_prefill_pallas_block_kv128",
            "mla_prefill_pallas",
            mla_prefill_pallas,
            mla_prefill_arrays(42, 2, 16, 28, 64),
            dict(
                sm_scale=MLA_SM_SCALE,
                kv_scale=None,
                causal=True,
                return_lse=True,
                max_seqlen_q=37,
                interpret=False,
                block_q=4,
                block_kv=128,
                row_groups=1,
            ),
        ),
        # Note: 137 tokens, no whole tile, so the wrapper pads them.
        _write("mla_cache_write_padded", 137, 9, 4, 64),
        _write("mla_cache_write_fp8_padded", 137, 9, 4, 64, FP8_E4M3),
        _write("mla_cache_write_whole_tiles", 2448, 16, 2, 512),
        # Note: two groups of 1024 tokens.
        _write("mla_cache_write_fp8_groups", 1600, 3, 4, 512, FP8_E4M3),
        Case(
            "mla_cache_write_pallas_group16",
            "mla_cache_write_pallas",
            mla_cache_write_pallas,
            mla_write_arrays(370, 7, 4, 64, BF16),
            dict(group_tokens=16, interpret=False),
        ),
    ]


# A DSA batch: the q_lens and kv_lens of its requests.
DsaCell = tuple[tuple[int, ...], tuple[int, ...]]
DSA_DECODE_CELL = ((1, 3, 7, 2), (1, 63, 127, 64))
DSA_MIXED_CELL = ((129, 3, 1), (4097, 2051, 2049))
# Note: past MIN_ROUTED_TOKENS, its requests in all three routes.
DSA_ROUTED_CELL = ((4, 64, 63, 641), (16384, 3072, 3072, 12289))
# A decode step: one token per request.
DSA_DECODE_STEP_CELL = ((1, 1, 1, 1), (4096, 2049, 5000, 8192))
# Padding rows past the last request's tokens.
DSA_PADDING_TOKENS = 3
# Tokens a block table row is rounded up to.
DSA_TABLE_ALIGN = 256
DSA_LATENT_PAGE = 64
DSA_INDEX_PAGE = 256
DSA_LAYER_PAGE = 1024
DSA_TOP_K = dsa_attention.DSA_TOPK


def dsa_tokens(cell: DsaCell) -> int:
    return sum(cell[0]) + DSA_PADDING_TOKENS


def dsa_requests(
    cell: DsaCell, page_size: int
) -> dict[str, jax.ShapeDtypeStruct]:
    """cu_q_lens, kv_lens and block_table of a cell, the block table as wide
    as the longest request rounded up to DSA_TABLE_ALIGN tokens."""
    q_lens, kv_lens = cell
    align = math.lcm(DSA_TABLE_ALIGN, page_size)
    pages_per_seq = -(-max(kv_lens) // align) * align // page_size
    batch = len(q_lens)
    return dict(
        cu_q_lens=spec((batch + 1,), I32),
        kv_lens=spec((batch,), I32),
        block_table=spec((batch, pages_per_seq), I32),
    )


def dsa_index_cache(
    requests: dict[str, jax.ShapeDtypeStruct], page_size: int
) -> dict[str, jax.ShapeDtypeStruct]:
    num_pages = math.prod(requests["block_table"].shape)
    shape = dsa_indexer.index_cache_shape(num_pages, page_size)
    return dict(index_cache=spec(shape, U8))


def dsa_latent_cache(
    requests: dict[str, jax.ShapeDtypeStruct], page_size: int
) -> dict[str, jax.ShapeDtypeStruct]:
    num_pages = math.prod(requests["block_table"].shape)
    nope_shape, rope_shape = dsa_cache.dsa_cache_shapes(num_pages, page_size)
    return dict(
        nope_cache=spec(nope_shape, I32), rope_cache=spec(rope_shape, I32)
    )


def dsa_index_arrays(
    cell: DsaCell, index_heads: int, page_size: int
) -> dict[str, jax.ShapeDtypeStruct]:
    """The indexer's operands, its queries and weights named as dsa_attention
    takes them."""
    tokens = dsa_tokens(cell)
    requests = dsa_requests(cell, page_size)
    return (
        dict(
            index_queries=spec(
                (tokens, index_heads, DSA_INDEX_HEAD_DIM), FP8_E4M3
            ),
            index_weights=spec((tokens, index_heads), F32),
        )
        | dsa_index_cache(requests, page_size)
        | requests
    )


def dsa_attention_arrays(
    cell: DsaCell, heads: int, page_size: int
) -> dict[str, jax.ShapeDtypeStruct]:
    tokens = dsa_tokens(cell)
    requests = dsa_requests(cell, page_size)
    return (
        dict(
            q_nope=spec((tokens, heads, MLA_LATENT_DIM)),
            q_pe=spec((tokens, heads, MLA_ROPE_DIM)),
            kv_scale=spec((), F32),
        )
        | dsa_latent_cache(requests, page_size)
        | requests
    )


def dsa_selected_arrays(
    cell: DsaCell, heads: int, top_k: int = DSA_TOP_K
) -> dict[str, jax.ShapeDtypeStruct]:
    """Attention over given top-k indices, on the tests' latent page."""
    topk_indices = spec((dsa_tokens(cell), top_k), I32)
    return dsa_attention_arrays(cell, heads, DSA_LATENT_PAGE) | dict(
        topk_indices=topk_indices
    )


def dsa_cases() -> list[Case]:
    """DSA: the index and latent cache writes, the indexer, top-k, the
    sparse MLA, the masked-dense and union attention, alone and as
    dsa_attention routes them. route=None lowers every route a batch can
    take; a pinned route lowers one."""
    mixed_seqlen_k = max(DSA_MIXED_CELL[1])
    routed_seqlen_k = max(DSA_ROUTED_CELL[1])

    def _index_write(name: str, cell: DsaCell, page_size: int) -> Case:
        requests = dsa_requests(cell, page_size)
        arrays = (
            dict(keys=spec((dsa_tokens(cell), DSA_INDEX_HEAD_DIM)))
            | dsa_index_cache(requests, page_size)
            | requests
        )
        api = "dsa_index_cache_write"
        return Case(
            name, api, dsa_index_write.dsa_index_cache_write, arrays, {}
        )

    def _latent_write(name: str, cell: DsaCell) -> Case:
        tokens = dsa_tokens(cell)
        requests = dsa_requests(cell, DSA_LATENT_PAGE)
        arrays = (
            dict(
                new_nope=spec((tokens, MLA_LATENT_DIM), FP8_E4M3),
                new_rope=spec((tokens, MLA_ROPE_DIM), FP8_E4M3),
            )
            | dsa_latent_cache(requests, DSA_LATENT_PAGE)
            | requests
        )
        return Case(
            name, "dsa_cache_write", dsa_cache.dsa_cache_write, arrays, {}
        )

    def _scores(name: str, index_heads: int, page_size: int) -> Case:
        arrays = dsa_index_arrays(DSA_MIXED_CELL, index_heads, page_size)
        arrays["queries"] = arrays.pop("index_queries")
        arrays["weights"] = arrays.pop("index_weights")
        return Case(
            name,
            "dsa_indexer_scores",
            dsa_indexer.dsa_indexer_scores,
            arrays,
            dict(max_seqlen_k=mixed_seqlen_k),
        )

    def _sparse(name: str, heads: int, top_k: int, **static: Any) -> Case:
        return Case(
            name,
            "dsa_sparse_mla",
            dsa_sparse.dsa_sparse_mla,
            dsa_selected_arrays(DSA_MIXED_CELL, heads, top_k),
            dict(sm_scale=MLA_SM_SCALE) | static,
        )

    def _masked(name: str, cell: DsaCell, heads: int, **static: Any) -> Case:
        return Case(
            name,
            "dsa_masked_dense",
            dsa_masked.dsa_masked_dense,
            dsa_selected_arrays(cell, heads),
            dict(
                sm_scale=MLA_SM_SCALE,
                max_seqlen_k=max(cell[1]),
                max_seqlen_q=max(cell[0]),
            )
            | static,
        )

    def _from_indices(
        name: str, cell: DsaCell, heads: int, **static: Any
    ) -> Case:
        return Case(
            name,
            "dsa_attention_from_indices",
            dsa_attention.dsa_attention_from_indices,
            dsa_selected_arrays(cell, heads),
            dict(sm_scale=MLA_SM_SCALE, max_seqlen_k=max(cell[1])) | static,
            needs_mxu_accumulators=static.get("route") == "union",
        )

    def _layer(
        name: str, cell: DsaCell, heads: int, index_heads: int, **static: Any
    ) -> Case:
        # Note: the index and latent caches share one block table, so one
        # page size, a multiple of 128 for the index cache.
        arrays = dsa_index_arrays(
            cell, index_heads, DSA_LAYER_PAGE
        ) | dsa_attention_arrays(cell, heads, DSA_LAYER_PAGE)
        return Case(
            name,
            "dsa_attention",
            dsa_attention.dsa_attention,
            arrays,
            dict(sm_scale=MLA_SM_SCALE, max_seqlen_k=max(cell[1])) | static,
            needs_mxu_accumulators=static.get("route") == "union",
        )

    return [
        _index_write("dsa_index_cache_write", DSA_DECODE_CELL, DSA_INDEX_PAGE),
        _index_write(
            "dsa_index_cache_write_page1024", DSA_MIXED_CELL, DSA_LAYER_PAGE
        ),
        # Note: the token count sets the tokens per SparseCore worker.
        _latent_write("dsa_cache_write_decode", DSA_DECODE_CELL),
        _latent_write("dsa_cache_write_mixed", DSA_MIXED_CELL),
        _scores("dsa_indexer_scores_h64", 64, DSA_INDEX_PAGE),
        _scores("dsa_indexer_scores_h32", 32, DSA_INDEX_PAGE),
        _scores("dsa_indexer_scores_page1024", 64, DSA_LAYER_PAGE),
        _sparse("dsa_sparse_mla_lse", 128, DSA_TOP_K, return_lse=True),
        _sparse("dsa_sparse_mla_top_k512", 128, 512),
        _sparse("dsa_sparse_mla_h16", 16, DSA_TOP_K),
        # Note: max_seqlen_k above top_k adds the SparseCore selection
        # bitmap.
        _masked(
            "dsa_masked_dense_bitmap_lse", DSA_MIXED_CELL, 128, return_lse=True
        ),
        _masked("dsa_masked_dense_lse", DSA_DECODE_CELL, 128, return_lse=True),
        _masked("dsa_masked_dense_bitmap_h16", DSA_MIXED_CELL, 16),
        _from_indices(
            "dsa_from_indices_union", DSA_MIXED_CELL, 64, route="union"
        ),
        _from_indices(
            "dsa_from_indices_masked_dense",
            DSA_MIXED_CELL,
            64,
            route="masked_dense",
        ),
        # Note: 64 heads add the union route to the sparse and masked-dense
        # ones.
        _from_indices("dsa_from_indices_routed_h64", DSA_ROUTED_CELL, 64),
        _from_indices("dsa_from_indices_routed_h16", DSA_ROUTED_CELL, 16),
        # Note: fewer tokens than a chunk: the top-k and the gather run
        # apart.
        _layer(
            "dsa_attention_decode",
            DSA_DECODE_STEP_CELL,
            128,
            64,
            max_seqlen_q=1,
        ),
        _layer("dsa_attention_sparse", DSA_MIXED_CELL, 128, 64, route="sparse"),
        _layer(
            "dsa_attention_masked_dense",
            DSA_MIXED_CELL,
            64,
            32,
            route="masked_dense",
        ),
        _layer("dsa_attention_union", DSA_MIXED_CELL, 64, 32, route="union"),
        _layer("dsa_attention_routed", DSA_ROUTED_CELL, 64, 32),
        Case(
            "dsa_indices_routed",
            "dsa_indices",
            dsa_attention.dsa_indices,
            dsa_index_arrays(DSA_ROUTED_CELL, 32, DSA_LAYER_PAGE),
            dict(max_seqlen_k=routed_seqlen_k),
        ),
    ]


def all_cases() -> list[Case]:
    cases = [
        *dense_cases(),
        *runtime_offset_cases(),
        *backward_cases(),
        *varlen_cases(),
        *kvcache_cases(),
        *kv_write_cases(),
        *linear_attention_cases(),
        *topk_cases(),
        *moe_cases(),
        *mla_cases(),
        *dsa_cases(),
    ]
    names = [case.name for case in cases]
    duplicates = sorted({name for name in names if names.count(name) > 1})
    if duplicates:
        raise ValueError(f"duplicate configuration names: {duplicates}")
    return cases


def select_cases(only: str | None) -> list[Case]:
    cases = all_cases()
    if only is None:
        return cases
    selected = [case for case in cases if re.search(only, case.name)]
    if not selected:
        raise ValueError(f"--only {only!r} matches no configuration.")
    return selected


def record_tuned_lookups() -> None:
    """Wrap the tuned-table lookup, so that every lowering records in
    TUNED_LOOKUPS each key it looked up: hit, miss, or an entry the build
    rejected (with the reason). Every lookup and rejection goes through
    these two dispatch functions; the wrappers replace them in dispatch's
    globals for the process, so a caller has to reach lookup through
    dispatch (dispatch.lookup), not a name it imported.
    """
    lookup = dispatch.lookup
    # pylint: disable-next=protected-access
    warn_untuned_once = dispatch._warn_untuned_once
    if getattr(lookup, "is_recorder", False):
        raise RuntimeError("the tuned lookups are recorded already.")
    bound_by_name = [
        name
        for name, module in list(sys.modules.items())
        if name.startswith(PACKAGE_DIR + ".")
        and module is not dispatch
        and any(value is lookup for value in vars(module).values())
    ]
    if bound_by_name:
        raise RuntimeError(
            f"{bound_by_name} import dispatch.lookup by name, so their"
            " lookups would not be recorded; call dispatch.lookup instead."
        )

    def _lookup(table: pathlib.Path, key: str) -> list[int | str | bool] | None:
        config = lookup(table, key)
        TUNED_LOOKUPS.setdefault(key, "miss" if config is None else "hit")
        return config

    def _warn_once(
        table: pathlib.Path, device_name: str, key: str, reason: str
    ) -> None:
        if reason:
            TUNED_LOOKUPS[key] = f"rejected: {reason}"
        else:
            TUNED_LOOKUPS.setdefault(key, "miss")
        warn_untuned_once(table, device_name, key, reason)

    _lookup.is_recorder = True
    dispatch.lookup = _lookup
    # pylint: disable-next=protected-access
    dispatch._warn_untuned_once = _warn_once


def clear_caches() -> None:
    """Drop JAX's trace caches and every functools cache of a flywheel_tpu
    module (kernel builders, tile resolvers, tuned-table loads), so the next
    lowering builds, and looks up, everything afresh."""
    jax.clear_caches()
    for name, module in list(sys.modules.items()):
        if name != PACKAGE_DIR and not name.startswith(PACKAGE_DIR + "."):
            continue
        for value in vars(module).values():
            cache_clear = getattr(value, "cache_clear", None)
            if callable(cache_clear):
                cache_clear()


def is_tpu_custom_call(op: ir.Operation) -> bool:
    return (
        op.name == "stablehlo.custom_call"
        and ir.StringAttr(op.attributes["call_target_name"]).value
        == "tpu_custom_call"
    )


def iter_nested_ops(op: ir.Operation) -> Iterator[ir.Operation]:
    """Every op nested in op, in program order."""
    for region in op.regions:
        for block in region.blocks:
            for child in block.operations:
                child = child.operation
                yield child
                yield from iter_nested_ops(child)


def iter_tpu_custom_calls(module: ir.Module) -> Iterator[ir.Operation]:
    """The tpu_custom_call ops of a lowered program in execution order: @main
    walked op by op, each func.call followed into its callee, so outlining a
    helper into its own function does not reorder the calls. A function
    called twice yields its ops twice."""
    functions = {}
    for op in module.body.operations:
        if op.operation.name == "func.func":
            symbol = ir.StringAttr(op.operation.attributes["sym_name"]).value
            functions[symbol] = op.operation
    if "main" not in functions:
        raise ValueError("the lowered program has no @main function.")

    def _walk(op: ir.Operation) -> Iterator[ir.Operation]:
        for region in op.regions:
            for block in region.blocks:
                for child in block.operations:
                    child = child.operation
                    if child.name == "func.call":
                        callee = ir.FlatSymbolRefAttr(
                            child.attributes["callee"]
                        ).value
                        yield from _walk(functions[callee])
                    elif is_tpu_custom_call(child):
                        yield child
                    yield from _walk(child)

    yield from _walk(functions["main"])


def defined_symbols(op: ir.Operation) -> list[str]:
    """sym_name of op and of every op nested in it, in definition order."""
    symbols = []
    if "sym_name" in op.attributes:
        symbols.append(ir.StringAttr(op.attributes["sym_name"]).value)
    for region in op.regions:
        for block in region.blocks:
            for child in block.operations:
                symbols.extend(defined_symbols(child.operation))
    return symbols


def rename_symbols(text: str, symbols: list[str]) -> str:
    """text with every symbol in symbols renamed to @sym<index>, references
    included; raises if source information survives."""
    # Note: a Mosaic module may carry its kernel function's name; the two live
    # in different symbol tables, so a repeated name is one symbol.
    symbols = list(dict.fromkeys(symbols))
    renamed = {symbol: f"sym{index}" for index, symbol in enumerate(symbols)}

    def _rename(match: re.Match[str]) -> str:
        symbol = match.group(2) if match.group(1) is None else match.group(1)
        if symbol in renamed:
            return f"@{renamed[symbol]}"
        else:
            return match.group(0)

    text = SYMBOL_REF.sub(_rename, text)
    leak = SOURCE_LEAK.search(text)
    if leak is not None:
        context_text = text[max(0, leak.start() - 80) : leak.end() + 80]
        raise ValueError(
            "source information survived normalization near:\n" + context_text
        )
    return text


def mosaic_text(serialized: bytes) -> str:
    """The Mosaic module of a tpu_custom_call body as normalized text."""
    context = jax_mlir.make_ir_context()
    mosaic_tpu.register_dialect(context)
    with context, ir.Location.unknown():
        context.allow_unregistered_dialects = True
        module = ir.Module.parse(serialized)
        # Note: the body is stored in Mosaic's versioned serialized form;
        # deserializing gives the ops as the current dialect prints them.
        passmanager.PassManager.parse(
            "builtin.module(mosaic-serde{serialize=false})"
        ).run(module.operation)
        symbols = defined_symbols(module.operation)
        text = module.operation.get_asm(enable_debug_info=False)
    return rename_symbols(text, symbols)


def kernel_call(op: ir.Operation) -> KernelCall:
    attributes = op.attributes
    names = sorted(attributes)
    if "kernel_name" not in names:
        raise ValueError("a tpu_custom_call carries no kernel_name.")
    labels = {
        name: (
            ir.StringAttr(attributes[name]).value
            if name == "kernel_name"
            else str(attributes[name])
        )
        for name in LABEL_ATTRIBUTES
        if name in names
    }
    lines = [
        f"// operand {index}: {value.type}"
        for index, value in enumerate(op.operands)
    ]
    lines += [
        f"// result {index}: {value.type}"
        for index, value in enumerate(op.results)
    ]
    for name in names:
        if name not in LABEL_ATTRIBUTES and name not in SKIPPED_ATTRIBUTES:
            lines.append(f"// attribute {name} = {attributes[name]}")
    backend_config = json.loads(
        ir.StringAttr(attributes["backend_config"]).value
    )
    body = base64.b64decode(backend_config["custom_call_config"].pop("body"))
    # Note: newer jax records the Mosaic ops' source locations here; a code
    # move changes them without changing the kernel.
    backend_config["custom_call_config"].pop("debug_locations", None)
    lines.append(
        "// backend_config = " + json.dumps(backend_config, sort_keys=True)
    )
    lines.append(mosaic_text(body).rstrip("\n"))
    return KernelCall(labels=labels, section="\n".join(lines))


def split_program(program: str) -> tuple[list[KernelCall], str]:
    """The kernel calls of a lowered program in execution order, and the
    normalized program text with each kernel's backend config replaced by
    'call <index of its first execution>' and its labels dropped.

    Raises unless the calls reached from @main are every tpu_custom_call of
    the module, so a kernel referenced another way (a composite
    decomposition, an uncalled function) cannot drop out silently.
    """
    with jax_mlir.make_ir_context(), ir.Location.unknown():
        module = ir.Module.parse(program)
        num_kernel_ops = sum(
            is_tpu_custom_call(op) for op in iter_nested_ops(module.operation)
        )
        calls = []
        num_reached_ops = 0
        for op in iter_tpu_custom_calls(module):
            config = ir.StringAttr(op.attributes["backend_config"]).value
            marker = CALL_MARKER.fullmatch(config)
            if marker is not None:
                calls.append(calls[int(marker.group(1))])
                continue
            calls.append(kernel_call(op))
            num_reached_ops += 1
            op.attributes["backend_config"] = ir.StringAttr.get(
                f"call {len(calls) - 1}"
            )
            for name in LABEL_ATTRIBUTES:
                if name in op.attributes:
                    del op.attributes[name]
        if num_reached_ops != num_kernel_ops:
            raise ValueError(
                f"the module holds {num_kernel_ops} tpu_custom_call ops, but"
                f" only {num_reached_ops} are reached from @main by func.call."
            )
        symbols = [
            symbol
            for symbol in defined_symbols(module.operation)
            if symbol != "main"
        ]
        text = module.operation.get_asm(enable_debug_info=False)
    return calls, rename_symbols(text, symbols)


def lower_case(case: Case) -> Snapshot:
    clear_caches()
    TUNED_LOOKUPS.clear()
    entry = functools.partial(case.entry, **case.static)
    program = jax.jit(entry).lower(**case.arrays).compiler_ir("stablehlo")
    calls, wrapper = split_program(
        program.operation.get_asm(enable_debug_info=False)
    )
    if not calls:
        raise ValueError(f"{case.name} reaches no tpu_custom_call.")
    return Snapshot(
        calls=calls, wrapper=wrapper, tuned=dict(sorted(TUNED_LOOKUPS.items()))
    )


def render_config(name: str, calls: list[KernelCall]) -> str:
    """The config file: every call's section in order, a repeated call as a
    reference to its first occurrence."""
    lines = [f"// config {name}: {len(calls)} tpu_custom_call(s)"]
    first_call = {}
    for index, call in enumerate(calls):
        if call.section in first_call:
            lines.append(
                f"// ===== call {index}: identical to call"
                f" {first_call[call.section]} ====="
            )
        else:
            first_call[call.section] = index
            lines.append(f"// ===== call {index} =====")
            lines.append(call.section)
    return "\n".join(lines) + "\n"


def describe_environment() -> dict[str, Any]:
    """What the IR depends on besides the code: a change here makes every
    comparison meaningless, so compare refuses it."""
    if jax.default_backend() != "tpu":
        raise RuntimeError(
            "the snapshot lowers for the chip it runs on (tuned configs, VMEM"
            f" size); run it on a TPU host, not {jax.default_backend()}."
        )
    device = jax.devices()[0]
    return dict(
        jax=jax.__version__,
        jaxlib=importlib.metadata.version("jaxlib"),
        libtpu=importlib.metadata.version("libtpu"),
        device_kind=device.device_kind,
        jax_flags={
            flag: str(jax.config.values[flag]) for flag in LOWERING_FLAGS
        },
        env_vars={name: os.environ.get(name) for name in LOWERING_ENV_VARS},
    )


def run_git(*args: str) -> str:
    return subprocess.run(
        ["git", "-C", str(REPO_ROOT), *args],
        check=True,
        capture_output=True,
        text=True,
    ).stdout


def describe_source() -> dict[str, Any]:
    """Where the snapshot came from: the commit, the uncommitted changes of
    flywheel_tpu/, a hash of its files as they are on disk (gitignored ones
    excluded), and a hash of this script."""
    files = run_git(
        "ls-files",
        "-z",
        "--cached",
        "--others",
        "--exclude-standard",
        "--",
        PACKAGE_DIR,
    ).split("\0")
    tree = hashlib.sha256()
    # Note: a file deleted but still in the index is not on disk; the status
    # lists it.
    for relative_path in sorted(
        path for path in files if path and (REPO_ROOT / path).is_file()
    ):
        content = (REPO_ROOT / relative_path).read_bytes()
        tree.update(f"{relative_path}\0{len(content)}\0".encode())
        tree.update(content)
    return dict(
        git_head=run_git("rev-parse", "HEAD").strip(),
        package_status=run_git(
            "status", "--porcelain", "--untracked-files=all", "--", PACKAGE_DIR
        ).splitlines(),
        package_sha256=tree.hexdigest(),
        script_sha256=hashlib.sha256(
            pathlib.Path(__file__).read_bytes()
        ).hexdigest(),
    )


def check_import_root() -> None:
    """Fail unless flywheel_tpu is this checkout's: a stale editable install
    would snapshot another tree."""
    package_root = pathlib.Path(flywheel_tpu.__file__).resolve().parents[1]
    if package_root != REPO_ROOT:
        raise RuntimeError(
            f"flywheel_tpu is imported from {package_root}, not this checkout"
            f" {REPO_ROOT}; run with PYTHONPATH={REPO_ROOT}."
        )


def summarize_tuned(tuned: dict[str, str]) -> str:
    if not tuned:
        return "no tuned lookup"
    num_hits = sum(outcome == "hit" for outcome in tuned.values())
    return f"tuned {num_hits}/{len(tuned)} hit"


def dump(out_dir: pathlib.Path, only: str | None, require_clean: bool) -> None:
    check_import_root()
    source = describe_source()
    if require_clean and source["package_status"]:
        raise RuntimeError(
            f"{PACKAGE_DIR}/ has uncommitted changes, so this snapshot would"
            " name no commit; commit or stash them, or use compare:\n"
            + "\n".join(source["package_status"])
        )
    if out_dir.exists() and any(out_dir.iterdir()):
        raise FileExistsError(f"{out_dir} is not empty.")
    cases = select_cases(only)
    environment = describe_environment()
    if not pltpu.get_tpu_info().num_accumulators:
        for case in cases:
            if case.needs_mxu_accumulators:
                print(
                    f"{case.name}: skipped, this chip has no MXU result"
                    " accumulators",
                    flush=True,
                )
        cases = [case for case in cases if not case.needs_mxu_accumulators]
    record_tuned_lookups()
    out_dir.mkdir(parents=True, exist_ok=True)
    # Note: index.json records every lookup outcome, so the per-key warnings
    # are noise.
    warnings.filterwarnings(
        "ignore", message="flywheel_tpu: no usable tuned config"
    )
    configs = {}
    start = time.perf_counter()
    for case in cases:
        case_start = time.perf_counter()
        try:
            snapshot = lower_case(case)
        except Exception as error:
            raise RuntimeError(f"configuration {case.name} failed") from error
        (out_dir / f"{case.name}.mlir").write_text(
            render_config(case.name, snapshot.calls), encoding="utf-8"
        )
        (out_dir / f"{case.name}.wrapper.mlir").write_text(
            snapshot.wrapper, encoding="utf-8"
        )
        configs[case.name] = dict(
            api=case.api,
            calls=[call.labels for call in snapshot.calls],
            tuned=snapshot.tuned,
        )
        kernel_names = ", ".join(
            call.labels["kernel_name"] for call in snapshot.calls
        )
        print(
            f"{case.name}: {kernel_names}; {summarize_tuned(snapshot.tuned)}"
            f" ({time.perf_counter() - case_start:.1f}s)",
            flush=True,
        )
    index = dict(
        format=FORMAT_VERSION,
        environment=environment,
        source=source,
        configs=configs,
    )
    (out_dir / INDEX_FILE).write_text(
        json.dumps(index, indent=1) + "\n", encoding="utf-8"
    )
    print(
        f"dumped {len(cases)} configurations to {out_dir} in"
        f" {time.perf_counter() - start:.1f}s (flywheel_tpu from"
        f" {pathlib.Path(flywheel_tpu.__file__).parent})"
    )


def load_index(snapshot_dir: pathlib.Path) -> dict[str, Any]:
    index = json.loads((snapshot_dir / INDEX_FILE).read_text("utf-8"))
    if index["format"] != FORMAT_VERSION:
        raise ValueError(
            f"{snapshot_dir} has snapshot format {index['format']}, not"
            f" {FORMAT_VERSION}."
        )
    return index


def split_calls(text: str) -> list[str]:
    """Every call's section of a config file, repeats resolved."""
    calls, current = [], None
    for line in text.splitlines()[1:]:
        header = CALL_HEADER.fullmatch(line)
        if header is None:
            if current is None:
                raise ValueError(f"IR line outside a call section: {line!r}")
            current.append(line)
        elif header.group(2) is None:
            current = []
            calls.append(current)
        else:
            calls.append(calls[int(header.group(2))])
            current = None
    return ["\n".join(call) for call in calls]


def anonymized_lines(text: str) -> list[str]:
    return [SSA_VALUE.sub("%_", line) for line in text.splitlines()]


def is_line_permutation(baseline: str, candidate: str) -> bool:
    """Whether the texts hold the same lines up to SSA names and order: what
    hoisting or sinking a traced op gives. Rewired operands give it too, so
    this only labels a difference; it never passes one."""
    return sorted(anonymized_lines(baseline)) == sorted(
        anonymized_lines(candidate)
    )


def describe_changed_calls(
    baseline: str, candidate: str, labels: list[dict[str, str]]
) -> str:
    baseline_calls = split_calls(baseline)
    candidate_calls = split_calls(candidate)
    if len(baseline_calls) != len(candidate_calls):
        return f"{len(baseline_calls)} -> {len(candidate_calls)} calls"
    changed = []
    for index, (baseline_call, candidate_call) in enumerate(
        zip(baseline_calls, candidate_calls)
    ):
        if baseline_call == candidate_call:
            continue
        if is_line_permutation(baseline_call, candidate_call):
            note = "; same lines reordered or rewired"
        else:
            note = ""
        changed.append(f"{index} ({labels[index]['kernel_name']}{note})")
    return "call " + ", ".join(changed)


def diff_head(
    baseline: str, candidate: str, name: str, max_lines: int
) -> list[str]:
    """The head of a unified diff with SSA value names shown as %_, since one
    inserted op renumbers every later value; the raw diff if only names
    differ."""
    baseline_lines = anonymized_lines(baseline)
    candidate_lines = anonymized_lines(candidate)
    if baseline_lines == candidate_lines:
        baseline_lines = baseline.splitlines()
        candidate_lines = candidate.splitlines()
    diff = difflib.unified_diff(
        baseline_lines,
        candidate_lines,
        f"baseline/{name}",
        f"candidate/{name}",
        lineterm="",
    )
    return list(itertools.islice(diff, max_lines))


def print_source(side: str, source: dict[str, Any]) -> None:
    if source["package_status"]:
        status = f"{len(source['package_status'])} uncommitted change(s)"
    else:
        status = "clean"
    print(
        f"{side}: commit {source['git_head'][:12]}, {PACKAGE_DIR}/ {status},"
        f" tree {source['package_sha256'][:12]}, script"
        f" {source['script_sha256'][:12]}"
    )


def compare_snapshots(
    baseline_dir: pathlib.Path,
    candidate_dir: pathlib.Path,
    only: str | None,
    max_diff_lines: int,
) -> list[str] | None:
    """Print every difference; return the configurations that differ, or
    None when the environments differ and no IR is comparable."""
    baseline, candidate = load_index(baseline_dir), load_index(candidate_dir)
    print_source("baseline ", baseline["source"])
    print_source("candidate", candidate["source"])
    if (
        baseline["source"]["script_sha256"]
        != candidate["source"]["script_sha256"]
    ):
        print(
            "NOTE: this script changed since the baseline; its configurations"
            " or rendering may differ from the baseline's."
        )
    if baseline["environment"] != candidate["environment"]:
        print(
            "ENVIRONMENT differs, so the IR is not comparable:\n  baseline "
            f" {baseline['environment']}\n  candidate"
            f" {candidate['environment']}"
        )
        return None
    baseline_names = [
        name
        for name in baseline["configs"]
        if only is None or re.search(only, name)
    ]
    candidate_names = list(candidate["configs"])
    changed = set()
    for name in sorted(set(baseline_names) ^ set(candidate_names)):
        side = "baseline" if name in baseline["configs"] else "candidate"
        print(f"MISSING {name}: only in the {side}")
        changed.add(name)
    for name in baseline_names:
        if name not in candidate["configs"]:
            continue
        baseline_config = baseline["configs"][name]
        candidate_config = candidate["configs"][name]
        baseline_text = (baseline_dir / f"{name}.mlir").read_text("utf-8")
        candidate_text = (candidate_dir / f"{name}.mlir").read_text("utf-8")
        if baseline_text != candidate_text:
            changed.add(name)
            changed_calls = describe_changed_calls(
                baseline_text, candidate_text, baseline_config["calls"]
            )
            print(f"IR DIFFERS {name}: {changed_calls}")
            for line in diff_head(
                baseline_text, candidate_text, f"{name}.mlir", max_diff_lines
            ):
                print(f"    {line}")
        wrapper_file = f"{name}.wrapper.mlir"
        baseline_wrapper = (baseline_dir / wrapper_file).read_text("utf-8")
        candidate_wrapper = (candidate_dir / wrapper_file).read_text("utf-8")
        if baseline_wrapper != candidate_wrapper:
            changed.add(name)
            if is_line_permutation(baseline_wrapper, candidate_wrapper):
                note = ": same lines reordered or rewired"
            else:
                note = ""
            print(f"WRAPPER DIFFERS {name}{note}")
            for line in diff_head(
                baseline_wrapper,
                candidate_wrapper,
                wrapper_file,
                max_diff_lines,
            ):
                print(f"    {line}")
        if baseline_config["calls"] != candidate_config["calls"]:
            changed.add(name)
            print(
                f"LABELS DIFFER {name}:\n  baseline "
                f" {baseline_config['calls']}\n  candidate"
                f" {candidate_config['calls']}"
            )
        if baseline_config["tuned"] != candidate_config["tuned"]:
            changed.add(name)
            keys = sorted(
                set(baseline_config["tuned"]) | set(candidate_config["tuned"])
            )
            print(f"TUNED LOOKUPS DIFFER {name}:")
            for key in keys:
                baseline_outcome = baseline_config["tuned"].get(key, "-")
                candidate_outcome = candidate_config["tuned"].get(key, "-")
                if baseline_outcome != candidate_outcome:
                    print(f"  {key}: {baseline_outcome} -> {candidate_outcome}")
    num_compared = sum(name in candidate["configs"] for name in baseline_names)
    verdict = "FAIL" if changed else "PASS"
    print(f"{verdict}: compared {num_compared} configurations")
    return sorted(changed)


def write_changed(
    path: pathlib.Path,
    baseline_dir: pathlib.Path,
    candidate_dir: pathlib.Path,
    changed: list[str] | None,
) -> None:
    """The --changed report: every configuration that differs, by name, with
    the api its index entry names (the candidate's, or the baseline's for a
    configuration the candidate dropped)."""
    if changed is None:
        report = dict(comparable=False, configs={})
    else:
        baseline = load_index(baseline_dir)["configs"]
        candidate = load_index(candidate_dir)["configs"]
        report = dict(
            comparable=True,
            configs={
                name: candidate.get(name, baseline.get(name))["api"]
                for name in changed
            },
        )
    path.write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__.split("\n", 1)[0],
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    subparsers = parser.add_subparsers(dest="command", required=True)
    dump_parser = subparsers.add_parser(
        "dump",
        help=(
            "lower every configuration and write its snapshot; flywheel_tpu/"
            " must have no uncommitted changes"
        ),
    )
    compare_parser = subparsers.add_parser(
        "compare", help="dump into --out, then diff it against --baseline"
    )
    for subparser in (dump_parser, compare_parser):
        subparser.add_argument(
            "--out",
            type=pathlib.Path,
            required=True,
            help="snapshot directory to write; must be absent or empty",
        )
        subparser.add_argument(
            "--only",
            help="regex: only the configurations whose name it matches",
        )
    compare_parser.add_argument("--baseline", type=pathlib.Path, required=True)
    compare_parser.add_argument(
        "--diff-lines",
        type=int,
        default=40,
        help="unified diff lines printed per differing file",
    )
    compare_parser.add_argument(
        "--changed",
        type=pathlib.Path,
        help=(
            "also write here, as JSON, each configuration that differs with"
            " its api (or comparable: false when the environments differ)"
        ),
    )
    args = parser.parse_args()
    if args.command == "dump":
        dump(args.out, args.only, require_clean=True)
    else:
        # Note: read the baseline before lowering, so a bad path fails fast.
        load_index(args.baseline)
        dump(args.out, args.only, require_clean=False)
        changed = compare_snapshots(
            args.baseline, args.out, args.only, args.diff_lines
        )
        if args.changed is not None:
            write_changed(args.changed, args.baseline, args.out, changed)
        if changed is None or changed:
            sys.exit(1)


if __name__ == "__main__":
    main()
