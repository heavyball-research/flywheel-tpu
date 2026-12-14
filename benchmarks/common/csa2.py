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

"""DeepSeek-V4.1 compressed sparse attention (CSA2) calls for the serving
scenario benchmarks, and the SHA-pinned loaders for sglang-torchtpu's CSA2
bridges and vllm-torchtpu's CSA2 adapter.

A call is one layer's attention op on caches written before the clock:

  attend_swa       a ratio-0 layer: the SWA window and the sink
  gather_attend    a gather group's first layer: it gathers each token's
                   selected compressed records and attends them with the SWA
                   window
  attend_gathered  a later layer of the group, on the records the first
                   layer gathered (gathered once, before the clock)

  sglang_csa2    sglang-torchtpu's _attend_swa, _gather_attend_main and
                 _attend_gathered (ops/csa2.py) with their own bq, gather
                 chunk, deep gather and one-hot request lookup; the per-step
                 SWA metadata runs before the clock
  vllm_csa2      vllm-torchtpu's csa2_adapter bridges (_attend_swa,
                 _gather_attend, _attend) with their bq, gather chunk, env
                 flags and RoPE rows; the adapter views the INT32 word-row
                 owner vllm serves (swa_word_pages), so these calls pass the
                 same bf16 SWA pages as the other impls to its csa2 and
                 csa2_pipeline; the per-step SWA metadata runs before the
                 clock
  flywheel_csa2  flywheel_tpu.sparse_attention.csa2.attention.csa2_attention

Every impl gets the same call padded to sglang serving buckets: decode and
verify pad the requests to a multiple of SERVING_BATCH_MULTIPLE, the DSpark
verify buckets that sglang's csa2 tuning names (pipeline.py,
decode_preparation.py), each of q tokens (a verify of uneven real tokens, as
--verify-lens gives it, keeps the bucket of --verify-tokens a request, as
vllm serving pads a step's tokens to its bucket); an extend (chunked
prefill, mixed, ragged prefill)
pads to the DeepSeek-V4.1 recipe's extend batch of EXTEND_BATCH requests and
to a power of two of at least MIN_EXTEND_TOKENS tokens, its smallest token
bucket. Padding requests hold no tokens; padding rows sit at position 0.

The caches hold the same bytes for every impl. Records are fp8, quantized per
record (scale = max(max |x|, AMAX_FLOOR) / FP8_MAX), four bytes a word, byte
b of word w dim 128 b + w: sglang reads flat (records, 128) words and
(records,) scales, flywheel the same buffers as (pages, page_records, ...).
Record page p of a request is its full page p, of FULL_PAGE // ratio
records. SWA rows are bf16 in SWA_PAGE-token pages, page 0 the null page;
only each request's window is mapped. Both page tables have
ceil(max_context_len / FULL_PAGE) full-page columns, as sglang's backend
sizes them from its context length, and the RoPE table has max_context_len
rows, as a layer's table has one row per position the model serves.

The scenario scripts share the CSA2 flags (add_csa2_arguments), the cell
fields they set (csa2_cell_fields) and a cell's call (cell_spec).
--sglang-source is a sglang-torchtpu checkout at SGLANG_DSA_GIT_SHA;
--vllm-source a tree whose src/vllm_torchtpu holds the files of one of
VLLM_CSA2_CHECKOUTS. The bridges' files are imported under stub parent
packages, each verified against its SHA-256, so neither torch, sglang nor
vllm is installed.
"""

# Note (david): the scenario script imports this module on its host-only
# paths too, so jax and flywheel_tpu load inside the functions.
# pylint: disable=import-outside-toplevel

from __future__ import annotations

import dataclasses
import functools
import hashlib
import importlib
import logging
import re
import sys
import types
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING, NamedTuple

import numpy as np

from benchmarks.common.dsa import (
    AMAX_FLOOR,
    FP8_MAX,
    KV_PACKING,
    SGLANG_DSA_GIT_SHA,
    cos_diff,
    edge_rows,
    install_modules,
    pad_tokens,
    stub_packages,
    torch_stubs,
    verify_sources,
)
from benchmarks.common.mla import CHECK_ROWS, draw_normal, stub_module
from benchmarks.common.timing import time_call

if TYPE_CHECKING:
    import jax

SGLANG_CSA2 = "sglang_csa2"
VLLM_CSA2 = "vllm_csa2"
FLYWHEEL_CSA2 = "flywheel_csa2"
CSA2_IMPLS = (SGLANG_CSA2, VLLM_CSA2, FLYWHEEL_CSA2)
# The impls served through torch-tpu bridges, whose RoPE table takes
# --sglang-cos-sin-layout.
TORCHTPU_CSA2_IMPLS = (SGLANG_CSA2, VLLM_CSA2)
ATTEND_SWA = "attend_swa"
GATHER_ATTEND = "gather_attend"
ATTEND_GATHERED = "attend_gathered"
CSA2_OPS = (ATTEND_SWA, GATHER_ATTEND, ATTEND_GATHERED)
RANDOM_SELECTION = "random"
SHARED_SELECTION = "shared"
ALL_SELECTION = "all"
ROTATED_SELECTION = "rotated"
OVERLAP_PREFIX = "overlap"
OVERLAP_PERCENTS = (0, 25, 50, 75, 100)
OVERLAP_SELECTIONS = tuple(
    f"{OVERLAP_PREFIX}{percent}" for percent in OVERLAP_PERCENTS
)
SELECTIONS = (
    RANDOM_SELECTION,
    SHARED_SELECTION,
    ALL_SELECTION,
    ROTATED_SELECTION,
    *OVERLAP_SELECTIONS,
)
# Selections whose tokens draw from one id set per request.
COMMON_SELECTIONS = (SHARED_SELECTION, ROTATED_SELECTION, *OVERLAP_SELECTIONS)
COMPRESS_RATIOS = (1, 2)
HEAD_DIM = 512
ROPE_DIM = 64
WORD_LANES = HEAD_DIM // KV_PACKING
# Note (david): sglang's MAX_SELECTED, the width serving pads selections to.
TOP_K = 512
SWA_WINDOW = 128
SWA_PAGE = 64
FULL_PAGE = 256
SM_SCALE = HEAD_DIM**-0.5
ROPE_BASE = 10000.0
SWA_TOKEN_BYTES = HEAD_DIM * 2
# A record's fp8 words and its f32 scale.
RECORD_BYTES = HEAD_DIM + 4
# Note (david): the DSpark K5 verify buckets of pipeline.py's tuning note are
# multiples of 8 requests (the recipe's own batch buckets, 8 to 64 by powers
# of two, would pad 48 to 64); the recipe's extend calls pad to its batch cap,
# min(max token bucket, max batch bucket) = 64, and to tokens of 512 or more.
SERVING_BATCH_MULTIPLE = 8
EXTEND_BATCH = 64
MIN_EXTEND_TOKENS = 512
# Note (david): cos_diff_tol of the bf16 tolerance, the tier CSA2's tests
# take; both impls face it.
COS_DIFF_BOUND = 5e-6
# Note (david): rows of few keys (an empty or one-row window, a dozen
# records) may miss that bound for either impl (the contract's tolerance
# section), so a whole-prompt check counts an edge row only when its token
# sees at least MIN_CHECK_KEYS keys.
MIN_CHECK_KEYS = 64
CSA2_SEED = 0
FILL_RECORDS_PER_BLOCK = 1 << 16
# The baseline's RoPE table on device: row-major, which its row take reads as
# it is, or the device's default layout for the array.
ROW_MAJOR_LAYOUT = "row_major"
DEVICE_DEFAULT_LAYOUT = "device_default"
COS_SIN_LAYOUTS = (ROW_MAJOR_LAYOUT, DEVICE_DEFAULT_LAYOUT)
# SWA windows: none (each token's causal window), block (every token of a
# request sees [first - BLOCK_HISTORY, first + count), sglang's non-causal
# DSpark draft block, at most BLOCK_MAX_QUERIES tokens a request, SWA-only
# layers) or floor (the causal window cut at a replay floor of
# first - FLOOR_DEPTH on every other request).
NO_WINDOW = "none"
BLOCK_WINDOW = "block"
FLOOR_WINDOW = "floor"
SWA_WINDOW_KINDS = (NO_WINDOW, BLOCK_WINDOW, FLOOR_WINDOW)
BLOCK_HISTORY = 128
BLOCK_MAX_QUERIES = 64
FLOOR_DEPTH = SWA_WINDOW // 2
WINDOW_WORDS = 2
# csa2()'s clamp of bq: at most BQ_ROWS // (ceil(H / MXU_HEADS) * 4) rows.
BQ_ROWS = 128
MXU_HEADS = 16
BQ_ROWS_PER_HEAD_GROUP = 4

# Paths relative to sglang_tpu of the checkout.
SGLANG_CSA2_SOURCE_SHA256 = {
    "models/deepseek_v41/ops/csa2.py": (
        "b6ebcf5eeb465be0d62a4b52782e498aec84ce2cbd36fbbd2a9e7afbfb6eaec4"
    ),
    "models/deepseek_v41/kernels/csa2/csa2.py": (
        "ea97a522def6fa2f8031c6e9f5f53f3106fe0f0bb5dadf0a969eed319b2b49e8"
    ),
    "models/deepseek_v41/kernels/csa2/cache.py": (
        "1a4bbadcfd4321af3c934cad5206783c1ab9d55032d6be4b145c82d5193b68b8"
    ),
    "models/deepseek_v41/kernels/csa2/pipeline.py": (
        "d248633ae5aec22e56e14c6ef40dd18e0b13fd42598d73366367671add05f35a"
    ),
    "models/deepseek_v41/kernels/paged_swa.py": (
        "47c6627ff767b1265757426ce9d6f66bb4ce92a0a5e6e2e1d0da44e6c62b3256"
    ),
    "models/deepseek_v41/kernels/decode_preparation.py": (
        "fff6a26984ea3271530686e5a8dff821ab33782d4b8beed2d77c55e1b35cc81c"
    ),
    "models/deepseek_v41/memory_pool.py": (
        "629a0412d2f1a40aec09c3f2ff66fe5971b42785ab2fe8e0b41a5bdd3ae0927d"
    ),
    "dsv4/core_attention/sparse_mla.py": (
        "8a3ecde00b8fd573eeb54b3efd7f613d0c6463eefa61b77522575c8c57e55e18"
    ),
    "dsv4/core_attention/csa_gather.py": (
        "0499924722a06dfca1e58d2fbd2d0ad2465c2bcdb55d45d9cc4a890e6abe8234"
    ),
}
SGLANG_MODELS = "sglang_tpu.models.deepseek_v41"
SGLANG_CSA2_PACKAGES = (
    f"{SGLANG_MODELS}.ops",
    f"{SGLANG_MODELS}.kernels.csa2",
    "sglang_tpu.dsv4.core_attention",
)
# Note (david): ops/csa2.py imports SWA_PAGE_TOKENS from memory_pool, which
# imports sglang; a stub module holds the value the pinned file sets.
SGLANG_MEMORY_POOL = f"{SGLANG_MODELS}.memory_pool"
SGLANG_MEMORY_POOL_PATH = "models/deepseek_v41/memory_pool.py"
SWA_PAGE_PATTERN = re.compile(r"^SWA_PAGE_TOKENS = (\d+)$", re.MULTILINE)
# prepare_main_records imports these while it is traced.
SGLANG_TRACED_MODULES = (
    f"{SGLANG_MODELS}.kernels.decode_preparation",
    "sglang_tpu.dsv4.core_attention.sparse_mla",
)
VLLM_KERNELS = "vllm_torchtpu.kernels"
# Paths relative to src/vllm_torchtpu of the tree.
VLLM_CSA2_SOURCE_SHA256 = {
    "models/vllm/deepseek_v41/v2/csa2_adapter.py": (
        "340bc9665c165cf47e1411996d72c6d20cd06f2e0cebc107bbef6eef3f078cdb"
    ),
    "kernels/deepseek_v41/csa2/csa2.py": (
        "1d163db517a0c8b49f9b6120a575813d41063e6ce6b4b1d2683c08e99dc4939e"
    ),
    "kernels/deepseek_v41/csa2/cache.py": (
        "c97a5427701bcdfe06e9aebf67e8505671aab374273cdf4ebf3f192bdf534e9e"
    ),
    "kernels/deepseek_v41/csa2/pipeline.py": (
        "4cc8773dbdb321afaec068932513835270d684e182572083c03554663f41ccc2"
    ),
    "kernels/attention_preprocessing/rope_gather.py": (
        "ee5c6934240b2422f163f3d45985182de05f455428a1a5515bb90e5069b809bb"
    ),
    "kernels/mla/paged_swa.py": (
        "e7f15d39e8f70618bc27531372c4e64c7e46cb337ab6cb062d70bcc5bb55fda2"
    ),
    "kernels/experimental/decode_preparation.py": (
        "3630ed2b42891804f1da68c8c2627cfcb3d17902c0e0cc052fd0bfe78ce55986"
    ),
    "kernels/quantized_matmul/tuned_block_sizes.py": (
        "53d81d86b737b058bc73e0b858a054f561da0a562caf8cffdb5624ee12dc0659"
    ),
    "kernels/deepseek_v4/core_attention/sparse_mla.py": (
        "86b1feb70cce0aca0079b53f15d5284c2d38141d09122cf53ec73cd09ac95f19"
    ),
    "kernels/deepseek_v4/core_attention/csa_gather.py": (
        "0436cb87c08ce455da87301951abaf8431f15e1db4b51d5340969c6526424fd6"
    ),
    "kernels/deepseek_v4/csa_cache_layout.py": (
        "73a65f47ed630091ded000ae46d2795a439afc267a64a30faf6b383c915f6f34"
    ),
    "envs.py": (
        "b34a92495be326a8aa86ae9a68e9d31ae88b952efe8aae94967615080cba22c6"
    ),
}
# The checkouts --vllm-source may hold: dsv41-8438712 (VLLM_CSA2_SOURCE_SHA256)
# and branch dsv41flash-agentx at 1cfca4e, the baseline of record, whose
# csa2 kernel and adapter are the same files.
VLLM_CSA2_CHECKOUTS = {
    "8438712": VLLM_CSA2_SOURCE_SHA256,
    "1cfca4e": {
        **VLLM_CSA2_SOURCE_SHA256,
        "kernels/deepseek_v41/csa2/cache.py": (
            "db06f4d8043b917c93bce35386f05e1a8cbdcc363bb1180a636393a5085d978e"
        ),
        "kernels/deepseek_v41/csa2/pipeline.py": (
            "24edcde6a9c305bcb5e6262afac8773441784ee7f7bbae3a35426146dc4107f1"
        ),
        "envs.py": (
            "81cba764032674277b6738fea963ff017f30f428d00413f104b55059dc4d0d6d"
        ),
    },
}
VLLM_CSA2_PACKAGES = (
    "vllm_torchtpu.models.vllm.deepseek_v41.v2",
    f"{VLLM_KERNELS}.deepseek_v41.csa2",
    f"{VLLM_KERNELS}.attention_preprocessing",
    f"{VLLM_KERNELS}.mla",
    f"{VLLM_KERNELS}.experimental",
    f"{VLLM_KERNELS}.quantized_matmul",
    f"{VLLM_KERNELS}.deepseek_v4.core_attention",
)
VLLM_ADAPTER = "vllm_torchtpu.models.vllm.deepseek_v41.v2.csa2_adapter"
VLLM_LOGGER = "vllm_torchtpu.logger"
# Note (david): csa2_adapter imports the output projections, which its
# attention bridges never call; empty stub modules stand in for them.
VLLM_O_PROJECTION = f"{VLLM_KERNELS}.deepseek_v4.o_projection"
VLLM_OUTPUT_PROJECTION = f"{VLLM_KERNELS}.deepseek_v41.output_projection"
# prepare_main_records imports these while it is traced.
VLLM_TRACED_MODULES = (
    f"{VLLM_KERNELS}.experimental.decode_preparation",
    f"{VLLM_KERNELS}.deepseek_v4.core_attention.sparse_mla",
)
# csa2_adapter.attention's bq: VLLM_SHORT_BQ up to VLLM_SHORT_BQ_TOKENS
# tokens, else VLLM_LONG_BQ.
VLLM_SHORT_BQ = 6
VLLM_LONG_BQ = 16
VLLM_SHORT_BQ_TOKENS = 384
# The SWA owner the vllm_csa2 calls pass: one bank of bf16 SWA_PAGE pages.
VLLM_SWA_OWNER = "bfloat16_pages"
VLLM_SWA_BANKS = 1
# csa2()'s query tile paths (_csa2_kernel): uniform (every request starts at
# a multiple of bq and fills T = B * bq), fixed (one request, bq divides T)
# or ragged (tiles built from the request starts).
UNIFORM_TILES = "uniform"
FIXED_TILES = "fixed"
RAGGED_TILES = "ragged"


def pinned_swa_page(root: Path) -> int:
    """memory_pool.py's SWA_PAGE_TOKENS; fails unless it is SWA_PAGE."""
    text = (root / SGLANG_MEMORY_POOL_PATH).read_text()
    page = int(SWA_PAGE_PATTERN.search(text).group(1))
    if page != SWA_PAGE:
        raise ValueError(
            f"sglang serves {page}-token SWA pages; the caches use {SWA_PAGE}."
        )
    return page


@functools.cache
def load_sglang_csa2(source_root: Path) -> types.SimpleNamespace:
    """The pinned sglang-torchtpu modules of the CSA2 bridges: ops
    (ops/csa2.py) and prep (decode_preparation.py)."""
    root = Path(source_root).expanduser().resolve() / "sglang_tpu"
    verify_sources(
        root,
        SGLANG_CSA2_SOURCE_SHA256,
        f"sglang-torchtpu {SGLANG_DSA_GIT_SHA}",
    )
    if "sglang_tpu" in sys.modules:
        raise RuntimeError(
            "sglang_tpu was imported before the pinned CSA2 source; refusing"
            " to benchmark an ambiguous baseline."
        )
    modules = stub_packages(root, SGLANG_CSA2_PACKAGES)
    modules[SGLANG_MEMORY_POOL] = stub_module(
        SGLANG_MEMORY_POOL, SWA_PAGE_TOKENS=pinned_swa_page(root)
    )
    install_modules(modules)
    with torch_stubs():
        ops = importlib.import_module(f"{SGLANG_MODELS}.ops.csa2")
    prep, _ = (importlib.import_module(name) for name in SGLANG_TRACED_MODULES)
    return types.SimpleNamespace(ops=ops, prep=prep)


@functools.cache
def load_vllm_csa2(source_root: Path) -> types.SimpleNamespace:
    """The pinned vllm-torchtpu modules of the CSA2 adapter: adapter
    (csa2_adapter.py, with its csa2, csa2_pipeline and envs) and prep
    (decode_preparation.py)."""
    root = Path(source_root).expanduser().resolve() / "src" / "vllm_torchtpu"
    checkout = vllm_checkout(root)
    if "vllm_torchtpu" in sys.modules:
        raise RuntimeError(
            "vllm_torchtpu was imported before the pinned CSA2 source; refusing"
            " to benchmark an ambiguous baseline."
        )
    modules = stub_packages(root, VLLM_CSA2_PACKAGES)
    modules[VLLM_LOGGER] = stub_module(
        VLLM_LOGGER, init_logger=logging.getLogger
    )
    modules[VLLM_O_PROJECTION] = stub_module(
        VLLM_O_PROJECTION, wo_a_projection=None
    )
    modules[VLLM_OUTPUT_PROJECTION] = stub_module(VLLM_OUTPUT_PROJECTION)
    install_modules(modules)
    with torch_stubs():
        adapter = importlib.import_module(VLLM_ADAPTER)
    prep, _ = (importlib.import_module(name) for name in VLLM_TRACED_MODULES)
    return types.SimpleNamespace(adapter=adapter, prep=prep, checkout=checkout)


def vllm_checkout(root: Path) -> str:
    """The VLLM_CSA2_CHECKOUTS commit whose files root holds."""
    actual = {
        name: hashlib.sha256((root / name).read_bytes()).hexdigest()
        for name in VLLM_CSA2_SOURCE_SHA256
    }
    matches = [
        commit
        for commit, expected in VLLM_CSA2_CHECKOUTS.items()
        if expected == actual
    ]
    if not matches:
        raise ValueError(
            f"{root} holds none of the vllm-torchtpu checkouts"
            f" {sorted(VLLM_CSA2_CHECKOUTS)}; got sha256 {actual}."
        )
    return matches[0]


@dataclasses.dataclass(frozen=True)
class Csa2Spec:
    """One CSA2 call: request r of q_lens[r] tokens ending at position
    kv_lens[r] - 1, on a layer of compress_ratio (0: SWA only). Its check
    reads the first and last real rows (edge_rows); with checks_longest
    (whole prompts) the status comes from the longest request's last rows
    and the edge rows of at least MIN_CHECK_KEYS keys. A decode or verify
    call pads each request to bucket_q_len tokens, or with None to its
    q_lens, which are then uniform."""

    op: str
    heads: int
    q_lens: tuple[int, ...]
    kv_lens: tuple[int, ...]
    is_extend: bool
    compress_ratio: int
    selection: str | None
    max_context_len: int
    sglang_cos_sin_layout: str
    pool_tokens: int | None
    window_kind: str
    checks_longest: bool = False
    bucket_q_len: int | None = None

    @property
    def page_records(self) -> int:
        return FULL_PAGE // self.compress_ratio

    @property
    def columns(self) -> int:
        return -(-self.max_context_len // FULL_PAGE)


def padded_shape(spec: Csa2Spec) -> tuple[int, int]:
    """(tokens, requests) of sglang's step bucket for the spec's call."""
    from flywheel_tpu.softmax_attention.config import next_pow2

    batch, tokens = len(spec.q_lens), sum(spec.q_lens)
    if spec.is_extend and batch > EXTEND_BATCH:
        raise ValueError(
            f"An extend pads to {EXTEND_BATCH} requests; got {batch}."
        )
    elif spec.is_extend:
        return max(MIN_EXTEND_TOKENS, next_pow2(tokens)), EXTEND_BATCH
    elif spec.bucket_q_len is None and len(set(spec.q_lens)) != 1:
        raise ValueError(
            f"A decode or verify call is uniform; got {spec.q_lens}."
        )
    requests = -(-batch // SERVING_BATCH_MULTIPLE) * SERVING_BATCH_MULTIPLE
    q_len = spec.q_lens[0] if spec.bucket_q_len is None else spec.bucket_q_len
    if tokens > requests * q_len:
        raise ValueError(
            f"{tokens} tokens exceed the bucket of {requests} requests of"
            f" {q_len} tokens."
        )
    return requests * q_len, requests


@dataclasses.dataclass(frozen=True)
class Csa2Layout:
    """A padded call's requests on the host: request r's tokens are rows
    [cu_q_lens[r], cu_q_lens[r + 1]); full_pages (B, columns) and swa_pages
    (B, columns * FULL_PAGE / SWA_PAGE) map logical pages to physical ones,
    page 0 where unmapped; windows (T, 2) holds each real row's SWA window
    [lo, hi) ([0, 0) on padding rows) and swa_minimum (B,) each request's
    replay floor."""

    cu_q_lens: np.ndarray
    kv_lens: np.ndarray
    positions: np.ndarray
    full_pages: np.ndarray
    swa_pages: np.ndarray
    num_full_pages: int
    num_swa_pages: int
    windows: np.ndarray
    swa_minimum: np.ndarray

    @property
    def num_tokens(self) -> int:
        return int(self.cu_q_lens[-1])

    def token_requests(self) -> np.ndarray:
        """The request of each real row."""
        return np.repeat(
            np.arange(len(self.kv_lens)), np.diff(self.cu_q_lens)
        ).astype(np.int32)

    def record_lengths(self, compress_ratio: int) -> np.ndarray:
        """(T,) int32 records each row sees, 0 on padding rows."""
        lengths = (self.positions + 1) // compress_ratio
        is_real = np.arange(len(self.positions)) < self.num_tokens
        return np.where(is_real, lengths, 0).astype(np.int32)


def page_table(rng, shape, spans) -> tuple[np.ndarray, int]:
    """A (requests, columns) int32 table whose spans (request, first column,
    count) hold shuffled physical pages 1..total, and total."""
    total = sum(count for _, _, count in spans)
    shuffled = rng.permutation(total).astype(np.int32) + 1
    table = np.zeros(shape, np.int32)
    first = 0
    for request, column, count in spans:
        table[request, column : column + count] = shuffled[
            first : first + count
        ]
        first += count
    return table, total


def token_windows(kind, cu_q_lens, positions) -> tuple[np.ndarray, np.ndarray]:
    """((T, 2) int32 windows [lo, hi), (B,) int32 replay floors) of a call's
    rows under the window kind."""
    num_requests = len(cu_q_lens) - 1
    q_lens = np.diff(cu_q_lens)
    first = np.where(
        q_lens > 0, positions[np.minimum(cu_q_lens[:-1], len(positions) - 1)], 0
    )
    if kind == BLOCK_WINDOW and q_lens.max() > BLOCK_MAX_QUERIES:
        raise ValueError(
            f"A block window holds at most {BLOCK_MAX_QUERIES} tokens a"
            " request."
        )
    minimum = np.zeros(num_requests, np.int32)
    if kind == FLOOR_WINDOW:
        lifted = (np.arange(num_requests) % 2 == 0) & (q_lens > 0)
        minimum = np.where(lifted, np.maximum(first - FLOOR_DEPTH, 0), 0)
    requests = np.repeat(np.arange(num_requests), q_lens)
    real = positions[: len(requests)].astype(np.int64)
    if kind == BLOCK_WINDOW:
        lo = np.maximum(first[requests] - BLOCK_HISTORY, 0)
        hi = first[requests] + q_lens[requests]
    else:
        lo = np.maximum(real - SWA_WINDOW + 1, minimum[requests])
        lo = np.maximum(lo, 0)
        hi = real + 1
    windows = np.zeros((len(positions), WINDOW_WORDS), np.int32)
    windows[: len(requests)] = np.stack([lo, hi], axis=1)
    return windows, minimum.astype(np.int32)


def csa2_layout(spec: Csa2Spec, rng: np.random.Generator) -> Csa2Layout:
    """The spec's call padded to its bucket, with each request's full pages
    and the SWA pages of its windows mapped."""
    num_tokens, num_requests = padded_shape(spec)
    if len(spec.kv_lens) != len(spec.q_lens) or any(
        q_len > kv_len for q_len, kv_len in zip(spec.q_lens, spec.kv_lens)
    ):
        raise ValueError("Every request needs a kv_len of at least its q_len.")
    elif spec.columns * FULL_PAGE < max(spec.kv_lens):
        raise ValueError("--max-context-len must cover every request's kv_len.")
    q_lens = np.zeros(num_requests, np.int64)
    q_lens[: len(spec.q_lens)] = spec.q_lens
    cu_q_lens = np.concatenate([[0], np.cumsum(q_lens)]).astype(np.int32)
    kv_lens = np.zeros(num_requests, np.int32)
    kv_lens[: len(spec.kv_lens)] = spec.kv_lens
    real = int(cu_q_lens[-1])
    requests = np.repeat(np.arange(num_requests), q_lens)
    positions = np.zeros(num_tokens, np.int32)
    positions[:real] = (
        kv_lens[requests] - cu_q_lens[requests + 1] + np.arange(real)
    )
    windows, swa_minimum = token_windows(spec.window_kind, cu_q_lens, positions)
    real_requests = range(len(spec.q_lens))
    full_pages, num_full_pages = page_table(
        rng,
        (num_requests, spec.columns),
        [(r, 0, -(-int(kv_lens[r]) // FULL_PAGE)) for r in real_requests],
    )
    swa_spans = []
    for r in real_requests:
        first = windows[cu_q_lens[r] : cu_q_lens[r + 1], 0].min() // SWA_PAGE
        last = (int(kv_lens[r]) - 1) // SWA_PAGE
        swa_spans.append((r, first, last - first + 1))
    swa_pages, num_swa_pages = page_table(
        rng, (num_requests, spec.columns * FULL_PAGE // SWA_PAGE), swa_spans
    )
    return Csa2Layout(
        cu_q_lens=cu_q_lens,
        kv_lens=kv_lens,
        positions=positions,
        full_pages=full_pages,
        swa_pages=swa_pages,
        num_full_pages=num_full_pages,
        num_swa_pages=num_swa_pages,
        windows=windows,
        swa_minimum=swa_minimum,
    )


def selected_ids(rng, length: int, selection: str) -> np.ndarray:
    """One token's logical record ids out of length visible records."""
    if selection == ALL_SELECTION and length > TOP_K:
        raise ValueError(f"all selects {length} records, more than {TOP_K}.")
    elif selection == ALL_SELECTION:
        return np.arange(length)
    return rng.choice(length, min(length, TOP_K), replace=False)


def overlap_ids(rng, length: int, common: np.ndarray, selection: str):
    """One token's ids for an overlap selection: the first percent of the
    common ids it sees, the rest distinct random ones, in random order."""
    percent = int(selection.removeprefix(OVERLAP_PREFIX))
    count = min(length, TOP_K)
    kept = common[: count * percent // 100]
    others = np.setdiff1d(np.arange(length), kept)
    drawn = rng.choice(others, count - len(kept), replace=False)
    return rng.permutation(np.concatenate([kept, drawn]))


def common_ids(*, rng, lengths: np.ndarray) -> np.ndarray:
    """A request's common ids, from its tokens' visible record counts:
    TOP_K random ids of the records its first token of at least TOP_K
    records sees, else all of its last token's in random order. When its
    first token sees TOP_K records or more (a chunk late in its context)
    these are TOP_K of that token's records; when it sees fewer (a whole
    prompt from position 0) they are the first TOP_K records, or all of a
    request too short to see TOP_K."""
    enough = np.flatnonzero(lengths >= TOP_K)
    source = lengths[enough[0]] if len(enough) else lengths[-1]
    return selected_ids(rng, source, RANDOM_SELECTION)


def token_ids(rng, length: int, common: np.ndarray, selection: str):
    """One token's logical record ids out of its length visible records,
    common its request's common ids (common_ids), of which it takes those
    it sees."""
    if selection in COMMON_SELECTIONS:
        common = common[common < length]
    if selection == ROTATED_SELECTION and len(common):
        return np.roll(common, -rng.integers(len(common)))
    elif selection in (SHARED_SELECTION, ROTATED_SELECTION):
        return common
    elif selection in OVERLAP_SELECTIONS:
        return overlap_ids(rng, length, common, selection)
    return selected_ids(rng, length, selection)


def selection_rows(spec, layout, rng) -> np.ndarray:
    """(T, TOP_K) int32 logical record ids, -1 padded: random draws each
    token's distinct ids, shared one set per request (common_ids), rotated
    that set with each token's slots rotated by a random offset, overlapP a
    percent P of that set per token and distinct random ids for the rest,
    all every visible record. A token takes only the ids of the set it
    sees: in a whole prompt every token that sees TOP_K records or more
    shares the request's first TOP_K records (overlap100, shared), and an
    earlier one takes the ones it sees, all its own."""
    lengths = layout.record_lengths(spec.compress_ratio)
    rows = np.full((len(lengths), TOP_K), -1, np.int32)
    has_common = spec.selection in COMMON_SELECTIONS
    for request in range(len(layout.kv_lens)):
        first, last = layout.cu_q_lens[request : request + 2]
        common = None
        if has_common and first < last:
            common = common_ids(rng=rng, lengths=lengths[first:last])
        for token in range(first, last):
            ids = token_ids(rng, lengths[token], common, spec.selection)
            rows[token, : len(ids)] = ids
    return rows


def encode_records(latent: jax.Array) -> tuple[jax.Array, jax.Array]:
    """The contract's quantization of bf16 (N, HEAD_DIM) records: (N,
    WORD_LANES) int32 words, byte b of word w dim WORD_LANES b + w, and (N,)
    f32 scales."""
    import jax.numpy as jnp
    from jax import lax

    values = latent.astype(jnp.float32)
    scales = jnp.maximum(jnp.max(jnp.abs(values), axis=1), AMAX_FLOOR) / FP8_MAX
    quantized = (values / scales[:, None]).astype(jnp.float8_e4m3fn)
    planes = lax.bitcast_convert_type(quantized, jnp.uint8).reshape(
        -1, KV_PACKING, WORD_LANES
    )
    words = functools.reduce(
        jnp.bitwise_or,
        (planes[:, b].astype(jnp.uint32) << (8 * b) for b in range(KV_PACKING)),
    )
    return lax.bitcast_convert_type(words, jnp.int32), scales


def dequantized_records(words: jax.Array, scales: jax.Array) -> jax.Array:
    """encode_records' records back as f32 (N, HEAD_DIM)."""
    import jax.numpy as jnp
    from jax import lax

    bits = lax.bitcast_convert_type(words, jnp.uint32)
    planes = jnp.stack(
        [(bits >> (8 * b)) & 0xFF for b in range(KV_PACKING)], axis=1
    ).astype(jnp.uint8)
    values = lax.bitcast_convert_type(planes, jnp.float8_e4m3fn)
    return values.astype(jnp.float32).reshape(-1, HEAD_DIM) * scales[:, None]


def random_records(key: jax.Array, num_records: int):
    """num_records random records under encode_records, filled block by
    block: (words, scales)."""
    import jax
    import jax.numpy as jnp

    @jax.jit
    def fill(block):
        latent = draw_normal(
            jax.random.fold_in(key, block),
            (FILL_RECORDS_PER_BLOCK, HEAD_DIM),
            jnp.bfloat16,
        )
        return encode_records(latent)

    blocks = [
        fill(jnp.int32(block))
        for block in range(-(-num_records // FILL_RECORDS_PER_BLOCK))
    ]
    words = jnp.concatenate([words for words, _ in blocks])[:num_records]
    scales = jnp.concatenate([scales for _, scales in blocks])[:num_records]
    return jax.block_until_ready((words, scales))


def rope_table(max_position: int) -> np.ndarray:
    """(max_position, ROPE_DIM) f32 [cos | sin] of interleaved-pair RoPE."""
    pairs = ROPE_DIM // 2
    frequencies = ROPE_BASE ** (-2.0 * np.arange(pairs) / ROPE_DIM)
    angles = np.arange(max_position)[:, None] * frequencies[None, :]
    return np.concatenate([np.cos(angles), np.sin(angles)], axis=1).astype(
        np.float32
    )


class Csa2Data(NamedTuple):
    """A call's device operands: q (T, H, HEAD_DIM) bf16 with zero padding
    rows, sink (H,) f32, cos_sin (max_context_len, ROPE_DIM) f32, the SWA
    pages; and with a selection the records' words and scales and the (T,
    TOP_K) logical ids selected."""

    q: jax.Array
    sink: jax.Array
    cos_sin: jax.Array
    swa: jax.Array
    words: jax.Array | None
    scales: jax.Array | None
    selected: jax.Array | None


def csa2_data(spec, layout, rng, key) -> Csa2Data:
    """Seeded operands and caches of the spec's call, on device."""
    import jax
    import jax.numpy as jnp

    keys = jax.random.split(key, 4)
    q = draw_normal(
        keys[0], (layout.num_tokens, spec.heads, HEAD_DIM), jnp.bfloat16
    )
    swa_shape = (layout.num_swa_pages + 1, SWA_PAGE, HEAD_DIM)
    data = Csa2Data(
        q=pad_tokens(q, len(layout.positions)),
        sink=jax.random.uniform(keys[1], (spec.heads,), jnp.float32, -1.0, 1.0),
        cos_sin=jnp.asarray(rope_table(spec.max_context_len)),
        swa=draw_normal(keys[2], swa_shape, jnp.bfloat16).at[0].set(0),
        words=None,
        scales=None,
        selected=None,
    )
    if spec.pool_tokens is not None:
        _, swa_pages = serving_pool_pages(spec.pool_tokens)
        data = data._replace(swa=grown(data.swa, swa_pages))
    if spec.compress_ratio == 0:
        return jax.block_until_ready(data)
    num_records = (layout.num_full_pages + 1) * spec.page_records
    words, scales = random_records(keys[3], num_records)
    if spec.pool_tokens is not None:
        full_pages, _ = serving_pool_pages(spec.pool_tokens)
        words, scales = (
            grown(values, full_pages * spec.page_records)
            for values in (words, scales)
        )
    selected = jnp.asarray(selection_rows(spec, layout, rng))
    return jax.block_until_ready(
        data._replace(words=words, scales=scales, selected=selected)
    )


def serving_pool_pages(pool_tokens: int) -> tuple[int, int]:
    """(full pages, SWA pages) of sglang's pools for a KV pool of
    pool_tokens tokens: num_main_records' and num_swa_pages64's page counts,
    each with its reserved page."""
    return (
        -(-(pool_tokens + FULL_PAGE) // FULL_PAGE),
        -(-(pool_tokens + FULL_PAGE) // SWA_PAGE),
    )


def grown(values: jax.Array, rows: int) -> jax.Array:
    """values as the first rows of a pool of rows zero-filled rows: the
    pages in use keep their ids and bytes."""
    import jax
    import jax.numpy as jnp
    from jax import lax

    if rows < values.shape[0]:
        raise ValueError(
            f"--pool-tokens gives {rows} rows; the call uses {values.shape[0]}."
        )
    place = jax.jit(
        lambda pool, used: lax.dynamic_update_slice(
            pool, used, (0,) * used.ndim
        ),
        donate_argnums=(0,),
    )
    return place(jnp.zeros((rows, *values.shape[1:]), values.dtype), values)


@dataclasses.dataclass(frozen=True)
class Csa2Call:
    """One impl's jitted op on its operands: step(args) -> (outputs, args), as
    time_call takes it; attention_out(outputs) is the (T, H, HEAD_DIM)
    output. per_step(per_step_args) is the impl's untimed per-step
    precompute in the same form (shared by a step's layers)."""

    step: Callable
    args: tuple
    attention_out: Callable
    info: dict[str, object]
    per_step: Callable
    per_step_args: tuple


def stateless_step(op: Callable) -> Callable:
    return lambda args: (op(*args), args)


def kernel_bq(bq: int, rows: int, heads: int) -> int:
    """csa2()'s clamp of bq on a call of rows query rows."""
    head_groups = -(-heads // MXU_HEADS)
    return min(bq, rows, BQ_ROWS // (head_groups * BQ_ROWS_PER_HEAD_GROUP))


def sglang_info(sglang, spec: Csa2Spec, layout: Csa2Layout) -> dict:
    """The settings the bridges pick for the call."""
    tokens, requests = len(layout.positions), len(layout.kv_lens)
    info = {
        "bq": kernel_bq(
            bq=sglang.ops._bq(tokens),  # pylint: disable=protected-access
            rows=tokens,
            heads=spec.heads,
        ),
    }
    if spec.compress_ratio:
        is_fused = (
            (tokens, requests) in sglang.prep.MAIN_RECORD_BATCHES
            and spec.columns <= sglang.prep.MAIN_RECORD_MAX_COLUMNS
        )
        info.update(
            gather_chunk_size=sglang.ops.csa2_gather_chunk_size(tokens),
            main_records="fused" if is_fused else "native",
        )
    return info


def sglang_swa_metadata(ops, spec, layout) -> tuple[Callable, tuple]:
    """(the jitted per-step SWA metadata of the spec's window kind, its
    operands): the block window's non-causal metadata, else the causal one
    with each request's replay floor."""
    # pylint: disable=protected-access
    import jax
    import jax.numpy as jnp

    if spec.window_kind == BLOCK_WINDOW:
        metadata = ops._swa_metadata_non_causal
    else:
        metadata = ops._swa_metadata
    args = tuple(
        jnp.asarray(values)
        for values in (
            layout.swa_pages,
            layout.cu_q_lens,
            layout.positions,
            layout.swa_minimum,
        )
    )
    return jax.jit(metadata), args


def check_block_bounds(layout: Csa2Layout, bounds: jax.Array) -> None:
    """Fail unless every real row's window is its request's sglang bounds."""
    requests = layout.token_requests()
    want = np.asarray(bounds)[requests]
    if not np.array_equal(want, layout.windows[: len(requests)]):
        raise ValueError("The block windows differ from sglang's bounds.")


def row_major_on_device(values: jax.Array) -> jax.Array:
    """values on their device in a row-major layout (one relayout, here)."""
    import jax
    from jax.experimental.layout import Format, Layout

    layout = Layout(tuple(range(values.ndim)))
    return jax.device_put(values, Format(layout, values.sharding))


def sglang_jit(fn: Callable, args: tuple, cos_sin_layout: str) -> Callable:
    """fn jitted for args: to the args' own device layouts with a row-major
    RoPE table, else to the default layouts."""
    import jax

    if cos_sin_layout == DEVICE_DEFAULT_LAYOUT:
        return jax.jit(fn)
    return jax.jit(fn, in_shardings=tuple(arg.format for arg in args))


def sglang_swa_bridge(ops, spec, layout, operands, bounds):
    """(sglang's SWA-only bridge, its operands): the non-causal bridge on the
    block window's bounds, else the causal one."""
    # pylint: disable=protected-access
    if spec.window_kind != BLOCK_WINDOW:
        return ops._attend_swa, operands
    check_block_bounds(layout, bounds)
    return ops._attend_swa_non_causal, (*operands, bounds)


def build_sglang_call(spec, layout, data, source: Path) -> Csa2Call:
    """The pinned bridge of the spec's op, called as ops/csa2.py calls it."""
    # pylint: disable=protected-access
    import jax
    import jax.numpy as jnp

    sglang = load_sglang_csa2(source)
    ops = sglang.ops
    cos_sin_layout = spec.sglang_cos_sin_layout
    if cos_sin_layout == ROW_MAJOR_LAYOUT:
        data = data._replace(cos_sin=row_major_on_device(data.cos_sin))
    metadata, metadata_args = sglang_swa_metadata(ops, spec, layout)
    meta, bounds, _ = jax.block_until_ready(metadata(*metadata_args))
    _, starts, positions, _ = metadata_args
    common = (data.swa, starts, positions, data.sink, data.cos_sin, meta)
    call = functools.partial(
        Csa2Call,
        info={**sglang_info(sglang, spec, layout), "per_step": "swa_metadata"},
        per_step=stateless_step(metadata),
        per_step_args=metadata_args,
    )
    if spec.op == ATTEND_SWA:
        operands = (data.q, *common)
        attend, args = sglang_swa_bridge(ops, spec, layout, operands, bounds)
        attend = functools.partial(attend, scale=SM_SCALE)
        attend = sglang_jit(attend, args, cos_sin_layout)
        return call(stateless_step(attend), args, lambda out: out)
    gather = functools.partial(
        ops._gather_attend_main,
        main_page_records=spec.page_records,
        compress_ratio=spec.compress_ratio,
        scale=SM_SCALE,
    )
    main = (data.words, data.scales, data.selected)
    args = (data.q, *main, jnp.asarray(layout.full_pages), *common)
    gather = sglang_jit(gather, args, cos_sin_layout)
    if spec.op == GATHER_ATTEND:
        return call(stateless_step(gather), args, lambda out: out[0])
    _, words, scales, counts = jax.block_until_ready(gather(*args))
    attend = functools.partial(
        ops._attend_gathered, compress_ratio=spec.compress_ratio, scale=SM_SCALE
    )
    args = (data.q, words, scales, counts, *common)
    attend = sglang_jit(attend, args, cos_sin_layout)
    return call(stateless_step(attend), args, lambda out: out)


def vllm_bq(tokens: int) -> int:
    """csa2_adapter.attention's bq for a call of tokens rows."""
    return VLLM_SHORT_BQ if tokens <= VLLM_SHORT_BQ_TOKENS else VLLM_LONG_BQ


def vllm_tile_paths(heads, layout, bq, chunk_size) -> list[str]:
    """The query tile path of each csa2() call of the op: one call on the
    padded T, or one per chunk_size rows as csa2_pipeline splits a gather,
    each with its starts clipped to its chunk."""
    tokens, requests = len(layout.positions), len(layout.kv_lens)
    paths = []
    for offset in range(0, tokens, chunk_size):
        rows = min(chunk_size, tokens - offset)
        call_bq = kernel_bq(bq=bq, rows=rows, heads=heads)
        starts = np.clip(layout.cu_q_lens - offset, 0, rows)
        if rows == requests * call_bq and np.array_equal(
            starts, np.arange(requests + 1) * call_bq
        ):
            paths.append(UNIFORM_TILES)
        elif requests == 1 and rows % call_bq == 0:
            paths.append(FIXED_TILES)
        else:
            paths.append(RAGGED_TILES)
    return paths


def vllm_info(vllm, spec: Csa2Spec, layout: Csa2Layout) -> dict:
    """The settings the adapter picks for the call, the SWA owner it gets,
    and the tile path of each csa2() call (vllm_tile_paths)."""
    tokens, requests = len(layout.positions), len(layout.kv_lens)
    envs = vllm.adapter.envs
    bq = vllm_bq(tokens)
    chunk_size = vllm.adapter.csa2_gather_chunk_size(tokens)
    info = {
        "bq": kernel_bq(bq=bq, rows=tokens, heads=spec.heads),
        "swa_owner": VLLM_SWA_OWNER,
        "swa_page": SWA_PAGE,
        "swa_banks": VLLM_SWA_BANKS,
        "vllm_checkout": vllm.checkout,
        "blocked_rope_gather": envs.TPU_DEEPSEEK_V41_BLOCKED_ROPE_GATHER,
        "onehot_requests": envs.TPU_ONEHOT_TABLE_LOOKUP,
        "csa2_tiles": vllm_tile_paths(
            heads=spec.heads,
            layout=layout,
            bq=bq,
            chunk_size=chunk_size if spec.op == GATHER_ATTEND else tokens,
        ),
    }
    if spec.compress_ratio:
        is_fused = (
            (tokens, requests) in vllm.prep.MAIN_RECORD_BATCHES
            and spec.columns <= vllm.prep.MAIN_RECORD_MAX_COLUMNS
        )
        info.update(
            gather_chunk_size=chunk_size,
            main_records="fused" if is_fused else "native",
            deep_gather=envs.TPU_DEEPSEEK_V41_CSA2_DEEP_GATHER,
        )
    return info


def vllm_swa_metadata(adapter, spec, layout) -> tuple[Callable, tuple]:
    """(the adapter's per-step SWA metadata (_metadata) jitted for bf16
    pages, one page a block, and the spec's window kind, its operands)."""
    # pylint: disable=protected-access
    import jax
    import jax.numpy as jnp

    metadata = functools.partial(
        adapter._metadata,
        page_size=SWA_PAGE,
        page_stride=SWA_PAGE,
        row_offset=0,
        non_causal=spec.window_kind == BLOCK_WINDOW,
    )
    tables = (
        layout.swa_pages,
        layout.cu_q_lens,
        layout.positions,
        layout.swa_minimum,
    )
    return jax.jit(metadata), tuple(jnp.asarray(table) for table in tables)


def vllm_attend_swa(adapter, *, bq: int, is_block: bool) -> Callable:
    """The adapter's _attend_swa on bf16 SWA pages."""
    # pylint: disable=protected-access
    import jax.numpy as jnp

    def attend(q, swa, starts, positions, sink, cos_sin, metadata, bounds):
        return adapter.csa2(
            q,
            None,
            None,
            swa,
            starts,
            positions,
            sink.astype(jnp.float32),
            adapter._inverse_rope(cos_sin, positions),
            swa_metadata=metadata,
            swa_bounds=bounds if is_block else None,
            scale=SM_SCALE,
            bq=bq,
        )

    return attend


def vllm_gather_attend(adapter, *, bq, compress_ratio, page_records):
    """The adapter's _gather_attend on bf16 SWA pages: (output, gathered
    words, gathered scales, counts)."""
    # pylint: disable=protected-access
    import jax.numpy as jnp

    def gather(
        q,
        words,
        scales,
        selected,
        pages,
        swa,
        starts,
        positions,
        sink,
        cos_sin,
        metadata,
    ):
        envs = adapter.envs
        records, counts = adapter.prepare_main_records(
            selected,
            pages,
            starts,
            page_size=page_records,
            onehot_requests=envs.TPU_ONEHOT_TABLE_LOOKUP,
        )
        output, gathered_words, gathered_scales = adapter.csa2_pipeline(
            q,
            words,
            scales,
            records,
            swa,
            starts,
            positions,
            sink.astype(jnp.float32),
            adapter._inverse_rope(cos_sin, positions),
            metadata,
            None,
            counts,
            chunk_size=adapter.csa2_gather_chunk_size(q.shape[0]),
            bq=bq,
            scale=SM_SCALE,
            compress_ratio=compress_ratio,
            deep_gather=envs.TPU_DEEPSEEK_V41_CSA2_DEEP_GATHER,
        )
        return output, gathered_words, gathered_scales, counts

    return gather


def vllm_attend_gathered(adapter, *, bq: int, compress_ratio: int):
    """The adapter's _attend on bf16 SWA pages."""
    # pylint: disable=protected-access
    import jax.numpy as jnp

    def attend(
        q,
        words,
        scales,
        counts,
        swa,
        starts,
        positions,
        sink,
        cos_sin,
        metadata,
    ):
        return adapter.csa2(
            q,
            words,
            scales,
            swa,
            starts,
            positions,
            sink.astype(jnp.float32),
            adapter._inverse_rope(cos_sin, positions),
            swa_metadata=metadata,
            main_lengths=counts,
            compress_ratio=compress_ratio,
            scale=SM_SCALE,
            bq=bq,
        )

    return attend


def build_vllm_call(spec, layout, data, source: Path) -> Csa2Call:
    """The pinned adapter's bridge of the spec's op on bf16 SWA pages
    (vllm_attend_swa, vllm_gather_attend, vllm_attend_gathered), jitted as
    the sglang bridges are (sglang_jit)."""
    import jax
    import jax.numpy as jnp

    vllm = load_vllm_csa2(source)
    adapter = vllm.adapter
    cos_sin_layout = spec.sglang_cos_sin_layout
    if cos_sin_layout == ROW_MAJOR_LAYOUT:
        data = data._replace(cos_sin=row_major_on_device(data.cos_sin))
    metadata, metadata_args = vllm_swa_metadata(adapter, spec, layout)
    meta, bounds, _ = jax.block_until_ready(metadata(*metadata_args))
    _, starts, positions, _ = metadata_args
    common = (data.swa, starts, positions, data.sink, data.cos_sin, meta)
    bq = vllm_bq(len(layout.positions))
    call = functools.partial(
        Csa2Call,
        info={**vllm_info(vllm, spec, layout), "per_step": "swa_metadata"},
        per_step=stateless_step(metadata),
        per_step_args=metadata_args,
    )
    if spec.op == ATTEND_SWA:
        is_block = spec.window_kind == BLOCK_WINDOW
        if is_block:
            check_block_bounds(layout, bounds)
        attend = vllm_attend_swa(adapter, bq=bq, is_block=is_block)
        args = (data.q, *common, bounds)
        attend = sglang_jit(attend, args, cos_sin_layout)
        return call(stateless_step(attend), args, lambda out: out)
    gather = vllm_gather_attend(
        adapter,
        bq=bq,
        compress_ratio=spec.compress_ratio,
        page_records=spec.page_records,
    )
    main = (data.words, data.scales, data.selected)
    args = (data.q, *main, jnp.asarray(layout.full_pages), *common)
    gather = sglang_jit(gather, args, cos_sin_layout)
    if spec.op == GATHER_ATTEND:
        return call(stateless_step(gather), args, lambda out: out[0])
    _, words, scales, counts = jax.block_until_ready(gather(*args))
    attend = vllm_attend_gathered(
        adapter, bq=bq, compress_ratio=spec.compress_ratio
    )
    args = (data.q, words, scales, counts, *common)
    attend = sglang_jit(attend, args, cos_sin_layout)
    return call(stateless_step(attend), args, lambda out: out)


def flywheel_per_step(spec, layout) -> tuple[Callable, tuple]:
    """(the jitted per-step flatten, its operands): the SWA and full page
    tables, and with a window kind the rows' windows, from their (B, ...) and
    (T, 2) device arrays to the op's one-dimensional operands."""
    import jax
    import jax.numpy as jnp

    tables = (layout.swa_pages, layout.full_pages)
    if spec.window_kind != NO_WINDOW:
        tables += (layout.windows,)
    flatten = jax.jit(lambda *arrays: tuple(a.reshape(-1) for a in arrays))
    return flatten, tuple(jnp.asarray(table) for table in tables)


def flywheel_common(layout, data, swa_table) -> tuple:
    """csa2_attention's operands after q: (swa_cache, swa_block_table,
    cu_q_lens, kv_lens, sink, cos_sin), cos_sin flattened here."""
    import jax
    import jax.numpy as jnp

    # Note (david): cos_sin is flattened once at load time in serving.
    cos_sin = jax.block_until_ready(jax.jit(jnp.ravel)(data.cos_sin))
    cu_q_lens, kv_lens = (
        jnp.asarray(values) for values in (layout.cu_q_lens, layout.kv_lens)
    )
    return (data.swa, swa_table, cu_q_lens, kv_lens, data.sink, cos_sin)


def flywheel_selection(spec, layout, data, full_table):
    """The call's Csa2Selection in flywheel's layout: the record pool as
    (pages, page_records, words), the full page table one-dimensional."""
    import jax.numpy as jnp

    from flywheel_tpu.sparse_attention.csa2.attention import Csa2Selection

    return Csa2Selection(
        record_cache=data.words.reshape(-1, spec.page_records, WORD_LANES),
        record_scales=data.scales,
        block_table=full_table,
        topk_indices=data.selected,
        record_lens=jnp.asarray(layout.record_lengths(spec.compress_ratio)),
    )


def build_flywheel_call(spec, layout, data) -> Csa2Call:
    """csa2_attention on the spec's op, on its one-dimensional page tables,
    windows and RoPE table (flattened before the clock)."""
    import jax

    from flywheel_tpu.sparse_attention.csa2.attention import csa2_attention

    flatten, tables = flywheel_per_step(spec, layout)
    swa_table, full_table, *windows = jax.block_until_ready(flatten(*tables))
    windows = windows[0] if windows else None
    common = flywheel_common(layout, data, swa_table)

    def attend(q, swa_windows, *operands, **kwargs):
        return csa2_attention(
            q, *operands, sm_scale=SM_SCALE, swa_windows=swa_windows, **kwargs
        )

    call = functools.partial(
        Csa2Call,
        info={"per_step": "flatten"},
        per_step=stateless_step(flatten),
        per_step_args=tables,
    )
    if spec.op == ATTEND_SWA:
        args = (data.q, windows, *common)
        return call(stateless_step(jax.jit(attend)), args, lambda out: out)
    selection = flywheel_selection(spec, layout, data, full_table)
    gather = jax.jit(
        lambda q, selection, *rest: attend(
            q, *rest, selection=selection, return_gathered=True
        )
    )
    args = (data.q, selection, windows, *common)
    if spec.op == GATHER_ATTEND:
        return call(stateless_step(gather), args, lambda out: out[0])
    _, gathered = jax.block_until_ready(gather(*args))
    attend_gathered = jax.jit(
        lambda q, gathered, *rest: attend(q, *rest, gathered=gathered)
    )
    args = (data.q, gathered, windows, *common)
    return call(stateless_step(attend_gathered), args, lambda out: out)


def build_csa2_call(
    *,
    impl: str,
    spec: Csa2Spec,
    sglang_source: Path | None,
    vllm_source: Path | None,
):
    """(call, layout, data) of impl's op on the spec's seeded call; every
    impl draws the same layout and data."""
    import jax

    if spec.window_kind == BLOCK_WINDOW and spec.op != ATTEND_SWA:
        raise ValueError(
            "A block window runs on attend_swa only, as sglang serves it."
        )
    rng = np.random.default_rng(CSA2_SEED)
    layout = csa2_layout(spec, rng)
    data = csa2_data(spec, layout, rng, jax.random.key(CSA2_SEED))
    if impl == FLYWHEEL_CSA2:
        call = build_flywheel_call(spec, layout, data)
    elif impl == VLLM_CSA2 and vllm_source is None:
        raise ValueError(f"--impl {impl} needs --vllm-source.")
    elif impl == VLLM_CSA2:
        call = build_vllm_call(spec, layout, data, vllm_source)
    elif sglang_source is None:
        raise ValueError(f"--impl {impl} needs --sglang-source.")
    else:
        call = build_sglang_call(spec, layout, data, sglang_source)
    info = {
        "padded_tokens": len(layout.positions),
        "padded_requests": len(layout.kv_lens),
        "table_columns": spec.columns,
        "cos_sin_rows": data.cos_sin.shape[0],
        "cos_sin_layout": (
            spec.sglang_cos_sin_layout
            if impl in TORCHTPU_CSA2_IMPLS
            else DEVICE_DEFAULT_LAYOUT
        ),
        "pool_tokens": spec.pool_tokens,
        "window_kind": spec.window_kind,
        "swa_pool_pages": data.swa.shape[0],
        "record_pool_records": (
            None if data.words is None else data.words.shape[0]
        ),
        **call.info,
    }
    return dataclasses.replace(call, info=info), layout, data


def reference_keys(spec, layout, data, row: int) -> np.ndarray:
    """(keys, HEAD_DIM) f64 keys of a real row: its valid selected records
    dequantized, then its SWA window's rows."""
    import jax.numpy as jnp

    request = layout.token_requests()[row]
    position = int(layout.positions[row])
    window = np.arange(*layout.windows[row])
    swa_rows = (
        layout.swa_pages[request, window // SWA_PAGE] * SWA_PAGE
        + window % SWA_PAGE
    )
    keys = [data.swa.reshape(-1, HEAD_DIM)[jnp.asarray(swa_rows)]]
    if spec.compress_ratio:
        ids = np.asarray(data.selected[row])
        length = (position + 1) // spec.compress_ratio
        slots = np.arange(TOP_K)
        ids = ids[(slots < min(TOP_K, length)) & (ids >= 0) & (ids < length)]
        records = layout.full_pages[request, ids // spec.page_records]
        records = jnp.asarray(
            records * spec.page_records + ids % spec.page_records
        )
        keys.insert(
            0, dequantized_records(data.words[records], data.scales[records])
        )
    return np.concatenate([np.asarray(k, np.float64) for k in keys])


def reference_row(q, keys, sink, cos_sin_row) -> np.ndarray:
    """The contract's attention of one token's (H, HEAD_DIM) q in f64: the
    softmax over keys with the sink in its denominator, then the inverse
    RoPE of the last ROPE_DIM dims."""
    logits = SM_SCALE * q @ keys.T
    maximum = np.maximum(logits.max(axis=1), sink)
    weights = np.exp(logits - maximum[:, None])
    denominator = weights.sum(axis=1) + np.exp(sink - maximum)
    out = (weights / denominator[:, None]) @ keys
    pairs = ROPE_DIM // 2
    cos, sin = cos_sin_row[:pairs], cos_sin_row[pairs:]
    real = out[:, HEAD_DIM - ROPE_DIM :: 2].copy()
    imag = out[:, HEAD_DIM - ROPE_DIM + 1 :: 2].copy()
    out[:, HEAD_DIM - ROPE_DIM :: 2] = real * cos + imag * sin
    out[:, HEAD_DIM - ROPE_DIM + 1 :: 2] = imag * cos - real * sin
    return out


def rows_cos_diff(*, spec, layout, data, out, rows) -> tuple[float, list[int]]:
    """(cos_diff of the output's real rows against the contract's f64
    attention, the keys each row's token sees)."""
    import jax.numpy as jnp

    sink = np.asarray(data.sink, np.float64)
    cos_sin = np.asarray(data.cos_sin, np.float64)
    keys = [reference_keys(spec, layout, data, row) for row in rows]
    want = [
        reference_row(
            np.asarray(data.q[row].astype(jnp.float32), np.float64),
            row_keys,
            sink,
            cos_sin[layout.positions[row]],
        )
        for row, row_keys in zip(rows, keys)
    ]
    got = np.asarray(out[jnp.asarray(rows)].astype(jnp.float32))
    return cos_diff(got, np.stack(want)), [len(row_keys) for row_keys in keys]


def check_csa2(spec, layout, data, out) -> dict[str, object]:
    """The output's cos_diff on its check rows (Csa2Spec) and whether every
    padding row is zero; with checks_longest also the edge rows' cos_diff
    and keys."""
    edge = edge_rows(0, layout.num_tokens)
    diff, edge_keys = rows_cos_diff(
        spec=spec, layout=layout, data=data, out=out, rows=edge
    )
    record = {}
    rows = edge
    if spec.checks_longest:
        longest = int(np.argmax(np.diff(layout.cu_q_lens)))
        first, end = layout.cu_q_lens[longest : longest + 2]
        last = np.arange(max(first, end - CHECK_ROWS), end)
        rows = np.union1d(last, edge[np.asarray(edge_keys) >= MIN_CHECK_KEYS])
        record = {
            "edge_cos_diff": diff,
            "edge_keys": edge_keys,
            "checked_rows": rows.tolist(),
        }
        diff, _ = rows_cos_diff(
            spec=spec, layout=layout, data=data, out=out, rows=rows
        )
    is_padding_zero = not np.asarray(out[layout.num_tokens :]).any()
    is_ok = diff <= COS_DIFF_BOUND and is_padding_zero
    return {
        "cos_diff": diff,
        "cos_diff_bound": COS_DIFF_BOUND,
        "check_rows": len(rows),
        **record,
        "is_padding_zero": is_padding_zero,
        "status": "ok" if is_ok else "check_failed",
    }


def measure_csa2(spec, layout, data, call: Csa2Call) -> dict[str, object]:
    """Time the call (wall-clock, compile_s its first call's), check its last
    output, and time the per-step precompute alone (wall-clock)."""
    timing, outputs = time_call(call.step, call.args)
    checked = check_csa2(spec, layout, data, call.attention_out(outputs))
    per_step, _ = time_call(call.per_step, call.per_step_args)
    return {
        **call.info,
        **timing,
        "wall_ms_per_call": timing["median_ms"],
        "per_step_wall_ms": per_step["median_ms"],
        **checked,
    }


def add_csa2_arguments(*, parser, context_default: str) -> None:
    """A scenario script's CSA2 flags; context_default names the default of
    --max-context-len."""
    parser.add_argument(
        "--csa2-op", choices=CSA2_OPS, help="a CSA2 impl: the op of its call"
    )
    parser.add_argument(
        "--compress-ratio",
        type=int,
        choices=COMPRESS_RATIOS,
        help="a CSA2 op with a selection: its layer's compress ratio",
    )
    parser.add_argument(
        "--selection",
        choices=SELECTIONS,
        help=(
            "a CSA2 op with a selection: random (each token its own distinct"
            " ids), shared (one set per request), rotated (that set, each"
            " token's slots rotated by its own offset), overlapP (P percent"
            " of that set per token, the rest random) or all (every visible"
            " record)"
        ),
    )
    parser.add_argument(
        "--max-context-len",
        type=int,
        help=(
            "a CSA2 impl: the context length that sets the page tables' width"
            " and the RoPE table's rows, as sglang serving sizes them;"
            f" default: {context_default}"
        ),
    )
    parser.add_argument(
        "--sglang-cos-sin-layout",
        choices=COS_SIN_LAYOUTS,
        help=(
            "sglang_csa2 and vllm_csa2: the RoPE table's device layout;"
            " row_major (default) is read by the row take as it is,"
            " device_default is the array's default layout"
        ),
    )
    parser.add_argument(
        "--vllm-source",
        type=Path,
        help=(
            "vllm_csa2: a tree whose src/vllm_torchtpu holds the files of"
            f" a vllm-torchtpu checkout in {sorted(VLLM_CSA2_CHECKOUTS)}"
        ),
    )
    parser.add_argument(
        "--pool-tokens",
        type=int,
        help=(
            "a CSA2 impl: KV pool tokens that size the record and SWA pools"
            " as sglang's pool does, the call's pages first; default: only"
            " the pages the call uses"
        ),
    )
    parser.add_argument(
        "--swa-window",
        choices=SWA_WINDOW_KINDS,
        help=(
            "a CSA2 impl: none (each token's causal window, default), block"
            " (sglang's non-causal DSpark draft block, attend_swa) or floor"
            " (a replay floor on every other request)"
        ),
    )


def csa2_args_error(args) -> str | None:
    """Why the CSA2 flags (add_csa2_arguments) do not fit the impl or each
    other, or None."""
    flags = (
        args.csa2_op,
        args.compress_ratio,
        args.selection,
        args.max_context_len,
        args.sglang_cos_sin_layout,
        args.pool_tokens,
        args.swa_window,
        args.vllm_source,
    )
    has_selection = (args.compress_ratio, args.selection) != (None, None)
    if args.impl not in CSA2_IMPLS and flags != (None,) * len(flags):
        return f"--impl {args.impl} takes no CSA2 flags"
    elif args.impl not in CSA2_IMPLS:
        return None
    elif args.impl == SGLANG_CSA2 and args.sglang_source is None:
        return f"--impl {args.impl} needs --sglang-source"
    elif args.impl == VLLM_CSA2 and args.vllm_source is None:
        return f"--impl {args.impl} needs --vllm-source"
    elif args.impl != VLLM_CSA2 and args.vllm_source is not None:
        return "--vllm-source applies to vllm_csa2 only"
    elif (
        args.impl not in TORCHTPU_CSA2_IMPLS
        and args.sglang_cos_sin_layout is not None
    ):
        return (
            "--sglang-cos-sin-layout applies to sglang_csa2 and vllm_csa2 only"
        )
    elif args.csa2_op is None:
        return f"--impl {args.impl} needs --csa2-op"
    elif args.swa_window == BLOCK_WINDOW and args.csa2_op != ATTEND_SWA:
        return f"--swa-window {BLOCK_WINDOW} runs on --csa2-op {ATTEND_SWA}"
    elif args.csa2_op == ATTEND_SWA and has_selection:
        return (
            f"--csa2-op {ATTEND_SWA} takes no --compress-ratio or --selection"
        )
    elif args.csa2_op != ATTEND_SWA and None in (
        args.compress_ratio,
        args.selection,
    ):
        return (
            f"--csa2-op {args.csa2_op} needs --compress-ratio and --selection"
        )
    return None


def csa2_cell_fields(args) -> dict[str, object]:
    """A CSA2 cell's fields from its flags: csa2_op, compress_ratio (0: SWA
    only), selection, max_context_len, sglang_cos_sin_layout, pool_tokens
    and csa2_window."""
    return {
        "csa2_op": args.csa2_op,
        "compress_ratio": args.compress_ratio or 0,
        "selection": args.selection,
        "max_context_len": args.max_context_len,
        "sglang_cos_sin_layout": args.sglang_cos_sin_layout or ROW_MAJOR_LAYOUT,
        "pool_tokens": args.pool_tokens,
        "csa2_window": args.swa_window or NO_WINDOW,
    }


def csa2_op_tag(*, op: str, compress_ratio: int, selection: str | None) -> str:
    """A CSA2 cell's op and, with records, its ratio and selection, for its
    key."""
    if compress_ratio:
        return f"{op}-r{compress_ratio}-{selection}"
    return op


def csa2_settings_tag(
    *,
    max_context_len: int | None,
    pool_tokens: int | None,
    sglang_cos_sin_layout: str,
    window_kind: str,
) -> str:
    """A CSA2 cell's settings off their defaults, for its key."""
    tag = ""
    if max_context_len is not None:
        tag += f"-ctx{max_context_len}"
    if pool_tokens is not None:
        tag += f"-pool{pool_tokens}"
    if sglang_cos_sin_layout != ROW_MAJOR_LAYOUT:
        tag += f"-cos{sglang_cos_sin_layout}"
    if window_kind != NO_WINDOW:
        tag += f"-w{window_kind}"
    return tag


def cell_spec(
    *,
    cell,
    q_lens,
    kv_lens,
    is_extend: bool,
    checks_longest: bool = False,
    bucket_q_len: int | None = None,
) -> Csa2Spec:
    """The call of a CSA2 cell (csa2_cell_fields) on requests of q_lens
    tokens ending at kv_lens, padded to requests of bucket_q_len tokens
    (Csa2Spec); the context length defaults to the longest kv_len."""
    return Csa2Spec(
        op=cell.csa2_op,
        heads=cell.heads,
        q_lens=tuple(q_lens),
        kv_lens=tuple(kv_lens),
        is_extend=is_extend,
        compress_ratio=cell.compress_ratio,
        selection=cell.selection,
        max_context_len=cell.max_context_len or max(kv_lens),
        sglang_cos_sin_layout=cell.sglang_cos_sin_layout,
        pool_tokens=cell.pool_tokens,
        window_kind=cell.csa2_window,
        checks_longest=checks_longest,
        bucket_q_len=bucket_q_len,
    )
