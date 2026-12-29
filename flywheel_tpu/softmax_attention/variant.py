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

"""Hashable attention options and the corresponding traced operands.

The kernels implement the math directly. Only the static options participate
in dispatch and JIT cache keys; sink logits, descales and runtime offsets
remain operands.
"""

import dataclasses
from typing import NamedTuple

import jax

from flywheel_tpu.softmax_attention.config import LOG2E

# The Variant fields a tuned block entry may vary in (matches_tuned_table).
TUNED_TABLE_FIELDS = ("softmax_scale", "causal", "has_sinks", "return_lse")


def fused_q_scale(softmax_scale: float, softcap: float) -> float:
    # Note (david): the kernel softmax runs in log2 units, so log2(e) rides in
    # the fused Q scale. With softcap, Q takes softmax_scale / softcap instead
    # and the kernel applies log2(e) after its tanh.
    if softcap == 0.0:
        return softmax_scale * LOG2E
    else:
        return softmax_scale / softcap


class VariantOperands(NamedTuple):
    """The traced values a kernel takes in one kernel run, each set
    exactly when its Variant flag is.

    causal_offset: runtime_causal_offset's int32 scalar, read from SMEM.
    q_scale / v_scale: has_kv_scales' f32 scalars, the Q scale times K's
      descale (q_scale * k_descale) and V's descale.
    sinks_smem_ref: has_sinks' SMEM (nheads,) float32 sink logits in log2
      units.
    """

    causal_offset: jax.Array | None = None
    q_scale: jax.Array | None = None
    v_scale: jax.Array | None = None
    sinks_smem_ref: jax.Ref | None = None


@dataclasses.dataclass(frozen=True, kw_only=True)
class Variant:
    """Static elementwise math of one attention build.

    softmax_scale multiplies q @ k^T, and softcap > 0 applies
    tanh(scores / softcap) * softcap to the scaled scores. causal and
    window_size are flash_attn's: window_size is the (left, right) reach
    around the diagonal, -1 unbounded, and causal forces the right one to 0.
    The diagonal is shifted by causal_offset, so query i sees key j iff
    i + causal_offset - left <= j <= i + causal_offset + right.
    runtime_causal_offset moves that offset into a device-side int32 scalar
    operand (dense causal only; causal_offset stays 0). has_sinks: the build
    takes (nheads,) sink logits, each joining its head's softmax denominator.
    has_kv_scales: the build takes K and V descales as runtime scalars; K's
    multiplies every score and V's the output. return_lse adds the natural-log
    lse output.
    """

    softmax_scale: float
    softcap: float = 0.0
    causal: bool = False
    window_size: tuple[int, int] = (-1, -1)
    causal_offset: int = 0
    runtime_causal_offset: bool = False
    has_sinks: bool = False
    has_kv_scales: bool = False
    return_lse: bool = False

    def __post_init__(self) -> None:
        # A Variant keys functools caches and jit statics, so every field must
        # be a hashable Python value; make_variant converts the user's.
        for name in ("softmax_scale", "softcap"):
            if type(getattr(self, name)) is not float:
                raise TypeError(
                    f"{name} must be a Python float; got"
                    f" {type(getattr(self, name)).__name__}."
                )
        for name in (
            "causal",
            "runtime_causal_offset",
            "has_sinks",
            "has_kv_scales",
            "return_lse",
        ):
            if type(getattr(self, name)) is not bool:
                raise TypeError(f"{name} must be a bool.")
        if type(self.window_size) is not tuple or len(self.window_size) != 2:
            raise TypeError(
                "window_size must be a (left, right) tuple; got"
                f" {self.window_size!r}."
            )
        if type(self.causal_offset) is not int:
            raise TypeError(
                "causal_offset must be a Python int (a traced offset is"
                " runtime_causal_offset's operand); got"
                f" {type(self.causal_offset).__name__}."
            )
        if self.runtime_causal_offset and self.causal_offset != 0:
            raise ValueError(
                "a runtime causal offset replaces the static one, so"
                f" causal_offset must stay 0; got {self.causal_offset}."
            )
        if self.softcap < 0.0:
            raise ValueError(
                f"softcap must be non-negative; got {self.softcap}."
            )

    @property
    def q_scale(self) -> float:
        """The scale applied in-kernel to each staged Q tile (fused_q_scale):
        the softmax runs in exp2, so Q reaches the QK matmul multiplied by
        log2(e), or by 1 / softcap under a softcap."""
        return float(fused_q_scale(self.softmax_scale, self.softcap))

    @property
    def log2_softcap(self) -> float:
        """The softcap in the log2 units of the kernel's scores."""
        # Note (david): Q carries softmax_scale / softcap rather than log2(e),
        # so the log2(e) the exp2 softmax needs is folded into the tanh output
        # scale; 0.0 stays 0.0, so the kernel never traces the tanh.
        return self.softcap * LOG2E

    @property
    def matches_tuned_table(self) -> bool:
        """Whether dispatch may use a tuned block entry for this variant.

        The tuned entries key on causal and return_lse, scale-free blocks
        serve every softmax_scale, and sink builds share the sink-free entries;
        every other field was never measured, so it must hold its default. A
        new field thus keeps its builds on the analytic blocks until it is
        measured and named in TUNED_TABLE_FIELDS.
        """
        return all(
            getattr(self, field.name) == field.default
            for field in dataclasses.fields(self)
            if field.name not in TUNED_TABLE_FIELDS
        )

    @property
    def window(self) -> tuple[int | None, int | None]:
        """The mask's (left, right) reach around the shifted diagonal, None
        unbounded; (None, None) masks nothing."""
        left = None if self.window_size[0] == -1 else self.window_size[0]
        # Note (david): window semantics: causal forces the right bound to 0,
        # and -1 means unbounded.
        if self.causal:
            right = 0
        elif self.window_size[1] == -1:
            right = None
        else:
            right = self.window_size[1]
        return left, right

    def with_lse(self, return_lse: bool) -> "Variant":
        """This variant, returning lse or not."""
        return dataclasses.replace(self, return_lse=return_lse)

    def with_causal_offset(self, causal_offset: int) -> "Variant":
        """This variant with its mask's diagonal shifted by causal_offset."""
        return dataclasses.replace(self, causal_offset=causal_offset)

    def without_mask(self) -> "Variant":
        """This variant with no causal or window mask, for a build whose
        schedule applies the mask instead (the per-seq ones)."""
        return dataclasses.replace(self, causal=False, window_size=(-1, -1))

    def check_paged_window(self) -> None:
        """Raise unless the mask's right bound is 0 (causal) or unbounded: a
        paged KV cache's schedule bounds a row's keys on the right only at the
        causal diagonal."""
        if self.window[1] not in (None, 0):
            raise NotImplementedError(
                "a paged KV cache takes a window right bound of -1 (unbounded)"
                f" or 0 (causal) only; got window_size={self.window_size}."
            )

    def check_sinks_operand(self, sinks: jax.Array | None) -> None:
        """Raise unless sinks is given exactly when has_sinks."""
        if (sinks is not None) != self.has_sinks:
            raise ValueError(
                "sinks must be passed exactly when the Variant has_sinks; got"
                f" has_sinks={self.has_sinks} and"
                f" sinks={None if sinks is None else sinks.shape}."
            )

    def check_operands(self, operands: VariantOperands) -> None:
        """Assert that operands holds exactly the traced values the flags
        name."""
        assert (
            operands.causal_offset is not None
        ) == self.runtime_causal_offset, operands
        assert (operands.q_scale is not None) == self.has_kv_scales, operands
        assert (operands.v_scale is not None) == self.has_kv_scales, operands
        assert (operands.sinks_smem_ref is not None) == self.has_sinks, operands

    def mask_offset(self, operands: VariantOperands) -> int | jax.Array:
        """The causal offset the mask shifts query positions by: the static
        causal_offset, or the runtime scalar."""
        if self.runtime_causal_offset:
            return operands.causal_offset
        else:
            return self.causal_offset

    def check_backward(self) -> None:
        """Raise NotImplementedError for what the backward kernel lacks: it
        takes softmax_scale, causal and a static causal_offset, and nothing
        else of a Variant (return_lse only shapes the forward)."""
        if self.window_size != (-1, -1):
            unsupported = "window_size"
        elif self.softcap != 0.0:
            unsupported = "softcap"
        elif self.has_sinks:
            unsupported = "learnable_sink"
        elif self.runtime_causal_offset:
            unsupported = "a runtime causal_offset"
        elif self.has_kv_scales:
            unsupported = "k_descale / v_descale"
        else:
            return
        raise NotImplementedError(
            f"The TPU backward kernel does not support {unsupported}; that"
            " configuration is forward-only."
        )
