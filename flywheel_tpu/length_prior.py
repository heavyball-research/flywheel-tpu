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

"""Shared batch-length prior for compile-time block selection.

A compiled build knows the static shape (batch, heads, dim, dtype, page size)
and the device, not the individual sequence lengths. This module provides the
shared mixture of length distributions used to estimate costs from that static
information. WORKLOAD_PRIOR is a deployment assumption and may be replaced by
workload-specific statistics.

A batch sums many independent requests, so its item count concentrates near
batch * E[ceil(w / B)]; the cost evaluates the step count at that mean rather
than the exact expectation of ceil(items / items_per_step).
"""

from __future__ import annotations

import dataclasses
import math
import statistics

_NORMAL = statistics.NormalDist()


def item_work_fraction(valid_fraction: float, floor_fraction: float) -> float:
    """The work of an item holding x of its block, in full blocks.

    An item pays floor_fraction even at a tiny valid length, and the remaining
    work ramps in linearly over the upper half of the block. A floor of 1.0 is
    the full-block model.
    """
    if floor_fraction >= 1.0:
        return 1.0
    ramp = min(max(2.0 * valid_fraction - 1.0, 0.0), 1.0)
    return floor_fraction + (1.0 - floor_fraction) * ramp


def component_quantiles(
    component: LengthComponent, *, capacity: int, count: int = 128
) -> tuple[float, ...]:
    """A component's lengths at the midpoints of count equal-mass bins.

    Clipped to [1, capacity], the largest length the block table can hold.
    """
    if component.pareto_alpha:
        alpha = component.pareto_alpha
        if alpha <= 1.0:
            raise ValueError(f"Pareto alpha must exceed 1; got {alpha}.")
        scale = component.mean * (alpha - 1.0) / alpha
        values = [
            scale * (1.0 - (index + 0.5) / count) ** (-1.0 / alpha)
            for index in range(count)
        ]
    else:
        variance = math.log1p(component.cv**2)
        location = math.log(component.mean) - 0.5 * variance
        spread = math.sqrt(variance)
        values = [
            math.exp(location + spread * _NORMAL.inv_cdf((index + 0.5) / count))
            for index in range(count)
        ]
    return tuple(min(max(value, 1.0), float(capacity)) for value in values)


@dataclasses.dataclass(frozen=True)
class LengthComponent:
    """One log-normal or Pareto piece of a length distribution.

    A Pareto piece carries pareto_alpha > 0 and reads mean as its mean;
    otherwise the piece is log-normal with mean and cv. A zero cv is a fixed
    length.
    """

    weight: float
    mean: float
    cv: float = 0.0
    pareto_alpha: float = 0.0

    def quantiles(
        self, *, capacity: int, count: int = 128
    ) -> tuple[float, ...]:
        return component_quantiles(self, capacity=capacity, count=count)


@dataclasses.dataclass(frozen=True)
class LengthBase:
    """One workload: a length distribution, its share of the traffic, and
    the mean the distribution is scaled to."""

    name: str
    weight: float
    mean: float
    components: tuple[LengthComponent, ...]

    def expected_ceil(
        self, block_kv: int, *, capacity: int, count: int = 128
    ) -> float:
        """E[ceil(len / block_kv)] under this workload's distribution."""
        if block_kv <= 0:
            raise ValueError(f"block_kv must be positive; got {block_kv}.")
        total = 0.0
        for component in self.components:
            quantiles = component.quantiles(capacity=capacity, count=count)
            per_component = (
                sum(math.ceil(length / block_kv) for length in quantiles)
                / count
            )
            total += component.weight * per_component
        return total

    def expected_work_fraction(
        self,
        block_kv: int,
        floor_fraction: float,
        *,
        capacity: int,
        count: int = 128,
    ) -> float:
        """E[g] over this workload's items: E[sum of g] / E[items].

        A request's items are full except its last, so the sum of its items'
        work is ceil(len / block) - 1 + g(remainder / block).
        """
        if block_kv <= 0:
            raise ValueError(f"block_kv must be positive; got {block_kv}.")
        if floor_fraction >= 1.0:
            return 1.0
        numerator = 0.0
        denominator = 0.0
        for component in self.components:
            quantiles = component.quantiles(capacity=capacity, count=count)
            component_numerator = 0.0
            component_denominator = 0.0
            for length in quantiles:
                items = max(math.ceil(length / block_kv), 1)
                remainder = length - (items - 1) * block_kv
                component_numerator += (
                    items
                    - 1
                    + item_work_fraction(remainder / block_kv, floor_fraction)
                )
                component_denominator += items
            numerator += component.weight * component_numerator / count
            denominator += component.weight * component_denominator / count
        return numerator / denominator

    def scaled_to(self, mean: float) -> "LengthBase":
        """A copy of this workload whose components are scaled to a new mean.

        Every component's mean scales by mean / self.mean; its weight, cv and
        Pareto alpha are unchanged, and so are this workload's name and
        traffic share.
        """
        if mean <= 0.0:
            raise ValueError(f"mean must be positive; got {mean}.")
        if self.mean <= 0.0:
            raise ValueError(f"cannot scale a workload with mean {self.mean}.")
        factor = mean / self.mean
        return dataclasses.replace(
            self,
            mean=mean,
            components=tuple(
                dataclasses.replace(component, mean=component.mean * factor)
                for component in self.components
            ),
        )

    def expected_padded_ceil(
        self, block: int, offset: float, *, capacity: int, count: int = 128
    ) -> float:
        """E[ceil((len + offset) / block)] under this workload."""
        if block <= 0:
            raise ValueError(f"block must be positive; got {block}.")
        total = 0.0
        for component in self.components:
            quantiles = component.quantiles(capacity=capacity, count=count)
            per_component = (
                sum(
                    math.ceil((length + offset) / block) for length in quantiles
                )
                / count
            )
            total += component.weight * per_component
        return total

    def expected_tile_and_step(
        self,
        tile: int,
        chunk: int,
        *,
        offset: float,
        capacity: int,
        count: int = 128,
    ) -> tuple[float, float]:
        """One sequence's expected (tiles, steps) under this workload.

        A tile holds `tile` rows and runs `tile / chunk` math chunks; a
        sequence of L + offset rows therefore needs
        tiles = ceil((L + offset) / tile) tiles and
        steps = (tiles - 1) * (tile / chunk) + ceil(last_rows / chunk)
        steps, where last_rows is the final tile's occupancy.
        """
        if tile <= 0:
            raise ValueError(f"tile must be positive; got {tile}.")
        if chunk <= 0:
            raise ValueError(f"chunk must be positive; got {chunk}.")
        if tile % chunk != 0:
            raise ValueError(
                f"chunk must divide tile; got tile={tile}, chunk={chunk}."
            )
        chunks_per_tile = tile // chunk
        total_tiles = 0.0
        total_steps = 0.0
        for component in self.components:
            quantiles = component.quantiles(capacity=capacity, count=count)
            component_tiles = 0
            component_steps = 0
            for length in quantiles:
                padded = length + offset
                tiles = math.ceil(padded / tile)
                if tiles <= 0:
                    continue
                last_rows = padded - (tiles - 1) * tile
                component_tiles += tiles
                component_steps += (tiles - 1) * chunks_per_tile + math.ceil(
                    last_rows / chunk
                )
            total_tiles += component.weight * component_tiles / count
            total_steps += component.weight * component_steps / count
        return total_tiles, total_steps

    def quantile(
        self, level: float, *, capacity: int, count: int = 2048
    ) -> float:
        """The mixture's length quantile at `level`, clipped to [1, capacity].

        The mixture CDF sums the components' analytic CDFs by weight and the
        inverse is found by bisection, so overlapping components are handled
        and the result is monotone in `level`. `count` is accepted for
        interface symmetry with the other helpers; the analytic inversion does
        not sample, so it is unused.
        """
        if not 0.0 < level < 1.0:
            raise ValueError(f"level must lie in (0, 1); got {level}.")
        if capacity <= 0:
            raise ValueError(f"capacity must be positive; got {capacity}.")
        del count
        total_weight = sum(component.weight for component in self.components)
        if total_weight <= 0.0:
            raise ValueError("the mixture's component weights must sum > 0.")
        for component in self.components:
            if component.mean <= 0.0:
                raise ValueError(
                    f"component mean must be positive; got {component.mean}."
                )
            if component.pareto_alpha and component.pareto_alpha <= 1.0:
                raise ValueError(
                    f"Pareto alpha must exceed 1; got {component.pareto_alpha}."
                )
        low = 1.0
        high = float(capacity)
        if _mixture_cdf(self, high) < level:
            return high
        if _mixture_cdf(self, low) >= level:
            return low
        for _ in range(200):
            middle = 0.5 * (low + high)
            if middle <= low or middle >= high:
                break
            if _mixture_cdf(self, middle) < level:
                low = middle
            else:
                high = middle
        return high


def _lognormal(weight: float, mean: float, cv: float) -> LengthComponent:
    return LengthComponent(weight, mean, cv=cv)


def _pareto(weight: float, mean: float, alpha: float) -> LengthComponent:
    return LengthComponent(weight, mean, pareto_alpha=alpha)


# Traffic share of each sequence-length scale and shape in the default prior.
# These weights are deployment assumptions rather than fitted parameters.
_SCALES = ((512.0, 0.40), (2048.0, 0.45), (8192.0, 0.15))
_SHAPES = (
    ("lognormal_cv0.5", 0.30, lambda mean: (_lognormal(1.0, mean, 0.5),)),
    ("lognormal_cv1.5", 0.40, lambda mean: (_lognormal(1.0, mean, 1.5),)),
    (
        "pareto_mix",
        0.20,
        lambda mean: (
            _lognormal(0.75, 0.7 * mean, 0.8),
            _pareto(0.25, 1.9 * mean, 1.5),
        ),
    ),
    (
        "bimodal",
        0.10,
        lambda mean: (
            _lognormal(0.7, 0.5 * mean, 0.5),
            _lognormal(0.3, 13.0 / 6.0 * mean, 0.8),
        ),
    ),
)


def _build_prior() -> tuple[LengthBase, ...]:
    bases = []
    for scale, scale_weight in _SCALES:
        for name, shape_weight, components in _SHAPES:
            bases.append(
                LengthBase(
                    f"{name}@{int(scale)}",
                    scale_weight * shape_weight,
                    scale,
                    components(scale),
                )
            )
    return tuple(bases)


WORKLOAD_PRIOR = _build_prior()


def bases_at_mean(mean: float) -> tuple[LengthBase, ...]:
    """The four canonical shapes, each scaled to the same mean.

    Only the shape split is used: lognormal_cv0.5 (0.30), lognormal_cv1.5
    (0.40), pareto_mix (0.20) and bimodal (0.10). The scale split of
    WORKLOAD_PRIOR does not apply because the mean is given, so the four
    bases carry the shape weights and their weights sum to 1.
    """
    if mean <= 0.0:
        raise ValueError(f"mean must be positive; got {mean}.")
    return tuple(
        LengthBase(
            f"{name}@{int(mean)}",
            shape_weight,
            mean,
            components(mean),
        )
        for name, shape_weight, components in _SHAPES
    )


def bases_at_mean_given_max(
    mean: float,
    max_seqlen: int,
    nseqs: int,
    *,
    capacity: int,
    tau: float = 2.0,
) -> tuple[LengthBase, ...]:
    """The four shapes reweighted by the observed batch maximum.

    A build knows max_seqlen at compile time but not the individual
    lengths. Treating the batch as nseqs draws from a shape family, the
    likelihood of the observed maximum is n * f(m) * F(m) ** (n - 1) (the
    density of the largest order statistic). Each family's prior weight is
    multiplied by that likelihood raised to tau and renormalised, so a
    batch with one dominant request favours the heavy-tailed shapes and a
    batch whose maximum is near its mean favours the flat ones. Conditioning
    on the observed maximum reweights the shapes without changing the form or
    basis of the prior.
    """
    if mean <= 0.0:
        raise ValueError(f"mean must be positive; got {mean}.")
    if max_seqlen <= 0 or nseqs <= 0 or capacity <= 0:
        raise ValueError(
            "max_seqlen, nseqs and capacity must be positive; got "
            f"{max_seqlen=}, {nseqs=}, {capacity=}."
        )
    bases = bases_at_mean(mean)
    observed = min(float(max_seqlen), float(capacity))
    weights = []
    for base in bases:
        cdf = min(max(_mixture_cdf(base, observed), 0.0), 1.0)
        if observed >= capacity:
            likelihood = cdf**nseqs
        else:
            density = sum(
                component.weight * _component_pdf(component, observed)
                for component in base.components
            )
            likelihood = nseqs * density * cdf ** (nseqs - 1)
        weights.append(base.weight * max(likelihood, 1e-300) ** tau)
    total = sum(weights)
    if total <= 0.0:
        return bases
    return tuple(
        dataclasses.replace(base, weight=weight / total)
        for base, weight in zip(bases, weights)
    )


def _component_pdf(component: LengthComponent, value: float) -> float:
    """A component's density at value, from its closed form."""
    if value <= 0.0:
        return 0.0
    if component.pareto_alpha:
        alpha = component.pareto_alpha
        scale = component.mean * (alpha - 1.0) / alpha
        if value <= scale:
            return 0.0
        return alpha * scale**alpha / value ** (alpha + 1.0)
    variance = math.log1p(component.cv**2)
    if variance == 0.0:
        return 0.0
    location = math.log(component.mean) - 0.5 * variance
    spread = math.sqrt(variance)
    z = (math.log(value) - location) / spread
    return math.exp(-0.5 * z * z) / (value * spread * math.sqrt(2.0 * math.pi))


def _component_cdf(component: LengthComponent, value: float) -> float:
    """A component's CDF at value, from its closed form."""
    if value <= 0.0:
        return 0.0
    if component.pareto_alpha:
        alpha = component.pareto_alpha
        scale = component.mean * (alpha - 1.0) / alpha
        if value <= scale:
            return 0.0
        return 1.0 - (scale / value) ** alpha
    variance = math.log1p(component.cv**2)
    if variance == 0.0:
        return 1.0 if value >= component.mean else 0.0
    location = math.log(component.mean) - 0.5 * variance
    spread = math.sqrt(variance)
    return _NORMAL.cdf((math.log(value) - location) / spread)


def _mixture_cdf(base: LengthBase, value: float) -> float:
    """The weighted mixture CDF of one base at value."""
    total_weight = sum(component.weight for component in base.components)
    total = sum(
        component.weight * _component_cdf(component, value)
        for component in base.components
    )
    return total / total_weight
