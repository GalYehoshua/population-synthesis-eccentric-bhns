"""Probability distributions used to sample initial conditions.

Each distribution exposes ``sample(rng)`` and ``pdf(x)``. The pdf is kept so that
runs drawn from a convenient *proposal* distribution can later be re-weighted to an
astrophysical *target* population when converting outcome fractions into rates.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from bhns_scatter.constants import DEFAULT_PRIMARY_POWER_LAW_SLOPE


class Distribution:
    def sample(self, rng: np.random.Generator) -> float:
        raise NotImplementedError

    def pdf(self, x):
        raise NotImplementedError


@dataclass(frozen=True)
class Uniform(Distribution):
    low: float
    high: float

    def __post_init__(self):
        if not self.low < self.high:
            raise ValueError(f"Uniform requires low < high, got {self.low}, {self.high}")

    def sample(self, rng):
        return float(rng.uniform(self.low, self.high))

    def pdf(self, x):
        x = np.asarray(x, dtype=float)
        return np.where((x >= self.low) & (x <= self.high), 1.0 / (self.high - self.low), 0.0)


@dataclass(frozen=True)
class LogUniform(Distribution):
    low: float
    high: float

    def __post_init__(self):
        if not 0.0 < self.low < self.high:
            raise ValueError(f"LogUniform requires 0 < low < high, got {self.low}, {self.high}")

    def sample(self, rng):
        return float(np.exp(rng.uniform(np.log(self.low), np.log(self.high))))

    def pdf(self, x):
        x = np.asarray(x, dtype=float)
        inside = (x >= self.low) & (x <= self.high)
        return np.where(inside, 1.0 / (np.where(inside, x, 1.0) * np.log(self.high / self.low)), 0.0)


@dataclass(frozen=True)
class Fixed(Distribution):
    value: float

    def sample(self, rng):
        return self.value

    def pdf(self, x):
        # Delta function: unit weight at the fixed value (cancels in proposal/target ratios).
        return np.where(np.asarray(x, dtype=float) == self.value, 1.0, 0.0)


@dataclass(frozen=True)
class PowerLaw(Distribution):
    low: float
    high: float
    slope: float = DEFAULT_PRIMARY_POWER_LAW_SLOPE

    def __post_init__(self):
        if not (np.isfinite(self.low) and np.isfinite(self.high) and np.isfinite(self.slope)
                and 0.0 < self.low < self.high):
            raise ValueError("PowerLaw needs 0 < low < high and a finite slope")

    @property
    def integral(self) -> float:
        p = self.slope + 1.0
        if p == 0.0:
            return float(np.log(self.high / self.low))
        return float(self.low**p * np.expm1(p * np.log(self.high / self.low)) / p)

    def sample(self, rng):
        p = self.slope + 1.0
        if p == 0.0:
            return LogUniform(self.low, self.high).sample(rng)
        span = np.expm1(p * np.log(self.high / self.low))
        return float(self.low * np.exp(np.log1p(rng.random() * span) / p))

    def pdf(self, x):
        x = np.asarray(x, dtype=float)
        inside = (x >= self.low) & (x <= self.high)
        return np.where(inside, np.where(inside, x, 1.0)**self.slope / self.integral, 0.0)


@dataclass(frozen=True)
class IsotropicInclination(Distribution):
    """Inclination with cos(i) uniform, optionally restricted to [low, high] (radians)."""

    low: float = 0.0
    high: float = np.pi

    def __post_init__(self):
        if not 0.0 <= self.low < self.high <= np.pi:
            raise ValueError(f"IsotropicInclination requires 0 <= low < high <= pi, got {self.low}, {self.high}")

    def sample(self, rng):
        return float(np.arccos(rng.uniform(np.cos(self.high), np.cos(self.low))))

    def pdf(self, x):
        x = np.asarray(x, dtype=float)
        norm = np.cos(self.low) - np.cos(self.high)
        return np.where((x >= self.low) & (x <= self.high), np.sin(x) / norm, 0.0)


_REGISTRY = {
    "uniform": Uniform,
    "log_uniform": LogUniform,
    "fixed": Fixed,
    "power_law": PowerLaw,
    "isotropic_inclination": IsotropicInclination,
}


def make_distribution(spec: dict) -> Distribution:
    """Build a distribution from a config dict, e.g. ``{"type": "uniform", "low": 1, "high": 2}``."""
    params = dict(spec)
    kind = params.pop("type")
    if kind not in _REGISTRY:
        raise ValueError(f"Unknown distribution type: {kind!r}; options: {sorted(_REGISTRY)}")
    return _REGISTRY[kind](**params)
