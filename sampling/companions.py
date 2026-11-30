"""Conditional companion experiments, separate from the legacy population density."""

from __future__ import annotations

import importlib.util
import math
from dataclasses import asdict, dataclass, field
from functools import lru_cache
from importlib.metadata import version
from pathlib import Path
from typing import Protocol

import numpy as np

from bhns_scatter import constants as c
from bhns_scatter.mse_interface.runtime import file_digest
from bhns_scatter.sampling.distributions import Distribution, Fixed, IsotropicInclination, Uniform
from bhns_scatter.sampling.phase_space import (
    SampleResult, SamplingError, TripleInitialConditions, dynamically_stable,
)
from bhns_scatter.sampling.population import MoeDiStefanoPopulation


@dataclass(frozen=True)
class Companion:
    period_days: float
    ratio: float
    eccentricity: float


class CompanionEngine(Protocol):
    reference_min: float
    reference_max: float

    def draw(self, mass: float, rng: np.random.Generator, count: int) -> list[Companion]: ...

    def describe(self) -> dict: ...


@dataclass(frozen=True)
class EmpiricalCompanions:
    """Conditional draws from the existing massive-star fits, without occurrence."""

    log_period_min: float = c.DEFAULT_LOG_PERIOD_MIN
    log_period_max: float = c.DEFAULT_LOG_PERIOD_MAX
    reference_min: float = field(default=c.EMPIRICAL_MASS_MIN, init=False)
    reference_max: float = field(default=c.EMPIRICAL_MASS_MAX, init=False)

    def __post_init__(self):
        self._population()

    def _population(self) -> MoeDiStefanoPopulation:
        return MoeDiStefanoPopulation(
            log_period_min=self.log_period_min, log_period_max=self.log_period_max,
        )

    def draw(self, mass: float, rng: np.random.Generator, count: int) -> list[Companion]:
        if not self.reference_min <= mass <= self.reference_max:
            raise ValueError("Empirical companion reference mass outside [8, 100]")
        return [Companion(10.0**p, q, e) for p, q, e in
                (self._population()._sample_companion(mass, rng) for _ in range(count))]

    def describe(self) -> dict:
        return {"engine": "empirical_companions", "version": 1, **asdict(self),
                "numpy_version": np.__version__,
                "count_policy": "conditional-independent-companions; no occurrence factor"}


@lru_cache(maxsize=None)
def _load_moemults(path: str, digest: str):
    spec = importlib.util.spec_from_file_location(f"_bhns_moemults_{digest}", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load MoeMults from {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    if not all(hasattr(module, name) for name in ("set_seed", "gen_mult")):
        raise ImportError(f"MoeMults requires set_seed and gen_mult: {path}")
    return module


@dataclass(frozen=True)
class MoeMultsCompanions:
    path: str
    max_period_days: float = c.DEFAULT_MOEMULTS_PERIOD_MAX_DAYS
    q_min: float = c.DEFAULT_MOEMULTS_Q_MIN
    reference_min: float = field(default=c.MOEMULTS_MASS_MIN, init=False)
    reference_max: float = field(default=c.MOEMULTS_MASS_MAX, init=False)
    source_sha256: str = field(init=False)

    def __post_init__(self):
        if (not math.isfinite(self.max_period_days)
                or not 10.0**c.MOEMULTS_LOG_PERIOD_MIN < self.max_period_days <= c.MOEMULTS_PERIOD_MAX_DAYS):
            raise ValueError("MoeMults needs 10**0.2 < max_period_days <= 1e8")
        # get_corr has a singular denominator at q_min=0.3. Higher-q windows
        # are selection cuts, not an alteration of the native frequency model.
        if not c.MOEMULTS_Q_MIN <= self.q_min < c.MOEMULTS_Q_MIN_UPPER_EXCLUSIVE:
            raise ValueError("MoeMults needs 0.1 <= q_min < 0.3; use limits for higher q")
        path = Path(self.path).resolve()
        object.__setattr__(self, "path", str(path))
        object.__setattr__(self, "source_sha256", file_digest(path))
        self._module()

    def _module(self):
        if file_digest(Path(self.path)) != self.source_sha256:
            raise ValueError("MoeMults source changed during generation")
        if importlib.util.find_spec("numba") is None:
            raise ModuleNotFoundError(
                "MoeMults requires numba; install bhns_scatter/requirements.txt", name="numba",
            )
        if not hasattr(np, "trapz"):
            raise ImportError("This MoeMults source requires NumPy < 2.4; install bhns_scatter/requirements.txt")
        return _load_moemults(self.path, self.source_sha256)

    def draw(self, mass: float, rng: np.random.Generator, count: int) -> list[Companion]:
        if not self.reference_min <= mass <= self.reference_max:
            raise ValueError("MoeMults reference mass outside the adopted [0.8, 100] support")
        module = self._module()
        module.set_seed(int(rng.integers(0, 2**31)))
        rows = np.asarray(module.gen_mult(mass, self.max_period_days, self.q_min, float(count)))
        if rows.shape == (1, 5) and np.all(rows == -1.0):
            return []
        if rows.ndim != 2 or rows.shape[1] != 5 or not 0 < len(rows) <= count:
            raise ValueError("Invalid MoeMults companion array")
        if not np.all(np.isfinite(rows)):
            raise ValueError("Nonfinite MoeMults companion properties")
        companions = []
        for period, _, e, q, companion_mass in rows:
            if not (0 < period <= self.max_period_days and 0 <= e < 1 and self.q_min <= q <= 1):
                raise ValueError("MoeMults returned a companion outside its declared support")
            if not math.isclose(companion_mass, mass * q, rel_tol=1e-10):
                raise ValueError("MoeMults companion mass and ratio disagree")
            companions.append(Companion(float(period), float(q), float(e)))
        return companions

    def describe(self) -> dict:
        return {
            "engine": "moemults", "version": 1, **asdict(self),
            "numpy_version": np.__version__, "numba_version": version("numba"),
            "native_log_period_min": c.MOEMULTS_LOG_PERIOD_MIN,
            "count_policy": "first up-to-count companions in ascending native period bins",
            "seed_policy": "Numba set_seed from the case-local NumPy Generator before every call",
            "support_note": "adopted reference-mass limits; composite-reference use is a model assumption",
        }


def _within(value: float, bounds: tuple[float, float] | None) -> bool:
    return bounds is None or bounds[0] <= value <= bounds[1]


@dataclass(frozen=True)
class TripleLimits:
    """Post-construction cuts, distinct from an engine's generation support."""

    inner_period_days: tuple[float, float] | None = None
    outer_period_days: tuple[float, float] | None = None
    q_inner: tuple[float, float] | None = None
    q_outer_reference: tuple[float, float] | None = None
    q_out: tuple[float, float] | None = None
    m1: tuple[float, float] | None = None
    m2: tuple[float, float] | None = None
    m3: tuple[float, float] | None = None
    mutual_inclination: tuple[float, float] | None = None
    tertiary_less_massive_than_primary: bool = False
    construction: str = "common_primary"

    def __post_init__(self):
        if self.construction not in ("common_primary", "sequential_inner_mass"):
            raise ValueError("Unknown hierarchy construction")
        if not isinstance(self.tertiary_less_massive_than_primary, bool):
            raise ValueError("tertiary_less_massive_than_primary must be a boolean")
        for name in ("inner_period_days", "outer_period_days", "q_inner", "q_outer_reference",
                     "q_out", "m1", "m2", "m3", "mutual_inclination"):
            bounds = getattr(self, name)
            if bounds is None:
                continue
            if (not isinstance(bounds, (tuple, list)) or len(bounds) != 2
                    or any(isinstance(v, bool) or not isinstance(v, (int, float))
                           or not math.isfinite(v) for v in bounds)):
                raise ValueError(f"{name} requires two finite numeric bounds")
            low, high = bounds
            valid = 0 <= low <= high <= math.pi if name == "mutual_inclination" else 0 < low <= high
            if name in ("q_inner", "q_outer_reference"):
                valid = valid and high <= 1
            if not valid:
                raise ValueError(f"Invalid bounds for {name}: {bounds}")
            object.__setattr__(self, name, (float(low), float(high)))

    def __call__(self, t: TripleInitialConditions) -> bool:
        m1, m2, m3 = t.masses
        a, b = t.semimajor_axes
        reference = m1 if self.construction == "common_primary" else m1 + m2
        values = {
            "inner_period_days": 365.25 * math.sqrt(a**3 / (m1 + m2)),
            "outer_period_days": 365.25 * math.sqrt(b**3 / (m1 + m2 + m3)),
            "q_inner": m2 / m1, "q_outer_reference": m3 / reference, "q_out": t.q_out,
            "m1": m1, "m2": m2, "m3": m3, "mutual_inclination": t.mutual_inclination,
        }
        return (all(_within(value, getattr(self, name)) for name, value in values.items())
                and (not self.tertiary_less_massive_than_primary or m3 < m1))


def default_angles() -> dict[str, Distribution]:
    return {
        "i_in": Fixed(c.DEFAULT_INNER_INCLINATION), "i_out": IsotropicInclination(),
        **{key: Uniform(0, 2 * math.pi) for key in ("lan_in", "lan_out", "ap_in", "ap_out")},
        "chi_bh": Uniform(0, c.DEFAULT_BH_SPIN_MAX),
    }


@dataclass(frozen=True)
class CompanionSampler:
    primary: Distribution
    engine: CompanionEngine
    construction: str = "common_primary"
    metallicity: float = c.DEFAULT_METALLICITY
    limits: TripleLimits = field(default_factory=TripleLimits)
    angles: dict[str, Distribution] = field(default_factory=default_angles)
    max_attempts: int = c.DEFAULT_MAX_ATTEMPTS

    def __post_init__(self):
        if self.construction not in ("common_primary", "sequential_inner_mass"):
            raise ValueError("Unknown hierarchy construction")
        if self.limits.construction != self.construction:
            raise ValueError("Selection and sampler mass-reference conventions disagree")
        if not c.SSE_METALLICITY_MIN <= self.metallicity <= c.SSE_METALLICITY_MAX:
            raise ValueError("SSE metallicity must be in [0.0001, 0.03]")
        if (not isinstance(self.max_attempts, int) or isinstance(self.max_attempts, bool)
                or self.max_attempts < 1):
            raise ValueError("max_attempts must be a positive integer")
        if set(self.angles) != set(default_angles()):
            raise ValueError("Companion sampler needs exactly the declared angle/spin distributions")

    def sample(self, rng: np.random.Generator) -> SampleResult:
        for attempt in range(1, self.max_attempts + 1):
            m1 = self.primary.sample(rng)
            if not math.isfinite(m1) or not self.engine.reference_min <= m1 <= self.engine.reference_max:
                raise ValueError("Primary distribution exceeds companion engine reference support")
            if self.construction == "common_primary":
                records = self.engine.draw(m1, rng, 2)
                if len(records) != 2:
                    continue
                inner, outer = sorted(records, key=lambda record: record.period_days)
                m2, m3 = inner.ratio * m1, outer.ratio * m1
            else:
                records = self.engine.draw(m1, rng, 1)
                if not records:
                    continue
                inner = records[0]
                m2 = inner.ratio * m1
                reference = m1 + m2
                if not self.engine.reference_min <= reference <= self.engine.reference_max:
                    continue
                records = self.engine.draw(reference, rng, 1)
                if not records:
                    continue
                outer = records[0]
                m3 = outer.ratio * reference
            if not inner.period_days < outer.period_days:
                continue
            # SSE's supported stellar mass range is separate from the reference mass.
            if not all(c.SSE_MASS_MIN <= mass <= c.SSE_MASS_MAX for mass in (m1, m2, m3)):
                continue
            a = ((inner.period_days / 365.25)**2 * (m1 + m2))**(1 / 3)
            b = ((outer.period_days / 365.25)**2 * (m1 + m2 + m3))**(1 / 3)
            p = {name: distribution.sample(rng) for name, distribution in self.angles.items()}
            t = TripleInitialConditions(
                masses=(m1, m2, m3), metallicities=(self.metallicity,) * 3,
                semimajor_axes=(a, b), eccentricities=(inner.eccentricity, outer.eccentricity),
                inclinations=(p["i_in"], p["i_out"]),
                longitudes_of_ascending_node=(p["lan_in"], p["lan_out"]),
                arguments_of_pericentre=(p["ap_in"], p["ap_out"]), bh_spin=p["chi_bh"],
            )
            if self.limits(t) and dynamically_stable(t):
                return SampleResult(t, attempt)
        raise SamplingError(f"No conditional triple in {self.max_attempts} construction attempts")

    def describe(self) -> dict:
        return {
            "type": "conditional_companions", "version": 1,
            "engine": self.engine.describe(), "construction": self.construction,
            "primary": {"type": type(self.primary).__name__, **asdict(self.primary)},
            "metallicity": self.metallicity, "limits": asdict(self.limits),
            "angles": {name: {"type": type(dist).__name__, **asdict(dist)}
                       for name, dist in self.angles.items()},
            "max_attempts": self.max_attempts,
            "attempt_semantics": "complete construction attempts; includes insufficient companions, "
                                 "unsupported composite references, hierarchy/stability and cut failures",
            "normalization": "conditional-on-accepted-triples; no parent-system density",
            "outer_ratio_reference": "m1" if self.construction == "common_primary" else "m1+m2",
        }
