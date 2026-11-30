"""Sampling using power laws distributions of hierarchical-triple initial conditions Zero-Age Main Sequence star (ZAMS) for MSE."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Callable, Dict, Optional, Protocol, Sequence, Tuple

import numpy as np

from bhns_scatter import constants as c
from bhns_scatter.constants import EXPLORATION_METALLICITIES as EXPLORATION_METALLICITIES
from bhns_scatter.physics.orbits import mutual_inclination
from bhns_scatter.physics.stability import is_mardling_aarseth_stable
from bhns_scatter.sampling.distributions import (
    Distribution,
    Fixed,
    IsotropicInclination,
    LogUniform,
    PowerLaw,
    Uniform,
)


@dataclass(frozen=True)
class TripleInitialConditions:
    """Fully nested triple ((m1, m2), m3). Lengths in au, angles in rad.

    ``bh_spin`` is the dimensionless spin assigned to the inner-binary BH at formation
    (MSE does not model BH natal spins).
    """

    masses: Tuple[float, float, float]
    metallicities: Tuple[float, float, float]
    semimajor_axes: Tuple[float, float]
    eccentricities: Tuple[float, float]
    inclinations: Tuple[float, float]
    longitudes_of_ascending_node: Tuple[float, float]
    arguments_of_pericentre: Tuple[float, float]
    bh_spin: float = 0.0

    def __post_init__(self):
        expected = {"masses": 3, "metallicities": 3, "semimajor_axes": 2, "eccentricities": 2,
                    "inclinations": 2, "longitudes_of_ascending_node": 2, "arguments_of_pericentre": 2}
        for name, n in expected.items():
            value = tuple(float(v) for v in getattr(self, name))
            if len(value) != n:
                raise ValueError(f"{name} needs {n} values, got {len(value)}")
            object.__setattr__(self, name, value)
        a_in, a_out = self.semimajor_axes
        if not 0.0 < a_in < a_out:
            raise ValueError(f"Need 0 < a_in < a_out, got {a_in}, {a_out}")
        if not all(0.0 <= e < 1.0 for e in self.eccentricities):
            raise ValueError(f"Eccentricities must be in [0, 1), got {self.eccentricities}")
        if not 0.0 <= self.bh_spin < 1.0:
            raise ValueError(f"bh_spin must be in [0, 1), got {self.bh_spin}")
        object.__setattr__(self, "bh_spin", float(self.bh_spin))

    @property
    def q_in(self) -> float:
        """ZAMS secondary-to-primary mass ratio, m2/m1."""
        return self.masses[1] / self.masses[0]

    @property
    def q_out(self) -> float:
        m1, m2, m3 = self.masses
        return m3 / (m1 + m2)

    @property
    def mutual_inclination(self) -> float:
        (i1, i2), (l1, l2) = self.inclinations, self.longitudes_of_ascending_node
        return mutual_inclination(i1, l1, i2, l2)

    def to_dict(self) -> dict:
        return {k: list(v) if isinstance(v, tuple) else v for k, v in asdict(self).items()}

    @classmethod
    def from_dict(cls, d: dict) -> "TripleInitialConditions":
        return cls(**{k: tuple(v) if isinstance(v, list) else v for k, v in d.items()})


Filter = Callable[[TripleInitialConditions], bool]

def dynamically_stable(t: TripleInitialConditions) -> bool:
    a_in, a_out = t.semimajor_axes
    return is_mardling_aarseth_stable(*t.masses, a_in, a_out, t.eccentricities[1], t.mutual_inclination)


@dataclass(frozen=True)
class MutualInclinationWindow:
    low: float
    high: float

    def __call__(self, t: TripleInitialConditions) -> bool:
        return self.low <= t.mutual_inclination <= self.high


def mutual_inclination_window(low: float, high: float) -> Filter:
    """Filter keeping triples with low <= i_mut <= high (rad), e.g. the ZLK window."""
    return MutualInclinationWindow(low, high)


def default_distributions(metallicity: float = c.DEFAULT_METALLICITY) -> Dict[str, Distribution]:
    """ZAMS proposal calibrated with isolated SSE stars; see calibration/sse_remnants.csv.

    At Z=0.03 these inner progenitors give ~3.1-3.2 Msun BHs and ~1.4 Msun NSs.
    All three mass draws remain independent uniform proposals.
    Mass transfer in triples can change the remnants; this is not a survival guarantee.
    """
    if not c.SSE_METALLICITY_MIN <= metallicity <= c.SSE_METALLICITY_MAX:
        raise ValueError("SSE metallicity must be in [0.0001, 0.03]")
    two_pi = 2.0 * np.pi
    return {
        "m1": Uniform(*c.DEFAULT_PHASE_SPACE_M1),
        "m2": Uniform(*c.DEFAULT_PHASE_SPACE_M2),
        "m3": Uniform(*c.DEFAULT_PHASE_SPACE_M3),
        "a_in": LogUniform(*c.DEFAULT_PHASE_SPACE_A_IN),
        "a_ratio": Uniform(*c.DEFAULT_PHASE_SPACE_A_RATIO),  # a_out / a_in
        "e_in": Uniform(*c.DEFAULT_PHASE_SPACE_E_IN),
        "e_out": Uniform(*c.DEFAULT_PHASE_SPACE_E_OUT),
        "i_in": Fixed(c.DEFAULT_INNER_INCLINATION),  # inner orbit ~ reference plane => i_mut ~ i_out
        "i_out": IsotropicInclination(*c.DEFAULT_PHASE_SPACE_I_OUT),
        "lan_in": Uniform(0.0, two_pi),
        "lan_out": Uniform(0.0, two_pi),
        "ap_in": Uniform(0.0, two_pi),
        "ap_out": Uniform(0.0, two_pi),
        "z1": Fixed(metallicity),
        "z2": Fixed(metallicity),
        "z3": Fixed(metallicity),
        "chi_bh": Uniform(0.0, c.DEFAULT_BH_SPIN_MAX),
    }


@dataclass(frozen=True)
class SampleResult:
    initial_conditions: TripleInitialConditions
    n_attempts: int  # draws needed to pass the filters; tracks the rejected fraction for rates


class InitialConditionSampler(Protocol):
    def sample(self, rng: np.random.Generator) -> SampleResult: ...


class SamplingError(RuntimeError):
    pass


class PhaseSpaceSampler:
    """Configurable proposal for both weighted and density-free PopSyn runs.

    An explicit q_in override replaces the independent m2 distribution with
    m2 = q_in * m1; defaults retain independent mass draws.
    """

    def __init__(
        self,
        distributions: Optional[Dict[str, Distribution]] = None,
        filters: Sequence[Filter] = (dynamically_stable,),
        max_attempts: int = c.DEFAULT_MAX_ATTEMPTS,
    ):
        self.distributions = default_distributions()
        overrides = distributions or {}
        options = set(self.distributions) | {"q_in"}
        unknown = set(overrides) - options
        if unknown:
            raise KeyError(f"Unknown parameters {sorted(unknown)}; options: {sorted(options)}")
        if "q_in" in overrides and "m2" in overrides:
            raise ValueError("Specify either m2 or q_in, not both")
        self.distributions.update(overrides)
        if "q_in" in overrides:
            del self.distributions["m2"]
        ratio = self.distributions.get("q_in")
        bounds: Sequence[float]
        if isinstance(ratio, Fixed):
            bounds = (ratio.value,)
        elif isinstance(ratio, (Uniform, LogUniform, PowerLaw)):
            bounds = (ratio.low, ratio.high)
        else:
            bounds = ()
        if any(not 0.0 < q <= 1.0 for q in bounds):
            raise ValueError("q_in = m2/m1 must be in (0, 1]; a 2:1 pair uses q_in=0.5")
        self.filters = tuple(filters)
        self.max_attempts = max_attempts

    def draw(self, rng: np.random.Generator) -> TripleInitialConditions:
        """Single draw from the proposal, without filtering."""
        p = {name: dist.sample(rng) for name, dist in self.distributions.items()}
        if "q_in" in p:
            if not np.isfinite(p["m1"]) or p["m1"] <= 0.0:
                raise ValueError("m1 must be finite and positive for q_in sampling")
            if not 0.0 < p["q_in"] <= 1.0:
                raise ValueError("q_in = m2/m1 must be in (0, 1]; a 2:1 pair uses q_in=0.5")
            m2 = p["m1"] * p["q_in"]
        else:
            m2 = p["m2"]
        return TripleInitialConditions(
            masses=(p["m1"], m2, p["m3"]),
            metallicities=(p["z1"], p["z2"], p["z3"]),
            semimajor_axes=(p["a_in"], p["a_in"] * p["a_ratio"]),
            eccentricities=(p["e_in"], p["e_out"]),
            inclinations=(p["i_in"], p["i_out"]),
            longitudes_of_ascending_node=(p["lan_in"], p["lan_out"]),
            arguments_of_pericentre=(p["ap_in"], p["ap_out"]),
            bh_spin=p["chi_bh"],
        )

    def sample(self, rng: np.random.Generator) -> SampleResult:
        for attempt in range(1, self.max_attempts + 1):
            t = self.draw(rng)
            if all(f(t) for f in self.filters):
                return SampleResult(t, attempt)
        raise SamplingError(f"No draw passed the filters in {self.max_attempts} attempts")

    def proposal_pdf(self, t: TripleInitialConditions) -> float:
        """Mass-space density before filtering, using a_ratio rather than a_out.

        A continuous q_in override contributes dq_in/dm2 = 1/m1.
        Fixed-q slices have no continuous mass-space density; use PopSyn.
        """
        a_in, a_out = t.semimajor_axes
        values = {
            "m1": t.masses[0], "m2": t.masses[1], "m3": t.masses[2],
            "a_in": a_in, "a_ratio": a_out / a_in,
            "e_in": t.eccentricities[0], "e_out": t.eccentricities[1],
            "i_in": t.inclinations[0], "i_out": t.inclinations[1],
            "lan_in": t.longitudes_of_ascending_node[0], "lan_out": t.longitudes_of_ascending_node[1],
            "ap_in": t.arguments_of_pericentre[0], "ap_out": t.arguments_of_pericentre[1],
            "z1": t.metallicities[0], "z2": t.metallicities[1], "z3": t.metallicities[2],
            "chi_bh": t.bh_spin,
        }
        jacobian = 1.0
        if "q_in" in self.distributions:
            if isinstance(self.distributions["q_in"], Fixed):
                raise ValueError("Fixed q_in has no continuous mass-space density; use PopSyn mode")
            if not np.isfinite(t.masses[0]) or t.masses[0] <= 0.0:
                raise ValueError("m1 must be finite and positive for q_in sampling")
            del values["m2"]
            values["q_in"] = t.q_in
            jacobian = 1.0 / t.masses[0]
        return float(np.prod([self.distributions[k].pdf(v) for k, v in values.items()])) * jacobian
