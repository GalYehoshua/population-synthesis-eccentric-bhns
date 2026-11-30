"""Massive-star companion fits and an explicit, approximate triple construction.

Moe & Di Stefano (2017), arXiv:1606.05347v2, equations 3, 5-7, 11, 15,
18, 20-23. The two-companion/Poisson construction is a model assumption, not
an observed joint triple distribution. All densities are conditional on Z.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from functools import lru_cache

import numpy as np

from bhns_scatter import constants as c
from bhns_scatter.sampling.distributions import Fixed, PowerLaw
from bhns_scatter.sampling.phase_space import (
    Filter, PhaseSpaceSampler, SampleResult, SamplingError, TripleInitialConditions, dynamically_stable,
)

_LOG10 = math.log(10.0)
_TWO_PI = 2.0 * math.pi
_NODES, _WEIGHTS = np.polynomial.legendre.leggauss(16)
_BREAKS = (1.0, 1.5, 2.0, 3.0, 3.4, 4.0, 5.5, 5.6, 8.0)


def _frequency(mass: float, log_period: float) -> float:
    # frequency of companions, i.e the expected number of companions per primary star as a function of mass and log-period
    lm = math.log10(mass)
    short = 0.020 + 0.04 * lm + 0.07 * lm**2
    middle = 0.039 + 0.07 * lm + 0.01 * lm**2
    wide = 0.078 - 0.05 * lm + 0.04 * lm**2
    if log_period < 2.0:
        return short + (log_period - 1.0) * (middle - short - 0.018 * 0.7)
    if log_period < 3.4:
        return middle + 0.018 * (log_period - 2.7)
    if log_period < 5.5:
        return middle + 0.018 * 0.7 + (log_period - 3.4) / 2.1 * (wide - middle - 0.018 * 0.7)
    return wide * math.exp(-0.3 * (log_period - 5.5))


def _ratio_parameters(mass: float, log_period: float) -> tuple[float, float, float]:
    if log_period < 2.0:
        large = -0.5 - 0.9 * (log_period - 1.0)
    elif log_period < 4.0:
        large = -1.4 - 0.3 * (log_period - 2.0)
    else:
        large = -2.0
    if log_period < 3.0:
        small = 0.1 - 0.15 * (log_period - 1.0)
    elif log_period < 5.6:
        small = -0.2 - 0.5 * (log_period - 3.0)
    else:
        small = -1.5
    twin = (0.30 - 0.15 * math.log10(mass)) * max(0.0, (1.5 - log_period) / 0.5)
    return small, large, twin


def _ratio_parts(mass: float, log_period: float) -> tuple[float, float, float, float, float]:
    small, large, twin = _ratio_parameters(mass, log_period)
    coefficient = (1.0 - twin) / PowerLaw(0.3, 1.0, large).integral
    low_coefficient = coefficient * 0.3**(large - small)
    low_integral = low_coefficient * PowerLaw(c.EMPIRICAL_Q_MIN, 0.3, small).integral
    return small, large, twin, low_coefficient, low_integral


def _ratio_shape(mass: float, log_period: float, q: float) -> float:
    small, large, twin, low_coefficient, _ = _ratio_parts(mass, log_period)
    if q < 0.3:
        return low_coefficient * q**small
    base = (1.0 - twin) * float(PowerLaw(0.3, 1.0, large).pdf(q))
    return base + (twin / 0.05 if q >= 0.95 else 0.0)


def _period_intensity(mass: float, log_period: float) -> float:
    return _frequency(mass, log_period) * (1.0 + _ratio_parts(mass, log_period)[4])


@lru_cache(maxsize=1024)
def _companion_mean(mass: float, low: float, high: float) -> float:
    edges = [low, *(b for b in _BREAKS if low < b < high), high]
    integral = 0.0
    for left, right in zip(edges, edges[1:]):
        half = (right - left) / 2.0
        mid = (right + left) / 2.0
        integral += half * sum(
            float(w) * _period_intensity(mass, mid + half * float(x))
            for x, w in zip(_NODES, _WEIGHTS)
        )
    return integral


@dataclass(frozen=True)
class MoeDiStefanoPopulation:
    """Parent-system subdensity in the physical mass-space proposal_pdf measure.

    Within the declared period window, construct exactly two companions from
    the empirical intensity, order by period, then apply MA01 once. By default
    the pre-stability occurrence is Poisson(N=2); an explicit triple_fraction
    overrides that occurrence, but is still a PRE-stability construction factor.
    No extrapolation to q<0.1, logP<1, M1<8 or M1>100 is performed.
    The wide-orbit eccentricity continuation is an explicit modelling choice.
    """

    metallicity: float = c.DEFAULT_METALLICITY
    primary_min: float = c.DEFAULT_PRIMARY_MASS_MIN
    primary_max: float = c.DEFAULT_PRIMARY_MASS_MAX
    primary_slope: float = c.DEFAULT_PRIMARY_POWER_LAW_SLOPE
    log_period_min: float = c.DEFAULT_LOG_PERIOD_MIN
    log_period_max: float = c.DEFAULT_LOG_PERIOD_MAX
    triple_fraction: float | None = None
    inner_inclination: float = c.DEFAULT_INNER_INCLINATION
    spin_max: float = c.DEFAULT_BH_SPIN_MAX

    def __post_init__(self):
        if not c.SSE_METALLICITY_MIN <= self.metallicity <= c.SSE_METALLICITY_MAX:
            raise ValueError("SSE metallicity must be in [0.0001, 0.03]")
        if not c.EMPIRICAL_MASS_MIN <= self.primary_min < self.primary_max <= c.EMPIRICAL_MASS_MAX:
            raise ValueError("Massive-star model needs 8 <= primary_min < primary_max <= 100")
        if not math.isfinite(self.primary_slope):
            raise ValueError("primary_slope must be finite")
        if not (c.EMPIRICAL_LOG_PERIOD_MIN <= self.log_period_min
                < self.log_period_max <= c.EMPIRICAL_LOG_PERIOD_MAX):
            raise ValueError("Implemented period model needs 1 <= log_period_min < log_period_max <= 8")
        if self.triple_fraction is not None and not 0.0 <= self.triple_fraction <= 1.0:
            raise ValueError("triple_fraction must be in [0, 1]")
        if not 0.0 <= self.inner_inclination <= math.pi or not 0.0 < self.spin_max < 1.0:
            raise ValueError("Invalid reference inclination or BH spin bound")

    def describe(self) -> dict:
        return {
            "model": "moe-di-stefano-2017-massive-v1",
            "source": "https://arxiv.org/abs/1606.05347v2",
            "construction": "two independent companions ordered by period; MA01 hard cut",
            "occurrence": "poisson-exactly-two" if self.triple_fraction is None else "explicit-pre-stability",
            "wide_eccentricity": "continue equation 18 beyond logP=5, then impose MA01",
            "parameters": asdict(self),
        }

    def companion_mean(self, mass: float) -> float:
        if not self.primary_min <= mass <= self.primary_max:
            raise ValueError("Primary mass outside the declared population")
        return _companion_mean(mass, self.log_period_min, self.log_period_max)

    def occurrence(self, mass: float) -> float:
        if self.triple_fraction is not None:
            return self.triple_fraction
        mean = self.companion_mean(mass)
        return math.exp(-mean) * mean**2 / 2.0

    def validate_proposal(self, sampler: PhaseSpaceSampler) -> None:
        fixed = {"i_in": self.inner_inclination, **{f"z{i}": self.metallicity for i in (1, 2, 3)}}
        for key, dist in sampler.distributions.items():
            if key in fixed:
                if dist != Fixed(fixed[key]):
                    raise ValueError(f"Weighted proposal needs {key}=Fixed({fixed[key]})")
            elif isinstance(dist, Fixed):
                raise ValueError(f"Cannot weight a fixed {key} against a continuous population")

    def pdf(self, t: TripleInitialConditions) -> float:
        if t.metallicities != (self.metallicity,) * 3 or t.inclinations[0] != self.inner_inclination:
            raise ValueError("Population and proposal must share Z and reference-plane measure")
        m1, m2, m3 = t.masses
        if not all(math.isfinite(m) and m > 0.0 for m in t.masses):
            raise ValueError("Population masses must be finite and positive")
        if not self.primary_min <= m1 <= self.primary_max:
            return 0.0
        q1, q2 = m2 / m1, m3 / m1
        if not (c.EMPIRICAL_Q_MIN <= q1 <= 1.0 and c.EMPIRICAL_Q_MIN <= q2 <= 1.0):
            return 0.0
        a, b = t.semimajor_axes
        periods = (math.log10(365.25 * math.sqrt(a**3 / (m1 + m2))),
                   math.log10(365.25 * math.sqrt(b**3 / (m1 + m2 + m3))))
        if not self.log_period_min <= periods[0] < periods[1] <= self.log_period_max:
            return 0.0
        if not 0.0 <= t.inclinations[1] <= math.pi:
            return 0.0
        if not all(0.0 <= v <= _TWO_PI for v in
                   (*t.longitudes_of_ascending_node, *t.arguments_of_pericentre)):
            return 0.0
        if not 0.0 <= t.bh_spin <= self.spin_max or not dynamically_stable(t):
            return 0.0
        density = float(PowerLaw(self.primary_min, self.primary_max, self.primary_slope).pdf(m1))
        mean = self.companion_mean(m1)
        density *= 2.0 * self.occurrence(m1) / mean**2
        for logp, q, e in zip(periods, (q1, q2), t.eccentricities):
            emax = 1.0 - (10.0**logp / 2.0)**(-2.0 / 3.0)
            if not 0.0 <= e < emax:
                return 0.0
            eta = 0.9 - 0.2 / (logp - 0.5)
            density *= _frequency(m1, logp) * _ratio_shape(m1, logp, q)
            density *= (eta + 1.0) * e**eta / emax**(eta + 1.0)
        # (q_in,q_comp,out,logP_in,logP_out) -> (m2,m3,a_in,a_ratio).
        ratio = b / a
        jacobian = 2.25 / (_LOG10**2 * m1**2 * a * ratio)
        return density * jacobian * math.sin(t.inclinations[1]) / (2.0 * _TWO_PI**4 * self.spin_max)

    def _sample_companion(self, mass: float, rng: np.random.Generator) -> tuple[float, float, float]:
        # Upper envelope from the extrema of equations 11, 15 and 23.
        max_low = (0.3**(-0.5) * PowerLaw(c.EMPIRICAL_Q_MIN, 0.3, -1.5).integral
                   / PowerLaw(0.3, 1.0, -2.0).integral)
        max_frequency = max(_frequency(mass, p) for p in (1.0, 3.4, 5.5))
        bound = max_frequency * (1.0 + max_low)
        for _ in range(c.COMPANION_PERIOD_MAX_ATTEMPTS):
            logp = float(rng.uniform(self.log_period_min, self.log_period_max))
            intensity = _period_intensity(mass, logp)
            if intensity > bound * (1.0 + 1e-12):
                raise RuntimeError("Companion period rejection envelope is invalid")
            if rng.random() * bound < intensity:
                break
        else:
            raise SamplingError("Companion period draw exhausted its rejection budget")
        small, large, twin, _, low_integral = _ratio_parts(mass, logp)
        if rng.random() < low_integral / (1.0 + low_integral):
            q = PowerLaw(c.EMPIRICAL_Q_MIN, 0.3, small).sample(rng)
        elif rng.random() < twin:
            q = float(rng.uniform(0.95, 1.0))
        else:
            q = PowerLaw(0.3, 1.0, large).sample(rng)
        emax = 1.0 - (10.0**logp / 2.0)**(-2.0 / 3.0)
        eta = 0.9 - 0.2 / (logp - 0.5)
        e = emax * float(rng.random())**(1.0 / (eta + 1.0))
        return logp, q, e


@dataclass(frozen=True)
class PopulationSampler:
    """Direct PopSyn draws conditional on an accepted stable model triple.

    No density evaluations or importance weights are required. Attempts count
    parent systems, including systems without the requisite two companions.
    """

    population: MoeDiStefanoPopulation
    max_attempts: int = c.DEFAULT_MAX_ATTEMPTS
    filters: tuple[Filter, ...] = ()

    def __post_init__(self):
        if self.population.triple_fraction == 0.0 or self.max_attempts <= 0:
            raise ValueError("PopulationSampler needs nonzero occurrence and positive max_attempts")

    def sample(self, rng: np.random.Generator) -> SampleResult:
        pop = self.population
        primary = PowerLaw(pop.primary_min, pop.primary_max, pop.primary_slope)
        for attempt in range(1, self.max_attempts + 1):
            m1 = primary.sample(rng)
            if pop.triple_fraction is None:
                if rng.poisson(pop.companion_mean(m1)) != 2:
                    continue
            elif rng.random() >= pop.triple_fraction:
                continue
            inner, outer = sorted([pop._sample_companion(m1, rng), pop._sample_companion(m1, rng)])
            m2, m3 = inner[1] * m1, outer[1] * m1
            a = ((10.0**inner[0] / 365.25)**2 * (m1 + m2))**(1.0 / 3.0)
            b = ((10.0**outer[0] / 365.25)**2 * (m1 + m2 + m3))**(1.0 / 3.0)
            nodes = rng.uniform(0.0, _TWO_PI, 2)
            apses = rng.uniform(0.0, _TWO_PI, 2)
            t = TripleInitialConditions(
                masses=(m1, m2, m3), metallicities=(pop.metallicity,) * 3,
                semimajor_axes=(a, b), eccentricities=(inner[2], outer[2]),
                inclinations=(pop.inner_inclination, float(np.arccos(rng.uniform(-1.0, 1.0)))),
                longitudes_of_ascending_node=(float(nodes[0]), float(nodes[1])),
                arguments_of_pericentre=(float(apses[0]), float(apses[1])),
                bh_spin=float(rng.uniform(0.0, pop.spin_max)),
            )
            if dynamically_stable(t) and all(f(t) for f in self.filters):
                return SampleResult(t, attempt)
        raise SamplingError(f"No population triple in {self.max_attempts} parent-system attempts")


@dataclass
class ImportanceMoments:
    """Streaming moments of p_parent/q0; rejection normalization is applied once."""

    n: int = 0
    attempts: int = 0
    mean: float = 0.0
    m2: float = 0.0

    def add(self, ratio: float, attempts: int) -> None:
        if not math.isfinite(ratio) or ratio < 0.0 or attempts < 1:
            raise ValueError("Importance ratios must be finite/nonnegative; attempts must be positive")
        self.n += 1
        self.attempts += attempts
        delta = ratio - self.mean
        self.mean += delta / self.n
        self.m2 += delta * (ratio - self.mean)

    @property
    def acceptance(self) -> float:
        if self.n == 0:
            raise ValueError("Cannot normalize an empty sample")
        return self.n / self.attempts

    @property
    def value(self) -> float:
        return self.acceptance * self.mean

    @property
    def standard_error(self) -> float | None:
        if self.n < 2 or self.mean == 0.0:
            return None
        a = self.acceptance
        variance = a**2 * self.m2 / ((self.n - 1) * self.n)
        variance += self.mean**2 * a**2 * (1.0 - a) / self.n
        return math.sqrt(variance)


def estimate_draw_probability(
    proposal: PhaseSpaceSampler, population: MoeDiStefanoPopulation,
    n_samples: int, seed: int = 0,
) -> ImportanceMoments:
    """Cheap normalization without MSE; includes the proposal's rejection cut."""
    if n_samples <= 0:
        raise ValueError("n_samples must be positive")
    population.validate_proposal(proposal)
    rng = np.random.default_rng(seed)
    moments = ImportanceMoments()
    for _ in range(n_samples):
        result = proposal.sample(rng)
        q0 = proposal.proposal_pdf(result.initial_conditions)
        if not math.isfinite(q0) or q0 <= 0.0:
            raise ValueError("Proposal density must be finite and positive on its samples")
        moments.add(population.pdf(result.initial_conditions) / q0, result.n_attempts)
    return moments
