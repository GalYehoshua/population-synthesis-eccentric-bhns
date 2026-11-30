import math
from pathlib import Path

import numpy as np
import pytest

from bhns_scatter.sampling.companions import (
    Companion, CompanionSampler, EmpiricalCompanions, MoeMultsCompanions, TripleLimits,
)
from bhns_scatter.sampling.distributions import Fixed
from bhns_scatter.sampling.phase_space import SamplingError
from bhns_scatter.workload.manifest import generate_workload


class FixtureEngine:
    reference_min = 0.8
    reference_max = 100.0

    def __init__(self, rows):
        self.rows = iter(rows)
        self.calls = []

    def draw(self, mass, rng, count):
        self.calls.append((mass, count))
        return next(self.rows)


@pytest.mark.parametrize("construction", ["common_primary", "sequential_inner_mass"])
def test_reference_masses_and_hierarchical_kepler_conversion(construction):
    inner, outer = Companion(1000, 0.5, 0.1), Companion(1e6, 0.4, 0.2)
    rows = [[outer, inner]] if construction == "common_primary" else [[inner], [outer]]
    engine = FixtureEngine(rows)
    sampler = CompanionSampler(Fixed(20), engine, construction,
                               limits=TripleLimits(construction=construction))
    sample = sampler.sample(np.random.default_rng(42))
    t = sample.initial_conditions
    expected_m3 = 8 if construction == "common_primary" else 12
    assert t.masses == (20, 10, expected_m3)
    assert t.eccentricities == (0.1, 0.2)
    assert t.metallicities == (0.03,) * 3
    assert t.semimajor_axes[0]**3 == pytest.approx((1000 / 365.25)**2 * 30)
    assert t.semimajor_axes[1]**3 == pytest.approx((1e6 / 365.25)**2 * (30 + expected_m3))
    assert engine.calls == ([(20, 2)] if construction == "common_primary" else [(20, 1), (30, 1)])


def test_sequential_never_reorders_and_counts_complete_failed_attempts():
    inner, outer = Companion(1000, 0.5, 0), Companion(1e6, 0.4, 0)
    engine = FixtureEngine([[], [outer], [inner], [inner], [outer]])
    sampler = CompanionSampler(Fixed(20), engine, "sequential_inner_mass",
                               limits=TripleLimits(construction="sequential_inner_mass"))
    sample = sampler.sample(np.random.default_rng(2))
    assert sample.n_attempts == 3
    assert sample.initial_conditions.masses == (20, 10, 12)


def test_configurable_tertiary_ordering_is_strict():
    inner, outer = Companion(1000, 0.5, 0), Companion(1e6, 0.8, 0)
    def make(cut):
        return CompanionSampler(
            Fixed(20), FixtureEngine([[inner], [outer]]), "sequential_inner_mass",
            limits=TripleLimits(tertiary_less_massive_than_primary=cut,
                               construction="sequential_inner_mass"), max_attempts=1,
        )
    t = make(False).sample(np.random.default_rng(1)).initial_conditions
    assert t.masses[2] == 24
    assert not TripleLimits(tertiary_less_massive_than_primary=True)(t)
    with pytest.raises(SamplingError, match="1 construction attempts"):
        make(True).sample(np.random.default_rng(1))


def test_composite_reference_outside_support_rejected_without_engine_call():
    engine = FixtureEngine([[Companion(1000, 0.5, 0)]])
    sampler = CompanionSampler(
        Fixed(80), engine, "sequential_inner_mass",
        limits=TripleLimits(construction="sequential_inner_mass"), max_attempts=1,
    )
    with pytest.raises(SamplingError):
        sampler.sample(np.random.default_rng(1))
    assert engine.calls == [(80, 1)]


def test_mass_ratio_windows_use_declared_reference_and_period_cuts():
    engine = FixtureEngine([[Companion(1000, 0.5, 0)], [Companion(1e6, 0.4, 0)]])
    t = CompanionSampler(
        Fixed(20), engine, "sequential_inner_mass",
        limits=TripleLimits(construction="sequential_inner_mass"),
    ).sample(np.random.default_rng(1)).initial_conditions
    assert TripleLimits(q_outer_reference=(0.39, 0.41), construction="sequential_inner_mass")(t)
    assert not TripleLimits(q_outer_reference=(0.39, 0.41))(t)
    assert TripleLimits(q_out=(0.39, 0.41), inner_period_days=(999, 1001))(t)
    assert not TripleLimits(outer_period_days=(1e7, 1e8))(t)


@pytest.mark.parametrize("kwargs", [
    {"q_inner": [0.1, 1.1]}, {"outer_period_days": [2, 1]}, {"m3": [0, 100]},
    {"mutual_inclination": [0, math.inf]}, {"q_out": [True, 1]},
    {"tertiary_less_massive_than_primary": "false"},
])
def test_invalid_limits(kwargs):
    with pytest.raises(ValueError):
        TripleLimits(**kwargs)


@pytest.mark.parametrize("construction", ["common_primary", "sequential_inner_mass"])
@pytest.mark.parametrize("kind", ["empirical", "moemults"])
def test_actual_engines_are_reproducible_and_workload_size_independent(construction, kind):
    path = Path(__file__).resolve().parents[3] / "MoeMults/best_fits.py"
    engine = EmpiricalCompanions() if kind == "empirical" else MoeMultsCompanions(str(path))
    limits = TripleLimits(tertiary_less_massive_than_primary=True, construction=construction)
    sampler = CompanionSampler(Fixed(21.8), engine, construction, limits=limits)
    short = generate_workload(2, sampler, base_seed=37)
    long = generate_workload(3, sampler, base_seed=37)
    assert short == long[:2]
    assert all(case.initial_conditions.masses[2] < case.initial_conditions.masses[0] for case in long)
    assert all(case.proposal_pdf is None and case.population_pdf is None for case in long)
    assert sampler.describe()["normalization"].startswith("conditional")


def test_moemults_sentinel_and_invalid_output_are_distinct(monkeypatch):
    path = Path(__file__).resolve().parents[3] / "MoeMults/best_fits.py"
    engine = MoeMultsCompanions(str(path))
    module = engine._module()
    monkeypatch.setattr(module, "gen_mult", lambda *args: np.full((1, 5), -1.0))
    assert engine.draw(20, np.random.default_rng(1), 2) == []
    monkeypatch.setattr(module, "gen_mult", lambda *args: np.zeros((2, 3)))
    with pytest.raises(ValueError, match="Invalid MoeMults"):
        engine.draw(20, np.random.default_rng(1), 2)


def test_missing_moemults_dependency_never_substitutes_another_engine(monkeypatch):
    path = Path(__file__).resolve().parents[3] / "MoeMults/best_fits.py"
    monkeypatch.setattr("bhns_scatter.sampling.companions.importlib.util.find_spec", lambda name: None)
    with pytest.raises(ModuleNotFoundError, match="requires numba") as exc:
        MoeMultsCompanions(str(path))
    assert exc.value.name == "numba"


def test_incompatible_numpy_never_monkeypatches_the_external_engine(monkeypatch):
    path = Path(__file__).resolve().parents[3] / "MoeMults/best_fits.py"
    monkeypatch.delattr(np, "trapz")
    with pytest.raises(ImportError, match="NumPy < 2.4"):
        MoeMultsCompanions(str(path))
