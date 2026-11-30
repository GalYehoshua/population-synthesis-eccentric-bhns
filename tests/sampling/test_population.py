import math
from dataclasses import replace

import numpy as np
import pytest

from bhns_scatter.sampling.distributions import Fixed, IsotropicInclination, LogUniform, PowerLaw, Uniform
from bhns_scatter.sampling.phase_space import PhaseSpaceSampler, dynamically_stable
from bhns_scatter.sampling.population import (
    ImportanceMoments, MoeDiStefanoPopulation, PopulationSampler,
    _companion_mean, _frequency, _period_intensity, _ratio_shape, estimate_draw_probability,
)


@pytest.mark.parametrize("slope", [-2.3, -1.0, -1.0 + 1e-15, -1.0 - 1e-15, 0.0])
def test_power_law_normalization_and_sampling(slope):
    dist = PowerLaw(8.0, 100.0, slope)
    grid = np.geomspace(8.0, 100.0, 20_001)
    assert np.trapezoid(dist.pdf(grid), grid) == pytest.approx(1.0, rel=1e-7)
    rng = np.random.default_rng(42)
    samples = np.array([dist.sample(rng) for _ in range(5000)])
    split = 20.0
    expected = PowerLaw(8.0, split, slope).integral / dist.integral
    assert np.mean(samples < split) == pytest.approx(expected, abs=0.025)
    assert dist.pdf(7.0) == 0.0


def test_nearly_logarithmic_power_law_has_no_cancellation():
    dist = PowerLaw(0.3, 1.0, -1.0 + 1e-15)
    assert dist.integral == pytest.approx(math.log(1.0 / 0.3), rel=1e-12)


@pytest.mark.parametrize("logp", [1.0, 1.2, 2.7, 6.0])
def test_empirical_mass_ratio_normalization_and_twin_excess(logp):
    # The paper normalizes p_q to one ABOVE q=0.3, not over all companions.
    q = np.linspace(0.3, 1.0, 10_001)
    density = np.array([_ratio_shape(22.0, logp, float(x)) for x in q])
    assert np.trapezoid(density, q) == pytest.approx(1.0, abs=2e-4)
    small = np.linspace(0.1, 0.3, 2001)
    low_area = np.trapezoid([_ratio_shape(22.0, logp, float(x)) for x in small], small)
    assert _period_intensity(22.0, logp) == pytest.approx(
        _frequency(22.0, logp) * (1.0 + low_area), rel=1e-6,
    )
    if logp < 1.5:
        assert _ratio_shape(22.0, logp, 0.96) > _ratio_shape(22.0, logp, 0.94)


def test_period_quadrature_matches_dense_independent_integration():
    grid = np.linspace(1.0, 8.0, 10_001)
    numerical = np.trapezoid([_period_intensity(22.0, float(p)) for p in grid], grid)
    assert _companion_mean(22.0, 1.0, 8.0) == pytest.approx(numerical, rel=1e-7)


def test_direct_population_draws_have_target_support_and_stability():
    population = MoeDiStefanoPopulation()
    sampler = PopulationSampler(population)
    rng = np.random.default_rng(123)
    attempts = []
    for _ in range(30):
        sample = sampler.sample(rng)
        t = sample.initial_conditions
        assert dynamically_stable(t)
        assert t.metallicities == (0.03,) * 3
        assert population.pdf(t) > 0.0
        assert 0.1 <= min(t.masses[1:]) / t.masses[0] <= 1.0
        attempts.append(sample.n_attempts)
    assert max(attempts) > 1


def test_period_rejection_sampler_matches_empirical_period_cdf():
    population = MoeDiStefanoPopulation()
    grid = np.linspace(1.0, 3.4, 5001)
    expected = np.trapezoid([_period_intensity(22.0, float(p)) for p in grid], grid)
    expected /= population.companion_mean(22.0)
    rng = np.random.default_rng(84)
    samples = [population._sample_companion(22.0, rng)[0] for _ in range(3000)]
    assert np.mean(np.array(samples) < 3.4) == pytest.approx(expected, abs=0.025)


def test_occurrence_scaling_and_coordinate_jacobian():
    population = MoeDiStefanoPopulation()
    t = PhaseSpaceSampler().sample(np.random.default_rng(7)).initial_conditions
    fixed_occurrence = replace(population, triple_fraction=0.1)
    assert fixed_occurrence.pdf(t) / population.pdf(t) == pytest.approx(
        0.1 / population.occurrence(t.masses[0]),
    )
    m1, m2, m3 = t.masses
    a, b = t.semimajor_axes
    x = np.array([m2, m3, a, b / a])

    def transform(v):
        m2, m3, ain, ratio = v
        return np.array([m2 / m1, m3 / m1,
                         np.log10(365.25 * np.sqrt(ain**3 / (m1 + m2))),
                         np.log10(365.25 * np.sqrt((ain * ratio)**3 / (m1 + m2 + m3)))])

    columns = []
    for j in range(4):
        step = np.zeros(4)
        step[j] = 1e-5 * x[j]
        columns.append((transform(x + step) - transform(x - step)) / (2 * step[j]))
    numeric = abs(np.linalg.det(np.column_stack(columns)))
    analytic = 2.25 / (math.log(10.0)**2 * m1**2 * a * (b / a))
    assert numeric == pytest.approx(analytic, rel=1e-8)


def test_rejection_normalization_uses_pooled_attempts():
    moments = ImportanceMoments()
    for attempts in (1, 3):
        moments.add(0.4, attempts)
    assert moments.acceptance == 0.5
    assert moments.value == pytest.approx(0.2)
    assert moments.standard_error > 0.0
    zero = ImportanceMoments()
    zero.add(0.0, 1)
    zero.add(0.0, 1)
    assert zero.standard_error is None  # No false zero-uncertainty convergence claim.


def test_draw_probability_without_evolution():
    estimate = estimate_draw_probability(PhaseSpaceSampler(), MoeDiStefanoPopulation(), 50, seed=3)
    assert 0.0 < estimate.value < 1.0
    assert estimate.n == 50 and estimate.attempts >= 50
    assert estimate.standard_error > 0.0


def test_full_density_integral_matches_direct_parent_acceptance():
    population = MoeDiStefanoPopulation(primary_min=20.0, primary_max=22.0)
    # This proposal contains the complete declared population, not just the channel window.
    proposal = PhaseSpaceSampler({
        "m1": Uniform(20.0, 22.0), "q_in": Uniform(0.1, 1.0), "m3": Uniform(2.0, 22.0),
        "a_in": LogUniform(0.1, 200_000.0), "a_ratio": LogUniform(1.0, 1e6),
        "e_in": Uniform(0.0, 1.0), "e_out": Uniform(0.0, 1.0),
        "i_out": IsotropicInclination(),
    })
    n = 4000
    weighted = estimate_draw_probability(proposal, population, n, seed=91)
    direct_sampler = PopulationSampler(population)
    rng = np.random.default_rng(92)
    attempts = sum(direct_sampler.sample(rng).n_attempts for _ in range(n))
    direct = n / attempts
    assert weighted.standard_error is not None
    combined_error = math.hypot(weighted.standard_error, direct * math.sqrt((1.0 - direct) / n))
    assert abs(weighted.value - direct) < 5.0 * combined_error


def test_weighted_fixed_measures_must_match():
    population = MoeDiStefanoPopulation()
    with pytest.raises(ValueError, match="fixed m1"):
        population.validate_proposal(PhaseSpaceSampler({"m1": Fixed(22.0)}))
    with pytest.raises(ValueError, match="fixed q_in"):
        population.validate_proposal(PhaseSpaceSampler({"q_in": Fixed(0.5)}))
    with pytest.raises(ValueError, match="z2"):
        population.validate_proposal(PhaseSpaceSampler({"z2": Fixed(0.02)}))
    t = PhaseSpaceSampler().sample(np.random.default_rng(9)).initial_conditions
    with pytest.raises(ValueError, match="reference-plane"):
        population.pdf(replace(t, inclinations=(0.0, t.inclinations[1])))


@pytest.mark.parametrize("kwargs", [
    {"primary_min": 7.0}, {"primary_max": 101.0}, {"log_period_min": 0.5},
    {"log_period_max": 9.0}, {"triple_fraction": float("nan")}, {"spin_max": 1.0},
])
def test_invalid_population_configurations(kwargs):
    with pytest.raises(ValueError):
        MoeDiStefanoPopulation(**kwargs)
