from dataclasses import replace

import numpy as np
import pytest

from bhns_scatter.sampling.distributions import Fixed, PowerLaw, Uniform
from bhns_scatter.sampling.phase_space import (
    EXPLORATION_METALLICITIES,
    PhaseSpaceSampler,
    SamplingError,
    TripleInitialConditions,
    default_distributions,
    dynamically_stable,
    mutual_inclination_window,
)


@pytest.fixture
def rng():
    return np.random.default_rng(42)


def make_triple(**overrides):
    kwargs = dict(
        masses=(25.0, 15.0, 30.0),
        metallicities=(0.02, 0.02, 0.02),
        semimajor_axes=(10.0, 200.0),
        eccentricities=(0.05, 0.3),
        inclinations=(0.001, 1.2),
        longitudes_of_ascending_node=(0.0, 0.0),
        arguments_of_pericentre=(0.0, 0.0),
    )
    kwargs.update(overrides)
    return TripleInitialConditions(**kwargs)


class TestTripleInitialConditions:
    def test_derived_quantities(self):
        t = make_triple()
        assert t.q_out == pytest.approx(30.0 / 40.0)
        assert t.mutual_inclination == pytest.approx(1.2 - 0.001)

    def test_dict_roundtrip(self):
        t = make_triple()
        assert TripleInitialConditions.from_dict(t.to_dict()) == t

    def test_rejects_wrong_lengths(self):
        with pytest.raises(ValueError):
            make_triple(masses=(1.0, 2.0))

    def test_rejects_non_hierarchical(self):
        with pytest.raises(ValueError):
            make_triple(semimajor_axes=(200.0, 10.0))

    def test_rejects_unbound(self):
        with pytest.raises(ValueError):
            make_triple(eccentricities=(0.1, 1.0))

    def test_bh_spin_defaults_to_zero(self):
        assert make_triple().bh_spin == 0.0

    def test_rejects_unphysical_bh_spin(self):
        with pytest.raises(ValueError):
            make_triple(bh_spin=1.0)

    def test_dict_roundtrip_with_spin(self):
        t = make_triple(bh_spin=0.9)
        assert TripleInitialConditions.from_dict(t.to_dict()) == t


class TestFilters:
    def test_dynamically_stable(self):
        assert dynamically_stable(make_triple())
        assert not dynamically_stable(make_triple(semimajor_axes=(10.0, 20.0)))

    def test_mutual_inclination_window(self):
        window = mutual_inclination_window(np.radians(40), np.radians(140))
        assert window(make_triple(inclinations=(0.0, np.radians(90))))
        assert not window(make_triple(inclinations=(0.0, np.radians(10))))


class TestPhaseSpaceSampler:
    @pytest.mark.parametrize("metallicity", EXPLORATION_METALLICITIES)
    def test_default_sample_respects_ranges(self, rng, metallicity):
        sampler = PhaseSpaceSampler(default_distributions(metallicity))
        for _ in range(200):
            t = sampler.sample(rng).initial_conditions
            m1, m2, m3 = t.masses
            a_in, a_out = t.semimajor_axes
            assert 21.6 <= m1 <= 22.0 and 10.5 <= m2 <= 11.5 and 9.0 <= m3 <= 10.0
            assert m3 < m2 < m1
            assert 5.0 <= a_in <= 50.0
            assert 10.0 <= a_out / a_in <= 30.0
            assert 0.7 <= t.inclinations[1] <= 2.4
            assert t.metallicities == (metallicity,) * 3
            assert 0.0 <= t.bh_spin <= 0.99

    def test_samples_pass_filters(self, rng):
        sampler = PhaseSpaceSampler()
        for _ in range(200):
            assert dynamically_stable(sampler.sample(rng).initial_conditions)

    def test_reproducible_with_seed(self):
        s = PhaseSpaceSampler()
        a = s.sample(np.random.default_rng(7)).initial_conditions
        b = s.sample(np.random.default_rng(7)).initial_conditions
        assert a == b

    def test_override_single_distribution(self, rng):
        s = PhaseSpaceSampler(distributions={"m1": Fixed(26.0)})
        t = s.sample(rng).initial_conditions
        assert t.masses[0] == 26.0
        assert 10.5 <= t.masses[1] <= 11.5

    def test_default_mass_draws_preserve_independent_uniform_sampling(self):
        expected_rng = np.random.default_rng(42)
        expected = (
            expected_rng.uniform(21.6, 22.0),
            expected_rng.uniform(10.5, 11.5),
            expected_rng.uniform(9.0, 10.0),
        )
        t = PhaseSpaceSampler().draw(np.random.default_rng(42))
        assert t.masses == expected

    def test_direct_secondary_override_remains_supported(self, rng):
        t = PhaseSpaceSampler({"m2": Fixed(15.0)}).draw(rng)
        assert t.masses[1] == 15.0

    def test_fixed_ratio_scales_secondary_with_primary(self, rng):
        sampler = PhaseSpaceSampler({"m1": Uniform(20.0, 40.0), "q_in": Fixed(0.5)})
        samples = [sampler.draw(rng) for _ in range(100)]
        assert all(t.masses[1] == t.masses[0] / 2.0 for t in samples)
        assert min(t.masses[1] for t in samples) < 11.0
        assert max(t.masses[1] for t in samples) > 19.0
        with pytest.raises(ValueError, match="continuous mass-space density"):
            sampler.proposal_pdf(samples[0])

    @pytest.mark.parametrize("ratio", [Fixed(2.0), Fixed(0.0), Fixed(float("nan")), Uniform(0.5, 1.5)])
    def test_invalid_mass_ratio_convention(self, ratio):
        with pytest.raises(ValueError, match="2:1 pair uses q_in=0.5"):
            PhaseSpaceSampler({"q_in": ratio})

    def test_direct_secondary_and_ratio_overrides_are_mutually_exclusive(self):
        with pytest.raises(ValueError, match="either m2 or q_in"):
            PhaseSpaceSampler({"m2": Uniform(10.5, 11.5), "q_in": Fixed(0.5)})

    def test_opt_in_mass_density_has_imf_slope_and_ratio_jacobian(self, rng):
        sampler = PhaseSpaceSampler({
            "m1": PowerLaw(21.6, 22.0, slope=-2.3),
            "q_in": Uniform(10.5 / 21.6, 11.5 / 22.0),
        })
        t = sampler.draw(rng)
        low = replace(t, masses=(21.61, 21.61 * 0.5, t.masses[2]))
        high = replace(t, masses=(21.99, 21.99 * 0.5, t.masses[2]))
        assert sampler.proposal_pdf(high) / sampler.proposal_pdf(low) == pytest.approx(
            (21.99 / 21.61)**(-3.3), rel=1e-12,
        )

    def test_wider_tertiary_range_remains_configurable(self, rng):
        s = PhaseSpaceSampler(distributions={"m3": Uniform(8.0, 15.0)})
        masses = [s.sample(rng).initial_conditions.masses[2] for _ in range(100)]
        assert 8.0 <= min(masses) < 9.0
        assert 10.0 < max(masses) <= 15.0

    @pytest.mark.parametrize("metallicity", [0.0, 0.031, float("nan")])
    def test_invalid_metallicity(self, metallicity):
        with pytest.raises(ValueError, match="SSE metallicity"):
            default_distributions(metallicity)

    def test_high_spin_population(self, rng):
        s = PhaseSpaceSampler(distributions={"chi_bh": Uniform(0.8, 0.99)})
        assert s.sample(rng).initial_conditions.bh_spin >= 0.8

    def test_unknown_distribution_key(self):
        with pytest.raises(KeyError):
            PhaseSpaceSampler(distributions={"m4": Fixed(1.0)})

    def test_counts_rejections(self, rng):
        # Ratio range that is unstable half the time -> attempts > 1 on average.
        s = PhaseSpaceSampler(distributions={"a_ratio": Uniform(2.0, 6.0), "e_out": Fixed(0.0)})
        attempts = [s.sample(rng).n_attempts for _ in range(200)]
        assert min(attempts) >= 1 and np.mean(attempts) > 1.0

    def test_raises_when_filters_never_pass(self, rng):
        s = PhaseSpaceSampler(distributions={"a_ratio": Fixed(1.5)}, max_attempts=50)
        with pytest.raises(SamplingError):
            s.sample(rng)

    def test_custom_filters(self, rng):
        s = PhaseSpaceSampler(filters=[lambda t: t.masses[0] > 21.9])
        assert s.sample(rng).initial_conditions.masses[0] > 21.9

    def test_proposal_density_positive_for_sample(self, rng):
        s = PhaseSpaceSampler()
        t = s.sample(rng).initial_conditions
        assert s.proposal_pdf(t) > 0.0

    @pytest.mark.parametrize("metallicity", EXPLORATION_METALLICITIES)
    def test_fixed_metallicity_proposal_support(self, rng, metallicity):
        s = PhaseSpaceSampler(default_distributions(metallicity))
        t = s.sample(rng).initial_conditions
        assert s.proposal_pdf(t) > 0.0
        other_z = 0.02 if metallicity != 0.02 else 0.03
        off_grid = TripleInitialConditions.from_dict(
            {**t.to_dict(), "metallicities": [other_z] * 3}
        )
        assert s.proposal_pdf(off_grid) == 0.0

    def test_default_distributions_returns_fresh_dict(self):
        d = default_distributions()
        d["m1"] = Fixed(1.0)
        assert default_distributions()["m1"] != Fixed(1.0)
