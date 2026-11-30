import numpy as np
import pytest

from bhns_scatter.physics.tidal import (
    NeutronStar,
    encounter_outcome,
    foucart18_remnant_mass,
    ns_baryonic_mass,
    ns_tidal_radius,
)

NS = NeutronStar(mass=1.4, radius_km=12.0)


def test_compactness():
    assert NS.compactness == pytest.approx(1.4 * 1.4766 / 12.0, rel=1e-3)


def test_baryonic_mass_exceeds_gravitational():
    assert ns_baryonic_mass(NS) > NS.mass


def test_tidal_radius_scaling():
    assert ns_tidal_radius(2.8, NS) == pytest.approx(12.0 * 2.0 ** (1 / 3))
    assert ns_tidal_radius(11.2, NS) == pytest.approx(2 * ns_tidal_radius(1.4, NS))


class TestFoucart18:
    def test_hand_evaluation(self):
        m_bh, chi = 2.8, 0.0
        C = NS.compactness
        eta = (2.0 / 9.0)
        x = 0.406 * (1 - 2 * C) / eta ** (1 / 3) - 0.139 * 6.0 * C / eta + 0.255
        expected = x**1.761 * ns_baryonic_mass(NS)
        assert foucart18_remnant_mass(m_bh, NS, chi) == pytest.approx(expected)

    def test_high_spin_increases_remnant(self):
        masses = [foucart18_remnant_mass(2.8, NS, chi) for chi in np.linspace(-0.9, 0.99, 30)]
        assert np.all(np.diff(masses) >= 0)
        assert masses[-1] > 0.1

    def test_heavy_nonspinning_bh_swallows_ns(self):
        assert foucart18_remnant_mass(10.0, NS, 0.0) == 0.0

    def test_spin_rescues_heavy_bh(self):
        assert foucart18_remnant_mass(10.0, NS, 0.95) > 0.0


class TestEncounterOutcome:
    def test_far_encounter(self):
        assert encounter_outcome(1000.0, 2.8, NS, 0.0) == "none"

    def test_nonspinning_plunge(self):
        # r_t ~ 15 km < r_mb(0) = 4 GM/c^2 ~ 16.5 km for a 2.8 Msun BH
        assert encounter_outcome(5.0, 2.8, NS, 0.0) == "plunge"

    def test_high_spin_allows_disruption(self):
        assert encounter_outcome(14.0, 2.8, NS, 0.95) == "tidal_disruption"

    def test_retrograde_spin_plunges(self):
        assert encounter_outcome(14.0, 2.8, NS, -0.95) == "plunge"
