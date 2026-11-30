import numpy as np
import pytest

from bhns_scatter.physics import constants as c
from bhns_scatter.physics.kerr import (
    chi_from_spin_frequency,
    effective_spin,
    gravitational_radius,
    r_isco,
    r_marginally_bound,
    spin_frequency_from_chi,
)


class TestISCO:
    @pytest.mark.parametrize("chi, expected", [(0.0, 6.0), (1.0, 1.0), (-1.0, 9.0)])
    def test_limits(self, chi, expected):
        assert r_isco(chi) == pytest.approx(expected, abs=1e-6)

    def test_known_value(self):
        # Bardeen, Press & Teukolsky (1972): chi = 0.9 prograde -> 2.3209 M
        assert r_isco(0.9) == pytest.approx(2.3209, abs=1e-4)

    def test_high_spin_reduces_isco(self):
        chis = np.linspace(-0.99, 0.99, 50)
        assert np.all(np.diff([r_isco(x) for x in chis]) < 0)

    def test_rejects_unphysical_spin(self):
        with pytest.raises(ValueError):
            r_isco(1.1)


class TestMarginallyBound:
    @pytest.mark.parametrize("chi, expected", [(0.0, 4.0), (1.0, 1.0), (-1.0, 3.0 + 2.0 * np.sqrt(2.0))])
    def test_limits(self, chi, expected):
        assert r_marginally_bound(chi) == pytest.approx(expected)

    def test_inside_isco(self):
        for chi in (-0.9, 0.0, 0.5, 0.9):
            assert r_marginally_bound(chi) < r_isco(chi)


class TestEffectiveSpin:
    def test_projection(self):
        assert effective_spin(0.8, 0.0) == pytest.approx(0.8)
        assert effective_spin(0.8, np.pi) == pytest.approx(-0.8)
        assert effective_spin(0.8, np.pi / 2) == pytest.approx(0.0, abs=1e-12)


class TestSpinFrequency:
    @pytest.mark.parametrize("chi", [0.0, 0.1, 0.5, 0.9, 0.998])
    def test_roundtrip_matches_mse_convention(self, chi):
        m = 2.8
        omega = spin_frequency_from_chi(m, chi)
        assert chi_from_spin_frequency(m, omega) == pytest.approx(chi, abs=1e-10)

    def test_extremal_value(self):
        # chi = 1 -> Omega_H = c^3 / (2 G m)
        m = 3.0
        assert spin_frequency_from_chi(m, 1.0) == pytest.approx(c.C_LIGHT**3 / (2 * c.G * m))


def test_gravitational_radius_in_km():
    # G M_sun / c^2 = 1.4766 km
    assert gravitational_radius(1.0) / c.KM == pytest.approx(1.4766, rel=1e-3)
