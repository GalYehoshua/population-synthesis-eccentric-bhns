import numpy as np
import pytest

from bhns_scatter.physics import constants as c
from bhns_scatter.physics.timescales import (
    e_max_quadrupole,
    epsilon_octupole,
    orbital_period,
    t_1pn_precession,
    t_gw_merger,
    t_zlk,
)


def test_orbital_period_earth():
    assert orbital_period(1.0, 1.0) == pytest.approx(1.0)


def test_zlk_scaling():
    base = t_zlk(10.0, 5.0, 10.0, 200.0, 0.0)
    assert t_zlk(10.0, 5.0, 10.0, 400.0, 0.0) == pytest.approx(base * 2**3)
    assert t_zlk(10.0, 5.0, 10.0, 200.0, 0.5) == pytest.approx(base * 0.75**1.5)


def test_1pn_precession_mercury():
    # Mercury: 43 arcsec / century -> period ~ 3e7 yr
    a, e = 0.387, 0.2056
    rate_arcsec_per_century = 360 * 3600 / t_1pn_precession(1.0, a, e) * 100
    assert rate_arcsec_per_century == pytest.approx(43.0, rel=0.02)


def test_gw_merger_hulse_taylor():
    # PSR B1913+16: ~3e8 yr
    period_yr = 0.322997 / 365.25
    a = (2.828 * period_yr**2) ** (1 / 3)
    t = t_gw_merger(1.441, 1.387, a, 0.617)
    assert 2.5e8 < t < 3.5e8


def test_gw_eccentricity_shortens_merger():
    assert t_gw_merger(2.8, 1.4, 0.01, 0.99) < t_gw_merger(2.8, 1.4, 0.01, 0.0) * 1e-4


def test_gw_circular_peters():
    m1, m2, a = 2.8, 1.4, 0.01
    expected = 5 / 256 * c.C_LIGHT**5 * a**4 / (c.G**3 * m1 * m2 * (m1 + m2))
    assert t_gw_merger(m1, m2, a, 0.0) == pytest.approx(expected)


def test_epsilon_octupole():
    assert epsilon_octupole(2.0, 2.0, 1.0, 10.0, 0.5) == 0.0
    assert epsilon_octupole(2.8, 1.4, 1.0, 10.0, 0.5) == pytest.approx((1.4 / 4.2) * 0.1 * 0.5 / 0.75)


@pytest.mark.parametrize("i_deg, expected", [(90.0, 1.0), (39.2, 0.0), (20.0, 0.0)])
def test_e_max(i_deg, expected):
    assert e_max_quadrupole(np.radians(i_deg)) == pytest.approx(expected, abs=1e-2)
