import numpy as np
import pytest

from bhns_scatter.physics.stability import (
    is_mardling_aarseth_stable,
    mardling_aarseth_rp_out_crit,
)


def test_matches_mse_formula():
    # Hand evaluation of MSE src/structure.cpp::compute_rp_out_crit_MA01
    a_in, q_out, e_out, i_mut = 10.0, 0.5, 0.3, 1.0
    expected = a_in * 2.8 * ((1.5 * 1.3 / np.sqrt(0.7)) ** 0.4) * (1.0 - 0.3 / np.pi)
    assert mardling_aarseth_rp_out_crit(a_in, q_out, e_out, i_mut) == pytest.approx(expected)


def test_circular_coplanar_equal_mass_value():
    # q_out = 0.5 (m3 = (m1+m2)/2), e_out = 0: 2.8 * 1.5**0.4
    assert mardling_aarseth_rp_out_crit(1.0, 0.5, 0.0, 0.0) == pytest.approx(2.8 * 1.5**0.4)


def test_retrograde_more_stable_than_prograde():
    pro = mardling_aarseth_rp_out_crit(1.0, 1.0, 0.2, 0.0)
    retro = mardling_aarseth_rp_out_crit(1.0, 1.0, 0.2, np.pi)
    assert retro < pro


@pytest.mark.parametrize(
    "a_out, expected",
    [(5.0 * 10.0, True), (2.0 * 10.0, False)],
)
def test_stability_decision(a_out, expected):
    assert is_mardling_aarseth_stable(25.0, 15.0, 30.0, 10.0, a_out, 0.0, 0.0) is expected


def test_wide_eccentric_outer_orbit_can_be_unstable():
    # Same ratio, but high e_out brings the outer pericentre too close.
    assert is_mardling_aarseth_stable(25.0, 15.0, 30.0, 10.0, 100.0, 0.0, 0.0)
    assert not is_mardling_aarseth_stable(25.0, 15.0, 30.0, 10.0, 100.0, 0.8, 0.0)


def test_invalid_eccentricity():
    with pytest.raises(ValueError):
        mardling_aarseth_rp_out_crit(1.0, 1.0, 1.0, 0.0)
