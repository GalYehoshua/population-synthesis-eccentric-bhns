"""Kerr black-hole orbits. Radii are in units of G M / c^2 unless stated otherwise.

Spin ``chi`` is signed: chi > 0 prograde, chi < 0 retrograde w.r.t. the orbit.
"""

import numpy as np

from bhns_scatter.physics import constants as c


def _check(chi):
    if not -1.0 <= chi <= 1.0:
        raise ValueError(f"|chi| must be <= 1, got {chi}")


def r_isco(chi: float) -> float:
    """Innermost stable circular orbit (Bardeen, Press & Teukolsky 1972)."""
    _check(chi)
    a = abs(chi)
    z1 = 1.0 + (1.0 - a**2) ** (1 / 3) * ((1.0 + a) ** (1 / 3) + (1.0 - a) ** (1 / 3))
    z2 = np.sqrt(3.0 * a**2 + z1**2)
    root = np.sqrt(max((3.0 - z1) * (3.0 + z1 + 2.0 * z2), 0.0))
    return float(3.0 + z2 - np.sign(chi) * root)


def r_marginally_bound(chi: float) -> float:
    """Pericentre of the marginally bound (parabolic) equatorial orbit; plunge limit for e ~ 1."""
    _check(chi)
    return float(2.0 - chi + 2.0 * np.sqrt(1.0 - chi))


def effective_spin(chi: float, theta: float) -> float:
    """Spin projected on the orbital angular momentum; theta = spin-orbit angle (rad).

    Crude stand-in for inclined Kerr orbits, commonly used in BH-NS disruption estimates.
    """
    return float(chi * np.cos(theta))


def gravitational_radius(mass: float) -> float:
    """G M / c^2 in au."""
    return c.G * mass / c.C_LIGHT**2


def spin_frequency_from_chi(mass: float, chi: float) -> float:
    """Spin frequency (rad/yr) used by MSE for BHs (ODE_postnewtonian.cpp)."""
    _check(chi)
    return c.C_LIGHT**3 * chi / (2.0 * c.G * mass * (1.0 + np.sqrt(1.0 - chi**2)))


def chi_from_spin_frequency(mass: float, omega: float) -> float:
    """Inverse of :func:`spin_frequency_from_chi` (same formula as MSE)."""
    A = 2.0 * c.G * mass * omega
    return float(2.0 * c.C_LIGHT**3 * A / (c.C_LIGHT**6 + A * A))
