"""Analytic timescales for stop conditions (units: au, yr, Msun)."""

import numpy as np

from bhns_scatter.physics import constants as c


def orbital_period(mass: float, a: float) -> float:
    return 2.0 * np.pi * np.sqrt(a**3 / (c.G * mass))


def t_zlk(m_in: float, m3: float, a_in: float, a_out: float, e_out: float) -> float:
    """Quadrupole ZLK timescale (Antognini 2015 normalisation, 8/(15 pi))."""
    m_tot = m_in + m3
    p_in = orbital_period(m_in, a_in)
    p_out = orbital_period(m_tot, a_out)
    return 8.0 / (15.0 * np.pi) * (m_tot / m3) * p_out**2 / p_in * (1.0 - e_out**2) ** 1.5


def t_1pn_precession(m_in: float, a_in: float, e_in: float) -> float:
    """Period of 1PN apsidal precession; ZLK is quenched when this is << t_zlk."""
    rate = 3.0 * (c.G * m_in) ** 1.5 / (c.C_LIGHT**2 * a_in**2.5 * (1.0 - e_in**2))
    return 2.0 * np.pi / rate


def t_gw_merger(m1: float, m2: float, a: float, e: float) -> float:
    """Peters (1964) inspiral time with the eccentric fit of Mandel (2021)."""
    t_circ = 5.0 / 256.0 * c.C_LIGHT**5 * a**4 / (c.G**3 * m1 * m2 * (m1 + m2))
    fit = 1.0 + 0.27 * e**10 + 0.33 * e**20 + 0.2 * e**1000
    return t_circ * (1.0 - e**2) ** 3.5 * fit


def epsilon_octupole(m1: float, m2: float, a_in: float, a_out: float, e_out: float) -> float:
    """Octupole strength; |m1 - m2| / (m1 + m2) * (a_in/a_out) * e_out / (1 - e_out^2)."""
    return abs(m1 - m2) / (m1 + m2) * (a_in / a_out) * e_out / (1.0 - e_out**2)


def e_max_quadrupole(i_mut: float) -> float:
    """Test-particle quadrupole maximum eccentricity from e0 ~ 0."""
    return float(np.sqrt(max(0.0, 1.0 - 5.0 / 3.0 * np.cos(i_mut) ** 2)))
