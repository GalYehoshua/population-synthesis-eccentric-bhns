"""Tidal disruption of a neutron star by a (spinning) black hole. Lengths in km."""
#TODO: would need to update once we have semi analytical models from simulations.

from __future__ import annotations

from dataclasses import dataclass

from bhns_scatter.physics.kerr import r_isco, r_marginally_bound

GM_SUN_OVER_C2_KM = 1.4766250385


@dataclass(frozen=True)
class NeutronStar:
    mass: float = 1.4  # Msun (gravitational)
    radius_km: float = 12.0

    @property
    def compactness(self) -> float:
        return GM_SUN_OVER_C2_KM * self.mass / self.radius_km


def ns_baryonic_mass(ns: NeutronStar) -> float:
    """Lattimer & Prakash (2001) fit."""
    C = ns.compactness
    return ns.mass * (1.0 + 0.6 * C / (1.0 - 0.5 * C))


def ns_tidal_radius(m_bh: float, ns: NeutronStar) -> float:
    """r_t = R_NS (M_BH / M_NS)^(1/3) in km."""
    return ns.radius_km * (m_bh / ns.mass) ** (1.0 / 3.0)


def foucart18_remnant_mass(m_bh: float, ns: NeutronStar, chi_eff: float) -> float:
    """Baryonic mass left outside the BH after a quasi-circular merger (Foucart+ 2018, Eq. 4)."""
    q = m_bh / ns.mass
    eta = q / (1.0 + q) ** 2
    C = ns.compactness
    x = 0.406 * (1.0 - 2.0 * C) / eta ** (1 / 3) - 0.139 * r_isco(chi_eff) * C / eta + 0.255
    return max(x, 0.0) ** 1.761 * ns_baryonic_mass(ns)


def encounter_outcome(r_p_km: float, m_bh: float, ns: NeutronStar, chi_eff: float) -> str:
    """Classify a near-parabolic passage with pericentre ``r_p_km``.

    Returns "none", "tidal_disruption" (NS shredded outside the plunge radius) or "plunge".
    """
    r_t = ns_tidal_radius(m_bh, ns)
    r_plunge = r_marginally_bound(chi_eff) * GM_SUN_OVER_C2_KM * m_bh
    if r_p_km > max(r_t, r_plunge):
        return "none"
    return "tidal_disruption" if r_t > r_plunge else "plunge"
