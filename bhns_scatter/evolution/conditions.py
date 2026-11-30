"""Stop conditions. Each check is a pure function returning ``None`` or ``(Outcome, details)``."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from typing import List, Optional, Tuple

import numpy as np

from bhns_scatter import constants as c
from bhns_scatter.evolution.outcomes import Outcome
from bhns_scatter.mse_interface.settings import MSESettings
from bhns_scatter.mse_interface.snapshot import Body, Orbit, Snapshot
from bhns_scatter.physics import constants as physical_constants
from bhns_scatter.physics.kerr import chi_from_spin_frequency, effective_spin
from bhns_scatter.physics.tidal import NeutronStar, encounter_outcome, foucart18_remnant_mass
from bhns_scatter.physics.timescales import epsilon_octupole, t_1pn_precession, t_zlk

Result = Optional[Tuple[Outcome, dict]]

LOG_COLLISION = 8
WALL_TIME_ERRORS = (35, 36)


@dataclass(frozen=True)
class RunSettings:
    mse: MSESettings = field(default_factory=MSESettings)
    ns_radius_km: float = c.DEFAULT_NS_RADIUS_KM
    spin_direction: str = "inner_orbit"  # "inner_orbit": aligned with inner orbit at BH formation; "keep": MSE's
    check_zlk_viability: bool = True
    zlk_window: Tuple[float, float] = c.DEFAULT_ZLK_WINDOW
    octupole_threshold: float = c.DEFAULT_OCTUPOLE_THRESHOLD
    circular_merger_e_max: float = c.DEFAULT_CIRCULAR_MERGER_E_MAX  # below: Foucart+18; above: parabolic r_t vs r_mb
    bhns_eccentricity_threshold: float | None = None
    compact_checkpoint_interval_yr: float | None = None
    event_aware_mergers: bool = False

    def __post_init__(self):
        if self.spin_direction not in ("inner_orbit", "keep"):
            raise ValueError(f"Unknown spin_direction {self.spin_direction!r}")
        if not isinstance(self.event_aware_mergers, bool):
            raise ValueError("event_aware_mergers must be boolean")
        threshold = self.bhns_eccentricity_threshold
        if threshold is not None and (
            isinstance(threshold, bool) or not isinstance(threshold, (int, float))
            or not np.isfinite(threshold) or not 0 <= threshold < 1
        ):
            raise ValueError("bhns_eccentricity_threshold must be None or a finite number in [0, 1)")
        interval = self.compact_checkpoint_interval_yr
        if interval is not None and (
            isinstance(interval, bool) or not isinstance(interval, (int, float))
            or not np.isfinite(interval) or interval <= 0
        ):
            raise ValueError("compact_checkpoint_interval_yr must be None or a positive finite number")

    def to_dict(self) -> dict:
        d = asdict(self)
        d["mse"] = self.mse.to_dict()
        d["zlk_window"] = list(self.zlk_window)
        if self.bhns_eccentricity_threshold is None:
            del d["bhns_eccentricity_threshold"]
        if self.compact_checkpoint_interval_yr is None:
            del d["compact_checkpoint_interval_yr"]
        if not self.event_aware_mergers:
            del d["event_aware_mergers"]
        return d

    @classmethod
    def from_dict(cls, d: dict) -> "RunSettings":
        d = dict(d)
        d["mse"] = MSESettings.from_dict(d["mse"])
        d["zlk_window"] = tuple(d["zlk_window"])
        return cls(**d)


def check_error(snap: Snapshot) -> Result:
    if snap.error_code in WALL_TIME_ERRORS:
        return Outcome.WALL_TIME, {"error_code": snap.error_code}
    if snap.error_code != 0:
        return Outcome.ERROR, {"error_code": snap.error_code}
    return None


def check_unbound(snap: Snapshot) -> Result:
    """A hierarchy of N bodies needs N - 1 orbits; MSE drops orbits that become unbound."""
    if len(snap.orbits) < len(snap.bodies) - 1:
        return Outcome.DISRUPTED, {"n_bodies": len(snap.bodies), "n_orbits": len(snap.orbits)}
    return None


def check_compact_pair(snap: Snapshot) -> Result:
    inner = snap.inner_bodies
    if inner and all(b.is_compact for b in inner) and not snap.inner_is_bh_ns:
        return Outcome.WRONG_REMNANTS, {"inner_types": [b.stellar_type for b in inner], "inner_masses": [b.mass for b in inner]}
    return None


def check_bhns_eccentricity(snap: Snapshot, settings: RunSettings) -> Result:
    """An opt-in checkpoint candidate, not a continuous root or merger detection."""
    threshold = settings.bhns_eccentricity_threshold
    inner = snap.inner_orbit
    if threshold is None or inner is None or not snap.inner_is_bh_ns:
        return None
    if inner.a > 0 and threshold < inner.e < 1:
        return Outcome.BHNS_ECCENTRIC, {
            "eccentricity": inner.e, "threshold": threshold,
            "semimajor_axis_au": inner.a, "periapsis_au": inner.periapsis,
            "inner_masses": [body.mass for body in snap.inner_bodies],
            "inner_types": [body.stellar_type for body in snap.inner_bodies],
            "detection": "evolution-checkpoint",
            "integration_flag": snap.integration_flag,
        }
    return None


def zlk_diagnostics(snap: Snapshot) -> dict:
    inner, outer = snap.inner_orbit, snap.outer_orbit
    m1, m2 = (b.mass for b in snap.inner_bodies)
    m3 = snap.tertiary.mass
    return {
        "i_mut": snap.mutual_inclination,
        "t_zlk": t_zlk(m1 + m2, m3, inner.a, outer.a, outer.e),
        "t_1pn": t_1pn_precession(m1 + m2, inner.a, inner.e),
        "epsilon_oct": epsilon_octupole(m1, m2, inner.a, outer.a, outer.e),
    }


def check_zlk_viability(snap: Snapshot, end_time: float, settings: RunSettings) -> Result:
    if not settings.check_zlk_viability:
        return None
    d = zlk_diagnostics(snap)
    lo, hi = settings.zlk_window
    if not lo <= d["i_mut"] <= hi and d["epsilon_oct"] < settings.octupole_threshold:
        return Outcome.ZLK_INACTIVE, {**d, "reason": "inclination"}
    if d["t_zlk"] > end_time - snap.time:
        return Outcome.ZLK_INACTIVE, {**d, "reason": "timescale"}
    if d["t_1pn"] < d["t_zlk"]:
        return Outcome.ZLK_INACTIVE, {**d, "reason": "1pn_quenched"}
    return None


def spin_orbit_angle(bh: Body, orbit: Orbit) -> float:
    unit = bh.spin_unit
    if unit is None:
        return 0.0
    return float(np.arccos(np.clip(np.dot(unit, orbit.h_unit), -1.0, 1.0)))


def classify_bhns_merger(m_bh: float, chi: float, theta: float, e: float, ns: NeutronStar, settings: RunSettings) -> Tuple[Outcome, dict]:
    chi_eff = effective_spin(chi, theta)
    details = {"m_bh": m_bh, "m_ns": ns.mass, "chi": chi, "theta": theta, "chi_eff": chi_eff, "eccentricity": e}
    if e < settings.circular_merger_e_max:
        m_rem = foucart18_remnant_mass(m_bh, ns, chi_eff)
        disrupted = m_rem > 0.0
        details.update(regime="quasi_circular", remnant_mass=m_rem)
    else:
        disrupted = encounter_outcome(0.0, m_bh, ns, chi_eff) == "tidal_disruption"
        details.update(regime="eccentric")
    return (Outcome.BHNS_DISRUPTION if disrupted else Outcome.BHNS_PLUNGE), details


def _collision_eccentricity(log: List[dict], pair: set) -> Optional[float]:
    for entry in log:
        if entry.get("event_flag") == LOG_COLLISION and {entry.get("index1"), entry.get("index2")} == pair:
            e = entry.get("eccentricity", -1.0)
            return e if e >= 0 else None
    return None


def _event_aware_merger(prev: Snapshot, snap: Snapshot, log: List[dict], settings: RunSettings,
                        assigned: set | None) -> Result:
    event = next((entry for entry in log if entry.get("event_flag") == LOG_COLLISION), None)
    lost = {b.index for b in prev.bodies} - {b.index for b in snap.bodies}
    if event is None and not lost:
        return None
    details = {"lost_bodies": sorted(lost)}
    if event is None or "collision_snapshot" not in event:
        return Outcome.MERGER_UNRESOLVED, {**details, "reasons": ["collision_snapshot_unavailable"]}
    pair = [event.get("index1"), event.get("index2")]
    details.update(collision_time_yr=event.get("time"), collision_pair=pair,
                   integration_flag=event.get("integration_flag"))
    state = event["collision_snapshot"]
    bodies = [b for index in pair for b in state["bodies"] if b["index"] == index]
    if len(set(pair)) != 2 or len(bodies) != 2 or {b["index"] for b in bodies} != set(pair):
        return Outcome.MERGER_UNRESOLVED, {**details, "reasons": ["collision_bodies_unavailable"]}
    types = [b["stellar_type"] for b in bodies]
    details["collision_types"] = types
    if sorted(types) != [physical_constants.NS_TYPE, physical_constants.BH_TYPE]:
        outcome = (Outcome.OTHER_MERGER if all(t in physical_constants.COMPACT_TYPES for t in types)
                   else Outcome.EARLY_MERGER)
        return outcome, details

    bh = next(b for b in bodies if b["stellar_type"] == physical_constants.BH_TYPE)
    ns = next(b for b in bodies if b["stellar_type"] == physical_constants.NS_TYPE)
    orbits = [o for o in state["orbits"] if {o["child1"], o["child2"]} == set(pair)]
    reasons = []
    if assigned is None or bh["index"] not in assigned:
        reasons.append("bh_spin_not_assigned")
    if event.get("integration_flag") != 0 or len(orbits) != 1:
        reasons.append("collision_orbit_unavailable")
    else:
        e = orbits[0]["e"]
        if e is not None and np.isfinite(e) and 0 <= e < 1:
            details.update(eccentricity=e, eccentricity_source="collision_snapshot")
            if settings.bhns_eccentricity_threshold is not None:
                details["eccentric_at_collision"] = e > settings.bhns_eccentricity_threshold
    if reasons:
        return Outcome.MERGER_UNRESOLVED, {**details, "reasons": reasons}

    orbit = orbits[0]
    h_vec, spin_vec = np.asarray(orbit["h_vec"], float), np.asarray(bh["spin_vec"], float)
    values = np.asarray([bh["mass"], ns["mass"], orbit["a"], orbit["e"]], float)
    if (h_vec.shape != (3,) or spin_vec.shape != (3,) or not np.all(np.isfinite(h_vec))
            or not np.all(np.isfinite(spin_vec)) or not np.all(np.isfinite(values))
            or min(bh["mass"], ns["mass"], orbit["a"]) <= 0
            or not 0 <= orbit["e"] < 1):
        return Outcome.MERGER_UNRESOLVED, {**details, "reasons": ["invalid_collision_state"]}
    h_norm, spin_norm = math.hypot(*h_vec), math.hypot(*spin_vec)
    if not math.isfinite(h_norm) or not math.isfinite(spin_norm) or h_norm == 0:
        return Outcome.MERGER_UNRESOLVED, {**details, "reasons": ["invalid_collision_state"]}
    chi = chi_from_spin_frequency(bh["mass"], spin_norm)
    if not np.isfinite(chi):
        return Outcome.MERGER_UNRESOLVED, {**details, "reasons": ["invalid_collision_state"]}
    theta = 0.0 if spin_norm == 0 else float(np.arccos(np.clip(
        np.dot(spin_vec / spin_norm, h_vec / h_norm), -1.0, 1.0,
    )))
    result, classification = classify_bhns_merger(
        bh["mass"], chi, theta, orbit["e"],
        NeutronStar(ns["mass"], settings.ns_radius_km), settings,
    )
    return result, {**classification, **details}


def check_merger(prev: Snapshot, snap: Snapshot, log: List[dict], settings: RunSettings,
                 assigned: set | None = None) -> Result:
    if settings.event_aware_mergers:
        return _event_aware_merger(prev, snap, log, settings, assigned)
    lost = {b.index for b in prev.bodies} - {b.index for b in snap.bodies}
    if not lost:
        return None
    pair = {b.index for b in prev.inner_bodies}
    if prev.inner_is_bh_ns and pair <= lost:
        bh = next(b for b in prev.inner_bodies if b.is_bh)
        ns_body = next(b for b in prev.inner_bodies if b.is_ns)
        e = _collision_eccentricity(log, pair)
        e = prev.inner_orbit.e if e is None else e
        ns = NeutronStar(ns_body.mass, settings.ns_radius_km)
        return classify_bhns_merger(bh.mass, bh.chi, spin_orbit_angle(bh, prev.inner_orbit), e, ns, settings)
    lost_bodies = [prev.body(i) for i in lost]
    details = {"lost_bodies": sorted(lost), "lost_types": [b.stellar_type for b in lost_bodies]}
    if all(b.is_compact for b in lost_bodies):
        return Outcome.OTHER_MERGER, details
    return Outcome.EARLY_MERGER, details
