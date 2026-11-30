"""Plain, MSE-independent view of the system state at one output time."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence, Tuple

import numpy as np

from bhns_scatter.physics import constants as c
from bhns_scatter.physics.kerr import chi_from_spin_frequency
from bhns_scatter.physics.orbits import mutual_inclination


@dataclass(frozen=True)
class Body:
    index: int
    mass: float
    stellar_type: int
    radius: float  # au
    spin_vec: Tuple[float, float, float]  # rad / yr

    @property
    def is_bh(self) -> bool:
        return self.stellar_type == c.BH_TYPE

    @property
    def is_ns(self) -> bool:
        return self.stellar_type == c.NS_TYPE

    @property
    def is_compact(self) -> bool:
        return self.stellar_type in c.COMPACT_TYPES

    @property
    def chi(self) -> Optional[float]:
        if not self.is_bh:
            return None
        return chi_from_spin_frequency(self.mass, float(np.linalg.norm(self.spin_vec)))

    @property
    def spin_unit(self) -> Optional[np.ndarray]:
        norm = np.linalg.norm(self.spin_vec)
        return np.asarray(self.spin_vec) / norm if norm > 0 else None


@dataclass(frozen=True)
class Orbit:
    index: int
    child1: int
    child2: int
    a: float  # au
    e: float
    inclination: float
    lan: float

    @property
    def periapsis(self) -> float:
        return self.a * (1.0 - self.e)

    @property
    def h_unit(self) -> np.ndarray:
        i, lan = self.inclination, self.lan
        return np.array([np.sin(i) * np.sin(lan), -np.sin(i) * np.cos(lan), np.cos(i)])


@dataclass(frozen=True)
class Snapshot:
    time: float  # yr
    bodies: Tuple[Body, ...]
    orbits: Tuple[Orbit, ...]
    integration_flag: int  # 0 secular, >0 direct N-body
    error_code: int

    def body(self, index: int) -> Optional[Body]:
        return next((b for b in self.bodies if b.index == index), None)

    @property
    def inner_orbit(self) -> Optional[Orbit]:
        """Orbit whose two children are both bodies."""
        ids = {b.index for b in self.bodies}
        return next((o for o in self.orbits if o.child1 in ids and o.child2 in ids), None)

    @property
    def outer_orbit(self) -> Optional[Orbit]:
        inner = self.inner_orbit
        if inner is None:
            return None
        return next((o for o in self.orbits if inner.index in (o.child1, o.child2)), None)

    @property
    def inner_bodies(self) -> Tuple[Body, ...]:
        inner = self.inner_orbit
        return () if inner is None else (self.body(inner.child1), self.body(inner.child2))

    @property
    def tertiary(self) -> Optional[Body]:
        outer = self.outer_orbit
        if outer is None:
            return None
        other = outer.child2 if outer.child1 == self.inner_orbit.index else outer.child1
        return self.body(other)

    @property
    def mutual_inclination(self) -> Optional[float]:
        inner, outer = self.inner_orbit, self.outer_orbit
        if inner is None or outer is None:
            return None
        return mutual_inclination(inner.inclination, inner.lan, outer.inclination, outer.lan)

    @property
    def all_compact(self) -> bool:
        return all(b.is_compact for b in self.bodies)

    @property
    def inner_is_bh_ns(self) -> bool:
        return sorted(b.stellar_type for b in self.inner_bodies) == [c.NS_TYPE, c.BH_TYPE]

    def summary(self) -> dict:
        return {
            "t": self.time,
            "kw": [b.stellar_type for b in self.bodies],
            "m": [b.mass for b in self.bodies],
            "a": [o.a for o in self.orbits],
            "e": [o.e for o in self.orbits],
            "integration_flag": self.integration_flag,
        }


def snapshot_from_particles(particles: Sequence, time: float, integration_flag: int, error_code: int) -> Snapshot:
    """Build a snapshot from MSE ``Particle`` objects (or anything with the same attributes)."""
    bodies, orbits = [], []
    for p in particles:
        if p.is_binary:
            orbits.append(Orbit(p.index, p.child1.index, p.child2.index, p.a, p.e, p.INCL, p.LAN))
        else:
            spin = (p.spin_vec_x, p.spin_vec_y, p.spin_vec_z)
            bodies.append(Body(p.index, p.mass, p.stellar_type, p.radius, spin))
    return Snapshot(time, tuple(bodies), tuple(orbits), integration_flag, error_code)
