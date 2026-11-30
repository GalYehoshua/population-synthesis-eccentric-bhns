"""Thin wrapper around the MSE Python API (one instance per process at a time)."""

from __future__ import annotations

import importlib
from pathlib import Path
from typing import List, Optional, Sequence

import numpy as np

from bhns_scatter.mse_interface.settings import MSESettings
from bhns_scatter.mse_interface.runtime import activate_library
from bhns_scatter.mse_interface.snapshot import Snapshot, snapshot_from_particles
from bhns_scatter.physics.kerr import spin_frequency_from_chi
from bhns_scatter.sampling.phase_space import TripleInitialConditions

def mse_available() -> bool:
    try:
        load_mse()
    except ModuleNotFoundError as exc:
        if exc.name == "mse":
            return False
        raise
    return True


def load_mse():
    """Import the installed MSE API, never a path-injected source checkout."""
    try:
        mse = importlib.import_module("mse")
    except ModuleNotFoundError as exc:
        if exc.name != "mse":
            raise
        raise ModuleNotFoundError(
            "MSE is not installed. Run `python -m pip install ./mse` "
            "from the project root using the project venv.",
            name="mse",
        ) from exc
    if not all(hasattr(mse, name) for name in ("MSE", "Particle", "Tools")):
        raise ImportError(
            "Imported 'mse' is not the installed stellar-evolution API. "
            "Install it with `python -m pip install ./mse` in the project venv."
        )
    return mse


def _finite_or_none(value):
    value = float(value)
    return value if np.isfinite(value) else None


class MSEBackend:
    def __init__(self, ic: TripleInitialConditions, settings: MSESettings, random_seed: int):
        mse = settings.runtime.load() if settings.runtime is not None else load_mse()
        library = Path(mse.__file__).with_name("libmse.so")
        if not library.is_file():
            raise FileNotFoundError(f"Missing prebuilt MSE library: {library}; workers never compile")
        activate_library(library)
        particles = mse.Tools.create_fully_nested_multiple(
            3,
            list(ic.masses),
            list(ic.semimajor_axes),
            list(ic.eccentricities),
            list(ic.inclinations),
            list(ic.arguments_of_pericentre),
            list(ic.longitudes_of_ascending_node),
            metallicities=list(ic.metallicities),
            stellar_types=[1, 1, 1],
            object_types=[1, 1, 1],
        )
        for p in particles:
            if not p.is_binary:
                p.kick_distribution = settings.kick_distribution
                p.kick_distribution_sigma_km_s_NS = settings.kick_sigma_NS_km_s
                p.kick_distribution_sigma_km_s_BH = settings.kick_sigma_BH_km_s

        code = mse.MSE()
        if Path(code.lib._name).resolve() != library.resolve():
            raise RuntimeError("MSE loaded a native library different from the selected runtime")
        code.add_particles(particles)
        code.random_seed = random_seed
        code.verbose_flag = settings.verbose_flag
        code.wall_time_max_s = settings.wall_time_max_s
        code.include_flybys = settings.include_flybys
        code.NS_model = settings.NS_model
        code.ECSNe_model = settings.ECSNe_model
        code.effective_radius_multiplication_factor_for_collisions_compact_objects = (
            settings.compact_collision_radius_factor
        )
        self.code = code
        self._n_log_seen = 0

    def snapshot(self) -> Snapshot:
        code = self.code
        return snapshot_from_particles(
            code.particles, code.model_time, code.integration_flag, getattr(code, "error_code", 0)
        )

    def evolve(self, t: float) -> Snapshot:
        self.code.evolve_model(t)
        return self.snapshot()

    def new_log_entries(self) -> List[dict]:
        """Return new entries, preserving JSON-compatible collision-time state."""
        n = self.code.lib.get_size_of_log_data()
        if n <= self._n_log_seen:
            return []
        entries = []
        for event in self.code.log[self._n_log_seen:n]:
            entry = {k: v for k, v in event.items() if k != "particles"}
            if event["event_flag"] == 8 and "particles" in event:
                bodies, orbits = [], []
                for p in event["particles"]:
                    if p.is_binary:
                        orbits.append({
                            "index": p.index, "child1": p.child1.index, "child2": p.child2.index,
                            "a": _finite_or_none(p.a), "e": _finite_or_none(p.e),
                            "h_vec": [_finite_or_none(x) for x in (p.h_vec_x, p.h_vec_y, p.h_vec_z)],
                        })
                    else:
                        bodies.append({
                            "index": p.index, "mass": _finite_or_none(p.mass),
                            "stellar_type": p.stellar_type, "radius": _finite_or_none(p.radius),
                            "spin_vec": [_finite_or_none(x) for x in (p.spin_vec_x, p.spin_vec_y, p.spin_vec_z)],
                            "position": [_finite_or_none(x) for x in (p.X, p.Y, p.Z)],
                            "velocity": [_finite_or_none(x) for x in (p.VX, p.VY, p.VZ)],
                        })
                entry["collision_snapshot"] = {"bodies": bodies, "orbits": orbits}
            entries.append(entry)
        self._n_log_seen = n
        return entries

    def set_bh_spin(self, index: int, chi: float, direction: Sequence[float]) -> None:
        """Assign dimensionless spin ``chi`` along ``direction``; MSE picks it up at the next evolve."""
        p = next(p for p in self.code.particles if not p.is_binary and p.index == index)
        unit = np.asarray(direction, dtype=float)
        unit /= np.linalg.norm(unit)
        p.spin_vec_x, p.spin_vec_y, p.spin_vec_z = spin_frequency_from_chi(p.mass, chi) * unit

    def close(self) -> None:
        self.code.reset()
