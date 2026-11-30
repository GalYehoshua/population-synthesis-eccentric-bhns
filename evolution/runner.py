"""Step-wise evolution of one system through the MSE Python API with early stopping."""

from __future__ import annotations

import time as wallclock
from dataclasses import dataclass, field
from typing import List, Optional

import numpy as np

from bhns_scatter.evolution.conditions import (
    Result,
    RunSettings,
    check_bhns_eccentricity,
    check_compact_pair,
    check_error,
    check_merger,
    check_unbound,
    check_zlk_viability,
    zlk_diagnostics,
)
from bhns_scatter.evolution.outcomes import Outcome
from bhns_scatter.mse_interface.snapshot import Snapshot
from bhns_scatter.sampling.phase_space import TripleInitialConditions


@dataclass
class RunResult:
    outcome: Outcome
    time: float
    details: dict = field(default_factory=dict)
    events: List[dict] = field(default_factory=list)
    history: List[dict] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {"outcome": self.outcome.value, "time": self.time, "details": self.details,
                "events": self.events, "history": self.history}

    @classmethod
    def from_dict(cls, d: dict) -> "RunResult":
        return cls(Outcome(d["outcome"]), d["time"], d["details"], d["events"], d["history"])


def time_grid(end_time: float, n_steps: int, t_first: float) -> np.ndarray:
    return np.geomspace(t_first, end_time, n_steps)


def _assign_spins(backend, snap: Snapshot, ic: TripleInitialConditions, settings: RunSettings, assigned: set) -> List[dict]:
    events = []
    for b in snap.inner_bodies:
        if not b.is_bh or b.index in assigned:
            continue
        direction = snap.inner_orbit.h_unit
        if settings.spin_direction == "keep" and b.spin_unit is not None:
            direction = b.spin_unit
        backend.set_bh_spin(b.index, ic.bh_spin, direction)
        assigned.add(b.index)
        events.append({"event": "bh_spin_assigned", "time": snap.time, "index": b.index,
                       "chi": ic.bh_spin, "direction": [float(x) for x in direction]})
    return events


def run_case(backend, ic: TripleInitialConditions, settings: RunSettings) -> RunResult:
    """``backend`` provides snapshot(), evolve(t), new_log_entries(), set_bh_spin(index, chi, direction)."""
    end_time = settings.mse.end_time
    events: List[dict] = []
    history: List[dict] = []
    assigned: set = set()
    zlk_checked = False
    prev = backend.snapshot()
    start = wallclock.time()

    def finish(result: Result, snap: Snapshot) -> RunResult:
        outcome, details = result
        return RunResult(outcome, snap.time, details, events, history)

    grid = iter(time_grid(end_time, settings.mse.n_steps, settings.mse.t_first))
    next_grid = next(grid, None)
    refine = any(b.is_compact for b in prev.inner_bodies)
    while next_grid is not None:
        t = float(next_grid)
        if refine and settings.compact_checkpoint_interval_yr is not None:
            t = min(t, prev.time + settings.compact_checkpoint_interval_yr)
            if t <= prev.time:
                raise ValueError("compact_checkpoint_interval_yr is too small to advance the simulation time")
        if t == next_grid:
            next_grid = next(grid, None)
        snap = backend.evolve(float(t))
        log = backend.new_log_entries()
        events.extend(log)
        history.append(snap.summary())

        result = (check_error(snap) or check_merger(prev, snap, log, settings, assigned)
                  or check_unbound(snap) or check_compact_pair(snap))
        if result:
            return finish(result, snap)

        new_spins = _assign_spins(backend, snap, ic, settings, assigned)
        if new_spins:
            events.extend(new_spins)
            snap = backend.snapshot()

        result = check_bhns_eccentricity(snap, settings)
        if result:
            return finish(result, snap)

        if not zlk_checked and snap.all_compact and snap.inner_is_bh_ns and snap.outer_orbit is not None:
            zlk_checked = True
            events.append({"event": "compact_triple_formed", "time": snap.time, **zlk_diagnostics(snap)})
            result = check_zlk_viability(snap, end_time, settings)
            if result:
                return finish(result, snap)

        if wallclock.time() - start > settings.mse.wall_time_max_s:
            return finish((Outcome.WALL_TIME, {"error_code": -35}), snap)
        refine = refine or any(b.is_compact for b in snap.inner_bodies)
        prev = snap

    return RunResult(Outcome.SURVIVED, prev.time, {}, events, history)
