import json

import numpy as np
import pytest

from bhns_scatter.evolution.conditions import RunSettings
from bhns_scatter.evolution.outcomes import Outcome
from bhns_scatter.evolution.runner import RunResult, run_case, time_grid
from bhns_scatter.mse_interface.settings import MSESettings
from bhns_scatter.mse_interface.snapshot import Snapshot
from bhns_scatter.physics.kerr import spin_frequency_from_chi
from bhns_scatter.sampling.phase_space import TripleInitialConditions
from bhns_scatter.tests.builders import BH, MS, NS, body, collision_event, orbit, triple

IC = TripleInitialConditions(
    masses=(25.0, 15.0, 30.0), metallicities=(0.02,) * 3, semimajor_axes=(10.0, 200.0),
    eccentricities=(0.05, 0.3), inclinations=(0.0, 1.4), longitudes_of_ascending_node=(0.0, 0.0),
    arguments_of_pericentre=(0.0, 0.0), bh_spin=0.95,
)


class FakeBackend:
    """Replays scripted snapshots; mimics MSE by storing assigned spins."""

    def __init__(self, snapshots, logs=None):
        self.snapshots = list(snapshots)
        self.logs = list(logs or [[] for _ in snapshots])
        self.spins = {}
        self.calls = []
        self._current = triple()

    def snapshot(self):
        return self._current

    def evolve(self, t):
        self.calls.append(t)
        snap = self.snapshots.pop(0) if self.snapshots else self._current
        bodies = tuple(
            body(b.index, b.mass, b.stellar_type, self.spins.get(b.index, b.spin_vec)) for b in snap.bodies
        )
        self._current = Snapshot(t, bodies, snap.orbits, snap.integration_flag, snap.error_code)
        return self._current

    def new_log_entries(self):
        return self.logs.pop(0) if self.logs else []

    def set_bh_spin(self, index, chi, direction):
        m = self._current.body(index).mass
        self.spins[index] = tuple(spin_frequency_from_chi(m, chi) * np.asarray(direction, float))
        cur = self._current
        bodies = tuple(body(b.index, b.mass, b.stellar_type, self.spins.get(b.index, b.spin_vec)) for b in cur.bodies)
        self._current = Snapshot(cur.time, bodies, cur.orbits, cur.integration_flag, cur.error_code)


def settings(**kw):
    return RunSettings(mse=MSESettings(end_time=1e8, n_steps=20, **kw))


def compact_triple(e_in=0.5, incl_out=np.radians(85)):
    return triple(kws=(BH, NS, BH), masses=(2.8, 1.4, 8.0), a=(1.0, 20.0), e=(e_in, 0.3), incl=(0.0, incl_out))


def merged():
    return Snapshot(0, (body(5, 4.1, BH), body(2, 8.0, BH)), (orbit(6, 5, 2, 20.0, 0.3),), 0, 0)


def test_time_grid():
    g = time_grid(1e8, 5, 1e4)
    assert g[0] == pytest.approx(1e4) and g[-1] == pytest.approx(1e8) and len(g) == 5
    assert np.all(np.diff(g) > 0)


def test_fine_checkpoints_start_at_first_inner_remnant_and_keep_original_grid():
    backend = FakeBackend([
        triple(),
        triple(kws=(BH, MS, MS)),
        triple(kws=(BH, NS, MS), e=(0.2, 0.1)),
        triple(kws=(BH, NS, MS), e=(0.9, 0.1)),
    ])
    configured = RunSettings(
        mse=MSESettings(end_time=1000, n_steps=3, t_first=10),
        bhns_eccentricity_threshold=0.8,
        compact_checkpoint_interval_yr=20,
    )
    result = run_case(backend, IC, configured)
    assert backend.calls == pytest.approx([10, 100, 120, 140])
    assert result.outcome is Outcome.BHNS_ECCENTRIC


def test_fine_checkpoints_include_original_grid_and_end_time():
    backend = FakeBackend([triple(kws=(BH, MS, MS))])
    configured = RunSettings(
        mse=MSESettings(end_time=100, n_steps=3, t_first=1),
        compact_checkpoint_interval_yr=35,
    )
    result = run_case(backend, IC, configured)
    assert backend.calls == pytest.approx([1, 10, 45, 80, 100])
    assert result.outcome is Outcome.SURVIVED


def test_tertiary_remnant_does_not_trigger_inner_refinement():
    backend = FakeBackend([triple(kws=(MS, MS, BH))])
    configured = RunSettings(
        mse=MSESettings(end_time=100, n_steps=3, t_first=1),
        compact_checkpoint_interval_yr=2,
    )
    run_case(backend, IC, configured)
    assert backend.calls == pytest.approx([1, 10, 100])


def test_fine_checkpoints_start_from_initial_compact_remnant():
    backend = FakeBackend([])
    backend._current = triple(kws=(BH, MS, MS))
    configured = RunSettings(
        mse=MSESettings(end_time=10, n_steps=2, t_first=5),
        compact_checkpoint_interval_yr=2,
    )
    run_case(backend, IC, configured)
    assert backend.calls == pytest.approx([2, 4, 5, 7, 9, 10])


def test_survives_to_end_time():
    res = run_case(FakeBackend([]), IC, settings())
    assert res.outcome is Outcome.SURVIVED
    assert res.time == pytest.approx(1e8)


def test_stops_on_disruption():
    unbound = triple(kws=(MS, MS, BH))
    unbound = Snapshot(0, unbound.bodies, unbound.orbits[:1], 0, 0)
    backend = FakeBackend([triple(), unbound, triple()])
    res = run_case(backend, IC, settings())
    assert res.outcome is Outcome.DISRUPTED
    assert len(backend.calls) == 2


def test_spin_assigned_at_bh_formation_along_inner_orbit():
    backend = FakeBackend([triple(kws=(BH, MS, MS), incl=(0.3, 1.4))])
    res = run_case(backend, IC, settings())
    unit = np.asarray(backend.spins[0]) / np.linalg.norm(backend.spins[0])
    assert np.allclose(unit, orbit(3, 0, 1, 1, 0, incl=0.3).h_unit)
    assert backend._current.body(0).chi == pytest.approx(0.95)
    assert any(e["event"] == "bh_spin_assigned" for e in res.events)


def test_spin_assigned_only_once():
    backend = FakeBackend([triple(kws=(BH, MS, MS))] * 3)
    res = run_case(backend, IC, settings())
    assert sum(e["event"] == "bh_spin_assigned" for e in res.events) == 1


def test_tertiary_bh_gets_no_spin():
    backend = FakeBackend([triple(kws=(MS, MS, BH))])
    run_case(backend, IC, settings())
    assert backend.spins == {}


def test_wrong_remnants():
    res = run_case(FakeBackend([triple(kws=(BH, BH, MS))]), IC, settings())
    assert res.outcome is Outcome.WRONG_REMNANTS


def test_zlk_inactive_stops_once_all_compact():
    res = run_case(FakeBackend([compact_triple(incl_out=np.radians(5))]), IC, settings())
    assert res.outcome is Outcome.ZLK_INACTIVE


def test_eccentric_stop_precedes_analytic_filter_and_ignores_stellar_high_e():
    backend = FakeBackend([
        triple(kws=(BH, MS, MS), e=(0.95, 0.1)),
        triple(kws=(BH, NS, MS), masses=(2.8, 1.4, 8), a=(1, 20), e=(0.8, 0.3)),
        compact_triple(e_in=0.9, incl_out=np.radians(5)),
        compact_triple(e_in=0.99),
    ])
    configured = RunSettings(mse=MSESettings(end_time=1e8, n_steps=20),
                             bhns_eccentricity_threshold=0.8)
    result = run_case(backend, IC, configured)
    assert result.outcome is Outcome.BHNS_ECCENTRIC
    assert len(backend.calls) == 3
    assert result.details["eccentricity"] == 0.9
    assert len(result.history) == 3


def test_bhns_disruption_with_high_spin():
    log = [[], [{"event_flag": 8, "index1": 0, "index2": 1, "eccentricity": 0.9}]]
    backend = FakeBackend([compact_triple(), merged()], log)
    res = run_case(backend, IC, settings())
    assert res.outcome is Outcome.BHNS_DISRUPTION
    assert res.details["chi_eff"] == pytest.approx(0.95)


def test_bhns_plunge_without_spin():
    log = [[], [{"event_flag": 8, "index1": 0, "index2": 1, "eccentricity": 0.9}]]
    ic = TripleInitialConditions(**{**IC.to_dict(), "bh_spin": 0.0})
    res = run_case(FakeBackend([compact_triple(), merged()], log), ic, settings())
    assert res.outcome is Outcome.BHNS_PLUNGE


def test_event_aware_merger_retains_unresolved_collision_snapshot():
    event = collision_event(triple(kws=(BH, NS, MS), masses=(2.8, 1.4, 8.0), e=(0.95, 0.1)), time=2)
    backend = FakeBackend([merged()], [[event]])
    configured = RunSettings(event_aware_mergers=True, bhns_eccentricity_threshold=0.9)
    result = run_case(backend, IC, configured)
    assert result.outcome is Outcome.MERGER_UNRESOLVED
    assert result.details["collision_time_yr"] == 2
    assert result.details["eccentric_at_collision"] is True
    assert json.loads(json.dumps(result.to_dict(), allow_nan=False))["events"][0] == event


def test_records_history_and_log_events():
    backend = FakeBackend([triple(), compact_triple()], [[{"event_flag": 2, "index1": 2, "time": 6e6}], []])
    res = run_case(backend, IC, settings())
    assert res.history[0]["kw"] == [MS, MS, MS]
    assert any(e.get("event_flag") == 2 for e in res.events)


def test_result_json_roundtrip():
    res = run_case(FakeBackend([]), IC, settings())
    d = json.loads(json.dumps(res.to_dict()))
    assert RunResult.from_dict(d).outcome is Outcome.SURVIVED
