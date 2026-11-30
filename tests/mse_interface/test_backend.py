"""Integration tests against the compiled MSE library (skipped if unavailable)."""

import json
from dataclasses import replace

import numpy as np
import pytest

from bhns_scatter.evolution.conditions import RunSettings
from bhns_scatter.evolution.outcomes import Outcome
from bhns_scatter.evolution.runner import run_case
from bhns_scatter.mse_interface.backend import MSEBackend, mse_available
from bhns_scatter.mse_interface.settings import MSESettings
from bhns_scatter.sampling.phase_space import TripleInitialConditions

pytestmark = pytest.mark.skipif(not mse_available(), reason="MSE library not available")


@pytest.fixture
def ic():
    return TripleInitialConditions(
        masses=(25.0, 15.0, 30.0),
        metallicities=(0.02, 0.02, 0.02),
        semimajor_axes=(10.0, 200.0),
        eccentricities=(0.05, 0.3),
        inclinations=(0.001, 1.2),
        longitudes_of_ascending_node=(0.0, 0.0),
        arguments_of_pericentre=(0.0, 1.0),
    )


@pytest.fixture
def backend_factory():
    created = []

    def make(ic, settings, seed=1):
        b = MSEBackend(ic, settings, random_seed=seed)
        created.append(b)
        return b

    yield make
    for b in created:
        b.close()


def test_initial_snapshot_matches_ic(ic, backend_factory):
    snap = backend_factory(ic, MSESettings()).snapshot()
    assert [b.mass for b in snap.bodies] == list(ic.masses)
    assert snap.inner_orbit.a == pytest.approx(10.0)
    assert snap.outer_orbit.a == pytest.approx(200.0)
    assert snap.mutual_inclination == pytest.approx(1.2 - 0.001, abs=1e-6)


def test_supernova_shows_up_in_log(ic, backend_factory):
    backend = backend_factory(ic, MSESettings())
    backend.evolve(7.0e6)
    events = [e["event_flag"] for e in backend.new_log_entries()]
    assert 2 in events  # LOG_SNE_START
    assert backend.new_log_entries() == []  # entries are only returned once


def test_set_bh_spin_is_used_by_mse(ic, backend_factory):
    backend = backend_factory(ic, MSESettings(kick_sigma_NS_km_s=0.0, kick_sigma_BH_km_s=0.0))
    snap = backend.evolve(7.0e6)
    bh = next(b for b in snap.bodies if b.is_bh)
    backend.set_bh_spin(bh.index, 0.9, (0.0, 0.0, 1.0))
    snap = backend.evolve(7.1e6)
    bh = next(b for b in snap.bodies if b.index == bh.index)
    assert bh.chi == pytest.approx(0.9, abs=1e-6)
    assert np.allclose(bh.spin_unit, (0, 0, 1), atol=1e-3)


def test_fine_checkpoints_after_inner_bh_formation(ic, backend_factory):
    settings = MSESettings(
        end_time=8.1e6, n_steps=2, t_first=8e6,
        kick_sigma_NS_km_s=0.0, kick_sigma_BH_km_s=0.0,
    )
    backend = backend_factory(ic, settings)
    result = run_case(
        backend, ic,
        RunSettings(mse=settings, check_zlk_viability=False, compact_checkpoint_interval_yr=2e4),
    )
    assert result.outcome is Outcome.SURVIVED
    assert result.history[0]["kw"][0] == 14
    assert [entry["t"] for entry in result.history] == pytest.approx(
        [8e6, 8.02e6, 8.04e6, 8.06e6, 8.08e6, 8.1e6]
    )


def test_native_collision_snapshot_preserves_pre_collision_state(ic, backend_factory):
    ic = replace(ic, semimajor_axes=(0.01, 200.0), eccentricities=(0.5, 0.3))
    backend = backend_factory(ic, MSESettings())
    snap = backend.evolve(100)
    assert len(snap.bodies) == 2
    event = next(e for e in backend.new_log_entries() if e["event_flag"] == 8)
    state = event["collision_snapshot"]
    assert event["eccentricity"] == -1
    assert [b["index"] for b in state["bodies"]] == [0, 1, 2]
    assert [b["stellar_type"] for b in state["bodies"]] == [1, 1, 1]
    inner = next(o for o in state["orbits"] if o["index"] == event["binary_index"])
    assert {inner["child1"], inner["child2"]} == {event["index1"], event["index2"]}
    assert inner["e"] == pytest.approx(0.5)
    assert len(state["bodies"][0]["position"]) == len(state["bodies"][0]["velocity"]) == 3
    json.dumps(event, allow_nan=False)
    assert backend.new_log_entries() == []
