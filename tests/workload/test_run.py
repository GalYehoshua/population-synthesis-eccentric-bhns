import json

import pytest

from bhns_scatter.evolution.conditions import RunSettings
from bhns_scatter.evolution.outcomes import Outcome
from bhns_scatter.mse_interface.backend import mse_available
from bhns_scatter.mse_interface.settings import MSESettings
from bhns_scatter.sampling.phase_space import PhaseSpaceSampler, TripleInitialConditions
from bhns_scatter.sampling.population import MoeDiStefanoPopulation, PopulationSampler
from tests.evolution.test_runner import FakeBackend
from bhns_scatter.workload.manifest import Case, create_workload, generate_workload, write_workload
from bhns_scatter.workload.run import (
    initialize_result_layout, iter_result_paths, main, result_path, run_workload_case,
)

SETTINGS = RunSettings(mse=MSESettings(end_time=1e8, n_steps=10))


@pytest.fixture
def workload(tmp_path):
    cases = generate_workload(3, PhaseSpaceSampler(), base_seed=0)
    write_workload(tmp_path / "w", cases, SETTINGS)
    return tmp_path / "w", cases


def fake_factory(created):
    def make(ic, mse_settings, random_seed):
        created.append((ic, mse_settings, random_seed))
        return FakeBackend([])
    return make


def test_runs_case_and_writes_result(workload, tmp_path):
    wdir, cases = workload
    created = []
    out = run_workload_case(wdir, 1, tmp_path / "out", backend_factory=fake_factory(created))
    assert out == result_path(tmp_path / "out", 1)
    data = json.loads(out.read_text())
    assert data["case_id"] == 1 and data["outcome"] == Outcome.SURVIVED.value
    assert data["proposal_pdf"] == cases[1].proposal_pdf
    assert created[0][0] == cases[1].initial_conditions and created[0][2] == cases[1].random_seed


def test_skips_finished_case(workload, tmp_path):
    wdir, _ = workload
    created = []
    run_workload_case(wdir, 0, tmp_path / "out", backend_factory=fake_factory(created))
    run_workload_case(wdir, 0, tmp_path / "out", backend_factory=fake_factory(created))
    assert len(created) == 1


def test_sharded_results_preserve_legacy_lookup_contract(workload, tmp_path):
    wdir, _ = workload
    output = tmp_path / "out"
    initialize_result_layout(output, shard_size=2)
    paths = [
        run_workload_case(wdir, case_id, output, backend_factory=fake_factory([]))
        for case_id in range(3)
    ]
    assert paths == [result_path(output, case_id) for case_id in range(3)]
    assert paths[0].parent.name == "shard_000000"
    assert paths[2].parent.name == "shard_000001"
    assert list(iter_result_paths(output)) == paths
    assert len(list((output / "locks").glob("*.lock"))) == 2


def test_result_layout_cannot_change_during_campaign(tmp_path):
    initialize_result_layout(tmp_path, shard_size=10)
    with pytest.raises(ValueError, match="does not match"):
        initialize_result_layout(tmp_path, shard_size=20)


@pytest.mark.parametrize("mode", ["popsyn", "weighted"])
def test_new_pipeline_uses_same_runner_in_both_modes(tmp_path, mode):
    population = MoeDiStefanoPopulation()
    sampler = PopulationSampler(population) if mode == "popsyn" else PhaseSpaceSampler()
    kwargs = {"population": population} if mode == "weighted" else {}
    create_workload(tmp_path / "w", 2, sampler, SETTINGS, mode=mode, **kwargs)
    out = run_workload_case(tmp_path / "w", 1, tmp_path / "out", backend_factory=fake_factory([]))
    data = json.loads(out.read_text())
    assert data["sampling_mode"] == mode and data["sampling"]["mode"] == mode
    assert (data["population_pdf"] is not None) == (mode == "weighted")


def test_does_not_reuse_result_from_different_evolution_settings(workload, tmp_path):
    wdir, _ = workload
    path = run_workload_case(wdir, 0, tmp_path / "out", backend_factory=fake_factory([]))
    data = json.loads(path.read_text())
    data["run_settings"]["mse"]["end_time"] *= 2
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="different evolution settings"):
        run_workload_case(wdir, 0, tmp_path / "out", backend_factory=fake_factory([]))

def test_backend_closed_on_failure(workload, tmp_path):
    wdir, _ = workload
    closed = []

    class Exploding(FakeBackend):
        def evolve(self, t):
            raise RuntimeError("boom")

        def close(self):
            closed.append(True)

    with pytest.raises(RuntimeError):
        run_workload_case(wdir, 0, tmp_path / "out", backend_factory=lambda *a: Exploding([]))
    assert closed == [True]


def test_main_uses_slurm_array_id(workload, tmp_path, monkeypatch):
    wdir, _ = workload
    monkeypatch.setenv("SLURM_ARRAY_TASK_ID", "2")
    calls = []
    monkeypatch.setattr("bhns_scatter.workload.run.run_workload_case", lambda w, i, o: calls.append(i))
    main(["--workload", str(wdir), "--out", str(tmp_path / "out")])
    assert calls == [2]


@pytest.mark.skipif(not mse_available(), reason="MSE library not available")
@pytest.mark.parametrize("mode", ["popsyn", "weighted"])
def test_real_mse_with_new_pipeline(tmp_path, mode):
    kwargs = {"population": MoeDiStefanoPopulation()} if mode == "weighted" else {}
    settings = RunSettings(mse=MSESettings(end_time=1e4, t_first=1e3, n_steps=3, wall_time_max_s=10.0))
    create_workload(tmp_path / "w", 1, PhaseSpaceSampler(), settings, mode=mode, **kwargs)
    path = run_workload_case(tmp_path / "w", 0, tmp_path / "out")
    data = json.loads(path.read_text())
    assert data["sampling_mode"] == mode
    assert data["outcome"] == Outcome.SURVIVED.value
    assert data["time"] == 1e4


@pytest.mark.skipif(not mse_available(), reason="MSE library not available")
def test_end_to_end_with_mse(tmp_path):
    """Real MSE run: this triple is unbound by the first SN (see exploratory runs)."""
    ic = TripleInitialConditions(
        masses=(25.0, 15.0, 30.0), metallicities=(0.02,) * 3, semimajor_axes=(10.0, 200.0),
        eccentricities=(0.05, 0.3), inclinations=(0.001, 1.2), longitudes_of_ascending_node=(0.0, 0.0),
        arguments_of_pericentre=(0.0, 1.0), bh_spin=0.9,
    )
    case = Case(case_id=0, random_seed=1, n_attempts=1, proposal_pdf=1.0, initial_conditions=ic)
    write_workload(tmp_path / "w", [case], RunSettings(mse=MSESettings(end_time=2e7, n_steps=200)))
    data = json.loads(run_workload_case(tmp_path / "w", 0, tmp_path / "out").read_text())
    assert data["outcome"] == Outcome.DISRUPTED.value
    assert 6e6 < data["time"] < 8e6
    assert any(e.get("event_flag") == 2 for e in data["events"])
