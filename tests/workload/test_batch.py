import json
import subprocess
from types import SimpleNamespace

from bhns_scatter.evolution.conditions import RunSettings
from bhns_scatter.mse_interface.settings import MSESettings
from bhns_scatter.sampling.phase_space import PhaseSpaceSampler
from bhns_scatter.tests.evolution.test_runner import FakeBackend
from bhns_scatter.workload.batch import STATUS, run_batch
from bhns_scatter.workload.manifest import create_workload
from bhns_scatter.workload.run import run_workload_case


def test_batch_continues_after_timeout_and_worker_crash(tmp_path, monkeypatch):
    workload, output = tmp_path / "workload", tmp_path / "results"
    create_workload(workload, 3, PhaseSpaceSampler(), RunSettings(mse=MSESettings(wall_time_max_s=1)))

    def worker(command, **kwargs):
        case_id = int(command[-1])
        assert kwargs["timeout"] == 1
        if case_id == 0:
            raise subprocess.TimeoutExpired(command, 1)
        if case_id == 1:
            return SimpleNamespace(returncode=-11)
        run_workload_case(workload, case_id, output, backend_factory=lambda *a: FakeBackend([]))
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr("bhns_scatter.workload.batch.subprocess.run", worker)
    summary = run_batch(workload, output)
    assert summary == {"n_cases": 3, "worker_failures": 2, "n_unresolved": 2}
    state = json.loads((output / STATUS).read_text())
    assert state["status"] == "all_attempted"
    assert [state["cases"][str(i)]["status"] for i in range(3)] == [
        "process_timeout", "worker_failed", "completed",
    ]
    assert not (output / "case_000000.json").exists()
    assert (output / "logs/case_000000.log").is_file()
