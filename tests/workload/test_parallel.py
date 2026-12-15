import json
import threading

from bhns_scatter.evolution.conditions import RunSettings
from bhns_scatter.sampling.phase_space import PhaseSpaceSampler
from bhns_scatter.workload.manifest import create_workload
from bhns_scatter.workload.parallel import STATUS, run_parallel
from bhns_scatter.workload.run import run_workload_case
from tests.evolution.test_runner import FakeBackend


def test_parallel_limits_workers_and_records_retry_candidates(tmp_path, monkeypatch):
    workload, output = tmp_path / "workload", tmp_path / "results"
    create_workload(workload, 6, PhaseSpaceSampler(), RunSettings())
    active = 0
    maximum = 0
    guard = threading.Lock()

    def worker(source, destination, case_id, timeout):
        nonlocal active, maximum
        with guard:
            active += 1
            maximum = max(maximum, active)
        try:
            if case_id in (1, 4):
                return case_id, {"status": "process_timeout", "returncode": None}
            run_workload_case(
                source, case_id, destination,
                backend_factory=lambda *args: FakeBackend([]),
            )
            return case_id, {"status": "completed", "outcome": "survived", "returncode": 0}
        finally:
            with guard:
                active -= 1

    monkeypatch.setattr("bhns_scatter.workload.parallel._run_worker", worker)
    summary = run_parallel(workload, output, workers=2)
    assert summary["n_cases"] == 6
    assert summary["completed"] == 4
    assert summary["retry_candidate_ids"] == [1, 4]
    assert maximum == 2
    state = json.loads((output / STATUS).read_text())
    assert state["workers"] == 2 and state["status"] == "all_attempted"
    retry = json.loads((output / "retry_candidates.json").read_text())
    assert retry["retry_case_ids"] == [1, 4]

    # Timeout/crash candidates are reported, not silently retried on resume.
    run_parallel(workload, output, workers=2)
    assert (json.loads((output / STATUS).read_text())["cases"]["1"]["status"]
            == "process_timeout")
