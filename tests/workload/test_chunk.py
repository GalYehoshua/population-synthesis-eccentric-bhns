import json

import pytest

from bhns_scatter.evolution.conditions import RunSettings
from bhns_scatter.evolution.outcomes import Outcome
from bhns_scatter.mse_interface.settings import MSESettings
from bhns_scatter.sampling.phase_space import PhaseSpaceSampler
from bhns_scatter.workload.chunk import partition_range, run_partition
from bhns_scatter.workload.manifest import create_workload
from bhns_scatter.workload.run import initialize_result_layout, run_workload_case
from bhns_scatter.workload.select import select_candidates
from tests.evolution.test_runner import FakeBackend


@pytest.mark.parametrize("task,expected", [
    (0, (0, 2)), (1, (2, 3)), (2, (3, 4)),
])
def test_partition_range_handles_partial_final_partitions(task, expected):
    assert partition_range(4, task, 3) == expected


def test_chunk_runner_partitions_cases_and_records_attempts(tmp_path, monkeypatch):
    workload, output = tmp_path / "workload", tmp_path / "results"
    create_workload(
        workload, 7, PhaseSpaceSampler(),
        RunSettings(mse=MSESettings(wall_time_max_s=2)),
    )
    seen = []

    def complete(_workload, _output, case_id, _python, _timeout):
        seen.append(case_id)
        return {
            "case_id": case_id, "status": "completed", "returncode": 0,
            "elapsed_s": 0.01, "outcome": "survived", "resolved": True,
            "result": f"case_{case_id:06d}.json",
        }

    monkeypatch.setattr("bhns_scatter.workload.chunk._run_one", complete)
    summary = run_partition(
        workload, output, task_id=1, tasks=3, workers=2,
    )
    assert summary["case_start"] == 3 and summary["case_end"] == 5
    assert summary["completed"] == 2 and summary["technical_failures"] == 0
    assert sorted(seen) == [3, 4]
    attempts = (output / "attempts/chunk_001.jsonl").read_text().splitlines()
    assert sorted(json.loads(line)["case_id"] for line in attempts) == [3, 4]
    assert json.loads((output / "chunks/chunk_001.json").read_text())["status"] == "all_attempted"


def test_chunk_runner_persists_only_failure_diagnostics(tmp_path, monkeypatch):
    workload, output = tmp_path / "workload", tmp_path / "results"
    create_workload(
        workload, 2, PhaseSpaceSampler(),
        RunSettings(mse=MSESettings(wall_time_max_s=2)),
    )

    def failed(_workload, _output, case_id, _python, _timeout):
        return {
            "case_id": case_id, "status": "worker_failed", "returncode": 7,
            "elapsed_s": 0.01, "output": "native failure detail\n",
        }

    monkeypatch.setattr("bhns_scatter.workload.chunk._run_one", failed)
    summary = run_partition(workload, output, task_id=0, tasks=2, workers=1)
    assert summary["technical_failures"] == 1
    assert (output / "logs/chunk_000/case_000000.log").read_text().endswith(
        "native failure detail\n",
    )


def test_candidate_selection_works_with_sharded_results(tmp_path):
    workload, output = tmp_path / "workload", tmp_path / "results"
    create_workload(workload, 2, PhaseSpaceSampler(), RunSettings())
    initialize_result_layout(output, shard_size=1)
    paths = [
        run_workload_case(
            workload, case_id, output, backend_factory=lambda *args: FakeBackend([]),
        )
        for case_id in range(2)
    ]
    data = json.loads(paths[1].read_text())
    data["outcome"] = Outcome.BHNS_ECCENTRIC.value
    data["details"] = {"eccentricity": 0.94}
    paths[1].write_text(json.dumps(data))
    selection = tmp_path / "selection"
    summary = select_candidates(workload, output, selection, min_eccentricity=0.9)
    assert summary["n_results_scanned"] == 2
    assert [row["case_id"] for row in summary["candidates"]] == [1]
    assert (selection / "replay_case_ids.txt").read_text() == "1\n"
