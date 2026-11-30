import json
import math

import pytest

from bhns_scatter.analysis.samples import RunSource, collect_samples
from bhns_scatter.evolution.conditions import RunSettings
from bhns_scatter.sampling.phase_space import PhaseSpaceSampler
from bhns_scatter.tests.builders import BH, MS, NS, collision_event, triple
from bhns_scatter.tests.evolution.test_runner import FakeBackend, merged
from bhns_scatter.workload.manifest import create_workload, read_workload
from bhns_scatter.workload.run import run_workload_case


def make_run(tmp_path, label, snap):
    workload, results = tmp_path / label / "workload", tmp_path / label / "results"
    create_workload(workload, 2, PhaseSpaceSampler(), RunSettings(bhns_eccentricity_threshold=0.8))
    run_workload_case(workload, 0, results, backend_factory=lambda *args: FakeBackend([snap]))
    return RunSource(label, workload, results)


def test_join_multiple_runs_keeps_case_identity_and_missing_or_failed_cases(tmp_path):
    good = make_run(tmp_path, "one", triple(kws=(BH, NS, MS), e=(0.9, 0.1)))
    timed_out = make_run(tmp_path, "two", triple(error_code=36))
    rows = collect_samples([good, timed_out])
    assert len(rows) == 4
    assert [(r["run"], r["case_id"]) for r in rows] == [("one", 0), ("one", 1), ("two", 0), ("two", 1)]
    assert [r["outcome"] for r in rows] == ["bhns_eccentric", "missing", "wall_time", "missing"]
    assert sum(r["resolved"] for r in rows) == 1
    assert rows[0]["event_eccentricity"] == 0.9 and rows[0]["event_kind"] == "checkpoint"
    assert all(r["event_eccentricity"] is None for r in rows[1:])
    ic = read_workload(good.workload)[0][0].initial_conditions
    assert rows[0]["initial_eccentricity_inner"] == ic.eccentricities[0]
    assert rows[0]["initial_period_outer_days"] == pytest.approx(
        365.25 * math.sqrt(ic.semimajor_axes[1]**3 / sum(ic.masses)),
    )


def test_repeated_run_or_label_is_an_error_not_double_counting(tmp_path):
    run = make_run(tmp_path, "one", triple())
    with pytest.raises(ValueError, match="unique"):
        collect_samples([run, run])
    with pytest.raises(ValueError, match="unique"):
        collect_samples([run, RunSource("alias", run.workload, run.results)])


def test_mismatched_results_rejected(tmp_path):
    run = make_run(tmp_path, "one", triple())
    path = run.results / "case_000000.json"
    data = json.loads(path.read_text())
    data["run_settings"]["bhns_eccentricity_threshold"] = 0.9
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="different evolution settings"):
        collect_samples([run])


def test_unresolved_merger_remains_unresolved_and_preserves_measured_eccentricity(tmp_path):
    workload, results = tmp_path / "workload", tmp_path / "results"
    settings = RunSettings(event_aware_mergers=True, bhns_eccentricity_threshold=0.9)
    create_workload(workload, 1, PhaseSpaceSampler(), settings)
    event = collision_event(triple(kws=(BH, NS, MS), e=(0.95, 0.1)))
    run_workload_case(workload, 0, results, backend_factory=lambda *args: FakeBackend([merged()], [[event]]))
    row = collect_samples([RunSource("one", workload, results)])[0]
    assert row["outcome"] == "merger_unresolved"
    assert row["resolved"] is False
    assert row["event_eccentricity"] == 0.95 and row["event_kind"] == "merger"
