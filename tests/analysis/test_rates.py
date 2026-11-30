import json
from dataclasses import replace

import pytest

from bhns_scatter.analysis.rates import main, summarize_workload
from bhns_scatter.evolution.conditions import RunSettings
from bhns_scatter.evolution.outcomes import Outcome
from bhns_scatter.sampling.phase_space import PhaseSpaceSampler
from bhns_scatter.workload.manifest import generate_workload, read_sampling_metadata, write_workload
from bhns_scatter.workload.run import result_path


def make_workload(tmp_path, mode):
    cases = generate_workload(4, PhaseSpaceSampler(), base_seed=3)
    if mode == "weighted":
        cases = [
            replace(c, sampling_mode=mode, n_attempts=1 if i % 2 == 0 else 3,
                    proposal_pdf=0.5, population_pdf=0.2 * (i + 1))
            for i, c in enumerate(cases)
        ]
    write_workload(tmp_path / "w", iter(cases), RunSettings())
    return cases


def write_result(tmp_path, case, outcome):
    path = result_path(tmp_path / "r", case.case_id)
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps({
        **case.to_dict(), "outcome": outcome.value,
        "sampling": read_sampling_metadata(tmp_path / "w"),
        "run_settings": RunSettings().to_dict(),
    }))


@pytest.mark.parametrize("mode", ["popsyn", "weighted"])
def test_partial_results_bound_unresolved_contribution(tmp_path, mode):
    cases = make_workload(tmp_path, mode)
    write_result(tmp_path, cases[0], Outcome.BHNS_DISRUPTION)
    write_result(tmp_path, cases[1], Outcome.WALL_TIME)
    write_result(tmp_path, cases[2], Outcome.BHNS_DISRUPTION)
    summary = summarize_workload(tmp_path / "w", tmp_path / "r")
    assert summary.n_success == 2 and summary.n_unresolved == 2
    assert summary.efficiency is None and summary.yield_per_parent is None
    assert summary.efficiency_upper == pytest.approx(1.0)
    if mode == "weighted":
        assert summary.efficiency_lower == pytest.approx(0.4)
        assert summary.draw_probability == pytest.approx(0.5)
        assert summary.yield_lower == pytest.approx(0.2)
        assert summary.yield_upper == pytest.approx(0.5)
    else:
        assert summary.efficiency_lower == 0.5
        assert summary.draw_probability is None and summary.yield_lower is None


def test_completed_weighted_sample_has_absolute_yield_not_just_success_fraction(tmp_path):
    cases = make_workload(tmp_path, "weighted")
    for i, case in enumerate(cases):
        write_result(tmp_path, case, Outcome.BHNS_DISRUPTION if i % 2 == 0 else Outcome.DISRUPTED)
    summary = summarize_workload(tmp_path / "w", tmp_path / "r")
    assert summary.n_unresolved == 0
    assert summary.efficiency == pytest.approx(0.4)
    assert summary.draw_probability == pytest.approx(0.5)
    assert summary.yield_per_parent == pytest.approx(0.2)
    assert summary.yield_standard_error > 0.0
    assert summary.effective_sample_size == pytest.approx(16.0 / 4.8)


def test_mismatched_results_are_not_silently_counted(tmp_path):
    cases = make_workload(tmp_path, "popsyn")
    write_result(tmp_path, replace(cases[0], random_seed=99), Outcome.BHNS_DISRUPTION)
    with pytest.raises(ValueError, match="does not match"):
        summarize_workload(tmp_path / "w", tmp_path / "r")


def test_unresolved_merger_contributes_to_bounds_not_success(tmp_path):
    cases = make_workload(tmp_path, "popsyn")
    for i, case in enumerate(cases):
        write_result(tmp_path, case, Outcome.MERGER_UNRESOLVED if i == 0 else Outcome.DISRUPTED)
    summary = summarize_workload(tmp_path / "w", tmp_path / "r")
    assert summary.n_unresolved == 1
    assert summary.efficiency_lower == 0.0
    assert summary.efficiency_upper == 0.25
    with pytest.raises(ValueError):
        summarize_workload(tmp_path / "w", tmp_path / "r", successes=[Outcome.MERGER_UNRESOLVED])


def test_zero_success_does_not_claim_zero_statistical_error(tmp_path, capsys):
    cases = make_workload(tmp_path, "weighted")
    for case in cases:
        write_result(tmp_path, case, Outcome.DISRUPTED)
    main(["--workload", str(tmp_path / "w"), "--results", str(tmp_path / "r")])
    data = json.loads(capsys.readouterr().out)
    assert data["yield_per_parent"] == 0.0
    assert data["yield_standard_error"] is None
