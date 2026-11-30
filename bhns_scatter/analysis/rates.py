"""Summarize a workload without silently treating missing/failed runs as failures.

python -m bhns_scatter.analysis.rates --workload ../experiments/workloads/w1 --results ../experiments/results/w1
Yields are per parent system, not volumetric rates; no SFR conversion is assumed.
"""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable

from bhns_scatter.evolution.outcomes import Outcome, UNRESOLVED_OUTCOMES
from bhns_scatter.sampling.population import ImportanceMoments
from bhns_scatter.workload.manifest import iter_cases, read_run_settings, read_sampling_metadata
from bhns_scatter.workload.run import result_path


@dataclass(frozen=True)
class YieldEstimate:
    mode: str
    n_cases: int
    n_success: int
    n_unresolved: int
    efficiency: float | None
    efficiency_lower: float | None
    efficiency_upper: float | None
    draw_probability: float | None
    draw_standard_error: float | None
    yield_per_parent: float | None
    yield_lower: float | None
    yield_upper: float | None
    yield_standard_error: float | None
    effective_sample_size: float

    def to_dict(self) -> dict:
        return asdict(self)


def summarize_workload(
    workload_dir, results_dir, *,
    successes: Iterable[Outcome] = (Outcome.BHNS_DISRUPTION,),
) -> YieldEstimate:
    """Bounds bracket unresolved outcomes, NOT statistical confidence limits.

    PopSyn efficiency is conditional on its configured sampler/filters. It
    never requires a population density or claims an absolute parent yield.
    """
    info = read_sampling_metadata(workload_dir)
    settings = read_run_settings(workload_dir).to_dict()
    if info["n_cases"] == 0:
        raise ValueError("Cannot analyze an empty workload")
    success_set = {Outcome(outcome) for outcome in successes}
    if not success_set or success_set & UNRESOLVED_OUTCOMES:
        raise ValueError("Success outcomes must be nonempty and exclude unresolved outcomes")
    draw = ImportanceMoments()
    channel = ImportanceMoments()
    unresolved_weight = 0.0
    weight_squared = 0.0
    n_success = 0
    n_unresolved = 0
    for i, case in enumerate(iter_cases(workload_dir)):
        if case.case_id != i or case.sampling_mode != info["mode"]:
            raise ValueError("Manifest ordering or sampling mode is inconsistent")
        if info["mode"] == "weighted":
            q0, target = case.proposal_pdf, case.population_pdf
            if q0 is None or target is None or not math.isfinite(q0) or q0 <= 0.0:
                raise ValueError("Weighted cases require valid proposal and population densities")
            ratio = target / q0
        else:
            ratio = 1.0
        path = result_path(results_dir, case.case_id)
        outcome = None
        if path.exists():
            data = json.loads(path.read_text())
            case.validate_result(data)
            if data["sampling"] != info:
                raise ValueError(f"Result {path} belongs to a different sampling configuration")
            if data["run_settings"] != settings:
                raise ValueError(f"Result {path} belongs to different evolution settings")
            outcome = Outcome(data["outcome"])
        unresolved = outcome is None or outcome in UNRESOLVED_OUTCOMES
        success = outcome in success_set
        n_success += int(success)
        n_unresolved += int(unresolved)
        draw.add(ratio, case.n_attempts)
        channel.add(ratio if success else 0.0, case.n_attempts)
        unresolved_weight += ratio if unresolved else 0.0
        weight_squared += ratio**2
    if draw.n != info["n_cases"] or draw.attempts != info["n_attempts"]:
        raise ValueError("Manifest counts do not match sampling metadata")
    total_weight = draw.mean * draw.n
    success_weight = channel.mean * channel.n
    low = success_weight / total_weight if total_weight else None
    high = (success_weight + unresolved_weight) / total_weight if total_weight else None
    weighted = info["mode"] == "weighted"
    y_upper = draw.acceptance * (success_weight + unresolved_weight) / draw.n
    return YieldEstimate(
        mode=info["mode"], n_cases=draw.n, n_success=n_success, n_unresolved=n_unresolved,
        efficiency=low if n_unresolved == 0 else None,
        efficiency_lower=low, efficiency_upper=high,
        draw_probability=draw.value if weighted else None,
        draw_standard_error=draw.standard_error if weighted else None,
        yield_per_parent=channel.value if weighted and n_unresolved == 0 else None,
        yield_lower=channel.value if weighted else None,
        yield_upper=y_upper if weighted else None,
        yield_standard_error=channel.standard_error if weighted and n_unresolved == 0 else None,
        effective_sample_size=total_weight**2 / weight_squared if weight_squared else 0.0,
    )


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workload", type=Path, required=True)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--success", nargs="+", choices=[o.value for o in Outcome],
                        default=[Outcome.BHNS_DISRUPTION.value])
    args = parser.parse_args(argv)
    result = summarize_workload(args.workload, args.results, successes=map(Outcome, args.success))
    print(json.dumps(result.to_dict(), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
