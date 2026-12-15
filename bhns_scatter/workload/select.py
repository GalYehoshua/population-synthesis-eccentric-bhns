"""Build a deterministic replay candidate list from a campaign result tree."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Iterable, Sequence

from bhns_scatter.evolution.outcomes import Outcome
from bhns_scatter.workload.manifest import (
    read_run_settings, read_sampling_metadata, read_workload_case,
)
from bhns_scatter.workload.run import iter_result_paths, read_case_result

DEFAULT_CANDIDATE_OUTCOMES = (
    Outcome.BHNS_ECCENTRIC,
    Outcome.BHNS_DISRUPTION,
    Outcome.BHNS_PLUNGE,
    Outcome.MERGER_UNRESOLVED,
)


def select_candidates(
    workload_dir: str | Path, results_dir: str | Path, output_dir: str | Path, *,
    outcomes: Iterable[Outcome] = DEFAULT_CANDIDATE_OUTCOMES,
    min_eccentricity: float | None = None,
) -> dict:
    workload, results, output = (
        Path(workload_dir).resolve(), Path(results_dir).resolve(), Path(output_dir).resolve(),
    )
    allowed = {Outcome(outcome) for outcome in outcomes}
    if not allowed:
        raise ValueError("Select at least one candidate outcome")
    if min_eccentricity is not None and min_eccentricity < 0:
        raise ValueError("Minimum eccentricity must be nonnegative")
    sampling = read_sampling_metadata(workload)
    settings = read_run_settings(workload)
    candidates = []
    scanned = 0
    for path in iter_result_paths(results):
        try:
            case_id = int(path.stem.removeprefix("case_"))
        except ValueError as exc:
            raise ValueError(f"Invalid case result filename: {path}") from exc
        case, case_settings = read_workload_case(workload, case_id)
        if case_settings != settings:
            raise ValueError(f"Workload settings changed while selecting {path}")
        data = read_case_result(path, case, sampling, settings)
        scanned += 1
        outcome = Outcome(data["outcome"])
        if outcome not in allowed:
            continue
        eccentricity = data.get("details", {}).get("eccentricity")
        if eccentricity is not None:
            eccentricity = float(eccentricity)
        if min_eccentricity is not None and (
            eccentricity is None or eccentricity < min_eccentricity
        ):
            continue
        candidates.append({
            "case_id": case_id,
            "random_seed": case.random_seed,
            "metallicity": case.initial_conditions.metallicities[0],
            "outcome": outcome.value,
            "eccentricity": eccentricity,
            "time_yr": data["time"],
            "result": str(path),
        })
    candidates.sort(key=lambda row: row["case_id"])
    summary = {
        "schema_version": 1, "workload": str(workload), "results": str(results),
        "outcomes": sorted(item.value for item in allowed),
        "min_eccentricity": min_eccentricity,
        "n_results_scanned": scanned, "n_candidates": len(candidates),
        "candidates": candidates,
    }
    output.mkdir(parents=True, exist_ok=True)
    (output / "candidate_index.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n",
    )
    (output / "replay_case_ids.txt").write_text(
        "".join(f"{row['case_id']}\n" for row in candidates),
    )
    return summary


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workload", required=True)
    parser.add_argument("--results", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument(
        "--outcome", action="append", choices=[item.value for item in Outcome],
        help="may be repeated; defaults to eccentric BH-NS and merger outcomes",
    )
    parser.add_argument("--min-eccentricity", type=float)
    args = parser.parse_args(argv)
    outcomes = (
        [Outcome(value) for value in args.outcome]
        if args.outcome else DEFAULT_CANDIDATE_OUTCOMES
    )
    summary = select_candidates(
        args.workload, args.results, args.out, outcomes=outcomes,
        min_eccentricity=args.min_eccentricity,
    )
    print(json.dumps({
        key: value for key, value in summary.items() if key != "candidates"
    }, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
