"""Validated initial-condition/result joins for multiple, possibly unfinished runs."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

from bhns_scatter.evolution.outcomes import Outcome, UNRESOLVED_OUTCOMES
from bhns_scatter.workload.batch import STATUS
from bhns_scatter.workload.manifest import (
    iter_cases, read_run_settings, read_sampling_metadata,
)
from bhns_scatter.workload.run import read_case_result, result_path


@dataclass(frozen=True)
class RunSource:
    label: str
    workload: Path
    results: Path


def collect_samples(runs: Sequence[RunSource]) -> list[dict]:
    """Keep every requested case; technical failures/missing data are not non-events."""
    labels, sources = set(), set()
    rows = []
    for run in runs:
        workload, results = Path(run.workload).resolve(), Path(run.results).resolve()
        if run.label in labels or (workload, results) in sources:
            raise ValueError("Run labels and workload/result pairs must be unique")
        labels.add(run.label)
        sources.add((workload, results))
        info, settings = read_sampling_metadata(workload), read_run_settings(workload)
        progress = {}
        if (results / STATUS).is_file():
            state = json.loads((results / STATUS).read_text())
            if (state["workload"] != str(workload) or state["sampling"] != info
                    or state["run_settings"] != settings.to_dict()):
                raise ValueError(f"Batch progress does not match run {run.label}")
            progress = state["cases"]
        count, attempts = 0, 0
        for case in iter_cases(workload):
            if case.case_id != count or case.sampling_mode != info["mode"]:
                raise ValueError(f"Manifest ordering/mode mismatch in {run.label}")
            count += 1
            attempts += case.n_attempts
            path = result_path(results, case.case_id)
            data = read_case_result(path, case, info, settings) if path.is_file() else None
            outcome = Outcome(data["outcome"]) if data is not None else None
            event_e = None
            event_kind = None
            if outcome in (Outcome.BHNS_ECCENTRIC, Outcome.BHNS_DISRUPTION, Outcome.BHNS_PLUNGE):
                event_e = float(data["details"]["eccentricity"])
                if not math.isfinite(event_e) or event_e < 0:
                    raise ValueError(f"Invalid event eccentricity: {path}")
                event_kind = "checkpoint" if outcome is Outcome.BHNS_ECCENTRIC else "merger"
            elif outcome is Outcome.MERGER_UNRESOLVED and "eccentricity" in data["details"]:
                event_e = float(data["details"]["eccentricity"])
                if not math.isfinite(event_e) or event_e < 0:
                    raise ValueError(f"Invalid event eccentricity: {path}")
                event_kind = "merger"
            t = case.initial_conditions
            m1, m2, m3 = t.masses
            a, b = t.semimajor_axes
            rows.append({
                "run": run.label, "case_id": case.case_id,
                "outcome": outcome.value if outcome is not None else progress.get(str(case.case_id), {}).get("status", "missing"),
                "has_result": data is not None,
                "resolved": outcome is not None and outcome not in UNRESOLVED_OUTCOMES,
                "initial_period_inner_days": 365.25 * math.sqrt(a**3 / (m1 + m2)),
                "initial_period_outer_days": 365.25 * math.sqrt(b**3 / (m1 + m2 + m3)),
                "initial_eccentricity_inner": t.eccentricities[0],
                "initial_eccentricity_outer": t.eccentricities[1],
                "m1": m1, "m2": m2, "m3": m3, "q_inner": t.q_in, "q_out": t.q_out,
                "mutual_inclination": t.mutual_inclination, "metallicity": t.metallicities[0],
                "event_eccentricity": event_e, "event_kind": event_kind,
                "stop_time_yr": data["time"] if data is not None else None,
                "eccentricity_threshold": settings.bhns_eccentricity_threshold,
                "mse_variant": settings.mse.runtime.variant if settings.mse.runtime is not None else "installed",
                "sampling_mode": case.sampling_mode, "n_attempts": case.n_attempts,
            })
        if count != info["n_cases"] or attempts != info["n_attempts"]:
            raise ValueError(f"Manifest counts do not match metadata in {run.label}")
    return rows
