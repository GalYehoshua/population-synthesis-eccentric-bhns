"""Benchmark one workload case in checkpoint-loop or direct-MSE mode."""

from __future__ import annotations

import argparse
import json
import time
from collections import Counter
from dataclasses import asdict, replace
from pathlib import Path
from typing import Sequence

from bhns_scatter.evolution.runner import run_case
from bhns_scatter.mse_interface.backend import MSEBackend
from bhns_scatter.workload.manifest import read_workload_case


def benchmark_case(workload: Path, case_id: int, mode: str) -> dict:
    case, settings = read_workload_case(workload, case_id)
    if settings.mse.runtime is not None:
        settings.mse.runtime.verify()
    backend = MSEBackend(case.initial_conditions, settings.mse, case.random_seed)
    started = time.perf_counter()
    try:
        if mode == "loop":
            result = run_case(backend, case.initial_conditions, settings)
            snap = backend.snapshot()
            outcome = result.outcome.value
            details = result.details
            events = result.events
            history_count = len(result.history)
            stop_time = result.time
        else:
            snap = backend.evolve(settings.mse.end_time)
            events = backend.new_log_entries()
            outcome = "direct_final_state"
            details = {}
            history_count = 1
            stop_time = snap.time
        elapsed = time.perf_counter() - started
        flags = Counter(str(event.get("event_flag")) for event in events)
        return {
            "case_id": case.case_id,
            "mode": mode,
            "elapsed_s": elapsed,
            "stop_time_yr": stop_time,
            "outcome": outcome,
            "details": details,
            "error_code": snap.error_code,
            "integration_flag": snap.integration_flag,
            "body_types": [body.stellar_type for body in snap.bodies],
            "orbit_count": len(snap.orbits),
            "event_count": len(events),
            "event_flags": dict(sorted(flags.items(), key=lambda item: int(item[0]))),
            "history_count": history_count,
            "bh_spin_assigned": mode == "loop"
            and any(event.get("event") == "bh_spin_assigned" for event in events),
            "settings": asdict(replace(settings.mse, runtime=None)),
        }
    finally:
        backend.close()


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workload", type=Path, required=True)
    parser.add_argument("--case-id", type=int, required=True)
    parser.add_argument("--mode", choices=("loop", "direct"), required=True)
    args = parser.parse_args(argv)
    print(json.dumps(benchmark_case(args.workload, args.case_id, args.mode), allow_nan=False))


if __name__ == "__main__":
    main()
