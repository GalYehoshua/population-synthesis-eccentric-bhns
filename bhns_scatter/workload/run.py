"""Run one case of a workload (one process per case, e.g. a SLURM array task).

    python -m bhns_scatter.workload.run --workload ../experiments/workloads/w1 --out ../experiments/results/w1 [--case-id N]
"""

from __future__ import annotations

import argparse
import fcntl
import json
import os
from pathlib import Path
from typing import Callable, Optional, Sequence

from bhns_scatter.evolution.runner import run_case
from bhns_scatter.evolution.conditions import RunSettings
from bhns_scatter.workload.manifest import Case, read_sampling_metadata, read_workload_case


def result_path(out_dir, case_id: int) -> Path:
    return Path(out_dir) / f"case_{case_id:06d}.json"


def _mse_backend(ic, mse_settings, random_seed):
    from bhns_scatter.mse_interface.backend import MSEBackend

    return MSEBackend(ic, mse_settings, random_seed)


def read_case_result(path: Path, case: Case, sampling: dict, settings: RunSettings) -> dict:
    data = json.loads(path.read_text())
    case.validate_result(data)
    if data["sampling"] != sampling:
        raise ValueError(f"Existing result {path} belongs to a different sampling configuration")
    if data["run_settings"] != settings.to_dict():
        raise ValueError(f"Existing result {path} belongs to different evolution settings")
    return data


def run_workload_case(workload_dir, case_id: int, out_dir, backend_factory: Callable = _mse_backend) -> Path:
    output = Path(out_dir)
    output.mkdir(parents=True, exist_ok=True)
    path = result_path(output, case_id)
    with (output / f"case_{case_id:06d}.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        case, settings = read_workload_case(workload_dir, case_id)
        sampling = read_sampling_metadata(workload_dir)
        if settings.mse.runtime is not None:
            settings.mse.runtime.verify()
        if path.exists():
            read_case_result(path, case, sampling, settings)
            return path
        backend = backend_factory(case.initial_conditions, settings.mse, case.random_seed)
        try:
            result = run_case(backend, case.initial_conditions, settings)
        finally:
            close = getattr(backend, "close", None)
            if close:
                close()
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps({
            **case.to_dict(), **result.to_dict(), "sampling": sampling,
            "run_settings": settings.to_dict(),
        }, allow_nan=False))
        tmp.replace(path)
        return path


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--workload", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--case-id", type=int, default=None, help="defaults to $SLURM_ARRAY_TASK_ID")
    args = parser.parse_args(argv)
    case_id = args.case_id if args.case_id is not None else int(os.environ["SLURM_ARRAY_TASK_ID"])
    run_workload_case(args.workload, case_id, args.out)


if __name__ == "__main__":
    main()
