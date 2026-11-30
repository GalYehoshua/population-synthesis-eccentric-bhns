"""Serial fresh-process execution with persistent progress and per-case hard limits.

python -m bhns_scatter.workload.batch --workload DIR --out DIR
"""

from __future__ import annotations

import argparse
import fcntl
import json
import math
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Sequence

from bhns_scatter.analysis.rates import summarize_workload
from bhns_scatter.workload.manifest import (
    read_run_settings, read_sampling_metadata, read_workload_case,
)
from bhns_scatter.workload.run import read_case_result, result_path

STATUS = "batch_status.json"


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _write_status(path: Path, state: dict) -> None:
    state["updated_at"] = _now()
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(state, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def run_batch(workload_dir: str | Path, out_dir: str | Path) -> dict:
    workload, output = Path(workload_dir).resolve(), Path(out_dir).resolve()
    sampling, settings = read_sampling_metadata(workload), read_run_settings(workload)
    timeout = settings.mse.wall_time_max_s
    if not math.isfinite(timeout) or timeout <= 0:
        raise ValueError("A batch needs a finite positive per-case wall_time_max_s")
    if settings.mse.runtime is not None:
        settings.mse.runtime.verify()
    output.mkdir(parents=True, exist_ok=True)
    logs = output / "logs"
    logs.mkdir(exist_ok=True)
    path = output / STATUS
    identity = {"workload": str(workload), "sampling": sampling, "run_settings": settings.to_dict()}
    with (output / "batch.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if path.exists():
            state = json.loads(path.read_text())
            if any(state[key] != value for key, value in identity.items()):
                raise ValueError("Batch progress belongs to a different workload/settings")
        else:
            state = {**identity, "started_at": _now(), "cases": {}}
        state.update(pid=os.getpid(), status="running")
        _write_status(path, state)
        for case_id in range(sampling["n_cases"]):
            case, _ = read_workload_case(workload, case_id)
            target = result_path(output, case_id)
            started = time.monotonic()
            state["cases"][str(case_id)] = {"status": "running", "started_at": _now()}
            _write_status(path, state)
            command = [
                sys.executable, "-u", "-m", "bhns_scatter.workload.run",
                "--workload", str(workload), "--out", str(output), "--case-id", str(case_id),
            ]
            log_path = logs / f"case_{case_id:06d}.log"
            with log_path.open("a") as log:
                log.write(f"\nWorker launch {_now()}; hard limit {timeout:g} s\n")
                log.flush()
                try:
                    process = subprocess.run(
                        command, cwd=Path(__file__).resolve().parents[3],
                        stdout=log, stderr=subprocess.STDOUT, timeout=timeout, check=False,
                    )
                except subprocess.TimeoutExpired:
                    status = {"status": "process_timeout", "returncode": None}
                    log.write(f"\nWorker exceeded the {timeout:g} s hard limit and was killed.\n")
                else:
                    status = {"status": "worker_failed", "returncode": process.returncode}
                    if process.returncode == 0:
                        if not target.is_file():
                            raise FileNotFoundError(f"Worker exited successfully without {target}")
                        data = read_case_result(target, case, sampling, settings)
                        status.update(status="completed", outcome=data["outcome"])
            status.update(elapsed_s=time.monotonic() - started, log=str(log_path))
            state["cases"][str(case_id)] = status
            _write_status(path, state)
            print(f"{case_id + 1}/{sampling['n_cases']}: {status}", flush=True)
        state["status"] = "all_attempted"
        _write_status(path, state)
    summary = summarize_workload(workload, output)
    return {
        "n_cases": sampling["n_cases"],
        "worker_failures": sum(item["status"] != "completed" for item in state["cases"].values()),
        "n_unresolved": summary.n_unresolved,
    }


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workload", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args(argv)
    summary = run_batch(args.workload, args.out)
    print(json.dumps(summary, indent=2), flush=True)
    if summary["n_unresolved"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
