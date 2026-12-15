"""Bounded local parallel campaign runner for Linux/Slurm-style case workers."""

from __future__ import annotations

import argparse
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
import fcntl
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Sequence

from bhns_scatter.workload.batch import STATUS, _now, _write_status
from bhns_scatter.workload.manifest import (
    read_run_settings,
    read_sampling_metadata,
    read_workload_case,
)
from bhns_scatter.workload.run import read_case_result, result_path

RETRY_CANDIDATES = "retry_candidates.json"
RETRYABLE_STATUSES = {"process_timeout", "worker_failed"}


def _run_worker(workload: Path, output: Path, case_id: int, timeout: float) -> tuple[int, dict]:
    case, settings = read_workload_case(workload, case_id)
    sampling = read_sampling_metadata(workload)
    target = result_path(output, case_id)
    logs = output / "logs"
    logs.mkdir(exist_ok=True)
    log_path = logs / f"case_{case_id:06d}.log"
    command = [
        sys.executable, "-u", "-m", "bhns_scatter.workload.run",
        "--workload", str(workload), "--out", str(output), "--case-id", str(case_id),
    ]
    started = time.monotonic()
    with log_path.open("a") as log:
        log.write(f"\nWorker launch {_now()}; hard limit {timeout:g} s\n")
        log.flush()
        try:
            process = subprocess.run(
                command,
                cwd=Path(__file__).resolve().parents[3],
                stdout=log,
                stderr=subprocess.STDOUT,
                timeout=timeout,
                check=False,
            )
        except subprocess.TimeoutExpired:
            status = {"status": "process_timeout", "returncode": None}
            log.write(f"\nWorker exceeded the {timeout:g} s hard limit and was killed.\n")
        else:
            status = {"status": "worker_failed", "returncode": process.returncode}
            if process.returncode == 0:
                if not target.is_file():
                    status.update(error=f"worker exited successfully without {target}")
                else:
                    data = read_case_result(target, case, sampling, settings)
                    status.update(status="completed", outcome=data["outcome"])
    status.update(
        elapsed_s=time.monotonic() - started,
        finished_at=_now(),
        log=str(log_path),
    )
    return case_id, status


def _load_state(path: Path, identity: dict, workers: int) -> dict:
    if path.exists():
        state = json.loads(path.read_text())
        if any(state.get(key) != value for key, value in identity.items()):
            raise ValueError("Parallel progress belongs to a different workload/settings")
    else:
        state = {**identity, "started_at": _now(), "cases": {}}
    state.update(pid=os.getpid(), runner="parallel", workers=workers, status="running")
    return state


def _completed_status(workload: Path, output: Path, case_id: int) -> dict | None:
    target = result_path(output, case_id)
    if not target.is_file():
        return None
    case, settings = read_workload_case(workload, case_id)
    data = read_case_result(target, case, read_sampling_metadata(workload), settings)
    return {"status": "completed", "outcome": data["outcome"], "resumed": True}


def run_parallel(
    workload_dir: str | Path,
    out_dir: str | Path,
    workers: int = 10,
) -> dict:
    if not isinstance(workers, int) or isinstance(workers, bool) or workers < 1:
        raise ValueError("workers must be a positive integer")
    workload, output = Path(workload_dir).resolve(), Path(out_dir).resolve()
    sampling, settings = read_sampling_metadata(workload), read_run_settings(workload)
    timeout = settings.mse.wall_time_max_s
    if not math.isfinite(timeout) or timeout <= 0:
        raise ValueError("A campaign needs a finite positive per-case wall_time_max_s")
    if settings.mse.runtime is not None:
        settings.mse.runtime.verify()
    output.mkdir(parents=True, exist_ok=True)
    (output / "logs").mkdir(exist_ok=True)
    status_path = output / STATUS
    identity = {
        "workload": str(workload),
        "sampling": sampling,
        "run_settings": settings.to_dict(),
    }
    with (output / "batch.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        state = _load_state(status_path, identity, workers)
        _write_status(status_path, state)
        pending = []
        for case_id in range(sampling["n_cases"]):
            completed = _completed_status(workload, output, case_id)
            if completed is not None:
                state["cases"][str(case_id)] = completed
                continue
            previous = state["cases"].get(str(case_id), {})
            if previous.get("status") in RETRYABLE_STATUSES:
                continue
            pending.append(case_id)
        _write_status(status_path, state)

        completed_count = sampling["n_cases"] - len(pending)
        with ThreadPoolExecutor(max_workers=workers) as executor:
            futures = {}
            next_index = 0

            def submit_next() -> None:
                nonlocal next_index
                if next_index >= len(pending):
                    return
                case_id = pending[next_index]
                next_index += 1
                record = state["cases"].get(str(case_id), {})
                attempts = list(record.get("attempts", []))
                attempt = len(attempts) + 1
                state["cases"][str(case_id)] = {
                    "status": "running",
                    "started_at": _now(),
                    "attempt": attempt,
                    "attempts": attempts,
                }
                _write_status(status_path, state)
                futures[executor.submit(_run_worker, workload, output, case_id, timeout)] = case_id

            for _ in range(min(workers, len(pending))):
                submit_next()
            while futures:
                done, _ = wait(futures, return_when=FIRST_COMPLETED)
                for future in done:
                    case_id = futures.pop(future)
                    record = state["cases"][str(case_id)]
                    finished_case_id, status = future.result()
                    if finished_case_id != case_id:
                        raise RuntimeError("Parallel worker returned the wrong case ID")
                    attempts = list(record.get("attempts", []))
                    attempts.append(status)
                    state["cases"][str(case_id)] = {
                        **status,
                        "attempts": attempts,
                        "attempt_count": len(attempts),
                    }
                    _write_status(status_path, state)
                    completed_count += 1
                    print(
                        f"{completed_count}/{sampling['n_cases']} case {case_id}: {status}",
                        flush=True,
                    )
                    submit_next()

        retry_ids = sorted(
            int(case_id) for case_id, record in state["cases"].items()
            if record.get("status") in RETRYABLE_STATUSES
        )
        state.update(
            status="all_attempted",
            retry_case_ids=retry_ids,
            finished_at=_now(),
        )
        _write_status(status_path, state)
        retry_path = output / RETRY_CANDIDATES
        retry_path.write_text(json.dumps({
            "source_workload": str(workload),
            "status_file": str(status_path),
            "retry_case_ids": retry_ids,
            "retryable_statuses": sorted(RETRYABLE_STATUSES),
        }, indent=2) + "\n")

    return {
        "n_cases": sampling["n_cases"],
        "completed": sum(
            record.get("status") == "completed" for record in state["cases"].values()
        ),
        "retry_candidates": len(retry_ids),
        "retry_candidate_ids": retry_ids,
        "retry_file": str(retry_path),
    }


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workload", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--workers", type=int, default=10)
    args = parser.parse_args(argv)
    print(json.dumps(run_parallel(args.workload, args.out, args.workers), indent=2))


if __name__ == "__main__":
    main()
