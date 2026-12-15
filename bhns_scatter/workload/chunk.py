"""Run one Nyx campaign partition with bounded, fresh per-case subprocesses."""

from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
import sys
import threading
import time
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from datetime import datetime, timezone
from pathlib import Path
from typing import Sequence

from bhns_scatter.evolution.outcomes import UNRESOLVED_OUTCOMES, Outcome
from bhns_scatter.workload.manifest import read_run_settings, read_sampling_metadata
from bhns_scatter.workload.run import (
    DEFAULT_SHARD_SIZE, initialize_result_layout, result_path,
)

STATUS_DIRECTORY = "chunks"
ATTEMPTS_DIRECTORY = "attempts"
LOG_DIRECTORY = "logs"

_stop_requested = threading.Event()
_processes: set[subprocess.Popen] = set()
_process_lock = threading.Lock()


def partition_range(n_cases: int, task_id: int, tasks: int) -> tuple[int, int]:
    if n_cases < 0 or not isinstance(n_cases, int) or isinstance(n_cases, bool):
        raise ValueError("n_cases must be a nonnegative integer")
    if tasks < 1 or task_id < 0 or task_id >= tasks:
        raise ValueError("task_id must be in [0, tasks)")
    width, remainder = divmod(n_cases, tasks)
    start = task_id * width + min(task_id, remainder)
    return start, start + width + int(task_id < remainder)


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _atomic_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def _terminate_processes() -> None:
    with _process_lock:
        processes = list(_processes)
    for process in processes:
        if process.poll() is None:
            try:
                os.killpg(process.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass


def _handle_shutdown(signum, _frame) -> None:
    _stop_requested.set()
    _terminate_processes()


def _run_one(
    workload: Path, output: Path, case_id: int, python: str, timeout: float,
) -> dict:
    command = [
        python, "-u", "-m", "bhns_scatter.workload.run",
        "--workload", str(workload), "--out", str(output), "--case-id", str(case_id),
    ]
    environment = os.environ.copy()
    environment.update({
        "OPENBLAS_NUM_THREADS": "1",
        "OMP_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
        "NUMBA_NUM_THREADS": "1",
    })
    started = time.monotonic()
    process = subprocess.Popen(
        command,
        cwd=Path(__file__).resolve().parents[3],
        env=environment,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        start_new_session=True,
    )
    with _process_lock:
        _processes.add(process)
    try:
        try:
            output_text, _ = process.communicate(timeout=timeout)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            output_text, _ = process.communicate()
            return {
                "case_id": case_id, "status": "process_timeout",
                "returncode": None, "elapsed_s": time.monotonic() - started,
                "output": output_text,
            }
    finally:
        with _process_lock:
            _processes.discard(process)
    if process.returncode != 0:
        return {
            "case_id": case_id, "status": "worker_failed",
            "returncode": process.returncode, "elapsed_s": time.monotonic() - started,
            "output": output_text,
        }
    path = result_path(output, case_id)
    if not path.is_file():
        return {
            "case_id": case_id, "status": "worker_failed",
            "returncode": process.returncode, "elapsed_s": time.monotonic() - started,
            "output": output_text + f"\nWorker exited successfully without {path}\n",
        }
    data = json.loads(path.read_text())
    outcome = Outcome(data["outcome"])
    return {
        "case_id": case_id, "status": "completed", "returncode": 0,
        "elapsed_s": time.monotonic() - started, "outcome": outcome.value,
        "resolved": outcome not in UNRESOLVED_OUTCOMES, "result": str(path),
    }


def _record_attempt(output: Path, task_id: int, attempt: dict) -> None:
    record = {key: value for key, value in attempt.items() if key != "output"}
    record["recorded_at"] = _now()
    path = output / ATTEMPTS_DIRECTORY / f"chunk_{task_id:03d}.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as stream:
        stream.write(json.dumps(record, allow_nan=False) + "\n")
    diagnostic = attempt.get("output")
    if attempt["status"] == "completed":
        return
    log_dir = output / LOG_DIRECTORY / f"chunk_{task_id:03d}"
    log_dir.mkdir(parents=True, exist_ok=True)
    with (log_dir / f"case_{attempt['case_id']:06d}.log").open("a") as stream:
        stream.write(f"\nAttempt {record['recorded_at']}\n{diagnostic or ''}")


def run_partition(
    workload_dir: str | Path, out_dir: str | Path, *,
    task_id: int, tasks: int, workers: int, python: str = sys.executable,
    shard_size: int = DEFAULT_SHARD_SIZE, deadline_epoch: float | None = None,
) -> dict:
    _stop_requested.clear()
    workload, output = Path(workload_dir).resolve(), Path(out_dir).resolve()
    sampling = read_sampling_metadata(workload)
    settings = read_run_settings(workload)
    timeout = settings.mse.wall_time_max_s
    if timeout <= 0:
        raise ValueError("Campaign needs a positive per-case wall_time_max_s")
    if workers < 1:
        raise ValueError("workers must be positive")
    start, end = partition_range(sampling["n_cases"], task_id, tasks)
    initialize_result_layout(output, shard_size)
    output_status = output / STATUS_DIRECTORY / f"chunk_{task_id:03d}.json"
    state = {
        "workload": str(workload), "sampling": sampling,
        "run_settings": settings.to_dict(), "task_id": task_id, "tasks": tasks,
        "case_start": start, "case_end": end, "workers": workers,
        "per_case_timeout_s": timeout, "status": "running", "started_at": _now(),
        "attempted": 0, "completed": 0, "technical_failures": 0, "unresolved": 0,
        "next_case": start, "shutdown_requested": False,
    }
    _atomic_json(output_status, state)
    pending: dict[Future, int] = {}
    next_case = start
    with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="bhns-case") as executor:
        while pending or next_case < end:
            while len(pending) < workers and next_case < end and not _stop_requested.is_set():
                if deadline_epoch is not None and time.time() + timeout + 5 >= deadline_epoch:
                    _stop_requested.set()
                    break
                future = executor.submit(
                    _run_one, workload, output, next_case, python, timeout,
                )
                pending[future] = next_case
                next_case += 1
            if not pending:
                break
            done, _ = wait(pending, return_when=FIRST_COMPLETED)
            for future in done:
                case_id = pending.pop(future)
                try:
                    attempt = future.result()
                except Exception as exc:
                    attempt = {
                        "case_id": case_id, "status": "coordinator_error",
                        "returncode": None, "elapsed_s": 0, "output": repr(exc),
                    }
                _record_attempt(output, task_id, attempt)
                state["attempted"] += 1
                state["next_case"] = next_case
                if attempt["status"] == "completed":
                    state["completed"] += 1
                    state["unresolved"] += int(not attempt["resolved"])
                else:
                    state["technical_failures"] += 1
                if state["attempted"] % 100 == 0:
                    _atomic_json(output_status, state)
    state["next_case"] = next_case
    state["shutdown_requested"] = _stop_requested.is_set()
    state["remaining"] = end - next_case + len(pending)
    state["status"] = "paused" if state["shutdown_requested"] else "all_attempted"
    state["finished_at"] = _now()
    _atomic_json(output_status, state)
    return state


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workload", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--task-id", type=int, default=int(
        os.environ.get("SLURM_ARRAY_TASK_ID", "0"),
    ))
    parser.add_argument("--tasks", type=int, default=7)
    parser.add_argument("--workers", type=int, default=96)
    parser.add_argument("--shard-size", type=int, default=DEFAULT_SHARD_SIZE)
    parser.add_argument("--python", default=sys.executable)
    parser.add_argument(
        "--deadline-epoch", type=float,
        default=float(os.environ["BHNS_JOB_DEADLINE_EPOCH"])
        if "BHNS_JOB_DEADLINE_EPOCH" in os.environ else None,
    )
    args = parser.parse_args(argv)
    signal.signal(signal.SIGTERM, _handle_shutdown)
    signal.signal(signal.SIGINT, _handle_shutdown)
    summary = run_partition(
        args.workload, args.out, task_id=args.task_id, tasks=args.tasks,
        workers=args.workers, python=args.python, shard_size=args.shard_size,
        deadline_epoch=args.deadline_epoch,
    )
    print(json.dumps(summary, indent=2, allow_nan=False), flush=True)
    if summary["technical_failures"] or summary["shutdown_requested"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
