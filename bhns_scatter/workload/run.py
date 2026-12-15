"""Run one case of a workload (one process per case, e.g. a SLURM array task).

    python -m bhns_scatter.workload.run --workload ../experiments/workloads/w1 --out ../experiments/results/w1 [--case-id N]
"""

from __future__ import annotations

import argparse
import fcntl
import json
import os
import uuid
from pathlib import Path
from typing import Callable, Iterator, Optional, Sequence

from bhns_scatter.evolution.runner import run_case
from bhns_scatter.evolution.conditions import RunSettings
from bhns_scatter.workload.manifest import Case, read_sampling_metadata, read_workload_case

LAYOUT = "result_layout.json"
DEFAULT_SHARD_SIZE = 1000


def initialize_result_layout(out_dir, shard_size: int = DEFAULT_SHARD_SIZE) -> dict:
    if not isinstance(shard_size, int) or isinstance(shard_size, bool) or shard_size <= 0:
        raise ValueError("Result shard size must be a positive integer")
    output = Path(out_dir)
    output.mkdir(parents=True, exist_ok=True)
    path = output / LAYOUT
    expected = {"schema_version": 1, "shard_size": shard_size}
    if path.exists():
        actual = json.loads(path.read_text())
        if actual != expected:
            raise ValueError(f"Existing result layout does not match {expected}: {actual}")
        return actual
    temporary = output / f".{LAYOUT}.{uuid.uuid4().hex}.tmp"
    temporary.write_text(json.dumps(expected, indent=2) + "\n")
    try:
        os.link(temporary, path)
    except FileExistsError:
        actual = json.loads(path.read_text())
        if actual != expected:
            raise ValueError(f"Existing result layout does not match {expected}: {actual}")
    finally:
        temporary.unlink(missing_ok=True)
    return expected


def read_result_layout(out_dir) -> dict | None:
    path = Path(out_dir) / LAYOUT
    if not path.exists():
        return None
    data = json.loads(path.read_text())
    shard_size = data.get("shard_size")
    if (data.get("schema_version") != 1 or not isinstance(shard_size, int)
            or isinstance(shard_size, bool) or shard_size <= 0):
        raise ValueError(f"Invalid result layout: {path}")
    return data


def result_path(out_dir, case_id: int) -> Path:
    output = Path(out_dir)
    layout = read_result_layout(output)
    if layout is None:
        return output / f"case_{case_id:06d}.json"
    shard_size = layout["shard_size"]
    shard = case_id // shard_size
    return output / "shards" / f"shard_{shard:06d}" / f"case_{case_id:06d}.json"


def iter_result_paths(out_dir) -> Iterator[Path]:
    output = Path(out_dir)
    if read_result_layout(output) is None:
        yield from sorted(output.glob("case_*.json"))
    else:
        yield from sorted((output / "shards").glob("shard_*/case_*.json"))


def _case_lock(out_dir, case_id: int) -> tuple[Path, int]:
    output = Path(out_dir)
    layout = read_result_layout(output)
    if layout is None:
        return output / f"case_{case_id:06d}.lock", 0
    shard_size = layout["shard_size"]
    lock = output / "locks" / f"shard_{case_id // shard_size:06d}.lock"
    return lock, case_id % shard_size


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
    path.parent.mkdir(parents=True, exist_ok=True)
    lock_path, lock_offset = _case_lock(output, case_id)
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with lock_path.open("a+b") as lock:
        fcntl.lockf(lock, fcntl.LOCK_EX, 1, lock_offset, os.SEEK_SET)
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
