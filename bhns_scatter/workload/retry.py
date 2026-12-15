"""Create an explicit longer-timeout workload from failed campaign cases."""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import replace
from pathlib import Path
from typing import Sequence

from bhns_scatter.workload.manifest import (
    read_sampling_metadata,
    read_run_settings,
    read_workload_case,
    write_workload,
)


def retry_case_ids(
    source_workload: Path,
    status_file: Path,
    statuses: set[str],
) -> list[int]:
    source = source_workload.resolve()
    state = json.loads(status_file.read_text())
    if state.get("workload") != str(source):
        raise ValueError("Batch status belongs to a different workload")
    if state.get("sampling") != read_sampling_metadata(source):
        raise ValueError("Batch status sampling does not match the source workload")
    if state.get("run_settings") != read_run_settings(source).to_dict():
        raise ValueError("Batch status settings do not match the source workload")
    cases = [
        int(case_id)
        for case_id, record in state.get("cases", {}).items()
        if record.get("status") in statuses
    ]
    return sorted(cases)


def _read_explicit_ids(path: Path) -> list[int]:
    data = json.loads(path.read_text())
    if isinstance(data, dict):
        data = data.get("retry_case_ids")
    if not isinstance(data, list):
        raise ValueError("Case-ID file must be a JSON list or contain retry_case_ids")
    if any(isinstance(case_id, bool) or not isinstance(case_id, int) for case_id in data):
        raise ValueError("Case IDs must be integers")
    ids = sorted(set(data))
    if not ids:
        raise ValueError("No retry case IDs selected")
    return ids


def create_retry_workload(
    source_workload: Path,
    status_file: Path | None,
    case_ids_file: Path | None,
    destination: Path,
    wall_time_max_s: float,
    statuses: set[str] | None = None,
) -> dict:
    source = source_workload.resolve()
    destination = destination.resolve()
    if (not isinstance(wall_time_max_s, (int, float))
            or not math.isfinite(wall_time_max_s)
            or wall_time_max_s <= 0):
        raise ValueError("Retry wall time must be a positive finite number")
    if (status_file is None) == (case_ids_file is None):
        raise ValueError("Choose exactly one of status_file or case_ids_file")
    source_settings = read_run_settings(source)
    retry_settings = replace(
        source_settings,
        mse=replace(source_settings.mse, wall_time_max_s=float(wall_time_max_s)),
    )
    if case_ids_file is not None:
        selected = _read_explicit_ids(case_ids_file)
    else:
        selected = retry_case_ids(
            source, status_file, statuses or {"process_timeout", "worker_failed"}
        )
    if not selected:
        raise ValueError("No failed campaign cases match the selected statuses")

    metadata = json.loads(json.dumps(read_sampling_metadata(source)))
    for generated in ("schema_version", "n_cases", "n_attempts", "sampling_acceptance"):
        metadata.pop(generated, None)
    configuration = metadata.get("configuration")
    if isinstance(configuration, dict):
        configuration = json.loads(json.dumps(configuration))
        configuration["output"] = str(destination)
        configuration["n_cases"] = len(selected)
        configuration.setdefault("run_settings", {}).setdefault("mse", {})[
            "wall_time_max_s"
        ] = retry_settings.mse.wall_time_max_s
        metadata["configuration"] = configuration
    metadata.update(
        retry_of=str(source),
        source_case_ids=selected,
        retry_wall_time_max_s=retry_settings.mse.wall_time_max_s,
    )

    cases = []
    for retry_id, source_id in enumerate(selected):
        case, settings = read_workload_case(source, source_id)
        if settings != source_settings:
            raise ValueError(f"Case {source_id} settings differ from the workload settings")
        cases.append(replace(case, case_id=retry_id))
    write_workload(destination, cases, retry_settings, metadata=metadata)
    retry_map = {
        "source_workload": str(source),
        "destination_workload": str(destination),
        "wall_time_max_s": retry_settings.mse.wall_time_max_s,
        "source_case_ids": selected,
        "retry_to_source": list(enumerate(selected)),
    }
    (destination / "retry_map.json").write_text(json.dumps(retry_map, indent=2) + "\n")
    return retry_map


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-workload", type=Path, required=True)
    parser.add_argument("--status", type=Path)
    parser.add_argument("--case-ids-file", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--wall-time-max-s", type=float, required=True)
    parser.add_argument(
        "--statuses",
        nargs="+",
        default=["process_timeout", "worker_failed"],
    )
    args = parser.parse_args(argv)
    print(json.dumps(create_retry_workload(
        args.source_workload,
        args.status,
        args.case_ids_file,
        args.out,
        args.wall_time_max_s,
        set(args.statuses),
    ), indent=2))


if __name__ == "__main__":
    main()
