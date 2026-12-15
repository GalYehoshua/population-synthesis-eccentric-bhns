"""Generate an indexed workload from JSON.

python -m bhns_scatter.workload.generate --config configs/moemults_common.json
"""

import argparse
import json
from pathlib import Path
from typing import Sequence

from bhns_scatter.workload.config import read_config
from bhns_scatter.workload.manifest import (
    INDEX, read_run_settings, read_sampling_metadata, read_workload_case,
)


def verify_workload(config) -> dict:
    metadata = read_sampling_metadata(config.output)
    if metadata.get("configuration") != config.describe():
        raise ValueError("Existing workload configuration does not match the requested config")
    settings = read_run_settings(config.output)
    if settings != config.settings:
        raise ValueError("Existing workload settings do not match the requested config")
    index = Path(config.output) / INDEX
    if not index.is_file() or index.stat().st_size != config.n_cases * 8:
        raise ValueError("Existing workload index is incomplete")
    if config.n_cases:
        read_workload_case(config.output, config.n_cases - 1)
    return metadata


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    check = parser.add_mutually_exclusive_group()
    check.add_argument(
        "--validate-only", action="store_true",
        help="resolve and validate without writing a workload",
    )
    check.add_argument(
        "--verify-workload", action="store_true",
        help="verify that the config's existing workload is complete and identical",
    )
    args = parser.parse_args(argv)
    config = read_config(args.config)
    result = (
        config.describe() if args.validate_only
        else verify_workload(config) if args.verify_workload
        else config.generate()
    )
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
