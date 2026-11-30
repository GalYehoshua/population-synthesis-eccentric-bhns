"""Generate an indexed workload from JSON.

python -m bhns_scatter.workload.generate --config bhns_scatter/configs/moemults_common.json
"""

import argparse
import json
from typing import Sequence

from bhns_scatter.workload.config import read_config


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--validate-only", action="store_true", help="resolve and validate without writing a workload")
    args = parser.parse_args(argv)
    config = read_config(args.config)
    print(json.dumps(config.describe() if args.validate_only else config.generate(), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
