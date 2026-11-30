"""Explicitly build a separate runtime; never modify the original MSE checkout.

python -m bhns_scatter.mse_interface.prepare --variant hpreece \
    --destination .runtimes/hpreece
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
from dataclasses import asdict
from pathlib import Path
from typing import Sequence

from bhns_scatter.mse_interface.runtime import MSERuntime


def prepare_runtime(variant: str, destination: Path, jobs: int = 2) -> MSERuntime:
    if variant not in ("hpreece", "hammers") or jobs < 1:
        raise ValueError("Choose hpreece/hammers and a positive build job count")
    repository = Path(__file__).resolve().parents[2]
    source = repository.parent / ("mse" if variant == "hpreece" else "hammers_mse")
    destination = destination.resolve()
    if not destination.is_relative_to(repository / ".runtimes"):
        raise ValueError(f"Build destination must be inside {repository / '.runtimes'}")
    if destination.exists():
        raise FileExistsError(f"Runtime destination already exists: {destination}")
    shutil.copytree(
        source, destination,
        ignore=shutil.ignore_patterns(".git", "__pycache__", "*.o", "*.so"),
    )
    subprocess.run(
        ["make", f"-j{jobs}", "CC=gcc", "CXX=g++", "FC=gfortran"],
        cwd=destination, check=True,
    )
    runtime = MSERuntime.inspect(variant, destination)
    (destination / "runtime.json").write_text(json.dumps({
        **asdict(runtime), "source_directory": str(source),
    }, indent=2) + "\n")
    return runtime


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variant", choices=("hpreece", "hammers"), default="hpreece")
    parser.add_argument("--destination", type=Path, required=True)
    parser.add_argument("--jobs", type=int, default=2)
    args = parser.parse_args(argv)
    print(json.dumps(asdict(prepare_runtime(args.variant, args.destination, args.jobs)), indent=2))


if __name__ == "__main__":
    main()
