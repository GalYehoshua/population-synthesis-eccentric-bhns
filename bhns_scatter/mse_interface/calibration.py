"""Isolated-star SSE calibration using the same library/defaults as production MSE.

Run with ``python -m bhns_scatter.mse_interface.calibration --help``.
This module must not run concurrently with another MSE instance in the same process.
"""

from __future__ import annotations

import argparse
import csv
import logging
import math
from dataclasses import asdict, dataclass
from pathlib import Path

from bhns_scatter.mse_interface.backend import load_mse
from bhns_scatter.mse_interface.runtime import MSERuntime, activate_library

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class CalibrationResult:
    initial_mass: float
    metallicity: float
    end_time: float  # yr; not the remnant formation time
    stellar_type: int
    remnant_mass: float


def calibrate_single_star(
    mass: float, metallicity: float, end_time: float = 1e9, runtime: MSERuntime | None = None,
) -> CalibrationResult | None:
    """Evolve one ZAMS star without companions, kicks, mass transfer or flybys.

    Uses MSE's SSE defaults (including its 3 Msun maximum NS mass).
    A noncompact endpoint is warned about and skipped; MSE failures raise.
    """
    if not math.isfinite(mass) or mass <= 0:
        raise ValueError("Initial mass must be finite and positive")
    if not 0.0001 <= metallicity <= 0.03:
        raise ValueError("SSE metallicity must be in [0.0001, 0.03]")
    if not math.isfinite(end_time) or end_time <= 0:
        raise ValueError("End time must be finite and positive")
    mse = runtime.load() if runtime is not None else load_mse()
    library = Path(mse.__file__).with_name("libmse.so")
    activate_library(library)
    code = mse.MSE()
    try:
        if Path(code.lib._name).resolve() != library.resolve():
            raise RuntimeError("MSE loaded a native library different from the selected runtime")
        code.add_particles([
            mse.Particle(is_binary=False, mass=mass, metallicity=metallicity, kick_distribution=0),
        ])
        code.include_flybys = False
        code.verbose_flag = 0
        code.NS_model = 0
        code.ECSNe_model = 0
        code.evolve_model(end_time)
        if code.error_code != 0:
            raise RuntimeError(f"SSE calibration failed with MSE error {code.error_code}")
        if not math.isclose(code.model_time, end_time, rel_tol=1e-10):
            raise RuntimeError(f"SSE calibration stopped early at {code.model_time} yr")
        star = code.particles[0]
        if star.stellar_type not in (13, 14):
            logger.warning(
                f"No NS/BH compact remnant at {end_time} yr: "
                f"M={mass}, Z={metallicity}, stellar_type={star.stellar_type}"
            )
            return None
        return CalibrationResult(mass, metallicity, code.model_time, star.stellar_type, star.mass)
    finally:
        code.reset()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--masses", type=float, nargs="+", required=True, help="ZAMS masses in Msun")
    parser.add_argument("--metallicities", type=float, nargs="+", required=True)
    parser.add_argument("--end-time", type=float, default=1e8, help="Evolution time in yr")
    parser.add_argument("--out", type=Path, required=True, help="Calibration CSV")
    parser.add_argument("--runtime-variant", choices=("hpreece", "hammers"))
    parser.add_argument("--runtime-directory", type=Path)
    args = parser.parse_args(argv)
    if (args.runtime_variant is None) != (args.runtime_directory is None):
        parser.error("--runtime-variant and --runtime-directory must be supplied together")
    runtime = (MSERuntime.inspect(args.runtime_variant, args.runtime_directory)
               if args.runtime_variant is not None else None)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        filename=args.out.parent / "calibration.log",
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    rows = []
    for z in args.metallicities:
        for mass in args.masses:
            result = calibrate_single_star(mass, z, args.end_time, runtime)
            if result is not None:
                rows.append(asdict(result))
    with args.out.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {len(rows)} isolated-star SSE results to {args.out}")


if __name__ == "__main__":
    main()
