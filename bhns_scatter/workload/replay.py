"""Replay selected workload cases and save MSE event plots."""

from __future__ import annotations

import argparse
import json
import os
from dataclasses import replace
from pathlib import Path
from typing import Sequence

import numpy as np

from bhns_scatter.evolution.runner import run_case
from bhns_scatter.mse_interface.backend import MSEBackend
from bhns_scatter.workload.manifest import read_workload_case

INTERESTING_EVENT_FLAGS = {2, 3, 4, 6, 7, 8, 10, 11, 12, 14, 19, 20, 21, 22, 23}
EFFECTIVELY_UNLIMITED_SECONDS = 1.0e12


def _write_event_plots(code, runtime, result, output: Path) -> list[dict]:
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import cm, colormaps
    from matplotlib import pyplot as plt

    if not hasattr(cm, "get_cmap"):
        cm.get_cmap = colormaps.get_cmap

    mse = runtime.load()
    raw_log = code.log
    selected = []
    previous = None
    for event in raw_log:
        flag = event.get("event_flag")
        if flag not in INTERESTING_EVENT_FLAGS:
            continue
        key = (flag, event.get("index1"), event.get("index2"))
        if key == previous and flag in {4, 10, 11, 22, 23}:
            continue
        previous = key
        selected.append(event)

    event_data = [
        {key: value for key, value in event.items() if key != "particles"}
        for event in selected
    ]
    (output / "events.json").write_text(json.dumps(event_data, indent=2, allow_nan=False) + "\n")
    if selected:
        columns = 3
        rows = (len(selected) + columns - 1) // columns
        fig, axes = plt.subplots(rows, columns, figsize=(6 * columns, 4.5 * rows))
        axes = np.asarray(axes).reshape(-1)
        for index, event in enumerate(selected):
            mse.Tools.generate_mobile_diagram(
                event["particles"],
                axes[index],
                fontsize=10,
                index1=event.get("index1", -1),
                index2=event.get("index2", -1),
                event_flag=event.get("event_flag", -1),
            )
            description = mse.Tools.get_description_for_event_flag(
                event.get("event_flag"), event.get("SNe_type")
            )
            axes[index].set_title(
                f"{description}\n"
                f"t={event.get('time', 0.0):.6g} yr, integration={event.get('integration_flag')}"
            )
        for axis in axes[len(selected):]:
            axis.axis("off")
        fig.tight_layout()
        fig.savefig(output / "mse_events.pdf")
        plt.close(fig)

    history = result.history
    if history:
        times = np.asarray([row["t"] for row in history], dtype=float)
        max_bodies = max(len(row["kw"]) for row in history)
        max_orbits = max((len(row["a"]) for row in history), default=0)
        fig, axes = plt.subplots(4, 1, figsize=(10, 14), sharex=True)
        for index in range(max_bodies):
            values = np.asarray([
                row["m"][index] if index < len(row["m"]) else np.nan
                for row in history
            ])
            axes[0].plot(times / 1.0e6, values, label=f"body {index}")
        axes[0].set_ylabel(r"Mass [$M_\odot$]")
        axes[0].legend()
        for index in range(max_orbits):
            values = np.asarray([
                row["a"][index] if index < len(row["a"]) else np.nan
                for row in history
            ])
            eccentricities = np.asarray([
                row["e"][index] if index < len(row["e"]) else np.nan
                for row in history
            ])
            axes[1].plot(times / 1.0e6, values, label=f"orbit {index}")
            axes[2].plot(times / 1.0e6, eccentricities, label=f"orbit {index}")
        axes[1].set(yscale="log", ylabel="a [au]")
        axes[1].legend()
        axes[2].set(ylabel="eccentricity", ylim=(0.0, 1.0))
        axes[2].legend()
        for index in range(max_bodies):
            types = np.asarray([
                row["kw"][index] if index < len(row["kw"]) else np.nan
                for row in history
            ])
            axes[3].plot(times / 1.0e6, types, label=f"body {index}")
        axes[3].set(xlabel="Time [Myr]", ylabel="stellar type")
        axes[3].legend()
        fig.tight_layout()
        fig.savefig(output / "mse_history.pdf")
        plt.close(fig)
    return event_data


def replay_case(
    workload: Path,
    case_id: int,
    output: Path,
    wall_time_max_s: float = EFFECTIVELY_UNLIMITED_SECONDS,
) -> Path:
    case, settings = read_workload_case(workload, case_id)
    replay_settings = replace(settings.mse, wall_time_max_s=wall_time_max_s)
    if replay_settings.runtime is not None:
        replay_settings.runtime.verify()
    backend = MSEBackend(case.initial_conditions, replay_settings, case.random_seed)
    case_output = output / f"case_{case_id:06d}"
    case_output.mkdir(parents=True, exist_ok=True)
    try:
        result = run_case(backend, case.initial_conditions, replace(settings, mse=replay_settings))
        events = _write_event_plots(
            backend.code, replay_settings.runtime, result, case_output
        )
        data = {
            **case.to_dict(),
            **result.to_dict(),
            "source_case_id": case_id,
            "replay_wall_time_max_s": wall_time_max_s,
            "plotted_events": len(events),
        }
        (case_output / "replay_result.json").write_text(
            json.dumps(data, indent=2, allow_nan=False) + "\n"
        )
        return case_output
    finally:
        backend.close()


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workload", type=Path, required=True)
    parser.add_argument("--case-id", dest="case_ids", type=int, nargs="+", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    os.nice(15)
    for case_id in args.case_ids:
        path = replay_case(args.workload, case_id, args.out)
        print(json.dumps({"case_id": case_id, "output": str(path)}), flush=True)


if __name__ == "__main__":
    main()
