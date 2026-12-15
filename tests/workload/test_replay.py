import json
from types import SimpleNamespace

from bhns_scatter.evolution.conditions import RunSettings
from bhns_scatter.workload.replay import (
    EFFECTIVELY_UNLIMITED_SECONDS,
    replay_case,
)


def test_replay_uses_large_wall_limit_saves_result_and_closes(tmp_path, monkeypatch):
    case = SimpleNamespace(
        case_id=3,
        random_seed=11,
        initial_conditions=object(),
        to_dict=lambda: {"case_id": 3, "random_seed": 11},
    )
    settings = RunSettings()
    monkeypatch.setattr(
        "bhns_scatter.workload.replay.read_workload_case",
        lambda workload, case_id: (case, settings),
    )

    class Backend:
        closed = []

        def __init__(self, initial_conditions, mse_settings, random_seed):
            assert mse_settings.wall_time_max_s == EFFECTIVELY_UNLIMITED_SECONDS
            self.code = object()

        def close(self):
            self.closed.append(True)

    monkeypatch.setattr("bhns_scatter.workload.replay.MSEBackend", Backend)
    result = SimpleNamespace(
        to_dict=lambda: {"outcome": "disrupted", "time": 123.0},
        history=[],
    )
    monkeypatch.setattr(
        "bhns_scatter.workload.replay.run_case",
        lambda backend, initial_conditions, replay_settings: result,
    )
    monkeypatch.setattr(
        "bhns_scatter.workload.replay._write_event_plots",
        lambda code, runtime, completed, output: [{"event_flag": 2}],
    )
    output = replay_case(tmp_path / "workload", 3, tmp_path / "results")
    data = json.loads((output / "replay_result.json").read_text())
    assert data["case_id"] == 3
    assert data["outcome"] == "disrupted"
    assert data["replay_wall_time_max_s"] == EFFECTIVELY_UNLIMITED_SECONDS
    assert data["plotted_events"] == 1
    assert Backend.closed == [True]
