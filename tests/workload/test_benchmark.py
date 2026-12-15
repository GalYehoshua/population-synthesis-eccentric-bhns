from types import SimpleNamespace
from pathlib import Path

from bhns_scatter.evolution.conditions import RunSettings
from bhns_scatter.workload.benchmark import benchmark_case


def test_direct_benchmark_reports_native_state_and_closes(monkeypatch):
    case = SimpleNamespace(case_id=7, random_seed=42, initial_conditions=object())
    settings = RunSettings()
    monkeypatch.setattr(
        "bhns_scatter.workload.benchmark.read_workload_case",
        lambda workload, case_id: (case, settings),
    )

    class Backend:
        closed = []

        def __init__(self, initial_conditions, mse_settings, random_seed):
            assert (initial_conditions, random_seed) == (case.initial_conditions, 42)

        def evolve(self, end_time):
            assert end_time == settings.mse.end_time
            return SimpleNamespace(
                time=end_time,
                error_code=0,
                integration_flag=1,
                bodies=[SimpleNamespace(stellar_type=13), SimpleNamespace(stellar_type=14)],
                orbits=[],
            )

        def new_log_entries(self):
            return [{"event_flag": 8}, {"event_flag": 8}]

        def close(self):
            self.closed.append(True)

    backend = Backend
    monkeypatch.setattr("bhns_scatter.workload.benchmark.MSEBackend", backend)
    result = benchmark_case(Path(__file__).parent, 7, "direct")
    assert result["case_id"] == 7
    assert result["outcome"] == "direct_final_state"
    assert result["body_types"] == [13, 14]
    assert result["event_flags"] == {"8": 2}
    assert backend.closed == [True]
