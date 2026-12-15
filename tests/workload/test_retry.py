import json

from bhns_scatter.evolution.conditions import RunSettings
from bhns_scatter.mse_interface.settings import MSESettings
from bhns_scatter.sampling.phase_space import PhaseSpaceSampler
from bhns_scatter.workload.manifest import (
    create_workload,
    read_run_settings,
    read_sampling_metadata,
    read_workload,
)
from bhns_scatter.workload.retry import create_retry_workload


def test_retry_workload_preserves_cases_and_seeds_with_explicit_timeout(tmp_path):
    source, destination = tmp_path / "source", tmp_path / "retry"
    create_workload(
        source,
        5,
        PhaseSpaceSampler(),
        RunSettings(mse=MSESettings(wall_time_max_s=260)),
    )
    source_cases, source_settings = read_workload(source)
    status = {
        "workload": str(source.resolve()),
        "sampling": read_sampling_metadata(source),
        "run_settings": source_settings.to_dict(),
        "cases": {
            "0": {"status": "completed"},
            "1": {"status": "process_timeout"},
            "2": {"status": "completed"},
            "3": {"status": "worker_failed"},
            "4": {"status": "process_timeout"},
        },
    }
    status_path = tmp_path / "batch_status.json"
    status_path.write_text(json.dumps(status))

    mapping = create_retry_workload(
        source, status_path, None, destination, wall_time_max_s=1800,
    )
    retry_cases, retry_settings = read_workload(destination)
    assert mapping["source_case_ids"] == [1, 3, 4]
    assert [(case.random_seed, case.initial_conditions) for case in retry_cases] == [
        (source_cases[index].random_seed, source_cases[index].initial_conditions)
        for index in (1, 3, 4)
    ]
    assert [case.case_id for case in retry_cases] == [0, 1, 2]
    assert retry_settings.mse.wall_time_max_s == 1800
    retry_metadata = read_sampling_metadata(destination)
    assert retry_metadata["retry_of"] == str(source.resolve())
    assert retry_metadata["source_case_ids"] == [1, 3, 4]
