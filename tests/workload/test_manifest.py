import json

import numpy as np
import pytest

from bhns_scatter.evolution.conditions import RunSettings
from bhns_scatter.mse_interface.settings import MSESettings
from bhns_scatter.sampling.phase_space import (
    EXPLORATION_METALLICITIES,
    PhaseSpaceSampler,
    TripleInitialConditions,
    default_distributions,
    mutual_inclination_window,
)
from bhns_scatter.sampling.population import MoeDiStefanoPopulation, PopulationSampler
from bhns_scatter.sampling.distributions import Fixed
from bhns_scatter.workload.manifest import (
    create_workload, generate_workload, iter_workload, read_workload,
    read_workload_case, write_workload,
)


@pytest.fixture
def sampler():
    return PhaseSpaceSampler()


def test_generates_requested_number(sampler):
    cases = generate_workload(5, sampler, base_seed=1)
    assert [c.case_id for c in cases] == list(range(5))


def test_failed_generation_does_not_publish_partial_workload(tmp_path, sampler, monkeypatch):
    monkeypatch.setattr(sampler, "sample", lambda rng: (_ for _ in ()).throw(RuntimeError("stop")))
    output = tmp_path / "workload"
    with pytest.raises(RuntimeError, match="stop"):
        create_workload(output, 1, sampler, RunSettings())
    assert not output.exists()
    assert not list(tmp_path.glob(".workload.generating-*"))


def test_reproducible(sampler):
    assert generate_workload(3, sampler, base_seed=1) == generate_workload(3, sampler, base_seed=1)


def test_case_independent_of_workload_size(sampler):
    # Case i must be identical whether we generate 3 or 10 cases (restartable job arrays).
    assert generate_workload(3, sampler, base_seed=9) == generate_workload(10, sampler, base_seed=9)[:3]


def test_unique_mse_seeds(sampler):
    seeds = [c.random_seed for c in generate_workload(50, sampler, base_seed=2)]
    assert len(set(seeds)) == len(seeds)
    assert all(0 <= s < 2**31 for s in seeds)


def test_large_popsyn_workload_has_no_seed_collisions(sampler, monkeypatch):
    sample = sampler.sample(np.random.default_rng(42))
    monkeypatch.setattr(sampler, "sample", lambda rng: sample)
    seeds = {c.random_seed for c in iter_workload(100_000, sampler, base_seed=2)}
    assert len(seeds) == 100_000


def test_switching_modes_preserves_proposal_draws_and_mse_seeds(sampler):
    plain = generate_workload(5, sampler, base_seed=7)
    weighted = generate_workload(5, sampler, base_seed=7,
                                 mode="weighted", population=MoeDiStefanoPopulation())
    assert [(c.random_seed, c.initial_conditions) for c in plain] == [
        (c.random_seed, c.initial_conditions) for c in weighted
    ]


def test_records_importance_sampling_inputs_only_in_weighted_mode(sampler):
    case = generate_workload(
        1, sampler, base_seed=0, mode="weighted", population=MoeDiStefanoPopulation(),
    )[0]
    assert case.proposal_pdf > 0 and case.population_pdf > 0 and case.n_attempts >= 1


def test_popsyn_never_evaluates_density(sampler, monkeypatch):
    def forbidden(*args):
        raise AssertionError("PopSyn must not evaluate a density")
    monkeypatch.setattr(sampler, "proposal_pdf", forbidden)
    cases = generate_workload(3, sampler, mode="popsyn")
    assert all(c.proposal_pdf is None and c.population_pdf is None for c in cases)


def test_fixed_ratio_popsyn_pipeline_and_weighted_rejection(tmp_path):
    sampler = PhaseSpaceSampler({"q_in": Fixed(0.5)})
    metadata = create_workload(tmp_path / "popsyn", 4, sampler, RunSettings())
    cases, _ = read_workload(tmp_path / "popsyn")
    assert metadata["sampler"]["distributions"]["q_in"] == {"type": "Fixed", "value": 0.5}
    assert all(c.initial_conditions.q_in == 0.5 and c.proposal_pdf is None for c in cases)
    with pytest.raises(ValueError, match="fixed q_in"):
        create_workload(tmp_path / "weighted", 4, sampler, RunSettings(),
                        mode="weighted", population=MoeDiStefanoPopulation())


@pytest.mark.parametrize("mode", ["popsyn", "weighted"])
def test_new_pipeline_metadata_and_indexed_access(tmp_path, mode):
    population = MoeDiStefanoPopulation()
    sampler = PhaseSpaceSampler() if mode == "weighted" else PopulationSampler(population)
    kwargs = {"population": population} if mode == "weighted" else {}
    metadata = create_workload(tmp_path, 6, sampler, RunSettings(), mode=mode, **kwargs)
    assert metadata["mode"] == mode and metadata["n_cases"] == 6
    assert metadata["n_attempts"] >= 6
    assert (tmp_path / "manifest.idx").stat().st_size == 6 * 8
    cases, settings = read_workload(tmp_path)
    case, indexed_settings = read_workload_case(tmp_path, 5)
    assert case == cases[5] and indexed_settings == settings
    with pytest.raises(IndexError):
        read_workload_case(tmp_path, -1)
    with pytest.raises(FileExistsError):
        create_workload(tmp_path, 6, sampler, RunSettings(), mode=mode, **kwargs)


def test_streaming_matches_list_generation(sampler):
    stream = iter_workload(100_000, sampler, base_seed=9)
    prefix = [next(stream) for _ in range(3)]
    assert prefix == generate_workload(3, sampler, base_seed=9)


def test_filter_parameters_are_preserved_for_phase_space_comparisons(tmp_path):
    window = mutual_inclination_window(0.7, 2.4)
    sampler = PhaseSpaceSampler(filters=(window,))
    metadata = create_workload(tmp_path, 3, sampler, RunSettings())
    spec, = metadata["sampler"]["filters"]
    recovered = mutual_inclination_window(**spec["parameters"])
    cases, _ = read_workload(tmp_path)
    assert all(recovered(case.initial_conditions) for case in cases)
    assert spec["parameters"] == {"low": 0.7, "high": 2.4}


def test_opaque_filter_configuration_fails_explicitly(tmp_path):
    sampler = PhaseSpaceSampler(filters=(lambda t: True,))
    with pytest.raises(TypeError, match="explicit parameters"):
        create_workload(tmp_path, 1, sampler, RunSettings())


@pytest.mark.parametrize("kwargs", [
    {"mode": "bad"}, {"mode": "weighted"},
    {"mode": "popsyn", "population": MoeDiStefanoPopulation()},
])
def test_invalid_mode_configuration(sampler, kwargs):
    with pytest.raises(ValueError):
        generate_workload(1, sampler, **kwargs)


@pytest.mark.parametrize("metallicity", EXPLORATION_METALLICITIES)
def test_workload_roundtrip(tmp_path, metallicity):
    sampler = PhaseSpaceSampler(default_distributions(metallicity))
    cases = generate_workload(4, sampler, base_seed=3)
    settings = RunSettings(mse=MSESettings(end_time=1e8), ns_radius_km=11.0)
    write_workload(tmp_path, cases, settings)
    lines = (tmp_path / "manifest.jsonl").read_text().splitlines()
    assert len(lines) == 4 and json.loads(lines[0])["case_id"] == 0
    read_cases, read_settings = read_workload(tmp_path)
    assert read_cases == cases and read_settings == settings
    assert isinstance(read_cases[0].initial_conditions, TripleInitialConditions)
    assert all(c.initial_conditions.metallicities == (metallicity,) * 3 for c in read_cases)
