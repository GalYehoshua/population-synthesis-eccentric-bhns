import json
from pathlib import Path

import numpy as np
import pytest

from bhns_scatter.analysis.rates import summarize_workload
from bhns_scatter.sampling.distributions import Fixed
from bhns_scatter.sampling.phase_space import PhaseSpaceSampler
from bhns_scatter.sampling.population import MoeDiStefanoPopulation
from tests.evolution.test_runner import FakeBackend
from bhns_scatter.workload.config import read_config
from bhns_scatter.workload.generate import main
from bhns_scatter.workload.manifest import generate_workload, read_workload
from bhns_scatter.workload.run import run_workload_case

PROJECT = Path(__file__).resolve().parents[3]


@pytest.fixture
def spec(tmp_path):
    runtime = tmp_path / "runtime"
    runtime.mkdir()
    (runtime / "mse.py").write_text(
        "class MSE:\n"
        "    log = []\n"
        "    def add_particles(self, particles): pass\n"
        "    def evolve_model(self, end_time): pass\n"
        "    def reset(self): pass\n"
        "class Particle: pass\n"
        "class Tools:\n"
        "    @staticmethod\n"
        "    def create_fully_nested_multiple(*args, **kwargs): return []\n"
    )
    (runtime / "libmse.so").write_bytes(b"test-native-runtime")
    return {
        "schema_version": 1, "output": "workload", "n_cases": 2, "base_seed": 3,
        "mse_runtime": {"variant": "hammers", "directory": str(runtime)},
        "sampling": {"engine": "phase_space"},
    }


def write_config(tmp_path, spec):
    path = tmp_path / "config.json"
    path.write_text(json.dumps(spec))
    return path


@pytest.mark.parametrize("mode", ["popsyn", "weighted"])
def test_config_preserves_existing_sampling_and_weighted_densities(tmp_path, spec, mode):
    spec["mode"] = mode
    if mode == "weighted":
        spec["population"] = {}
    config = read_config(write_config(tmp_path, spec))
    info = config.generate()
    cases, settings = read_workload(config.output)
    kwargs = {"population": MoeDiStefanoPopulation()} if mode == "weighted" else {}
    expected = generate_workload(2, PhaseSpaceSampler(), base_seed=3, mode=mode, **kwargs)
    assert cases == expected
    assert settings == config.settings
    assert info["configuration"] == config.describe()
    for case in cases:
        run_workload_case(config.output, case.case_id, tmp_path / "results",
                          backend_factory=lambda *args: FakeBackend([]))
    estimate = summarize_workload(config.output, tmp_path / "results")
    assert estimate.n_cases == 2 and estimate.n_unresolved == 0
    assert (estimate.draw_probability is not None) == (mode == "weighted")


@pytest.mark.parametrize("construction", ["common_primary", "sequential_inner_mass"])
def test_conditional_config_roundtrip(tmp_path, spec, construction):
    spec["sampling"] = {
        "engine": "empirical_companions", "primary": {"type": "fixed", "value": 21.8},
        "construction": construction, "limits": {"tertiary_less_massive_than_primary": True},
    }
    config = read_config(write_config(tmp_path, spec))
    assert config.sampler.primary == Fixed(21.8)
    info = config.generate()
    assert info["sampler"]["construction"] == construction
    assert info["sampler"]["limits"]["tertiary_less_massive_than_primary"] is True
    assert all(c.initial_conditions.masses[2] < 21.8 for c in read_workload(config.output)[0])


def test_round_robin_metallicity_schedule_is_reproducible_and_provenanced(tmp_path, spec):
    spec["n_cases"] = 5
    spec["sampling"] = {
        "engine": "phase_space",
        "metallicities": [0.03, 0.018, 0.002],
    }
    config = read_config(write_config(tmp_path, spec))
    info = config.generate()
    cases, _ = read_workload(config.output)
    assert [case.initial_conditions.metallicities for case in cases] == [
        (0.03,) * 3, (0.018,) * 3, (0.002,) * 3, (0.03,) * 3, (0.018,) * 3,
    ]
    assert info["sampler"]["type"] == "round_robin"
    assert len(info["sampler"]["samplers"]) == 3
    assert info["configuration"]["sampling"] == info["sampler"]


@pytest.mark.parametrize("change,message", [
    ({"metallicity": 0.02, "metallicities": [0.03, 0.002]}, "not both"),
    ({"metallicities": []}, "nonempty list"),
    ({"metallicities": [0.03, 0.03]}, "distinct"),
])
def test_invalid_metallicity_schedules_fail_early(tmp_path, spec, change, message):
    spec["sampling"] = change
    with pytest.raises(ValueError, match=message):
        read_config(write_config(tmp_path, spec))


@pytest.mark.parametrize("engine", ["population", "empirical_companions"])
@pytest.mark.parametrize("override", [False, True])
def test_default_primary_window_does_not_narrow_model_support(tmp_path, spec, engine, override):
    spec["sampling"] = {"engine": engine}
    if override:
        spec["sampling"]["primary"] = {"type": "power_law", "low": 8.0, "high": 100.0}
    config = read_config(write_config(tmp_path, spec))
    rng = np.random.default_rng(42)
    masses = [config.sampler.sample(rng).initial_conditions.masses[0] for _ in range(12)]
    if override:
        assert all(8.0 <= mass <= 100.0 for mass in masses)
        assert any(mass < 20.0 or mass > 40.0 for mass in masses)
    else:
        assert all(20.0 <= mass <= 40.0 for mass in masses)


@pytest.mark.parametrize("change, message", [
    ({"typo": 1}, "Unknown configuration"),
    ({"schema_version": True}, "schema_version"),
    ({"n_cases": True}, "n_cases"),
    ({"base_seed": -1}, "base_seed"),
    ({"sampling": {"engine": "unknown"}}, "Unknown sampling"),
    ({"sampling": {"engine": "phase_space", "construction": "sequential_inner_mass"}}, "Sequential"),
    ({"sampling": {"primary": {"type": "fixed", "value": float("inf")}}}, "Nonfinite"),
    ({"sampling": {"primary": {"type": "fixed", "value": -1}}}, "Primary support"),
    ({"sampling": {"distributions": {"chi_bh": {"type": "fixed", "value": 1}}}}, "chi_bh"),
    ({"sampling": {"max_attempts": 0}}, "max_attempts"),
    ({"mode": "weighted"}, "explicit population"),
    ({"mode": "weighted", "population": {}, "sampling": {"engine": "moemults"}}, "no validated"),
    ({"population": {}}, "weighted target"),
    ({"run_settings": {"mse": {"end_time": -1}}}, "Invalid MSE"),
    ({"run_settings": {"mse": {"end_time": None}}}, "finite number"),
    ({"run_settings": {"mse": {"runtime": {}}}}, "Unknown run_settings"),
    ({"mse_runtime": {"variant": "other"}}, "variant"),
])
def test_invalid_configuration_fails_before_output_creation(tmp_path, spec, change, message):
    spec.update(change)
    with pytest.raises((ValueError, KeyError), match=message):
        read_config(write_config(tmp_path, spec))
    assert not (tmp_path / "workload").exists()


def test_config_paths_relative_to_config_not_cwd(tmp_path, spec, monkeypatch):
    path = write_config(tmp_path, spec)
    monkeypatch.chdir("/")
    config = read_config(path)
    assert config.output == tmp_path / "workload"


def test_fixed_primary_weighted_rejected_before_backend_resolution(tmp_path, spec):
    spec.update(mode="weighted", population={})
    spec["sampling"]["primary"] = {"type": "fixed", "value": 21.8}
    spec["mse_runtime"]["directory"] = "missing"
    with pytest.raises(ValueError, match="fixed m1"):
        read_config(write_config(tmp_path, spec))


def test_q_based_phase_space_configuration_and_cut_provenance(tmp_path, spec):
    spec["sampling"] = {
        "primary": {"type": "fixed", "value": 21.8},
        "distributions": {"q_in": {"type": "fixed", "value": 0.5}},
        "limits": {"tertiary_less_massive_than_primary": True},
    }
    config = read_config(write_config(tmp_path, spec))
    info = config.generate()
    assert info["sampler"]["filters"][-1]["parameters"]["tertiary_less_massive_than_primary"]
    assert all(case.initial_conditions.masses[:2] == (21.8, 10.9)
               for case in read_workload(config.output)[0])


def test_continuous_eccentricity_can_use_open_upper_endpoint_one(tmp_path, spec):
    spec["sampling"] = {"distributions": {"e_in": {"type": "uniform", "low": 0, "high": 1}}}
    config = read_config(write_config(tmp_path, spec))
    cases = generate_workload(3, config.sampler, base_seed=1)
    assert all(0 <= case.initial_conditions.eccentricities[0] < 1 for case in cases)


def test_duplicate_json_keys_rejected(tmp_path):
    path = tmp_path / "bad.json"
    path.write_text('{"schema_version":1,"schema_version":1}')
    with pytest.raises(ValueError, match="Duplicate JSON key"):
        read_config(path)


@pytest.mark.parametrize("limits,message", [
    ({"q_inner": [0.01, 0.05]}, "mass-ratio support"),
    ({"inner_period_days": [1, 2]}, "period support"),
    ({"inner_period_days": [1000, 10000], "outer_period_days": [10, 100]}, "hierarchy"),
    ({"m3": [200, 300]}, "stellar mass support"),
])
def test_impossible_companion_cuts_rejected(tmp_path, spec, limits, message):
    spec["sampling"] = {"engine": "empirical_companions", "limits": limits}
    with pytest.raises(ValueError, match=message):
        read_config(write_config(tmp_path, spec))


def test_validate_only_does_not_generate(tmp_path, spec, capsys):
    main(["--config", str(write_config(tmp_path, spec)), "--validate-only"])
    assert json.loads(capsys.readouterr().out)["n_cases"] == 2
    assert not (tmp_path / "workload").exists()


def test_verify_workload_checks_existing_manifest_provenance(tmp_path, spec, capsys):
    path = write_config(tmp_path, spec)
    config = read_config(path)
    config.generate()
    main(["--config", str(path), "--verify-workload"])
    assert json.loads(capsys.readouterr().out)["n_cases"] == 2
    (config.output / "manifest.idx").write_bytes(b"short")
    with pytest.raises(ValueError, match="index is incomplete"):
        main(["--config", str(path), "--verify-workload"])


@pytest.mark.parametrize("threshold", [None, 0.8])
def test_eccentricity_stop_can_be_configured(tmp_path, spec, threshold):
    spec["run_settings"] = {"bhns_eccentricity_threshold": threshold}
    config = read_config(write_config(tmp_path, spec))
    assert config.settings.bhns_eccentricity_threshold == threshold


def test_compact_checkpoint_interval_can_be_configured(tmp_path, spec):
    spec["run_settings"] = {"compact_checkpoint_interval_yr": 1000}
    config = read_config(write_config(tmp_path, spec))
    assert config.settings.compact_checkpoint_interval_yr == 1000


def test_event_aware_mergers_can_be_configured(tmp_path, spec):
    spec["run_settings"] = {"event_aware_mergers": True, "bhns_eccentricity_threshold": 0.9}
    config = read_config(write_config(tmp_path, spec))
    assert config.settings.event_aware_mergers is True
    assert config.settings.bhns_eccentricity_threshold == 0.9


def test_runtime_change_rejected_even_for_cached_result(tmp_path, spec):
    config = read_config(write_config(tmp_path, spec))
    config.generate()
    run_workload_case(config.output, 0, tmp_path / "results", backend_factory=lambda *a: FakeBackend([]))
    settings_path = config.output / "settings.json"
    settings = json.loads(settings_path.read_text())
    settings["mse"]["runtime"]["library_sha256"] = "wrong"
    settings_path.write_text(json.dumps(settings))
    with pytest.raises(ValueError, match="MSE runtime changed"):
        run_workload_case(config.output, 0, tmp_path / "results", backend_factory=lambda *a: FakeBackend([]))
