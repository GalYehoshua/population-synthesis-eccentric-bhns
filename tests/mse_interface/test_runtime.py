import hashlib
import json
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import pytest

from bhns_scatter.mse_interface.prepare import prepare_runtime
from bhns_scatter.mse_interface.runtime import MSERuntime, activate_library, file_digest
from bhns_scatter.mse_interface.settings import MSESettings

PROJECT = Path(__file__).resolve().parents[3]
REPOSITORY = PROJECT / "population-synthesis-eccentric-bhns"
HAMMERS_RUNTIME = PROJECT / "hammers_mse"


def test_file_digest_is_streamed_sha256(tmp_path):
    payload = b"abc" * 800000
    path = tmp_path / "payload.bin"
    path.write_bytes(payload)
    assert file_digest(path) == hashlib.sha256(payload).hexdigest()


def test_missing_library_never_falls_back_to_installed_mse(tmp_path):
    (tmp_path / "mse.py").write_text("raise AssertionError('must not import without native library')")
    with pytest.raises(FileNotFoundError, match="workers never compile or fall back"):
        MSERuntime.inspect("hpreece", tmp_path)


def test_runtime_identity_roundtrip_and_wrapper_change():
    if not (HAMMERS_RUNTIME / "libmse.so").is_file():
        pytest.skip("Provision the hammers native runtime")
    runtime = MSERuntime.inspect("hammers", HAMMERS_RUNTIME)
    settings = MSESettings(runtime=runtime)
    assert MSESettings.from_dict(settings.to_dict()) == settings
    wrong = replace(runtime, wrapper_sha256="changed")
    with pytest.raises(ValueError, match="MSE runtime changed"):
        wrong.load()


def test_runtime_import_leaves_python_search_path_unchanged():
    if not (HAMMERS_RUNTIME / "libmse.so").is_file():
        pytest.skip("Provision the hammers native runtime")
    before = list(sys.path)
    MSERuntime.inspect("hammers", HAMMERS_RUNTIME).load()
    assert before == sys.path


def test_cannot_mix_native_libraries_in_one_worker(tmp_path, monkeypatch):
    monkeypatch.setattr("bhns_scatter.mse_interface.runtime._active_library", None)
    first, second = tmp_path / "first.so", tmp_path / "second.so"
    first.write_bytes(b"first")
    second.write_bytes(b"second")
    activate_library(first)
    activate_library(first)
    with pytest.raises(RuntimeError, match="fresh worker"):
        activate_library(second)


def test_prepare_refuses_source_or_shared_destinations(tmp_path):
    with pytest.raises(ValueError, match="Build destination must be inside"):
        prepare_runtime("hpreece", PROJECT / "mse")
    with pytest.raises(ValueError, match="Build destination must be inside"):
        prepare_runtime("hammers", tmp_path)


@pytest.mark.parametrize("variant,relative", [
    ("hpreece", "population-synthesis-eccentric-bhns/.runtimes/hpreece"),
    ("hammers", "hammers_mse"),
])
def test_selected_backend_short_triple_in_fresh_process(variant, relative):
    directory = PROJECT / relative
    if not (directory / "libmse.so").is_file():
        pytest.skip(f"Provision {variant} runtime to run this integration test")
    script = """
import json, sys
from pathlib import Path
from bhns_scatter.mse_interface.runtime import MSERuntime
from bhns_scatter.mse_interface.settings import MSESettings
from bhns_scatter.mse_interface.backend import MSEBackend
from bhns_scatter.sampling.phase_space import PhaseSpaceSampler
import numpy as np
runtime = MSERuntime.inspect(sys.argv[1], Path(sys.argv[2]))
ic = PhaseSpaceSampler().sample(np.random.default_rng(1)).initial_conditions
backend = MSEBackend(ic, MSESettings(runtime=runtime), 42)
try:
    snap = backend.evolve(1000)
    assert snap.error_code == 0 and len(snap.bodies) == 3 and len(snap.orbits) == 2
    assert Path(backend.code.lib._name).resolve() == Path(runtime.directory) / 'libmse.so'
    print(json.dumps({'variant': runtime.variant, 'time': snap.time}))
finally:
    backend.close()
"""
    result = subprocess.run([sys.executable, "-c", script, variant, str(directory)],
                            cwd=PROJECT, capture_output=True, text=True, check=True, timeout=60)
    data = json.loads(result.stdout.splitlines()[-1])
    assert data["variant"] == variant
    assert data["time"] == pytest.approx(1000)


@pytest.mark.parametrize("example", ["moemults_common", "moemults_sequential", "weighted"])
def test_configured_cli_generate_run_analyze(tmp_path, example):
    examples = REPOSITORY / "configs"
    spec = json.loads((examples / f"{example}.json").read_text())
    directory = (examples / spec["mse_runtime"]["directory"]).resolve()
    if not (directory / "libmse.so").is_file():
        pytest.skip(f"Provision runtime for {example}")
    spec["mse_runtime"]["directory"] = str(directory)
    if spec["sampling"].get("engine") == "moemults":
        spec["sampling"]["model"]["path"] = str(PROJECT / "MoeMults/best_fits.py")
    spec.update(n_cases=2, output=str(tmp_path / "workload"))
    spec["run_settings"] = {"mse": {"end_time": 100, "t_first": 10, "n_steps": 3,
                                   "wall_time_max_s": 10}}
    path = tmp_path / "config.json"
    path.write_text(json.dumps(spec))

    def cli(module, *args):
        return subprocess.run(
            [sys.executable, "-m", module, *args], cwd=PROJECT, capture_output=True,
            text=True, check=True, timeout=90,
        )

    generated = cli("bhns_scatter.workload.generate", "--config", str(path))
    metadata = json.loads(generated.stdout)
    assert metadata["configuration"]["run_settings"]["mse"]["runtime"]["variant"] == spec["mse_runtime"]["variant"]
    for case_id in range(2):
        cli("bhns_scatter.workload.run", "--workload", str(tmp_path / "workload"),
            "--out", str(tmp_path / "results"), "--case-id", str(case_id))
    summary = cli("bhns_scatter.analysis.rates", "--workload", str(tmp_path / "workload"),
                  "--results", str(tmp_path / "results"))
    estimate = json.loads(summary.stdout)
    assert estimate["n_cases"] == 2 and estimate["n_unresolved"] == 0
    assert (estimate["draw_probability"] is not None) == (example == "weighted")
