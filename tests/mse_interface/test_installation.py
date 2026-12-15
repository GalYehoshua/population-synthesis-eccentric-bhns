import importlib.metadata
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import pytest

from bhns_scatter.mse_interface.backend import load_mse, mse_available


def test_missing_installation_has_actionable_error(monkeypatch):
    def missing(name):
        raise ModuleNotFoundError("No module named mse", name="mse")

    monkeypatch.setattr("bhns_scatter.mse_interface.backend.importlib.import_module", missing)
    assert not mse_available()
    with pytest.raises(ModuleNotFoundError, match="pip install ./mse"):
        load_mse()


def test_missing_transitive_dependency_is_not_hidden(monkeypatch):
    def missing(name):
        raise ModuleNotFoundError("No module named numpy", name="numpy")

    monkeypatch.setattr("bhns_scatter.mse_interface.backend.importlib.import_module", missing)
    with pytest.raises(ModuleNotFoundError, match="numpy"):
        mse_available()


def test_rejects_namespace_or_unrelated_mse_package(monkeypatch):
    monkeypatch.setattr(
        "bhns_scatter.mse_interface.backend.importlib.import_module",
        lambda name: SimpleNamespace(),
    )
    with pytest.raises(ImportError, match="not the installed stellar-evolution API"):
        load_mse()


def test_import_does_not_change_python_search_path():
    if not mse_available():
        pytest.skip("Install the packaged MSE runtime")
    before = list(sys.path)
    load_mse()
    assert sys.path == before


def test_mse_installed_distribution_contains_api_and_library():
    if not mse_available():
        pytest.skip("Install the packaged MSE runtime")
    distribution = importlib.metadata.distribution("mse-stellar-evolution")
    mse = load_mse()
    assert Path(mse.__file__).resolve() == Path(
        distribution.locate_file("mse/__init__.py")
    ).resolve()
    assert Path(mse.__file__).with_name("libmse.so").is_file()


def test_installed_mse_runs_outside_checkout(tmp_path):
    if not mse_available():
        pytest.skip("Install the packaged MSE runtime")
    subprocess.run(
        [
            sys.executable, "-I", "-c",
            "import mse; "
            "code = mse.MSE(); "
            "code.add_particles([mse.Particle(is_binary=False, mass=11.0, metallicity=0.03, "
            "kick_distribution=0)]); "
            "code.include_flybys = False; "
            "code.evolve_model(1e8); "
            "assert code.error_code == 0; "
            "assert code.particles[0].stellar_type == 13; "
            "assert 1.38 < code.particles[0].mass < 1.44; "
            "code.reset()",
        ],
        cwd=tmp_path,
        check=True,
        capture_output=True,
        text=True,
    )
