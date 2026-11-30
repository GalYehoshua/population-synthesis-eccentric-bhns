import pytest
import numpy as np

from bhns_scatter.mse_interface.backend import mse_available
from bhns_scatter.mse_interface.calibration import CalibrationResult, calibrate_single_star, main
from bhns_scatter.sampling.phase_space import EXPLORATION_METALLICITIES, default_distributions


def test_calibration_cli_selects_runtime(monkeypatch, tmp_path):
    runtime = object()
    seen = []
    monkeypatch.setattr(
        "bhns_scatter.mse_interface.calibration.MSERuntime.inspect",
        lambda variant, directory: runtime if (variant, directory) == ("hpreece", tmp_path) else None,
    )
    def calibrate(mass, metallicity, end_time, selected_runtime):
        seen.append(selected_runtime)
        return CalibrationResult(mass, metallicity, end_time, 13, 1.4)

    monkeypatch.setattr("bhns_scatter.mse_interface.calibration.calibrate_single_star", calibrate)
    main(["--masses", "10", "--metallicities", "0.03", "--out", str(tmp_path / "out.csv"),
          "--runtime-variant", "hpreece", "--runtime-directory", str(tmp_path)])
    assert seen == [runtime]


def test_calibration_cli_requires_both_runtime_options(tmp_path):
    with pytest.raises(SystemExit):
        main(["--masses", "10", "--metallicities", "0.03", "--out", str(tmp_path / "out.csv"),
              "--runtime-variant", "hpreece"])


@pytest.mark.parametrize(
    "mass, metallicity, end_time",
    [(0.0, 0.02, 1e8), (float("nan"), 0.02, 1e8),
     (12.0, 0.0, 1e8), (12.0, 0.031, 1e8), (12.0, 0.02, 0.0)],
)
def test_invalid_inputs(mass, metallicity, end_time):
    with pytest.raises(ValueError):
        calibrate_single_star(mass, metallicity, end_time)


@pytest.mark.skipif(not mse_available(), reason="MSE library not available")
@pytest.mark.parametrize(
    "mass, metallicity, stellar_type, remnant_mass",
    [(12.0, 0.02, 13, 1.462866), (22.0, 0.02, 14, 3.589104),
     (12.0, 0.03, 13, 1.455997), (22.0, 0.03, 14, 3.218031)],
)
def test_isolated_sse_calibration(mass, metallicity, stellar_type, remnant_mass):
    result = calibrate_single_star(mass, metallicity, end_time=1e8)
    assert result is not None
    assert result.stellar_type == stellar_type
    assert result.remnant_mass == pytest.approx(remnant_mass, abs=1e-4)
    assert result.initial_mass == mass
    assert result.metallicity == metallicity
    assert result.end_time == 1e8


@pytest.mark.skipif(not mse_available(), reason="MSE library not available")
def test_insufficient_evolution_time_is_not_a_remnant(caplog):
    assert calibrate_single_star(12.0, 0.03, end_time=1e4) is None
    assert "No NS/BH compact remnant" in caplog.text


@pytest.mark.skipif(not mse_available(), reason="MSE library not available")
@pytest.mark.parametrize("metallicity", EXPLORATION_METALLICITIES)
@pytest.mark.parametrize(
    "component, stellar_type, minimum, maximum, n",
    [("1", 14, 3.0, 3.3, 9), ("2", 13, 1.38, 1.44, 5), ("3", 13, 1.31, 1.45, 5)],
)
def test_default_progenitor_ranges_give_target_isolated_remnants(
    component, stellar_type, minimum, maximum, n, metallicity,
):
    if component == "1":
        minimum, maximum = {
            0.001: (13.54, 14.57), 0.01: (7.71, 8.38),
            0.02: (3.26, 4.48), 0.03: (3.0, 3.3),
        }[metallicity]
    elif component == "2":
        minimum, maximum = {
            0.001: (1.46, 1.56), 0.01: (1.40, 1.46),
            0.02: (1.38, 1.44), 0.03: (1.38, 1.44),
        }[metallicity]
    distributions = default_distributions(metallicity)
    masses = distributions[f"m{component}"]
    for mass in np.linspace(masses.low, masses.high, n):
        result = calibrate_single_star(float(mass), metallicity, end_time=1e8)
        assert result is not None
        assert result.stellar_type == stellar_type
        assert minimum < result.remnant_mass < maximum
