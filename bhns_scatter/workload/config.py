"""Strict JSON configuration for the existing workload pipeline."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, fields, replace
from pathlib import Path

from bhns_scatter import constants as c
from bhns_scatter.evolution.conditions import RunSettings
from bhns_scatter.mse_interface.runtime import MSERuntime
from bhns_scatter.mse_interface.settings import MSESettings
from bhns_scatter.sampling.companions import (
    CompanionSampler, EmpiricalCompanions, MoeMultsCompanions, TripleLimits, default_angles,
)
from bhns_scatter.sampling.distributions import (
    Distribution, Fixed, IsotropicInclination, LogUniform, PowerLaw, Uniform, make_distribution,
)
from bhns_scatter.sampling.phase_space import (
    InitialConditionSampler, PhaseSpaceSampler, default_distributions, dynamically_stable,
)
from bhns_scatter.sampling.population import MoeDiStefanoPopulation, PopulationSampler
from bhns_scatter.workload.manifest import _describe_sampler, create_workload

_PROJECT = Path(__file__).resolve().parents[3]


def _object(value, context: str) -> dict:
    if not isinstance(value, dict):
        raise ValueError(f"{context} must be an object")
    return value


def _keys(data: dict, allowed: set[str], context: str) -> None:
    unknown = set(data) - allowed
    if unknown:
        raise ValueError(f"Unknown {context} keys: {sorted(unknown)}")


def _integer(value, name: str, low: int, high: int | None = None) -> int:
    if (not isinstance(value, int) or isinstance(value, bool) or value < low
            or (high is not None and value > high)):
        raise ValueError(f"{name} must be an integer >= {low}" + (f" and <= {high}" if high else ""))
    return value


def _path(value, base: Path, context: str) -> Path:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{context} must be a nonempty path string")
    return (base / value).resolve()


def _distribution(spec, name: str) -> Distribution:
    spec = _object(spec, name)
    if "type" not in spec:
        raise ValueError(f"{name} requires a distribution type")
    for key, value in spec.items():
        if key != "type" and (isinstance(value, bool) or not isinstance(value, (int, float))
                              or not math.isfinite(value)):
            raise ValueError(f"{name}.{key} must be a finite number")
    try:
        return make_distribution(spec)
    except (TypeError, KeyError) as exc:
        raise ValueError(f"Invalid distribution {name}: {exc}") from exc


def _bounds(dist: Distribution) -> tuple[float, float]:
    if isinstance(dist, Fixed):
        return dist.value, dist.value
    if isinstance(dist, (Uniform, LogUniform, PowerLaw, IsotropicInclination)):
        return dist.low, dist.high
    raise TypeError("Distribution must declare its support")


def _population(spec: dict) -> MoeDiStefanoPopulation:
    spec = _object(spec, "population")
    _keys(spec, {f.name for f in fields(MoeDiStefanoPopulation)}, "population")
    _finite_numbers({key: value for key, value in spec.items()
                     if key != "triple_fraction" or value is not None}, "population")
    return MoeDiStefanoPopulation(**spec)


def _finite_numbers(data: dict, context: str) -> None:
    for name, value in data.items():
        if (isinstance(value, bool) or not isinstance(value, (int, float))
                or not math.isfinite(value)):
            raise ValueError(f"{context}.{name} must be a finite number")


def _run_settings(spec: dict) -> RunSettings:
    spec = dict(_object(spec, "run_settings"))
    _keys(spec, {f.name for f in fields(RunSettings)}, "run_settings")
    mse = dict(_object(spec.pop("mse", {}), "run_settings.mse"))
    _keys(mse, {f.name for f in fields(MSESettings)} - {"runtime"}, "run_settings.mse")
    defaults = RunSettings().to_dict()
    for name, value in spec.items():
        if name in ("bhns_eccentricity_threshold", "compact_checkpoint_interval_yr"):
            if value is not None:
                _finite_numbers({name: value}, "run_settings")
            continue
        if name == "event_aware_mergers":
            if not isinstance(value, bool):
                raise ValueError("run_settings.event_aware_mergers must be boolean")
            continue
        default = defaults[name]
        if isinstance(default, bool):
            if not isinstance(value, bool):
                raise ValueError(f"run_settings.{name} must be boolean")
        elif isinstance(default, str):
            if not isinstance(value, str):
                raise ValueError(f"run_settings.{name} must be a string")
        elif name == "zlk_window":
            TripleLimits(mutual_inclination=value)
        else:
            _finite_numbers({name: value}, "run_settings")
    mse_defaults = MSESettings().to_dict()
    for name, value in mse.items():
        default = mse_defaults[name]
        if isinstance(default, bool):
            if not isinstance(value, bool):
                raise ValueError(f"run_settings.mse.{name} must be boolean")
        elif isinstance(default, int):
            if not isinstance(value, int) or isinstance(value, bool):
                raise ValueError(f"run_settings.mse.{name} must be an integer")
        else:
            _finite_numbers({name: value}, "run_settings.mse")
    defaults.update(spec)
    defaults["mse"].update(mse)
    settings = RunSettings.from_dict(defaults)
    ms = settings.mse
    if (not 0 < ms.t_first < ms.end_time or ms.n_steps < 2 or ms.wall_time_max_s <= 0
            or min(ms.kick_sigma_NS_km_s, ms.kick_sigma_BH_km_s) < 0
            or ms.compact_collision_radius_factor <= 0):
        raise ValueError("Invalid MSE times, step count, kick widths or collision factor")
    if settings.ns_radius_km <= 0 or not 0 <= settings.circular_merger_e_max < 1:
        raise ValueError("Invalid NS radius or merger eccentricity boundary")
    return settings


def _sampler(spec: dict) -> InitialConditionSampler:
    spec = _object(spec, "sampling")
    _keys(spec, {"engine", "primary", "construction", "metallicity", "model",
                 "limits", "distributions", "max_attempts"}, "sampling")
    engine = spec.get("engine", "phase_space")
    if engine not in ("phase_space", "population", "empirical_companions", "moemults"):
        raise ValueError(f"Unknown sampling engine: {engine!r}")
    construction = spec.get("construction", "common_primary")
    if engine in ("phase_space", "population") and construction != "common_primary":
        raise ValueError("Sequential construction requires a conditional companion engine")
    limit_spec = dict(_object(spec.get("limits", {}), "sampling.limits"))
    _keys(limit_spec, {f.name for f in fields(TripleLimits)} - {"construction"}, "sampling.limits")
    limits = TripleLimits(**limit_spec, construction=construction)
    max_attempts = _integer(spec.get("max_attempts", c.DEFAULT_MAX_ATTEMPTS), "max_attempts", 1)
    metallicity = spec.get("metallicity", c.DEFAULT_METALLICITY)
    _finite_numbers({"metallicity": metallicity}, "sampling")
    if metallicity is None or not c.SSE_METALLICITY_MIN <= metallicity <= c.SSE_METALLICITY_MAX:
        raise ValueError("SSE metallicity must be in [0.0001, 0.03]")
    distributions = {name: _distribution(value, f"sampling.distributions.{name}")
                     for name, value in _object(spec.get("distributions", {}), "distributions").items()}
    primary = _distribution(spec.get("primary", {
        "type": "power_law", "low": c.DEFAULT_PRIMARY_MASS_MIN,
        "high": c.DEFAULT_PRIMARY_MASS_MAX, "slope": c.DEFAULT_PRIMARY_POWER_LAW_SLOPE,
    }), "sampling.primary")
    low, high = _bounds(primary)
    if not c.SSE_MASS_MIN <= low <= high <= c.SSE_MASS_MAX:
        raise ValueError("Primary support must lie in SSE's [0.1, 100] solar masses")
    model = _object(spec.get("model", {}), "sampling.model")
    if engine == "phase_space":
        if model:
            raise ValueError("phase_space has distributions, not companion model parameters")
        if "m1" in distributions and "primary" in spec:
            raise ValueError("Specify primary or distributions.m1, not both")
        if any(name in distributions for name in ("z1", "z2", "z3")):
            raise ValueError("Use sampling.metallicity for a common fixed metallicity")
        configured = default_distributions(metallicity)
        configured.update(distributions)
        if "primary" in spec:
            configured["m1"] = primary
        # PhaseSpaceSampler handles q_in as an alternative to m2, not alongside it.
        if "q_in" in distributions:
            if "m2" in distributions:
                raise ValueError("Specify m2 or q_in, not both")
            del configured["m2"]
        filters = (dynamically_stable, limits) if limit_spec else (dynamically_stable,)
        sampler = PhaseSpaceSampler(distributions=configured, filters=filters, max_attempts=max_attempts)
        for name, dist in sampler.distributions.items():
            lo, hi = _bounds(dist)
            if name in ("m1", "m2", "m3") and not c.SSE_MASS_MIN <= lo <= hi <= c.SSE_MASS_MAX:
                raise ValueError(f"{name} exceeds SSE mass support")
            if name in ("e_in", "e_out", "chi_bh") and not (0 <= lo < 1 and hi <= 1):
                raise ValueError(f"{name} draws must be in [0, 1)")
            if name in ("i_in", "i_out") and not 0 <= lo <= hi <= math.pi:
                raise ValueError(f"{name} support must be in [0, pi]")
            if name in ("a_in", "a_ratio") and lo <= (1 if name == "a_ratio" else 0):
                raise ValueError(f"Invalid {name} support")
        return sampler
    if engine == "population":
        if distributions:
            raise ValueError("population uses its existing model parameters, not distribution overrides")
        parameters = dict(model)
        if "metallicity" in parameters:
            raise ValueError("Use sampling.metallicity, not model.metallicity")
        parameters["metallicity"] = metallicity
        if "primary" in spec:
            if not isinstance(primary, PowerLaw):
                raise ValueError("Legacy population needs a power-law primary; use empirical_companions for fixed m1")
            if any(name in parameters for name in ("primary_min", "primary_max", "primary_slope")):
                raise ValueError("Specify primary or model primary parameters, not both")
            parameters.update(primary_min=low, primary_max=high, primary_slope=primary.slope)
        return PopulationSampler(_population(parameters), max_attempts, (limits,) if limit_spec else ())
    angles = default_angles()
    _keys(distributions, set(angles), "companion angle/spin distributions")
    angles.update(distributions)
    for name, dist in angles.items():
        lo, hi = _bounds(dist)
        if name == "chi_bh" and not (0 <= lo < 1 and hi <= 1):
            raise ValueError("chi_bh draws must be in [0, 1)")
        if name in ("i_in", "i_out") and not 0 <= lo <= hi <= math.pi:
            raise ValueError("Inclination support must be in [0, pi]")
    if engine == "empirical_companions":
        _keys(model, {"log_period_min", "log_period_max"}, "empirical companion model")
        _finite_numbers(model, "sampling.model")
        companion_engine = EmpiricalCompanions(**model)
    else:
        _keys(model, {"path", "max_period_days", "q_min"}, "MoeMults model")
        _finite_numbers({name: value for name, value in model.items() if name != "path"}, "sampling.model")
        companion_engine = MoeMultsCompanions(**model)
    if not companion_engine.reference_min <= low <= high <= companion_engine.reference_max:
        raise ValueError("Primary support exceeds the selected companion engine's reference support")
    native_min = (10**companion_engine.log_period_min if isinstance(companion_engine, EmpiricalCompanions)
                  else 10**c.MOEMULTS_LOG_PERIOD_MIN)
    native_max = 10**companion_engine.log_period_max if isinstance(companion_engine, EmpiricalCompanions) else companion_engine.max_period_days
    for name in ("inner_period_days", "outer_period_days"):
        interval = getattr(limits, name)
        if interval is not None and (interval[1] < native_min or interval[0] > native_max):
            raise ValueError(f"{name} has no overlap with engine period support")
    if (limits.inner_period_days is not None and limits.outer_period_days is not None
            and limits.inner_period_days[0] >= limits.outer_period_days[1]):
        raise ValueError("Period cuts cannot form an inner/outer hierarchy")
    native_q_min = c.EMPIRICAL_Q_MIN if isinstance(companion_engine, EmpiricalCompanions) else companion_engine.q_min
    for name in ("q_inner", "q_outer_reference"):
        interval = getattr(limits, name)
        if interval is not None and interval[1] < native_q_min:
            raise ValueError(f"{name} has no overlap with engine mass-ratio support")
    for name in ("m1", "m2", "m3"):
        interval = getattr(limits, name)
        support = (low, high) if name == "m1" else (c.SSE_MASS_MIN, c.SSE_MASS_MAX)
        if interval is not None and (interval[1] < support[0] or interval[0] > support[1]):
            raise ValueError(f"{name} selection has no overlap with stellar mass support")
    if construction == "sequential_inner_mass":
        if low * (1 + native_q_min) > companion_engine.reference_max:
            raise ValueError("No supported composite reference mass for sequential construction")
    return CompanionSampler(primary, companion_engine, construction, metallicity, limits, angles, max_attempts)


@dataclass(frozen=True)
class WorkflowConfig:
    output: Path
    n_cases: int
    base_seed: int
    mode: str
    sampler: InitialConditionSampler
    settings: RunSettings
    population: MoeDiStefanoPopulation | None
    sampler_schedule: tuple[InitialConditionSampler, ...] | None = None

    def describe(self) -> dict:
        if self.sampler_schedule is None:
            sampling = _describe_sampler(self.sampler)
        else:
            sampling = {
                "type": "round_robin",
                "samplers": [_describe_sampler(sampler) for sampler in self.sampler_schedule],
                "case_id_policy": "samplers[case_id % len(samplers)]",
            }
        return {
            "schema_version": 1, "output": str(self.output), "n_cases": self.n_cases,
            "base_seed": self.base_seed, "mode": self.mode,
            "sampling": sampling, "run_settings": self.settings.to_dict(),
            "population": self.population.describe() if self.population is not None else None,
        }

    def generate(self) -> dict:
        return create_workload(
            self.output, self.n_cases, self.sampler, self.settings, mode=self.mode,
            population=self.population, base_seed=self.base_seed, configuration=self.describe(),
            sampler_schedule=self.sampler_schedule,
        )


def _unique_object(pairs) -> dict:
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate JSON key: {key}")
        result[key] = value
    return result


def _invalid_constant(value: str):
    raise ValueError(f"Nonfinite JSON number: {value}")


def read_config(path: str | Path) -> WorkflowConfig:
    path = Path(path).resolve()
    data = _object(json.loads(path.read_text(), object_pairs_hook=_unique_object,
                              parse_constant=_invalid_constant), "configuration")
    _keys(data, {"schema_version", "output", "n_cases", "base_seed", "mode", "mse_runtime",
                 "sampling", "run_settings", "population"}, "configuration")
    if type(data.get("schema_version")) is not int or data["schema_version"] != 1:
        raise ValueError("Configuration requires schema_version=1")
    if "output" not in data or "n_cases" not in data:
        raise ValueError("Configuration requires output and n_cases")
    output = _path(data["output"], path.parent, "output")
    n_cases = _integer(data["n_cases"], "n_cases", 1, 2**31)
    base_seed = _integer(data.get("base_seed", 0), "base_seed", 0)
    mode = data.get("mode", "popsyn")
    if mode not in ("popsyn", "weighted"):
        raise ValueError("mode must be popsyn or weighted")
    sampling = dict(_object(data.get("sampling", {}), "sampling"))
    metallicities = sampling.pop("metallicities", None)
    if metallicities is not None:
        if "metallicity" in sampling:
            raise ValueError("Specify sampling.metallicity or sampling.metallicities, not both")
        if not isinstance(metallicities, list) or not metallicities:
            raise ValueError("sampling.metallicities must be a nonempty list of distinct values")
        _finite_numbers({f"metallicity[{i}]": value for i, value in enumerate(metallicities)},
                        "sampling")
        if len(set(metallicities)) != len(metallicities):
            raise ValueError("sampling.metallicities must be a nonempty list of distinct values")
        if any(not c.SSE_METALLICITY_MIN <= value <= c.SSE_METALLICITY_MAX
               for value in metallicities):
            raise ValueError("SSE metallicities must be in [0.0001, 0.03]")
    if mode == "weighted" and sampling.get("engine", "phase_space") != "phase_space":
        raise ValueError("Weighted mode requires phase_space and the existing population target; "
                         "conditional companion engines have no validated weighting density")
    if mode == "weighted" and "population" not in data:
        raise ValueError("Weighted mode requires an explicit population target")
    if mode != "weighted" and "population" in data:
        raise ValueError("population is a weighted target; use sampling.engine=population for direct draws")
    if sampling.get("engine") == "moemults":
        model = dict(_object(sampling.get("model", {}), "sampling.model"))
        model["path"] = str(_path(model.get("path", str(_PROJECT / "MoeMults/best_fits.py")),
                                  path.parent, "MoeMults path"))
        sampling["model"] = model
    if metallicities is None:
        sampler = _sampler(sampling)
        sampler_schedule = None
    else:
        if mode == "weighted":
            raise ValueError("Weighted mode requires one sampler; metallicity schedules are PopSyn-only")
        sampler_schedule = tuple(
            _sampler({**sampling, "metallicity": metallicity})
            for metallicity in metallicities
        )
        sampler = sampler_schedule[0]
    population = _population(data["population"]) if mode == "weighted" else None
    if population is not None:
        if not isinstance(sampler, PhaseSpaceSampler):
            raise TypeError("Invalid weighted sampler")
        population.validate_proposal(sampler)
    settings = _run_settings(data.get("run_settings", {}))
    runtime_spec = _object(data.get("mse_runtime", {}), "mse_runtime")
    _keys(runtime_spec, {"variant", "directory"}, "mse_runtime")
    variant = runtime_spec.get("variant", "hpreece")
    if variant not in ("hpreece", "hammers"):
        raise ValueError("MSE variant must be hpreece or hammers")
    default_directory = _PROJECT / ("mse" if variant == "hpreece" else "hammers_mse")
    directory = _path(runtime_spec.get("directory", str(default_directory)), path.parent, "MSE directory")
    runtime = MSERuntime.inspect(variant, directory)
    settings = replace(settings, mse=replace(settings.mse, runtime=runtime))
    return WorkflowConfig(
        output, n_cases, base_seed, mode, sampler, settings, population, sampler_schedule,
    )
