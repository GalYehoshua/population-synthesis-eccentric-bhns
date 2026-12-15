"""Reproducible batches of cases, stored as ``<dir>/manifest.jsonl`` + ``<dir>/settings.json``."""

from __future__ import annotations

import json
import math
import struct
from dataclasses import asdict, dataclass, is_dataclass
from inspect import isfunction
from itertools import chain
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Iterable, Iterator, List, Sequence, Tuple

import numpy as np

from bhns_scatter.evolution.conditions import RunSettings
from bhns_scatter.sampling.phase_space import InitialConditionSampler, PhaseSpaceSampler, TripleInitialConditions
from bhns_scatter.sampling.companions import CompanionSampler
from bhns_scatter.sampling.population import MoeDiStefanoPopulation, PopulationSampler

MANIFEST = "manifest.jsonl"
SETTINGS = "settings.json"
INDEX = "manifest.idx"
SAMPLING = "sampling.json"
SCHEMA_VERSION = 1


@dataclass(frozen=True)
class Case:
    case_id: int
    random_seed: int  # passed to MSE: controls natal-kick draws
    n_attempts: int
    proposal_pdf: float | None
    initial_conditions: TripleInitialConditions
    sampling_mode: str = "popsyn"
    population_pdf: float | None = None

    def to_dict(self) -> dict:
        d = asdict(self)
        d["initial_conditions"] = self.initial_conditions.to_dict()
        return d

    @classmethod
    def from_dict(cls, d: dict) -> "Case":
        d = dict(d)
        d["initial_conditions"] = TripleInitialConditions.from_dict(d["initial_conditions"])
        return cls(**d)

    def validate_result(self, data: dict) -> None:
        if any(key not in data or data[key] != value for key, value in self.to_dict().items()):
            raise ValueError(f"Result does not match manifest case {self.case_id}")


def iter_workload(
    n_cases: int, sampler: InitialConditionSampler, base_seed: int = 0,
    *, mode: str = "popsyn", population: MoeDiStefanoPopulation | None = None,
    sampler_schedule: Sequence[InitialConditionSampler] | None = None,
) -> Iterator[Case]:
    """Constant-memory generation; case i depends only on (base_seed, i).

    PopSyn requires only sample(), never pdf(). Weighted mode requires a
    PhaseSpaceSampler proposal and an explicit population target.
    """
    if not isinstance(n_cases, int) or isinstance(n_cases, bool) or not 0 <= n_cases <= 2**31:
        raise ValueError("n_cases must be an integer in [0, 2**31] (unique MSE seed space)")
    if mode not in ("popsyn", "weighted"):
        raise ValueError("mode must be 'popsyn' or 'weighted'")
    if mode == "weighted":
        if (population is None or not isinstance(sampler, PhaseSpaceSampler)
                or sampler_schedule is not None):
            raise ValueError("Weighted mode needs a PhaseSpaceSampler and a population target")
        population.validate_proposal(sampler)
    elif population is not None:
        raise ValueError("For direct PopSyn use PopulationSampler(population), not a weighting target")
    schedule = tuple(sampler_schedule) if sampler_schedule is not None else (sampler,)
    if not schedule:
        raise ValueError("A sampler schedule must contain at least one sampler")
    seed_offset = int(np.random.SeedSequence(base_seed).generate_state(1)[0]) & 0x7FFFFFFF
    for case_id in range(n_cases):
        child = np.random.SeedSequence(base_seed, spawn_key=(case_id,))
        case_sampler = schedule[case_id % len(schedule)]
        result = case_sampler.sample(np.random.default_rng(child))
        q0 = None
        target = None
        if mode == "weighted":
            # The mode checks above narrow the concrete sampler/target at runtime.
            if not isinstance(sampler, PhaseSpaceSampler) or population is None:
                raise TypeError("Invalid weighted sampling configuration")
            q0 = sampler.proposal_pdf(result.initial_conditions)
            target = population.pdf(result.initial_conditions)
            if not math.isfinite(q0) or q0 <= 0.0 or not math.isfinite(target) or target < 0.0:
                raise ValueError("Invalid proposal or population density on a generated case")
        yield Case(
            case_id=case_id,
            random_seed=(seed_offset + case_id) & 0x7FFFFFFF,
            n_attempts=result.n_attempts,
            proposal_pdf=q0,
            initial_conditions=result.initial_conditions,
            sampling_mode=mode,
            population_pdf=target,
        )


def generate_workload(
    n_cases: int, sampler: InitialConditionSampler, base_seed: int = 0,
    *, mode: str = "popsyn", population: MoeDiStefanoPopulation | None = None,
    sampler_schedule: Sequence[InitialConditionSampler] | None = None,
) -> List[Case]:
    """In-memory convenience; use create_workload for large PopSyn batches."""
    return list(iter_workload(
        n_cases, sampler, base_seed, mode=mode, population=population,
        sampler_schedule=sampler_schedule,
    ))


def write_workload(
    directory, cases: Iterable[Case], settings: RunSettings, *, metadata: dict | None = None,
) -> None:
    """Stream JSONL and a fixed-width byte-offset index, with batch normalization."""
    iterator = iter(cases)
    first = next(iterator, None)
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    if any((directory / name).exists() for name in (MANIFEST, INDEX, SETTINGS, SAMPLING)):
        raise FileExistsError(f"Workload already exists at {directory}; choose a new directory")
    n_cases = 0
    n_attempts = 0
    mode = None
    ordered_cases = chain((first,), iterator) if first is not None else ()
    with (directory / MANIFEST).open("wb") as stream, (directory / INDEX).open("wb") as index:
        for case in ordered_cases:
            if case.case_id != n_cases:
                raise ValueError("Workload case IDs must be contiguous and start at zero")
            if case.sampling_mode not in ("popsyn", "weighted") or case.n_attempts < 1:
                raise ValueError("Invalid case sampling mode or attempt count")
            if mode is not None and case.sampling_mode != mode:
                raise ValueError("Cannot mix sampling modes in one workload")
            if case.sampling_mode == "weighted":
                if (case.proposal_pdf is None or case.population_pdf is None
                        or not math.isfinite(case.proposal_pdf) or case.proposal_pdf <= 0.0
                        or not math.isfinite(case.population_pdf) or case.population_pdf < 0.0):
                    raise ValueError("Weighted cases need finite, valid population/proposal densities")
            mode = case.sampling_mode
            index.write(struct.pack("<Q", stream.tell()))
            stream.write((json.dumps(case.to_dict(), allow_nan=False) + "\n").encode("utf-8"))
            n_cases += 1
            n_attempts += case.n_attempts
    info = dict(metadata or {})
    if mode is not None and "mode" in info and info["mode"] != mode:
        raise ValueError("Sampling metadata and cases disagree on mode")
    info.update(
        schema_version=SCHEMA_VERSION, mode=mode or info.get("mode", "popsyn"),
        n_cases=n_cases, n_attempts=n_attempts,
        sampling_acceptance=n_cases / n_attempts if n_attempts else None,
    )
    (directory / SETTINGS).write_text(json.dumps(settings.to_dict(), indent=2, allow_nan=False))
    (directory / SAMPLING).write_text(json.dumps(info, indent=2, allow_nan=False))


def _describe_sampler(sampler: InitialConditionSampler) -> dict:
    if isinstance(sampler, CompanionSampler):
        return sampler.describe()
    if isinstance(sampler, PopulationSampler):
        description = {"type": "population", "population": sampler.population.describe(),
                       "max_attempts": sampler.max_attempts}
        if sampler.filters:
            description["filters"] = _describe_filters(sampler.filters)
        return description
    if not isinstance(sampler, PhaseSpaceSampler):
        raise TypeError("Sampler needs an explicit provenance serializer")
    distributions = {}
    for name, distribution in sampler.distributions.items():
        if not is_dataclass(distribution) or isinstance(distribution, type):
            raise TypeError(f"Distribution {name} needs a dataclass specification for provenance")
        distributions[name] = {"type": type(distribution).__name__, **asdict(distribution)}
    return {
        "type": "phase_space", "distributions": distributions,
        "filters": _describe_filters(sampler.filters),
        "max_attempts": sampler.max_attempts,
    }


def _describe_filters(configured_filters) -> list[dict]:
    filters = []
    for filt in configured_filters:
        if is_dataclass(filt) and not isinstance(filt, type):
            filters.append({"type": f"{type(filt).__module__}.{type(filt).__qualname__}",
                            "parameters": asdict(filt)})
        elif isfunction(filt) and filt.__closure__ is None and filt.__name__ != "<lambda>":
            filters.append({"type": f"{filt.__module__}.{filt.__qualname__}"})
        else:
            raise TypeError("Workload filters need a module-level function or dataclass with explicit parameters")
    return filters


def create_workload(
    directory, n_cases: int, sampler: InitialConditionSampler,
    settings: RunSettings, *, mode: str = "popsyn",
    population: MoeDiStefanoPopulation | None = None, base_seed: int = 0,
    configuration: dict | None = None,
    sampler_schedule: Sequence[InitialConditionSampler] | None = None,
) -> dict:
    """One entry point for weighted proposals and density-free PopSyn."""
    directory = Path(directory)
    if directory.exists():
        if not directory.is_dir() or any(directory.iterdir()):
            raise FileExistsError(f"Workload already exists at {directory}; choose a new directory")
    directory.parent.mkdir(parents=True, exist_ok=True)
    schedule = tuple(sampler_schedule) if sampler_schedule is not None else None
    if schedule is not None:
        if not schedule:
            raise ValueError("A sampler schedule must contain at least one sampler")
        descriptions = [_describe_sampler(item) for item in schedule]
        sampler_description = {
            "type": "round_robin",
            "samplers": descriptions,
            "case_id_policy": "samplers[case_id % len(samplers)]",
        }
    else:
        sampler_description = _describe_sampler(sampler)
    metadata = {
        "mode": mode, "base_seed": base_seed, "sampler": sampler_description,
        "population": population.describe() if population is not None else None,
    }
    if configuration is not None:
        metadata["configuration"] = configuration
    with TemporaryDirectory(prefix=f".{directory.name}.generating-", dir=directory.parent) as temporary:
        staging = Path(temporary)
        write_workload(
            staging, iter_workload(
                n_cases, sampler, base_seed, mode=mode, population=population,
                sampler_schedule=schedule,
            ),
            settings, metadata=metadata,
        )
        if directory.exists():
            try:
                directory.rmdir()
            except OSError as exc:
                raise FileExistsError(
                    f"Workload was created or modified concurrently at {directory}",
                ) from exc
        staging.replace(directory)
    return read_sampling_metadata(directory)


def read_sampling_metadata(directory) -> dict:
    info = json.loads((Path(directory) / SAMPLING).read_text())
    if info["schema_version"] != SCHEMA_VERSION:
        raise ValueError("Unsupported workload schema; regenerate this workload")
    if info["mode"] not in ("popsyn", "weighted"):
        raise ValueError("Invalid workload sampling mode")
    return info


def iter_cases(directory) -> Iterator[Case]:
    read_sampling_metadata(directory)
    with (Path(directory) / MANIFEST).open() as stream:
        for line in stream:
            yield Case.from_dict(json.loads(line))


def read_workload_case(directory, case_id: int) -> Tuple[Case, RunSettings]:
    directory = Path(directory)
    info = read_sampling_metadata(directory)
    if not 0 <= case_id < info["n_cases"]:
        raise IndexError(f"Case {case_id} outside workload of size {info['n_cases']}")
    with (directory / INDEX).open("rb") as index:
        index.seek(8 * case_id)
        encoded_offset = index.read(8)
    if len(encoded_offset) != 8:
        raise ValueError("Truncated workload index")
    offset, = struct.unpack("<Q", encoded_offset)
    with (directory / MANIFEST).open("rb") as stream:
        stream.seek(offset)
        case = Case.from_dict(json.loads(stream.readline()))
    if case.case_id != case_id or case.sampling_mode != info["mode"]:
        raise ValueError("Workload index or mode does not match manifest")
    settings = read_run_settings(directory)
    return case, settings


def read_run_settings(directory) -> RunSettings:
    return RunSettings.from_dict(json.loads((Path(directory) / SETTINGS).read_text()))


def read_workload(directory) -> Tuple[List[Case], RunSettings]:
    directory = Path(directory)
    cases = list(iter_cases(directory))
    settings = read_run_settings(directory)
    return cases, settings
