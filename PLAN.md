# BH–NS scattering rates with MSE: plan

## Separate code and generated data

- Keep code, tests, documentation and editable configurations in
  `code/population-synthesis-eccentric-bhns/`.
- Store generated workloads and results separately under the sibling
  `code/experiments/workloads/` and `results/` directories.
- Point example configs, Makefile defaults, notebook input/output paths and
  usage documentation at the new location. Existing run metadata retains its
  original generation path as historical provenance.
- The directory/package migration is implemented: importable Python code lives
  under `bhns_scatter/`; Makefile defaults, configurations, notebooks and user
  documentation use `configs/`, `.runtimes/`, `tests/`, `notebooks/` and sibling
  `experiments/` paths. Native execution uses Linux/POSIX locking and tooling.
- Platform awareness is explicit:
  - Linux is the native production and validation environment for MSE builds
    and Nyx. Do not
    copy a Linux `libmse.so` into a Windows process or treat the Windows
    artifact-independent result as native-physics validation.
  - Runtime provenance must record the platform, compiler/toolchain and MSE
    wrapper/library fingerprints. A one-case end-to-end run is required on the
    target platform before campaign calibration.
- Keep two deliberate names:
  - project/repository directory and distribution:
    `population-synthesis-eccentric-bhns`;
  - Python import package: `bhns_scatter`.
  A shorter import namespace is normal and avoids renaming every internal import
  merely because the checkout has a descriptive hyphenated directory name.
- The names are bridged with explicit Python packaging, not `PYTHONPATH`,
  directory symlinks or `sys.path` mutation. Importable source and
  `__init__.py` live in `bhns_scatter/`; configs, docs, notebooks, tests and
  build/runtime files remain around it. `pyproject.toml` provides the editable
  install and package discovery.
  Commands then use the stable `python -m bhns_scatter...` namespace regardless
  of the checkout directory name.
- Validate the migrated runs, path overrides, and a small end-to-end workflow
  without overwriting existing data.

## Configuration workflow implementation plan

The configuration workflow adds to the existing pipeline; it does not replace
the Python APIs or change the existing weighted target.

1. Write this plan and the configuration/construction documentation first.
2. Add strict, versioned JSON configuration and a workload-generation CLI,
   reusing `make_distribution`, `RunSettings`, and indexed workload creation.
3. Offer the existing phase-space and empirical population samplers and actual
   MoeMults as distinct engines. Add conditional companion sampling with:
   - `common_primary`: both companions reference m1; order complete records by
     period before assigning inner/outer roles;
   - `sequential_inner_mass`: m2 references m1, then m3 references m1+m2;
     reject invalid hierarchy instead of swapping the roles.
4. Configure model support separately from selection cuts. Include period and
   mass-ratio windows and optional strict `m3 < m1` (enabled in examples).
   Recompute semimajor axes from periods with the hierarchical enclosed masses.
   Both prescriptions create a complete triple at t=0, not delayed capture.
5. Select and verify hpreece (default source: `../mse`) or hammers
   (`../hammers_mse`), with one native implementation per worker. Preserve the
   existing installed-MSE Python API when no explicit runtime is selected.
   Explicit selections must not mutate `sys.path`, compile at runtime, or
   silently substitute an installed library. Require a prebuilt adjacent
   `libmse.so` and record wrapper/library fingerprints.
   During phase-space exploration, use MA01 (`dynamical_instability_criterion=0`)
   for all production and comparison runs. Defer arm 3, hpreece's optional MLP
   stability classifier (`dynamical_instability_criterion=4`), until the target
   phase space and outcome definition are established; then run it as an explicit
   sensitivity arm rather than mixing it into the MA01 baseline.
6. Persist resolved configuration, sampler/construction versions, mass-reference
   conventions, cuts, seed policy, attempt semantics, and MSE identity. Validate
   these on execution and cached-result reuse. Keep streaming/indexed access.
7. Test both constructions, actual MoeMults, config validation, backend identity,
   repeatability, rejection accounting, and the unchanged weighted workflow.

New conditional companion experiments report outcomes among accepted configured
triples, not yields per all parent systems. MoeMults's companion cap is not an
exactly-two occurrence probability. Unsupported weighted configurations must
fail explicitly; existing weighted mode remains supported. Composite reference
masses outside the declared empirical support are rejected, not clamped.

All implementation, tests, examples, and documentation stay under
`population-synthesis-eccentric-bhns/`. Higher-multiple evolution, delayed assembly, new remnant/kick
physics, and new absolute-rate normalization are outside this change. The
construction interface should avoid baking in a particular mass reference, but
the evolved initial conditions remain triples.

Repository preflight found that neither `../mse` nor `../hammers_mse` currently
has an adjacent native library or packaging metadata. Do not equate an installed
`mse` distribution with either checkout without verifying its source. Prepare an
isolated hpreece or hammers runtime under `.runtimes/<variant>` without changing
either external checkout.

The workflow is implemented. See [configuration usage](doc/configuration.md),
[common-primary example](configs/moemults_common.json),
[sequential example](configs/moemults_sequential.json), and
[unchanged weighted-model example](configs/weighted.json).

Post-migration packaging was verified on Python 3.14: `pip check` reports no
broken requirements and the editable import resolves to the new
`bhns_scatter/` source directory.

### WSL native-runtime validation

Ubuntu on WSL 2 with Python 3.14.4, GCC/G++ 15.2 and gfortran 15.2 built the
hpreece runtime successfully. The isolated runtime is at WSL path
`/root/PopSyn/code/population-synthesis-eccentric-bhns/.runtimes/hpreece`.
Its wrapper SHA-256 is
`0d3ae8a3c806a390b0c6f5696de42c9982e9b78a017af4fe8bf59ab3a8d15fc2`
and native-library SHA-256 is
`67a6418bf7a8fa15faf5988e8a6926d9350af3c3f31298d15355947baff9c19f`.

The WSL Linux suite completed with 338 passing and 32 skipped tests. The
remaining skips require an additional hammers runtime or a separately packaged
installed MSE distribution. A real hpreece E2E case from
`moemults_bhns_diagnostic` completed with an `early_merger` at simulation time
606.36 yr and wall time about 0.18 s.

### Loop versus direct-MSE performance

`bhns_scatter.workload.benchmark` runs one workload case in a fresh process:

- `--mode loop` executes the production checkpoint/stop/check logic;
- `--mode direct` calls `MSEBackend.evolve(end_time)` once and records the
  resulting event flags, but intentionally does not classify or assign events
  incrementally.

On the 10 diagnostic ICs, the first production-loop batch took 338.20 s total,
including one 260 s process timeout. A direct-MSE diagnostic run took 602.34 s
total. Individual cases were mixed, and repeated N-body runs showed material
runtime variation with the same physical inputs. Direct case 1 hit the 260 s
limit where every observed loop run stopped in a much shorter time. Treat these
numbers as a coarse profile, not a stable speedup factor. More importantly,
direct evolution continues after events that the pipeline would classify and
cannot perform formation-time BH-spin assignment, checkpoint eccentricity stops,
compact-triple ZLK checks or event-aware early classification. Keep the
production loop. Post-process direct logs only as a diagnostic, never as the
campaign execution path.

### Evolution end-time calibration

All nine cases that completed at \(10^{10}\) yr terminated by about
\(8.68\times10^6\) yr. Repeating those ICs at \(10^8\) yr with approximately
333 geometric checkpoints per decade preserved all outcome classes; reported
stop times changed only with the checkpoint sequence. At \(10^7\) yr one of the
nine cases changed from `disrupted` to `early_merger`, demonstrating sensitivity
to the altered checkpoint path. Case 3 timed out at 260 s before the result
could be classified in either long-horizon mode.

Use \(10^8\) yr and proportionally reduced `n_steps` only for this early
diagnostic phase space. Keep \(10^{10}\) yr as the production baseline until a
sample of surviving compact triples is available: the current diagnostic
contains no compact-triple/BH-spin-assignment event, so it cannot calibrate the
late ZLK/GW tail. Fix the logarithmic checkpoint density independently of the
horizon before comparing run times or changing `n_steps`; changing the horizon
and checkpoint grid can alter a chaotic trajectory.

The local MSE checkout identities used for the comparison are hpreece commit
`4eebdf11899222f4e0afc4293557c234a0e6602b` and hammers commit
`50955966f10f3da40726e77894fd6669f71661ab`. Runtime preparation currently
records source directory plus wrapper/library SHA-256 fingerprints; preserve
those checks and add the exact Git commit/clean-state identity before a
production campaign.

## Setup

```bash
cd PopSyn/code/population-synthesis-eccentric-bhns
python3.14 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/pip install -e .
.venv/bin/python -m pytest tests
```

Run installation from the `population-synthesis-eccentric-bhns/` project
directory. Python 3.14 is the preferred baseline; 3.11-3.14 are supported,
while 3.15 is excluded because the NumPy < 2.4/MoeMults compatibility constraint
does not have a wheel-based installation on 3.15. Use an editable install during development; the filesystem
checkout name and `bhns_scatter` import name then no longer need to match.
Requirements include Numba for actual
MoeMults and NumPy < 2.4 because the unmodified external source uses `np.trapz`.
MSE is provisioned separately, not fetched as an unrelated PyPI `mse` package.
Building requires `make`, GCC/G++ and gfortran. Native runtime libraries
(including libgfortran and libstdc++) must be present on execution nodes.

For the configuration workflow, explicitly prepare hpreece without modifying
the source checkout, then generate a workload:

```bash
.venv/bin/python -m bhns_scatter.mse_interface.prepare \
  --variant hpreece --destination .runtimes/hpreece
.venv/bin/python -m bhns_scatter.workload.generate \
  --config configs/moemults_common.json
```

Preparation refuses to overwrite an existing destination; use a new directory
after source changes and update the configuration. Build hammers into a separate
isolated runtime with `--variant hammers`. Generation and workers never compile
or fall back to another MSE.
The older Python API continues to use installed `import mse` when no runtime
is explicitly supplied. Neither route changes `sys.path`.

## Code layout (tests mirror the tree under `population-synthesis-eccentric-bhns/tests/`)

| Module | Role | Status |
|---|---|---|
| `sampling/distributions.py` | `Uniform`, `LogUniform`, `Fixed`, `PowerLaw`, `IsotropicInclination` (+ `pdf` for re-weighting) | done |
| `sampling/phase_space.py` | `TripleInitialConditions` (incl. `bh_spin`), `PhaseSpaceSampler` (pluggable distributions + filters) | done |
| `sampling/population.py` | massive-star Moe & Di Stefano fits, explicit triple construction, direct `PopulationSampler`, draw-probability estimator | implemented; empirical triple assumptions and final phase space still need validation |
| `sampling/companions.py` | conditional `empirical_companions` and actual MoeMults engines, common-primary/sequential constructions, selection limits and attempt accounting | implemented; not a validated joint triple population or weighted target |
| `physics/stability.py`, `orbits.py` | MA01 (identical to MSE), mutual inclination | done |
| `physics/constants.py` | MSE units (au, yr, M_⊙; G = 4π²) | done |
| `physics/kerr.py` | χ ↔ MSE spin frequency, BPT72 ISCO (signed χ), marginally bound orbit | done |
| `physics/tidal.py` | tidal radius, Foucart+18 remnant mass, disruption vs plunge | done |
| `physics/timescales.py` | t_ZLK, t_1PN, t_GW, ε_oct, quadrupole e_max | done |
| `mse_interface/settings.py` | `MSESettings` (end time, steps, NS model, kicks, flybys, wall time) | done |
| `mse_interface/runtime.py`, `prepare.py` | isolated hpreece/hammers selection, build copying, wrapper/library fingerprints and one-native-library-per-process guard | implemented; source commit/clean-state identity still needs campaign-level recording |
| `mse_interface/snapshot.py` | plain-Python `Snapshot` / `Body` / `Orbit` copied from MSE particles | done |
| `mse_interface/backend.py` | `MSEBackend`: build triple, `evolve(t)`, incremental log, `set_bh_spin`, `close` | done |
| `mse_interface/calibration.py` | isolated-star SSE mass/metallicity grid using the production MSE library | done |
| `evolution/conditions.py` | `RunSettings` + stop checks (error, unbound, wrong remnants, ZLK viability, merger classification) | done |
| `evolution/runner.py` | `run_case`: step-wise loop with early stopping → `RunResult` | done |
| `workload/manifest.py` | dual-mode `create_workload`, streamed JSONL, byte-offset index, settings and sampling provenance | done; new schema, regenerate old workloads |
| `workload/config.py` | strict versioned JSON configuration, engine/model/construction validation and resolved provenance | implemented |
| `workload/run.py` | one case per process (`--case-id` or `$SLURM_ARRAY_TASK_ID`) → `case_XXXXXX.json` | done |
| `workload/batch.py` | serial local runner and batch status | implemented; not the Nyx chunk scheduler |
| `analysis/rates.py` | mode-aware efficiencies and weighted parent-system yields; unresolved-outcome bounds | implemented; cosmological rate conversion and convergence confidence limits remain next |

### Usage: one pipeline, two statistical modes and four sampling engines

```python
from bhns_scatter.sampling.phase_space import PhaseSpaceSampler
from bhns_scatter.sampling.population import MoeDiStefanoPopulation, PopulationSampler
from bhns_scatter.evolution.conditions import RunSettings
from bhns_scatter.workload.manifest import create_workload

population = MoeDiStefanoPopulation(metallicity=0.03)
settings = RunSettings()

# Targeted channel exploration, with population weights and draw probability:
create_workload(
    "../experiments/workloads/weighted", 10_000, PhaseSpaceSampler(), settings,
    mode="weighted", population=population, base_seed=1,
)

# Direct PopSyn from the same empirical construction, with no density evaluation:
create_workload(
    "../experiments/workloads/popsyn", 1_000_000, PopulationSampler(population), settings,
    mode="popsyn", base_seed=1,
)

# Alternatively use ANY configured PhaseSpaceSampler in PopSyn mode:
# create_workload("../experiments/workloads/prior", 100_000, PhaseSpaceSampler(), settings,
#                 mode="popsyn", base_seed=1)
```

`popsyn` is the default mode. It requires no target density, stores no proposal
or population PDFs, and reports unweighted outcome fractions conditional on its
sampler and filters. A narrow `PhaseSpaceSampler` remains a narrow prior even in
PopSyn mode; use `PopulationSampler` for the broad empirical construction.
Its accepted draws are conditioned on a stable triple, not on all parent systems.
This mode generally needs many more cases to find the same rare events.

The statistical mode controls interpretation, not companion construction.
Configuration also selects one of four sampling engines:

| Engine | Construction and interpretation |
|---|---|
| `phase_space` | Direct configured distributions. Supports `weighted` against an explicit population target when the proposal is continuous and compatible, or `popsyn` for an unweighted prior study. |
| `population` | Legacy massive-star Moe & Di Stefano model with a Poisson-exactly-two or explicit pre-stability occurrence assumption. `PopulationSampler` includes parent-system occurrence and can provide direct PopSyn draws. |
| `empirical_companions` | Conditional draws from the existing massive-star fits, without a companion-occurrence factor. It may use common-primary or sequential-inner-mass construction. Results are efficiencies conditional on accepted triples, not parent-system yields. |
| `moemults` | Conditional calls to the actual `MoeMults/best_fits.py` source, with its source hash, native companion cap, selection limits and case-local seed recorded. It supports common-primary and sequential-inner-mass construction. Results are conditional efficiencies, not a normalized parent-system triple distribution. |

`moemults` is an adapter to an external binary/multiple-star companion generator,
not an independently calibrated joint triple population. The common-primary
construction requests two companion records and orders them by period. The
sequential construction draws the inner companion relative to `m1`, then draws
the outer companion relative to `m1+m2`; unsupported composite references are
rejected rather than extrapolated. `empirical_companions` follows the same
construction interface but uses the internal fits. New conditional engines are
restricted to `popsyn` mode and cannot be normalized as the parent population
without an explicit joint occurrence model.

`weighted` requires an explicit population target and a continuous
`PhaseSpaceSampler` proposal with matching fixed Z and reference-plane measure.
It stores both raw proposal and parent-population densities. Analysis applies
the pooled rejection normalization and reports `P_draw`, weighted efficiency,
effective sample size and yield per parent system.

Both use the same MSE runner and result format:

```bash
sbatch --array=0-9999 --wrap ".venv/bin/python -m bhns_scatter.workload.run --workload ../experiments/workloads/weighted --out ../experiments/results/weighted"
.venv/bin/python -m bhns_scatter.analysis.rates \
  --workload ../experiments/workloads/weighted --results ../experiments/results/weighted
```

For PopSyn, change the workload/result paths and array size, not the runner.
Use separate result directories for distinct studies. Results carry their case,
sampling configuration and evolution settings; mismatched cached results fail
explicitly. Missing runs, errors and wall-time stops are unresolved, not physical
non-events: analysis reports their worst-case contribution bounds and withholds
the point efficiency/yield until resolved. These bounds are not confidence limits.
The default success event is `bhns_tidal_disruption`; `--success` selects other
outcomes, such as `bhns_plunge`, when the scientific channel definition requires it.

`create_workload` streams cases and writes `manifest.jsonl`, `manifest.idx`,
`settings.json` and `sampling.json`. Each worker seeks directly to one indexed
case; it never loads the entire population. Case seeds are independent of total
batch size, with collision-free 31-bit MSE seeds within batches up to 2**31 cases.
Filter bounds are stored for dataclass filters (including
`mutual_inclination_window`); opaque closures are rejected rather than losing
their phase-space definition. Generation refuses to overwrite a workload; use a new directory.
There is deliberately no migration path for previous workload files.
`generate_workload` / `write_workload` remain low-level conveniences for small
in-memory or externally constructed batches.

### Outcomes (`evolution/outcomes.py`)

`disrupted` (orbit unbound), `early_merger` (before both inner objects are compact), `wrong_remnants`
(inner pair is not BH+NS), `zlk_inactive`, `bhns_tidal_disruption`, `bhns_plunge`, `other_merger`,
`survived`, `wall_time`, `error`.

The optional `bhns_eccentric` outcome stops a bound inner BH+NS at an evolution
checkpoint with e strictly above `RunSettings.bhns_eccentricity_threshold`.
It does not require the tertiary to be compact and is a candidate criterion,
not a collision classification or a continuous first-crossing detector.
The default is disabled (`None`); existing settings/results retain their shape.
The [100-system pilot](configs/moemults_common_100_e08.json) uses threshold 0.8,
hpreece/common-primary MoeMults, a 180-second per-case limit, and the existing
analytic ZLK filter enabled. See the [exploration notebook](notebooks/moemults_exploration.ipynb)
and [batch instructions](doc/configuration.md#eccentric-bh-ns-pilot).

`compact_checkpoint_interval_yr` adds bounded checkpoint spacing after an inner
compact remnant is first observed. It improves observation of post-formation
evolution but is not a first-crossing guarantee: formation, a high-e excursion
or a merger may occur between checks.

`event_aware_mergers` changes merger classification from the previous Python
checkpoint to MSE's collision-start event. Collision logs preserve the
pre-collision body identities, spins and secular orbital state; the event's
eccentricity and spin-orbit geometry are used when valid. Missing or invalid
collision state is reported as `merger_unresolved`, never guessed from an earlier
snapshot. The event-time `eccentric_at_collision` flag is distinct from the
checkpoint-only `bhns_eccentric` outcome.

### Calibrated progenitors and metallicity

Use four fixed metal mass fractions **Z = 0.001, 0.01, 0.02, 0.03** for comparison,
one workload per Z (not independent metallicity draws for the three coeval stars).
These are absolute Z, not Z/Z_sun. The default remains **Z = 0.03**, the upper
end of this SSE implementation's supported range, for the light-BH channel.
Keep the inner progenitor ranges unchanged across Z to isolate metallicity effects;
this is not a retuning to identical remnant masses at each Z.

The default `PhaseSpaceSampler` draws three independent uniform masses:
`m1 ~ Uniform(21.6, 22.0)`, `m2 ~ Uniform(10.5, 11.5)` and
`m3 ~ Uniform(9.0, 10.0)`, in M_sun. These are configurable channel-exploration
proposals, not the broad observational population model.

Power-law primary and mass-ratio secondary draws are explicit opt-ins:

```python
from bhns_scatter.sampling.distributions import PowerLaw, Uniform
ratio_sampler = PhaseSpaceSampler(distributions={
    "m1": PowerLaw(21.6, 22.0, slope=-2.3),
    "q_in": Uniform(10.5/21.6, 11.5/22.0),
})
```

Here `q_in = m2/m1` (approximately 0.486–0.523) replaces the independent m2
draw, setting `m2 = q_in * m1`. These bounds retain the 10.5–11.5 M_sun
secondary envelope, but correlate the two inner masses. Changing the primary
bounds also changes the secondary mass envelope for a given q prior.

Prefer the continuous q interval for population-normalized rate studies.
A fixed **primary-to-secondary ratio of 2** corresponds to **q_in = 0.5**, not
q_in = 2, using the same secondary/primary convention as the empirical model.
For a conditional PopSyn experiment:

```python
from bhns_scatter.sampling.distributions import Fixed
fixed_ratio_sampler = PhaseSpaceSampler(distributions={"q_in": Fixed(0.5)})
# Pass fixed_ratio_sampler to create_workload(..., mode="popsyn").
```

An exact fixed q is a zero-measure slice of a continuous observational
population, so weighted mode rejects it rather than reporting a spurious draw
probability. Use a finite-width interval around 0.5 for weighted comparisons.
This fixes a **ZAMS** mass ratio, not the BH/NS remnant ratio after winds and
interactions. The direct empirical `PopulationSampler` remains unchanged.
Specify either an independent `"m2"` override or a `"q_in"` override, not both.
For continuous q sampling, the proposal density remains expressed in physical
mass coordinates and includes `dq_in/dm2 = 1/m1`, matching the observational
target density. Independent mass draws need no such correction.

The original [`calibration/sse_remnants.csv`](calibration/sse_remnants.csv) contains
189 NS/BH results (27 masses, seven Z values). The expanded
[`calibration/sse_remnants_2.csv`](calibration/sse_remnants_2.csv) contains 338
NS/BH results from 341 trials (31 masses, eleven Z values). Three 8 M_sun stars
at Z = 0.02, 0.025, 0.03 instead ended as type-12 ONe white dwarfs and were skipped;
see [`calibration/calibration.log`](calibration/calibration.log).
The notebook [`notebooks/calibration.ipynb`](notebooks/calibration.ipynb) compares
the four selected Z values, retaining access to all eleven grid values.

At the default Z = 0.03:

| Component | Default ZAMS mass (M_sun) | Isolated SSE remnant (M_sun) |
|---|---|---|
| Inner BH progenitor | 21.6–22.0 | BH, 3.066–3.218 |
| Inner NS progenitor | 10.5–11.5 | NS, 1.386–1.432 |
| Tertiary | **9–10** | **NS, 1.318–1.363** |

Measured ranges at the selected fixed Z values:

| Z | Inner BH (M_sun) | Inner NS (M_sun) | Tertiary NS (M_sun) |
|---|---|---|---|
| 0.001 | 13.546–14.564 | 1.464–1.553 | 1.390–1.439 |
| 0.01 | 7.712–8.372 | 1.409–1.457 | 1.340–1.386 |
| 0.02 | 3.268–4.468 | 1.392–1.439 | 1.324–1.369 |
| 0.03 | 3.066–3.218 | 1.386–1.432 | 1.318–1.363 |

The Z = 0.02 BH results are non-monotonic; do not infer interval extrema
from endpoints or interpolate across remnant-type boundaries.

These are measured grid ranges, not guarantees for every interacting triple.
The inner intervals were checked on nine BH-progenitor and five NS-progenitor
points; the stored tertiary interval contains 9, 9.5 and 10 M_sun, with regression
checks also at 9.25 and 9.75 M_sun. All components use the same Z.
Mass transfer, common envelopes and mergers can change these isolated-star results.
These proposals are for channel/sensitivity exploration, not a population-wide
rate prior. Existing manifests retain their old inputs; regenerate them to use these defaults.

**Why 9–10 rather than 8–15 M_sun?** This avoids the measured WD/NS boundary near
8 M_sun and keeps the tertiary lighter than both inner progenitors. It should
normally evolve after the inner pair, reducing the early loss of a massive
outer companion. At fixed orbital elements, its smaller q_out lowers the MA01
critical outer pericentre by about 15% relative to a 30 M_sun tertiary.
This only improves the initial hierarchy: weaker tertiary torque lengthens t_ZLK,
and an NS-forming tertiary receives NS kicks rather than BH kicks. Its later SN
can still unbind the outer orbit. Compare survival fractions, remnant formation
order, t_ZLK/t_1PN and final hierarchies before claiming improved survival.
No kick or orbit defaults are changed. Keep 8–15 M_sun as an optional wider
sensitivity test, not the baseline.

Generate separate fixed-Z batches from the project root:

```python
from bhns_scatter.sampling.phase_space import (
    EXPLORATION_METALLICITIES, PhaseSpaceSampler, default_distributions,
)
from bhns_scatter.evolution.conditions import RunSettings
from bhns_scatter.workload.manifest import create_workload

for z in EXPLORATION_METALLICITIES:
    sampler = PhaseSpaceSampler(distributions=default_distributions(metallicity=z))
    create_workload(f"../experiments/workloads/z_{z:g}", 10_000, sampler, RunSettings(),
                    mode="popsyn", base_seed=1)

# Optional wider tertiary range, at a selected fixed Z:
from bhns_scatter.sampling.distributions import Uniform
proposal = default_distributions(metallicity=0.02)
proposal["m3"] = Uniform(8.0, 15.0)
wide_sampler = PhaseSpaceSampler(distributions=proposal)
```

Reusing the base seed matches proposal draws across Z as far as rejection permits;
this does not guarantee matching stellar histories or post-SN systems.

**A natal 2.8 M_sun BH is not achievable by adjusting Z in this prescription.**
MSE sets SSE's `mxns = 3.0` and `nsflag = 1` in
`mse/src/stellar_evolution.cpp`; SSE labels remnants at or below 3 M_sun as NSs.
The selected target is therefore a BH just above 3 M_sun, with no change to MSE
source code or the remnant prescription.

To reproduce the table:

```bash
.venv/bin/python -m bhns_scatter.mse_interface.calibration \
  --masses 8 8.5 9 9.5 10 10.5 10.75 11 11.25 11.5 12 15 18 20 20.5 21 21.25 21.5 \
           21.6 21.65 21.7 21.75 21.8 21.85 21.9 21.95 22 25 28 30 35 \
  --metallicities 0.0001 0.001 0.0015 0.002 0.0025 0.005 0.01 0.015 0.02 0.025 0.03 \
  --out calibration/sse_remnants_2.csv
```

Each star is evolved alone to 100 Myr, with `NS_model=0`, `ECSNe_model=0`,
no kicks or flybys, and MSE's production SSE wind/remnant defaults. There are no
orbits or binary interactions. The CSV's `end_time` is the integration endpoint,
not the compact object's formation time. Regression tests exercise the real library
when available and fail if the selected ranges no longer produce the target remnants.

### API-mode notes

- MSE stores BH spin as a frequency; there is no natal BH-spin model. The runner sets χ (sampled,
  `chi_bh`) at BH formation, aligned with the inner-orbit angular momentum by default
  (`spin_direction="inner_orbit"`). Later kicks/ZLK tilt the orbit, so the spin–orbit angle at merger varies.
- BH–NS outcome is classified at MSE's collision: e < 0.1 → Foucart+18 (M_rem > 0 ⇒ disruption);
  otherwise parabolic criterion r_t > r_mb(χ_eff) ⇒ disruption, with χ_eff = χ cos θ.
  High spin shrinks the ISCO / r_mb, which is what makes disruption of a ~1.4 M_⊙ NS by a low-mass BH possible.
- Do **not** enable MSE's `check_for_minimum_periapse_distance` / `check_for_GW_condition`: those roots
  hit error 24 in `handle_roots` and abort the run. We rely on collision detection instead.
- Compact-object collision factor is 1 (MSE's `evolve_system` uses 100). With factor 1 the BH–NS collision
  radius (~18 km for 2.8 M_⊙) is above the tidal radius, so the collision fires before disruption and is classified analytically.

## Sampling: observational draw probability and phase-space convergence

**Both sampling modes and the draw/yield estimators are implemented, but the
channel's full initial phase space and empirical triple model still need
validation.** The current narrow proposal is a discovery region, not an
established complete channel.

Follow the separation in [Unger & Soker (2026), sections III.1–III.3,
equations 2–6](https://arxiv.org/html/2606.27193v2#S3):
the probability of being born in the required ZAMS region, `P_draw`, is distinct
from the conditional probability of producing the channel, `beta`.
Use their normalization logic, not their BBH-specific cuts, component labels,
success fraction or CCSN conversion factor. Here MSE will estimate evolutionary
success for our BH–NS event definition.

### Empirical target and the parent population

The initial implementation uses the massive-star branches of equations 3,
5–7, 11, 15, 18 and 20–23 of Moe & Di Stefano. Defaults explicitly assume:

- A normalized primary-system power law `M1**(-2.3)` on **8–100 M_sun**, not a
  full stellar IMF or a probability conditioned on our narrow BH progenitors.
- Two companions with `q = M_comp/M1` on **0.1–1** and
  **1 <= log10(P/day) <= 8**. Their joint period/mass-ratio intensity includes
  the broken slopes, twin excess and the companion-frequency normalization
  above q = 0.3. Shorter periods and lower q are not extrapolated. Stars outside
  this period window are unmodelled, so changing the window changes the parent
  companion-construction model; do not change it during a convergence comparison.
- Conditional independent companion draws, then period ordering to assign the
  inner and outer companions. Exactly-two occurrence is taken from a Poisson
  count with mean obtained by integrating the empirical companion intensity.
  Higher counts are excluded, not silently mapped into triples. Alternatively,
  `triple_fraction=` supplies an explicit **pre-stability** construction factor.
  Neither choice is claimed as a measured, fully correlated triple distribution.
- Isotropic relative orientations, uniform apsidal/node angles, fixed inner
  reference inclination 0.001 rad and `chi_bh ~ U(0, 0.99)`. Equation 18 is
  continued to wide periods beyond logP = 5, with MA01 subsequently imposing
  the outer-eccentricity/stability constraint. This continuation is an explicit
  assumption, not a new observational calibration.

The density includes the mass/period coordinate Jacobian and the factor of two
for ordering the two exchangeable companion draws. MA01 is applied once.
The post-stability integral is the constructed stable-triple fraction; it is
not the pre-stability Poisson or supplied occurrence factor.
The companion mean is evaluated by segmented Gaussian quadrature, tested
against dense numerical integration. Direct PopSyn sampling uses the same
conditional laws, without evaluating importance densities.

Remaining empirical modelling requirements:

- Adopt the selection-effect-corrected distributions of
  [Moe & Di Stefano (2017), sections 2 and 9](https://arxiv.org/html/1606.05347v2)
  as the observational baseline: primary-mass-dependent companion frequency per
  `log10(P/day)`, conditional mass-ratio slopes and twin excess, and
  period/mass-dependent eccentricity distributions. Do not replace these with
  independent marginal distributions or raw observed detection fractions.
- For a first normalization, define the parent as ZAMS **systems** with primary
  mass `M1 >= 8 M_sun`, at a specified Z. Declare the IMF, its upper mass cutoff
  and normalization, and distinguish primary-system sampling from an
  individual-star IMF. Include the probability of landing in our narrow primary
  interval; do not condition the parent on the current 21.6–22.0 M_sun proposal.
- Specify a mass-dependent triple occurrence fraction and a conditional joint
  model for the two companions, their hierarchy and orbital correlations.
  Moe & Di Stefano's companion frequencies count companions per primary and
  can exceed one; they are **not** normalized triple probabilities. Their
  multiplicity fractions require additional assumptions (section 9.4).
  Two independent binary draws do not establish an observed triple population.
  Document and vary the adopted triple construction, treatment of higher-order
  multiples and inclination prior; isotropic mutual inclinations are a model
  assumption, not an observational result from this paper. Count each system
  and its stability selection once.
- Map empirical companion-to-primary mass ratios to our `m1, m2, m3` explicitly;
  the MA01 quantity `q_out = m3/(m1+m2)` is not the empirical `m3/m1`.
  Convert `a_in, a_ratio` to inner/outer periods with the appropriate enclosed
  masses and include the full coordinate Jacobian when evaluating densities.
  The q-based proposal already includes its own `1/m1` secondary-mass Jacobian;
  do not apply that correction a second time during weighting.
  Use the same angular measure and reference-plane convention in target and
  proposal; a fixed reference plane is not an astrophysical selection cut.
  Flag extrapolation beyond empirical mass, period or mass-ratio coverage.
- Treat the four fixed-Z batches conditionally on Z. Assign population
  metallicity-bin weights separately; equal simulation counts do not imply
  equal astrophysical weights. The BH-spin prior is an additional model choice,
  not constrained by these ZAMS companion statistics.

### Draw probability, evolutionary efficiency and absolute normalization

Let `x` denote the physical initial coordinates, and `D` the selected ZAMS
region including the initial stability cut. Define `p_parent(x | Z)` as the
triple **sub-probability density per parent system**: it includes the normalized
primary distribution, triple occurrence and conditional configuration density.
Its integral over all triple configurations is the parent triple fraction,
not unity. Extend it with an explicit spin prior if spin is sampled.

```text
P_draw(D | Z) = integral_D p_parent(x | Z) dx
beta(D | Z)   = P(channel event | x in D, Z)
Y(D | Z)      = P_draw(D | Z) * beta(D | Z)   [events per parent system]
```

Estimate `P_draw` cheaply under `sampling`, without evolving every population
draw, then estimate `beta` with weighted MSE outcomes. Neither raw proposal
acceptance nor `N_success/N_simulated` measures `P_draw`.
For a cheap estimate without evolving stars:

```python
from bhns_scatter.sampling.population import estimate_draw_probability
draw = estimate_draw_probability(PhaseSpaceSampler(), population, 10_000, seed=1)
print(draw.value, draw.standard_error)  # Approximate Monte Carlo standard error.
```

For N accepted simulations drawn from normalized proposal `g_D`, use:

```text
u_i        = p_parent(x_i | Z) / g_D(x_i | Z)
P_draw_hat = (1/N) * sum_i u_i
Y_hat      = (1/N) * sum_i u_i * I_channel,i
beta_hat   = sum_i u_i * I_channel,i / sum_i u_i
```

In weighted mode, the saved `proposal_pdf` is the density **before rejection**:
the product of coordinate densities, including `1/m1` when sampling q_in.
If `q0` is that density and `A_prop` its filter-acceptance probability,
`g_D = q0/A_prop` on accepted draws. Estimate `A_prop` from pooled accepted and
attempted counts (or a separate normalization run), not a per-case reciprocal
of `n_attempts`. Record the bounds, filter definitions, target/proposal versions,
normalization uncertainty and sampled-coordinate measure with each workload.
A self-normalized weight ratio alone loses the absolute draw probability.
Failed or timed-out evolutions remain unresolved contributions, not silent
non-events.
Monte Carlo standard errors use a delta-method correction for the estimated
proposal acceptance. They are not rare-event confidence limits; a zero-success
yield has no reported standard error rather than a misleading zero error.
Confidence limits for phase-space convergence remain to be implemented/selected.

Convert `Y` to a rate using the formation rate of the **same parent systems**.
For stationary formation, `R_channel = dot_N_parent * Y`; conversion from SFR
requires the total stellar mass formed per parent system, including companions
and stars outside the massive-primary parent. A time-dependent merger-rate
prediction additionally requires the formation history and delay-time
distribution. Do not add a second triple fraction or import the BBH paper's
CCSN-to-system factor without recalculating it for this population.

### Phase-space expansion and a convergence claim

1. Define the channel event and its final-remnant requirements first, then
   choose nested initial regions `D0 subset D1 subset D2 ...`. Broaden primary
   and companion masses (including an 8–15 M_sun tertiary comparison), inner
   separation, outer/inner ratio, eccentricities and the inclination window.
   Expand individual boundaries and then jointly; retain the physical stability
   criterion. Unexplored initial masses cannot be excluded solely because their
   isolated remnants miss a target that interactions could produce.
2. Hold the empirical target, parent normalization, spin/kick/evolution model,
   event definition and metallicity weights fixed. Recompute `P_draw`, `beta`
   and `Y` for every region. The success fraction can fall while the draw
   probability rises; **the normalized yield/rate**, not either factor alone,
   is the convergence diagnostic.
3. Evolve the newly added shells, retaining adequate support throughout each
   region. Combine disjoint shell contributions or correctly reweighted
   proposals; do not add overlapping-region rate estimates. Report per-Z and
   combined rates, Monte Carlo intervals, effective sample sizes and empirical
   population-model uncertainties.
4. Provisional stopping criterion: for at least **two successive expansions**,
   the 95% upper bound on the added shell's channel yield is below **10%** of
   the cumulative yield, with sampling precision sufficient to resolve that
   tolerance. Finalize this threshold before production runs. A shell with no
   successes still needs an upper limit; noisy agreement is not convergence.
   Check for boundary accumulation and remaining unsampled viable regions.
   Only then describe the result as an approximate channel rate **within the
   explored phase space and adopted population/evolution model**, not proof
   that all possible progenitors or model systematics have been covered.

## Phases

0. **Remnant calibration.** Expanded isolated SSE grid reviewed; compare four fixed Z values with a 9–10 M_sun tertiary. Only Z = 0.03 retains the ~3.1 M_sun BH target with the unchanged inner proposal. Binary/triple survival (especially the tertiary NS kick) and other remnant prescriptions still need calibration.
1. **Initial conditions and draw probability.** Weighted and density-free PopSyn modes are implemented. Sampling engines include direct phase-space proposals, the legacy empirical population, conditional empirical companions and actual MoeMults, with common-primary and sequential constructions where applicable. Full phase-space selection and population-model validation remain open under `sampling` above. Conditional engines are not parent-system rate normalizations. Each case gets a unique MSE `--random_seed`; this is essential, because the default seed of 0 would give every run the same kicks.
2. **Survival (ZAMS → three compact objects).** Stop the run if any orbit has `e >= 1` after a supernova, or if a merger, common envelope, or collision happens first.
3. **Post-SN secular check.** At the time the last compact object forms (t_CO), require:
   - 40° ≤ i_mut ≤ 140°, or ε_oct large enough for octupole-driven flips.
   - t_ZLK < t_1PN, so relativistic precession does not quench ZLK.
   - t_ZLK < t_end − t_CO.
4. **Secular/N-body channel.** For the current scientific target, follow an eccentric ZLK-driven BH–NS merger in the compact triple. Keep chaotic/scattering-triggered mergers as a separately labelled comparison channel. Record N-body transitions and use event-aware collision state where available; do not merge the mechanisms into one unexplained rate.
5. **Rates and convergence.** Estimate `Y(D | Z) = P_draw(D | Z) * beta(D | Z)` using the observational target and rejection-normalized proposal above, then convert parent-system yields to rates with metallicity and delay-time weighting as appropriate. Enlarge the phase space until the added-shell contribution satisfies the declared convergence tolerance; report the restricted-region rate until that check is met.

## Million-case execution

Local `workload.run` and serial `workload.batch` are sufficient for pilots, but
not for the planned million-case campaign. The scheduler, chunk, filesystem,
ownership, timeout, retry and attempt-provenance requirements are intentionally
tracked separately in [nyx_campaign/PLAN.md](nyx_campaign/PLAN.md).

Before scaling, the campaign must define:

- chunk size and Slurm array throttling from measured runtime and failure
  distributions;
- per-case hard timeout and job-level shutdown margin;
- sharded result layout and compatible analysis lookup;
- case ownership, duplicate-attempt protection and explicit retry policy;
- frozen input/config/runtime provenance, including exact MSE source commits;
- how technical outcomes and incomplete attempts enter rate bounds.

No large-campaign implementation should silently substitute the serial batch
runner for this plan, and `submit.sh` remains a non-submittable sketch until
these decisions are implemented and piloted.

### 40k local exploration campaign

`configs/moemults_exploration_40k_e09.json` defines the first local exploration:
40,000 accepted MoeMults systems; a \(M^{-2.3}\) primary on 20–30 \(M_\odot\);
common-primary construction at Z=0.03; \(e_{\rm BHNS}>0.9\); event-aware
mergers; \(10^8\) yr; 1334 geometric checkpoints; 260 s wall time; 10 workers;
and full result histories.

Run:

```bash
make generate NAME=moemults_exploration_40k_e09
make parallel NAME=moemults_exploration_40k_e09 WORKERS=10
```

The parallel runner submits case IDs in ascending order but completion is
out of order. `batch_status.json` is written atomically after every transition.
On restart it validates each existing case file and queues only missing cases.
Cases left in `running` state by an interrupted coordinator are rerun. Completed
cases are not rerun, and `process_timeout` / `worker_failed` cases are retained as
explicit `retry_candidates.json` entries rather than silently retried. A
per-case POSIX lock protects against an orphaned worker and a resumed process
executing the same case concurrently.

After the first pass, create a separate, longer-timeout workload:

```bash
make retry-workload \
  NAME=moemults_exploration_40k_e09 \
  RETRY_NAME=moemults_exploration_40k_e09_retry \
  RETRY_TIMEOUT=1800
make parallel NAME=moemults_exploration_40k_e09_retry WORKERS=10
```

The retry workload preserves original ICs and MSE seeds but reassigns contiguous
retry case IDs. `retry_map.json` maps them to source IDs, and the increased wall
time is persisted as a different configuration for provenance. Results from the
retry workload must not be silently mixed with the 260 s baseline.

At the observed diagnostic size of roughly 0.19 MB per result, retaining full
histories implies about 7–8 GB for 40,000 cases, with a conservative 10 GB
budget including indexes, logs and status/retry data. Reserve at least 12 GB of
free disk before launch.

Interesting cases can be replayed separately at low priority with effectively
no wall limit (`10^12 s`) and MSE event plots:

```bash
make replay-cases \
  NAME=moemults_exploration_40k_e09 \
  CASE_IDS="1247 1413 3215" \
  RESULTS=../experiments/results/moemults_exploration_40k_e09_interesting_replay
```

Each case gets `replay_result.json`, `events.json`, `mse_events.pdf` and
`mse_history.pdf`. Replay output is a separate scientific variant and is not
merged into the original 260 s campaign results.

## Analytic stop conditions to implement (`physics/timescales.py`)

- t_ZLK ≈ (8/15π) · (M_tot/m3) · (P_out²/P_in) · (1−e_out²)^{3/2}
- t_1PN = 2π · c² · a_in^{5/2} · (1−e_in²) / (3 · G^{3/2} · (m1+m2)^{3/2})
- ε_oct = ((m1−m2)/(m1+m2)) · (a_in/a_out) · e_out/(1−e_out²). This is non-negligible for a BH–NS pair (m1 ≈ 2·m2).
- Quadrupole e_max = √(1 − (5/3)·cos² i_mut). This ignores 1PN; use the 1PN-corrected version when filtering.
- Peters (1964) t_GW(a, e): flags systems that merge in isolation regardless of ZLK.
- Secular breakdown: √(1−e_in) < 5π · (m3/(m1+m2)) · (a_in / (a_out·(1−e_out)))³. MSE has its own built-in check for this.

## Doubts and open issues

1. **Invalid flags in the sketch.** MSE has no `--nsflag` or `--sigmakick`; the equivalents are `NS_model` (0: SSE, 1: Ye+19) and per-particle kick σ for NS/BH (`MSESettings`). There is no Fryer "rapid" remnant-mass model. Fryer fallback-scaled kicks exist only through the Python API (`kick_distribution = 3`, in `src/SNe.cpp`).
2. **Stability formula.** The sketch used the exponent `**2.5`; the correct one is `**(2/5)` × (1 − 0.3·i/π). With the sketch's version, about 82% of draws were wrongly rejected. With the corrected formula and `a_ratio ≥ 10`, the filter rejects only about 0.1%.
3. **ZLK on the main sequence.** It is active from t = 0: in the smoke test, e_in went 0.48 → 0.16 within 0.1 Myr. Expect stellar mergers, tides, and mass transfer long before any compact objects exist. Phase 2 has to handle this, and it biases which systems survive.
4. **Inner separation is too small for the progenitors.** At a_in = 5–50 au, red supergiant radii (~5 au) mean Roche-lobe overflow or common envelope is almost certain at the low end. The final a_in will differ strongly from the initial value.
5. **Remnant masses depend on interactions.** The earlier interacting 25/15/30 M_⊙ triple at Z = 0.02 gave three BHs (5.0, 3.5, 8.6 M_⊙). Isolated SSE instead gives 5.78/1.74/8.56 M_⊙ (BH/NS/BH): the old triple result was not an isolated initial–final mass relation. Defaults now target the isolated remnants tabulated above; interaction-driven changes still need study.
6. **"Scattering" is a separate mechanism.** For a 2.8 + 1.4 M_⊙ pair, the NS tidal radius (~15 km) lies inside the BH ISCO (~25 km), so the outcome is a plunge, not a tidal disruption. The physically distinct channels are:
   - (a) a ZLK-driven eccentric merger or GW capture, with r_p ≲ a few × 10 R_g;
   - (b) a genuinely chaotic three-body scattering after a supernova destabilises the triple. MSE detects this and switches to N-body.

   During exploration, (a) is the primary target and (b) is retained only as a
   separately classified sensitivity/comparison channel. The N-body origin
   must be recorded before results from the two mechanisms are combined.
7. **Stopping a run early.** Resolved: API mode (`evolution/runner.py`) loops over `evolve_model(t)` on a log-spaced grid and checks between steps. One case per process (`workload/run.py`) for crash isolation.
8. **Run length.** The default `--tend` is 2e7 yr, which is too short for post-SN ZLK. The default here is 1e10 yr, bounded by `wall_time_max_s`.
9. **Fly-bys.** On by default in MSE (cluster-like); `MSESettings.include_flybys=False` for field triples.
10. **Sampling for rates.** Weighted mode now evaluates `P_draw` and absolute parent-system yields; PopSyn mode reports only efficiencies conditional on its sampler and filters. The Poisson/independent-companion construction is provisional, not a fully observed joint triple law. Triple correlations and full phase-space bounds still need validation. Compare separate fixed-Z workloads at 0.001, 0.01, 0.02, 0.03; volumetric rates still need metallicity-bin weights and the Z-dependent formation history. Do not pool batches as a population prior or reweight a fixed-Z batch to unsampled metallicities.
11. **Kick sampling efficiency.** Kicks are sampled inside MSE, so survival is Monte Carlo. Consider several seeds per initial condition, or a reduced kick σ with re-weighting, to beat the low survival fraction.
12. **BH spin prior.** Isolated-binary BHs are expected to be slowly spinning (efficient angular-momentum transport), unless tidally spun up in tight post-CE binaries. `chi_bh ~ U(0, 0.99)` is an exploration prior; rates must be quoted per spin prior or re-weighted.
13. **χ_eff = χ cos θ** is crude for inclined, eccentric encounters; an inclined-ISCO fit should replace it.
14. **Time resolution.** `n_steps` sets only where Python checks; MSE integrates adaptively in between, so mergers/collisions are caught by MSE itself, but the ZLK viability check happens at the first step after the last SN.
# Current diagnostic: remnant calibration and post-formation evolution

- Repeat an isolated-star mass/metallicity grid with the pilot's explicit hpreece
  runtime and stellar-evolution settings; retain the runtime identity and results.
- Use the measured Z = 0.03 NS progenitor range to construct a small, separate
  MoeMults diagnostic. Disable the eccentricity stop and ZLK viability filter,
  retaining event-aware mergers and refined checkpoints.
- Run the diagnostic and report observed BH-NS checkpoint histories and stop
  outcomes. Isolated-star results do not account for binary interactions, and
  the remaining merger, disruption, wrong-remnant and timeout stops still apply.

The focused hpreece grid was generated with:

```bash
.venv/bin/python -m bhns_scatter.mse_interface.calibration \
  --runtime-variant hpreece --runtime-directory .runtimes/hpreece \
  --masses 6.5 7 7.5 8 8.5 9 10 10.5 11 11.5 12 13 14 15 15.26 18 20 21 21.6 21.8 22 23 25 \
  --metallicities 0.01 0.02 0.03 \
  --out ../experiments/results/hpreece_remnant_grid_v1/sse_remnants.csv
```

The grid's wrapper SHA256 was
`ac15158321a8e8c0203f8c0c32d3acc752b9b539600b039223106dcf46ee88b1`
and its native library SHA256 was
`3a44a170d9155abb1ad216cb72a3262b95844c17fbae232e12869f4c29525fbe`,
matching the diagnostic workload. Eleven type-12 white dwarfs were omitted
from the CSV and recorded in its adjacent calibration log.

At Z = 0.03, the 21.8 M_sun isolated star produced a 3.142 M_sun BH;
10.5, 11 and 11.5 M_sun stars produced 1.386, 1.409 and 1.432 M_sun NSs.
The [diagnostic config](configs/moemults_bhns_diagnostic.json) therefore uses
q_inner = 0.49–0.52, corresponding to m2 = 10.682–11.336 M_sun.

The 10-case diagnostic attempted every case: four disrupted, two early mergers,
three unresolved mergers, and one process timeout. None of the nine saved
histories contained both a BH and NS; the timed-out and unresolved cases do
not rule out unobserved episodes. No post-formation eccentricity plot was
possible. Outputs are in
`../experiments/results/moemults_bhns_diagnostic/`; this small conditional
sample cannot support a population rate or a reliable survival fraction.

