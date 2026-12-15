# Configurable initial populations

The JSON workflow reuses the indexed workload, MSE worker, and outcome analysis.
Sampling engine, construction prescription, and analysis mode are independent
choices, subject to explicit compatibility checks.

## Physical prescriptions

`common_primary` samples companion records relative to m1 and sorts the complete
records by period. Thus m2 = q_inner m1 and m3 = q_outer_reference m1.
`sequential_inner_mass` first draws m2 = q_inner m1, then uses m1+m2 as the
reference for m3. Here m3 = q_outer_reference (m1+m2). The sequential prescription
uses binary fits for a composite reference mass: this is an explicit hypothesis,
not an observationally measured joint triple law.

The dynamical ratio `q_out = m3/(m1+m2)` retains its existing meaning. Do not
confuse it with the outer companion's sampling ratio in the common-primary
prescription. For both prescriptions, convert inner and outer periods using
m1+m2 and m1+m2+m3 respectively. All stars are present at t=0.

Reject sequential draws with an invalid outer hierarchy rather than reordering
the roles. Enforce MA01 stability once on the final triple. Optional mass-order
selection can require strict m3 < m1. Keep empirical support and phase-space
selection separate, and never clip draws to a requested boundary.

## Statistical interpretation

The existing empirical population model and its weighted density remain
unchanged. New companion-construction experiments are conditional on accepted
triples. Their acceptance fractions and outcome efficiencies are not automatic
parent-system birth probabilities or absolute rates.

Actual MoeMults samples up to a companion cap, can return fewer companions, and
does not construct a stable hierarchy. The workflow explicitly records the cap
and rejects insufficient companions. It does not interpret two returned rows as
an observed exactly-two multiplicity fraction.

## Workflow

See [the workflow diagram](plan/diagrams/workflow.mmd) and
[mass-reference diagram](plan/diagrams/construction.mmd), also rendered as
[workflow PNG](plan/diagrams/workflow.png) and
[construction PNG](plan/diagrams/construction.png).

The [module pipeline diagram](plan/diagrams/pipeline.mmd) shows how the code
units connect: sampling → sampling checker (cuts + MA01) → workload → MSE
evolution with per-checkpoint checks → outcomes → analysis/notebook. It also
shows the branches selected by `sampling.engine`, `construction` and
`mse.runtime`.

| Setting | Sampling path | t = 0 checks | Analysis meaning |
|---|---|---|---|
| `phase_space` | `PhaseSpaceSampler` distributions | MA01 (+ `limits` if given) | conditional on accepted draws |
| `population` | `MoeDiStefanoPopulation` → `PopulationSampler` | MA01 (+ `limits`) | weighted yield via `ImportanceMoments` |
| `empirical_companions` / `moemults`, `common_primary` | `CompanionSampler`: two draws relative to m1 | `TripleLimits` + MA01 | conditional on accepted triples |
| `empirical_companions` / `moemults`, `sequential_inner_mass` | `CompanionSampler`: m2 relative to m1, m3 relative to m1+m2 | `TripleLimits` + MA01 | conditional on accepted triples |

All engines then share the same evolution path. Once per checkpoint the runner
checks, in this order: error, merger, unbound orbit, wrong compact pair, spin
assignment, the optional eccentric BH–NS stop, the one-time ZLK viability
check, then wall time.

## Setup and commands

### Make shortcuts

The [Makefile](../Makefile) wraps the existing command-line tools. From
`PopSyn/code`, run `make -C population-synthesis-eccentric-bhns` to see help. It starts no
simulations by default.

```bash
make -C population-synthesis-eccentric-bhns e2e NAME=moemults_common_100_e08_t2
make -C population-synthesis-eccentric-bhns validate NAME=moemults_common_100_e08_t2
make -C population-synthesis-eccentric-bhns generate NAME=moemults_common_100_e08_t2
make -C population-synthesis-eccentric-bhns run-case NAME=moemults_common_100_e08_t2 CASE_ID=0
make -C population-synthesis-eccentric-bhns run NAME=moemults_common_100_e08_t2
make -C population-synthesis-eccentric-bhns status NAME=moemults_common_100_e08_t2
make -C population-synthesis-eccentric-bhns analyze NAME=moemults_common_100_e08_t2 SUCCESS="bhns_eccentric bhns_tidal_disruption"
make -C population-synthesis-eccentric-bhns test TESTS="tests/sampling tests/workload/test_config.py"
```

`NAME` chooses default config, workload and result paths; it does not change the
JSON's `output`. Ensure that output matches `WORKLOAD`. Override `CONFIG`,
`WORKLOAD`, or `RESULTS` for other layouts. All relative paths, including a custom
`PYTHON`, are relative to `population-synthesis-eccentric-bhns`, regardless of
where make is invoked. You can also run `make` directly inside the project root.

The Python package is `bhns_scatter/`; configs, docs and notebooks remain
outside it in the project root. Generated data lives in the sibling
`../experiments/workloads/` and `../experiments/results/`
directories. Configuration `output` paths are relative to the config file, so
the examples use `../../experiments/workloads/<name>`. Existing migrated
runs retain their original recorded generation path as historical provenance;
their batch status files identify the current workload and log paths.

`run` is foreground and resumes matching completed results; unresolved cases
produce a nonzero exit status. It does not automatically generate a workload.
`e2e` runs `validate`, `generate`, then `run` sequentially, stopping on any
failure. It runs the whole batch, not a separate single-case smoke test. Use a
new workload output directory; generation refuses existing workloads. To resume
an existing workload, use `run` instead.
`prepare-mse` accepts `VARIANT`, `DESTINATION` and `JOBS`; only use it for a new
build directory. There are deliberately no cleanup or overwrite targets.

### Direct commands

From `population-synthesis-eccentric-bhns` with Python 3.14:

```bash
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m bhns_scatter.mse_interface.prepare \
  --variant hpreece --destination .runtimes/hpreece
.venv/bin/python -m bhns_scatter.workload.generate \
  --config configs/moemults_common.json --validate-only
.venv/bin/python -m bhns_scatter.workload.generate \
  --config configs/moemults_common.json
.venv/bin/python -m bhns_scatter.workload.run \
  --workload ../experiments/workloads/moemults_common \
  --out ../experiments/results/moemults_common --case-id 0
.venv/bin/python -m bhns_scatter.analysis.rates \
  --workload ../experiments/workloads/moemults_common \
  --results ../experiments/results/moemults_common
```

Run all cases, for example using the existing SLURM array runner, before
interpreting the final efficiency. Missing/failed runs remain unresolved bounds.
Do not invoke preparation again on an existing destination. Build changed
sources into a new destination and regenerate workloads. `.runtimes` remains
inside the code directory; workloads and results are outside it.

The source checkout `../mse` is hpreece; `../hammers_mse` is hammers. Neither
checkout currently has an adjacent native library, so the explicit preparation
command copies the selected sources into a new directory inside `.runtimes`,
then invokes `make` with GCC/G++/gfortran. It never modifies the source checkout.
A failed build remains visible for diagnosis; select a new destination for a
retry. Native prerequisites must also exist on execution nodes.

For the older installed-MSE Python API tests, a separately packaged
stellar-evolution `mse` is still required. The current source checkouts do not
contain that Python distribution metadata. It is not a fallback for the
configuration workflow's explicit runtime choice.

Actual MoeMults requires Numba and NumPy < 2.4: its source uses `np.trapz`,
which NumPy 2.4 removed. Existing non-MoeMults Python workflows do not import
Numba. No external source is patched or monkeypatched.

## JSON reference

### Central defaults and model support

[bhns_scatter/constants.py](../bhns_scatter/constants.py) is the central source for numerical workflow
defaults and model-validity limits:

| Group | Examples | How to change a run |
|---|---|---|
| `DEFAULT_PRIMARY_*`, `DEFAULT_LOG_PERIOD_*`, `DEFAULT_MOEMULTS_*` | Primary mass range and power-law slope; companion period and q defaults | `sampling.primary` and engine-specific `sampling.model` |
| `DEFAULT_PHASE_SPACE_*` | Calibrated exploration mass, orbit, eccentricity and inclination ranges | `sampling.distributions` |
| Shared sampling defaults | Metallicity, inner inclination, spin cap, rejection budget | `sampling.metallicity`, `sampling.distributions`, `sampling.max_attempts`, or population `model` as applicable |
| Evolution defaults | Checkpoint grid, wall time, kicks, NS radius and ZLK window | `run_settings` and nested `run_settings.mse` |
| `SSE_*`, `EMPIRICAL_*`, `MOEMULTS_*` | Fixed model support, including MoeMults' exclusive q-min ceiling | Not user selections; keep runs within the implemented model's domain |

Use the existing JSON configuration for study-specific overrides; changing
`constants.py` changes fallbacks for future processes, not explicit JSON values.
Changing a default does not expand the corresponding model's support. These are
import-time Python defaults, not a live configuration service: restart Python or
the notebook kernel after editing them. Saved workloads retain their resolved
parameters and are not rewritten.

The broad population primary defaults remain distinct from the narrow,
calibrated phase-space proposal. The default population/conditional-engine
primary is now a power law over 20--40 Msun, while the empirical model still
supports explicit primary ranges within 8--100 Msun. An explicit
`sampling.primary` (or population `primary_min`/`primary_max`) overrides these
defaults; omitting it in phase-space sampling retains the calibrated
21.6--22.0 Msun proposal.

Optional `sampling.limits` remain disabled when
omitted; they are selection cuts, not generation defaults. Published fit
coefficients remain next to their equations in the sampling code, and
physical constants and stellar-type codes remain in
[physics/constants.py](../physics/constants.py).

All paths are resolved relative to the configuration file, not the working
directory. Unknown keys, duplicate JSON keys, nonfinite numbers, incompatible
combinations, and disjoint basic support windows are errors. Generation never
overwrites a workload. `--validate-only` checks configuration and loads the
selected Python APIs without writing a workload or evolving a system.

| Top-level field | Meaning |
|---|---|
| `schema_version` | Required integer `1` |
| `output`, `n_cases` | Required workload directory and positive accepted-case count |
| `base_seed` | Nonnegative integer, default `0` |
| `mode` | `popsyn` (default) or `weighted` |
| `mse_runtime` | `variant`: `hpreece` (default) or `hammers`; optional `directory` containing `mse.py` and `libmse.so` |
| `sampling` | Engine, primary, model, construction, selections and distributions below |
| `run_settings` | Existing `RunSettings` fields; nested `mse` contains evolution settings, not runtime selection |
| `population` | Existing `MoeDiStefanoPopulation` parameters; required only as an explicit weighted target |

Omitting the runtime directory selects the respective original sibling checkout,
not the installed package or an automatically discovered build. Use an explicit
directory for prepared runtimes, as in the examples. The variant is the declared
source family; exact wrapper and native-library SHA-256 fingerprints identify
the chosen files. A custom directory is an explicit user choice, not independent
certification of that build's physics. One native library is allowed per process;
launch a new worker to change variants. Resume checks revalidate the saved
fingerprints even when a result already exists.

### Sampling fields

`engine` selects:

- `phase_space` (default): unchanged calibrated exploration distributions.
  Override individual distributions using `distributions`, or use `primary` to
  override m1. Use either `m2` or `q_in`, never both.
- `population`: unchanged massive-star empirical population including its
  Poisson-exactly-two or explicit occurrence factor. `model` accepts existing
  population parameters, except metallicity which belongs in `sampling`.
  An optional `primary` must be a power law and must not conflict with
  `model.primary_*` parameters. Angle/distribution overrides are not supported.
- `empirical_companions`: conditional companions from the existing massive-star
  fits, without an occurrence factor. `model` accepts `log_period_min` and
  `log_period_max` within the implemented [1,8] support.
- `moemults`: actual `MoeMults/best_fits.py`. `model` accepts `path` (default:
  the sibling source), `max_period_days` (default 1e8, strictly above 10**0.2
  and at most 1e8), and `q_min` (default 0.1, supported in [0.1,0.3)).
  Use selection cuts for higher-q windows; q_min=0.3 is singular in the external
  correction formula. It draws up to two companions for common-primary
  construction, or up to one at each sequential step. This retains the native
  ascending-period-bin cap behavior rather than claiming unbiased exactly-N
  multiplicity sampling.

For the two conditional engines, `construction` selects `common_primary`
(default) or `sequential_inner_mass`. Other engines retain their existing
construction. `primary` uses the existing distribution specification, e.g.
`{"type":"fixed","value":21.8}`,
`{"type":"uniform","low":21.6,"high":22.0}`, or
`{"type":"power_law","low":8,"high":50,"slope":-2.3}`.
The conditional-engine default is the 8-100 power law; phase-space defaults
remain the calibrated 21.6-22 interval. `metallicity` defaults to 0.03 and is
shared by all three stars; use separate workloads for separate metallicities.
`max_attempts` defaults to 10000.

Conditional engines allow `distributions` overrides for `i_in`, `i_out`,
`lan_in`, `lan_out`, `ap_in`, `ap_out`, and `chi_bh`. Defaults are fixed inner
inclination 0.001, isotropic outer inclination, uniform angles, and spin U(0,0.99).
Angles are radians. Existing `fixed`, `uniform`, `log_uniform`, `power_law`, and
`isotropic_inclination` distribution specifications are reused.

### Selections and support

`sampling.limits` accepts inclusive two-number windows:

- `inner_period_days`, `outer_period_days`;
- `q_inner = m2/m1`, `q_outer_reference` (construction-dependent);
- `q_out = m3/(m1+m2)` (always the dynamical ratio);
- `m1`, `m2`, `m3` in solar masses;
- `mutual_inclination` in radians.

The boolean `tertiary_less_massive_than_primary` imposes **strict** m3 < m1.
It defaults to false to avoid changing legacy populations, and is true in
both MoeMults examples. MA01 stability is always applied.

The internal empirical reference support is 8-100 solar masses; the MoeMults
adapter adopts 0.8-100 as an explicit conservative reference-mass domain.
Neither establishes a measured joint triple law. Sequential composite references
outside the engine domain are rejected and counted; do not silently extrapolate.
An entirely unsupported primary/composite domain is a configuration error.
Individual sampled stars must also lie in SSE's 0.1-100 range.

Engine generation windows and downstream selection windows are recorded
separately. Changing `max_period_days`, `q_min`, or empirical log-period bounds
changes the generation model, not just its selected region.

For conditional engines, one attempt means one primary and complete construction
attempt, including no/insufficient companions, unsupported composite mass,
invalid hierarchy, failed stability, and failed cuts. The sequential outer draw
is not counted as another parent system. Attempt caps prevent unbounded retrying;
not every impossible combination can be established analytically at validation.
Legacy samplers retain their existing attempt semantics.

## Examples and normalization boundaries

- [Common-primary MoeMults](../configs/moemults_common.json): fixed primary,
  prepared hpreece, m3<m1.
- [Sequential MoeMults](../configs/moemults_sequential.json): sampled primary,
  prepared hammers runtime, m3<m1.
- [Existing weighted model](../configs/weighted.json): unchanged calibrated
  phase-space proposal and explicit empirical target, prepared hpreece.

To try the conditional internal fits, set `engine` to `empirical_companions`
and replace the MoeMults `model` with
`{"log_period_min":1,"log_period_max":8}`. Both construction prescriptions work.
To sample the legacy parent model directly, use `engine: population`.

Weighted mode requires `phase_space` and an explicit `population`; existing
fixed-measure restrictions still apply. In particular, a fixed primary is not
a finite-probability slice of the continuous parent distribution. MoeMults and
new conditional constructions reject weighted mode explicitly. Their PopSyn
outputs report conditional efficiencies and no parent-system yields.

## Reproducibility and compatibility

Per-case NumPy seeds and existing unique MSE kick seeds are retained. The
MoeMults adapter calls its Numba `set_seed` with a case-local generator draw
before each native sampling call, so workload size and prior case generation do
not alter a given case. Generation is serial; the global Numba RNG is not a
threaded sampling interface.

Sampling metadata contains the fully resolved configuration, engine identity,
construction, limits, count policy, seed policy, source fingerprint, and attempt
semantics. Settings contain the MSE wrapper/library fingerprints. Workers and
analysis reject cached results from other configurations. The manifest schema
does not change: configuration is additional metadata, and the runtime is an
optional settings field. Legacy Python APIs without explicit runtimes preserve
their serialized settings shape and installed-MSE behavior.

Only triple evolution is implemented. Companion-engine methods take a requested
count and a reference mass to leave room for future multiple-system construction;
this is not arbitrary-N evolution support.

## Eccentric BH-NS pilot

The [100-system pilot configuration](../configs/moemults_common_100_e08.json)
uses common-primary MoeMults, fixed m1=21.8 M_sun, Z=0.03, m3<m1 and hpreece.
Its `run_settings.bhns_eccentricity_threshold` is 0.8. A bound inner BH+NS with
eccentricity **strictly greater** than the threshold stops with outcome
`bhns_eccentric`, even if the tertiary is still a star. Details include the
measured eccentricity, threshold, inner masses/types, semimajor axis, pericentre,
integration flag, and checkpoint detection method.

This is an opt-in checkpoint candidate, not an actual collision or continuous
first-crossing detector. The default is disabled (`null`/omitted). Short
excursions between the configured checkpoints can be missed. The pilot has 2000
logarithmic checkpoints from 1e4 to 1e10 yr; its analytic ZLK viability filter
remains **enabled**, as confirmed for this experiment. That filter can stop
systems before a later high-e event; if a threshold is detected at the same
checkpoint it takes priority over the analytic filter. Existing error, merger,
disruption and wrong-remnant stops retain priority.

For additional checks, set for example
`"compact_checkpoint_interval_yr": 1000` in `run_settings`. This optional
positive maximum spacing, in years, applies after the first observed compact
remnant (including a white dwarf) in the inner pair. The existing logarithmic
checkpoints remain in the schedule, so it only adds checks; if an inner
remnant is already present in the initial snapshot, refinement starts at t=0.
The default is disabled. Pick a spacing based on the physical timescales and
computational cost of the experiment; the example is not a calibrated value.
Small intervals can greatly increase runtime and history size.

Refinement begins only once a remnant is observed, not when it actually forms.
Formation, a short high-eccentricity excursion, and merger can occur between
checks even with refinement. Finer checks do not guarantee that such events or
eccentricity crossings are recovered.

### Event-aware mergers

The new [e=0.9 pilot configuration](../configs/moemults_common_100_e09.json)
sets `"event_aware_mergers": true` and
`"bhns_eccentricity_threshold": 0.9`. It writes a separate workload, leaving
the historical e=0.8 pilot and its results unchanged. The threshold is strictly
greater than 0.9, and the checkpoint stop remains opt-in.

The separate [refined e=0.9 pilot](../configs/moemults_common_100_e09_refined.json)
also sets `compact_checkpoint_interval_yr` to 10,000 years after an inner
compact remnant is observed. This is a trial spacing, not a calibrated
physical timescale.

The [BH-NS diagnostic](../configs/moemults_bhns_diagnostic.json) instead disables
the eccentricity stop and ZLK filter and narrows q_inner to 0.49–0.52. At its
fixed m1 = 21.8 M_sun and Z = 0.03, this corresponds to m2 = 10.682–11.336
M_sun, inside the previously calibrated isolated NS-progenitor interval. This
10-case sample is conditional, not a rate estimate. Other stops, including
merger, disruption, wrong remnants and timeouts, still apply. The 10,000-year
spacing does not guarantee that brief eccentric phases will be observed.

To repeat an isolated remnant grid with the selected prebuilt runtime rather
than the installed MSE, specify both `--runtime-variant hpreece` and
`--runtime-directory .runtimes/hpreece` to
`python -m bhns_scatter.mse_interface.calibration`. Isolated stars use
`NS_model=0`, `ECSNe_model=0`, no kicks, no flybys and no binary interactions;
non-NS/BH endpoints are logged and omitted from the CSV. These results do not
guarantee the remnant types of interacting triples.

MSE collision-start events now retain a `collision_snapshot` in the result's
`events`: event-time body identities, types, masses, radii, spin vectors,
positions and velocities, plus any binary orbits and angular-momentum vectors.
Time is in years, mass in solar masses, length in au, velocity in au/yr and
spin in rad/yr; angular-momentum vectors use MSE's native units. Non-finite
snapshot values are recorded as `null`. Events are processed after each
`evolve` call; `details.collision_time_yr` is the event time, whereas the result
`time` is the time returned by that call.

With event-aware mergers enabled, the runner uses the collision pair's actual
types, masses, spin and secular orbital state rather than the previous
checkpoint to classify a BH-NS merger. A measured bound orbital eccentricity is
reported as `details.eccentricity`, with `eccentricity_source` and, when a
threshold is configured, `eccentric_at_collision`. This is a merger-time
measurement, **not** proof that a first threshold crossing was observed.
MSE's `eccentric_collision` flag is not used as a substitute: its criterion is
different and also includes unbound encounters. The 0.9 detection threshold
does not change `circular_merger_e_max`, which selects the disruption model.
The default yield analysis counts all `bhns_tidal_disruption` outcomes, not
only those with `eccentric_at_collision`; filter the event details separately
when studying high-eccentricity mergers.

When essential information is unavailable or invalid, including a direct
N-body collision without a recorded binary orbit, or a BH whose configured spin
was not yet assigned, the outcome is `merger_unresolved`, with `reasons` in
`details`. The case remains in the unresolved yield bounds and can be selected
for later investigation or rerun. Rerunning with unchanged settings does not
guarantee resolution. To rerun a case without replacing its existing result,
pass its ID and a new output directory to `bhns_scatter.workload.run`. A lost
body without a collision snapshot is also
unresolved in this mode. The eccentricity may still be recorded for an
unresolved case when the secular orbit is available.

Event-aware classification is disabled by default to preserve old workload
semantics; the legacy mode can still use the previous checkpoint and can
misclassify a pair that formed and merged in one interval. Neither mode
implements a continuous e=0.9 crossing detector. The ZLK and other earlier
stops can also prevent later collisions from being followed.

Generate and run from the project root:

```bash
.venv/bin/python -m bhns_scatter.workload.generate \
  --config configs/moemults_common_100_e08.json
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  .venv/bin/python -u -m bhns_scatter.workload.batch \
  --workload ../experiments/workloads/moemults_common_100_e08 \
  --out ../experiments/results/moemults_common_100_e08
```

Generation refuses to overwrite an existing workload. Run the batch command
again to reuse validated result files and retry workers without results.
Native error/wall-time results remain cached outcomes; a retry with different
physics or budgets needs a separately configured workload/result directory.

The serial batch driver launches a fresh process for every case, holds an
exclusive output-directory lock, and applies the configured 180-second wall
budget to the whole worker process, including startup. Native MSE also receives
the configured limit. It records progress atomically in `batch_status.json` and
worker diagnostics under `logs/`. Crashes and externally killed timeouts do not
become success-shaped result files: they remain missing/unresolved and appear
as `worker_failed` or `process_timeout` in progress. Native error/wall-time
outcomes also remain unresolved. `all_attempted` means every case was attempted,
not that every physical outcome was resolved. The command exits nonzero if
any cases remain unresolved.

Open [moemults_exploration.ipynb](../notebooks/moemults_exploration.ipynb).
Its optional dependencies are in [notebook requirements](../notebooks/requirements.txt):

```bash
.venv/bin/python -m pip install -r notebooks/requirements.txt
```

Append labeled workload/result pairs to `RUNS` to combine samples. The shared
`analysis.samples.collect_samples` helper checks case, sampling and settings
provenance and preserves all requested cases. Duplicate labels or identical
workload/result pairs are rejected to prevent double counting. Missing, running,
failed and timed-out cases are shown separately from physical outcomes.

The notebook plots initial inner/outer periods against their initial
eccentricities for BH-NS checkpoint candidates above e=0.8; eccentric BH-NS
mergers from other runs use a different marker. Periods use the appropriate
hierarchical enclosed masses. Gray background points include pending initial
conditions and must not be interpreted as physical non-events. If there are no
detections, the plot says so rather than inventing points. Re-run all cells to
refresh results; the saved notebook/PNG is a dated snapshot, not an automatic
live dashboard. Different priors/thresholds/configurations can be compared
visually but are not automatically pooled into a rate estimate.
