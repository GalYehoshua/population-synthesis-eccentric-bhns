# Nyx campaign plan

## Goal

Run approximately one million independent triple simulations using a Slurm
array of chunks. Cluster-specific submission details and chunk size remain
undecided; no campaign is ready to submit yet.

## Proposed execution

- One array task requests one CPU and processes a fixed chunk sequentially.
  At most one case runs per task at a time, in a fresh subprocess.
- For zero-based array task `i`, chunk size `C`, and `N` cases, assign IDs
  from `i*C` through `min((i+1)*C, N)-1`. Handle the final partial chunk.
- The manifest holds global case IDs, initial conditions, and seeds.
  `manifest.idx` provides direct access to each case in `manifest.jsonl`.
  Repartitioning must not change case identities or seeds.
- Multiple array tasks may run concurrently across nodes. Ten nodes with
  96 cores each are a possible allocation, not a guarantee of 960 available
  tasks. Set array limits and resource requests after learning cluster policy.
- Enforce a hard per-case timeout around each subprocess. Allow for the job
  wall-time limit and shutdown signals: stop starting cases when there is
  insufficient time, record unfinished work, and exit visibly.

## Input, output and recovery

- Keep the generated workload and results outside the code directory. Freeze
  configuration, inputs, code and MSE runtime identity for the campaign.
- Shard per-case results across bounded directories to avoid a single directory
  containing a million files. Define the layout before implementation and
  update analysis and existing-result lookup together.
- Protect case ownership against duplicate concurrent execution. The current
  per-case writer does not provide such locking.
- Record each attempt and distinguish worker failure, process timeout, native
  error, wall time and physical outcomes. A zero worker exit code alone is not
  evidence of a resolved physical outcome.
- Resume only after validating result provenance. Current `run.py` reuses
  matching existing results, including cached error or wall-time outcomes;
  retries of those outcomes require an explicit policy, not blind reuse.
- Support a retry list of global case IDs independently of original node or
  chunk. A retry preserves settings and seed; changed physics, timeout or seed
  is a separately identified execution variant.
- Avoid shared appends to a single file and a shared batch status lock. Plan
  output retention and optional post-run compaction; checkpoint histories for
  every case may be expensive.

## Implementation and validation

1. Measure pilot runtime distribution, failures, memory use, result size and
   filesystem behavior before selecting a chunk size and output policy.
2. Implement a scheduler-independent chunk runner with per-case subprocess
   isolation, timeouts, safe shutdown, ownership and per-attempt status.
3. Implement sharded result lookup and analysis compatibility, preserving old
   workloads and results.
4. Implement sparse retry lists, provenance checks and restart behavior.
5. Test chunk boundaries, final partial chunks, duplicate ownership, failures,
   native timeouts, interrupts, retry and resume; verify physical and technical
   outcomes are not confused.
6. Fill in and review `submit.sh` for the target cluster, then run a small
   end-to-end pilot before scaling up.

## Decisions still needed

- Cluster account, partition, array size and throttle, job wall-time and
  filesystem policies; working directory and Python/MSE runtime installation.
- Chunk size, number of simultaneous tasks, per-case time budget and shutdown
  margin, based on measurements and allocation limits.
- Result sharding, history retention, retry eligibility and attempt provenance.
- Whether initial inputs should be split for transfer or filesystem performance;
  begin with one indexed manifest unless the pilot justifies splitting it.

`submit.sh` is a deliberately non-submittable sketch. The existing
`workload.run` executes one case, and `workload.batch` is a serial local runner;
neither implements this array-chunk plan.
