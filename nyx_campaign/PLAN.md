# Nyx million-case campaign

The approved campaign uses one mixed-metallicity config at
`configs/moemults_1m_3z_e09.json`. Case ID `i` uses metallicity `i % 3`, giving:

- 333,334 cases at Z=0.03;
- 333,333 cases at Z=0.016;
- 333,333 cases at Z=0.002.

Run the complete bootstrap and submission with one login-node command:

```bash
bash nyx_campaign/submit.sh
```

If Nyx does not auto-detect Python 3.11-3.14:

```bash
NYX_PYTHON=/path/to/python3.14 bash nyx_campaign/submit.sh
```

The launcher validates the config, creates the venv and isolated hpreece
runtime when missing, atomically generates the workload, and submits
`job.sh`. Seven array tasks request one exclusive 96-core node each. Every task
owns a balanced contiguous case range and runs at most 96 fresh case subprocesses
at once. Each subprocess has a 360-second hard timeout.

Results use 1,000-file shards and retain the normal per-case JSON content.
Only technical failures and timeouts retain logs. Slurm, chunk status and
attempt records are written independently per array task. A rerun validates and
reuses complete result files; missing results are resumed.

Candidate replay selection is separate:

```bash
.venv/bin/python -m bhns_scatter.workload.select \
  --workload ../experiments/workloads/moemults_1m_3z_e09 \
  --results ../experiments/results/moemults_1m_3z_e09 \
  --out ../experiments/results/moemults_1m_3z_e09/candidates
```

The default selection contains checkpoint eccentric BH-NS systems, tidal
disruptions, plunges and unresolved mergers. Add
`--min-eccentricity 0.9` to restrict entries with a recorded eccentricity.
The output includes `candidate_index.json` and `replay_case_ids.txt`.
