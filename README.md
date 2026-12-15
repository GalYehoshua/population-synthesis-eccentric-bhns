# population-synthesis-eccentric-bhns
This repo contains: a heuristic sampling, integration with MoeMults by alexsy, integration with MSE for evolution, and overall pipeline to create scalable simulations to determine eccentric bhns interactions in triplets.

The editable project installs the `bhns_scatter` Python package:

```bash
python3.14 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
```

Python 3.14 is the supported campaign baseline. The project supports 3.11-3.14;
Python 3.15 currently conflicts with the project's NumPy < 2.4 constraint.

Use the `Makefile` on Linux. Native MSE evolution and the Nyx campaign are
Linux-only; do not attempt to load a Linux `libmse.so` from a Windows Python
process.

For isolated performance checks:

```bash
make prepare-mse VARIANT=hpreece
.venv/bin/python -m bhns_scatter.workload.benchmark \
  --workload ../experiments/workloads/<name> \
  --case-id 0 --mode loop
```

Use `--mode direct` only as a diagnostic. It evolves to `end_time` in one native
call and does not perform checkpoint-time spin assignment or stop classification.
