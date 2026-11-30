#!/usr/bin/env bash
# Draft only: DO NOT submit until the chunk runner and site settings exist.
#SBATCH --cpus-per-task=1
#
# Before submission, configure the site-specific account, partition, wall time,
# array range and concurrency limit, plus any required log paths and modules.
# One zero-based array task will process one chunk, sequentially.
#
# The future chunk runner must read the workload size from sampling.json,
# map SLURM_ARRAY_TASK_ID to a bounded case range, and run each case in a fresh
# subprocess with a hard timeout and safe shutdown. It must also record and
# resume attempts safely; workload.run currently runs only a single case.

printf '%s\n' 'Draft only: configure the cluster and implement the chunk runner before submission.' >&2
exit 1
