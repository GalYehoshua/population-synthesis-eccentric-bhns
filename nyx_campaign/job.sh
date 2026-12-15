#!/usr/bin/env bash
#SBATCH --job-name=bhns-1m-3z
#SBATCH --partition=ph_hagai
#SBATCH --array=0-6
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=96
#SBATCH --exclusive
#SBATCH --time=14-00:00:00
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --signal=B:TERM@300
#SBATCH --output=nyx_campaign/slurm/%x_%A_%a.out
#SBATCH --error=nyx_campaign/slurm/%x_%A_%a.err

set -euo pipefail

PROJECT="${BHNS_PROJECT:-${SLURM_SUBMIT_DIR}}"
PYTHON="${NYX_VENV:-${PROJECT}/.venv}/bin/python"
WORKLOAD="${PROJECT}/../experiments/workloads/moemults_1m_3z_e09"
RESULTS="${PROJECT}/../experiments/results/moemults_1m_3z_e09"
TASKS=7
WORKERS=96

export BHNS_JOB_DEADLINE_EPOCH="$(( $(date +%s) + 14 * 24 * 60 * 60 - 30 * 60 ))"
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMBA_NUM_THREADS=1

cd "${PROJECT}"
"${PYTHON}" -u -m bhns_scatter.workload.chunk \
    --workload "${WORKLOAD}" \
    --out "${RESULTS}" \
    --task-id "${SLURM_ARRAY_TASK_ID}" \
    --tasks "${TASKS}" \
    --workers "${WORKERS}" \
    --shard-size 1000
