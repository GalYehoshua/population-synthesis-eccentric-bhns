#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT="$(cd "${SCRIPT_DIR}/.." && pwd)"
CODE_ROOT="$(cd "${PROJECT}/.." && pwd)"
CONFIG="${PROJECT}/configs/moemults_1m_3z_e09.json"
WORKLOAD="${CODE_ROOT}/experiments/workloads/moemults_1m_3z_e09"
RESULTS="${CODE_ROOT}/experiments/results/moemults_1m_3z_e09"
RUNTIME="${PROJECT}/.runtimes/hpreece"
VENV="${NYX_VENV:-${PROJECT}/.venv}"

# SITE SETTING: leave unset for auto-detection, or set e.g.
# NYX_PYTHON=/path/to/python3.14 bash nyx_campaign/submit.sh
find_python() {
    local candidate version major minor
    if [[ -n "${NYX_PYTHON:-}" ]]; then
        command -v "${NYX_PYTHON}" >/dev/null 2>&1 || {
            printf 'NYX_PYTHON is not executable: %s\n' "${NYX_PYTHON}" >&2
            exit 2
        }
        printf '%s\n' "${NYX_PYTHON}"
        return
    fi
    for candidate in python3.14 python3.13 python3.12 python3.11 python3.10 python3; do
        command -v "${candidate}" >/dev/null 2>&1 || continue
        version="$("${candidate}" -c 'import sys; print(f"{sys.version_info.major}.{sys.version_info.minor}")')"
        IFS=. read -r major minor <<<"${version}"
        if [[ "${major}" -eq 3 && "${minor}" -ge 10 && "${minor}" -le 14 ]]; then
            printf '%s\n' "${candidate}"
            return
        fi
    done
    printf 'No supported Python 3.10-3.14 was found. Set NYX_PYTHON to a supported interpreter.\n' >&2
    exit 2
}

BASE_PYTHON="$(find_python)"
PYTHON_VERSION="$("${BASE_PYTHON}" -c 'import sys; print(f"{sys.version_info.major}.{sys.version_info.minor}")')"
if ! "${BASE_PYTHON}" -c 'import sys; raise SystemExit(not (3, 10) <= sys.version_info[:2] < (3, 15))'; then
    printf 'Python %s is unsupported for MoeMults (requires >=3.10,<3.15).\n' "${PYTHON_VERSION}" >&2
    exit 2
fi

if [[ ! -x "${VENV}/bin/python" ]]; then
    printf 'Creating project venv with %s (%s)\n' "${BASE_PYTHON}" "${PYTHON_VERSION}"
    "${BASE_PYTHON}" -m venv "${VENV}"
    "${VENV}/bin/python" -m pip install --upgrade pip
    "${VENV}/bin/python" -m pip install -r "${PROJECT}/requirements.txt"
else
    VENV_VERSION="$("${VENV}/bin/python" -c 'import sys; print(f"{sys.version_info.major}.{sys.version_info.minor}")')"
    if ! "${VENV}/bin/python" -c 'import sys; raise SystemExit(not (3, 10) <= sys.version_info[:2] < (3, 15))'; then
        printf 'Existing venv uses unsupported Python %s. Remove it or set NYX_VENV to another path.\n' \
            "${VENV_VERSION}" >&2
        exit 2
    fi
    if ! "${VENV}/bin/python" -c 'import numpy, numba, bhns_scatter' >/dev/null 2>&1; then
        "${VENV}/bin/python" -m pip install -r "${PROJECT}/requirements.txt"
    fi
fi

PYTHON="${VENV}/bin/python"
mkdir -p "${CODE_ROOT}/experiments/workloads" "${CODE_ROOT}/experiments/results"

if [[ ! -f "${CODE_ROOT}/MoeMults/best_fits.py" ]]; then
    printf 'Missing MoeMults source: %s\n' "${CODE_ROOT}/MoeMults/best_fits.py" >&2
    exit 2
fi
if [[ ! -f "${RUNTIME}/mse.py" || ! -f "${RUNTIME}/libmse.so" ]]; then
    if [[ -d "${RUNTIME}" ]]; then
        printf 'Runtime directory is incomplete; remove or replace %s before retrying.\n' "${RUNTIME}" >&2
        exit 2
    fi
    "${PYTHON}" -m bhns_scatter.mse_interface.prepare \
        --variant hpreece --destination "${RUNTIME}" --jobs 8
fi

cd "${PROJECT}"
"${PYTHON}" -m bhns_scatter.workload.generate --config "${CONFIG}" --validate-only >/dev/null
if [[ ! -f "${WORKLOAD}/sampling.json" ]]; then
    printf 'Generating one-million-case workload at %s\n' "${WORKLOAD}"
    "${PYTHON}" -m bhns_scatter.workload.generate --config "${CONFIG}"
else
    "${PYTHON}" -m bhns_scatter.workload.generate \
        --config "${CONFIG}" --verify-workload >/dev/null
fi

mkdir -p "${RESULTS}" "${SCRIPT_DIR}/slurm"
export NYX_VENV="${VENV}"
sbatch "${SCRIPT_DIR}/job.sh"
