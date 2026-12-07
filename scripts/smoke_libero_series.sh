#!/usr/bin/env bash
set -euo pipefail
PROJECT_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
if [[ -f "${PROJECT_ROOT}/configs/machine.env" ]]; then source "${PROJECT_ROOT}/configs/machine.env"; fi
SIM_PYTHON="${EMERGE_SIM_PYTHON:-python}"
export PYTHONPATH="${PROJECT_ROOT}/src:${PROJECT_ROOT}/third_party/EMERGE-Policy${PYTHONPATH:+:${PYTHONPATH}}"
export NUMBA_DISABLE_JIT=1
export PYTHONDONTWRITEBYTECODE=1
# Software rendering keeps this dependency check independent of busy GPUs.
export MUJOCO_GL="${MUJOCO_GL:-osmesa}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
cd "${PROJECT_ROOT}"
exec "${SIM_PYTHON}" -m emerge_jev.benchmarks.smoke "$@"
