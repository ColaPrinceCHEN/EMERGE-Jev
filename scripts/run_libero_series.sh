#!/usr/bin/env bash
# Keep the simulator in EmergePolicy and the Qwen/Harness runtime in jevlocal.
set -euo pipefail
PROJECT_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
if [[ -f "${PROJECT_ROOT}/configs/machine.env" ]]; then source "${PROJECT_ROOT}/configs/machine.env"; fi
SIM_PYTHON="${EMERGE_SIM_PYTHON:-python}"
AGENT_PYTHON="${EMERGE_AGENT_PYTHON:-python}"
export PYTHONPATH="${PROJECT_ROOT}/src:${PROJECT_ROOT}/third_party/EMERGE-Policy${PYTHONPATH:+:${PYTHONPATH}}"
export NUMBA_DISABLE_JIT=1
export MUJOCO_GL="${MUJOCO_GL:-egl}"
export PYTHONDONTWRITEBYTECODE=1
cd "${PROJECT_ROOT}"
exec "${SIM_PYTHON}" -m emerge_jev.benchmarks.libero_series "$@" \
  --decision-config "${EMERGE_DECISION_CONFIG:-${PROJECT_ROOT}/configs/harness.json}" \
  --agent-python "${AGENT_PYTHON}" --watchdog-python "${SIM_PYTHON}"
