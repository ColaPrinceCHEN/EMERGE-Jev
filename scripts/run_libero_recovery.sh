#!/usr/bin/env bash
set -euo pipefail
root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
source "$root/configs/machine.env"
export PYTHONPATH="$root/src:$root/third_party/EMERGE-Policy${PYTHONPATH:+:$PYTHONPATH}"
export CUDA_VISIBLE_DEVICES="" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1
export MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa XLA_PYTHON_CLIENT_PREALLOCATE=false
export NO_PROXY=127.0.0.1,localhost no_proxy=127.0.0.1,localhost
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 LP_NUM_THREADS=2
export TORCHDYNAMO_DISABLE="${TORCHDYNAMO_DISABLE:-1}"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd "$root"
exec "$EMERGE_SIM_PYTHON" -u scripts/run_libero_recovery.py "$@"
