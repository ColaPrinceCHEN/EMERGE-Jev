#!/usr/bin/env bash
# Usage: bash scripts/run_jev_eval.sh task20 --model pro --gpus 0 1 [--check-only]
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
if [[ -f configs/machine.env ]]; then source configs/machine.env; fi
export PYTHONPATH="$PWD/src:$PWD/third_party/EMERGE-Policy"
export NO_PROXY=127.0.0.1,localhost no_proxy=127.0.0.1,localhost
export TORCHDYNAMO_DISABLE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export XLA_PYTHON_CLIENT_PREALLOCATE=false PYTHONDONTWRITEBYTECODE=1
export MPLCONFIGDIR="$PWD/artifacts/jev-eval/.matplotlib"
exec "${EMERGE_AGENT_PYTHON:-python3}" -u scripts/jev_eval.py "$@"
