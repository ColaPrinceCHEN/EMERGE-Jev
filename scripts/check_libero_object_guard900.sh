#!/usr/bin/env bash
# Replay two deferred Object episodes and one successful control at the same budgets.
set -euo pipefail
root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
source "$root/configs/machine.env"
run="$root/artifacts/libero40-resume18000-20261127-231718"
out="$root/artifacts/libero-object-jev25854-seed7-guard900-pilot"
export PYTHONPATH="$root/src:$root/third_party/EMERGE-Policy"
export TORCHDYNAMO_DISABLE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
cd "$root"
exec "$EMERGE_AGENT_PYTHON" -u scripts/evaluate_libero_checkpoints.py \
  --run "$run" --checkpoint "$run/checkpoint" --gpus 2 6 \
  --task libero_object 6,7,8 --trials-per-task 1 --official-initial-states \
  --episode-timeout-s 900 --max-agent-feedback-rounds 0 --local-vision-cuda \
  --harness-config "$root/configs/harness-libero-guard.json" --output-dir "$out" "$@"
