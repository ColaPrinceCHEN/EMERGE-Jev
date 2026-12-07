#!/usr/bin/env bash
# Retry the unfinished Spatial episodes and start the other four suites at trial 0.
set -euo pipefail
root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
source "$root/configs/machine.env"

run="$root/artifacts/libero40-resume18000-20261127-231718"
spatial="$root/artifacts/libero130-jev25854-seed7/validation/step-025854/libero_spatial"
out="$root/artifacts/libero130-jev25854-seed7-retry900"

export PYTHONPATH="$root/src:$root/third_party/EMERGE-Policy"
export TORCHDYNAMO_DISABLE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
cd "$root"
exec "$EMERGE_AGENT_PYTHON" -u scripts/evaluate_libero_checkpoints.py \
  --run "$run" --checkpoint "$run/checkpoint" \
  --gpus 2 6 --profile libero130 --official-initial-states --local-vision-cuda \
  --retry-failures-from "$spatial" --trials-per-task 50 --episode-timeout-s 900 \
  --task libero_object all --task libero_goal all --task libero_10 all --task libero_90 all \
  --output-dir "$out" "$@"
