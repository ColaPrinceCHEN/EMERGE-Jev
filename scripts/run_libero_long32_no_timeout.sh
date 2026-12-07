#!/usr/bin/env bash
# Evaluate failed and unrun Long episodes without a wall-clock limit.
set -euo pipefail
root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
source "$root/configs/machine.env"

run="$root/artifacts/libero40-resume18000-20261127-231718"
previous="$root/artifacts/libero130-jev25854-seed7-guard900-followup/validation/step-025854"
out="$root/artifacts/libero-long-jev25854-seed7-chunk32-no-timeout"

export PYTHONPATH="$root/src:$root/third_party/EMERGE-Policy"
export TORCHDYNAMO_DISABLE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
cd "$root"
exec "$EMERGE_AGENT_PYTHON" -u scripts/evaluate_libero_checkpoints.py \
    --run "$run" --checkpoint "$run/checkpoint" \
    --gpus 5 6 --policy-min-free-mib 20480 --profile libero40 --task libero_10 all \
    --official-initial-states --local-vision-cuda --followup-from "$previous" \
    --trials-per-task 50 --max-agent-feedback-rounds 0 \
    --no-episode-timeout --harness-config "$root/configs/harness-libero-guard.json" \
    --workers 2 --output-dir "$out" "$@"
