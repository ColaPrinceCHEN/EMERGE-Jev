#!/usr/bin/env bash
# Time a fixed LIBERO-40 set, one episode at a time, on physical GPU 0.
set -euo pipefail
root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
source "$root/configs/machine.env"

trials="${1:-1}"
check="${2:-}"
if [[ ! "$trials" =~ ^([1-9]|[1-4][0-9]|50)$ || ( -n "$check" && "$check" != "--check-only" ) || $# -gt 2 ]]; then
    printf 'Usage: %s [trials per task, 1-50] [--check-only]\n' "$0" >&2
    exit 2
fi
check_args=()
if [[ -n "$check" ]]; then
    check_args+=("$check")
fi
run="$root/artifacts/libero40-resume18000-20261127-231718"
out="$root/artifacts/libero40-jev25854-timing-gpu0-trials$trials"

export PYTHONPATH="$root/src:$root/third_party/EMERGE-Policy"
export TORCHDYNAMO_DISABLE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 XLA_PYTHON_CLIENT_PREALLOCATE=false
cd "$root"
"$EMERGE_AGENT_PYTHON" -u scripts/evaluate_libero_checkpoints.py \
    --run "$run" --checkpoint "$run/checkpoint" \
    --gpus 0 --min-free-mib 44032 --port-base 18260 \
    --profile libero40 --official-initial-states --local-vision-cuda \
    --harness-config "$root/configs/harness-libero-guard.json" \
    --trials-per-task "$trials" --episode-timeout-s 900 \
    --max-agent-feedback-rounds 0 --workers 1 --output-dir "$out" "${check_args[@]}"

if [[ -z "$check" ]]; then
    "$EMERGE_AGENT_PYTHON" scripts/summarize_libero40.py "$out/validation/step-025854" \
        --trials-per-task "$trials" --out "$out/efficiency.json"
fi
