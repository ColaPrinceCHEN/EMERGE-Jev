#!/usr/bin/env bash
set -euo pipefail

root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
cd "$root"
source configs/machine.env
formal="$root/artifacts/libero40-formal-online"
[[ -s "$formal/dataset-complete.json" ]] && exit 0

start_if_needed() {
  local unit=$1 state
  shift
  state=$(systemctl --user show "$unit.service" -p ActiveState --value)
  if [[ "$state" == active || "$state" == activating || "$state" == reloading ]]; then return; fi
  systemctl --user reset-failed "$unit.service" >/dev/null 2>&1 || true
  if ! systemd-run --user --unit="$unit" --property=WorkingDirectory="$root" "$@"; then
    systemctl --user is-active --quiet "$unit.service"
  fi
}

if [[ ! -s "$formal/replay-audit.json" ]]; then
  start_if_needed libero40-formal-replay --property=Nice=10 --property=CPUQuota=1200% \
    /bin/bash "$formal/replay.sh"
fi

run=$(cat artifacts/new-server/libero-training-prep-path.txt)
mapfile -t teacher_hashes < "$formal/teacher-weights.txt"
blobs="$run/ollama-models/blobs"
model="$blobs/${teacher_hashes[0]}"
projector="$blobs/${teacher_hashes[1]}"
if [[ ! -s "$model" || ! -s "$projector" ]]; then
  printf '%s\n' 'The frozen local teacher files are missing.' >&2
  exit 2
fi
start_if_needed libero40-formal-teacher --property=CPUQuota=1600% --property=Nice=10 \
  --setenv=CUDA_VISIBLE_DEVICES=-1 "$run/ollama-runtime/lib/ollama/llama-server" \
  --model "$model" --mmproj "$projector" --alias libero-teacher:8b --gpu-layers 0 --no-mmproj-offload \
  --host 127.0.0.1 --port 11488 --offline --no-webui --no-jinja --chat-template chatml --parallel 2 \
  --ctx-size 8192 --threads 8 --threads-batch 12 --image-min-tokens 64 --image-max-tokens 256 --log-verbosity 3

start_if_needed libero40-formal-label --property=Nice=10 --property=Restart=on-failure --property=RestartSec=25 \
  --setenv=PYTHONPATH="$root/src" --setenv=CUDA_VISIBLE_DEVICES='' --setenv=OMP_NUM_THREADS=1 \
  --setenv=MKL_NUM_THREADS=1 --setenv=HF_HUB_OFFLINE=1 --setenv=NO_PROXY=127.0.0.1,localhost \
  --setenv=no_proxy=127.0.0.1,localhost "$EMERGE_AGENT_PYTHON" -u "$root/scripts/prepare_libero40_online.py" \
  --root "$formal" --workers 2
