#!/usr/bin/env bash
set -euo pipefail

root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
cd "$root"
source configs/machine.env
formal="$root/artifacts/libero40-formal-online"
prep_unit=libero40-formal-label.service
export PYTHONPATH="$root/src${PYTHONPATH:+:$PYTHONPATH}"

mode=''
unit=libero40-stage1-gpu57
gpu_ids=5,7
gpu_args=(--gpus 5 7)
worker_args=()
any_gpu=0
while (($#)); do
  case "$1" in
    --check|--worker) mode=$1; shift ;;
    --gpu)
      if [[ ! "${2:-}" =~ ^(0|[1-9][0-9]*)$ ]]; then
        printf '%s\n' '--gpu needs a nonnegative physical GPU index.' >&2
        exit 2
      fi
      if (( any_gpu )); then printf '%s\n' 'Choose --gpu or --any-gpu.' >&2; exit 2; fi
      gpu_ids=$2
      unit="libero40-stage1-gpu$2"
      gpu_args=(--gpu "$2")
      worker_args=(--gpu "$2")
      shift 2
      ;;
    --any-gpu)
      if ((${#worker_args[@]})); then printf '%s\n' 'Choose --gpu or --any-gpu.' >&2; exit 2; fi
      any_gpu=1
      unit=libero40-stage1-any-gpu
      worker_args=(--any-gpu)
      shift
      ;;
    *) printf '%s\n' 'Usage: start_libero40_gpu57.sh [--gpu INDEX | --any-gpu] [--check]' >&2; exit 2 ;;
  esac
done

gpu_memory() {
  local query=(--query-gpu=index,memory.free --format=csv,noheader,nounits)
  if (( any_gpu )); then nvidia-smi "${query[@]}"; else nvidia-smi --id="$gpu_ids" "${query[@]}"; fi
}

gpus_ready() {
  awk -F, -v ids="$gpu_ids" '
    BEGIN { n = split(ids, selected, ",") }
    NF == 2 && $2 + 0 >= 40960 { ready[$1 + 0] = 1 }
    END { for (i = 1; i <= n; i++) if (!ready[selected[i]]) exit 1 }
  '
}

pick_gpu() {
  awk -F, 'NF == 2 && $2 + 0 >= 40960 && $2 + 0 > best { best = $2 + 0; index_number = $1 + 0 }
    END { if (best) print index_number }'
}

choose_ready_gpus() {
  if (( any_gpu )); then
    local chosen
    chosen=$(pick_gpu)
    if [[ -z "$chosen" ]]; then return 1; fi
    gpu_args=(--gpu "$chosen")
    return 0
  fi
  gpus_ready
}

check_ready_files() {
  "$EMERGE_AGENT_PYTHON" - "$formal" <<'PY'
from pathlib import Path
import shutil, sys
from emerge_jev.io import file_hash, read_json
from emerge_jev.jevlocal.stream import DecisionStream
from emerge_jev.jevlocal.trainer import TrainingConfig

root = Path(sys.argv[1])
manifest = read_json(root / 'ready.json')
config = root / 'stage1-libero40-seed-7.json'
dev = root / 'dev.jsonl'
database = root / 'train.sqlite'
if Path(manifest['config']) != config or file_hash(config) != manifest['config_sha256']:
    raise SystemExit('The formal config no longer matches its validated manifest.')
if file_hash(dev) != manifest['dev_sha256']:
    raise SystemExit('The frozen validation data no longer matches its validated manifest.')
settings = TrainingConfig(**read_json(config))
stream = DecisionStream(database)
count, sealed = stream.status()
if settings.seed != 7 or settings.mode != 'stage1' or Path(settings.train) != database or Path(settings.dev) != dev:
    raise SystemExit('Unexpected dataset or training mode in the formal config.')
if stream.identity != manifest['stream_id'] or count < settings.batch_size:
    raise SystemExit('The training queue differs from the validated queue or lacks an initial batch.')
if settings.stream_passes is None:
    raise SystemExit('The formal config must use the streaming trainer.')
if not sealed:
    import subprocess
    status = subprocess.check_output(['systemctl', '--user', 'show', 'libero40-formal-label.service',
                                      '-p', 'ActiveState', '--value'], text=True).strip()
    if status not in {'active', 'activating', 'reloading'}:
        raise SystemExit('The ongoing label producer is not active. Check libero40-formal-label.service.')
if shutil.disk_usage(root).free < 64 * 1024**3:
    raise SystemExit('The checkpoint filesystem has less than 64 GiB free.')
print(f'Validated LIBERO-40 seed 7, fixed validation set, {count} training decisions already available.', flush=True)
PY
}

preparation_status() {
  if [[ -s "$formal/prepare-status.json" ]]; then
    cat "$formal/prepare-status.json"
    printf '%s ' 'Validation label files already published:'
    find "$formal/labels-dev" -maxdepth 1 -type f -name '*.jsonl' | wc -l
  else
    printf '%s\n' 'Waiting for the formal validation set and initial training queue.'
  fi
}

case "$mode" in
  --check)
    if [[ -s "$formal/ready.json" ]]; then check_ready_files; else preparation_status; fi
    printf '%s\n' 'Physical GPU index and free memory (MiB):'
    memory=$(gpu_memory)
    printf '%s\n' "$memory"
    if (( any_gpu )); then
      candidate=$(pick_gpu <<< "$memory")
      printf 'Automatic single-GPU selection: %s\n' "${candidate:-waiting for a GPU with 40 GiB free}"
    fi
    exit
    ;;
  --worker)
    bash scripts/ensure_libero40_preparation.sh
    while [[ ! -s "$formal/ready.json" ]]; do
      preparation_status
      prep_state=$(systemctl --user show "$prep_unit" -p ActiveState --value)
      if [[ "$prep_state" != active && "$prep_state" != activating && "$prep_state" != reloading ]]; then
        printf '%s\n' "Data preparation stopped ($prep_state). See journalctl --user -u $prep_unit." >&2
        exit 2
      fi
      sleep 20
    done
    check_ready_files
    config="$formal/stage1-libero40-seed-7.json"
    run_parent=$(mktemp -d "$formal/attempt-XXXXXXXX")
    output="$run_parent/training"
    export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONUNBUFFERED=1
    while :; do
      attempt=0
      until memory=$(gpu_memory 2>/dev/null) && choose_ready_gpus <<< "$memory"; do
        if (( attempt % 6 == 0 )); then
          if (( any_gpu )); then
            printf 'Waiting for any physical GPU with at least 40 GiB free.\n%s\n' "$memory"
          else
            printf 'Waiting for at least 40 GiB free on selected GPU(s) %s.\n%s\n' "$gpu_ids" "$memory"
          fi
        fi
        attempt=$((attempt + 1))
        sleep 5
      done
      check_ready_files
      "$EMERGE_AGENT_PYTHON" scripts/train_jev.py stage1 "${gpu_args[@]}" --config "$config" --out "$output" --check-only
      printf '%s\n' "$output" > "$formal/latest-training-path.txt"
      if "$EMERGE_AGENT_PYTHON" scripts/train_jev.py stage1 "${gpu_args[@]}" --config "$config" \
          --out "$output" --min-free-mib 40960; then
        exit 0
      else
        result=$?
        if [[ "$result" != 3 ]]; then exit "$result"; fi
      fi
    done
    ;;
  '')
    gpu_memory >/dev/null
    if ! systemctl --user is-active --quiet "$unit.service"; then
      systemctl --user reset-failed "$unit.service" >/dev/null 2>&1 || true
      if ! systemd-run --user --unit="$unit" --property=WorkingDirectory="$root" \
          /bin/bash "$root/scripts/start_libero40_gpu57.sh" --worker "${worker_args[@]}"; then
        systemctl --user is-active --quiet "$unit.service"
      fi
    fi
    printf '%s\n' "Started or already waiting. View progress with: journalctl --user -u $unit.service -f"
    ;;
esac
