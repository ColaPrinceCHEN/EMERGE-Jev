#!/usr/bin/env bash
# Continue the remaining Long episodes with a larger decision budget.
set -euo pipefail
root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
previous="$root/artifacts/libero-long-jev25854-seed7-chunk32-no-timeout/validation/step-025854"
out="$root/artifacts/libero-long-jev25854-seed7-chunk32-round80"

exec bash "$root/scripts/run_libero_long32_no_timeout.sh" \
    --followup-from "$previous" --output-dir "$out" --max-decision-rounds 80 "$@"
