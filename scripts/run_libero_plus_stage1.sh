#!/usr/bin/env bash
set -euo pipefail

root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
cd "$root"
if [[ -f configs/machine.env ]]; then source configs/machine.env; fi
export PYTHONPATH="$root/src${PYTHONPATH:+:$PYTHONPATH}"
exec "${EMERGE_AGENT_PYTHON:-python}" -u scripts/run_libero_plus.py stage1 "$@"
