#!/usr/bin/env bash
set -euo pipefail
root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
cd "$root"
mkdir -p data/robotwin2
exec 9>>data/robotwin2/.setup.lock
if ! flock -n 9; then
    echo "RoboTwin setup is already running in this checkout. Check the existing terminal or tmux session." >&2
    exit 1
fi
if [[ -f configs/machine.env ]]; then source configs/machine.env; fi
export PYTHONPATH="$root/src${PYTHONPATH:+:$PYTHONPATH}"
agent="${EMERGE_AGENT_PYTHON:-python}"
sim="$root/.venv-robotwin-sim"
policy="$root/.venv-robotwin-policy"
train_only=false
eval_only=false
for flag in "$@"; do
    if [[ "$flag" == --eval-only ]]; then eval_only=true; fi
    if [[ "$flag" == --train-only ]]; then train_only=true; fi
done
if ! command -v uv >/dev/null && [[ -x "${EMERGE_MODEL_ROOT:-$root/checkpoints}/../tools/bin/uv" ]]; then
    export PATH="${EMERGE_MODEL_ROOT:-$root/checkpoints}/../tools/bin:$PATH"
fi
if ! command -v uv >/dev/null; then echo "Install uv first (python -m pip install uv)." >&2; exit 1; fi
"$agent" scripts/setup_robotwin2.py --checkouts-only "$@"
if [[ ! -x "$sim/bin/python" ]]; then uv venv --python 3.11 "$sim"; fi
if "$train_only"; then
    uv pip install --python "$sim/bin/python" h5py numpy==1.26.4 opencv-python-headless==4.10.0.84
else
    if [[ ! -x "$policy/bin/python" ]]; then uv venv --python 3.12 "$policy"; fi
    uv pip install --python "$policy/bin/python" -r requirements-robotwin-policy.txt
    uv pip install --python "$sim/bin/python" -r requirements-robotwin-sim.txt
    export CUDA_HOME="${CUDA_HOME:-/usr/local/cuda}"
    export PATH="$CUDA_HOME/bin:$PATH"
    export MAX_JOBS="${MAX_JOBS:-4}"
    if [[ ! -x "$CUDA_HOME/bin/nvcc" ]]; then echo "Set CUDA_HOME to a CUDA 12 toolkit (12.4 recommended)." >&2; exit 1; fi
    uv pip install --python "$sim/bin/python" --no-build-isolation --no-deps -e third_party/RoboTwin/envs/curobo
    # Apply the upstream loader adjustments only to this isolated simulation environment.
    sed -i -E 's/("r")(\))( as)/\1, encoding="utf-8")\3/g' "$sim/lib/python3.11/site-packages/sapien/wrapper/urdf_loader.py"
    sed -i 's/delta_twist) < 1e-4 or collide or not within_joint_limit/delta_twist) < 1e-4 or not within_joint_limit/' "$sim/lib/python3.11/site-packages/mplib/planner.py"
fi
if ! "$eval_only" && ! "$agent" -c 'from scripts.libero_teacher import teacher_files; teacher_files()' 2>/dev/null; then
    "$agent" scripts/libero_teacher.py
fi
"$agent" scripts/setup_robotwin2.py "$@"
