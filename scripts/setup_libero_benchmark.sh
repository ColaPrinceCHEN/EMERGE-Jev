#!/usr/bin/env bash
set -euo pipefail

root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
cd "$root"
benchmark=${1:?Specify libero90, libero-pro or libero-plus}
shift
case "$benchmark" in
  libero90|libero-pro|libero-plus) ;;
  *) printf 'Unsupported benchmark: %s\n' "$benchmark" >&2; exit 2 ;;
esac
env_root="$root/.venv"
model_root="$root/checkpoints"
data_root="$root/data"
with_eval=0
while (($#)); do
  case "$1" in
    --env-root) env_root=${2:?Specify the environment directory}; shift 2 ;;
    --model-root) model_root=${2:?Specify the checkpoint directory}; shift 2 ;;
    --data-root) data_root=${2:?Specify the dataset directory}; shift 2 ;;
    --with-eval) with_eval=1; shift ;;
    --help|-h)
      printf 'Usage: setup_%s.sh [--with-eval] [--env-root DIR] [--model-root DIR] [--data-root DIR]\n' "${benchmark//-/_}"
      exit 0 ;;
    *) printf '%s\n' "Unexpected argument: $1" >&2; exit 2 ;;
  esac
done
command -v conda >/dev/null
command -v git >/dev/null
command -v nvidia-smi >/dev/null

python3 scripts/configure_machine.py --env-only --env-root "$env_root" \
  --model-root "$model_root" --data-root "$data_root"
# shellcheck source=/dev/null
source configs/machine.env
source_args=(--benchmark "$benchmark")
asset_args=()
if (( with_eval )); then
  source_args+=(--perception-code)
  asset_args+=(--with-eval)
fi
python3 scripts/fetch_reference_sources.py "${source_args[@]}"

make_env() {
  local env=$1
  if [[ ! -x "$ENV_ROOT/$env/bin/python" ]]; then
    conda create -y -p "$ENV_ROOT/$env" python=3.11
  fi
}
upstream="$root/third_party/EMERGE-Policy"
openpi="$upstream/third_party/openpi"
make_env jevlocal
"$EMERGE_AGENT_PYTHON" -m pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cu118
"$EMERGE_AGENT_PYTHON" -m pip install -r migration/requirements-jevlocal.txt -e .
make_env EmergePolicy
"$EMERGE_SIM_PYTHON" -m pip install torch==2.3.1 torchvision==0.18.1 --index-url https://download.pytorch.org/whl/cu121
"$EMERGE_SIM_PYTHON" -m pip install -r migration/requirements-EmergePolicy.txt -r requirements-benchmarks.txt
"$EMERGE_SIM_PYTHON" -m pip install --no-deps -e . -e "$upstream" -e "$openpi/packages/openpi-client"

if [[ "$benchmark" == libero90 ]] || (( with_eval )); then
  "$EMERGE_AGENT_PYTHON" scripts/libero_teacher.py
fi
if [[ "$benchmark" == libero90 ]]; then
  if (( ! with_eval )); then
    "$EMERGE_AGENT_PYTHON" scripts/download_libero_pro_assets.py --benchmark "$benchmark"
    printf '%s\n' 'LIBERO-90 training tools installed. The Stage 1 launcher downloads the demonstrations.'
    exit 0
  fi
fi
if ! "$ENV_ROOT/jevlocal/bin/hf" auth whoami >/dev/null 2>&1; then
  "$ENV_ROOT/jevlocal/bin/hf" auth login
fi

"$EMERGE_AGENT_PYTHON" -m pip install uv
jev_uv="$ENV_ROOT/jevlocal/bin/uv"
if [[ ! -x "$OPENPI_PYTHON" ]]; then
  "$jev_uv" venv --python "$EMERGE_AGENT_PYTHON" "$ENV_ROOT/pi05_server"
fi
(
  cd "$openpi"
  GIT_LFS_SKIP_SMUDGE=1 UV_LINK_MODE=copy UV_PROJECT_ENVIRONMENT="$ENV_ROOT/pi05_server" \
    "$jev_uv" sync --frozen --no-dev --python "$OPENPI_PYTHON"
)
"$jev_uv" pip install --python "$OPENPI_PYTHON" 'websockets>=16,<17' 'msgpack>=1.1,<2' 'httpx>=0.28,<1'

# Apply this patch in the OpenPI environment even if weights were copied from another host.
export EMERGE_OPENPI_SOURCE="$openpi"
"$OPENPI_PYTHON" - <<'PY'
from pathlib import Path
import os
import shutil
import transformers

source = Path(os.environ["EMERGE_OPENPI_SOURCE"])
assert transformers.__version__ == "4.53.2"
shutil.copytree(source / "src/openpi/models_pytorch/transformers_replace",
                Path(transformers.__file__).parent, dirs_exist_ok=True)
PY
if [[ ! -s "$OPENPI_CHECKPOINT/model.safetensors" ]]; then
  JAX_PLATFORMS=cpu CUDA_VISIBLE_DEVICES='' "$OPENPI_PYTHON" - <<'PY'
from pathlib import Path
from tempfile import TemporaryDirectory
import os
import shutil
import subprocess
import sys

from openpi.shared import download

source = Path(os.environ["EMERGE_OPENPI_SOURCE"])
target = Path(os.environ["OPENPI_CHECKPOINT"])
if target.exists():
    raise FileExistsError(f"Incomplete OpenPI checkpoint. Inspect {target} or select a new path.")
original = Path(download.maybe_download("gs://openpi-assets/checkpoints/pi05_libero"))
if not (original / "assets/physical-intelligence/libero/norm_stats.json").is_file():
    raise FileNotFoundError("Missing OpenPI LIBERO normalization statistics")
target.parent.mkdir(parents=True, exist_ok=True)
with TemporaryDirectory(prefix=".pi05-convert-", dir=target.parent) as temporary:
    staging = Path(temporary) / "checkpoint"
    subprocess.run([sys.executable, source / "examples/convert_jax_model_to_pytorch.py", "--checkpoint-dir", original,
                    "--config-name", "pi05_libero", "--output-path", staging, "--precision", "bfloat16"],
                   cwd=source, check=True)
    shutil.copytree(original / "assets", staging / "assets", dirs_exist_ok=True)
    staging.rename(target)
PY
fi
if (( with_eval )); then
  make_env perception_server
  "$EMERGE_PERCEPTION_PYTHON" -m pip install torch==2.7.1 torchvision==0.22.1 \
    --index-url https://download.pytorch.org/whl/cu118
  "$EMERGE_PERCEPTION_PYTHON" -m pip install -r requirements-runtime.txt \
    'websockets>=16,<17' 'msgpack>=1.1,<2' 'numpy<2' 'opencv-python<4.12' \
    einops pycocotools scipy hydra-core fvcore fairscale torchmetrics
  "$EMERGE_PERCEPTION_PYTHON" -m pip install -e "$upstream/third_party/vggt" -e "$upstream/third_party/sam3"
fi
"$EMERGE_AGENT_PYTHON" scripts/download_libero_pro_assets.py --benchmark "$benchmark" "${asset_args[@]}"
if [[ "$benchmark" == libero-plus ]]; then
  bash "$upstream/third_party/imagemagick_env/install.sh"
  plus_source="$upstream/third_party/libero_plus"
  plus_archive="$EMERGE_DATA_ROOT/benchmarks/libero-plus-download"
  plus_assets="$EMERGE_DATA_ROOT/benchmarks/libero-plus-assets"
  if [[ ! -f "$plus_assets/.installation.json" ]]; then
    "$EMERGE_AGENT_PYTHON" scripts/download_libero_plus_assets.py --directory "$plus_archive" --workers 8
  fi
  "$EMERGE_AGENT_PYTHON" scripts/install_libero_plus_assets.py --archive "$plus_archive/assets.zip" \
    --source "$plus_source" --destination "$plus_assets"
fi
printf '%s\n' "$benchmark assets installed."
if [[ "$benchmark" != libero90 ]]; then
  printf '%s\n' 'Start Ollama for label collection or legacy evaluation. run_jev_eval.sh starts its own vision service.'
fi
