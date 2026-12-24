# EMERGE-Jev

**A trainable decision model for closed-loop robot manipulation.**

EMERGE-Jev uses a Qwen3-based decision model to score task completion,
recovery, and skill selection. The harness turns the selected skill into
a tool call. The motion policy uses OpenPI π0.5 on LIBERO and a LeRobot
π0.5 checkpoint on RoboTwin 2.0.

[LIBERO-40 checkpoint](https://huggingface.co/ColaPrince/EMERGE-Jev-LIBERO40)
· [EMERGE-Policy](https://github.com/EMERGE-Policy/EMERGE-Policy)
· [LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO)

```mermaid
flowchart LR
    O[Instruction, observations, and tool feedback] --> J[Jev decision model]
    J --> H[Harness]
    H --> T[Perception and verification tools]
    H --> P[OpenPI π0.5]
    T --> O
    P --> E[LIBERO environment]
    E --> O
```

## Quick start

Use Python 3.11 and install a PyTorch build appropriate for your GPU.
The decision service can run independently of the robot runtime.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[model]' huggingface_hub
python -m emerge_jev validate-data --input examples/format-only.jsonl
```

Download the **25,854-step Stage 1** checkpoint with an account that has
access to the model repository. The script below also writes a local
inference configuration from the checkpoint metadata.

```bash
hf auth login
python - <<'PY'
import json
from pathlib import Path

from huggingface_hub import snapshot_download

checkpoint = Path(snapshot_download(
    "ColaPrince/EMERGE-Jev-LIBERO40",
    local_dir="checkpoints/emerge-jev-libero40",
)).resolve()
metadata = json.loads((checkpoint / "jevlocal.json").read_text())
config = Path("artifacts/serve-libero40.json")
config.parent.mkdir(exist_ok=True)
config.write_text(json.dumps({
    **metadata["network"], "checkpoint": str(checkpoint),
}, indent=2) + "\n")
PY

CUDA_VISIBLE_DEVICES=0 python -m emerge_jev serve \
  --config artifacts/serve-libero40.json --device cuda:0 --port 8231
```

From another terminal, submit one decision. The response includes the
selected option and a probability for each candidate.

```bash
curl --fail -H 'Content-Type: application/json' \
  --data @examples/decision.json http://127.0.0.1:8231/decide
```

## Evaluate on five benchmarks

Use the [setup and evaluation guide (中文)](migration/UNIFIED_EVAL_ZH.md)
for installation, physical GPU selection, checkpoint overrides and resume.
The same launcher supports `40`, `90`, `pro`, `plus`, `robotwin` and
`all`. The plan runs without model downloads or GPU access.

```bash
bash scripts/run_jev_eval.sh task20 --model all --plan
bash scripts/run_jev_eval.sh task20 --model pro --gpus 0 1 --check-only
bash scripts/run_jev_eval.sh task20 --model pro --gpus 0 1 --wait-for-gpus
bash scripts/run_jev_eval.sh task20 --summary
```

`task20` uses 20 episodes per base task across conditions, seed 7 and a
900-second rollout budget. This gives 800 LIBERO-40, 1,800 LIBERO-90,
800 Pro, 800 Plus and 1,000 RoboTwin episodes. Pro defaults to LIBERO-40.
RoboTwin uses the latest formal RoboTwin Jev run or an explicit
RoboTwin `--checkpoint`. Plus excludes training variants before sampling. Rerun the
same command to resume. Reports live in `artifacts/jev-eval/task20/`.

## Training

The trainer supports direct supervised decisions, rationale-based Stage 1
training, and Stage 2 RLCD. Start from the labeled decision format shown
in `examples/format-only.jsonl`. Create train and validation splits by
episode to keep their decision records separate.

```bash
hf download Qwen/Qwen3-1.7B --local-dir checkpoints/Qwen3-1.7B
python -m emerge_jev split --input data/labeled.jsonl --out data/decisions --seed 7
CUDA_VISIBLE_DEVICES=0 python -m emerge_jev fit \
  --config configs/train-stage1.json --device cuda:0
```

`configs/train-stage1.json` is a short training example. Adjust its base
model path, split paths, and training budget for your experiment.
One training example is a typed decision with an observed state, a question,
legal candidates, and a label or target distribution.

### Train Jev on LIBERO-90

Follow the [LIBERO-90 setup guide](migration/LIBERO90_ZH.md) for a new
checkout. Select two physical GPU indices from `nvidia-smi`.

```bash
bash scripts/setup_libero90.sh
bash scripts/run_libero90_stage1.sh --gpus 2 6
```

The launcher downloads the pinned LIBERO-90 HDF5 demonstrations on the
first run (about 66.7 GB), replays them on CPU, and annotates the Jev
decisions with the local vision teacher. It starts Stage 1 with Qwen3-1.7B
once the validation set and initial training decisions are ready. The
remaining labels are added while the trainer runs. The run uses seed 7,
a global batch size of 4, and three passes over the final decision stream.
Each of the 90 tasks contributes 40 expert and 10 interrupted training
trajectories plus 10 held-out expert validation trajectories.

Use `--prepare-only` to build the dataset before the GPUs are available.
The installer sets up the pinned Qwen base and CPU teacher. Existing local
teacher installations can be supplied via `--teacher-root` and `--teacher-weights`.

```bash
bash scripts/run_libero90_stage1.sh --prepare-only
tail -f artifacts/libero90-formal-online/labels.log
```

Training progress is written to `updates.jsonl` in the run directory.
`artifacts/libero90-formal-online/latest-training-path.txt` records that
directory, which contains the final `checkpoint/` after training.

### Adapt and evaluate Jev on LIBERO-Pro

Follow the [new-server setup guide](migration/LIBERO_PRO_ZH.md) to install
the pinned runtime and download the LIBERO-40 Jev initialization.

```bash
bash scripts/run_libero_pro_stage1.sh --gpus 0 1
bash scripts/run_libero_pro_eval.sh --gpus 0 1 --checkpoint checkpoints/emerge-jev-libero40
```

Stage 1 starts from the 25,854-step LIBERO-40 checkpoint with a fresh
optimizer. Frozen OpenPI π0.5 generates rollouts on the Position and Task
perturbations. The simulator supplies completion labels and the local
vision teacher labels recovery and skill selection. Training uses 400
rollouts and validation uses 160. The paired evaluation uses 800 held-out
episodes. Use `--checkpoint` with the new Pro checkpoint to evaluate it
on the same episodes.

### Adapt and evaluate Jev on LIBERO-Plus

Follow the [new-server setup guide](migration/LIBERO_PLUS_ZH.md) to install
the pinned simulator, assets, and model weights.

```bash
bash scripts/run_libero_plus_eval.sh --gpus 0 1 --work-dir artifacts/libero-plus-eval-before
bash scripts/run_libero_plus_stage1.sh --gpus 0 1
```

The default protocol groups all perturbations of each canonical task in one
split. Stage 1 uses the 25,854-step LIBERO-40 initialization, 392 training
rollouts, and 140 validation rollouts. The paired evaluation uses 2,093
held-out variants across all seven perturbation dimensions. For the unadapted
LIBERO-40 checkpoint, `--full-robustness` evaluates all 10,030 official variants.

### Train and evaluate Jev on RoboTwin 2.0

Follow the [RoboTwin 2.0 setup guide](migration/ROBOTWIN2_ZH.md) for the
CUDA toolkit, isolated simulation and policy environments, and model downloads.
Install the Jev Python environment and select two physical GPU indices.

```bash
bash scripts/setup_robotwin2.sh
bash scripts/run_robotwin2_stage1.sh --gpus 2 6 --check-only
bash scripts/run_robotwin2_stage1.sh --gpus 2 6
RUN=$(cat artifacts/robotwin2-qwen-formal/latest-training-path.txt)
bash scripts/run_robotwin2_eval.sh --gpus 2 6 --checkpoint "$RUN/checkpoint" --smoke --scene clean
```

RoboTwin Stage 1 starts independently from Qwen3-1.7B on 50 tasks.
Each task supplies 45 training demonstrations and 5 held-out demonstrations
from [RoboTwin Clean](https://huggingface.co/datasets/TianxingChen/RoboTwin2.0).
A local Qwen3-VL teacher labels three decisions at four observations per
episode. One pass over 27,000 decisions takes 6,750 updates. During evaluation,
Jev selects how soon to reobserve and replan with the frozen
[RoboTwin π0.5 policy](https://huggingface.co/SidneyXie/pi05_robotwin).
Only simulator success counts. Remove `--smoke --scene clean` for 10 trials
per task on each of Clean and Randomized. Add `--mode policy` for the
standalone π0.5 baseline, omitting the Jev checkpoint.

## LIBERO evaluation

Use separate environments for the Jev model, EMERGE simulation, and OpenPI
policy services. The pinned upstream sources and the local runtime patches
can be installed with the following command.

```bash
python scripts/fetch_reference_sources.py
python scripts/configure_machine.py --env-only --env-root /path/to/envs \
  --model-root /path/to/checkpoints --data-root /path/to/data
```

Install the simulator and policy environments following the upstream
EMERGE-Policy setup. Use `requirements-runtime.txt` and
`requirements-benchmarks.txt` for the additional benchmark dependencies.
Provide the official LIBERO assets, the `pi05_libero` checkpoint, and
the perception and verification services required by the selected
Agent configuration.

`scripts/run_libero_series.sh` wraps the LIBERO, LIBERO-Plus, and
LIBERO-Pro runners. Try an official initial state with a dry run to verify
the task and resource configuration.

```bash
bash scripts/run_libero_series.sh libero \
  --suite libero_spatial --task-ids 0 --trials-per-task 1 --seed 7 \
  --output-dir artifacts/libero-smoke --dry-run
```

For a full rollout, configure the model service discovery and an EMERGE
Agent config for the target host. `scripts/evaluate_libero_checkpoints.py`
accepts a training run, a checkpoint, an Agent config, and a profile.
The `libero40` profile covers Spatial, Object, Goal, and Long. The
`libero90` profile evaluates the 90-task suite separately.
The evaluator writes official task success, wall-clock rollout time, and
action steps for each episode.

## Project layout

One checkout contains all dataset references, experiment protocols and
runtime drivers. The setup scripts populate repository-local data,
checkpoints and dependency directories. Machine-specific environment
settings are generated in `configs/machine.env`.

| Benchmark | Experiment settings | Setup guide |
| --- | --- | --- |
| LIBERO-40 and LIBERO-90 | [libero-experiment.json](configs/libero-experiment.json) | [LIBERO-90](migration/LIBERO90_ZH.md) |
| LIBERO-Pro | [libero-pro-experiment.json](configs/libero-pro-experiment.json) | [LIBERO-Pro](migration/LIBERO_PRO_ZH.md) |
| LIBERO-Plus | [libero-plus-experiment.json](configs/libero-plus-experiment.json) | [LIBERO-Plus](migration/LIBERO_PLUS_ZH.md) |

The [benchmark resource lock](configs/benchmarks.lock.json) records the
upstream data revisions. By default, setup and launchers use `data/`,
`checkpoints/`, `third_party/`, `.venv/`, and `artifacts/` inside the
checkout. The setup flags can point large files at another disk.

| Path | Purpose |
| --- | --- |
| `src/emerge_jev/jevlocal` | Decision model, training, calibration, and HTTP service |
| `src/emerge_jev/decision` | Harness state, decisions, and skill binding |
| `src/emerge_jev/integration` | EMERGE runtime integration |
| `src/emerge_jev/benchmarks` | Benchmark adapters and recovery experiments |
| `configs`, `scripts`, `tests` | Experiment settings, launchers, and regression tests |

See [Third-party notices](THIRD_PARTY_NOTICES.md) for the upstream
runtime, algorithms, and dependencies used in this project.
