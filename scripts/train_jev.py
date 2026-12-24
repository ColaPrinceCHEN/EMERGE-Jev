#!/usr/bin/env python3
"""Select physical GPUs, check inputs, then launch Jev training.

Use --check-only to inspect the configuration without loading model weights.
GPU indices are resolved to UUIDs so CUDA's device ordering cannot change the
selection. This does not reserve the cards.
"""
import argparse
import json
import os
from pathlib import Path
import sys

from gpu_health import query_gpus


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("stage1", "rlcd", "direct", "sft"))
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--gpu", type=int, help="Physical nvidia-smi GPU index (default: 7)")
    selection.add_argument("--gpus", type=int, nargs="+", help="One or more physical nvidia-smi GPU indices")
    parser.add_argument("--config", type=Path)
    parser.add_argument("--steps", type=int)
    parser.add_argument("--batch-size", type=int, help="Total number of examples per optimizer step")
    parser.add_argument("--out", type=Path, help="New directory for this training run")
    parser.add_argument("--resume", type=Path, help="Trainer checkpoint containing model and optimizer state")
    parser.add_argument("--resume-on-single-gpu", action="store_true",
                        help="Resume a distributed checkpoint on one GPU using rank 0's random state")
    parser.add_argument("--min-free-mib", type=int, default=0, help="Minimum available memory on each selected GPU")
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()
    gpus = args.gpus or [7 if args.gpu is None else args.gpu]
    if min(gpus) < 0 or len(set(gpus)) != len(gpus):
        parser.error("GPU indices must be distinct and nonnegative")
    if args.steps is not None and args.steps < 1:
        parser.error("steps must be positive")
    if args.min_free_mib < 0:
        parser.error("--min-free-mib must be nonnegative")
    if args.resume_on_single_gpu and len(gpus) != 1:
        parser.error("--resume-on-single-gpu requires exactly one selected GPU")
    root = Path(__file__).resolve().parents[1]
    template = "direct" if args.stage == "sft" else args.stage
    config_path = (args.config or root/f"configs/train-{template}-a100.json").resolve()
    config = json.loads(config_path.read_text())
    stream_passes = config.get("stream_passes")
    if stream_passes is not None and args.steps is not None:
        parser.error("streaming training uses stream_passes and the final decision count instead of --steps")
    expected_mode = "sft" if args.stage in ("direct", "sft") else args.stage
    if config["mode"] != expected_mode:
        parser.error("Selected stage and configuration mode do not match")
    batch_size = config.get("batch_size", 4) if args.batch_size is None else args.batch_size
    if batch_size < len(gpus):
        parser.error(f"Global batch size must be at least the GPU count. Use --batch-size {len(gpus)} or more.")
    devices = query_gpus(gpus)
    selected = []
    for rank, index in enumerate(gpus):
        gpu = devices[index]
        selected.append({
            "physical_gpu": index, "gpu_uuid": gpu.uuid, "gpu_name": gpu.name,
            "free_MiB_now": gpu.free_mib,
            "free_GiB_now": round(gpu.free_mib / 1024, 2) if gpu.free_mib is not None else None,
            "gpu_utilization_percent_now": gpu.utilization,
            "gpu_recovery_action": gpu.recovery_action,
            "logical_device": f"cuda:{rank}",
        })

    def local(path):
        path = Path(path).expanduser()
        return path if path.is_absolute() else root/path

    errors = []
    validation_input = "stream_manifest" if config.get("stream_manifest") else "dev"
    for field in ("train", validation_input):
        path = local(config[field])
        if not path.is_file() or path.stat().st_size == 0:
            errors.append(f"Missing or empty {field} decisions: {path}")
    network = config["network"]
    model = local(network["model_path"])
    if not (model/"config.json").is_file() or not (model/"tokenizer_config.json").is_file():
        errors.append(f"Model configuration/tokenizer missing: {model}")
    if network.get("checkpoint"):
        checkpoint = local(network["checkpoint"])
        if not (checkpoint/"jevlocal.json").is_file():
            errors.append(f"Earlier training-stage checkpoint missing: {checkpoint}")
    resume = args.resume or config.get("resume")
    if args.resume_on_single_gpu and not resume:
        parser.error("--resume-on-single-gpu requires a resume checkpoint")
    if resume and not (local(resume) / "training.pt").is_file():
        errors.append(f"Training state is missing: {resume}")
    out = local(args.out or config["out"])
    if out.exists():
        errors.append(f"Output already exists; choose a fresh output directory: {out}")
    gpu_errors = [f"Physical GPU {index} is unavailable ({gpu.unavailable_reason})"
                  for index, gpu in devices.items() if gpu.unavailable_reason]
    device_report = selected[0] if len(gpus) == 1 else {"devices": selected, "world_size": len(gpus)}
    print(json.dumps({
        "config": str(config_path), **device_report,
        "training_parameters": {"mode": config["mode"], "dtype": network["dtype"],
            "max_context_tokens": network["max_context_tokens"],
            "rationales": network["rationales"], "global_batch_size": batch_size,
            "learning_rate": config["learning_rate"],
            "steps": (args.steps or config["steps"]) if stream_passes is None else None,
            "stream_passes": stream_passes},
        "input_files_present": not errors, "problems": errors + gpu_errors,
        "model_loaded": False, "training_started": False,
    }, indent=2), flush=True)
    if errors or gpu_errors:
        return 2
    if any(device["free_MiB_now"] < args.min_free_mib for device in selected):
        print(f"Waiting for at least {args.min_free_mib} MiB free on every selected GPU.", file=sys.stderr)
        return 3
    if args.check_only:
        return 0
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=",".join(device["gpu_uuid"] for device in selected), HF_HUB_OFFLINE="1")
    env["PYTHONPATH"] = str(root/"src") + (os.pathsep+env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    if len(gpus) == 1:
        command = [sys.executable, "-m", "emerge_jev", "fit"]
    else:
        command = [sys.executable, "-m", "torch.distributed.run", "--standalone",
                   f"--nproc-per-node={len(gpus)}", "--module", "emerge_jev", "fit", "--distributed"]
    command.extend(["--config", str(config_path), "--device", "cuda:0"])
    if args.steps is not None:
        command.extend(["--steps", str(args.steps)])
    if args.batch_size is not None:
        command.extend(["--batch-size", str(args.batch_size)])
    if args.out is not None:
        command.extend(["--out", str(out)])
    if args.resume is not None:
        command.extend(["--resume", str(local(args.resume))])
    if args.resume_on_single_gpu:
        command.append("--resume-on-single-gpu")
    os.chdir(root)
    os.execve(sys.executable, command, env)


if __name__ == "__main__":
    raise SystemExit(main())
