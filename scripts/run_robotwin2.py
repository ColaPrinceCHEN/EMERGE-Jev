#!/usr/bin/env python3
"""Prepare Jev teacher labels, run two-GPU Stage 1, or evaluate in RoboTwin 2.0."""

import argparse
from contextlib import ExitStack
from datetime import datetime
from fcntl import flock, LOCK_EX, LOCK_NB
import os
from pathlib import Path
import subprocess
import sys
from time import sleep

from emerge_jev.benchmarks.robotwin2 import (
    LOCK, ROOT, TASKS, NODES, expected_counts, label_distribution, protocol, split_ids, verify,
)
from emerge_jev.io import digest, file_hash, publish, read_json, write_json, write_jsonl
from emerge_jev.jevlocal.data import assert_disjoint, read_rows
from emerge_jev.jevlocal.stream import DecisionStream
from evaluate_libero_checkpoints import evaluation_gpus, gpu_selection, server
from libero_teacher import teacher_files
from run_libero90_stage1 import CPU_ENV, child, require_file


def bind(path, data):
    if not path.exists():
        write_json(path, data)
    if read_json(path) != data:
        raise ValueError(f"Changed inputs at {path}. Use another --work-dir.")


def checkpoint(path):
    meta = read_json(require_file(path / "jevlocal.json"))
    for name in ("config.json", "tokenizer_config.json"):
        require_file(path / name)
    index = path / "model.safetensors.index.json"
    for name in set(read_json(index)["weight_map"].values()) if index.exists() else ["model.safetensors"]:
        require_file(path / name)
    if meta["format"] != "emerge_jev.local.v1" or meta["training_mode"] != "stage1":
        raise ValueError("Use a Jev Stage 1 checkpoint")
    return meta


def teacher(work, port, files, gpu=None):
    binary, model, projector = files
    command = [binary, "--model", model, "--mmproj", projector, "--alias", "robotwin-teacher",
               "--gpu-layers", "0", "--no-mmproj-offload", "--host", "127.0.0.1", "--port", str(port),
               "--offline", "--no-webui", "--no-jinja", "--chat-template", "chatml", "--parallel", "2",
               "--ctx-size", "8192", "--threads", "8", "--threads-batch", "12",
               "--image-min-tokens", "1024", "--image-max-tokens", "1280", "--log-verbosity", "3"]
    env = dict(CPU_ENV)
    if gpu:
        cuda = binary.parent / "cuda_v12"
        env.pop("CUDA_VISIBLE_DEVICES")
        env["LD_LIBRARY_PATH"] = os.pathsep.join((str(cuda), str(binary.parent), os.environ.get("LD_LIBRARY_PATH", "")))
        env["GGML_BACKEND_PATH"] = str(require_file(cuda / "libggml-cuda.so"))
        command[command.index("--gpu-layers") + 1] = "99"
        command.remove("--no-mmproj-offload")
    return server(command, port, gpu or "", work / "teacher.log", health="/health", extra_env=env)


def assemble(work, plan, network):
    from transformers import AutoConfig, AutoTokenizer
    from emerge_jev.jevlocal.network import NetworkConfig, encode_decision
    from emerge_jev.jevlocal.schema import Decision
    from prepare_libero40_online import distributed_dev_order

    p = plan["protocol"]
    tokenizer = AutoTokenizer.from_pretrained(network["model_path"], local_files_only=True)
    limit = AutoConfig.from_pretrained(network["model_path"], local_files_only=True).max_position_embeddings
    config = NetworkConfig(**network)
    splits = {}
    for split, ids in split_ids(p, plan["smoke"]).items():
        rows = []
        for i in ids:
            for task in plan["tasks"]:
                key = f"robotwin2:{task}:demo_clean:{i:02d}"
                items = read_rows(work / f"labels-{split}" / (key + ".jsonl"))
                if ([r["node"] for r in items] != list(NODES) * p["frames_per_demo"]
                        or any(r["episode_id"] != key or r["initial_state_id"] != key
                               or r["teacher_sha256"] != plan["teacher_sha256"]
                               or r.get("label_source") != "teacher_agent" or not r.get("teacher_evidence")
                               or r["state"]["task_id"] != TASKS.index(task) for r in items)):
                    raise ValueError(f"Inconsistent labels in {key}")
                for row in items:
                    encode_decision(Decision.from_dict(row), tokenizer, config, limit)
                rows.extend(items)
        splits[split] = rows
    assert_disjoint(splits["train"], splits["dev"])
    full = not plan["smoke"] and len(plan["tasks"]) == len(TASKS)
    counts = {name: label_distribution(rows, full=full and name == "train") for name, rows in splits.items()}
    print(f"Teacher labels: {counts}", flush=True)
    if len(counts["train"]["recovery"]) == 1:
        print("Warning: only one recovery label observed. Review the teacher evidence before interpreting recovery.")
    dev = work / "dev.jsonl"
    if not dev.exists():
        write_jsonl(dev, distributed_dev_order(splits["dev"]))
    if read_rows(dev) != distributed_dev_order(splits["dev"]):
        raise ValueError("The dev split changed")
    database = work / "train.sqlite"
    if not database.exists():
        DecisionStream.create(database)
    stream = DecisionStream(database)
    if not stream.status()[1]:
        stream.publish(splits["train"], seal=True)
    if stream.status() != (len(splits["train"]), 1):
        raise ValueError("Incomplete training stream")
    template = read_json(ROOT / "configs/train-stage1-a100.json")
    template.update(network=network, steps=plan["counts"]["updates"], train=str(database), dev=str(dev), out=str(work / "training"),
                    seed=p["seed"], stream_passes=p["training_passes"], batch_size=p["batch_size"],
                    checkpoint_backbone=True, stage1_ce_weight=p["stage1_ce_weight"],
                    keep_stream_checkpoints=1, save_every=p["save_every"],
                    eval_every=p["eval_every"], eval_limit=min(150, len(splits["dev"])))
    config_path = work / f"stage1-robotwin2-seed-{p['seed']}.json"
    bind(config_path, template)
    write_json(work / "ready.json", {"label_counts": counts, "config": str(config_path), "config_sha256": file_hash(config_path),
               "dev_sha256": file_hash(dev), "stream_id": stream.identity, "plan": digest(plan)})


def train(args, p, tasks, work, meta):
    if meta.get("calibration_protocol") or meta["mode"] != "rationale":
        raise ValueError("Adapt from an uncalibrated rationale-mode checkpoint")
    network = {**meta["network"], "model_path": str(args.checkpoint), "checkpoint": str(args.checkpoint)}
    counts = expected_counts(p, tasks, args.smoke)
    spec = read_json(ROOT / "configs/libero-teacher.lock.json")["blobs"]
    plan = {"recipe": "robotwin2-v4", "protocol": p, "tasks": tasks, "smoke": args.smoke, "data": str(args.data),
            "checkpoint": str(args.checkpoint), "checkpoint_meta": file_hash(args.checkpoint / "jevlocal.json"),
            "dataset": LOCK["dataset"]["revision"], "teacher_sha256": spec["model"]["sha256"],
            "projector_sha256": spec["projector"]["sha256"], "counts": counts}
    bind(work / "plan.json", plan)
    print(f"RoboTwin 2.0 | {len(tasks)} tasks | {counts}", flush=True)
    ready = work / "ready.json"
    if not ready.exists() or args.check_only:
        if not args.reader_python.is_file() or not args.data.is_dir():
            raise FileNotFoundError(f"Check {args.reader_python} and {args.data}. Run bash scripts/setup_robotwin2.sh --train-only")
        files = teacher_files()
        for path, name in zip(files[1:], ("model", "projector")):
            verify(path, spec[name])
        command = [args.reader_python, "-u", "-m", "emerge_jev.benchmarks.robotwin2_data", work,
                   "--url", f"http://127.0.0.1:{args.port_base}", "--workers", str(args.label_workers)]
        env = {**os.environ, **CPU_ENV}
        if args.check_only:
            subprocess.run(command + ["--check-only"], check=True, env=env)
            if not ready.exists():
                print("Raw inputs verified. Teacher labels have not yet been generated.")
                return
        else:
            gpu = None
            if args.teacher_device == "gpu":
                devices, issues = gpu_selection(args.gpus[:1], 10240)
                if issues:
                    raise RuntimeError("\n".join(issues))
                gpu = devices[0]
            print(f"Labeling with Qwen3-VL on {args.teacher_device}. Complete episodes are cached.", flush=True)
            with teacher(work, args.port_base, files, gpu):
                subprocess.run(command, check=True, env=env)
            assemble(work, plan, network)
    record = read_json(ready)
    stream = DecisionStream(work / "train.sqlite")
    config = Path(record["config"])
    if (record["plan"] != digest(plan) or stream.identity != record["stream_id"]
            or stream.status() != (counts["rows"]["train"], 1) or record["config_sha256"] != file_hash(config)
            or record["dev_sha256"] != file_hash(work / "dev.jsonl")):
        raise ValueError("The frozen RoboTwin training data changed")
    print(f"Training data ready at {config}", flush=True)
    if args.prepare_only:
        return
    output = work / f"training-{datetime.now():%Y%m%d-%H%M%S-%f}"
    command = [sys.executable, ROOT / "scripts/train_jev.py", "stage1", "--gpus", *map(str, args.gpus),
               "--config", config, "--out", output, "--min-free-mib", str(args.min_free_mib)]
    if args.resume:
        command.extend(["--resume", args.resume])
    if args.check_only:
        subprocess.run(command + ["--check-only"], check=True)
        return
    log = output.with_suffix(".log")
    while True:
        devices, issues = gpu_selection(args.gpus, args.min_free_mib)
        if not devices:
            print(f"Waiting for the selected GPUs. {issues}", flush=True)
            sleep(15)
            continue
        publish(work / "latest-training-path.txt", f"{output}\n", overwrite=True)
        print(f"Starting two-GPU Jev Stage 1. Progress: {log}", flush=True)
        with child(command, log, extra_env={"PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
                                             "PYTHONUNBUFFERED": "1"}) as (proc, _):
            code = proc.wait()
        if code == 0:
            require_file(output / "checkpoint/jevlocal.json")
            print(f"Final checkpoint: {output / 'checkpoint'}")
            return
        if code != 3 or output.exists():
            raise RuntimeError(f"Training failed with code {code}. See {log}")
        print(f"Waiting for {args.min_free_mib} MiB free on both GPUs {args.gpus}.", flush=True)
        sleep(15)


def evaluate(args, p, tasks, work, meta):
    if args.episode_timeout_s is not None:
        p = {**p, "episode_timeout_s": args.episode_timeout_s}
    scenes = p["test_scenes"] if args.scene == "both" else ["demo_" + args.scene]
    trials = 1 if args.smoke else args.trials_per_task or p["trials_per_task"]
    plan = {"protocol": p, "tasks": tasks, "scenes": scenes, "trials": trials, "mode": args.mode,
            "policy": str(args.policy), "policy_revision": LOCK["policy"]["revision"],
            "simulator": LOCK["simulator"], "checkpoint": str(args.checkpoint) if meta else None,
            "checkpoint_meta": file_hash(args.checkpoint / "jevlocal.json") if meta else None}
    bind(work / "plan.json", plan)
    print(f"Evaluation plan: {len(tasks) * len(scenes) * trials} episodes, {work}", flush=True)
    for name, spec in LOCK["policy"]["files"].items():
        verify(args.policy / name, spec, checksum=args.check_only)
    verify(args.policy / "paligemma_tokenizer.model", LOCK["tokenizer"])
    sim = ROOT / "third_party/RoboTwin"
    command = [args.sim_python, "-u", "-m", "emerge_jev.benchmarks.robotwin2_eval", work,
               "--policy-python", args.policy_python, "--port", str(args.port_base)]
    if args.check_only:
        subprocess.run(command + ["--check-only"], cwd=sim, check=True,
                       env={**os.environ, "CUDA_VISIBLE_DEVICES": ""})
        return
    if not meta:
        args.gpus = args.gpus[:1]
    devices = evaluation_gpus(args)
    with ExitStack() as stack:
        if meta:
            net = {**meta["network"], "model_path": str(args.checkpoint),
                   "checkpoint": str(args.checkpoint), "device": "cuda:0"}
            bind(work / "network.json", net)
            job = [sys.executable, "-c", "import sys,torch; from emerge_jev.cli import main; "
                   "torch.manual_seed(int(sys.argv[1])); main(sys.argv[2:])", str(p["seed"]),
                   "serve", "--config", work / "network.json",
                   "--port", str(args.port_base)]
            stack.enter_context(server(job, args.port_base, devices[1], work / "jev.log", health="/health"))
        env = {**os.environ, "CUDA_VISIBLE_DEVICES": devices[0], "HF_HUB_OFFLINE": "1", "OMP_NUM_THREADS": "2"}
        icd = Path("/usr/share/vulkan/icd.d/nvidia_icd.json")
        if icd.is_file():
            env.setdefault("VK_ICD_FILENAMES", str(icd))
        subprocess.run(command, cwd=sim, check=True, env=env)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("stage1", "eval"))
    parser.add_argument("--gpus", type=int, nargs=2, required=True, metavar=("GPU1", "GPU2"))
    parser.add_argument("--checkpoint", type=Path, default=Path(os.environ.get("EMERGE_MODEL_ROOT", ROOT / "checkpoints")) / "emerge-jev-libero40")
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--work-dir", type=Path)
    parser.add_argument("--protocol", type=Path, default=ROOT / "configs/robotwin2-experiment.json")
    parser.add_argument("--data", type=Path, default=ROOT / "data/robotwin2")
    parser.add_argument("--policy", type=Path, default=ROOT / "checkpoints/pi05_robotwin")
    parser.add_argument("--sim-python", type=Path, default=ROOT / ".venv-robotwin-sim/bin/python")
    parser.add_argument("--reader-python", type=Path)
    parser.add_argument("--policy-python", type=Path, default=ROOT / ".venv-robotwin-policy/bin/python")
    parser.add_argument("--teacher-device", choices=("cpu", "gpu"), default="gpu")
    parser.add_argument("--label-workers", type=int, choices=(1, 2), default=2)
    parser.add_argument("--port-base", type=int, default=18360)
    parser.add_argument("--min-free-mib", type=int)
    parser.add_argument("--policy-min-free-mib", type=int, default=20480)
    parser.add_argument("--wait-for-gpus", action="store_true")
    parser.add_argument("--episode-timeout-s", type=int)
    parser.add_argument("--smoke", action="store_true", help="One task, small split, separate work directory")
    parser.add_argument("--task", choices=TASKS, action="append")
    parser.add_argument("--mode", choices=("jev", "policy"), default="jev")
    parser.add_argument("--trials-per-task", type=int)
    parser.add_argument("--scene", choices=("clean", "randomized", "both"), default="both")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--check-only", action="store_true")
    group.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args()
    if args.min_free_mib is None:
        args.min_free_mib = 12288 if args.stage == "eval" else 40960
    if args.policy_min_free_mib <= 0 or (args.episode_timeout_s is not None and args.episode_timeout_s <= 0):
        parser.error("Use positive memory and timeout values")
    if len(set(args.gpus)) != 2 or min(args.gpus) < 0 or args.min_free_mib < 0 or not 1024 <= args.port_base <= 65535:
        parser.error("Select two distinct physical GPU indices, a valid memory threshold and port")
    if args.trials_per_task is not None and args.trials_per_task < 1:
        parser.error("Use at least one trial")
    if args.stage == "eval" and (args.prepare_only or args.resume):
        parser.error("--prepare-only and --resume are for Stage 1")
    if args.stage == "stage1" and (args.trials_per_task or args.scene != "both" or args.mode != "jev"):
        parser.error("--trials-per-task, --scene and --mode are for evaluation")
    if args.smoke and (args.trials_per_task or (args.task and len(args.task) > 1)):
        parser.error("--smoke supports one task and one trial per scene")
    if args.task and len(set(args.task)) != len(args.task):
        parser.error("Duplicate task")
    if args.resume:
        args.resume = args.resume.resolve()
        require_file(args.resume / "training.pt")
    for key in ("checkpoint", "data", "policy"):
        setattr(args, key, getattr(args, key).expanduser().resolve())
    args.sim_python = args.sim_python.absolute()
    args.reader_python = (args.reader_python or args.sim_python).absolute()
    args.policy_python = args.policy_python.absolute()
    os.environ["NO_PROXY"] = os.environ["no_proxy"] = "127.0.0.1,localhost"
    tasks = args.task or (["beat_block_hammer"] if args.smoke else list(TASKS))
    p = protocol(args.protocol)
    meta = checkpoint(args.checkpoint) if args.mode == "jev" else None
    profile = "formal" if args.stage == "stage1" else f"eval-{args.mode}-{datetime.now():%Y%m%d-%H%M%S}"
    if args.smoke:
        profile += "-smoke"
    elif args.task:
        profile += "-subset"
    work = (args.work_dir or ROOT / "artifacts" / f"robotwin2-{profile}").resolve()
    work.mkdir(parents=True, exist_ok=True)
    with (work / "launcher.lock").open("a") as lock:
        flock(lock, LOCK_EX | LOCK_NB)
        (train if args.stage == "stage1" else evaluate)(args, p, tasks, work, meta)


if __name__ == "__main__":
    main()
