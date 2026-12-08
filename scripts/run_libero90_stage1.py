#!/usr/bin/env python3
"""Prepare the LIBERO-90 demonstrations and train Jev Stage 1 on two GPUs."""

import argparse
from contextlib import contextmanager, ExitStack, suppress
from datetime import datetime
from fcntl import flock, LOCK_EX, LOCK_NB
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
from time import monotonic, sleep

from emerge_jev.io import file_hash, publish, read_json, write_json
from emerge_jev.jevlocal.network import default_model_path
from emerge_jev.jevlocal.stream import DecisionStream
from evaluate_libero_checkpoints import gpu_selection, server
from gpu_health import query_gpus


ROOT = Path(__file__).resolve().parents[1]
RAW_REPO = "yifengzhu-hf/LIBERO-datasets"
RAW_REVISION = "f13aa24a3da8c43c7225569f28c562979fa0e35a"
PROFILE = "libero90"
SUITE = "libero_90"
CPU_ENV = {"CUDA_VISIBLE_DEVICES": "", "MUJOCO_GL": "osmesa", "LIBGL_ALWAYS_SOFTWARE": "1",
           "NUMBA_DISABLE_JIT": "1", "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1",
           "LP_NUM_THREADS": "2", "NO_PROXY": "127.0.0.1,localhost", "no_proxy": "127.0.0.1,localhost"}


def require_file(path):
    if not path.is_file() or not path.stat().st_size:
        raise FileNotFoundError(f"Missing or empty file: {path}")
    return path


def raw_inputs(directory, names):
    manifest = directory / "raw-manifest.json"
    downloads = sorted(f"{SUITE}/{name}_demo.hdf5" for name in names)
    reference = {"repo": RAW_REPO, "revision": RAW_REVISION}
    if not manifest.is_file():
        from huggingface_hub import snapshot_download

        print(f"Downloading the pinned LIBERO-90 demonstrations (about 66.7 GB) to {directory}.", flush=True)
        snapshot_download(RAW_REPO, repo_type="dataset", revision=RAW_REVISION,
                          local_dir=directory, token=False, allow_patterns=downloads, max_workers=4)
        files = {name: require_file(directory / name).stat().st_size for name in downloads}
        write_json(manifest, {**reference, "files": files})
    stored = read_json(manifest)
    if any(stored.get(key) != value for key, value in reference.items()) or set(stored["files"]) != set(downloads):
        raise ValueError(f"Raw dataset manifest differs from the pinned task set: {manifest}")
    for name, size in stored["files"].items():
        if require_file(directory / name).stat().st_size != size:
            raise ValueError(f"Raw demonstration size changed: {directory / name}")
    return manifest


def teacher_files(args):
    prep = args.teacher_root
    if prep is None:
        path = require_file(ROOT / "artifacts/new-server/libero-training-prep-path.txt")
        prep = Path(path.read_text().strip())
    weights = require_file(args.teacher_weights).read_text().strip().splitlines()
    if len(weights) != 2 or any(Path(name).name != name for name in weights):
        raise ValueError("The teacher weights file needs two blob filenames, model first and projector second.")
    binary = require_file(prep / "ollama-runtime/lib/ollama/llama-server")
    model, projector = (require_file(prep / "ollama-models/blobs" / name) for name in weights)
    return binary, model, projector


@contextmanager
def child(command, log, *, extra_env=None):
    with log.open("ab") as output:
        proc = subprocess.Popen(command, cwd=ROOT, stdout=output, stderr=subprocess.STDOUT,
                                env={**os.environ, **(extra_env or {})}, start_new_session=True)
        try:
            yield proc, log
        finally:
            if proc.poll() is None:
                with suppress(ProcessLookupError):
                    os.killpg(proc.pid, signal.SIGTERM)
                try:
                    proc.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    with suppress(ProcessLookupError):
                        os.killpg(proc.pid, signal.SIGKILL)
                    proc.wait()


def start_preparation(stack, args, work, manifest, count):
    binary, model, projector = teacher_files(args)
    binding = {"driver_sha256": file_hash(args.driver_config), "raw_sha256": file_hash(manifest),
               "model_path": str(args.model_path)}
    binding_file = work / "replay-binding.json"
    if binding_file.exists():
        if read_json(binding_file) != binding:
            raise ValueError(f"Replay inputs differ from the existing cache at {work}")
    else:
        write_json(binding_file, binding)
    teacher_text = args.teacher_weights.read_text(encoding="utf-8")
    teacher_file = work / "teacher-weights.txt"
    if teacher_file.exists():
        if teacher_file.read_text(encoding="utf-8") != teacher_text:
            raise ValueError("The selected teacher differs from the existing work directory.")
    else:
        publish(teacher_file, teacher_text)
    address = f"http://127.0.0.1:{args.teacher_port}"
    command = [binary, "--model", model, "--mmproj", projector, "--alias", "libero-teacher:8b",
               "--gpu-layers", "0", "--no-mmproj-offload", "--host", "127.0.0.1", "--port", str(args.teacher_port),
               "--offline", "--no-webui", "--no-jinja", "--chat-template", "chatml", "--parallel", "2",
               "--ctx-size", "8192", "--threads", "8", "--threads-batch", "12",
               "--image-min-tokens", "64", "--image-max-tokens", "256", "--log-verbosity", "3"]
    stack.enter_context(server(command, args.teacher_port, "", work / "teacher.log", health="/health",
                               extra_env=CPU_ENV))
    replay_env = {**CPU_ENV, "PYTHONPATH": os.pathsep.join((str(ROOT / "src"), str(ROOT / "third_party/EMERGE-Policy"),
                                                           os.environ.get("PYTHONPATH", "")))}
    processes = []
    for worker in range(args.replay_workers):
        ids = ",".join(str(task_id) for task_id in range(worker, count, args.replay_workers))
        command = [args.sim_python, "-u", "-m", "emerge_jev.benchmarks.collect_libero_stream",
                   "--source", "formal", "--formal-bootstrap-first", "--suite", SUITE, "--task-ids", ids,
                   "--raw", manifest.parent, "--driver-config", args.driver_config, "--output", work,
                   "--points", "6", "--seed", "7"]
        processes.append(stack.enter_context(child(command, work / f"replay-{worker}.log", extra_env=replay_env)))
    label = [sys.executable, "-u", ROOT / "scripts/prepare_libero40_online.py", "--profile", PROFILE,
             "--root", work, "--raw-manifest", manifest, "--model-path", args.model_path, "--url", address]
    processes.append(stack.enter_context(child(label, work / "labels.log", extra_env=CPU_ENV)))
    return processes


def check_children(processes):
    for proc, log in processes:
        if proc.poll() not in (None, 0):
            raise RuntimeError(f"Process exited with code {proc.returncode}. See {log}.")
    return all(proc.poll() == 0 for proc, _ in processes)


def training_config(work, model_path):
    config = work / "stage1-libero90-seed-7.json"
    ready = read_json(work / "ready.json")
    dev = work / "dev.jsonl"
    stream = DecisionStream(work / "train.sqlite")
    if (ready["profile"] != PROFILE or Path(ready["config"]) != config
            or ready["config_sha256"] != file_hash(config) or ready["dev_sha256"] != file_hash(dev)
            or ready["stream_id"] != stream.identity or stream.status()[0] < 4):
        raise ValueError(f"LIBERO-90 training data no longer matches {work / 'ready.json'}")
    if Path(read_json(config)["network"]["model_path"]) != model_path:
        raise ValueError(f"Model path differs from the checked configuration at {config}")
    return config


def run(args, names):
    work = args.work_dir
    work.mkdir(parents=True, exist_ok=True)
    with (work / "launcher.lock").open("a") as lock, ExitStack() as preparation_stack:
        try:
            flock(lock, LOCK_EX | LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError(f"A LIBERO-90 launcher is already using {work}") from error
        config_path, complete = work / "ready.json", work / "dataset-complete.json"
        preparation = []
        if not complete.is_file():
            manifest = raw_inputs(args.raw_dir, names)
            preparation = start_preparation(preparation_stack, args, work, manifest, len(names))
            print(f"Preparing CPU traces and labels. Progress: {work / 'labels.log'}", flush=True)
        if args.prepare_only:
            while not check_children(preparation):
                sleep(5)
            require_file(complete)
            print(f"LIBERO-90 data ready: {training_config(work, args.model_path)}", flush=True)
            return

        while not config_path.is_file():
            if check_children(preparation):
                raise RuntimeError(f"Preparation finished without publishing {config_path}")
            sleep(5)
        config = training_config(work, args.model_path)
        output = work / f"training-{datetime.now():%Y%m%d-%H%M%S-%f}"
        command = [sys.executable, ROOT / "scripts/train_jev.py", "stage1", "--gpus", *map(str, args.gpus),
                   "--config", config, "--out", output, "--min-free-mib", str(args.min_free_mib)]
        if args.resume:
            command.extend(["--resume", args.resume])
        next_report = 0
        while True:
            if check_children(preparation):
                preparation_stack.close()
            gpus, problems = gpu_selection(args.gpus, args.min_free_mib)
            if gpus:
                publish(work / "latest-training-path.txt", f"{output}\n", overwrite=True)
                log = output.with_suffix(".log")
                print(f"Starting two-GPU Stage 1. Progress: {log}", flush=True)
                with child(command, log, extra_env={"PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
                                                     "PYTHONUNBUFFERED": "1"}) as (trainer, _):
                    while trainer.poll() is None:
                        if check_children(preparation):
                            preparation_stack.close()
                        sleep(5)
                if trainer.returncode == 0:
                    require_file(output / "checkpoint/jevlocal.json")
                    require_file(complete)
                    print(f"Final checkpoint: {output / 'checkpoint'}", flush=True)
                    return
                if trainer.returncode != 3 or output.exists():
                    raise RuntimeError(f"Training exited with code {trainer.returncode}. See {log}.")
            elif monotonic() >= next_report:
                print("Waiting for the selected GPUs. " + ", ".join(problems), flush=True)
                next_report = monotonic() + 30
            sleep(5)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpus", type=int, nargs=2, metavar=("GPU1", "GPU2"))
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--prepare-only", action="store_true")
    mode.add_argument("--check-only", action="store_true")
    parser.add_argument("--resume", type=Path, help="Resume a checkpoint from this LIBERO-90 dataset")
    parser.add_argument("--work-dir", type=Path, default=ROOT / "artifacts/libero90-formal-online")
    parser.add_argument("--raw-dir", type=Path,
                        default=Path(os.environ.get("EMERGE_DATA_ROOT", ROOT / "data")) / "libero90-raw")
    parser.add_argument("--driver-config", type=Path, default=ROOT / "configs/libero-local.json")
    parser.add_argument("--sim-python", default=os.environ.get("EMERGE_SIM_PYTHON", sys.executable))
    parser.add_argument("--model-path", type=Path, default=Path(default_model_path()))
    parser.add_argument("--teacher-root", type=Path, help="Local llama-server runtime and model blobs parent")
    parser.add_argument("--teacher-weights", type=Path, default=ROOT / "artifacts/libero40-formal-online/teacher-weights.txt")
    parser.add_argument("--teacher-port", type=int, default=11492)
    parser.add_argument("--replay-workers", type=int, default=6)
    parser.add_argument("--min-free-mib", type=int, default=40960)
    args = parser.parse_args()
    if args.gpus is None and not (args.prepare_only or args.check_only):
        parser.error("specify two physical GPU indices with --gpus GPU1 GPU2")
    if args.gpus and (min(args.gpus) < 0 or len(set(args.gpus)) != 2):
        parser.error("GPU indices must be distinct and nonnegative")
    count = read_json(ROOT / "configs/libero-experiment.json")["suites"][SUITE]["tasks"]
    if not 1 <= args.replay_workers <= count or not 1024 <= args.teacher_port <= 65535 or args.min_free_mib < 0:
        parser.error("invalid replay worker count, teacher port, or GPU memory threshold")
    args.work_dir, args.raw_dir, args.model_path = (path.expanduser().resolve() for path in
                                                   (args.work_dir, args.raw_dir, args.model_path))
    if args.resume:
        args.resume = args.resume.expanduser().resolve()
        require_file(args.resume / "training.pt")
    if args.gpus:
        query_gpus(args.gpus)
    require_file(args.model_path / "config.json")
    require_file(args.model_path / "tokenizer_config.json")
    index = args.model_path / "model.safetensors.index.json"
    shards = set(read_json(index)["weight_map"].values()) if index.is_file() else {"model.safetensors"}
    for shard in shards:
        require_file(args.model_path / shard)
    driver = read_json(args.driver_config)
    source = Path(driver["libero"]["libero_source_path"])
    names = [path.stem for path in (source / "libero/libero/bddl_files" / SUITE).glob("*.bddl")]
    if len(names) != count:
        parser.error(f"expected {count} LIBERO-90 BDDL tasks at {source}, found {len(names)}")
    if not (args.work_dir / "dataset-complete.json").is_file():
        if not shutil.which(args.sim_python):
            parser.error(f"simulator Python is unavailable: {args.sim_python}")
        teacher_files(args)
    if args.check_only:
        print(f"Found {count} LIBERO-90 tasks. Raw data: {args.raw_dir}. Work directory: {args.work_dir}.")
        return
    run(args, names)


if __name__ == "__main__":
    main()
