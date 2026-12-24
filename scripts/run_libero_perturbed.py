#!/usr/bin/env python3
"""Shared two-GPU Stage 1 and evaluation launcher for perturbed LIBERO suites."""

import argparse
import copy
from math import ceil
from contextlib import ExitStack
from datetime import datetime
from fcntl import flock, LOCK_EX, LOCK_NB
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import sleep

from emerge_jev.benchmarks.libero_series import checked_pro_protocol
from emerge_jev.benchmarks.plus_protocol import checked_plus_protocol
from emerge_jev.io import jsonl, write_jsonl, file_hash, publish, read_json, write_json
from emerge_jev.jevlocal.stream import DecisionStream
from evaluate_libero_checkpoints import LOCAL_VISION_MODEL, gpu_selection, local_cuda_vision, local_vision_assets, server
from pro_audit import transition_events
from prepare_libero_perturbed import prepare, teacher_digest
from run_libero90_stage1 import CPU_ENV, ROOT, check_children, child, require_file


def freeze(path, value):
    if path.exists():
        if read_json(path) != value:
            raise ValueError(f"Inputs changed. Choose a new work directory or restore {path}.")
    else:
        write_json(path, value)
    return path


def service_env():
    return {**os.environ, "PYTHONPATH": os.pathsep.join((str(ROOT / "src"), str(ROOT / "third_party/EMERGE-Policy"),
                                                        os.environ.get("PYTHONPATH", ""))),
            "NO_PROXY": "127.0.0.1,localhost", "no_proxy": "127.0.0.1,localhost", "TORCHDYNAMO_DISABLE": "1"}


def available(gpus, minimum, policy_minimum=None, *, wait=False, monitor=None):
    while True:
        if monitor:
            monitor()
        selected, problems = gpu_selection(gpus, minimum, policy_minimum)
        if selected:
            return selected
        detail = "\n".join(problems)
        if not wait:
            raise RuntimeError(f"Selected GPUs are unavailable.\n{detail}")
        print(f"Waiting for the selected GPUs.\n{detail}", flush=True)
        sleep(15)


def checkpoint_meta(path):
    meta = read_json(require_file(path / "jevlocal.json"))
    require_file(path / "config.json")
    require_file(path / "tokenizer_config.json")
    index = path / "model.safetensors.index.json"
    shards = set(read_json(index)["weight_map"].values()) if index.is_file() else {"model.safetensors"}
    for shard in shards:
        require_file(path / shard)
    return meta


def openpi_service(stack, args, gpu, output):
    checkpoint = Path(os.environ["OPENPI_CHECKPOINT"]).expanduser().resolve(strict=True)
    python = require_file(Path(os.environ["OPENPI_PYTHON"]))
    command = [python, "-m", "external_model_server.openpi_server", "--host", "127.0.0.1",
               "--port", str(args.port_base), "--config-name", os.environ.get("OPENPI_CONFIG", "pi05_libero"),
               "--checkpoint-dir", checkpoint]
    if args.workers > 1:
        command.extend(["--max-batch-size", str(args.workers), "--batch-wait-ms", "10"])
    stack.enter_context(server(command, args.port_base, gpu, output / "openpi.log",
                               extra_env={**service_env(), "XLA_PYTHON_CLIENT_PREALLOCATE": "false"}))


def driver_config(args, directory):
    driver = read_json(args.driver_config)
    if args.driver_config.resolve() == ROOT / "configs/libero-pro-local.json" and os.environ.get("EMERGE_DATA_ROOT"):
        data = Path(os.environ["EMERGE_DATA_ROOT"]) / "benchmarks"
        driver["libero"].update(libero_data_path=str(data / "libero-pro-data"),
                                libero_environment_cache_path=str(data / "libero-pro-environment"))
    for field in ("libero_source_path", "libero_data_path", "libero_environment_cache_path"):
        if field in driver["libero"]:
            driver["libero"][field] = str((ROOT / driver["libero"][field]).resolve())
    discovery = {"host": "127.0.0.1", "start_port": args.port_base, "end_port": args.port_base + 2}
    driver["vla"].update(discovery=discovery, publish_observation=False)
    driver["perception_discovery"] = discovery
    return freeze(directory / "driver.json", driver), discovery


PRO_DEV_TASKS = tuple(f"libero_{suite}_{suffix}:0" for suite in ("goal", "spatial", "object", "10")
                      for suffix in ("swap", "task"))


def check_progress(summary, folder, v3):
    expected = len(PRO_DEV_TASKS) if v3 else 2
    if (summary["episodes"] != expected or summary["infrastructure_errors"]
            or summary["zero_action_failure_rate"] or not summary["action_rate"]):
        raise RuntimeError(f"Dev validation incomplete or zero-action failure. Inspect {folder}")
    if v3 and not summary["success_rate"]:
        raise RuntimeError(f"No official dev successes in {expected} episodes. Inspect {folder}")


def first_tool_specs(specs):
    first = {}
    for spec in specs:
        if ":trial-11:" in spec["key"]:
            first.setdefault(spec["suite"], spec)
    return list(first.values())


def collect_tools(args, protocol, meta, directory):
    specs = {s["key"]: s for s in read_json(directory / "collection-plan.json")["splits"]["train"]}
    chosen = first_tool_specs(specs.values())
    if not args.pro_v3:
        chosen = [s for s in chosen if s["suite"].startswith("libero_goal_")]
    selected = [f"{s['suite']}:{s['task_id']}" for s in chosen]
    for tool in ("object_location", "task_verification"):
        folder = directory / f"capture-{tool}"
        folder.mkdir(exist_ok=True)
        capture = copy.copy(args)
        capture.training_tool, capture.smoke, capture.pro_recheck = tool, True, True
        capture.capture_tasks = selected
        evaluate(capture, protocol, meta, folder)
        results = {r["episode_key"]: r for r in jsonl(folder / "validation/results.jsonl")}
        if len(results) != len(selected):
            raise ValueError("Incomplete training tool capture")
        captured = 0
        for key, row in results.items():
            if row["termination_reason"].startswith("infrastructure_error:"):
                raise RuntimeError(f"Inspect training tool service in {folder}")
            trace = Path(row["attempt_dir"]) / "workspace/artifacts/decisions/trace.jsonl"
            events = transition_events(specs[key], directory / "traces-train" / f"{key}.jsonl", jsonl(trace), tool)
            if not events and args.pro_v3:
                print(f"Skipping {key} without a usable {tool} transition", flush=True)
                continue
            if not events:
                raise ValueError(f"No usable {tool} transition for {key}")
            target = directory / "traces-train" / f"{key}.{tool}.jsonl"
            if not target.exists():
                write_jsonl(target, events)
            captured += 1
        if not captured:
            raise ValueError(f"No usable {tool} transitions in {folder}")


def train(args, protocol, meta, directory):
    if meta.get("training_mode") != "stage1" or meta.get("mode") != "rationale" or meta.get("calibration_protocol"):
        raise ValueError("Adaptation needs an uncalibrated rationale-mode Stage 1 initialization checkpoint")
    args_protocol = freeze(directory / "protocol.json", protocol)
    driver, _ = driver_config(args, directory)
    module = args.benchmark.replace("-", "_")
    collector = [args.sim_python, "-u", "-m", f"emerge_jev.benchmarks.collect_{module}",
                 "--work-dir", directory, "--driver-config", driver, "--protocol", args_protocol,
                 "--workers", str(args.workers)]
    if args.benchmark == "libero-plus":
        collector.extend(["--canonical-libero-source", args.canonical_libero_source])
    environment = {**service_env(), **CPU_ENV}
    if args.pro_v2:
        if args.pilot_subset:
            collector.append("--pilot-subset")
        if args.reuse_traces:
            collector.extend(["--reuse-traces", args.reuse_traces.resolve()])
        if not (directory / "recipe.json").exists() and any(
                (directory / name).exists() for name in ("dataset-binding.json", "ready.json", "labels-train", "labels-dev")):
            raise ValueError("Use an independent V2 folder and --reuse-traces for original rollouts")
        freeze(directory / "recipe.json", {"recipe": "pro-v3" if args.pro_v3 else "pro-v2", "seed": protocol["seed"],
                                            "collect_tools": args.collect_tools, "pilot_subset": args.pilot_subset})
    elif (directory / "recipe.json").exists():
        raise ValueError("Cannot reuse a V2 directory with the original recipe")
    if args.pro_v3:
        collector.append("--train-first")
    if args.check_only:
        subprocess.run(collector + ["--check-only"], cwd=ROOT, env=environment, check=True)
        return

    ready = directory / "ready.json"
    binding = directory / "dataset-binding.json"
    online = binding.is_file() and read_json(binding).get("online")
    if args.pro_v3 and not args.pilot_steps and (online or not binding.exists()):
        train_online(args, protocol, meta, directory, collector, environment)
        return
    if online:
        raise ValueError("Use a separate work directory for pilot runs")
    if args.pro_v3 and binding.is_file() and not args.pilot_steps:
        print("Resuming a pre-existing offline label cache. To stream, use a fresh --work-dir "
              "and --reuse-traces with this directory.", flush=True)
    if not ready.exists():
        teacher_digest(args.teacher_url, args.teacher_model)
        collected = directory / "collection-complete.json"
        if not collected.exists():
            policy, = available(args.gpus[:1], args.policy_min_free_mib, wait=True)
            with ExitStack() as services:
                openpi_service(services, args, policy, directory)
                print(f"Collecting {args.benchmark} train and dev rollouts with frozen OpenPI.", flush=True)
                subprocess.run(collector, cwd=ROOT, env=environment, check=True)
                write_json(collected, {"plan_sha256": file_hash(directory / "collection-plan.json")})
        if read_json(collected)["plan_sha256"] != file_hash(directory / "collection-plan.json"):
            raise ValueError("The collection manifest changed")
        if args.collect_tools:
            collect_tools(args, protocol, meta, directory)
        prepare(directory, args.checkpoint, args.teacher_url, args.teacher_model,
                args.label_workers, protocol, args.benchmark, pro_v2=args.pro_v2)
    record = read_json(ready)
    if args.pro_v2 and record.get("recipe") != ("pro-v3" if args.pro_v3 else "pro-v2"):
        raise ValueError("Use a separate work directory for each PRO recipe")
    config = Path(record["config"])
    stream = DecisionStream(directory / "train.sqlite")
    if (record["initial_checkpoint"] != str(args.checkpoint)
            or record["checkpoint_sha256"] != file_hash(args.checkpoint / "jevlocal.json")
            or record["collection_sha256"] != file_hash(directory / "collection-plan.json")
            or record["config_sha256"] != file_hash(config)
            or record["dev_sha256"] != file_hash(directory / "dev.jsonl")
            or record["stream_id"] != stream.identity or not stream.status()[1]):
        raise ValueError("The prepared training data or initialization checkpoint changed")
    if args.prepare_only:
        print(f"Training data is ready: {ready}", flush=True)
        return

    if not args.pro_v2:
        run_segment(args, config, directory)
        return
    template = read_json(config)
    total = ceil(stream.status()[0] / template["batch_size"]) * template["stream_passes"]
    start = checkpoint_meta(args.resume)["step"] if args.resume else 0
    if args.pilot_steps and total < args.pilot_steps:
        raise ValueError(f"Only {total} steps available. Use a larger split or a shorter pilot.")
    end = args.pilot_steps or total
    if args.pro_v3 and args.resume and args.resume.name == "checkpoint":
        validate_segment(args, protocol)
        if start == end:
            print(f"Final dev validation passed at step {end}", flush=True)
            return
    if start >= end:
        raise ValueError("No remaining steps")
    while start < end:
        # Catch a motion collapse early even on a fresh full-data run.
        stop = min(end, start + args.closed_loop_every)
        if not args.pilot_steps and start < 100:
            stop = min(stop, 100)
        segment = freeze(directory / f"stage1-until-{stop}.json", dict(template, stream_step_limit=stop))
        output = run_segment(args, segment, directory)
        args.resume = output / "checkpoint"
        validate_segment(args, protocol)
        start = stop


def train_online(args, protocol, meta, directory, collector, environment):
    """Overlap simulation, labeling and training. The parent owns all child lifetimes."""
    complete = directory / "dataset-complete.json"
    collected = directory / "collection-complete.json"
    tools = directory / "tools-complete.json"
    ready = directory / "ready.json"
    if not complete.exists():
        # Freeze the split and finish importing matching traces before labeling.
        subprocess.run(collector + ["--plan-only"], cwd=ROOT, env=environment, check=True)
    manifest = directory / "collection-plan.json"
    identity = file_hash(manifest)
    if collected.exists() and read_json(collected)["plan_sha256"] != identity:
        raise ValueError("The collection manifest changed")
    if complete.exists() and not collected.exists():
        raise ValueError("Missing collection record for completed dataset")
    with ExitStack() as stack:
        policy_stack = stack.enter_context(ExitStack())
        processes = []
        args.shared_policy = False
        if not complete.exists():
            digest = teacher_digest(args.teacher_url, args.teacher_model)
            binding = directory / "dataset-binding.json"
            if binding.exists() and read_json(binding)["teacher_digest"] != digest:
                raise ValueError("Teacher changed since online labeling began")
            if not collected.exists():
                gpu, = available(args.gpus[:1], args.policy_min_free_mib, wait=True)
                openpi_service(policy_stack, args, gpu, directory)
                args.shared_policy = True
                processes.append(stack.enter_context(child(collector, directory / "collector.log", extra_env=environment)))
            command = [sys.executable, "-u", ROOT / "scripts/prepare_pro_online.py", directory,
                       args.checkpoint, args.teacher_url, args.teacher_model, str(args.label_workers)]
            processes.append(stack.enter_context(child(command, directory / "labels.log", extra_env=environment)))
            print(f"Collecting train before dev and labeling online. See {directory}/collector.log and labels.log",
                  flush=True)

        def monitor():
            finished = check_children(processes)
            if args.shared_policy and processes[0][0].poll() == 0:
                freeze(collected, {"plan_sha256": identity})
                args.shared_policy = False
                policy_stack.close()
            if finished and not complete.is_file():
                raise RuntimeError(f"Online preparation ended without {complete}")
            return finished

        def ensure_tools():
            if not tools.exists():
                required = first_tool_specs(read_json(manifest)["splits"]["train"])
                while not all((directory / "traces-train" / f"{s['key']}.jsonl").is_file() for s in required):
                    monitor()
                    if not args.shared_policy:
                        raise ValueError("Missing training views for tool capture")
                    sleep(3)
                monitor()
                collect_tools(args, protocol, meta, directory)
                count = sum(len(list((directory / "traces-train").glob(f"*.{tool}.jsonl")))
                            for tool in ("object_location", "task_verification"))
                freeze(tools, {"manifest": identity, "files": count})
            if read_json(tools)["manifest"] != identity:
                raise ValueError("The training tool plan changed")

        if args.prepare_only:
            ensure_tools()
        while not ready.is_file():
            if monitor() and not ready.is_file():
                raise RuntimeError("The online producer did not release a training batch")
            sleep(3)
        monitor()
        record = read_json(ready)
        stream = DecisionStream(directory / "train.sqlite")
        config = Path(record["config"])
        if (not record.get("online") or record["recipe"] != "pro-v3"
                or record["initial_checkpoint"] != str(args.checkpoint)
                or record["checkpoint_sha256"] != file_hash(args.checkpoint / "jevlocal.json")
                or record["collection_sha256"] != identity or record["stream_id"] != stream.identity
                or record["order_sha256"] != file_hash(directory / "online-order.json")
                or record["config_sha256"] != file_hash(config)
                or stream.status()[0] < record["initial_training_decisions"]):
            raise ValueError("Online stream, manifest or checkpoint changed")

        def check_complete():
            report = read_json(complete)
            if (report["stream_id"] != stream.identity or report["dev_sha256"] != file_hash(directory / "dev.jsonl")
                    or stream.status() != (report["coverage"]["train"]["decisions"], 1)):
                raise ValueError("The completed online dataset changed")

        if complete.is_file():
            check_complete()
        if not args.prepare_only:
            train_stream_segments(args, protocol, directory, read_json(config), stream, monitor, ensure_tools)
        while not monitor():
            sleep(5)
        check_complete()
        print(f"Online data ready: {complete}", flush=True)


def train_stream_segments(args, protocol, directory, template, stream, monitor, ensure_tools):
    start = checkpoint_meta(args.resume)["step"] if args.resume else 0
    if args.resume and args.resume.name == "checkpoint":
        validate_segment(args, protocol)
    while True:
        monitor()
        count, sealed = stream.status()
        # Only the sealed stream has a final epoch length. Until sealing the trainer
        # waits at the end of the published prefix without replaying it.
        stop = min(100, start + args.closed_loop_every) if start < 100 else start + args.closed_loop_every
        if sealed:
            total = ceil(count / template["batch_size"]) * template["stream_passes"]
            if start == total:
                return
            if start > total:
                raise ValueError("Resume step exceeds the sealed stream budget")
            stop = min(stop, total)
        if start >= 100 and not sealed:
            ensure_tools()
        segment = freeze(directory / f"stage1-until-{stop}.json", dict(template, stream_step_limit=stop))
        output = run_segment(args, segment, directory, monitor=monitor)
        args.resume = output / "checkpoint"
        actual = checkpoint_meta(args.resume)["step"]
        if not start < actual <= stop:
            raise RuntimeError(f"Unexpected segment end at step {actual}")
        monitor()
        validate_segment(args, protocol)
        start = actual


def validate_segment(args, protocol):
    folder = args.resume.parent / "closed-loop"
    folder.mkdir(exist_ok=True)
    validation = copy.copy(args)
    validation.checkpoint = args.resume
    validation.dev_smoke = validation.smoke = True
    validation.mode = "eval"
    meta = checkpoint_meta(args.resume)
    report = folder / "closed-loop.json"
    summary = read_json(report) if report.is_file() else None
    if summary is None or summary["infrastructure_errors"]:
        summary = evaluate(validation, protocol, meta, folder)
    elif args.pro_v3:
        identity = read_json(folder / "evaluation-inputs.json")
        if (not identity.get("pro_v3") or not identity.get("dev_smoke") or identity["protocol"] != protocol
                or identity["checkpoint_sha256"] != file_hash(args.resume / "jevlocal.json")):
            raise ValueError(f"Dev check does not match the resumed checkpoint in {folder}")
    check_progress(summary, folder, args.pro_v3)


def run_segment(args, config, directory, *, monitor=None):
    minimum = args.train_min_free_mib if monitor else args.min_free_mib
    output = directory / f"training-{datetime.now():%Y%m%d-%H%M%S-%f}"
    command = [sys.executable, ROOT / "scripts/train_jev.py", "stage1", "--gpus", *map(str, args.gpus),
               "--config", config, "--out", output, "--min-free-mib", str(minimum)]
    if args.resume:
        command.extend(["--resume", args.resume])
    while True:
        available(args.gpus, minimum, wait=True, monitor=monitor)
        publish(directory / "latest-training-path.txt", f"{output}\n", overwrite=True)
        log = output.with_suffix(".log")
        print(f"Starting two-GPU {args.benchmark} Stage 1. Progress: {log}", flush=True)
        with child(command, log, extra_env={"PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
                                             "PYTHONUNBUFFERED": "1"}) as (proc, _):
            while monitor and proc.poll() is None:
                monitor()
                sleep(5)
            code = proc.wait()
        if code == 0:
            require_file(output / "checkpoint/jevlocal.json")
            print(f"Final checkpoint: {output / 'checkpoint'}", flush=True)
            return output
        if code != 3 or output.exists():
            raise RuntimeError(f"Training failed with exit code {code}. See {log}.")
        sleep(5)


def evaluate(args, protocol, meta, directory):
    identity = {"protocol": protocol, "checkpoint": str(args.checkpoint),
           "checkpoint_sha256": file_hash(args.checkpoint / "jevlocal.json"), "record_video": args.record_video,
           "smoke": args.smoke,
           "vision_config_sha256": file_hash(args.agent_config) if args.agent_config else None,
           "vision_url": args.teacher_url, "vision_model": args.teacher_model}
    if args.benchmark == "libero-plus":
        identity["full_robustness"] = args.full_robustness
    if args.dev_smoke or args.pro_recheck or args.pro_v2:
        identity.update(dev_smoke=args.dev_smoke, pro_recheck=args.pro_recheck, pro_v2=args.pro_v2)
    if args.pro_v3:
        identity["pro_v3"] = True
    if args.training_tool:
        identity["training_tool"] = args.training_tool
        identity["capture_tasks"] = args.capture_tasks
    if args.local_vision_cuda:
        local_vision_assets()
        identity.update(vision_model=LOCAL_VISION_MODEL, vision_url="local-cuda", vision_context=32768)
    freeze(directory / "evaluation-inputs.json", identity)
    driver, discovery = driver_config(args, directory)
    harness = read_json(ROOT / "configs/harness-libero-guard.json")
    if args.pro_recheck or args.pro_v2:
        harness.update(pro_recheck=args.pro_recheck, pro_v2=args.pro_v2)
    if args.training_tool:
        harness.update(pro_training_tool=args.training_tool, max_iterations=3)
    jev_port = args.port_base + 3
    harness.update(endpoint=f"http://127.0.0.1:{jev_port}", chunk_steps=protocol["chunk_steps"])
    harness_path = freeze(directory / "harness.json", harness)
    network = freeze(directory / "network.json", {**meta["network"], "model_path": str(args.checkpoint),
                     "checkpoint": str(args.checkpoint), "device": "cuda:0"})
    output = directory / "validation"
    budget = protocol["splits"]["dev" if args.dev_smoke else "test"] if args.benchmark == "libero-pro" else {
        "start_trial": 0, "trials_per_task": 1}
    if args.training_tool:
        budget = protocol["splits"]["train"]
    command = [args.sim_python, "-u", "-m", "emerge_jev.benchmarks.libero_series", args.benchmark,
               "--decision-config", harness_path, "--driver-config", driver, "--output-dir", output,
               "--start-trial", str(budget["start_trial"]),
               "--trials-per-task", str(1 if args.smoke else budget["trials_per_task"]), "--seed", str(protocol["seed"]),
               "--workers", str(args.workers), "--num-steps-wait", str(protocol["settle_steps"]),
               "--episode-timeout-s", str(protocol["episode_timeout_s"]), "--max-agent-feedback-rounds", "0",
               "--agent-python", args.sim_python, "--watchdog-python", args.sim_python, "--skip-policy-server-check"]
    if args.benchmark == "libero-plus":
        command.extend(["--dimension", "all"])
        command.extend(["--count", "1"] if args.smoke else ["--all-tasks"])
        if not args.full_robustness:
            split_path = freeze(directory / "protocol.json", protocol)
            command.extend(["--plus-holdout-protocol", split_path,
                            "--canonical-libero-source", args.canonical_libero_source])
    else:
        for dimension in protocol["dimensions"]:
            command.extend(["--dimension", dimension])
        if args.smoke:
            tasks = args.capture_tasks if args.training_tool else ("libero_goal_swap:0", "libero_goal_task:0")
            if args.pro_v3 and args.dev_smoke and not args.training_tool:
                tasks = PRO_DEV_TASKS
            for task in tasks:
                command.extend(["--only-task", task])
        else:
            command.extend(["--count", str(protocol["tasks_per_dimension"])])
    if args.record_video:
        command.append("--record-video")
    if (output / "evaluation_plan.json").exists():
        command.append("--resume")
    environment = {**service_env(), **CPU_ENV}
    if args.check_only:
        subprocess.run(command + ["--dry-run"], cwd=ROOT, env=environment, check=True)
        return

    with ExitStack() as stack, TemporaryDirectory(dir=directory) as tmp:
        policy, decision = available(args.gpus, args.min_free_mib, args.policy_min_free_mib)
        if args.local_vision_cuda:
            port = args.port_base + 4
            stack.enter_context(local_cuda_vision(directory, decision, port=port, context_tokens=32768))
            agent = {"agents": {"defaults": {"provider": "custom", "model": LOCAL_VISION_MODEL, "temperature": 0}},
                     "providers": {"custom": {"api_base": f"http://127.0.0.1:{port}/v1"}}}
        elif args.agent_config:
            agent = read_json(args.agent_config)
        else:
            teacher_digest(args.teacher_url, args.teacher_model)
            agent = {"agents": {"defaults": {"provider": "custom", "model": args.teacher_model, "temperature": 0}},
                     "providers": {"custom": {"api_base": f"{args.teacher_url}/v1"}}}
        agent["model_services"] = discovery
        agent_path = Path(tmp) / "agent.json"
        write_json(agent_path, agent)
        if not getattr(args, "shared_policy", False):
            openpi_service(stack, args, policy, directory)
        default_python = Path(args.sim_python).parents[2] / "perception_server/bin/python"
        python = require_file(Path(os.environ.get("EMERGE_PERCEPTION_PYTHON", default_python)))
        for index, (service, variable) in enumerate((("vggt", "VGGT_CHECKPOINT"), ("sam3", "SAM3_CHECKPOINT")), 1):
            port = args.port_base + index
            weights = require_file(Path(os.environ[variable]))
            job = [python, "-m", f"external_model_server.{service}_server", "--host", "127.0.0.1",
                   "--port", str(port), "--model-path", weights]
            if service == "sam3":
                job.extend(["--max-views-per-forward", "1"])
            stack.enter_context(server(job, port, decision, directory / f"{service}.log", extra_env=service_env()))
        seeded_cli = "import sys,torch; from emerge_jev.cli import main; torch.manual_seed(int(sys.argv[1])); main(sys.argv[2:])"
        job = [sys.executable, "-c", seeded_cli, str(protocol["seed"]), "serve", "--config", network,
               "--port", str(jev_port)]
        stack.enter_context(server(job, jev_port, decision, directory / "jev.log", health="/health",
                                   extra_env=service_env()))
        subprocess.run(command + ["--agent-config", agent_path], cwd=ROOT, env=environment, check=True)
    print(f"{args.benchmark} evaluation results: {output}", flush=True)
    if args.dev_smoke:
        summary = closed_loop_metrics(jsonl(output / "results.jsonl"))
        write_json(directory / "closed-loop.json", summary, overwrite=True)
        print(summary, flush=True)
        return summary


def closed_loop_metrics(rows):
    latest = {r["episode_key"]: r for r in rows}
    valid = [r for r in latest.values() if not r["termination_reason"].startswith("infrastructure_error:")]
    n = len(valid)
    def mean(fn):
        return sum(fn(r) for r in valid) / n if n else None
    return dict(episodes=n, infrastructure_errors=len(latest)-n,
                success_rate=mean(lambda r: r["success"]),
                action_rate=mean(lambda r: r["action_steps"] > 0),
                zero_action_failure_rate=mean(lambda r: not r["success"] and not r["action_steps"]),
                deferred_rate=mean(lambda r: "decision_deferred" in r["termination_reason"]),
                mean_steps=mean(lambda r: r["action_steps"]), mean_seconds=mean(lambda r: r["duration_s"]))


def main(benchmark):
    parser = argparse.ArgumentParser(description=f"Run two-GPU {benchmark} evaluation or Stage 1 adaptation.")
    parser.add_argument("mode", choices=("stage1", "eval"))
    parser.add_argument("--gpus", type=int, nargs=2, metavar=("GPU1", "GPU2"), required=True)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--check-only", action="store_true", help="Validate the simulator or CPU evaluation plan")
    modes.add_argument("--prepare-only", action="store_true", help="Stage 1: collect and label training data")
    models = Path(os.environ.get("EMERGE_MODEL_ROOT", ROOT / "checkpoints"))
    parser.add_argument("--checkpoint", type=Path, default=models / "emerge-jev-libero40")
    parser.add_argument("--resume", type=Path, help="Resume a previously started adaptation run")
    parser.add_argument("--work-dir", type=Path)
    parser.add_argument("--driver-config", type=Path, default=ROOT / f"configs/{benchmark}-local.json")
    parser.add_argument("--protocol", type=Path, default=ROOT / f"configs/{benchmark}-experiment.json")
    parser.add_argument("--sim-python", default=os.environ.get("EMERGE_SIM_PYTHON", sys.executable))
    parser.add_argument("--teacher-url", default=os.environ.get("LIBERO_TEACHER_URL", "http://127.0.0.1:11434"))
    parser.add_argument("--teacher-model", default=os.environ.get("LIBERO_TEACHER_MODEL", "qwen3-vl:8b-instruct"))
    parser.add_argument("--agent-config", type=Path, help="Optional external provider configuration for evaluation")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--label-workers", type=int, default=2)
    parser.add_argument("--port-base", type=int, default=18260)
    parser.add_argument("--min-free-mib", type=int, help="Default 40960 MiB, or 60000 with local CUDA vision")
    parser.add_argument("--policy-min-free-mib", type=int, default=16384)
    parser.add_argument("--record-video", action="store_true")
    parser.add_argument("--smoke", action="store_true", help="Evaluation: run one held-out state for each perturbation")
    if benchmark == "libero-plus":
        parser.add_argument("--full-robustness", action="store_true",
                            help="Evaluate the unadapted checkpoint on all official Plus variants")
        parser.add_argument("--canonical-libero-source", type=Path, default=ROOT / "third_party/LIBERO")
    parser.set_defaults(pro_v3=False, local_vision_cuda=False, collect_tools=False, training_tool=None, pro_v2=False, pro_recheck=False, dev_smoke=False, pilot_steps=None)
    if benchmark == "libero-pro":
        parser.add_argument("--pilot-subset", action="store_true")
        parser.add_argument("--reuse-traces", type=Path)
        parser.add_argument("--local-vision-cuda", action="store_true",
                            help="Use the local 32k vision server for validation and tool capture")
        parser.add_argument("--collect-tools", action="store_true")
        parser.add_argument("--pro-v3", action="store_true", help="Stream PRO training during train-first collection, with eight dev checks")
        parser.add_argument("--pro-v2", action="store_true")
        parser.add_argument("--pro-recheck", action="store_true")
        parser.add_argument("--dev-smoke", action="store_true", help="Trial 45 only, two episodes or eight with V3")
        parser.add_argument("--pilot-steps", type=int)
        parser.add_argument("--closed-loop-every", type=int)
    args = parser.parse_args()
    if args.pro_v3:
        args.pro_v2 = args.pro_recheck = args.local_vision_cuda = True
        args.collect_tools = args.mode == "stage1"
    if args.pro_v2 and args.closed_loop_every is None:
        args.closed_loop_every = 6000 if args.pro_v3 else 3000
    args.train_min_free_mib = args.min_free_mib if args.min_free_mib is not None else 40960
    if args.min_free_mib is None:
        args.min_free_mib = 60000 if args.local_vision_cuda else 40960
    if args.local_vision_cuda and (args.agent_config or args.port_base > 65531):
        parser.error("--local-vision-cuda needs five ports and no --agent-config")
    if (args.collect_tools or getattr(args, "reuse_traces", None)) and (not args.pro_v2 or args.mode != "stage1"):
        parser.error("--reuse-traces and --collect-tools require PRO V2 Stage 1")
    if args.dev_smoke:
        args.smoke = True
    if getattr(args, "pilot_subset", False) and not args.pilot_steps:
        parser.error("--pilot-subset needs --pilot-steps")
    if args.pilot_steps is not None and (not args.pro_v2 or args.mode != "stage1" or not 100 <= args.pilot_steps <= 500):
        parser.error("--pilot-steps requires PRO V2 Stage 1 and 100–500 steps")
    if args.pro_v2 and args.closed_loop_every < 1:
        parser.error("closed-loop interval must be positive")
    if args.pro_recheck and args.mode == "stage1" and not args.pro_v2:
        parser.error("--pro-recheck requires evaluation or V2 validation")
    args.benchmark = benchmark
    if min(args.gpus) < 0 or len(set(args.gpus)) != 2:
        parser.error("GPU indices must be distinct and nonnegative")
    if min(args.min_free_mib, args.policy_min_free_mib, args.workers, args.label_workers) < 1 or not 1024 <= args.port_base <= 65532:
        parser.error("invalid memory threshold, worker count or port base")
    if args.mode == "eval" and (args.prepare_only or args.resume):
        parser.error("--prepare-only and --resume apply to Stage 1")
    if args.mode == "stage1" and (args.agent_config or args.record_video or args.smoke):
        parser.error("--agent-config, --record-video and --smoke apply to evaluation")
    if benchmark == "libero-plus" and args.full_robustness and (args.mode != "eval" or args.smoke):
        parser.error("--full-robustness applies to non-smoke evaluation")
    sim_python = shutil.which(args.sim_python)
    if not sim_python:
        parser.error(f"simulator Python is unavailable: {args.sim_python}")
    args.sim_python = str(Path(sim_python).absolute())
    args.checkpoint = args.checkpoint.expanduser().resolve()
    args.teacher_url = args.teacher_url.rstrip("/")
    for variable in ("NO_PROXY", "no_proxy"):
        prior = os.environ.get(variable)
        os.environ[variable] = f"{prior},127.0.0.1,localhost" if prior else "127.0.0.1,localhost"
    if args.resume:
        require_file(args.resume / "training.pt")
    check_protocol = checked_plus_protocol if benchmark == "libero-plus" else checked_pro_protocol
    protocol = check_protocol(read_json(args.protocol))
    meta = checkpoint_meta(args.checkpoint)
    if benchmark == "libero-plus" and args.full_robustness and (
            meta["step"] != 25854 or meta.get("training_mode") != "stage1"
            or any(not episode.startswith("libero:") for episode in meta.get("train_episodes", []))):
        parser.error("--full-robustness requires the LIBERO-40 Stage 1 checkpoint at step 25854")
    default = (f"{benchmark}-formal" if args.mode == "stage1" else
               f"{benchmark}-eval-step-{meta['step']:06d}-{datetime.now():%Y%m%d-%H%M%S}")
    if args.pro_v2 and args.mode == "stage1":
        if meta["step"] != 25854 or any(not e.startswith("libero:") for e in meta.get("train_episodes", [])):
            parser.error("PRO V2 requires LIBERO-40 step 25854")
        if protocol != read_json(ROOT / "configs/libero-pro-experiment.json"):
            parser.error("PRO V2 requires the matched PRO protocol")
        default = "libero-pro-stage1-v2-pilot" if args.pilot_subset else "libero-pro-stage1-v2"
        if args.pro_v3:
            default = default.replace("-v2", "-v3")
    directory = (args.work_dir or ROOT / "artifacts" / default).expanduser().resolve()
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / "launcher.lock").open("a") as lock:
        try:
            flock(lock, LOCK_EX | LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError(f"Another launcher is using {directory}") from error
        if args.mode == "stage1":
            train(args, protocol, meta, directory)
        else:
            evaluate(args, protocol, meta, directory)
