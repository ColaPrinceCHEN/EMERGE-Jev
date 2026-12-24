#!/usr/bin/env python3
"""Evaluate Jev checkpoints on official or held-out LIBERO episodes."""

import argparse
from contextlib import contextmanager, ExitStack
import json
from math import isfinite
import os
from pathlib import Path
import socket
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import monotonic, sleep
from urllib.error import HTTPError, URLError
from urllib.request import build_opener, ProxyHandler

from emerge_jev.benchmarks.context import DEFAULT_EPISODE_TIMEOUT_S
from emerge_jev.io import file_hash, read_json, write_json
from gpu_health import query_gpus
from libero_teacher import teacher_files


ROOT = Path(__file__).resolve().parents[1]
PORTS = (18160, 18161, 18162, 18163)
LOCAL_VISION_PORT = 11490
LOCAL_VISION_MODEL = "libero-repair-vision:8b"
RETRY_EPISODE_TIMEOUT_S = 900


def wait_for_checkpoint(run, archive):
    final = run / "checkpoint" / "jevlocal.json"
    if not final.is_file():
        return False
    step = read_json(final)["step"]
    return (archive / f"step-{step:06d}" / "jevlocal.json").is_file()


def gpu_selection(indices, min_free_mib, policy_min_free_mib=None):
    gpus = query_gpus(indices)
    problems = []
    for rank, index in enumerate(indices):
        gpu = gpus[index]
        minimum = policy_min_free_mib if rank == 0 and policy_min_free_mib is not None else min_free_mib
        if reason := gpu.unavailable_reason:
            problems.append(f"GPU {index}: {reason}")
        elif gpu.free_mib < minimum:
            problems.append(f"GPU {index}: {gpu.free_mib} MiB free, requires {minimum} MiB")
    return (None if problems else [gpus[index].uuid for index in indices]), problems


def gpu_uuids(indices, min_free_mib=40960):
    return gpu_selection(indices, min_free_mib)[0]


def evaluation_gpus(args):
    if args.check_only:
        return None
    gpus, problems = gpu_selection(args.gpus, args.min_free_mib, args.policy_min_free_mib)
    if gpus is None:
        if args.checkpoint and not args.wait_for_gpus:
            raise RuntimeError("Cannot start evaluation\n" + "\n".join(problems))
        print(f"Waiting for physical GPUs {args.gpus} before starting services. "
              + " | ".join(problems), flush=True)
        while gpus is None:
            sleep(5)
            gpus, _ = gpu_selection(args.gpus, args.min_free_mib, args.policy_min_free_mib)
    print(f"Physical GPUs {args.gpus} passed the memory check.", flush=True)
    return gpus


@contextmanager
def server(command, port, gpu, log, *, health="/healthz", extra_env=None):
    with socket.socket() as listener:
        listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        listener.bind(("127.0.0.1", port))
    with log.open("ab") as stream:
        print(f"Loading {log.stem} (log: {log})", flush=True)
        proc = subprocess.Popen(command, cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT,
                                env={**os.environ, **(extra_env or {}), "CUDA_VISIBLE_DEVICES": gpu})
        opener = build_opener(ProxyHandler({}))
        try:
            started = monotonic()
            deadline, next_update = started + int(os.environ.get("EMERGE_SERVICE_TIMEOUT_S", "1200")), started + 30
            while monotonic() < deadline and proc.poll() is None:
                try:
                    with opener.open(f"http://127.0.0.1:{port}{health}", timeout=2) as response:
                        status = json.load(response)
                        if status.get("ready") is True or status.get("status") in ("ready", "ok"):
                            break
                except HTTPError as error:
                    # A loading and a permanently failed service both return 503.
                    with error:
                        try:
                            payload = json.load(error)
                        except (ValueError, OSError):
                            payload = None
                    if isinstance(payload, dict) and payload.get("status") == "failed":
                        raise RuntimeError(f"{log.stem} initialization failed. See {log}") from error
                except (URLError, TimeoutError, ValueError):
                    pass
                now = monotonic()
                if now >= next_update:
                    print(f"Still loading {log.stem} ({int(now - started)} s)", flush=True)
                    next_update = now + 30
                sleep(2)
            else:
                raise RuntimeError(f"Model service did not become ready. See {log}.")
            print(f"{log.stem} is ready ({int(monotonic() - started)} s)", flush=True)
            yield
        finally:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()


def local_vision_assets():
    binary, model, projector = teacher_files()
    backend = binary.parent / "cuda_v12/libggml-cuda.so"
    if not backend.is_file():
        raise FileNotFoundError(backend)
    return binary, backend, model, projector


def local_cuda_vision(output, gpu, *, context_tokens=12288, port=LOCAL_VISION_PORT):
    binary, backend, model, projector = local_vision_assets()
    runtime = binary.parent
    libraries = [str(backend.parent), str(runtime)]
    if os.environ.get("LD_LIBRARY_PATH"):
        libraries.append(os.environ["LD_LIBRARY_PATH"])
    command = [str(binary), "--model", str(model), "--mmproj", str(projector), "--alias", LOCAL_VISION_MODEL,
               "--host", "127.0.0.1", "--port", str(port), "--offline", "--no-webui", "--jinja",
               "--device", "CUDA0", "--gpu-layers", "all", "--mmproj-offload", "--ctx-size", str(context_tokens),
               "--parallel", "1", "--threads", "6", "--threads-batch", "8",
               "--image-min-tokens", "64", "--image-max-tokens", "256"]
    env = {"GGML_BACKEND_PATH": str(backend), "LD_LIBRARY_PATH": os.pathsep.join(libraries)}
    return server(command, port, gpu, output / "vision-cuda.log", health="/health", extra_env=env)


def read_episode_results(source, plan):
    path = source / "results.jsonl"
    if not path.is_file():
        return {}
    with path.open("rb") as stream:
        rows = {row["episode_key"]: row for row in
                (json.loads(line) for line in stream if line.endswith(b"\n"))}
    if not rows.keys() <= set(plan["episode_keys"]):
        raise ValueError(f"Unexpected episode keys in {path}")
    return rows


def failed_episode_selection(source, plan):
    rows = read_episode_results(source, plan)
    return {key: rows[key]["initial_state_sha256"] for key in plan["episode_keys"]
            if key in rows and not rows[key]["success"]}


def prepare_followup(source, output, seed, args, suites, protocol):
    checkpoint = args.checkpoint.resolve()
    identity = {
        "source": str(source), "checkpoint": str(checkpoint), "suites": list(suites),
        "seed": seed, "trials_per_task": args.trials_per_task,
        "episode_timeout_s": args.episode_timeout_s, "feedback_rounds": args.max_agent_feedback_rounds,
    }
    manifest = output / "followup-plan.json"
    if manifest.is_file():
        saved = read_json(manifest)
        saved_identity = saved["identity"]
        if (saved_identity != {**identity, "suites": saved_identity["suites"]}
                or not suites.keys() <= set(saved_identity["suites"])):
            raise ValueError("Follow-up settings changed; choose a new output directory")
        plans = {suite: saved["suites"][suite] for suite in saved_identity["suites"] if suite in suites}
    else:
        source_network = read_json(source / "network.json")
        if Path(source_network["checkpoint"]).resolve() != checkpoint:
            raise ValueError("Follow-up requires the original Jev checkpoint")
        plans = {}
        for suite in suites:
            prior = source / suite
            plan_path = prior / "evaluation_plan.json"
            if not plan_path.is_file():
                if (prior / "results.jsonl").exists():
                    raise ValueError(f"Missing prior evaluation plan in {prior}")
                count = protocol["suites"][suite]["tasks"] * args.trials_per_task
                plans[suite] = {"task_ids": "all", "selection": None, "failures": 0, "unrun": count}
                continue
            plan = read_json(plan_path)
            timing = plan["timing"]
            if (plan["suites"] != [suite] or plan["seed"] != identity["seed"] or plan["start_trial"] != 0
                    or plan["trials_per_task"] != args.trials_per_task or plan.get("initial_states_sha256") is not None
                    or timing["max_steps"] != protocol["suites"][suite]["max_action_steps"]
                    or timing["num_steps_wait"] != protocol["evaluation"]["settle_steps"]
                    or timing["max_agent_feedback_rounds"] != args.max_agent_feedback_rounds
                    or (not args.no_episode_timeout and timing["episode_timeout_s"] != args.episode_timeout_s)):
                raise ValueError(f"Follow-up protocol differs from the original plan in {prior}")
            rows = read_episode_results(prior, plan)
            keys = plan["episode_keys"]
            selection = {key: (rows[key]["initial_state_sha256"] if key in rows else None)
                         for key in keys if key not in rows or not rows[key]["success"]}
            plans[suite] = {
                "task_ids": plan["task_ids"], "selection": selection,
                "failures": sum(key in rows for key in selection),
                "unrun": sum(key not in rows for key in selection),
            }
        payload = {"identity": identity, "suites": plans}
        if args.check_only:
            write_json(output / "followup-preview.json", payload, overwrite=True)
        else:
            write_json(manifest, payload)

    tasks, selections = {}, {}
    for suite, plan in plans.items():
        selection = plan["selection"]
        print(f"{suite}: {plan['failures']} failed, {plan['unrun']} unrun", flush=True)
        if selection == {}:
            continue
        tasks[suite] = plan["task_ids"]
        if selection is not None:
            prefix = "followup-preview" if args.check_only else "followup"
            path = output / f"{prefix}-{suite}.json"
            if args.check_only or not path.is_file():
                write_json(path, selection, overwrite=args.check_only)
            elif read_json(path) != selection:
                raise ValueError(f"Episode selection differs from {manifest}: {path}")
            selections[suite] = path
    return tasks, selections


def evaluate(train_seed, output, checkpoints, driver, agent, harness, gpus, task=None, *,
             record_video=False, suites=None, runner_args=(), initial_states=None, trials_per_task=1,
             local_vision_cuda=False, official_initial_states=False, check_only=False,
             episode_selections=None, start_trial=0, selection_start_trial=0, workers=1,
             ports=PORTS, vision_port=LOCAL_VISION_PORT, plot=True):
    agent_python = os.environ["EMERGE_AGENT_PYTHON"]
    sim_python = Path(os.environ["EMERGE_SIM_PYTHON"])
    perception_python = os.environ.get("EMERGE_PERCEPTION_PYTHON", str(sim_python.parents[2] / "perception_server/bin/python"))
    pi_python = os.environ["OPENPI_PYTHON"]
    protocol = read_json(ROOT / "configs/libero-experiment.json")
    pi_port, vggt_port, sam_port, jev_port = ports
    suites = suites or dict.fromkeys(protocol["profiles"]["libero40"], "all")
    if task:
        suite, task_id = task
        suites = {suite: task_id}
    if not official_initial_states:
        initial_states = initial_states or output / "held-out-initial-states.json"
    episode_selections = episode_selections or {}
    scripted = read_json(harness).get("libero_diagnostic")
    openpi_args = ["--config-name", os.environ["OPENPI_CONFIG"], "--checkpoint-dir", os.environ["OPENPI_CHECKPOINT"]]
    if workers > 1:
        openpi_args.extend(["--max-batch-size", str(workers), "--batch-wait-ms", "10"])
    sam_args = ["--model-path", os.environ["SAM3_CHECKPOINT"]]
    if local_vision_cuda:
        sam_args.extend(["--max-views-per-forward", "1"])
    with ExitStack() as stack:
        if not check_only:
            policy_gpu, agent_gpu = gpus[0], gpus[-1]
            if local_vision_cuda:
                vision_context = 32768 if read_json(harness).get("pro_v2") else 12288
                stack.enter_context(local_cuda_vision(output, agent_gpu, port=vision_port, context_tokens=vision_context))
            # These are separate, loopback-only services owned by this evaluation.
            for name, python, port, gpu, extra in (
                ("openpi", pi_python, pi_port, policy_gpu, openpi_args),
                ("vggt", perception_python, vggt_port, agent_gpu,
                 ["--model-path", os.environ["VGGT_CHECKPOINT"]]),
                ("sam3", perception_python, sam_port, agent_gpu, sam_args),
            ):
                command = [python, "-m", f"external_model_server.{name}_server", "--host", "127.0.0.1",
                           "--port", str(port), *extra]
                stack.enter_context(server(command, port, gpu, output / f"{name}.log"))

        plotted = []
        for checkpoint in checkpoints:
            meta = read_json(checkpoint / "jevlocal.json")
            label = f"step-{meta['step']:06d}"
            destination = output / "validation" / label
            destination.mkdir(parents=True, exist_ok=True)
            network = destination / "network.json"
            write_json(network, {**meta["network"], "model_path": str(checkpoint), "checkpoint": str(checkpoint), "device": "cuda:0"},
                       overwrite=True)
            seed_jev = "import sys, torch; from emerge_jev.cli import main; torch.manual_seed(int(sys.argv[1])); main(sys.argv[2:])"
            command = [agent_python, "-c", seed_jev, str(train_seed), "serve", "--config", str(network),
                       "--port", str(jev_port)]
            with ExitStack() as jev:
                if not scripted and not check_only:
                    jev.enter_context(server(command, jev_port, agent_gpu, destination / "jev.log", health="/health"))
                for suite, task_ids in suites.items():
                    results = destination / suite
                    episode_selection = episode_selections.get(suite)
                    print(f"Evaluating {label} on {suite}", flush=True)
                    if suite == "libero-plus":
                        selector = [suite, "--dimension", "all"]
                    elif suite == "libero-pro":
                        # Pro's upstream probe uses fixed ports. Our launcher already checks the actual OpenPI port.
                        selector = [suite, "--dimension", "position", "--dimension", "task", "--skip-policy-server-check"]
                    else:
                        selector = ["libero", "--suite", suite, "--task-ids", task_ids,
                                    "--max-steps", str(protocol["suites"][suite]["max_action_steps"])]
                    command = [
                        "bash", str(ROOT / "scripts/run_libero_series.sh"), *selector,
                        "--trials-per-task", str(trials_per_task),
                        "--start-trial", str(selection_start_trial if episode_selection is not None else start_trial),
                        "--seed", str(train_seed), "--num-steps-wait", str(protocol["evaluation"]["settle_steps"]),
                        "--workers", str(workers),
                        "--driver-config", str(driver), "--agent-config", str(agent),
                        "--output-dir", str(results), *runner_args,
                    ]
                    if initial_states is not None:
                        command.extend(["--initial-states-file", str(initial_states)])
                    if episode_selection is not None:
                        command.extend(["--episode-selection-file", str(episode_selection)])
                    if record_video:
                        command.append("--record-video")
                    if (results / "results.jsonl").exists():
                        command.append("--resume")
                    if check_only:
                        command.append("--dry-run")
                    subprocess.run(command, cwd=ROOT, check=True,
                                   stdout=subprocess.DEVNULL if check_only else None,
                                   env=dict(os.environ, EMERGE_DECISION_CONFIG=str(harness),
                                            EMERGE_AGENT_PYTHON=str(sim_python), CUDA_VISIBLE_DEVICES=""))
                    if check_only:
                        count = len(read_json(results / "evaluation_plan.json")["episode_keys"])
                        print(f"Verified {suite}: {count} planned episodes", flush=True)
            plotted.extend(("--checkpoint", str(meta["step"]), str(destination)))
            if plot and not check_only and not {"libero-plus", "libero-pro"}.intersection(suites):
                subprocess.run([sys.executable, str(ROOT / "scripts/plot_libero_rollouts.py"),
                                *plotted, "--out", str(output / "closed-loop.png")], check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, help="Original training directory")
    parser.add_argument("--seed", type=int, help="Evaluation seed, defaults to the training run's seed")
    parser.add_argument("--gpus", type=int, nargs="+", required=True, metavar="GPU")
    parser.add_argument("--min-free-mib", type=int, default=40960, help="Required free memory on each selected GPU.")
    parser.add_argument("--wait-for-gpus", action="store_true",
                        help="Wait for the selected GPUs even when evaluating a saved checkpoint")
    parser.add_argument("--policy-min-free-mib", type=int,
                        help="Override free memory required on the first GPU when it runs only OpenPI.")
    parser.add_argument("--checkpoint", type=Path, help="Evaluate a saved checkpoint immediately.")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--profile", choices=("libero40", "libero90", "libero130", "libero-plus", "libero-pro"), default="libero40")
    parser.add_argument("--plus-exclude-training", type=Path, help="Plus training jevlocal.json to exclude")
    sampling = parser.add_mutually_exclusive_group()
    sampling.add_argument("--plus-per-dimension", type=int, help="Default: all remaining Plus variants")
    sampling.add_argument("--plus-per-base-task", type=int, help="Distinct variants per original LIBERO task")
    parser.add_argument("--pro-v2", action="store_true")
    parser.add_argument("--pro-recheck", action="store_true")
    parser.add_argument("--pro-smoke", action="store_true", help="One goal task in each Pro dimension")
    parser.add_argument("--task", action="append", nargs=2, metavar=("SUITE", "IDS"),
                        help="Select comma-separated task IDs or 'all', once per suite.")
    parser.add_argument("--record-video", action="store_true", help="Save a video for each LIBERO episode.")
    parser.add_argument("--no-plot", action="store_true", help="Use the unified report without rendering charts")
    scenes = parser.add_mutually_exclusive_group()
    scenes.add_argument("--initial-states-file", type=Path)
    scenes.add_argument("--official-initial-states", action="store_true",
                        help="Use the official benchmark initial states for each task.")
    parser.add_argument("--check-only", action="store_true",
                        help="Verify checkpoint files and generate episode plans without starting GPU services.")
    parser.add_argument("--harness-config", type=Path, default=ROOT / "configs/harness.json")
    parser.add_argument("--max-decision-rounds", type=int,
                        help="Set the same per-episode round budget in the Harness and its host Agent.")
    parser.add_argument("--trials-per-task", type=int)
    parser.add_argument("--start-trial", type=int, default=0, help="First initial state index for a new evaluation.")
    parser.add_argument("--workers", type=int, default=1, help="Number of episodes evaluated concurrently.")
    parser.add_argument("--official-completion-only", action="store_true",
                        help="Use the simulator success flag directly when available, skipping Jev completion.")
    timing = parser.add_mutually_exclusive_group()
    timing.add_argument("--episode-timeout-s", type=float,
                        help="Episode wall-clock budget (400 s normally, 900 s when retrying failures).")
    timing.add_argument("--no-episode-timeout", action="store_true",
                        help="Disable the episode wall-clock budget.")
    previous = parser.add_mutually_exclusive_group()
    previous.add_argument("--retry-failures-from", type=Path, metavar="SUITE_RESULTS_DIR",
                          help="Retry unsuccessful episodes from this suite before any additional --task suites.")
    previous.add_argument("--followup-from", type=Path, metavar="CHECKPOINT_RESULTS_DIR",
                          help="Resume the prior plans for this profile, retaining failures and unrun episodes.")
    parser.add_argument("--max-agent-feedback-rounds", type=int)
    parser.add_argument("--agent-config", type=Path, default=Path.home() / ".Emerge/config.json")
    parser.add_argument("--local-vision-cuda", action="store_true",
                        help="Run the installed local vision specialist on the last selected GPU.")
    parser.add_argument("--port-base", type=int,
                        help="Use five consecutive local service ports starting here.")
    args = parser.parse_args()
    plus = args.profile == "libero-plus"
    if plus:
        if (not args.checkpoint or not args.plus_exclude_training or args.task or args.initial_states_file
                or args.start_trial or args.retry_failures_from or args.followup_from or args.no_episode_timeout
                or args.trials_per_task not in (None, 1)):
            parser.error("Plus requires --checkpoint, --plus-exclude-training and one official trial per variant")
        if args.plus_per_dimension is not None and args.plus_per_dimension < 1:
            parser.error("--plus-per-dimension must be positive")
        if args.plus_per_base_task is not None and args.plus_per_base_task < 1:
            parser.error("--plus-per-base-task must be positive")
        args.official_initial_states = True
    elif args.plus_exclude_training or args.plus_per_dimension is not None or args.plus_per_base_task is not None:
        parser.error("Plus selectors require --profile libero-plus")
    pro = args.profile == "libero-pro"
    if (args.pro_v2 or args.pro_recheck) and (not pro or args.official_completion_only):
        parser.error("PRO options require --profile libero-pro and learned completion")
    if pro:
        if (not args.checkpoint or args.task or args.initial_states_file or args.retry_failures_from
                or args.followup_from or args.no_episode_timeout):
            parser.error("Pro requires a checkpoint and its fixed test split")
        if args.start_trial != 1 or args.trials_per_task not in (1, 10):
            parser.error("Pro uses test states 1-10. Specify --start-trial 1 and --trials-per-task 1 or 10")
        args.official_initial_states = True
    elif args.pro_smoke:
        parser.error("--pro-smoke requires --profile libero-pro")
    ports, vision_port = PORTS, LOCAL_VISION_PORT
    if args.port_base is not None:
        if not 1024 <= args.port_base <= 65531:
            parser.error("--port-base must leave room for five unprivileged ports")
        ports = tuple(range(args.port_base, args.port_base + 4))
        vision_port = args.port_base + 4
    retry_source = args.retry_failures_from.resolve() if args.retry_failures_from else None
    followup_source = args.followup_from.resolve() if args.followup_from else None
    if args.start_trial < 0 or (args.start_trial and (retry_source or followup_source)):
        parser.error("--start-trial must be nonnegative; retry and follow-up reuse their original trials")
    if followup_source and (args.checkpoint is None or args.output_dir is None
                            or not args.official_initial_states or any(ids != "all" for _, ids in args.task or [])):
        parser.error("--followup-from requires --checkpoint, --output-dir and --official-initial-states; "
                     "select whole suites with --profile or --task SUITE all")
    retry_plan = None
    retry_suite = None
    if retry_source:
        if args.checkpoint is None or args.output_dir is None:
            parser.error("--retry-failures-from requires --checkpoint and a separate --output-dir")
        retry_plan = read_json(retry_source / "evaluation_plan.json")
        if len(retry_plan["suites"]) != 1:
            parser.error("retry source must contain results for one LIBERO suite")
        retry_suite, = retry_plan["suites"]
        args.task = [(retry_suite, retry_plan["task_ids"]), *(args.task or [])]
        if args.max_agent_feedback_rounds is None:
            args.max_agent_feedback_rounds = retry_plan["timing"]["max_agent_feedback_rounds"]
    if args.trials_per_task is None:
        args.trials_per_task = retry_plan["trials_per_task"] if retry_plan else 1
    if args.episode_timeout_s is None and not args.no_episode_timeout:
        args.episode_timeout_s = RETRY_EPISODE_TIMEOUT_S if retry_plan else DEFAULT_EPISODE_TIMEOUT_S
    if len(args.gpus) not in (1, 2) or len(set(args.gpus)) != len(args.gpus) or min(args.gpus) < 0:
        parser.error("provide one or two distinct physical GPU indices")
    if args.min_free_mib <= 0:
        parser.error("--min-free-mib must be positive")
    if args.policy_min_free_mib is not None and (len(args.gpus) != 2 or args.policy_min_free_mib <= 0):
        parser.error("--policy-min-free-mib must be positive and requires two GPUs")
    if args.trials_per_task < 1:
        parser.error("--trials-per-task must be positive")
    if args.episode_timeout_s is not None and (not isfinite(args.episode_timeout_s) or args.episode_timeout_s <= 0):
        parser.error("--episode-timeout-s must be finite and positive")
    if args.workers < 1:
        parser.error("--workers must be positive")
    if args.max_agent_feedback_rounds is not None and args.max_agent_feedback_rounds < 0:
        parser.error("feedback rounds must be nonnegative")
    if args.max_decision_rounds is not None and args.max_decision_rounds < 1:
        parser.error("--max-decision-rounds must be positive")
    if args.check_only and args.checkpoint is None:
        parser.error("--check-only requires --checkpoint")
    if args.run is None and (args.checkpoint is None or args.seed is None or args.output_dir is None):
        parser.error("Without --run, provide --checkpoint, --seed and --output-dir")
    suites = {}
    protocol = read_json(ROOT / "configs/libero-experiment.json")
    for suite, ids in args.task or []:
        if suite not in protocol["profiles"][args.profile] or suite in suites:
            parser.error(f"--task requires a distinct suite from {args.profile}")
        limit = protocol["suites"][suite]["tasks"]
        if ids != "all" and not all(i.isdecimal() and 0 <= int(i) < limit for i in ids.split(",")):
            parser.error(f"invalid task IDs for {suite}: {ids}")
        suites[suite] = ids
    if plus or pro:
        suites = {args.profile: "all"}
    elif not suites:
        suites = dict.fromkeys(protocol["profiles"][args.profile], "all")
    run = args.run.resolve(strict=True) if args.run else None
    seed = args.seed if args.seed is not None else read_json(run / "config.json")["seed"]
    output = (args.output_dir or run / "rollout-evaluation").resolve()
    if followup_source and (output == followup_source or output in followup_source.parents
                            or followup_source in output.parents):
        parser.error("follow-up output must be outside the original results")
    archive = output / "checkpoints"
    initial_states = (None if args.official_initial_states else
                      (args.initial_states_file or output / "held-out-initial-states.json").resolve())
    if initial_states is not None and not initial_states.is_file():
        parser.error(f"the initial state manifest is missing: {initial_states}")
    if args.checkpoint:
        checkpoint = args.checkpoint.resolve()
        if not (checkpoint / "jevlocal.json").is_file():
            parser.error(f"incomplete checkpoint: {checkpoint}")
        index = checkpoint / "model.safetensors.index.json"
        shards = set(read_json(index)["weight_map"].values()) if index.is_file() else {"model.safetensors"}
        if any(not (checkpoint / name).is_file() or (checkpoint / name).stat().st_size == 0
               for name in shards | {"config.json", "tokenizer_config.json"}):
            parser.error(f"checkpoint is missing model or tokenizer files: {checkpoint}")
        if not args.agent_config.is_file() and not args.local_vision_cuda:
            parser.error(f"the deployment Agent config is missing: {args.agent_config}")
        checkpoints = [checkpoint]
    else:
        print("Waiting for the current training run and checkpoint archive to finish.", flush=True)
        while not wait_for_checkpoint(run, archive):
            sleep(20)
        if not args.agent_config.is_file() and not args.local_vision_cuda:
            print(f"Waiting for the EMERGE agent configuration at {args.agent_config}.", flush=True)
            while not args.agent_config.is_file():
                sleep(30)
        checkpoints = sorted(path.parent for path in archive.glob("step-*/jevlocal.json"))

    episode_selections = {}
    if retry_plan:
        if output == retry_source or output in retry_source.parents or retry_source in output.parents:
            parser.error("retry output must be outside the original results")
        source_checkpoint = Path(read_json(retry_source.parent / "network.json")["checkpoint"]).resolve()
        source_timing = retry_plan["timing"]
        actual_state_hash = file_hash(initial_states) if initial_states else None
        if (source_checkpoint != checkpoint or retry_plan["seed"] != seed
                or actual_state_hash != retry_plan.get("initial_states_sha256")
                or retry_plan["trials_per_task"] != args.trials_per_task
                or source_timing["max_steps"] != protocol["suites"][retry_suite]["max_action_steps"]
                or source_timing["num_steps_wait"] != protocol["evaluation"]["settle_steps"]
                or source_timing["max_agent_feedback_rounds"] != args.max_agent_feedback_rounds):
            parser.error("retry must use the original checkpoint, seed, initial states and action budgets")
        source_timeout = source_timing["episode_timeout_s"]
        if source_timeout is None or (args.episode_timeout_s is not None and args.episode_timeout_s <= source_timeout):
            parser.error("retry episode timeout must exceed the original timeout")
        selected = failed_episode_selection(retry_source, retry_plan)
        if not selected:
            parser.error(f"no failed episodes to retry in {retry_source}")
        episode_selection = output / "retry-episodes.json"
        if episode_selection.is_file():
            if read_json(episode_selection) != selected:
                parser.error("retry selection changed; choose a new output directory")
        else:
            write_json(episode_selection, selected)
        episode_selections[retry_suite] = episode_selection
        limit = "no wall-clock limit" if args.no_episode_timeout else f"{args.episode_timeout_s:g}s"
        print(f"Selected {len(selected)} failed episodes in {retry_suite} ({limit}).", flush=True)

    discovery = {"host": "127.0.0.1", "start_port": ports[0], "end_port": ports[2]}
    driver_path = output / "driver.json"
    benchmark = args.profile if plus or pro else "libero"
    driver = read_json(ROOT / "configs" / f"{benchmark}-local.json")
    if pro:
        data = Path(os.environ.get("EMERGE_DATA_ROOT", ROOT / "data")).resolve() / "benchmarks"
        driver["libero"].update(libero_data_path=str(data / "libero-pro-data"),
                                libero_environment_cache_path=str(data / "libero-pro-environment"))
    source = ROOT / driver["libero"]["libero_source_path"]
    driver["libero"]["libero_source_path"] = str(source.absolute())
    harness_config = read_json(args.harness_config)
    if args.pro_v2 or args.pro_recheck:
        if not harness_config.get("libero_eval_guard") or harness_config.get("libero_official_completion"):
            parser.error("Use configs/harness-libero-guard.json for PRO options")
        harness_config.update(pro_v2=args.pro_v2, pro_recheck=args.pro_recheck)
    if args.max_decision_rounds is not None:
        harness_config["max_iterations"] = args.max_decision_rounds
    if args.official_completion_only:
        harness_config["libero_official_completion"] = True
    if driver_path.is_file():
        # Keep the observation cadence of existing rollouts when resuming.
        previous_vla = read_json(driver_path)["vla"]
        if "publish_observation" in previous_vla:
            driver["vla"]["publish_observation"] = previous_vla["publish_observation"]
    elif harness_config.get("mode", "active") == "active":
        # Active Jev disables the continuous visual monitor. Policy observations
        # and video still update each step; perception frames refresh at handoff.
        driver["vla"]["publish_observation"] = False
    driver["vla"]["discovery"] = discovery
    driver["perception_discovery"] = discovery
    write_json(driver_path, driver, overwrite=True)
    harness_config["endpoint"] = f"http://127.0.0.1:{ports[-1]}"
    harness = output / "harness.json"
    write_json(harness, harness_config, overwrite=True)

    # Keep runtime copies and any provider credentials in a private, temporary directory.
    with TemporaryDirectory(dir=output) as temporary:
        config = Path(temporary)
        agent_config = read_json(args.agent_config) if args.agent_config.is_file() else {}
        agent_config["model_services"] = discovery
        if args.max_decision_rounds is not None:
            defaults = agent_config.setdefault("agents", {}).setdefault("defaults", {})
            defaults.pop("maxToolIterations", None)
            defaults["max_tool_iterations"] = args.max_decision_rounds
        if args.local_vision_cuda:
            defaults = agent_config.setdefault("agents", {}).setdefault("defaults", {})
            defaults.update(provider="custom", model=LOCAL_VISION_MODEL, temperature=0)
            provider = agent_config.setdefault("providers", {}).setdefault("custom", {})
            provider["api_base"] = f"http://127.0.0.1:{vision_port}/v1"
        write_json(config / "agent.json", agent_config)

        if args.check_only:
            if args.local_vision_cuda:
                local_vision_assets()
            for name in ("EMERGE_AGENT_PYTHON", "EMERGE_SIM_PYTHON", "OPENPI_PYTHON",
                         "OPENPI_CHECKPOINT", "SAM3_CHECKPOINT", "VGGT_CHECKPOINT"):
                if not Path(os.environ[name]).exists():
                    parser.error(f"missing {name}: {os.environ[name]}")
        gpus = evaluation_gpus(args)
        if followup_source:
            suites, episode_selections = prepare_followup(followup_source, output, seed, args, suites, protocol)
            if not suites:
                print("No failed or unrun episodes in the follow-up plan.", flush=True)
                return
        os.environ.setdefault("TORCHDYNAMO_DISABLE", "1")
        os.environ["MUJOCO_GL"] = "osmesa"
        os.environ.setdefault("LP_NUM_THREADS", "4")
        runner_args = (["--no-episode-timeout"] if args.no_episode_timeout
                       else ["--episode-timeout-s", str(args.episode_timeout_s)])
        if args.max_agent_feedback_rounds is not None:
            runner_args.extend(["--max-agent-feedback-rounds", str(args.max_agent_feedback_rounds)])
        if plus:
            runner_args.extend(["--plus-exclude-training", str(args.plus_exclude_training.resolve(strict=True))])
            if args.plus_per_base_task:
                runner_args.extend(["--plus-per-base-task", str(args.plus_per_base_task)])
            elif args.plus_per_dimension:
                runner_args.extend(["--episodes-per-dimension", str(args.plus_per_dimension)])
            else:
                runner_args.append("--all-tasks")
        if pro:
            runner_args.extend(["--only-task", "libero_goal_swap:0", "--only-task", "libero_goal_task:0"]
                               if args.pro_smoke else ["--count", "40"])
        evaluate(seed, output, checkpoints, driver_path, config / "agent.json",
                 harness, gpus, record_video=args.record_video, suites=suites,
                 initial_states=initial_states, runner_args=runner_args,
                 trials_per_task=args.trials_per_task, local_vision_cuda=args.local_vision_cuda,
                 official_initial_states=args.official_initial_states, check_only=args.check_only,
                 episode_selections=episode_selections, start_trial=args.start_trial,
                 selection_start_trial=retry_plan["start_trial"] if retry_plan else 0,
                 workers=args.workers, ports=ports, vision_port=vision_port, plot=not args.no_plot)


if __name__ == "__main__":
    main()
