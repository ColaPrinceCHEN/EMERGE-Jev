"""Compare native pi0.5, rule recovery, Jev recovery, and EMERGE-Policy in LIBERO."""

import argparse
from contextlib import ExitStack
from dataclasses import asdict
from datetime import datetime
import hashlib
import json
from math import isfinite
import os
from pathlib import Path
import re
from statistics import median, quantiles
from time import monotonic

from emerge_jev.benchmarks.context import DEFAULT_EPISODE_TIMEOUT_S
from emerge_jev.benchmarks.libero_recovery import Disturbance, RecoveryEnvironment, run_policy
from emerge_jev.benchmarks.libero_series import load_runner
from emerge_jev.io import file_hash, read_json, write_json

from evaluate_libero_checkpoints import (
    LOCAL_VISION_MODEL, LOCAL_VISION_PORT, PORTS, ROOT, gpu_uuids,
    local_cuda_vision, local_vision_assets, server,
)


ARMS = ("native", "rule", "jev", "emerge-policy")
SCENARIOS = ("clean", "grasp", "occlusion")
STATES = ROOT / "artifacts/libero40-jev-repair/heldout-states.json"
REFERENCE = (ROOT / "artifacts/libero40-formal-online/training-resume-20261123-224026"
             / "rollout-evaluation/checkpoints/step-015000")
VENDOR = ROOT / "third_party/EMERGE-Policy"


def preflight(args, out):
    driver = read_json(ROOT / "configs/libero-local.json")
    protocol = read_json(ROOT / "configs/libero-experiment.json")
    if args.suite not in protocol["profiles"]["libero40"]:
        raise ValueError("Choose a LIBERO-40 suite")
    states = read_json(args.states) if args.states is not None else None
    selected = args.task_ids or "all"
    if states is not None:
        tasks = states.get(args.suite, {})
        if not tasks:
            raise ValueError(f"No held-out states for {args.suite} in {args.states}")
        selected = args.task_ids or ",".join(sorted(tasks, key=int))
    base, _ = load_runner("libero", VENDOR)
    base._prepare_libero_config(out, Path(driver["libero"]["libero_source_path"]))
    specs = base._build_episode_specs(suite_names=[args.suite], task_ids_text=selected,
                                      trials_per_task=args.trials, start_trial=args.start_trial, seed=args.seed,
                                      initial_states_by_task=states)
    paths = [Path(os.environ[name]) for name in ("EMERGE_SIM_PYTHON", "OPENPI_PYTHON", "OPENPI_CHECKPOINT")]
    if not (paths[-1] / "model.safetensors").is_file():
        raise FileNotFoundError(f"Missing local π0.5 PyTorch weights in {paths[-1]}")
    if not any((paths[-1] / "assets").rglob("norm_stats.json")):
        raise FileNotFoundError(f"Missing local π0.5 normalization statistics in {paths[-1]}")
    if "jev" in args.arms:
        meta = read_json(args.checkpoint / "jevlocal.json")
        index = args.checkpoint / "model.safetensors.index.json"
        shards = set(read_json(index)["weight_map"].values()) if index.is_file() else {"model.safetensors"}
        paths.extend(args.checkpoint / name for name in shards | {"config.json", "tokenizer_config.json"})
        paths.append(Path(os.environ["EMERGE_AGENT_PYTHON"]))
    else:
        meta = None
    perception = Path(os.environ["EMERGE_SIM_PYTHON"]).parents[2] / "perception_server/bin/python"
    if "emerge-policy" in args.arms:
        local_vision_assets()
        paths.append(Path(os.environ["VGGT_CHECKPOINT"]))
    if "emerge-policy" in args.arms or args.sam3_target:
        paths.extend((perception, Path(os.environ["SAM3_CHECKPOINT"])))
    for path in paths:
        if not path.exists():
            raise FileNotFoundError(path)
    return base, driver, specs, meta, perception, protocol


def direct_episode(spec, driver, out, args, arm, sam3):
    out.mkdir(parents=True)
    env = RecoveryEnvironment(
        workspace=out,
        libero_config={**driver["libero"], "bddl_root": spec["bddl_root"], "bddl_file_name": spec["bddl_file"]},
        camera_config={name: driver["cameras"][name] for name in ("agentview", "robot0_eye_in_hand")},
        evaluation_config={**driver["evaluation"], "initial_state": spec["initial_state"], "seed": spec["seed"],
                           "num_steps_wait": args.settle_steps, "max_action_steps": args.max_steps,
                           "status_path": str(out / "status.json")},
    )
    try:
        env.create()
        started = monotonic()
        events, reason = run_policy(
            env, driver, arm, spec["instruction"], args.max_steps, started + args.timeout,
            jev_endpoint=f"http://127.0.0.1:{args.port_base + 3}", threshold=args.jev_threshold,
            max_interventions=args.max_interventions, sam3=sam3, target=args.sam3_target,
        )
        elapsed = monotonic() - started
        status = read_json(out / "status.json")
        success = status["success"] and elapsed <= args.timeout
        return {
            "success": success, "action_steps": status["action_steps"], "rollout_duration_s": round(elapsed, 3),
            "time_to_success_s": round(elapsed, 3) if success else None,
            "termination_reason": ("episode_timeout" if elapsed > args.timeout else reason),
            "disturbance": status["metadata"]["disturbance"], "events": events, "attempt_dir": str(out),
        }
    finally:
        env.close()


class RecoveryWatchdog:
    """Keep the vendor Agent, replacing only its evaluator-side fault injector."""

    def __init__(self, subprocess):
        self.subprocess = subprocess

    def __getattr__(self, name):
        return getattr(self.subprocess, name)

    def Popen(self, command, *args, **kwargs):
        if isinstance(command, list) and command[1:3] == ["-m", "robot.controller"]:
            command = [*command[:2], "emerge_jev.benchmarks.libero_recovery", *command[3:]]
        return self.subprocess.Popen(command, *args, **kwargs)


def service_metrics(out, offsets):
    metrics = {}
    for service, offset in offsets.items():
        with (out / f"{service}.log").open("rb") as log:
            log.seek(offset)
            data = log.read().decode(errors="replace")
        pattern = r"total time\s*=\s*([0-9.]+) ms" if service == "vision-cuda" else r"\binfer_ms=([0-9.]+)"
        timings = [float(value) for value in re.findall(pattern, data)]
        metrics[service] = {"completed_calls": len(timings), "reported_inference_s": round(sum(timings) / 1000, 4)}
    return metrics


def summarize(rows, args):
    result = {}
    for arm in args.arms:
        result[arm] = {}
        for scenario in args.scenarios:
            group = [row for row in rows if row["arm"] == arm and row["scenario"] == scenario]
            valid = [row for row in group if not row["infrastructure_error"]]
            exposed = [row for row in valid if row["disturbance"]["exposed_steps"]]
            times = [row["rollout_duration_s"] for row in valid if row["rollout_duration_s"] is not None]
            success = sum(row["success"] for row in valid)
            result[arm][scenario] = {
                "episodes": len(group), "infrastructure_errors": len(group) - len(valid),
                "successes": success, "success_rate": success / len(valid) if valid else None,
                "exposed": len(exposed), "exposed_successes": sum(row["success"] for row in exposed),
                "episodes_triggered": sum(bool(row.get("events")) for row in valid) if arm in ("rule", "jev") else None,
                "episodes_with_recovery_service_error": sum(
                    any("decision_error" in event or "perception_error" in event for event in row.get("events", []))
                    for row in valid
                ),
                "wall_p50_s": median(times) if times else None,
                "wall_p90_s": quantiles(times, n=10, method="inclusive")[-1] if len(times) > 1 else None,
                "mean_capped_time_to_success_s": (
                    sum(min(row["time_to_success_s"], args.timeout) if row["success"] else args.timeout
                        for row in valid) / len(valid) if valid else None
                ),
                "completed_model_calls": {
                    key: sum(row["models"].get(key, {}).get("completed_calls", 0) for row in valid)
                    for key in ("openpi", "vggt", "sam3", "vision-cuda", "jev")
                },
                "reported_inference_s": {
                    key: round(sum(row["models"].get(key, {}).get("reported_inference_s", 0) for row in valid), 4)
                    for key in ("openpi", "vggt", "sam3", "vision-cuda", "jev")
                },
            }
    comparisons = {}
    native = {(row["scenario"], row["episode_key"]): row for row in rows
              if row["arm"] == "native" and not row["infrastructure_error"]}
    for arm in set(args.arms) - {"native"}:
        comparisons[arm] = {}
        for scenario in args.scenarios:
            pairs = [(native[(scenario, row["episode_key"])], row) for row in rows
                     if row["scenario"] == scenario and row["arm"] == arm and not row["infrastructure_error"]
                     and (scenario, row["episode_key"]) in native]
            joint = [(base, arm_row) for base, arm_row in pairs
                     if scenario == "clean" or (base["disturbance"]["exposed_steps"]
                                                 and arm_row["disturbance"]["exposed_steps"])]
            comparisons[arm][scenario] = {
                "pairs": len(pairs), "jointly_exposed_pairs": len(joint) if scenario != "clean" else None,
                "native_fail_arm_success": sum(not base["success"] and row["success"] for base, row in joint),
                "native_success_arm_fail": sum(base["success"] and not row["success"] for base, row in joint),
            }
    return {"arms": result, "paired_vs_native": comparisons}


def run(args, out, base, driver, specs, meta, perception):
    required = args.min_free_mib or (55000 if len(args.gpus) == 1 and "emerge-policy" in args.arms else 30000)
    gpus = gpu_uuids(args.gpus, required)
    if gpus is None:
        raise RuntimeError(f"Requested GPUs need {required} MiB free per card; no service started")
    pi_port, vg_port, sam_port, jev_port = range(args.port_base, args.port_base + 4)
    discovery = {"host": "127.0.0.1", "start_port": pi_port, "end_port": sam_port}
    driver["vla"].update(discovery={**discovery, "end_port": pi_port})
    driver["perception_discovery"] = discovery
    agent = out / "agent.json"
    write_json(agent, {
        "tools": {"restrict_to_workspace": True},
        "agents": {"defaults": {"provider": "custom", "model": LOCAL_VISION_MODEL, "temperature": 0,
                                "context_window_tokens": 32768, "max_tokens": 3072}},
        "providers": {"custom": {"api_base": f"http://127.0.0.1:{LOCAL_VISION_PORT}/v1"}},
        "model_services": discovery,
    })
    upstream = base._build_parser().parse_args([
        "--policy-backend", "vla", "--max-steps", str(args.max_steps),
        "--num-steps-wait", str(args.settle_steps), "--episode-timeout-s", str(args.timeout),
        "--agent-config", str(agent), "--max-agent-feedback-rounds", "0",
    ])
    base.subprocess = RecoveryWatchdog(base.subprocess)

    def start_model(stack, name, python, port, gpu, switches):
        command = [python, "-m", f"external_model_server.{name}_server", "--host", "127.0.0.1",
                   "--port", str(port), *switches]
        stack.enter_context(server(command, port, gpu, out / f"{name}.log"))

    rows = []
    with ExitStack() as stack:
        start_model(stack, "openpi", os.environ["OPENPI_PYTHON"], pi_port, gpus[0],
                    ["--config-name", os.environ["OPENPI_CONFIG"], "--checkpoint-dir", os.environ["OPENPI_CHECKPOINT"]])
        print("Warming up OpenPI with one unscored action chunk", flush=True)
        driver["evaluation"] = {"disturbance": asdict(Disturbance())}
        warm_args = argparse.Namespace(**vars(args))
        warm_args.max_steps = driver["vla"]["replan_steps"]
        warm_args.timeout = 310
        warm_driver = {**driver, "vla": {**driver["vla"], "timeout": 300}}
        warmup = direct_episode(specs[0], warm_driver, out / "warmup", warm_args, "native", None)
        write_json(out / "warmup" / "result.json", warmup)
        if warmup["action_steps"] == 0 and not warmup["success"]:
            raise RuntimeError(f"OpenPI warm-up failed: {warmup['termination_reason']}")

        if "emerge-policy" in args.arms:
            stack.enter_context(local_cuda_vision(out, gpus[-1], context_tokens=32768))
            start_model(stack, "vggt", perception, vg_port, gpus[-1], ["--model-path", os.environ["VGGT_CHECKPOINT"]])
        if "emerge-policy" in args.arms or args.sam3_target:
            start_model(stack, "sam3", perception, sam_port, gpus[-1],
                        ["--model-path", os.environ["SAM3_CHECKPOINT"], "--max-views-per-forward", "1"])
        sam3 = None
        if args.sam3_target:
            from external_model_server.model_service.client import ModelClient
            from external_model_server.model_service.discovery import DiscoveryConfig, ServiceDiscovery
            from external_model_server.schemas import SAM3

            sam3 = ModelClient(SAM3, discovery=ServiceDiscovery(DiscoveryConfig(
                host="127.0.0.1", start_port=sam_port, end_port=sam_port,
            )))
            stack.callback(sam3.close)
        if meta:
            network = out / "network.json"
            write_json(network, {**meta["network"], "checkpoint": str(args.checkpoint), "device": "cuda:0"})
            seed_jev = ("import sys, torch; from emerge_jev.cli import main; "
                        "torch.manual_seed(int(sys.argv[1])); main(sys.argv[2:])")
            command = [os.environ["EMERGE_AGENT_PYTHON"], "-c", seed_jev, str(args.seed), "serve",
                       "--config", str(network), "--port", str(jev_port)]
            stack.enter_context(server(command, jev_port, gpus[0], out / "jev.log", health="/health"))
        if "emerge-policy" in args.arms:
            base._check_model_services(upstream, driver)

        service_logs = [name for name in ("openpi", "vggt", "sam3", "vision-cuda") if (out / f"{name}.log").exists()]
        for index, (spec, scenario) in enumerate((spec, scenario) for spec in specs for scenario in args.scenarios):
            fault = Disturbance(scenario, args.fault_steps, args.occlusion_start)
            driver["evaluation"] = {"disturbance": asdict(fault)}
            state_hash = hashlib.sha256(
                json.dumps(spec["initial_state"], separators=(",", ":"), allow_nan=False).encode()
            ).hexdigest()
            # Rotate order so startup effects do not systematically favor one arm.
            offset = index % len(args.arms)
            for arm in args.arms[offset:] + args.arms[:offset]:
                print(f"{spec['key']} {scenario} {arm}", flush=True)
                log_offsets = {name: (out / f"{name}.log").stat().st_size for name in service_logs}
                folder = out / arm / scenario
                if arm == "emerge-policy":
                    row = base._run_episode(spec, args=upstream, base_driver_config=driver, output_dir=folder)
                    status_path = Path(row["attempt_dir"]) / "status.json"
                    status = read_json(status_path) if status_path.is_file() else {}
                    row["disturbance"] = status.get("metadata", {}).get("disturbance", {"exposed_steps": 0})
                    if row["initial_state_sha256"] != state_hash:
                        raise RuntimeError(f"Initial state mismatch on {spec['key']}")
                    if str(row["termination_reason"]).startswith("watchdog_exit_"):
                        row["termination_reason"] = f"infrastructure_error:{row['termination_reason']}"
                    if row["success"] and row["rollout_duration_s"] > args.timeout:
                        row.update(success=False, time_to_success_s=None, termination_reason="episode_timeout")
                else:
                    policy_timeout = min(driver["vla"].get("timeout", 120), 30)
                    direct_driver = {**driver, "vla": {**driver["vla"], "timeout": policy_timeout}}
                    row = direct_episode(spec, direct_driver, folder / spec["key"].replace(":", "-"), args, arm, sam3)
                row["models"] = service_metrics(out, log_offsets)
                predictions = [event["decision"]["prediction"] for event in row.get("events", []) if event.get("decision")]
                row["models"]["jev"] = {
                    "completed_calls": len(predictions),
                    "reported_inference_s": round(sum(p.get("latency_s", 0) for p in predictions), 4),
                    "rationale_tokens": sum(p.get("rationale_tokens", 0) for p in predictions),
                }
                row.update(scenario=scenario, arm=arm, episode_key=spec["key"], initial_state_sha256=state_hash,
                           infrastructure_error=base._is_infrastructure_error(row), max_action_steps=args.max_steps,
                           **{name: spec[name] for name in ("suite", "task_id", "trial", "seed", "instruction")})
                rows.append(row)
                with (out / "results.jsonl").open("a", encoding="utf-8") as stream:
                    stream.write(json.dumps(row, ensure_ascii=False) + "\n")
                write_json(out / "summary.json", summarize(rows, args), overwrite=True)
                print(f"  {row['termination_reason']}, {row['action_steps']} actions, {row['rollout_duration_s']} s", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpus", nargs="+", type=int, default=[])
    parser.add_argument("--port-base", type=int, default=PORTS[0],
                        help="First of four consecutive loopback ports for OpenPI, VGGT, SAM3 and Jev")
    parser.add_argument("--arms", nargs="+", choices=ARMS, default=list(ARMS))
    parser.add_argument("--scenarios", nargs="+", choices=SCENARIOS, default=list(SCENARIOS))
    parser.add_argument("--suite", default="libero_spatial")
    parser.add_argument("--task-ids")
    parser.add_argument("--trials", type=int, default=1)
    parser.add_argument("--start-trial", type=int, default=0)
    parser.add_argument("--seed", type=int, default=7)
    scenes = parser.add_mutually_exclusive_group()
    scenes.add_argument("--states", type=Path, default=STATES)
    scenes.add_argument("--official-initial-states", action="store_true")
    parser.add_argument("--checkpoint", type=Path, default=REFERENCE)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--check-only", action="store_true")
    parser.add_argument("--min-free-mib", type=int)
    parser.add_argument("--timeout", type=float, default=DEFAULT_EPISODE_TIMEOUT_S)
    parser.add_argument("--fault-steps", type=int, default=14)
    parser.add_argument("--occlusion-start", type=int, default=28)
    parser.add_argument("--jev-threshold", type=float, default=0.8)
    parser.add_argument("--max-interventions", type=int, default=2)
    parser.add_argument("--sam3-target", help="Optional visible target category shared by all selected tasks")
    args = parser.parse_args()
    if not args.check_only and not 1 <= len(args.gpus) <= 2:
        parser.error("--gpus requires one or two physical GPU indices")
    if len(set(args.gpus)) != len(args.gpus) or any(index < 0 for index in args.gpus):
        parser.error("GPU indices must be distinct and nonnegative")
    if not 1024 <= args.port_base <= 65532:
        parser.error("--port-base needs four consecutive unprivileged TCP ports")
    if len(set(args.arms)) != len(args.arms) or len(set(args.scenarios)) != len(args.scenarios):
        parser.error("Arms and scenarios must be distinct")
    if (not isfinite(args.timeout)
            or min(args.trials, args.fault_steps, args.occlusion_start, args.timeout, args.max_interventions) <= 0
            or args.start_trial < 0 or (args.min_free_mib is not None and args.min_free_mib <= 0)
            or not 0 <= args.jev_threshold <= 1):
        parser.error("Use positive budgets and a Jev threshold in [0,1]")
    out = (args.out or ROOT / "artifacts" / datetime.now().strftime("libero-recovery-%Y%m%d-%H%M%S-%f")).resolve()
    out.mkdir(parents=True, exist_ok=False)
    args.states = None if args.official_initial_states else args.states.resolve()
    args.checkpoint = args.checkpoint.resolve()
    base, driver, specs, meta, perception, protocol = preflight(args, out)
    args.settle_steps = protocol["evaluation"]["settle_steps"]
    args.max_steps = protocol["suites"][args.suite]["max_action_steps"]
    if "occlusion" in args.scenarios and args.occlusion_start >= args.max_steps:
        parser.error("The occlusion must start before the action step limit")
    write_json(out / "protocol.json", {
        **{key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()},
        "episodes": [spec["key"] for spec in specs], "openpi_checkpoint": os.environ["OPENPI_CHECKPOINT"],
        "initial_states_sha256": file_hash(args.states) if args.states is not None else None,
        "torchdynamo_disabled": os.environ.get("TORCHDYNAMO_DISABLE") == "1",
        "timer": "wall seconds from simulator ready, including decision and recovery, excluding model startup",
        "model_timings": "server-reported inference durations from completed requests, not CUDA kernel time",
    })
    print(f"{len(specs) * len(args.scenarios) * len(args.arms)} planned rollouts. Output {out}", flush=True)
    if not args.check_only:
        run(args, out, base, driver, specs, meta, perception)


if __name__ == "__main__":
    main()
