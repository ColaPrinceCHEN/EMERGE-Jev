"""Run the LIBERO Jev repair pilot using separate experiment artifacts."""

import argparse
from collections import Counter
from datetime import datetime
import os
from pathlib import Path
import shutil
import subprocess

from emerge_jev.decision.harness import HarnessConfig, localization_outcome
from emerge_jev.io import read_json, write_json

from evaluate_libero_checkpoints import gpu_uuids, server
from libero_jev_repair_data import (
    ROOT, TASKS, freeze_json, prepare_dataset, prepare_scenes, rollout_rows, trace_events,
)
from plot_libero_rollouts import aggregate, paired_evaluations, plot


FORMAL = ROOT / "artifacts/libero40-formal-online"
RUN = FORMAL / "training-resume-20261123-224026"
REFERENCE = RUN / "rollout-evaluation/checkpoints/step-015000"
HELDOUT = (FORMAL / "training-resume-20261122-235155/rollout-evaluation"
           / "step-011000-gpu0/held-out/held-out-initial-states.json")
VISION_PORT = 11490
VISION_MODEL = "libero-repair-vision:8b"


def check_assets(out, trials):
    paths = [REFERENCE / "jevlocal.json", FORMAL / "train.sqlite", FORMAL / "dev.jsonl", HELDOUT]
    paths += [Path(os.environ[name]) for name in (
        "EMERGE_AGENT_PYTHON", "EMERGE_SIM_PYTHON", "OPENPI_PYTHON", "OPENPI_CHECKPOINT",
        "EMERGE_JEV_MODEL_PATH", "SAM3_CHECKPOINT", "VGGT_CHECKPOINT",
    )]
    paths.append(Path(os.environ["EMERGE_SIM_PYTHON"]).parents[2] / "perception_server/bin/python")
    prep = Path((ROOT / "artifacts/new-server/libero-training-prep-path.txt").read_text().strip())
    binary = prep / "ollama-runtime/lib/ollama/llama-server"
    model, projector = [(prep / "ollama-models/blobs" / name)
                        for name in (FORMAL / "teacher-weights.txt").read_text().splitlines()]
    paths.extend([binary, model, projector])
    for path in paths:
        if not path.exists():
            raise FileNotFoundError(path)
    for folder in (REFERENCE, Path(os.environ["EMERGE_JEV_MODEL_PATH"])):
        index = folder / "model.safetensors.index.json"
        names = set(read_json(index)["weight_map"].values()) if index.is_file() else {"model.safetensors"}
        for name in names | {"config.json", "tokenizer_config.json"}:
            if not (folder / name).is_file():
                raise FileNotFoundError(folder / name)
    if shutil.which("ffmpeg") is None:
        raise RuntimeError("ffmpeg is required for diagnostic videos")
    prepare_scenes(Path(os.environ["EMERGE_DATA_ROOT"]) / "libero40-raw", FORMAL, HELDOUT, out, trials)
    return binary, model, projector


def launch(command):
    subprocess.run([str(arg) for arg in command], cwd=ROOT, check=True)


def evaluate(out, gpus, checkpoint, tag, split, mode=None, *, trials=1):
    config = {**read_json(ROOT / "configs/harness.json"), "max_localization_attempts": 2}
    if mode:
        config.update(libero_diagnostic=mode, max_localization_attempts=None,
                      max_iterations=1 if mode == "policy_probe" else 2)
    else:
        config["max_iterations"] = 18
    HarnessConfig(**config)
    harness = freeze_json(out / f"harness-{mode or 'learned'}.json", config)
    agent = freeze_json(out / "agent.json", {
        "tools": {"restrict_to_workspace": True},
        "agents": {"defaults": {"provider": "custom", "model": VISION_MODEL, "temperature": 0}},
        "providers": {"custom": {"api_base": f"http://127.0.0.1:{VISION_PORT}/v1"}},
    })
    target = out / tag
    tasks = {"libero_spatial": (0,)} if mode == "policy_probe" else TASKS
    command = [
        os.environ["EMERGE_AGENT_PYTHON"], ROOT / "scripts/evaluate_libero_checkpoints.py",
        "--run", RUN, "--checkpoint", checkpoint, "--output-dir", target, "--gpus", *gpus,
        "--harness-config", harness, "--agent-config", agent, "--initial-states-file", out / f"{split}-states.json",
        "--max-agent-feedback-rounds", 0, "--trials-per-task", trials, "--record-video",
    ]
    if mode == "policy_probe":
        command.extend(["--episode-timeout-s", 150])
    for suite, ids in tasks.items():
        command.extend(["--task", suite, ",".join(map(str, ids))])
    launch(command)
    expected = sum(map(len, tasks.values())) * trials
    rows = rollout_rows(target)
    if len(rows) != expected:
        raise RuntimeError(f"{tag}: expected {expected} completed episodes, found {len(rows)}")
    return rows


def check_probe(out):
    rows = rollout_rows(out / "probe")
    if len(rows) != 1:
        raise RuntimeError("Run the single-episode pi0.5 action probe first.")
    row = rows[0]
    video = row.get("video_path")
    trace = trace_events(row)
    selected = any(event.get("event") == "decision" and event.get("node") == "skill_selection"
                   and event["prediction"].get("source") == "policy_probe"
                   and event["prediction"]["choice"] == "execute_policy" for event in trace)
    if (not selected or row["action_steps"] < 1 or not video or not Path(video).is_file()
            or str(row["termination_reason"]).startswith("infrastructure_error:")):
        raise RuntimeError(f"Action probe did not pass: {row['termination_reason']}, "
                           f"{row['action_steps']} steps, video={video}. See {row['attempt_dir']}")
    print(f"Action probe passed: {row['action_steps']} steps, video {video}", flush=True)


def train_arm(out, gpus, arm, steps):
    folder = out / "training" / arm
    folder.mkdir(parents=True, exist_ok=True)
    conf = read_json(RUN / "config.json")
    conf["network"]["checkpoint"] = str(REFERENCE) if arm == "warm" else None
    interval = min(64, steps)
    conf.update(mode="sft", train=str(out / "train.jsonl"), dev=str(out / "dev.jsonl"), out=str(folder / "run"),
                steps=steps, stream_passes=None, keep_stream_checkpoints=None, resume=None,
                weighted_sampling=True, eval_every=interval, eval_limit=128, save_every=interval)
    config = freeze_json(folder / "config.json", conf)
    final = [p for p in folder.glob("*/checkpoint") if (p / "training.pt").is_file()
             and read_json(p / "jevlocal.json")["step"] == steps]
    if final:
        return max(final, key=lambda p: p.stat().st_mtime_ns)
    candidates = [(read_json(p / "jevlocal.json")["step"], p)
                  for p in folder.glob("*/checkpoint-*") if (p / "training.pt").is_file()]
    recoverable = [item for item in candidates if item[0] < steps]
    output = folder / ("run-" + datetime.now().strftime("%Y%m%d-%H%M%S-%f"))
    cmd = [os.environ["EMERGE_AGENT_PYTHON"], ROOT / "scripts/train_jev.py", "sft", "--gpus", *gpus,
           "--min-free-mib", 43000, "--config", config, "--out", output]
    if recoverable:
        cmd.extend(["--resume", max(recoverable)[1]])
    launch(cmd)
    checkpoint = output / "checkpoint"
    if not (checkpoint / "training.pt").is_file() or read_json(checkpoint / "jevlocal.json")["step"] != steps:
        raise RuntimeError(f"Missing final pilot checkpoint: {checkpoint}")
    return checkpoint


def summarize(out, split, sources):
    paths = [(arm, out / f"{split}-{arm}" / "validation") for arm in sources]
    series = paired_evaluations(paths)
    report = {}
    for arm, (episodes, _) in series.items():
        transitions = Counter()
        for row in episodes.values():
            previous = None
            for event in trace_events(row):
                if event.get("event") != "action":
                    continue
                action = event["action"]["id"]
                if previous == "found":
                    transitions["after_found"] += 1
                    transitions["found_to_motion"] += (action == "execute_policy" and not event["failed"]
                                                       and row["action_steps"] > 0
                                                       and event["before"] != event["after"])
                previous = localization_outcome(event["result"]) if action == "object_location" else None
                if previous:
                    transitions["localization_attempts"] += 1
            transitions["found_without_next_action"] += previous == "found"
        report[arm] = {**aggregate(episodes),
                       "moved_episodes": sum(row["action_steps"] > 0 for row in episodes.values()),
                       "zero_motion_episodes": sum(row["action_steps"] == 0 for row in episodes.values()),
                       "timeouts": sum(row["termination_reason"] == "episode_timeout" for row in episodes.values()),
                       **{key: transitions[key] for key in (
                           "localization_attempts", "after_found", "found_to_motion", "found_without_next_action")}}
    write_json(out / f"{split}-comparison.json", report, overwrite=True)
    plot({}, series, out / f"{split}-comparison.png")
    print(f"{split}: {report}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpus", type=int, nargs=2, default=[2, 4])
    parser.add_argument("--out", type=Path, default=ROOT / "artifacts/libero40-jev-repair")
    parser.add_argument("--phase", choices=("all", "probe", "collect", "train", "compare"), default="all")
    parser.add_argument("--check-only", action="store_true")
    parser.add_argument("--collect-trials", type=int, default=3)
    parser.add_argument("--steps", type=int, default=128)
    args = parser.parse_args()
    if len(set(args.gpus)) != 2 or min(args.gpus) < 0 or args.collect_trials < 2 or args.steps < 2:
        parser.error("Choose two distinct GPUs, at least two collection trials and two training steps.")
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    binary, model, projector = check_assets(out, args.collect_trials)
    spec = {"gpus": args.gpus, "training_steps_per_arm": args.steps, "collection_trials": args.collect_trials,
            "reference": str(REFERENCE), "tasks": {suite: list(ids) for suite, ids in TASKS.items()}}
    freeze_json(out / "experiment.json", spec)
    print(f"Verified inputs and training/held-out scene provenance: {out}", flush=True)
    if args.check_only:
        return
    if gpu_uuids(args.gpus, 43000) is None:
        raise RuntimeError(f"Both GPUs {args.gpus} need 43,000 MiB free. No experiment launched.")

    if args.phase in ("all", "probe") and not rollout_rows(out / "probe"):
        evaluate(out, args.gpus, REFERENCE, "probe", "train", mode="policy_probe")
    check_probe(out)
    if args.phase == "probe":
        return

    vision = [str(binary), "--model", str(model), "--mmproj", str(projector),
              "--alias", VISION_MODEL, "--host", "127.0.0.1", "--port", str(VISION_PORT),
              "--offline", "--no-webui", "--jinja", "--gpu-layers", "0", "--no-mmproj-offload",
              "--ctx-size", "8192", "--parallel", "1", "--threads", "6", "--threads-batch", "8",
              "--image-min-tokens", "64", "--image-max-tokens", "256"]
    if args.phase in ("all", "collect"):
        with server(vision, VISION_PORT, "", out / "vision.log", health="/health"):
            evaluate(out, args.gpus, REFERENCE, "collection", "train", mode="collect_transitions",
                     trials=args.collect_trials)
    data = prepare_dataset(FORMAL, out, out / "collection")
    print(f"Prepared repair data: {data}", flush=True)
    if args.phase == "collect":
        return

    if args.phase == "compare":
        arms = {"reference": REFERENCE, **{k: Path(v) for k, v in read_json(out / "pilot-checkpoints.json").items()}}
    else:
        arms = {"reference": REFERENCE, **{arm: train_arm(out, args.gpus, arm, args.steps)
                                            for arm in ("warm", "base")}}
        freeze_json(out / "pilot-checkpoints.json", {arm: str(cp) for arm, cp in arms.items() if arm != "reference"})
    if args.phase == "train":
        return
    with server(vision, VISION_PORT, "", out / "vision.log", health="/health"):
        for split in ("train", "heldout"):
            for arm, checkpoint in arms.items():
                evaluate(out, args.gpus, checkpoint, f"{split}-{arm}", split)
            summarize(out, split, arms)


if __name__ == "__main__":
    main()
