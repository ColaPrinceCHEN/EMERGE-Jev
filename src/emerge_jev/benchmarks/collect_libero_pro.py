"""Collect labeled-decision inputs on LIBERO-Pro's training and validation states."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

from .libero_series import checked_pro_protocol, load_runner
from ..io import jsonl, publish, file_hash, read_json, write_json, write_jsonl


ROOT = Path(__file__).resolve().parents[3]


def plan(work, driver, protocol):
    from .collect_libero_stream import initial_id

    _, runner = load_runner("libero-pro", ROOT / "third_party/EMERGE-Policy")
    source = (ROOT / driver["libero"]["libero_source_path"]).resolve()
    data = (ROOT / driver["libero"]["libero_data_path"]).resolve()
    runner._prepare_libero_pro_config(work, source, data)
    dimensions = runner._resolve_dimensions([runner._parse_dimension(d) for d in protocol["dimensions"]], data)
    registry = runner._load_benchmark_dict(source)
    ids, _ = runner._select_task_ids_by_dimension(registry, dimensions,
                                                  tasks_per_dimension=protocol["tasks_per_dimension"],
                                                  seed=protocol["seed"])
    by_split, hashes = {}, {}
    for split, budget in protocol["splits"].items():
        specs = runner._build_episode_specs(registry, data, ids, dimensions, seed=protocol["seed"], **budget)
        if len(specs) != 2 * protocol["tasks_per_dimension"] * budget["trials_per_task"]:
            raise ValueError(f"Incomplete Pro task coverage in {split}")
        for spec in specs:
            spec["benchmark"] = "libero-pro"
            spec["initial_state_id"] = initial_id(spec["initial_state"])
            key = (spec["suite"], spec["task_id"], spec["initial_state_id"])
            if hashes.setdefault(key, split) != split:
                raise ValueError(f"Pro initial state occurs in different splits: {spec['key']}")
        by_split[split] = specs
    return by_split


def write_plan(work, splits, protocol, driver_path):
    manifest = {"protocol": protocol, "driver_sha256": file_hash(driver_path), "splits": {
        split: [{k: spec[k] for k in ("key", "suite", "task_id", "initial_state_id", "instruction", "canonical_task")
                 if k in spec}
                for spec in specs] for split, specs in splits.items()
    }}
    path = work / "collection-plan.json"
    if path.exists():
        if read_json(path) != manifest:
            raise ValueError(f"The selected task or split changed in {path}")
    else:
        write_json(path, manifest)


def collect(work, split, spec, driver, protocol, budgets, *, reset_only=False):
    from .collect_libero_stream import CAMERAS, policy_events
    from robot.mujoco_simulation.mujuco_env_eval import MujocoEvalEnvManager
    from robot.vla.mujoco_policy_executor import VLAExecutor

    target = work / f"traces-{split}" / (spec["key"] + ".jsonl")
    if target.exists() and not reset_only:
        return
    libero = {**driver["libero"], "bddl_root": spec["bddl_root"],
              "bddl_file_name": Path(spec["bddl_file"]).relative_to(spec["bddl_root"]).as_posix()}
    steps = budgets[spec["base_suite"]]["max_action_steps"]
    evaluation = {"initial_state": spec["initial_state"], "seed": spec["seed"],
                  "num_steps_wait": protocol["settle_steps"], "max_action_steps": steps}
    with TemporaryDirectory(dir=work) as tmp:
        manager = MujocoEvalEnvManager(libero_config=libero, camera_config=CAMERAS,
                                      workspace=Path(tmp), evaluation_config=evaluation)
        try:
            manager.create()
            if reset_only:
                if not {"agentview_image", "robot0_eye_in_hand_image"} <= manager.latest_obs.keys():
                    raise ValueError("Simulator reset did not produce both policy cameras")
                print(f"Verified simulator reset: {spec['key']}", flush=True)
                return
            executor = VLAExecutor(manager, config={**driver["vla"], "publish_observation": False, "stop_on_success": True})
            try:
                events, actions = policy_events(spec["key"], spec["initial_state_id"], spec, manager, executor,
                                                steps, protocol["chunk_steps"])
            finally:
                executor.close()
            write_jsonl(target, events)
            print(f"{split} {spec['key']}: {actions} steps, success={manager.check_success()}", flush=True)
        finally:
            manager.close()


def reuse_traces(source, work, splits, protocol):
    """Copy complete matching episodes only. Never import a teacher cache."""
    original = read_json(source / "collection-plan.json")
    if original["protocol"] != protocol:
        raise ValueError("Source protocol changed")
    for split in ("train", "dev"):
        old = {s["key"]: s for s in original["splits"][split]}
        for spec in splits[split]:
            name = spec["key"] + ".jsonl"
            path = source / f"traces-{split}" / name
            target = work / f"traces-{split}" / name
            if not path.exists() or target.exists():
                continue
            expected = old[spec["key"]]
            if any(expected[k] != spec[k] for k in ("initial_state_id", "instruction", "task_id", "suite")):
                raise ValueError(f"Scene mismatch in {name}")
            events = list(jsonl(path))
            if not events or events[0].get("node") != "completion":
                raise ValueError(f"Missing opening decision in {name}")
            for event in events:
                if event.get("event") == "decision" and (
                        event["episode_id"] != spec["key"] or event["initial_state_id"] != spec["initial_state_id"]
                        or event["input"]["state"]["instruction"] != spec["instruction"]):
                    raise ValueError(f"Trace mismatch in {name}")
            publish(target, path.read_text(encoding="utf-8"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work-dir", required=True, type=Path)
    parser.add_argument("--driver-config", required=True, type=Path)
    parser.add_argument("--protocol", required=True, type=Path)
    parser.add_argument("--workers", type=int, default=1)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check-only", action="store_true")
    mode.add_argument("--plan-only", action="store_true", help="Freeze the split and import matching raw traces")
    parser.add_argument("--train-first", action="store_true")
    parser.add_argument("--pilot-subset", action="store_true")
    parser.add_argument("--reuse-traces", type=Path)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("workers must be positive")
    work = args.work_dir.resolve()
    work.mkdir(parents=True, exist_ok=True)
    driver = read_json(args.driver_config)
    protocol = checked_pro_protocol(read_json(args.protocol))
    splits = plan(work, driver, protocol)
    if args.pilot_subset:
        # One training state per suite and dimension, two held-out dev resets.
        selected = {}
        for spec in splits["train"]:
            selected.setdefault((spec["dimension_slug"], spec["base_suite"]), spec)
        if len(selected) != 8:
            raise ValueError("Incomplete pilot coverage")
        splits = {"train": list(selected.values()), "dev": splits["dev"][:2]}
    write_plan(work, splits, protocol, args.driver_config)
    budgets = read_json(ROOT / "configs/libero-experiment.json")["suites"]
    print("Pro split sizes: " + ", ".join(f"{split}={len(rows)}" for split, rows in splits.items()), flush=True)
    if args.check_only:
        for dimension in protocol["dimensions"]:
            spec = next(spec for spec in splits["dev"] if spec["dimension_slug"] == dimension)
            collect(work, "dev", spec, driver, protocol, budgets, reset_only=True)
        return
    if args.reuse_traces:
        reuse_traces(args.reuse_traces, work, splits, protocol)
    if args.plan_only:
        return
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for split in (("train", "dev") if args.train_first else ("dev", "train")):
            print(f"Collecting {split} ({len(splits[split])} episodes, skipping completed files)", flush=True)
            for _ in pool.map(lambda spec: collect(work, split, spec, driver, protocol, budgets), splits[split]):
                pass


if __name__ == "__main__":
    main()
