"""Collect labeled-decision inputs on LIBERO-Pro's training and validation states."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

from .collect_libero_stream import CAMERAS, initial_id, policy_events
from .libero_series import checked_pro_protocol, load_runner
from ..io import file_hash, read_json, write_json, write_jsonl


ROOT = Path(__file__).resolve().parents[3]


def plan(work, driver, protocol):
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work-dir", required=True, type=Path)
    parser.add_argument("--driver-config", required=True, type=Path)
    parser.add_argument("--protocol", required=True, type=Path)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("workers must be positive")
    work = args.work_dir.resolve()
    work.mkdir(parents=True, exist_ok=True)
    driver = read_json(args.driver_config)
    protocol = checked_pro_protocol(read_json(args.protocol))
    splits = plan(work, driver, protocol)
    write_plan(work, splits, protocol, args.driver_config)
    budgets = read_json(ROOT / "configs/libero-experiment.json")["suites"]
    print("Pro split sizes: " + ", ".join(f"{split}={len(rows)}" for split, rows in splits.items()), flush=True)
    if args.check_only:
        for dimension in protocol["dimensions"]:
            spec = next(spec for spec in splits["dev"] if spec["dimension_slug"] == dimension)
            collect(work, "dev", spec, driver, protocol, budgets, reset_only=True)
        return
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for split in ("dev", "train"):
            for _ in pool.map(lambda spec: collect(work, split, spec, driver, protocol, budgets), splits[split]):
                pass


if __name__ == "__main__":
    main()
