#!/usr/bin/env python3
"""Freeze closed-loop starting states from the held-out LIBERO-40 demos."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import h5py
import numpy as np

from emerge_jev.benchmarks.collect_libero_stream import initial_id
from emerge_jev.benchmarks.libero_series import load_runner
from emerge_jev.io import read_json, write_json


ROOT = Path(__file__).resolve().parents[1]


def trace_scene(path):
    with path.open(encoding="utf-8") as file:
        return json.loads(next(file))["initial_state_id"]


def states_for_task(raw, traces, suite, suite_name, task_id, trials):
    prefix = f"libero:{suite_name}:{task_id}:"
    forbidden = {initial_id(state) for state in suite.get_task_init_states(task_id)}
    forbidden.update(trace_scene(p) for p in (traces / "traces-train").glob(f"{prefix}*.jsonl"))
    held_out = sorted(
        (traces / "traces-dev").glob(f"{prefix}expert:demo_*.jsonl"),
        key=lambda path: int(path.stem.rsplit("_", 1)[-1]),
    )
    if len(held_out) < trials:
        raise ValueError(f"{suite_name} task {task_id} has too few held-out traces")

    states = []
    with h5py.File(raw / suite.get_task_demonstration(task_id), "r") as file:
        for path in held_out[:trials]:
            demo = path.stem.rsplit(":", 1)[-1]
            state = np.asarray(file["data"][demo]["states"][0], dtype=float)
            scene = initial_id(state)
            if scene in forbidden or scene != trace_scene(path):
                raise ValueError(f"{path}: held-out state overlaps another split or differs from the trace")
            states.append(state.tolist())
            forbidden.add(scene)
    return states


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, required=True)
    parser.add_argument("--traces", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--trials-per-task", type=int, default=1)
    args = parser.parse_args()
    if args.trials_per_task < 1:
        parser.error("trials-per-task must be positive")

    protocol = read_json(ROOT / "configs/libero-experiment.json")
    driver = read_json(ROOT / "configs/libero-local.json")
    base, _ = load_runner("libero", ROOT / "third_party/EMERGE-Policy")
    with TemporaryDirectory() as config:
        base._prepare_libero_config(Path(config), Path(driver["libero"]["libero_source_path"]))
        benchmark, _ = base._load_benchmark_api()
        registry = benchmark.get_benchmark_dict()
        manifest = {}
        for suite_name in protocol["profiles"]["libero40"]:
            suite = registry[suite_name]()
            manifest[suite_name] = {
                str(task_id): states_for_task(args.raw, args.traces, suite, suite_name, task_id,
                                             args.trials_per_task)
                for task_id in range(suite.n_tasks)
            }
    if args.out.exists():
        if read_json(args.out) != manifest:
            raise ValueError("existing held-out state manifest differs")
    else:
        write_json(args.out, manifest)
    print(f"Verified {sum(len(tasks) for tasks in manifest.values()) * args.trials_per_task} held-out rollout states.")


if __name__ == "__main__":
    main()
