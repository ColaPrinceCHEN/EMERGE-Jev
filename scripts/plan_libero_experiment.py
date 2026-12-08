#!/usr/bin/env python3
"""Print paired LIBERO evaluation arguments, or generate Stage 1 configs from collected data."""

import argparse
from collections import Counter, defaultdict
import json
from math import ceil
from pathlib import Path

from emerge_jev.io import read_json, write_json
from emerge_jev.jevlocal.data import assert_disjoint, read_rows


ROOT = Path(__file__).resolve().parents[1]


def evaluation_jobs(protocol, suites):
    evaluation = protocol["evaluation"]
    return [
        {
            "suite": suite, "seed": seed,
            "rollouts": protocol["suites"][suite]["tasks"] * evaluation["rollouts_per_task_per_seed"],
            "args": ["libero", "--suite", suite, "--task-ids", "all",
                     "--trials-per-task", str(evaluation["rollouts_per_task_per_seed"]),
                     "--start-trial", str(evaluation["start_trial"]), "--seed", str(seed),
                     "--num-steps-wait", str(evaluation["settle_steps"]),
                     "--max-steps", str(protocol["suites"][suite]["max_action_steps"])],
        }
        for seed in evaluation["seeds"] for suite in suites
    ]


def validate_decisions(protocol, suites, splits):
    required_tasks = {(suite, task_id) for suite in suites
                      for task_id in range(protocol["suites"][suite]["tasks"])}
    sources = protocol["collection"]["label_sources"]
    budgets = {"train": protocol["collection"]["training_trajectories_per_task"],
               "dev": protocol["collection"]["validation_rollouts_per_task"]}
    initial_states = {}
    episode_states = {}
    report = {}
    assert_disjoint(splits["train"], splits["dev"])
    for name, rows in splits.items():
        counts, task_episodes = Counter(), defaultdict(set)
        for row in rows:
            state = row["state"]
            suite, task_id = state.get("suite"), state.get("task_id")
            initial = row.get("initial_state_id")
            if not isinstance(suite, str) or type(task_id) is not int or not isinstance(initial, str) or not initial:
                raise ValueError(f"{name}: {row['uid']} needs state.suite, integer state.task_id and initial_state_id")
            if row["node"] not in sources or row.get("label_source") != sources[row["node"]]:
                raise ValueError(f"{name}: unexpected label source or node in {row['uid']}")
            key = (suite, task_id, initial)
            if episode_states.setdefault(row["episode_id"], key) != key:
                raise ValueError(f"{name}: inconsistent task or initial state in episode {row['episode_id']}")
            if initial_states.setdefault(key, name) != name:
                raise ValueError(f"training and validation reuse an initial state: {key}")
            task_episodes[suite, task_id].add(row["episode_id"])
            counts[row["node"]] += 1
        tasks = set(task_episodes)
        if tasks != required_tasks:
            raise ValueError(f"{name}: task coverage mismatch ({len(tasks & required_tasks)}/{len(required_tasks)} required)")
        if counts.keys() != sources.keys():
            raise ValueError(f"{name}: expected labeled rows for all three Jev decisions")
        episodes_per_task = {f"{suite}:{task_id}": len(task_episodes[suite, task_id])
                             for suite, task_id in sorted(tasks)}
        unbalanced = {task: count for task, count in episodes_per_task.items() if count != budgets[name]}
        if unbalanced:
            examples = list(unbalanced.items())[:5]
            raise ValueError(f"{name}: expected {budgets[name]} trajectories per task, "
                             f"{len(unbalanced)} tasks differ (first five: {examples})")
        report[name] = {"episodes": sum(episodes_per_task.values()), "episodes_per_task": episodes_per_task,
                        "rows_by_node": dict(counts)}
    return report


def write_training_configs(protocol, profile, decisions, target):
    paths = {name: decisions / f"{name}.jsonl" for name in ("train", "dev")}
    missing = [str(path) for path in paths.values() if not path.is_file()]
    if missing:
        raise ValueError("formal decision data is missing: " + ", ".join(missing)
                         + ". Export the labeled collection before generating a training config.")
    splits = {name: read_rows(path) for name, path in paths.items()}
    report = validate_decisions(protocol, protocol["profiles"][profile], splits)
    budget = protocol["training"]
    one_pass = ceil(len(splits["train"]) / budget["global_batch_size"])
    template = read_json(ROOT / budget["stage1_template"])
    target.mkdir(parents=True, exist_ok=False)
    for seed in budget["seeds"]:
        name = f"stage1-{profile}-seed-{seed}"
        config = dict(template, train=str(paths["train"]), dev=str(paths["dev"]), out=str(target / name),
                      seed=seed, steps=one_pass * budget["initial_equivalent_passes"],
                      batch_size=budget["global_batch_size"], eval_every=one_pass,
                      save_every=one_pass, eval_limit=len(splits["dev"]), checkpoint_backbone=True)
        write_json(target / f"{name}.json", config)
    write_json(target / "data-summary.json", report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, default=ROOT / "configs/libero-experiment.json")
    parser.add_argument("--profile", choices=("libero130", "libero40", "libero90"), default="libero130")
    parser.add_argument("--seed", type=int, help="Plan a single paired training and evaluation seed")
    parser.add_argument("--decisions-dir", type=Path)
    parser.add_argument("--out", type=Path, help="New directory for generated training configs")
    args = parser.parse_args()
    if bool(args.decisions_dir) != bool(args.out):
        parser.error("provide both --decisions-dir and --out to generate training configs")
    protocol = read_json(args.protocol)
    if args.seed is not None:
        if any(args.seed not in protocol[stage]["seeds"] for stage in ("training", "evaluation")):
            parser.error("--seed must be configured for both training and evaluation")
        protocol["training"]["seeds"] = [args.seed]
        protocol["evaluation"]["seeds"] = [args.seed]
    suites = protocol["profiles"][args.profile]
    jobs = evaluation_jobs(protocol, suites)
    task_count = sum(protocol["suites"][suite]["tasks"] for suite in suites)
    plan = {"profile": args.profile, "tasks": task_count,
            "expert_candidates": task_count * protocol["collection"]["original_expert_candidates_per_task"],
            "training_target": task_count * protocol["collection"]["training_trajectories_per_task"],
            "validation_target": task_count * protocol["collection"]["validation_rollouts_per_task"],
            "training_seeds": protocol["training"]["seeds"], "evaluation_rollouts": sum(job["rollouts"] for job in jobs),
            "evaluation_jobs": jobs}
    if args.decisions_dir:
        try:
            plan["data_summary"] = write_training_configs(protocol, args.profile, args.decisions_dir.resolve(), args.out.resolve())
        except (OSError, ValueError) as error:
            parser.exit(2, f"{parser.prog}: {error}\n")
    print(json.dumps(plan, indent=2))


if __name__ == "__main__":
    main()
