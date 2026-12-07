"""Prepare fixed scenes and outcome-backed examples for the Jev repair experiment."""

import hashlib
import json
import random
import sqlite3
from collections import Counter, defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory

from emerge_jev.decision.harness import localization_outcome
from emerge_jev.io import jsonl, read_json, write_json, write_jsonl
from emerge_jev.jevlocal.data import assert_disjoint, read_rows
from emerge_jev.jevlocal.schema import Decision, target_values


ROOT = Path(__file__).resolve().parents[1]
TASKS = {"libero_spatial": (0, 6), "libero_object": (0,), "libero_goal": (0,)}


def freeze_json(path, data):
    if path.exists():
        if read_json(path) != data:
            raise ValueError(f"Inputs differ from the existing experiment: {path}. Use a fresh --out.")
    else:
        write_json(path, data)
    return path


def prepare_scenes(raw, formal, heldout_file, out, trials):
    import h5py
    from emerge_jev.benchmarks.collect_libero_stream import initial_id
    from emerge_jev.benchmarks.libero_series import load_runner

    driver = read_json(ROOT / "configs/libero-local.json")
    runner, _ = load_runner("libero", ROOT / "third_party/EMERGE-Policy")
    old_heldout = read_json(heldout_file)
    training, heldout, audits = {}, {}, {}
    with TemporaryDirectory() as tmp:
        runner._prepare_libero_config(Path(tmp), Path(driver["libero"]["libero_source_path"]))
        benchmark, _ = runner._load_benchmark_api()
        registry = benchmark.get_benchmark_dict()
        for suite_name, task_ids in TASKS.items():
            suite = registry[suite_name]()
            training[suite_name], heldout[suite_name], audits[suite_name] = {}, {}, {}
            for task in task_ids:
                key = str(task)
                pattern = f"libero:{suite_name}:{task}:expert:demo_*.jsonl"
                traces = sorted((formal / "traces-train").glob(pattern),
                                key=lambda p: int(p.stem.rsplit("_", 1)[1]))
                states, scene_ids = [], []
                holdout = old_heldout[suite_name][key][:1]
                official = {initial_id(state) for state in suite.get_task_init_states(task)}
                dev_ids = {next(iter(jsonl(p)))["initial_state_id"]
                           for p in (formal / "traces-dev").glob(pattern)}
                if len(traces) < trials or not holdout or initial_id(holdout[0]) not in dev_ids:
                    raise ValueError(f"Missing train or held-out starts for {suite_name}/{key}")
                with h5py.File(raw / suite.get_task_demonstration(task), "r") as demonstrations:
                    for trace in traces[:trials]:
                        demo = trace.stem.rsplit(":", 1)[-1]
                        state = demonstrations["data"][demo]["states"][0].tolist()
                        scene_id = initial_id(state)
                        if (scene_id != next(iter(jsonl(trace)))["initial_state_id"]
                                or scene_id in dev_ids or scene_id in official or scene_id in scene_ids):
                            raise ValueError(f"Initial-state provenance mismatch: {trace}")
                        states.append(state)
                        scene_ids.append(scene_id)
                training[suite_name][key], heldout[suite_name][key] = states, holdout
                audits[suite_name][key] = scene_ids
    freeze_json(out / "train-states.json", training)
    freeze_json(out / "heldout-states.json", heldout)
    freeze_json(out / "train-scene-ids.json", audits)


def rollout_rows(directory):
    rows = {}
    for path in sorted(directory.rglob("results.jsonl")):
        for row in jsonl(path):
            rows[row["episode_key"]] = row
    return list(rows.values())


def trace_events(row):
    path = Path(row["attempt_dir"]) / "workspace/artifacts/decisions/trace.jsonl"
    return list(jsonl(path)) if path.is_file() else []


def transition_samples(result, events, scene_id):
    if str(result["termination_reason"]).startswith("infrastructure_error:"):
        return None, []
    for i, event in enumerate(events):
        if event["event"] != "action" or event["action"]["id"] != "object_location":
            continue
        location = localization_outcome(event["result"])
        if location == "error" or event.get("failed"):
            return "error", []
        choices = {"found": ("false", "execute_policy"), "not_found": ("true", "observe")}
        labels = dict(zip(("recovery", "skill_selection"), choices[location]))
        decisions = {}
        confirmed = False
        for after in events[i + 1:]:
            if after["run_id"] != event["run_id"]:
                break
            if (after["event"] == "decision" and after["node"] in labels
                    and after["prediction"].get("source") == "collect_transitions"):
                decisions[after["node"]] = after
            if after["event"] == "action":
                observed = after["action"]["id"] == labels["skill_selection"] and not after["failed"]
                moved = result["action_steps"] > 0 and after["before"] != after["after"]
                if not observed or (location == "found" and not moved):
                    return location, []
                confirmed = True
                break
        if not confirmed or decisions.keys() != labels.keys():
            return location, []
        if location == "found" and not any(c["id"] == "object_location" and c["legal"]
                                           for c in decisions["skill_selection"]["input"]["candidates"]):
            return location, []
        rows = []
        for node, decision in decisions.items():
            if decision["prediction"]["choice"] != labels[node]:
                return location, []
            state = dict(decision["input"]["state"])
            history = state["recent_history"]
            if not history or history[-1].get("action") != "object_location":
                return location, []
            # Older collection runs called an empty localization response an error.
            # Recompute the last tool's outcome from the recorded response.
            state["recent_history"] = [*history[:-1], {**history[-1], "location_outcome": location}]
            row = {**decision["input"], "state": state, "node": node, "label": labels[node],
                   "episode_id": f"repair:{result['episode_key']}", "initial_state_id": scene_id,
                   "uid": decision["decision_id"], "label_source": f"repair_{location}"}
            target_values(row, Decision.from_dict(row))
            rows.append(row)
        return location, rows
    return None, []


def prepare_dataset(formal, out, collection):
    starts = read_json(out / "train-states.json")
    audit = read_json(out / "train-scene-ids.json")
    repairs, collected = [], Counter()
    for result in rollout_rows(collection):
        suite, task, trial = result["suite"], str(result["task_id"]), result["trial"]
        state = starts[suite][task][trial]
        checksum = hashlib.sha256(json.dumps(state, separators=(",", ":"), allow_nan=False).encode()).hexdigest()
        if result["initial_state_sha256"] != checksum:
            raise ValueError(f"Collection does not match the verified training scene: {result['episode_key']}")
        outcome, rows = transition_samples(result, trace_events(result), audit[suite][task][trial])
        collected[f"usable_{outcome}" if rows else f"excluded_{outcome}"] += 1
        repairs.extend(rows)
    write_json(out / "collection-coverage.json", dict(collected), overwrite=True)
    if min(collected["usable_found"], collected["usable_not_found"]) < 2:
        raise ValueError(f"Need at least two independent recorded episodes of each localization outcome: {dict(collected)}")

    rng = random.Random(7)
    source = (formal / "train.sqlite").resolve()
    groups = defaultdict(list)
    with sqlite3.connect(source.as_uri() + "?mode=ro", uri=True, timeout=5) as db:
        if db.execute("SELECT sealed FROM stream").fetchone() != (1,):
            raise ValueError("The source decision stream must be sealed")
        for payload, in db.execute("SELECT payload FROM rows ORDER BY ordinal"):
            row = json.loads(payload)
            groups[row["node"], row["label"]].append(row)
    train = []
    for key, group in sorted(groups.items()):
        selected = rng.sample(group, min(len(group), 128))
        train.extend({**row, "sample_weight": .8 / len(groups) / len(selected)} for row in selected)
    train.extend({**row, "sample_weight": .2 / (4 * collected["usable_" + row["label_source"].removeprefix("repair_")])}
                 for row in repairs)
    groups.clear()
    for row in read_rows(formal / "dev.jsonl"):
        groups[row["node"], row["label"]].append(row)
    dev = [row for _, group in sorted(groups.items()) for row in rng.sample(group, min(len(group), 12))]
    assert_disjoint(train, dev)
    train_states = {row["initial_state_id"] for row in train}
    if any(row["initial_state_id"] in train_states for row in dev):
        raise ValueError("Repair training and validation share an initial state")
    for name, rows in (("train.jsonl", train), ("dev.jsonl", dev)):
        p = out / name
        if not p.exists():
            write_jsonl(p, rows)
        elif read_rows(p) != rows:
            raise ValueError(f"Experiment already uses a different {name}")
    return {"train": len(train), "dev": len(dev), "transitions": dict(collected)}
