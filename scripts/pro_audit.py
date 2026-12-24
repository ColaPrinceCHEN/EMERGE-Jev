"""Audit actual decisions without using evaluation outcomes as training labels."""
from collections import Counter, defaultdict
import argparse
import json
from pathlib import Path
import sqlite3

from emerge_jev.decision.pro import pro_state
from emerge_jev.io import digest, jsonl
from emerge_jev.jevlocal.schema import Decision, target_values


def audit(rows):
    phases = defaultdict(Counter)
    tasks = defaultdict(Counter)
    pairs = defaultdict(dict)
    seen, ids = set(), set()
    counts = Counter()
    for row in rows:
        node, label, state = row["node"], row["label"], row["state"]
        key = row["uid"].rsplit(":", 1)[0]
        try:
            target_values(row, Decision.from_dict(row))
        except (ValueError, TypeError, KeyError):
            counts["invalid"] += 1
        history = state["recent_history"]
        last = history[-1] if history else {}
        phase = (last.get("location_outcome") or last.get("verification_outcome") or
                 ("failed" if last.get("failed") else "after_action" if history else "initial"))
        name = f"{node}/{label}"
        phases[phase][name] += 1
        phases["all"][name] += 1
        if not history:
            tasks[f"{state['suite']}:{state['task_id']}"][name] += 1
        fingerprint = digest([node, state, row.get("candidates"), label])
        counts["repeated_inputs_with_same_label"] += int(fingerprint in seen)
        counts["duplicate_uid"] += int(row["uid"] in ids)
        seen.add(fingerprint)
        ids.add(row["uid"])
        pairs[key][node] = label
    for group in pairs.values():
        if group.get("completion") == "false":
            counts["incomplete_pairs"] += int(not {"recovery", "skill_selection"} <= group.keys())
        counts["conflicts"] += int(group.get("recovery") == "true" and group.get("skill_selection") == "execute_policy")
    return {"counts": counts, "phases": dict(phases), "initial_by_task": dict(tasks)}


def aligned(rows):
    groups = defaultdict(dict)
    for row in rows:
        groups[row["uid"].rsplit(":", 1)[0]][row["node"]] = row
    result = []
    for group in groups.values():
        recovery, skill = group.get("recovery"), group.get("skill_selection")
        if not recovery or not skill or (recovery["label"] == "true" and skill["label"] == "execute_policy"):
            group = {k: v for k, v in group.items() if k == "completion"}
        elif recovery["label"] == "true":
            skill["candidates"] = [dict(c, legal=False) if c["id"] == "execute_policy" else c
                                   for c in skill["candidates"]]
        for row in group.values():
            row["state"] = pro_state(row["state"])
            target_values(row, Decision.from_dict(row))
            result.append(row)
    return result


def balance_train(rows):
    """Thin long unsuccessful policy rollouts as intact decision groups, in trace order."""
    episodes = defaultdict(dict)
    protected = set()
    completed = set()
    for row in rows:
        episode = row["episode_id"]
        key = row["uid"].rsplit(":", 1)[0]
        if row["node"] == "completion":
            episodes[episode][key] = None
            if row["label"] == "true":
                completed.add(episode)
        elif row["node"] == "recovery" and row["label"] == "true":
            protected.add(key)
    # About six policy decisions per PLUS trajectory. Keep endpoints and all
    # non-motion tool transitions (which do not have a completion decision).
    drop = set()
    for episode, groups in episodes.items():
        if episode in completed or len(groups) <= 6:
            continue
        keys = list(groups)
        keep = {keys[round(i * (len(keys) - 1) / 5)] for i in range(6)}
        drop.update(groups.keys() - keep - protected)
    return [row for row in rows if row["uid"].rsplit(":", 1)[0] not in drop]


def same_reset(left, right):
    # Different simulator camera setups produce tiny numerical differences at reset.
    if isinstance(left, dict) and isinstance(right, dict):
        return left.keys() == right.keys() and all(same_reset(left[k], right[k]) for k in left if k != "state_version")
    if isinstance(left, list) and isinstance(right, list):
        return len(left) == len(right) and all(same_reset(a, b) for a, b in zip(left, right))
    if isinstance(left, float) and isinstance(right, float):
        return abs(left - right) <= 1e-4
    return left == right


def transition_events(spec, trace, events, tool):
    """Reuse camera images only before any motion, at the same reset and robot pose."""
    opening = next(e for e in jsonl(trace) if e.get("node") == "recovery")
    initial = pro_state(opening["input"]["state"])
    if opening["initial_state_id"] != spec["initial_state_id"] or opening["episode_id"] != spec["key"]:
        raise ValueError("Transition source differs from training manifest")
    groups = defaultdict(dict)
    for e in events:
        if e["episode_id"] != spec["key"]:
            raise ValueError("Foreign episode in tool capture")
        if e["event"] == "action" and e["action"]["tool"] == "execute_robot_action":
            break
        if e["event"] != "decision" or e["node"] not in ("recovery", "skill_selection"):
            continue
        state = e["input"]["state"]
        history = state["recent_history"]
        sequence = tuple(item.get("action") for item in history)
        if (not sequence or sequence[0] != tool or len(set(sequence)) != len(sequence)
                or not set(sequence) <= {"object_location", "task_verification"}
                or any(item.get("failed") for item in history)):
            continue
        if not same_reset(pro_state({**state, "recent_history": []}), initial):
            raise ValueError("Tool changed reset state, cannot reuse initial camera evidence")
        node = e["node"]
        group = groups[sequence]
        if node in group or any(r["input"]["state"] != state for r in group.values()):
            raise ValueError("Inconsistent tool transition")
        group[node] = dict(event="decision", node=node, input=e["input"], episode_id=spec["key"],
                           initial_state_id=spec["initial_state_id"], teacher_images=opening["teacher_images"],
                           decision_id=f"{spec['key']}:after-{'-'.join(sequence)}:{node}")
    return [group[node] for group in groups.values() if len(group) == 2
            for node in ("recovery", "skill_selection")]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path)
    work = parser.parse_args().work.resolve()
    with sqlite3.connect((work / "train.sqlite").as_uri() + "?mode=ro", uri=True) as db:
        train = audit(json.loads(r[0]) for r in db.execute("SELECT payload FROM rows"))
    print(json.dumps({"train": train, "dev": audit(jsonl(work / "dev.jsonl"))}, indent=2))
