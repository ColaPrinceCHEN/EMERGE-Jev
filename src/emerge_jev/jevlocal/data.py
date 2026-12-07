import random
from collections import defaultdict
from pathlib import Path

from ..io import file_hash, jsonl, write_json, write_jsonl
from .schema import Decision, target_values


def read_rows(path):
    rows = list(jsonl(path))
    if not rows:
        raise ValueError("empty dataset")
    seen = set()
    for i, row in enumerate(rows, 1):
        try:
            for field in ("uid", "episode_id", "node"):
                if not isinstance(row[field], str) or not row[field].strip():
                    raise ValueError(f"missing {field}")
            if row["uid"] in seen:
                raise ValueError("duplicate uid")
            seen.add(row["uid"])
            target_values(row, Decision.from_dict(row))
        except (KeyError, TypeError, ValueError) as e:
            raise ValueError(f"{path}:{i}: {e}") from e
    return rows


def assert_disjoint(a, b):
    for key in ("uid", "episode_id"):
        if {r[key] for r in a} & {r[key] for r in b}:
            raise ValueError(f"dataset overlap by {key}")


def split_dataset(path, out, *, seed=42, dev_fraction=.15, test_fraction=.15):
    if not 0 < dev_fraction < 1 or not 0 < test_fraction < 1 or dev_fraction + test_fraction >= 1:
        raise ValueError("invalid split fractions")
    rows = read_rows(path)
    grouped = defaultdict(list)
    for row in rows:
        grouped[row["episode_id"]].append(row)
    episodes = sorted(grouped)
    if len(episodes) < 3:
        raise ValueError("at least three episodes are required")
    random.Random(seed).shuffle(episodes)
    nd = max(1, round(len(episodes) * dev_fraction))
    nt = max(1, round(len(episodes) * test_fraction))
    if nd + nt >= len(episodes):
        raise ValueError("fractions leave no training episode")
    groups = {"dev": episodes[:nd], "test": episodes[nd:nd+nt], "train": episodes[nd+nt:]}
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    manifest = {"seed": seed, "source_sha256": file_hash(path), "splits": {}}
    for name, ids in groups.items():
        target = out / f"{name}.jsonl"
        write_jsonl(target, [r for eid in ids for r in grouped[eid]])
        manifest["splits"][name] = {"episodes": ids, "sha256": file_hash(target)}
    write_json(out / "manifest.json", manifest)
    return manifest


def export_annotations(trace, out, annotations=None):
    events = list(jsonl(trace))
    decisions = {}
    for e in events:
        if e.get("event") == "decision":
            if e["decision_id"] in decisions:
                raise ValueError("duplicate decision ID in trace")
            decisions[e["decision_id"]] = e
    labels = list(jsonl(annotations)) if annotations else [e for e in events if e.get("event") == "annotation"]
    result, seen = [], set()
    for a in labels:
        key = a["decision_id"]
        if key in seen or key not in decisions or not a.get("source"):
            raise ValueError("duplicate, unknown or unsourced annotation")
        seen.add(key)
        d = decisions[key]
        row = {**d["input"], "uid": key, "episode_id": d["episode_id"],
               "node": d["node"], "label_source": a["source"]}
        if "initial_state_id" in d:
            row["initial_state_id"] = d["initial_state_id"]
        row.update({k: a[k] for k in ("label", "target") if k in a})
        target_values(row, Decision.from_dict(row))
        result.append(row)
    if not result:
        raise ValueError("no explicit annotations available")
    write_jsonl(out, result)
    return {"rows": len(result), "path": str(out)}

