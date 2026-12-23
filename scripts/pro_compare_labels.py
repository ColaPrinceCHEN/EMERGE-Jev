"""Compare two PRO teacher runs on identical train/dev traces, ignoring test files."""

import argparse
from collections import Counter
from pathlib import Path

from emerge_jev.io import file_hash, jsonl, write_json
from emerge_jev.jevlocal.data import read_rows
from pro_audit import audit


def compare(old, new, split):
    if split not in {"train", "dev"}:
        raise ValueError("Only train and dev are eligible")
    folders = [root / f"labels-{split}" for root in (old, new)]
    names = sorted(set.intersection(*({f.name for f in folder.glob("*.jsonl")} for folder in folders)))
    if not names:
        raise ValueError(f"No shared labels for {split}")
    teacher_ids, reports = set(), {}
    sides = [[], []]
    allowed = range(11, 16) if split == "train" else range(45, 47)
    for name in names:
        if not any(name.endswith(f":trial-{i:02d}:seed-7.jsonl") for i in allowed):
            raise ValueError(f"Unexpected {split} episode {name}")
        paths = [root / f"traces-{split}" / name for root in (old, new)]
        if file_hash(paths[0]) != file_hash(paths[1]):
            raise ValueError(f"Trace differs for {name}")
        inputs = {e["decision_id"]: e for e in jsonl(paths[0]) if e["event"] == "decision"}
        for root, folder, side in zip((old, new), folders, sides):
            annotations = {a["decision_id"]: a for a in jsonl(root / f"annotations-{split}" / name)}
            rows = read_rows(folder / name)
            for row in rows:
                event = inputs[row["uid"]]
                annotation = annotations[row["uid"]]
                if (row["state"] != event["input"]["state"] or row["candidates"] != event["input"]["candidates"]
                        or row["label"] != annotation["label"] or row["episode_id"] != event["episode_id"]
                        or row["episode_id"] + ".jsonl" != name):
                    raise ValueError(f"Inconsistent annotation for {row['uid']}")
                if row["node"] != "completion":
                    teacher_ids.add(annotation["teacher_digest"])
            side.extend(rows)
    if len(teacher_ids) != 1:
        raise ValueError("Comparison requires a single teacher digest")
    for key, side in zip(("old", "new"), sides):
        success = {r["episode_id"] for r in side if r["node"] == "completion" and r["label"] == "true"}
        reports[key] = dict(audit(side), eventual_success=audit(r for r in side if r["episode_id"] in success),
                            without_success=audit(r for r in side if r["episode_id"] not in success))
    a, b = [{r["uid"]: r for r in side} for side in sides]
    changes = Counter((a[k]["node"] + "/" + a[k]["label"] + "->" + b[k]["label"]) for k in a.keys() & b.keys())
    return dict(episodes=len(names), teacher_digest=teacher_ids.pop(), paired=changes,
                unmatched=len(a.keys() ^ b.keys()), **reports)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("old", "new", "out"):
        parser.add_argument(arg, type=Path)
    args = parser.parse_args()
    write_json(args.out, {s: compare(args.old, args.new, s) for s in ("train", "dev")})
