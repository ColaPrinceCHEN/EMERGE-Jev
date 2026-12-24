"""A durable, append-only queue of labeled rows shared by training workers."""

import argparse
from contextlib import closing
import json
from math import ceil
from pathlib import Path
import random
import sqlite3
import time
from uuid import uuid4

from ..io import file_hash, read_json
from .data import read_rows


class DecisionStream:
    def __init__(self, path):
        self.path = Path(path).resolve()
        with closing(self.connect()) as conn:
            self.identity, = conn.execute("SELECT identity FROM stream").fetchone()
        self.permutations = {}

    def connect(self):
        return sqlite3.connect(self.path.as_uri() + "?mode=rw", uri=True, timeout=15)

    def status(self):
        with closing(self.connect()) as conn:
            return conn.execute("SELECT COALESCE((SELECT MAX(ordinal) FROM rows), 0), sealed FROM stream").fetchone()

    @classmethod
    def create(cls, path):
        path = Path(path)
        with path.open("xb"), closing(sqlite3.connect(path)) as conn:
            conn.execute("PRAGMA journal_mode=WAL")
            with conn:
                conn.execute("CREATE TABLE stream (identity TEXT, sealed INTEGER NOT NULL)")
                conn.execute("CREATE TABLE rows (ordinal INTEGER PRIMARY KEY, uid TEXT UNIQUE NOT NULL, payload TEXT NOT NULL)")
                conn.execute("INSERT INTO stream VALUES (?, 0)", (uuid4().hex,))

    def publish(self, rows=(), *, seal=False):
        with closing(self.connect()) as conn, conn:
            conn.execute("BEGIN IMMEDIATE")
            if conn.execute("SELECT sealed FROM stream").fetchone()[0]:
                raise ValueError("this decision stream is sealed")
            for row in rows:
                payload = json.dumps(row, sort_keys=True, allow_nan=False)
                prior = conn.execute("SELECT payload FROM rows WHERE uid=?", (row["uid"],)).fetchone()
                if prior is None:
                    conn.execute("INSERT INTO rows (uid, payload) VALUES (?, ?)", (row["uid"], payload))
                elif prior[0] != payload:
                    raise ValueError(f"already published decision differs: {row['uid']}")
            if seal:
                if conn.execute("SELECT MAX(ordinal) FROM rows").fetchone()[0] is None:
                    raise ValueError("cannot seal an empty decision stream")
                conn.execute("UPDATE stream SET sealed=1")

    def batch(self, step, size, passes, seed, timeout):
        stop = time.monotonic() + timeout
        with closing(self.connect()) as conn:
            while True:
                count, sealed = conn.execute(
                    "SELECT COALESCE((SELECT MAX(ordinal) FROM rows), 0), sealed FROM stream"
                ).fetchone()
                if sealed or count >= step * size:
                    break
                if time.monotonic() >= stop:
                    raise TimeoutError(f"decision stream has {count} rows and step {step} is waiting for more")
                time.sleep(1)

            if not sealed:
                offset = (step - 1) * size + 1
                ids = range(offset, offset + size)
            else:
                per_pass = ceil(count / size)
                pass_id, block = divmod(step - 1, per_pass)
                if pass_id >= passes:
                    return None
                if pass_id not in self.permutations:
                    order = list(range(1, count + 1))
                    if pass_id:
                        random.Random(seed + pass_id).shuffle(order)
                    self.permutations = {pass_id: order}
                order = self.permutations[pass_id]
                ids = [order[i % count] for i in range(block * size, (block + 1) * size)]
            return [json.loads(conn.execute("SELECT payload FROM rows WHERE ordinal=?", (i,)).fetchone()[0]) for i in ids]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("database", type=Path)
    parser.add_argument("--init", action="store_true")
    parser.add_argument("--append", type=Path, nargs="+", default=[])
    parser.add_argument("--seal", action="store_true")
    args = parser.parse_args()
    if args.init:
        DecisionStream.create(args.database)
    if args.append or args.seal:
        rows = [row for path in args.append for row in read_rows(path)]
        DecisionStream(args.database).publish(rows, seal=args.seal)


class PlannedSplits:
    """Guard an online stream before held-out observations or labels exist."""

    def __init__(self, manifest):
        self.identity = file_hash(manifest)
        spec = read_json(manifest)
        splits = spec["splits"]
        self.episodes = {}
        states = set()
        ids = set()
        # RoboTwin tests use simulator scenes and have no demonstration IDs.
        names = ("train", "dev", "test")
        if spec.get("format") == "robotwin2.demos.v1":
            names = ("train", "dev")
            if set(splits) != set(names) or any(
                not e["key"].startswith("robotwin2:") or e["suite"] != "aloha-agilex"
                for rows in splits.values() for e in rows
            ):
                raise ValueError("Invalid RoboTwin demonstrations")
        for split in names:
            specs = splits[split]
            entries = {s["key"]: (s["suite"], s["task_id"], s["initial_state_id"]) for s in specs}
            if (not entries or len(entries) != len(specs) or ids.intersection(entries)
                    or states.intersection(entries.values())):
                raise ValueError(f"Invalid or overlapping {split} split in {manifest}")
            self.episodes[split] = entries
            ids.update(entries)
            states.update(entries.values())

    def check(self, split, rows):
        allowed = self.episodes[split]
        for row in rows:
            state = row["state"]
            key = row["episode_id"]
            if (allowed.get(key) != (state["suite"], state["task_id"], row["initial_state_id"])
                    or not row["uid"].startswith(key + ":")):
                raise ValueError(f"Decision outside planned {split} split: {row['uid']}")

    def validation(self, path, limit):
        path = Path(path)
        for phase, candidate in (("full", path), ("preview", path.with_name("dev-preview.jsonl"))):
            marker = candidate.with_suffix(".ready.json")
            if not marker.exists():
                continue
            info = read_json(marker)
            if info["manifest"] != self.identity or info["sha256"] != file_hash(candidate):
                raise ValueError(f"Validation data changed in {candidate}")
            rows = read_rows(candidate)
            self.check("dev", rows)
            if phase == "full" and {r["episode_id"] for r in rows} != self.episodes["dev"].keys():
                raise ValueError("Incomplete validation data")
            return phase, rows[:limit]
        return "pending", []


if __name__ == "__main__":
    main()
