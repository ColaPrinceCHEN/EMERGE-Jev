#!/usr/bin/env python3
"""Label the formal LIBERO-40 traces, publish immutable dev, and feed the training stream."""

import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic, sleep

from transformers import AutoConfig, AutoTokenizer

from emerge_jev.benchmarks.label_libero_trace import label_trace, request_json
from emerge_jev.io import digest, file_hash, publish, read_json, write_json, write_jsonl
from emerge_jev.jevlocal.data import export_annotations, read_rows
from emerge_jev.jevlocal.network import NetworkConfig, encode_decision
from emerge_jev.jevlocal.schema import Decision
from emerge_jev.jevlocal.stream import DecisionStream
from plan_libero_experiment import validate_decisions


ROOT = Path(__file__).resolve().parents[1]
MODEL = "libero-teacher:8b"


def episode_ids(tasks, split, start, stop, source="expert"):
    for ordinal in range(start, stop):
        suffix = f"demo_{ordinal}" if source == "expert" else f"{ordinal:02d}"
        for suite, task in tasks:
            yield split, f"libero:{suite}:{task}:{source}:{suffix}.jsonl"


def label_episode(root, request, address, teacher_digest):
    split, filename = request
    target = root / f"labels-{split}" / filename
    if target.is_file():
        return read_rows(target)
    trace = root / f"traces-{split}" / filename
    deadline = monotonic() + 1800
    while not trace.is_file():
        if monotonic() > deadline:
            raise FileNotFoundError(f"replay has not produced {trace}")
        sleep(2)
    with TemporaryDirectory(dir=root) as tmp:
        annotations, rows_file = Path(tmp) / "annotations.jsonl", Path(tmp) / "rows.jsonl"
        for attempt in range(3):
            try:
                label_trace(trace, annotations, address, MODEL, 300, joint=True, api="openai",
                            teacher_digest=teacher_digest)
                break
            except (OSError, ValueError, KeyError) as error:
                if attempt == 2:
                    raise RuntimeError(f"teacher could not annotate {filename}") from error
                sleep(5 * (attempt + 1))
        export_annotations(trace, rows_file, annotations)
        rows = read_rows(rows_file)
        publish(root / f"annotations-{split}" / filename, annotations.read_text(encoding="utf-8"), overwrite=True)
        write_jsonl(target, rows)
    return rows


def distributed_dev_order(rows):
    buckets = defaultdict(list)
    for row in rows:
        state = row["state"]
        buckets[state["suite"], state["task_id"], row["node"]].append(row)
    ordered = [sorted(bucket, key=lambda row: digest(row["uid"])) for _, bucket in sorted(buckets.items())]
    return [bucket[i] for i in range(max(map(len, ordered))) for bucket in ordered if i < len(bucket)]


def prepare(root, address, workers):
    protocol = read_json(ROOT / "configs/libero-experiment.json")
    suites = protocol["profiles"]["libero40"]
    tasks = [(suite, task) for suite in suites for task in range(protocol["suites"][suite]["tasks"])]
    template = read_json(ROOT / protocol["training"]["stage1_template"])
    network = NetworkConfig(**template["network"])
    tokenizer = AutoTokenizer.from_pretrained(network.model_path, local_files_only=True)
    model_config = AutoConfig.from_pretrained(network.model_path, local_files_only=True)
    teacher_digest = file_hash(root / "teacher-weights.txt")
    raw_manifest = Path(os.environ.get("EMERGE_DATA_ROOT", ROOT / "data")) / "libero40-raw/raw-manifest.json"
    binding = {"profile": "libero40", "seed": 7, "teacher_digest": teacher_digest,
               "raw_manifest_sha256": file_hash(raw_manifest),
               "recipe": "40_expert_10_interrupted_train_10_heldout_expert_dev_v1"}
    binding_path = root / "dataset-binding.json"
    if binding_path.exists():
        if read_json(binding_path) != binding:
            raise ValueError("existing label cache is bound to a different dataset recipe")
    else:
        write_json(binding_path, binding)
    deadline = monotonic() + 300
    while True:
        try:
            models = request_json(f"{address}/v1/models", 15)["data"]
            break
        except (OSError, KeyError) as error:
            if monotonic() >= deadline:
                raise RuntimeError("the local teacher did not become ready") from error
            sleep(5)
    if not any(item["id"] == MODEL for item in models):
        raise ValueError("the local teacher did not expose the expected model")

    def check_token_lengths(rows):
        for row in rows:
            encode_decision(Decision.from_dict(row), tokenizer, network, model_config.max_position_embeddings)

    status_file = root / "prepare-status.json"
    db = root / "train.sqlite"
    if not db.exists():
        DecisionStream.create(db)
    stream = DecisionStream(db)
    dev_path, config_path, ready = root / "dev.jsonl", root / "stage1-libero40-seed-7.json", root / "ready.json"
    full_report = root / "dataset-complete.json"
    if full_report.exists() and stream.status()[1]:
        print("Formal dataset is already complete.", flush=True)
        return

    def report(phase, count, total):
        write_json(status_file, {"phase": phase, "completed_episodes": count, "expected_episodes": total}, overwrite=True)
        print(f"{phase}: {count}/{total} episodes", flush=True)

    def annotate(request):
        return label_episode(root, request, address, teacher_digest)

    with ThreadPoolExecutor(max_workers=workers) as pool:
        dev = []
        report("validation_labels", 0, 400)
        for count, rows in enumerate(pool.map(annotate, episode_ids(tasks, "dev", 40, 50)), 1):
            check_token_lengths(rows)
            dev.extend(rows)
            if count % 10 == 0:
                report("validation_labels", count, 400)
        dev = distributed_dev_order(dev)
        if not dev_path.exists():
            write_jsonl(dev_path, dev)
        elif read_rows(dev_path) != dev:
            raise ValueError("frozen validation data differs from the cached labels")

        warm = []
        report("initial_training_labels", 0, 40)
        for count, rows in enumerate(pool.map(annotate, episode_ids(tasks, "train", 0, 1)), 1):
            check_token_lengths(rows)
            warm.extend(rows)
            if count % 10 == 0:
                report("initial_training_labels", count, 40)
        warm_protocol = deepcopy(protocol)
        warm_protocol["collection"]["training_trajectories_per_task"] = 1
        summary = validate_decisions(warm_protocol, suites, {"train": warm, "dev": dev})
        opened = not stream.status()[1]
        if opened:
            stream.publish(warm)
        config = dict(template, train=str(db), dev=str(dev_path), out=str(root / "training"), seed=7,
                      checkpoint_backbone=True, stream_passes=protocol["training"]["initial_equivalent_passes"],
                      stream_wait_seconds=3600, eval_every=1500, eval_limit=min(120, len(dev)), save_every=1000,
                      keep_stream_checkpoints=1)
        if not config_path.exists():
            write_json(config_path, config)
        elif read_json(config_path) != config:
            raise ValueError("existing formal training configuration differs")
        ready_report = {**binding, "config": str(config_path), "config_sha256": file_hash(config_path),
                        "dev_sha256": file_hash(dev_path), "stream_id": stream.identity, "initial_coverage": summary}
        if not ready.exists():
            write_json(ready, ready_report)
        elif read_json(ready) != ready_report:
            raise ValueError("existing launch manifest differs from the checked inputs")

        remaining = []
        for split_bounds, source in (((0, 10), "interrupted"), ((1, 40), "expert")):
            remaining.extend(episode_ids(tasks, "train", *split_bounds, source=source))
        full_train = list(warm)
        dev_states = {(row["state"]["suite"], row["state"]["task_id"], row["initial_state_id"]) for row in dev}
        report("training_labels", 40, 2000)
        for count, rows in enumerate(pool.map(annotate, remaining), 41):
            check_token_lengths(rows)
            if any((row["state"]["suite"], row["state"]["task_id"], row["initial_state_id"]) in dev_states
                   for row in rows):
                raise ValueError(f"validation initial state reused by {rows[0]['episode_id']}")
            if opened:
                stream.publish(rows)
            full_train.extend(rows)
            if count % 10 == 0:
                report("training_labels", count, 2000)
        summary = validate_decisions(protocol, suites, {"train": full_train, "dev": dev})
        if opened:
            stream.publish(seal=True)
    write_json(full_report, {**binding, "coverage": summary}, overwrite=True)
    report("complete", 2000, 2000)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--url", default="http://127.0.0.1:11488")
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    prepare(args.root.resolve(), args.url.rstrip("/"), args.workers)


if __name__ == "__main__":
    main()
