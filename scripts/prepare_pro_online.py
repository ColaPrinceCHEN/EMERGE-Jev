"""Incrementally label completed PRO traces and publish a bounded, append-only training stream."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from pathlib import Path
import random
from time import sleep

from transformers import AutoConfig, AutoTokenizer

from emerge_jev.io import file_hash, read_json, write_json, write_jsonl
from emerge_jev.jevlocal.data import read_rows
from emerge_jev.jevlocal.network import NetworkConfig, encode_decision
from emerge_jev.jevlocal.schema import Decision
from emerge_jev.jevlocal.stream import DecisionStream, PlannedSplits
from prepare_libero40_online import distributed_dev_order, label_episode
from prepare_libero_perturbed import stage1_template, teacher_digest, validation_panel
from pro_audit import aligned, audit, balance_train


def bind(path, value):
    if path.is_file():
        if read_json(path) != value:
            raise ValueError(f"Online inputs changed in {path}")
    else:
        write_json(path, value)


def publish_dev(path, plan, rows, seed):
    panel = validation_panel(distributed_dev_order(rows), seed)
    plan.check("dev", panel)
    if path.exists():
        if read_rows(path) != panel:
            raise ValueError(f"Validation cache differs from {path}")
    else:
        write_jsonl(path, panel)
    bind(path.with_suffix(".ready.json"), {"manifest": plan.identity, "sha256": file_hash(path)})


def training_order(work, plan):
    """Keep restart order stable even as new files arrive."""
    path = work / "online-order.json"
    if not path.exists():
        def cached(split):
            return [key for key in plan.episodes[split] if (work / f"traces-{split}" / f"{key}.jsonl").is_file()]
        prior = cached("train")
        seen = set(prior)
        write_json(path, {"manifest": plan.identity, "train": prior + [k for k in plan.episodes["train"] if k not in seen],
                          "preview": cached("dev")[:8]})
    order = read_json(path)
    if (order["manifest"] != plan.identity or Counter(order["train"]) != Counter(plan.episodes["train"].keys())
            or not set(order["preview"]) <= plan.episodes["dev"].keys()):
        raise ValueError(f"Invalid online order in {path}")
    return order


def prepare(work, checkpoint, url, model, workers):
    manifest = work / "collection-plan.json"
    plan = PlannedSplits(manifest)
    protocol = read_json(work / "protocol.json")
    recipe = read_json(work / "recipe.json")
    if (read_json(manifest)["protocol"] != protocol or recipe["recipe"] != "pro-v3"
            or recipe["pilot_subset"] or not recipe["collect_tools"]):
        raise ValueError("Online labeling requires the full PRO V3 plan")
    order = training_order(work, plan)
    teacher = teacher_digest(url, model)
    provenance = dict(profile="libero-pro", recipe="pro-v3", online=True, collection_sha256=plan.identity,
                      order_sha256=file_hash(work / "online-order.json"), initial_checkpoint=str(checkpoint),
                      checkpoint_sha256=file_hash(checkpoint / "jevlocal.json"), teacher_model=model,
                      teacher_digest=teacher)
    bind(work / "dataset-binding.json", provenance)
    database = work / "train.sqlite"
    if not database.exists():
        DecisionStream.create(database)
    stream = DecisionStream(database)
    sealed = stream.status()[1]
    meta = read_json(checkpoint / "jevlocal.json")
    network = {**meta["network"], "model_path": str(checkpoint), "checkpoint": str(checkpoint)}
    net = NetworkConfig(**network)
    tokenizer = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True)
    positions = AutoConfig.from_pretrained(checkpoint, local_files_only=True).max_position_embeddings
    config = work / f"stage1-libero-pro-seed-{protocol['seed']}.json"
    template = stage1_template(work, network, protocol, recipe, True, 120)
    template.update(stream_manifest=str(manifest), stream_wait_seconds=43200)
    bind(config, template)
    base = dict(**provenance, config=str(config), config_sha256=file_hash(config), stream_id=stream.identity)
    seed = protocol["seed"]
    rng = random.Random(seed)
    raw, train, before, preview, reports = [], [], [], [], {}
    status = work / "prepare-status.json"

    def verify_teacher():
        if teacher_digest(url, model) != teacher:
            raise ValueError("The labeling teacher changed during preparation")

    def annotate(request):
        split, key, suffix = request
        rows = label_episode(work, (split, key + suffix + ".jsonl"), url, teacher, model=model, api="pro_v2")
        plan.check(split, rows)
        if any(r["episode_id"] != key for r in rows):
            raise ValueError(f"Wrong episode in the cached labels for {key}")
        return split, rows

    def append(rows):
        raw.extend(rows)
        valid = aligned(deepcopy(rows))
        for row in valid:
            encode_decision(Decision.from_dict(row), tokenizer, net, positions)
        before.extend(valid)
        block = balance_train(valid)
        rng.shuffle(block)
        if not sealed:
            stream.publish(block)
        train.extend(block)

    def report(split, i):
        info = dict(phase=split, labeled_episodes=i, total_episodes=len(plan.episodes[split]),
                    training_decisions=len(train))
        write_json(status, info, overwrite=True)
        print(f"Labeling {split}: {i}/{info['total_episodes']} episodes, {len(train)} training decisions", flush=True)

    def audit_split(split, original, retained):
        result = {"raw": audit(original), "retained": audit(retained)}
        if split == "train":
            result["before_sampling"] = audit(before)
        reports[split] = result
        write_json(work / "audit.json", reports, overwrite=True)
        initial = result["retained"]["phases"].get("initial", {})
        if (not initial.get("skill_selection/execute_policy")
                or initial.get("recovery/true", 0) >= initial.get("recovery/false", 0)
                or result["retained"]["counts"]["duplicate_uid"]):
            raise ValueError(f"Inspect {split} labels in audit.json")
        return dict(episodes=len(plan.episodes[split]), decisions=len(retained),
                    rows_by_node=dict(Counter(r["node"] for r in retained)))

    # The first four episodes can start training. Interleave only previously collected
    # held-out traces so they never block waiting for a future validation rollout.
    requests = []
    for index, key in enumerate(order["train"], 1):
        requests.append(("train", key, ""))
        if 4 <= index < 4 + len(order["preview"]):
            requests.append(("dev", order["preview"][index-4], ""))
    with ThreadPoolExecutor(max_workers=workers) as pool:
        count = 0
        ready = False
        for split, rows in pool.map(annotate, requests):
            if split == "dev":
                preview.extend(aligned(rows))
                if len({r["episode_id"] for r in preview}) == len(order["preview"]):
                    publish_dev(work / "dev-preview.jsonl", plan, preview, seed)
                continue
            count += 1
            append(rows)
            report("train", count)
            if not ready and count >= 4 and len(train) >= template["batch_size"]:
                initial = audit(train)["phases"].get("initial", {})
                if (initial.get("skill_selection/execute_policy")
                        and initial.get("recovery/false", 0) > initial.get("recovery/true", 0)):
                    verify_teacher()
                    bind(work / "ready.json", dict(**base, initial_training_decisions=len(train)))
                    ready = True
        if not ready:
            write_json(work / "audit.json", {"train": {"retained": audit(train)}}, overwrite=True)
            raise ValueError("No healthy opening labels for online training")
        # Capture runs between trainer segments, when perception can use the second GPU.
        while not (work / "tools-complete.json").is_file():
            sleep(2)
        tools = read_json(work / "tools-complete.json")
        if tools["manifest"] != plan.identity:
            raise ValueError("Tool capture used a different manifest")
        extra = [("train", key, suffix) for key in order["train"]
                 for suffix in (".object_location", ".task_verification")
                 if (work / "traces-train" / (key + suffix + ".jsonl")).is_file()]
        if len(extra) != tools["files"]:
            raise ValueError("Missing tool traces")
        for _, rows in pool.map(annotate, extra):
            append(rows)
        coverage = {"train": audit_split("train", raw, train)}
        verify_teacher()
        if stream.status()[0] != len(train):
            raise ValueError("Training stream length changed")
        if not sealed:
            stream.publish(seal=True)
        dev = []
        for i, (_, rows) in enumerate(pool.map(annotate, (("dev", k, "") for k in plan.episodes["dev"])), 1):
            dev.extend(rows)
            report("dev", i)
            if i == 8 and not order["preview"]:
                publish_dev(work / "dev-preview.jsonl", plan, aligned(deepcopy(dev)), seed)
        retained = aligned(deepcopy(dev))
        for row in retained:
            encode_decision(Decision.from_dict(row), tokenizer, net, positions)
        coverage["dev"] = audit_split("dev", dev, retained)
        verify_teacher()
        publish_dev(work / "dev.jsonl", plan, retained, seed)
    bind(work / "dataset-complete.json", dict(**base, coverage=coverage, dev_sha256=file_hash(work / "dev.jsonl")))
    write_json(status, dict(phase="complete", coverage=coverage), overwrite=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("work", type=Path)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("url")
    parser.add_argument("model")
    parser.add_argument("workers", type=int)
    args = parser.parse_args()
    prepare(args.work, args.checkpoint, args.url, args.model, args.workers)
