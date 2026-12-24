"""Publish Jev decisions collected on LIBERO-Pro or LIBERO-Plus."""

import random
from collections import Counter

from pro_audit import aligned, audit, balance_train
from concurrent.futures import ThreadPoolExecutor

from transformers import AutoConfig, AutoTokenizer

from emerge_jev.benchmarks.label_libero_trace import request_json
from emerge_jev.io import file_hash, read_json, write_json, write_jsonl
from emerge_jev.jevlocal.data import assert_disjoint, read_rows
from emerge_jev.jevlocal.network import NetworkConfig, encode_decision
from emerge_jev.jevlocal.schema import Decision
from emerge_jev.jevlocal.stream import DecisionStream
from prepare_libero40_online import distributed_dev_order, label_episode, ROOT


def teacher_digest(address, model):
    entries = request_json(f"{address}/api/tags", 15)["models"]
    for item in entries:
        if item["name"] == model:
            return item["digest"]
    raise ValueError(f"Run ollama pull {model} on the configured teacher server first.")


def validation_panel(rows, seed):
    """Interleave nodes, preserving all rows and covering scarce labels early."""
    rng = random.Random(seed)
    queues = []
    for node in ("recovery", "skill_selection", "completion"):
        items = [r for r in rows if r["node"] == node]
        rng.shuffle(items)
        first = {}
        for row in items:
            first.setdefault(row["label"], row)
        chosen = list(first.values())
        if node == "recovery":
            for row in items:
                if len(chosen) >= 32:
                    break
                if not row["state"]["recent_history"] and row not in chosen:
                    chosen.append(row)
        seen = {r["uid"] for r in chosen}
        queues.append(chosen + [r for r in items if r["uid"] not in seen])
    panel = [q[i] for i in range(max(map(len, queues))) for q in queues if i < len(q)]
    if len(panel) != len(rows):
        raise ValueError("Unexpected validation decision type")
    return panel


def stage1_template(work, network, protocol, recipe, pro_v2, dev_size):
    template = read_json(ROOT / "configs/train-stage1-a100.json")
    template["network"] = network
    template.update(train=str(work / "train.sqlite"), dev=str(work / "dev.jsonl"), out=str(work / "training"),
                    seed=protocol["seed"], stream_passes=protocol["training_passes"],
                    checkpoint_backbone=True, keep_stream_checkpoints=1, save_every=500,
                    eval_every=500, eval_limit=min(120, dev_size))
    if pro_v2:
        template.update(batch_size=2 if recipe.get("pilot_subset") else 4, learning_rate=2e-6, stage1_ce_weight=0.05, eval_every=100, save_every=500, stream_step_limit=None)
    if recipe.get("recipe") == "pro-v3":
        template["stage1_ce_weight"] = 0.0
    return template


def prepare(work, checkpoint, teacher_url, teacher_model, workers, protocol, benchmark, *, pro_v2=False):
    manifest = work / "collection-plan.json"
    inputs = read_json(manifest)
    if inputs["protocol"] != protocol:
        raise ValueError("The label configuration differs from the collected split")
    teacher = teacher_digest(teacher_url, teacher_model)
    provenance = {"profile": benchmark, "collection_sha256": file_hash(manifest),
                  "initial_checkpoint": str(checkpoint), "checkpoint_sha256": file_hash(checkpoint / "jevlocal.json"),
                  "teacher_model": teacher_model, "teacher_digest": teacher}
    recipe = read_json(work / "recipe.json") if pro_v2 and (work / "recipe.json").is_file() else {}
    if pro_v2:
        provenance["recipe"] = recipe.get("recipe", "pro-v2")
    binding = work / "dataset-binding.json"
    if binding.exists():
        if read_json(binding) != provenance:
            raise ValueError(f"The checkpoint, split or teacher changed in {binding}")
    else:
        write_json(binding, provenance)
    meta = read_json(checkpoint / "jevlocal.json")
    network = {**meta["network"], "model_path": str(checkpoint), "checkpoint": str(checkpoint)}
    network_config = NetworkConfig(**network)
    tokenizer = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True)
    max_positions = AutoConfig.from_pretrained(checkpoint, local_files_only=True).max_position_embeddings

    def rows_for(split, spec):
        filename = spec["key"] + ".jsonl"
        if not (work / f"traces-{split}" / filename).is_file():
            raise ValueError(f"A collected trace is missing: {filename}")
        rows = label_episode(work, (split, filename), teacher_url, teacher, model=teacher_model, api="pro_v2" if pro_v2 else "ollama")
        if split == "train" and recipe.get("collect_tools"):
            for tool in ("object_location", "task_verification"):
                extra = f"{spec['key']}.{tool}.jsonl"
                if (work / "traces-train" / extra).exists():
                    rows.extend(label_episode(work, (split, extra), teacher_url, teacher,
                                              model=teacher_model, api="pro_v2"))
        for row in rows:
            if (row["episode_id"], row["initial_state_id"], row["state"]["suite"], row["state"]["task_id"]) != (
                spec["key"], spec["initial_state_id"], spec["suite"], spec["task_id"]
            ):
                raise ValueError(f"Decision provenance differs from the plan: {row['uid']}")
        return rows

    splits, coverage, reports = {}, {}, {}
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for split in ("dev", "train"):
            specs = inputs["splits"][split]
            print(f"Labeling {split}: 0/{len(specs)} episodes", flush=True)
            rows = []
            for index, episode in enumerate(pool.map(lambda spec: rows_for(split, spec), specs), 1):
                for row in episode:
                    encode_decision(Decision.from_dict(row), tokenizer, network_config, max_positions)
                rows.extend(episode)
                if index % 10 == 0 or index == len(specs):
                    print(f"Labeling {split}: {index}/{len(specs)} episodes", flush=True)
            if {row["node"] for row in rows} != {"completion", "recovery", "skill_selection"}:
                raise ValueError(f"{split} does not contain all three decision types")
            if pro_v2:
                reports[split] = {"raw": audit(rows)}
                rows = aligned(rows)
                if split == "train" and recipe.get("recipe") == "pro-v3":
                    reports[split]["before_sampling"] = audit(rows)
                    rows = balance_train(rows)
                reports[split]["retained"] = audit(rows)
                write_json(work / "audit.json", reports, overwrite=True)
                initial = reports[split]["retained"]["phases"].get("initial", {})
                if not initial.get("skill_selection/execute_policy") or (
                        initial.get("recovery/true", 0) >= initial.get("recovery/false", 0)):
                    raise ValueError(f"Inspect {split} initial labels in audit.json before training")
            coverage[split] = {"episodes": len(specs), "decisions": len(rows),
                               "rows_by_node": dict(Counter(row["node"] for row in rows))}
            splits[split] = rows
    if teacher_digest(teacher_url, teacher_model) != teacher:
        raise ValueError("The labeling teacher changed during preparation")
    assert_disjoint(splits["train"], splits["dev"])
    dev, database = work / "dev.jsonl", work / "train.sqlite"
    dev_rows = distributed_dev_order(splits["dev"])
    if pro_v2:
        random.Random(protocol["seed"]).shuffle(splits["train"])
        dev_rows = validation_panel(dev_rows, protocol["seed"])
    if dev.exists():
        if read_rows(dev) != dev_rows:
            raise ValueError(f"The prepared dev decisions changed in {dev}")
    else:
        write_jsonl(dev, dev_rows)
    if not database.exists():
        DecisionStream.create(database)
    stream = DecisionStream(database)
    if not stream.status()[1]:
        stream.publish(splits["train"], seal=True)
    if stream.status() != (len(splits["train"]), 1):
        raise ValueError("The sealed training stream has an unexpected size")

    template = stage1_template(work, network, protocol, recipe, pro_v2, len(splits["dev"]))
    config = work / f"stage1-{benchmark}-seed-{protocol['seed']}.json"
    write_json(config, template, overwrite=True)
    write_json(work / "ready.json", {**provenance, "config": str(config), "config_sha256": file_hash(config),
                                   "dev_sha256": file_hash(dev), "stream_id": stream.identity,
                                   "coverage": coverage})
    return config
