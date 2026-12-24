"""Validate atomic episode files, freeze dev once and feed Jev while the teacher runs."""
from pathlib import Path

from emerge_jev.benchmarks.robotwin2 import ROOT, TASKS, NODES, label_distribution, label_jobs
from emerge_jev.io import digest, file_hash, read_json, write_json, write_jsonl
from emerge_jev.jevlocal.data import assert_disjoint, read_rows
from emerge_jev.jevlocal.stream import DecisionStream, PlannedSplits


def bind(path, value):
    if not path.exists():
        write_json(path, value)
    elif read_json(path) != value:
        raise ValueError(f"Changed online inputs at {path}")


def token_check(network):
    from transformers import AutoConfig, AutoTokenizer
    from emerge_jev.jevlocal.network import NetworkConfig, encode_decision
    from emerge_jev.jevlocal.schema import Decision

    tokenizer = AutoTokenizer.from_pretrained(network["model_path"], local_files_only=True)
    limit = AutoConfig.from_pretrained(network["model_path"], local_files_only=True).max_position_embeddings
    cfg = NetworkConfig(**network)
    return lambda row: encode_decision(Decision.from_dict(row), tokenizer, cfg, limit)


class OnlineLabels:
    def __init__(self, work, plan, network):
        self.work, self.plan = work, plan
        self.check = token_check(network)
        self.dev, self.train = [], []
        self.done = False
        self.config = None
        self.p = plan["protocol"]
        self.keys = [(split, task, f"robotwin2:{task}:demo_clean:{number:02d}")
                     for task, split, number in label_jobs(plan)]
        splits = {"train": [], "dev": []}
        for split, task, key in self.keys:
            splits[split].append(dict(key=key, suite=self.p["embodiment"], task_id=TASKS.index(task),
                                      initial_state_id=key))
        self.manifest = work / "demo-splits.json"
        bind(self.manifest, dict(format="robotwin2.demos.v1", splits=splits))
        self.splits = PlannedSplits(self.manifest)
        self.index = 0
        self.warm = min(4, plan["counts"]["episodes"]["train"])
        database = work / "train.sqlite"
        if not database.exists():
            DecisionStream.create(database)
        self.stream = DecisionStream(database)
        self.sealed = self.stream.status()[1]
        self.network = network

    def _publish_dev(self, name):
        from prepare_libero40_online import distributed_dev_order
        path = self.work / name
        panel = distributed_dev_order(self.dev)
        if not path.exists():
            write_jsonl(path, panel)
        if read_rows(path) != panel:
            raise ValueError("The validation split changed")
        bind(path.with_suffix(".ready.json"), dict(manifest=self.splits.identity, sha256=file_hash(path)))

    def _configure(self):
        p = self.p
        template = read_json(ROOT / "configs/train-stage1-a100.json")
        template.update(network=self.network, steps=self.plan["counts"]["updates"], train=str(self.stream.path),
                        dev=str(self.work / "dev.jsonl"), stream_manifest=str(self.manifest),
                        out=str(self.work / "training"), seed=p["seed"],
                        stream_passes=p["training_passes"], batch_size=p["batch_size"],
                        checkpoint_backbone=True, stage1_ce_weight=p["stage1_ce_weight"],
                        keep_stream_checkpoints=1, save_every=p["save_every"], stream_wait_seconds=3600,
                        eval_every=p["eval_every"], eval_limit=min(150, self.plan["counts"]["rows"]["dev"]))
        self.config = self.work / f"stage1-robotwin2-seed-{p['seed']}.json"
        bind(self.config, template)
        self.binding = dict(plan=digest(self.plan), config=str(self.config), config_sha256=file_hash(self.config),
                            manifest_sha256=self.splits.identity, stream_id=self.stream.identity)

    def _consume(self, split, task, key, items):
        self.splits.check(split, items)
        if ([r["node"] for r in items] != list(NODES) * self.p["frames_per_demo"]
                or any(r["episode_id"] != key or r["initial_state_id"] != key
                       or r["teacher_sha256"] != self.plan["teacher_sha256"]
                       or r.get("label_source") != "teacher_agent" or not r.get("teacher_evidence")
                       or r["state"]["task_id"] != TASKS.index(task) for r in items)):
            raise ValueError(f"Inconsistent labels in {key}")
        for row in items:
            self.check(row)
        if split == "dev":
            self.dev.extend(items)
            if len(self.dev) == self.plan["counts"]["rows"]["dev"]:
                self._publish_dev("dev.jsonl")
            elif len(self.dev) == len(self.plan["tasks"]) * len(items):
                self._publish_dev("dev-preview.jsonl")
            return
        if not self.sealed:
            self.stream.publish(items)
        self.train.extend(items)

    def advance(self, reader_finished):
        """Consume only a contiguous prefix, independent of teacher worker completion order."""
        if self.done:
            return True
        while self.index < len(self.keys):
            split, task, key = self.keys[self.index]
            path = self.work / f"labels-{split}" / (key + ".jsonl")
            if not path.is_file():
                if reader_finished:
                    raise RuntimeError(f"Teacher exited without publishing {path}")
                break
            items = read_rows(path)
            self._consume(split, task, key, items)
            self.index += 1
            if split == "train" and len(self.train) == self.warm * len(items):
                self._configure()
                bind(self.work / "online-ready.json", dict(**self.binding, initial_training_decisions=len(self.train)))
                print(f"First {len(self.train)} training decisions ready. Continuing teacher publication.", flush=True)
        if self.index == len(self.keys) and reader_finished:
            self.finish()
        return self.config is not None and (self.work / "online-ready.json").is_file() and (
            len(self.train) >= self.p["batch_size"] or self.done)

    def finish(self):
        assert_disjoint(self.train, self.dev)
        full = not self.plan["smoke"] and len(self.plan["tasks"]) == len(TASKS)
        counts = {"dev": label_distribution(self.dev), "train": label_distribution(self.train, full=full)}
        expected = self.plan["counts"]["rows"]["train"]
        if (len(self.train) != expected or self.stream.status()[0] != expected
                or len(self.dev) != self.plan["counts"]["rows"]["dev"]):
            raise ValueError("Incomplete RoboTwin training stream")
        if not self.sealed:
            self.stream.publish(seal=True)
        bind(self.work / "ready.json", dict(**self.binding, label_counts=counts,
                                           dev_sha256=file_hash(self.work / "dev.jsonl")))
        print(f"Teacher labels complete: {counts}", flush=True)
        self.done = True


def checked_config(work, plan):
    record = read_json(work / "ready.json")
    stream = DecisionStream(work / "train.sqlite")
    config = Path(record["config"])
    if (record["plan"] != digest(plan) or stream.identity != record["stream_id"]
            or stream.status() != (plan["counts"]["rows"]["train"], 1) or record["config_sha256"] != file_hash(config)
            or ("manifest_sha256" in record and record["manifest_sha256"] != file_hash(work / "demo-splits.json"))
            or record["dev_sha256"] != file_hash(work / "dev.jsonl")):
        raise ValueError("The frozen RoboTwin training data changed")
    return config
