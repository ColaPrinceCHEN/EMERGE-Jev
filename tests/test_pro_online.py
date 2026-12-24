"""PRO streaming checks with simulated producers. No simulator or model service needed."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import sys
from threading import Event
from types import SimpleNamespace

import pytest

from emerge_jev.io import read_json, write_json
from emerge_jev.jevlocal.stream import DecisionStream, PlannedSplits


@pytest.fixture(autouse=True)
def scripts(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))


def make_plan(work):
    specs = {s: [dict(key=f"{s}{i}", suite="demo", task_id=0, initial_state_id=f"{s}{i}")
                 for i in range(n)] for s, n in (("train", 6), ("dev", 2), ("test", 1))}
    protocol = dict(seed=7, training_passes=3)
    write_json(work / "collection-plan.json", dict(protocol=protocol, splits=specs))
    write_json(work / "protocol.json", protocol)
    write_json(work / "recipe.json", dict(recipe="pro-v3", pilot_subset=False, collect_tools=True))
    return specs


def decisions(key):
    state = dict(suite="demo", task_id=0, recent_history=[], robot={"robots": {"arm": {"gripper_qpos": [0]}}})
    base = dict(episode_id=key, initial_state_id=key, state=state, question="Test?")
    return [dict(base, uid=f"{key}:0:{n}", node=n, type="binary", label="false")
            for n in ("completion", "recovery")] + [
        dict(base, uid=f"{key}:0:skill_selection", node="skill_selection", label="execute_policy",
             candidates=[dict(id=skill, description=skill) for skill in ("execute_policy", "observe")])]


def test_plan_rejects_foreign_rows_before_validation_exists(tmp_path):
    manifest = tmp_path / "collection-plan.json"
    make_plan(tmp_path)
    plan = PlannedSplits(manifest)
    assert plan.validation(tmp_path / "dev.jsonl", 1) == ("pending", [])
    for foreign in ("dev0", "test0"):
        with pytest.raises(ValueError, match="outside"):
            plan.check("train", decisions(foreign))
    data = read_json(manifest)
    data["splits"]["dev"][0]["initial_state_id"] = "train0"
    write_json(manifest, data, overwrite=True)
    with pytest.raises(ValueError, match="overlapping"):
        PlannedSplits(manifest)


@pytest.mark.parametrize("cached_tools", [False, True])
def test_publisher_starts_early_then_seals_and_restarts_without_duplicates(tmp_path, monkeypatch, cached_tools):
    import prepare_pro_online as producer
    make_plan(tmp_path)
    for name in ("train", "dev"):
        (tmp_path / f"traces-{name}").mkdir()
    (tmp_path / "traces-dev/dev0.jsonl").touch()
    if cached_tools:
        (tmp_path / "traces-train/train0.object_location.jsonl").touch()
    manifest = tmp_path / "collection-plan.json"
    plan = PlannedSplits(manifest)
    if cached_tools:
        write_json(tmp_path / "tools-complete.json", dict(manifest=plan.identity, files=1))
    write_json(tmp_path / "jevlocal.json", dict(network={"mode": "rationale"}))
    monkeypatch.setattr(producer, "teacher_digest", lambda *_: "locked")
    monkeypatch.setattr(producer, "encode_decision", lambda *_: None)
    monkeypatch.setattr(producer.AutoTokenizer, "from_pretrained", lambda *a, **kw: None)
    monkeypatch.setattr(producer.AutoConfig, "from_pretrained",
                        lambda *a, **kw: SimpleNamespace(max_position_embeddings=512))
    unblock = Event()
    reached = Event()

    def mock_labels(work, request, *args, **kwargs):
        _, name = request
        key = name.split(".")[0]
        if key == "train4":
            assert unblock.wait(15)
        rows = decisions(key)
        if "object_location" in name:
            for row in rows:
                row["uid"] = row["uid"].replace(":0:", ":tool:")
            return rows[1:]
        return rows

    monkeypatch.setattr(producer, "label_episode", mock_labels)
    original = producer.publish_dev

    def publish(*args):
        original(*args)
        reached.set()

    monkeypatch.setattr(producer, "publish_dev", publish)
    opts = (tmp_path, tmp_path, "local", "teacher", 2)
    with ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(producer.prepare, *opts)
        try:
            assert reached.wait(8) or future.result(timeout=1)
            assert read_json(tmp_path / "ready.json")["initial_training_decisions"] == 12
            stream = DecisionStream(tmp_path / "train.sqlite")
            assert stream.status() == (12, 0)
            first = stream.batch(1, 4, 3, 7, 1)
            assert all(r["episode_id"].startswith("train") for r in first)
            assert plan.validation(tmp_path / "dev.jsonl", 120)[0] == "preview"
        finally:
            unblock.set()
        future.result(timeout=10)
    assert stream.status() == (20 if cached_tools else 18, 1)
    assert plan.validation(tmp_path / "dev.jsonl", 120)[0] == "full"
    producer.prepare(*opts)
    assert stream.status() == (20 if cached_tools else 18, 1) and stream.batch(1, 4, 3, 7, 1) == first
    assert stream.batch(16, 4, 3, 7, 1) is None
    (tmp_path / "dev.jsonl").write_text("changed")
    with pytest.raises(ValueError, match="changed"):
        plan.validation(tmp_path / "dev.jsonl", 120)


def test_skill_loss_has_gradient_on_saturated_errors(tmp_path, monkeypatch):
    import torch
    import run_libero_perturbed as launcher
    from emerge_jev.jevlocal.trainer import TrainingConfig
    from emerge_jev.jevlocal.objectives import rlcd_loss

    config = tmp_path / "legacy.json"
    write_json(config, dict(train="train", dev="dev", out="out", mode="stage1", stream_passes=3,
                            stage1_ce_weight=0., eval_every=100, network={"mode": "rationale"}))
    args = SimpleNamespace(pro_v3=True, resume=None)
    fixed = launcher.pro_training_config(args, config, tmp_path)
    cfg = TrainingConfig(**read_json(fixed))
    assert cfg.eval_every == 500 and cfg.stream_step_limit is None
    assert cfg.ce_weight("recovery") == cfg.ce_weight("completion") == 0.
    assert cfg.ce_weight("skill_selection") == .05
    assert read_json(config)["eval_every"] == 100
    logits = torch.tensor([[0., 90., 0., 0.]], requires_grad=True)
    target = torch.tensor([0., 0., 0., 1.])
    log_probs = logits.log_softmax(-1)
    base = rlcd_loss(log_probs.exp(), torch.zeros(1), target, sf_coef=0)
    assert torch.autograd.grad(base, logits, retain_graph=True)[0].abs().max() < 1e-30
    loss = base - cfg.ce_weight("skill_selection") * (target * log_probs).sum()
    grad = torch.autograd.grad(loss, logits)[0]
    assert grad[0, 1] > .04 and grad[0, 3] < -.04
    args.resume = tmp_path
    monkeypatch.setattr(launcher, "checkpoint_meta", lambda p: {"gradient_estimator": {}})
    with pytest.raises(ValueError, match="lacks the skill loss"):
        launcher.pro_training_config(args, config, tmp_path)


def test_no_automatic_simulation_during_online_training(tmp_path, monkeypatch):
    from emerge_jev.io import file_hash
    import run_libero_perturbed as launcher
    make_plan(tmp_path)
    for filename in ("jevlocal.json", "online-order.json", "dev.jsonl"):
        write_json(tmp_path / filename, {})
    identity = file_hash(tmp_path / "collection-plan.json")
    write_json(tmp_path / "collection-complete.json", {"plan_sha256": identity})
    cfg = tmp_path / "legacy.json"
    write_json(cfg, dict(eval_every=100, stream_step_limit=100))
    database = tmp_path / "train.sqlite"
    DecisionStream.create(database)
    stream = DecisionStream(database)
    stream.publish(decisions("train0"), seal=True)
    write_json(tmp_path / "ready.json", dict(online=True, recipe="pro-v3", initial_checkpoint=str(tmp_path),
               checkpoint_sha256=file_hash(tmp_path / "jevlocal.json"), collection_sha256=identity,
               order_sha256=file_hash(tmp_path / "online-order.json"), stream_id=stream.identity,
               config=str(cfg), config_sha256=file_hash(cfg), initial_training_decisions=3))
    write_json(tmp_path / "dataset-complete.json", dict(stream_id=stream.identity,
               dev_sha256=file_hash(tmp_path / "dev.jsonl"), coverage={"train": {"decisions": 3}}))
    calls = []
    monkeypatch.setattr(launcher, "evaluate", lambda *a: pytest.fail("unexpected simulation"))
    monkeypatch.setattr(launcher, "run_segment",
                        lambda a, c, d, monitor: calls.append(read_json(c)["stream_step_limit"]))
    args = SimpleNamespace(pro_v3=True, checkpoint=tmp_path, prepare_only=False, resume=None)
    launcher.train_online(args, {}, {}, tmp_path, [], {})
    assert calls == [None]


def test_online_collection_order_and_plan_only(tmp_path, monkeypatch):
    from emerge_jev.benchmarks import collect_libero_pro as module
    specs = make_plan(tmp_path)
    argv = ["collect", "--work-dir", str(tmp_path), "--protocol", str(tmp_path / "protocol.json"),
            "--driver-config", str(tmp_path / "recipe.json"), "--train-first", "--workers", "1"]
    seen = []
    monkeypatch.setattr(module, "checked_pro_protocol", lambda p: p)
    monkeypatch.setattr(module, "plan", lambda *_: specs)
    monkeypatch.setattr(module, "write_plan", lambda *_: None)
    monkeypatch.setattr(module, "collect", lambda work, split, *args: seen.append(split))
    monkeypatch.setattr(sys, "argv", [*argv, "--plan-only"])
    module.main()
    assert seen == []
    monkeypatch.setattr(sys, "argv", argv)
    module.main()
    assert seen == ["train"] * 6 + ["dev"] * 2


@pytest.mark.parametrize("failure", ["collector.log", "labels.log"])
def test_producer_failure_propagates_before_trainer_start(tmp_path, monkeypatch, failure):
    from contextlib import contextmanager
    import run_libero_perturbed as launcher

    make_plan(tmp_path)
    args = SimpleNamespace(teacher_url="url", teacher_model="model", gpus=[2, 3],
                           policy_min_free_mib=16384, checkpoint=tmp_path, label_workers=2, prepare_only=False)
    released = []

    @contextmanager
    def stub_child(command, log, **kwargs):
        try:
            code = 1 if log.name == failure else None
            yield SimpleNamespace(poll=lambda: code, returncode=code), log
        finally:
            released.append(log.name)

    monkeypatch.setattr(launcher.subprocess, "run", lambda *a, **k: None)
    monkeypatch.setattr(launcher, "openpi_service", lambda *a: None)
    monkeypatch.setattr(launcher, "teacher_digest", lambda *a: "locked")
    monkeypatch.setattr(launcher, "available", lambda *a, **k: ["gpu"])
    monkeypatch.setattr(launcher, "child", stub_child)
    with pytest.raises(RuntimeError, match=failure):
        launcher.train_online(args, {}, {}, tmp_path, ["collect"], {})
    assert sorted(released) == ["collector.log", "labels.log"]
    assert not (tmp_path / "collection-complete.json").exists()


def test_v3_uses_online_for_existing_raw_traces(tmp_path, monkeypatch):
    import run_libero_perturbed as launcher

    calls = []
    (tmp_path / "traces-dev").mkdir()
    args = SimpleNamespace(benchmark="libero-pro", sim_python="python", workers=2, pro_v2=True, pro_v3=True,
                           check_only=False, pilot_subset=False, pilot_steps=None, reuse_traces=None, collect_tools=True)
    meta = dict(training_mode="stage1", mode="rationale")
    monkeypatch.setattr(launcher, "driver_config", lambda *a: (tmp_path / "driver.json", None))
    monkeypatch.setattr(launcher, "train_online", lambda *a: calls.append(a[4]))
    launcher.train(args, {"seed": 7}, meta, tmp_path)
    assert len(calls) == 1 and "--train-first" in calls[0]
