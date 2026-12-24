"""Offline contract tests for the teacher/trainer handoff."""
import pytest

from emerge_jev.benchmarks.robotwin2 import ROOT, TASKS, protocol, questions, expected_counts, label_jobs
from emerge_jev.io import read_json, write_jsonl


@pytest.fixture
def example(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    import robotwin2_stream as stream
    monkeypatch.setattr(stream, "token_check", lambda network: lambda row: None)
    p = protocol(ROOT / "configs/robotwin2-experiment.json")
    plan = dict(protocol=p, tasks=[TASKS[0]], teacher_sha256="teacher", smoke=False,
                counts=expected_counts(p, [TASKS[0]]))
    return stream, plan


def save_demo(work, plan, i, *, wrong=False):
    split = "dev" if i >= 45 else "train"
    task = plan["tasks"][0]
    key = f"robotwin2:{task}:demo_clean:{i:02d}"
    state = {"suite": "aloha-agilex", "task_id": TASKS.index(task)}
    rows = [dict(d.to_dict(), uid=f"{key}:{frame}:{node}", node=node, episode_id=key,
                 initial_state_id=key, label=d.candidates[0].id, label_source="teacher_agent",
                 teacher_evidence="fixture", teacher_sha256="other" if wrong else "teacher")
            for frame in range(4) for node, d in questions(state, plan["protocol"]).items()]
    write_jsonl(work / f"labels-{split}/{key}.jsonl", rows)


def test_training_before_final_labels_and_stable_restart(example, tmp_path):
    stream, plan = example
    online = stream.OnlineLabels(tmp_path, plan, {})
    for i in (0, 1, 3):
        save_demo(tmp_path, plan, i)
    assert not online.advance(False)
    assert online.stream.status() == (24, 0)
    save_demo(tmp_path, plan, 2)
    assert online.advance(False)
    assert online.stream.status() == (48, 0)
    assert not (tmp_path / "ready.json").exists()
    assert read_json(online.config)["eval_every"] == 500
    assert read_json(tmp_path / "online-ready.json")["initial_training_decisions"] == 48
    dev_path = tmp_path / "dev.jsonl"
    assert online.splits.validation(dev_path, 150) == ("pending", [])
    save_demo(tmp_path, plan, 45)
    assert online.advance(False)
    phase, preview = online.splits.validation(dev_path, 150)
    assert phase == "preview" and len(preview) == 12
    with pytest.raises(ValueError, match="outside planned"):
        online.splits.check("train", preview)
    initial = online.stream.batch(1, 4, 1, 7, 1)
    assert all(r["episode_id"].endswith(":00") for r in initial)
    resumed = stream.OnlineLabels(tmp_path, plan, {})
    assert resumed.advance(False)
    for i in range(4, 50):
        if i == 45:
            continue
        save_demo(tmp_path, plan, i)
    assert resumed.advance(True) and resumed.done
    assert resumed.stream.status() == (540, 1)
    assert resumed.stream.batch(1, 4, 1, 7, 1) == initial
    assert resumed.stream.batch(136, 4, 1, 7, 1) is None
    phase, panel = resumed.splits.validation(dev_path, 150)
    assert phase == "full" and len(panel) == 60
    assert stream.checked_config(tmp_path, plan) == online.config
    (tmp_path / "dev.jsonl").write_text("changed")
    with pytest.raises(ValueError, match="changed"):
        stream.checked_config(tmp_path, plan)


def test_publisher_rejects_missing_or_foreign_labels(example, tmp_path):
    stream, plan = example
    online = stream.OnlineLabels(tmp_path, plan, {})
    with pytest.raises(RuntimeError, match="without publishing"):
        online.advance(True)
    save_demo(tmp_path, plan, 0, wrong=True)
    with pytest.raises(ValueError, match="Inconsistent"):
        online.advance(False)
    assert online.stream.status() == (0, 0)


def test_full_schedule_starts_with_training_and_covers_every_task_before_step_500(example):
    _, plan = example
    jobs = list(label_jobs({**plan, "tasks": TASKS}))
    assert len(set(jobs)) == len(jobs) == 2500
    assert all(split == "train" for _, split, _ in jobs[:4])
    assert all((split == "train") == (i < 45) for _, split, i in jobs)
    # 167 training demos yield 501 updates. The preview should be ready before then.
    train = dev = 0
    for _, split, _ in jobs:
        train += split == "train"
        dev += split == "dev"
        if train == 167:
            break
    assert dev >= len(TASKS)
    assert {task for task, split, _ in jobs[:train + dev] if split == "dev"} == set(TASKS)
