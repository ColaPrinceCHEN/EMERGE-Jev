import asyncio
from pathlib import Path

from emerge_jev.decision.harness import DecisionHarness, HarnessConfig
from emerge_jev.decision.state import BoundAction
from emerge_jev.jevlocal.metrics import decision_metrics


def test_recheck_uses_each_evidence_tool_once_and_never_unmasks_motion(tmp_path):
    used = []

    class Host:
        def snapshot(self):
            return {"robots": {"panda": {"success": False, "done": False, "gripper_qpos": [0, 0]}}}

        def actions(self, task, snapshot):
            return [BoundAction("observe", "read", "read_file", {}),
                    *[BoundAction(name, name, "delegate_subagent", {"agent_name": name})
                      for name in ("object_location", "task_verification")],
                    BoundAction("execute_policy", "move", "execute_robot_action", {})]

        async def execute(self, action):
            used.append(action.id)
            return {"status": "success", "output": {"objects": [], "outcome": "not_achieved"}}

    class Backend:
        async def predict(self, d):
            assert "success" not in str(d.state) and "done" not in str(d.state)
            assert d.state["task_id"] == 0
            if len(d.candidates) == 2:
                true = float(d.question.startswith("Should"))
                return {"choice": "true" if true else "false", "probabilities": {"true": true, "false": 1-true}}
            assert not d.candidates[-1].legal
            n = sum(c.legal for c in d.candidates)
            return {"choice": "observe", "probabilities": {c.id: int(c.legal)/n for c in d.candidates}}

    config = HarnessConfig(pro_v2=True, pro_recheck=True, libero_eval_guard=True, max_observation_repeats=1)
    harness = DecisionHarness(Host(), Backend(), config, tmp_path)
    result = asyncio.run(harness.run(dict(benchmark="libero-pro", instruction="move", suite="suite", task_id=0)))
    assert used == ["object_location", "task_verification", "observe"]
    assert result["finish_reason"] == "decision_deferred"


def test_recovery_threshold_and_denominator():
    samples = [({"node": "recovery", "label": label, "state": {"recent_history": []}},
                {"true": p, "false": 1-p}) for label, p in [("false", .8), ("true", .9), ("false", .6)]]
    r = decision_metrics(samples)["recovery"]
    assert r["initial_false_trigger_rate"] == .5
    assert r["precision"] == 1/3 and r["recall"] == 1 and r["f1"] == .5


def test_pro_conflicts_and_closed_loop(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from pro_audit import aligned, audit
    from run_libero_perturbed import closed_loop_metrics
    state = dict(suite="s", task_id=0, recent_history=[], robot={"robots": {"p": {"type": "panda"}}})
    rows = [dict(uid=f"e:0:{node}", node=node, label=label, state=state)
            for node, label in [("recovery", "true"), ("skill_selection", "execute_policy")]]
    assert audit(rows)["counts"]["conflicts"] == 1
    assert not aligned(rows)
    result = closed_loop_metrics([dict(episode_key="a", termination_reason="infrastructure_error:x"),
                                  dict(episode_key="b", termination_reason="agent_exit_0:decision_deferred",
                                       action_steps=0, success=False, duration_s=4)])
    assert result["infrastructure_errors"] == 1 and result["episodes"] == 1
    assert result["deferred_rate"] == result["zero_action_failure_rate"] == 1


def test_training_curves_ignore_partial_record(tmp_path, monkeypatch):
    import xml.etree.ElementTree as ET
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from plot_pro_training import plot
    run = tmp_path / "training-1"
    run.mkdir()
    (run / "updates.jsonl").write_text('{"step":1,"surrogate_loss":-0.4,"validation_loss":1.0}\n{"step":')
    plot(tmp_path)
    assert "Step 1" in "".join(ET.parse(tmp_path / "curves.svg").getroot().itertext())


def test_matched_pre_motion_tool_evidence(monkeypatch, tmp_path):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from pro_audit import transition_events
    from emerge_jev.io import write_jsonl
    from emerge_jev.decision.pro import pro_state
    import pytest

    initial = pro_state(dict(robot={"robots": {"robot": {"type": "panda", "gripper_qpos": [.02]}}},
                             recent_history=[], task_id=0, suite="pro"))
    trace = tmp_path / "reset.jsonl"
    write_jsonl(trace, [dict(node="recovery", episode_id="e", initial_state_id="a",
                            input=dict(state=initial), teacher_images=["external", "wrist"])])
    spec = dict(key="e", initial_state_id="a")
    after = dict(initial, recent_history=[dict(action="object_location", location_outcome="found")])
    events = [dict(event="decision", episode_id="e", node=n, input=dict(state=after))
              for n in ["recovery", "skill_selection"]]
    after["robot"]["robots"]["libero_mujoco"]["gripper_qpos"] = [.020015]
    assert len(transition_events(spec, trace, events, "object_location")) == 2
    assert not transition_events(spec, trace, events, "task_verification")
    checked = dict(after, recent_history=after["recent_history"] + [
        dict(action="task_verification", verification_outcome="not_achieved")])
    second = [dict(e, input=dict(state=checked)) for e in events]
    pairs = transition_events(spec, trace, events + second, "object_location")
    assert len({e["decision_id"] for e in pairs}) == 4
    motion = dict(event="action", episode_id="e", action={"tool": "execute_robot_action"})
    assert len(transition_events(spec, trace, events + [motion] + second, "object_location")) == 2
    after["robot"]["robots"]["libero_mujoco"]["gripper_qpos"] = [0]
    with pytest.raises(ValueError):
        transition_events(spec, trace, events, "object_location")


def test_validation_panel_covers_rare_labels_and_preserves_rows(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from prepare_libero_perturbed import validation_panel
    rows = [dict(node=n, label="rare" if i == 50 else "common", uid=f"{n}:{i}",
                 state={"recent_history": [] if i < 35 else [{"action": "execute_policy"}]})
            for n in ("completion", "recovery", "skill_selection") for i in range(51)]
    panel = validation_panel(rows, 7)
    assert panel == validation_panel(rows, 7)
    assert {r["uid"] for r in panel} == {r["uid"] for r in rows}
    assert len({(r["node"], r["label"]) for r in panel[:6]}) == 6
    assert sum(r["node"] == "skill_selection" for r in panel[:18]) == 6


def test_pro_v3_keeps_whole_groups_and_real_evidence(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from pro_audit import balance_train
    rows = []
    for episode in ("success", "timeout"):
        for i in range(11):
            for node in ("completion", "recovery", "skill_selection"):
                positive = (node == "completion" and i == 10 and episode == "success") or (
                    node == "recovery" and i == 3)
                rows.append(dict(uid=f"{episode}:{i}:{node}", episode_id=episode, node=node,
                                 label="true" if positive else "false"))
    rows.append(dict(uid="timeout:after-tool:skill_selection", episode_id="timeout",
                     node="skill_selection", label="execute_policy"))
    kept = balance_train(rows)
    assert kept == [r for r in rows if r["episode_id"] == "success" or
                    r["uid"].split(":")[1] in ("0", "2", "3", "4", "6", "8", "10", "after-tool")]


def test_pro_v3_dev_gate(monkeypatch):
    import pytest
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from run_libero_perturbed import check_progress, PRO_DEV_TASKS
    assert len(set(PRO_DEV_TASKS)) == 8
    summary = dict(episodes=8, infrastructure_errors=0, action_rate=1, zero_action_failure_rate=0, success_rate=0)
    with pytest.raises(RuntimeError, match="No official"):
        check_progress(summary, "dev", True)
    summary["success_rate"] = 1/8
    check_progress(summary, "dev", True)
    for change in (dict(infrastructure_errors=1), dict(episodes=7), dict(zero_action_failure_rate=1/8)):
        with pytest.raises(RuntimeError):
            check_progress({**summary, **change}, "dev", True)


def test_pro_v3_resume_rechecks_failed_segment(monkeypatch, tmp_path):
    import pytest
    from types import SimpleNamespace
    from emerge_jev.io import file_hash, write_json
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import run_libero_perturbed as launcher
    checkpoint = tmp_path / "checkpoint"
    checkpoint.mkdir()
    write_json(checkpoint / "jevlocal.json", {"step": 100})
    folder = tmp_path / "closed-loop"
    folder.mkdir()
    write_json(folder / "evaluation-inputs.json", dict(pro_v3=True, dev_smoke=True, protocol={},
               checkpoint_sha256=file_hash(checkpoint / "jevlocal.json")))
    write_json(folder / "closed-loop.json", dict(episodes=8, infrastructure_errors=0, action_rate=1,
               zero_action_failure_rate=0, success_rate=0))
    monkeypatch.setattr(launcher, "checkpoint_meta", lambda _: {"step": 100})
    with pytest.raises(RuntimeError, match="No official"):
        launcher.validate_segment(SimpleNamespace(resume=checkpoint, pro_v3=True), {})
