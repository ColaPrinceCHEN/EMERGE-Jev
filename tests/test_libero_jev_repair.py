import asyncio
from collections import deque
from pathlib import Path

import pytest
import torch

from emerge_jev.decision.harness import DecisionHarness, HarnessConfig, localization_outcome
from emerge_jev.decision.state import BoundAction, read_snapshot
from emerge_jev.io import jsonl
from scripts.libero_jev_repair_data import transition_samples


TASK = {"benchmark": "libero", "suite": "libero_spatial", "task_id": 0,
        "episode_id": "libero_spatial:task-00:trial-00:seed-7", "instruction": "move the bowl"}


class Host:
    def __init__(self, outcomes):
        self.outcomes = deque(outcomes)
        self.position = 0
        self.calls = []

    def snapshot(self):
        return {"position": self.position, "success": False}

    def actions(self, task, snapshot):
        return [BoundAction("object_location", "locate", "delegate_subagent", {}),
                BoundAction("observe", "observe", "read_file", {}),
                BoundAction("execute_policy", "move", "execute_robot_action", {})]

    async def execute(self, action):
        self.calls.append(action.id)
        if action.id == "object_location":
            return self.outcomes.popleft()
        if action.id == "execute_policy":
            self.position += 1
        return {"status": "success"}


class PreferLocalization:
    async def predict(self, decision):
        legal = {item.id for item in decision.candidates if item.legal}
        if "false" in legal:
            choice = "false"
        elif "object_location" in legal:
            choice = "object_location"
        else:
            choice = "execute_policy"
        return {"choice": choice, "probabilities": {item.id: float(item.id == choice) for item in decision.candidates}}


def feedback(found):
    return {"status": "success", "output": {"objects": [{"found": found}]}}


def test_localization_guard_masks_success_and_resets_after_motion(tmp_path):
    host = Host([feedback(True), feedback(True)])
    harness = DecisionHarness(host, PreferLocalization(), HarnessConfig(max_localization_attempts=2,
                               max_iterations=3), tmp_path)
    asyncio.run(harness.run(TASK))
    assert host.calls == ["object_location", "execute_policy", "object_location"]
    guards = [row for row in jsonl(harness.trace) if row["event"] == "localization_guard"]
    assert [(row["outcome"], row["attempts"]) for row in guards] == [("found", 1)]


def test_localization_guard_caps_retries_when_nothing_found(tmp_path):
    host = Host([feedback(False), feedback(False)])
    harness = DecisionHarness(host, PreferLocalization(), HarnessConfig(max_localization_attempts=2,
                               max_iterations=3), tmp_path)
    asyncio.run(harness.run(TASK))
    assert host.calls == ["object_location", "object_location", "execute_policy"]
    assert localization_outcome({"status": "success", "output": {"objects": []}}) == "not_found"
    assert localization_outcome({"status": "failed", "output": {"objects": []}}) == "error"
    assert localization_outcome({"status": "success", "output": {}}) == "error"


@pytest.mark.parametrize("request_verification", [False, True])
def test_post_localization_verification_requires_a_gate_request(tmp_path, request_verification):
    class WithVerification(Host):
        def actions(self, task, snapshot):
            return [*super().actions(task, snapshot),
                    BoundAction("task_verification", "verify", "delegate_subagent", {})]

    host = WithVerification([feedback(True)])

    class PreferPerception:
        async def predict(self, decision):
            legal = {item.id for item in decision.candidates if item.legal}
            if "false" in legal:
                verifying = request_verification and host.calls and decision.question.startswith("Is ")
                choice = "true" if verifying else "false"
            else:
                choice = next(candidate for candidate in ("object_location", "task_verification",
                                                           "execute_policy", "observe") if candidate in legal)
            return {"choice": choice, "probabilities": {
                item.id: float(item.id == choice) for item in decision.candidates}}

    harness = DecisionHarness(host, PreferPerception(), HarnessConfig(max_localization_attempts=2,
                               max_iterations=2), tmp_path)
    asyncio.run(harness.run(TASK))
    assert host.calls == ["object_location",
                          "task_verification" if request_verification else "execute_policy"]


def test_empty_localization_archives_are_exported_with_corrected_history(tmp_path):
    host = Host([{"status": "success", "output": {"objects": []}}])
    harness = DecisionHarness(host, None, HarnessConfig(libero_diagnostic="collect_transitions",
                               max_iterations=2), tmp_path)
    asyncio.run(harness.run(TASK))
    trace = list(jsonl(harness.trace))
    for row in trace:
        if row["event"] == "decision" and row["input"]["state"]["recent_history"]:
            row["input"]["state"]["recent_history"][-1]["location_outcome"] = "error"
    outcome, samples = transition_samples(
        {"episode_key": TASK["episode_id"], "termination_reason": "agent_exit_0:decision_deferred",
         "action_steps": 0}, trace, "train-scene")
    assert outcome == "not_found"
    assert {row["label"] for row in samples} == {"true", "observe"}
    assert all(row["state"]["recent_history"][-1]["location_outcome"] == "not_found" for row in samples)


@pytest.mark.parametrize("found, outcome, next_action", [(True, "found", "execute_policy"),
                                                        (False, "not_found", "observe")])
def test_collect_only_examples_with_observed_tool_feedback(tmp_path, found, outcome, next_action):
    host = Host([feedback(found)])
    harness = DecisionHarness(host, None, HarnessConfig(libero_diagnostic="collect_transitions",
                               max_iterations=2), tmp_path)
    asyncio.run(harness.run(TASK))
    assert host.calls == ["object_location", next_action]
    trace = list(jsonl(harness.trace))
    result = {"episode_key": TASK["episode_id"], "termination_reason": "agent_exit_0:decision_deferred",
              "action_steps": host.position}
    observed, samples = transition_samples(result, trace, "train-scene")
    assert observed == outcome
    assert {row["node"]: row["label"] for row in samples} == {
        "recovery": "false" if found else "true", "skill_selection": next_action,
    }
    assert all(row["state"]["recent_history"][-1]["location_outcome"] == outcome for row in samples)
    assert transition_samples(result, trace[:-2], "train-scene")[1] == []
    if found:
        selection = next(row for row in samples if row["node"] == "skill_selection")
        assert any(item["id"] == "object_location" and item["legal"] for item in selection["candidates"])
        result["action_steps"] = 0
        assert transition_samples(result, trace, "train-scene")[1] == []


def test_scripted_probe_still_uses_the_bound_action_and_requires_libero(tmp_path):
    host = Host([])
    config = HarnessConfig(libero_diagnostic="policy_probe", max_iterations=1)
    harness = DecisionHarness(host, None, config, tmp_path)
    with pytest.raises(ValueError, match="restricted"):
        asyncio.run(harness.run({"instruction": "move"}))
    asyncio.run(harness.run(TASK))
    assert host.calls == ["execute_policy"]
    assert host.position == 1


def test_saturated_cross_entropy_has_a_corrective_gradient():
    logits = torch.tensor([100., -100.], requires_grad=True)
    target = torch.tensor([0., 1.])
    loss = -(target * logits.log_softmax(-1)).sum()
    loss.backward()
    torch.testing.assert_close(logits.grad, torch.tensor([1., -1.]))


def test_controller_keeps_previous_robot_snapshot_readable_until_replacement(tmp_path, monkeypatch):
    from robot.mujoco_simulation.scene_io import save_robot_state_doc

    path = tmp_path / "ROBOT_STATE.md"
    save_robot_state_doc(path, {"robots": {"libero": {"position": 0}}})
    old = read_snapshot(tmp_path)
    replace = Path.replace

    def check_atomic_replace(source, destination):
        assert destination == path
        assert read_snapshot(tmp_path) == old
        return replace(source, destination)

    monkeypatch.setattr(Path, "replace", check_atomic_replace)
    save_robot_state_doc(path, {"robots": {"libero": {"position": 1}}})
    assert read_snapshot(tmp_path)["robots"]["libero"]["position"] == 1
