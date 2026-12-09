import asyncio
import json

import pytest

from emerge_jev.decision.harness import DecisionHarness, HarnessConfig
from emerge_jev.decision.state import BoundAction
from emerge_jev.io import jsonl


class EvidenceHost:
    def __init__(self, official=None):
        self.official = official
        self.executed = []
        self.position = 0

    def snapshot(self):
        state = {"position":self.position}
        if self.official is not None:
            state["success"] = self.official
        return state

    def actions(self, task, snapshot):
        return [BoundAction("observe","Observe","read_file",{}),
                BoundAction("task_verification","Verify","delegate_subagent",{"agent_name":"task_verification"}),
                BoundAction("execute_policy","Execute","execute_robot_action",{})]

    async def execute(self, action):
        self.executed.append(action.id)
        return json.dumps({"status":"success","output":{"outcome":"achieved"}})


class DoneBackend:
    async def predict(self, d):
        choice = "true" if d.candidates[0].id == "true" else "task_verification"
        return {"choice":choice,"probabilities":{c.id:float(c.id == choice) for c in d.candidates}}


def test_pro_harness_accepts_guarded_episodes(tmp_path):
    harness = DecisionHarness(EvidenceHost(), DoneBackend(), HarnessConfig(libero_eval_guard=True), tmp_path)
    task = {"benchmark": "libero-pro", "suite": "libero_goal_swap", "task_id": 0, "instruction": "open drawer"}
    harness.begin(task)
    assert harness.task["benchmark"] == "libero-pro"


def test_independent_verifier_required_without_official_flag(tmp_path):
    host = EvidenceHost()
    h = DecisionHarness(host, DoneBackend(), HarnessConfig(max_iterations=2), tmp_path)
    result = asyncio.run(h.run({"instruction":"open drawer"}))
    assert host.executed == ["task_verification"]
    assert result["finish_reason"] == "verified_success"


def test_verifier_cannot_override_false_official_success(tmp_path):
    host = EvidenceHost(official=False)
    h = DecisionHarness(host, DoneBackend(), HarnessConfig(max_iterations=2), tmp_path)
    assert asyncio.run(h.run({"instruction":"open drawer"}))["finish_reason"] == "decision_deferred"


def test_verifier_evidence_is_invalidated_by_state_change(tmp_path):
    class MovingHost(EvidenceHost):
        async def execute(self, action):
            self.position += 1
            return await super().execute(action)
    host = MovingHost()
    h = DecisionHarness(host, DoneBackend(), HarnessConfig(max_iterations=2), tmp_path)
    assert asyncio.run(h.run({"instruction":"open drawer"}))["finish_reason"] == "decision_deferred"


def test_shadow_records_without_executing(tmp_path):
    host = EvidenceHost()
    h = DecisionHarness(host, DoneBackend(), HarnessConfig(mode="shadow"), tmp_path)
    assert asyncio.run(h.run({"instruction":"open drawer"}))["finish_reason"] == "shadow_observation"
    assert host.executed == []


def test_optional_planner_cannot_bypass_legal_mask(tmp_path):
    class UncertainBackend(DoneBackend):
        async def predict(self, d):
            if d.candidates[0].id == "true":
                return await super().predict(d)
            return {"choice":"observe", "probabilities":{c.id:.5 if c.legal else 0 for c in d.candidates}}
    class PlannerHost(EvidenceHost):
        async def plan(self, decision, actions):
            return {"choice":"execute_policy", "usage":{"total_tokens":10}}
    host = PlannerHost()
    h = DecisionHarness(host, UncertainBackend(), HarnessConfig(planner_on_low_confidence=True), tmp_path)
    result = asyncio.run(h.run({"instruction":"open drawer"}))
    assert result["finish_reason"] == "decision_deferred"
    assert result["usage"]["total_tokens"] == 10
    assert not host.executed


@pytest.mark.parametrize("motion_gate", [None, "completion", "recovery"])
def test_definitive_negative_verification_requires_new_evidence_before_repeating(tmp_path, motion_gate):
    class NegativeVerificationHost(EvidenceHost):
        async def execute(self, action):
            self.executed.append(action.id)
            if action.id == "task_verification":
                return json.dumps({"status": "success", "output": {"outcome": "not_achieved"}})
            if action.id == "execute_policy":
                self.position += 1
            return {"status": "success"}

    class PreferVerification:
        async def predict(self, decision):
            legal = {c.id for c in decision.candidates if c.legal}
            if "false" in legal:
                node = "completion" if decision.question.startswith("Is ") else "recovery"
                choice = "true" if node == motion_gate else "false"
            else:
                choice = next(option for option in ("task_verification", "execute_policy", "observe")
                              if option in legal)
            return {"choice": choice, "probabilities": {c.id: float(c.id == choice) for c in decision.candidates}}

    host = NegativeVerificationHost(official=False)
    h = DecisionHarness(host, PreferVerification(), HarnessConfig(max_iterations=3), tmp_path)
    asyncio.run(h.run({"instruction": "open drawer"}))
    trace = list(jsonl(h.trace))
    if motion_gate is None:
        assert host.executed == ["task_verification", "execute_policy", "task_verification"]
        assert sum(e["event"] == "verification_guard" for e in trace) == 1
    else:
        assert host.executed == ["task_verification", "observe", "observe"]
        assert sum(e["event"] == "verification_guard" for e in trace) == 2
    post_verification = [e for e in trace if e["event"] == "decision" and e["node"] == "skill_selection"][1]
    assert post_verification["input"]["state"]["recent_history"][-1]["verification_outcome"] == "not_achieved"


@pytest.mark.parametrize("outcome", ["uncertain", "achieved", "not_achieved", None])
@pytest.mark.parametrize("recovery_required", [False, True])
@pytest.mark.parametrize("official_only", [False, True])
def test_libero_evaluation_guard_stops_rechecking_same_observation(tmp_path, outcome, recovery_required, official_only):
    class VerificationHost(EvidenceHost):
        async def execute(self, action):
            self.executed.append(action.id)
            if action.id == "execute_policy":
                self.position += 1
                self.official = True
            if action.id == "task_verification":
                if outcome is None:
                    return {"status": "failed", "output": None}
                return {"status": "success", "output": {"outcome": outcome}}
            return {"status": "success"}

    class PreferVerification:
        async def predict(self, decision):
            assert "success" not in decision.state["robot"]
            legal = {c.id for c in decision.candidates if c.legal}
            if "false" in legal:
                completion = decision.question.startswith("Is the entire task complete")
                choice = "true" if recovery_required and not completion else "false"
            else:
                choice = "task_verification" if "task_verification" in legal else "observe"
            return {"choice": choice, "probabilities": {c.id: float(c.id == choice) for c in decision.candidates}}

    host = VerificationHost(official=False)
    cfg = HarnessConfig(libero_eval_guard=True, libero_official_completion=official_only, max_iterations=4)
    harness = DecisionHarness(host, PreferVerification(), cfg, tmp_path)
    result = asyncio.run(harness.run(
        {"instruction": "pick up the bowl", "benchmark": "libero", "suite": "libero_object", "task_id": 6}
    ))
    trace = list(jsonl(harness.trace))
    assert host.executed.count("task_verification") == 1
    assert any(e.get("node") == "completion" for e in trace) == (not official_only)
    if recovery_required:
        assert "execute_policy" not in host.executed
        assert result["finish_reason"] == "decision_deferred"
        assert not any(e["event"] == "verification_handoff" for e in trace)
    else:
        assert host.executed == ["task_verification", "execute_policy"]
        assert result["finish_reason"] == "verified_success"
        assert sum(e["event"] == "verification_handoff" for e in trace) == 1
