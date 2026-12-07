import asyncio
import json

import pytest

from emerge_jev.decision.harness import DecisionHarness, HarnessConfig
from emerge_jev.decision.state import BoundAction, observable, version
from emerge_jev.io import jsonl, write_jsonl
from emerge_jev.jevlocal.data import assert_disjoint, export_annotations, read_rows, split_dataset
from emerge_jev.jevlocal.schema import Decision, target_values, validate_prediction


def row(eid="e1"):
    return {"uid": eid+":d", "episode_id": eid, "node": "completion", "state": {},
            "question": "Done?", "type": "binary", "label": "false"}


def test_data_separation_and_explicit_annotations(tmp_path):
    source = tmp_path/"all.jsonl"
    write_jsonl(source, [row(f"e{i}") for i in range(8)])
    split_dataset(source, tmp_path/"splits")
    train, dev, test = [read_rows(tmp_path/"splits"/f"{s}.jsonl") for s in ("train","dev","test")]
    assert_disjoint(train, dev)
    assert_disjoint(train, test)
    with pytest.raises(ValueError, match="overlap"):
        assert_disjoint(train, train)
    trace = tmp_path/"trace.jsonl"
    write_jsonl(trace, [{"event": "decision", "decision_id": "d", "episode_id": "e", "node": "completion",
                        "input": {"state": {}, "question": "done?", "type": "binary"},
                        "prediction": {"choice": "true"}}])
    with pytest.raises(ValueError, match="explicit annotations"):
        export_annotations(trace, tmp_path/"unlabeled.jsonl")
    annotations = tmp_path/"annotations.jsonl"
    write_jsonl(annotations, [{"decision_id": "d", "label": "false", "source": "expert"}])
    export_annotations(trace, tmp_path/"labeled.jsonl", annotations)
    assert read_rows(tmp_path/"labeled.jsonl")[0]["label"] == "false"


def test_illegal_targets_and_prediction_validation():
    d = Decision.from_dict({"state": {}, "question": "next?", "candidates": [
        {"id":"a", "description":"A"}, {"id":"b", "description":"B", "legal":False}]})
    with pytest.raises(ValueError, match="illegal"):
        target_values({"label":"b"}, d)
    for p in ({"a":.8,"b":.2}, {"a":float("nan"),"b":0}, {"a":1}):
        with pytest.raises(ValueError):
            validate_prediction(d, {"choice":"a", "probabilities":p})


class Host:
    def __init__(self):
        self.state = {"robots": [{"success": False, "position":0}]}
        self.executions = []

    def snapshot(self):
        return json.loads(json.dumps(self.state))

    def actions(self, task, state):
        return [BoundAction("observe", "Read state", "read_file", {}),
                BoundAction("execute_policy", "Execute chunk", "execute_robot_action", {})]

    async def execute(self, action):
        self.executions.append(action.id)
        self.state["robots"][0]["success"] = True
        return {"success": True, "result": "chunk finished"}


class Backend:
    def __init__(self, confidence=1., mutate=None):
        self.confidence, self.mutate = confidence, mutate

    async def predict(self, decision):
        ids = [c.id for c in decision.candidates]
        choice = "execute_policy" if "execute_policy" in ids else "false"
        if "execute_policy" in ids and self.mutate:
            self.mutate()
        p = {c.id: 0. for c in decision.candidates}
        legal = [c.id for c in decision.candidates if c.legal]
        p[choice] = self.confidence
        other = next(i for i in legal if i != choice)
        p[other] = 1-self.confidence
        return {"choice":choice, "probabilities":p}


def test_harness_closed_loop_and_oracle_filter(tmp_path):
    host = Host()
    harness = DecisionHarness(host, Backend(), HarnessConfig(), tmp_path)
    result = asyncio.run(harness.run({"instruction":"open drawer", "episode_id":"e"}))
    assert result["finish_reason"] == "verified_success"
    assert host.executions == ["execute_policy"]
    events = list(jsonl(harness.trace))
    for event in events:
        if event["event"] == "decision":
            assert "success" not in json.dumps(event["input"])
    labels = [e["label"] for e in events if e["event"] == "annotation"]
    assert labels == ["false", "true"]


def test_low_confidence_never_executes(tmp_path):
    host = Host()
    h = DecisionHarness(host, Backend(.6), HarnessConfig(), tmp_path)
    assert asyncio.run(h.run({"instruction":"open drawer"}))["finish_reason"] == "decision_deferred"
    assert not host.executions


def test_stale_state_rejected_and_timestamps_ignored(tmp_path):
    host = Host()
    def mutate():
        host.state["robots"][0]["position"] += 1
    h = DecisionHarness(host, Backend(mutate=mutate), HarnessConfig(max_iterations=2), tmp_path)
    asyncio.run(h.run({"instruction":"open drawer"}))
    assert not host.executions
    assert len([e for e in jsonl(h.trace) if e["event"] == "stale_decision"]) == 2
    assert version({"x":1,"updated_at":0}) == version({"x":1,"updated_at":99})


def test_nested_feedback_is_filtered_before_truncation():
    feedback = "details\n```json\n"+json.dumps({"success":True, "nested":{"bddl_file":"hidden", "visible":1}})+"\n```"
    assert "success" not in observable(feedback)
    assert "bddl_file" not in observable(feedback)

