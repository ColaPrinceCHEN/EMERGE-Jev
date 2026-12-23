import asyncio
import json
import sys
import threading
from contextlib import contextmanager
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest

from emerge_jev.decision.backend import HTTPDecisionBackend
from emerge_jev.decision.harness import HarnessConfig
from emerge_jev.io import jsonl, read_json, write_json
from emerge_jev.jevlocal.schema import Decision
from emerge_jev.jevlocal.server import make_server

EMERGE = Path(__file__).resolve().parents[1]/"third_party/EMERGE-Policy"
sys.path.insert(0, str(EMERGE))


class FixtureNetwork:
    config = SimpleNamespace(checkpoint=None, model_path="scripted-test-fixture")

    def protocol(self):
        return {"fixture": True}

    def predict(self, decision):
        legal = [c.id for c in decision.candidates if c.legal]
        choice = "execute_policy" if "execute_policy" in legal else "false" if "false" in legal else legal[0]
        return {"choice":choice, "probabilities":{c.id:float(c.id == choice) for c in decision.candidates}}


@contextmanager
def serving(net):
    server = make_server(net, port=0)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}"
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def test_real_http_and_systemone_wire():
    with serving(FixtureNetwork()) as url:
        decision = Decision.from_dict({"type":"binary","state":{},"question":"done?"})
        result = asyncio.run(HTTPDecisionBackend(url).predict(decision))
        assert result["choice"] == "false"
        with httpx.Client(base_url=url, trust_env=False) as client:
            response = client.post("/v1/systemone", json={"state":{},"questions":{
                "done":{"type":"noul","instructions":"Done?"},
                "next":{"type":"choice","instructions":"Next?","criteria":{"a":None,"b":"B"}},
                "level":{"type":"score","instructions":"Level?","criteria":["low","medium","high"]}}})
            assert response.status_code == 200
            answers = response.json()["answers"]
            assert answers["done"] == {"type":"noul","noul":0.}
            assert answers["next"]["choice"] == "a"
            assert answers["level"]["score"] == 0
            assert client.post("/decide", json={}).status_code == 400


def test_decision_client_retains_context_error_for_trace():
    class OverBudget(FixtureNetwork):
        def predict(self, decision):
            raise ValueError("input plus reserved output exceeds context limit 2048")

    with serving(OverBudget()) as url:
        decision = Decision.from_dict({"type": "binary", "state": {}, "question": "done?"})
        with pytest.raises(httpx.HTTPStatusError, match="HTTP 400: .*context limit 2048") as exc:
            asyncio.run(HTTPDecisionBackend(url).predict(decision))
        assert exc.value.response.status_code == 400


def test_actual_emerge_runtime_uses_bound_tool_and_no_provider(tmp_path, monkeypatch):
    import Emerge.agent.loop as loop
    import Emerge.providers.factory as factory
    from Emerge.base import Tool
    from Emerge.runtime.protocol import RunRequest
    from Emerge.runtime.service import AgentRuntime, build_agent
    from emerge_jev.integration.emerge import install_hooks

    old_loop, old_factory = loop.AgentLoop, factory.create_provider
    workspace = tmp_path/"workspace"
    workspace.mkdir()
    write_json(workspace/"ROBOT_STATE.md", {"robots":{"libero_mujoco":{"success":False,"position":0}}})
    write_json(workspace/"DECISION_TASK.json", {"episode_id":"e", "benchmark":"libero", "instruction":"open drawer"})
    config = tmp_path/"agent.json"
    write_json(config, {})
    calls = []

    def forbidden_provider(*args, **kwargs):
        raise AssertionError("active local loop unexpectedly created a generative provider")

    monkeypatch.setattr(factory,"create_provider",forbidden_provider)
    with serving(FixtureNetwork()) as url:
        decision_config = tmp_path/"decision.json"
        write_json(decision_config, asdict(HarnessConfig(endpoint=url)))
        install_hooks(decision_config)

        def build(config):
            owner = build_agent(config)
            schema = owner.tools.get("execute_robot_action").parameters

            class RobotFixture(Tool):
                name = "execute_robot_action"
                description = "Fixture action, no simulator"
                parameters = schema

                async def execute(self, **kwargs):
                    calls.append(kwargs)
                    write_json(workspace/"ROBOT_STATE.md", {"robots":{"libero_mujoco":{"success":True,"position":1}}},overwrite=True)
                    return json.dumps({"status":"success","actual_success":True})

                async def cancel_active(self, reason, timeout):
                    return {"acknowledged":True,"action_ids":[]}

            owner.tools.register(RobotFixture())
            return owner

        try:
            result = asyncio.run(AgentRuntime(agent_factory=build).run(
                RunRequest(message="open drawer", workspace=str(workspace), config=str(config), timeout_s=20),
                output_dir=tmp_path/"run"))
        finally:
            loop.AgentLoop, factory.create_provider = old_loop, old_factory
    assert result.run_status == "completed", result
    assert result.finish_reason == "verified_success", result
    assert len(calls) == 1 and calls[0]["parameters"] == {"instruction":"open drawer","step":32}
    trace = list(jsonl(workspace/"artifacts/decisions/trace.jsonl"))
    assert all("actual_success" not in json.dumps(e["input"]) for e in trace if e["event"] == "decision")


def test_benchmark_context_child_injection_and_identity(tmp_path):
    from emerge_jev.benchmarks.context import bind_evaluation_identity
    from emerge_jev.benchmarks.libero_series import patch_common
    calls = []
    process = SimpleNamespace(Popen=lambda command, **kwargs: calls.append((command,kwargs)))
    base = SimpleNamespace(REPO_ROOT=EMERGE, subprocess=process,
                           _prepare_workspace=lambda workspace,spec: workspace.mkdir(),
                           _check_model_services=lambda *args: {})
    config = tmp_path/"harness.json"
    write_json(config, asdict(HarnessConfig()))
    patch_common(base, config, "libero-plus")
    workspace = tmp_path/"workspace"
    base._prepare_workspace(workspace,{"key":"e","instruction":"open drawer","suite":"goal","task_id":0,
                                       "trial":0,"seed":42,"initial_state":[99],"bddl_file":"hidden"})
    assert "initial_state" not in read_json(workspace/"DECISION_TASK.json")
    base.subprocess.Popen(["python","-m","Emerge.cli.headless","--request","r.json"],env={})
    assert calls[0][0][2] == "emerge_jev.integration.headless"
    assert calls[0][0][-2:] == ["--decision-config",str(config)]
    assert "EMERGE-Policy" in calls[0][1]["env"]["PYTHONPATH"]
    bind_evaluation_identity(tmp_path/"out", {"mode":"active"})
    with pytest.raises(ValueError,match="different"):
        bind_evaluation_identity(tmp_path/"out", {"mode":"shadow"})

