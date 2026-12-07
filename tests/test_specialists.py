import asyncio
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import httpx

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"third_party/EMERGE-Policy"))


def test_specialist_protocol_preserves_task_and_outcome(tmp_path, monkeypatch):
    from Emerge.subagents import SubagentRegistry, SubagentTask, TextContent
    from emerge_jev.integration.services import replace_specialists

    received = []
    def handle(request):
        received.append(json.loads(request.content))
        return httpx.Response(200,json={"status":"success","summary":"Verified", "output":{"outcome":"achieved"}})
    original = httpx.AsyncClient
    monkeypatch.setattr(httpx,"AsyncClient",lambda **kwargs: original(transport=httpx.MockTransport(handle),**kwargs))
    owner = SimpleNamespace(workspace=tmp_path, model="fixture", provider=object(), subagent_registry=SubagentRegistry())
    replace_specialists(owner,{"task_verification":{"endpoint":"http://local-fixture/verify"}})
    task = SubagentTask(content=(TextContent("check drawer"),))
    result = asyncio.run(owner.subagent_registry.run("task_verification",task))
    assert result.status.value == "success"
    assert result.output["outcome"] == "achieved"
    assert received[0]["task"]["task_id"] == task.task_id
    assert received[0]["schema_version"] == "Emerge.specialist_request.v1"
    assert received[0]["observation_manifest"].endswith("artifacts/observations/observation.json")
