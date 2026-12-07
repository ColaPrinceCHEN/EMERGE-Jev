from dataclasses import asdict
from pathlib import Path

import httpx


def replace_specialists(owner, configs):
    from Emerge.subagents import BaseSubagent, SubagentResult

    class ServiceSubagent(BaseSubagent):
        def __init__(self, name, config):
            self.service_config = config
            super().__init__(name=name, description=config.get("description", f"Local {name} service"),
                             system_prompt="Local specialist service", provider=owner.provider, model=owner.model)

        async def _run(self, task):
            request = {"schema_version": "Emerge.specialist_request.v1", "agent_name": self.name,
                       "task": asdict(task), "workspace": str(Path(owner.workspace).resolve()),
                       "observation_manifest": str(Path(owner.workspace).resolve()/"artifacts/observations/observation.json")}
            try:
                async with httpx.AsyncClient(timeout=self.service_config.get("timeout",30), trust_env=False) as client:
                    response = await client.post(self.service_config["endpoint"], json=request)
                    response.raise_for_status()
                    result = response.json()
                if result.get("status") != "success":
                    return SubagentResult.failure(task, self.name, result.get("error") or "specialist returned non-success")
                return SubagentResult.success(task, self.name, result.get("summary", "Specialist completed"), output=result.get("output"))
            except (httpx.HTTPError, ValueError, KeyError, TypeError, AttributeError) as exc:
                return SubagentResult.failure(task, self.name, f"Local specialist service failed: {exc}")

    for name, config in configs.items():
        if not config.get("endpoint"):
            raise ValueError(f"specialist {name} requires an endpoint")
        owner.subagent_registry.unregister(name)
        owner.subagent_registry.register(ServiceSubagent(name, config))

