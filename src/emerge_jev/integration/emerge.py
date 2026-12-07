import json
import os
from dataclasses import replace
from pathlib import Path
from uuid import uuid4

from ..decision.backend import HTTPDecisionBackend
from ..decision.harness import DecisionHarness, HarnessConfig
from ..decision.state import BoundAction, read_snapshot
from ..io import read_json


class EmergeHost:
    def __init__(self, owner, config, messages):
        self.owner, self.config, self.messages = owner, config, messages

    def snapshot(self):
        return read_snapshot(self.owner.workspace)

    def phase_instruction(self, task):
        plan = Path(self.owner.workspace)/"DECISION_PLAN.json"
        return (read_json(plan) if plan.exists() else {}).get("phase_instruction", task.get("phase_instruction",task["instruction"]))

    def actions(self, task, snapshot):
        owner, cfg = self.owner, self.config
        phase = self.phase_instruction(task)
        plan = Path(owner.workspace)/"DECISION_PLAN.json"
        custom = read_json(plan) if plan.exists() else {}
        phase = custom.get("phase_instruction", phase)
        actions = [BoundAction("observe", "Read the latest robot state", "read_file", {"path": "ROBOT_STATE.md"})]
        for name in ("object_location", "task_verification"):
            if name in owner.subagent_registry.names:
                actions.append(BoundAction(name, f"Delegate to {name}", "delegate_subagent",
                                           {"agent_name": name, "task": f"Task: {task['instruction']}\nCurrent phase: {phase}"}))
        if owner.tools.get("execute_robot_action"):
            backend = os.getenv("EMERGE_POLICY_BACKEND", cfg.policy_backend)
            if backend not in ("vla", "wam"):
                raise ValueError("EMERGE_POLICY_BACKEND must be vla/wam")
            params = {"instruction" if backend == "vla" else "phase_instruction": phase, "step": cfg.chunk_steps}
            actions.append(BoundAction("execute_policy", "Execute a bounded policy chunk", "execute_robot_action",
                                       {"action_type": backend+"_execute", "parameters": params,
                                        "reasoning": "Selected from the local decision harness bound menu"}))
        actions.extend(BoundAction(**a) for a in custom.get("actions", []))
        for a in actions:
            tool = owner.tools.get(a.tool)
            if tool is None:
                raise ValueError(f"unregistered bound tool: {a.tool}")
            errors = tool.validate_params(a.arguments)
            if errors:
                raise ValueError(f"invalid bound request {a.id}: {errors}")
        return actions

    async def execute(self, action):
        key = uuid4().hex
        call = {"id": key, "type": "function", "function": {"name": action.tool, "arguments": json.dumps(action.arguments)}}
        self.messages = self.owner.context.add_assistant_message(self.messages, "Local bound decision", [call])
        self.owner._emit("tool.started", {"tool_call_id": key, "tool": action.tool, "arguments": action.arguments})
        tool = self.owner.tools.get("execute_robot_action")
        if action.tool == "execute_robot_action" and tool:
            tool.on_event = self.owner._emit
        result = await self.owner.tools.execute(action.tool, action.arguments)
        self.messages = self.owner.context.add_tool_result(self.messages, key, action.tool, result)
        failed = isinstance(result, str) and result.startswith("Error")
        self.owner._emit("tool.failed" if failed else "tool.completed",
                         {"tool_call_id": key, "tool": action.tool, "result": str(result)[:16000]})
        return result

    async def plan(self, decision, actions):
        legal = [a.id for a in actions if a.legal]
        schema = {"type":"function", "function":{
            "name":"select_bound_action", "description":"Select one existing legal bound request",
            "parameters":{"type":"object", "properties":{"choice":{"type":"string", "enum":legal}},
                          "required":["choice"], "additionalProperties":False}}}
        response = await self.owner.provider.chat_with_retry(
            messages=[{"role":"system", "content":"Select one supplied legal action binding. Call select_bound_action. Completion claims are not accepted."},
                      {"role":"user", "content":json.dumps(decision.to_dict(), ensure_ascii=False)}],
            tools=[schema], model=self.owner.model)
        calls = [call for call in response.tool_calls if call.name == "select_bound_action"]
        choice = calls[0].arguments.get("choice") if len(calls) == 1 else None
        return {"choice":choice, "usage":response.usage, "finish_reason":response.finish_reason}


def install_hooks(config_path):
    """Call once BEFORE starting EMERGE headless or importing a benchmark main.

    Patches classes/factories in this process only. No reference source files are changed.
    """
    import Emerge.agent.loop as loop_module
    import Emerge.providers.factory as factory
    from Emerge.config.schema import VisualMonitorConfig

    payload = read_json(config_path)
    specialists = payload.pop("specialists", {})
    cfg = HarnessConfig(**payload)
    if getattr(loop_module.AgentLoop, "_emerge_jev_extension", False):
        raise RuntimeError("EMERGE hooks are already installed in this process")
    original_class, original_factory = loop_module.AgentLoop, factory.create_provider

    class DeferredProvider:
        def __init__(self, config, model=None):
            self.config, self.default_model = config, model or config.agents.defaults.model
            self._provider = None

        def get_default_model(self):
            return self.default_model

        async def aclose(self):
            if self._provider is not None:
                await self._provider.aclose()

        def __getattr__(self, name):
            if self._provider is None:
                self._provider = original_factory(self.config, model=self.default_model)
            return getattr(self._provider, name)

    class JevAgentLoop(original_class):
        _emerge_jev_extension = True

        def __init__(self, *args, **kwargs):
            if cfg.mode == "active":
                kwargs["visual_monitor_config"] = VisualMonitorConfig(enabled=False)
            super().__init__(*args, **kwargs)
            if cfg.mode == "active":
                async def no_consolidation(*args, **kwargs):
                    return None
                self.memory_consolidator.maybe_consolidate_by_tokens = no_consolidation
            if specialists:
                from .services import replace_specialists
                replace_specialists(self, specialists)

        async def _run_agent_loop(self, initial_messages, on_progress=None):
            task_path = Path(self.workspace)/"DECISION_TASK.json"
            if task_path.exists():
                task = read_json(task_path)
            else:
                text = next((m["content"] for m in reversed(initial_messages) if m["role"] == "user"), "")
                if not isinstance(text, str):
                    raise ValueError("interactive Jev mode requires a text task or DECISION_TASK.json")
                task = {"instruction": text, "episode_id": uuid4().hex}
            runtime_cfg = replace(cfg, max_iterations=min(cfg.max_iterations, self.max_iterations))
            host = EmergeHost(self, runtime_cfg, initial_messages)
            harness = DecisionHarness(host, HTTPDecisionBackend(cfg.endpoint, cfg.timeout), runtime_cfg, self.workspace, run_id=self.run_id)
            if cfg.mode == "shadow":
                harness.begin(task)
                execute = self.tools.execute
                async def with_advice(name, arguments):
                    await harness.shadow()
                    result = await execute(name, arguments)
                    from ..decision.state import observable
                    harness.history.append({"tool": name, "result": str(observable(result))[:2000]})
                    return result
                self.tools.execute = with_advice
                try:
                    return await super()._run_agent_loop(initial_messages, on_progress)
                finally:
                    self.tools.execute = execute
            result = await harness.run(task)
            self.last_run_info.update({k:v for k,v in result.items() if k != "tools_used"})
            text = ("Task completion confirmed by independent evidence." if result["finish_reason"] == "verified_success"
                    else "Decision deferred; task completion has not been confirmed.")
            host.messages = self.context.add_assistant_message(host.messages, text)
            return text, result["tools_used"], host.messages

    loop_module.AgentLoop = JevAgentLoop
    factory.create_provider = lambda config, model=None: DeferredProvider(config, model)
    return cfg

