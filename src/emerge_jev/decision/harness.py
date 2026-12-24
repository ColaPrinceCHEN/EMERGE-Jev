import asyncio
import json
import math
import time
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from uuid import uuid4

from ..jevlocal.schema import Candidate, Decision, validate_prediction
from .pro import pro_state
from .state import observable, terminal_status, version


@dataclass
class HarnessConfig:
    mode: str = "active"
    endpoint: str = "http://127.0.0.1:8231"
    timeout: float = 60
    completion_threshold: float = .95
    recovery_threshold: float = .8
    acceptance_threshold: float = .8
    max_iterations: int = 40
    max_observation_repeats: int = 3
    chunk_steps: int = 32
    policy_backend: str = "vla"
    planner_on_low_confidence: bool = False
    max_localization_attempts: int | None = None
    libero_diagnostic: str | None = None
    libero_eval_guard: bool = False
    libero_official_completion: bool = False
    pro_recheck: bool = False
    pro_v2: bool = False
    pro_training_tool: str | None = None

    def __post_init__(self):
        if self.mode not in ("active", "shadow") or self.policy_backend not in ("vla", "wam"):
            raise ValueError("invalid harness mode/backend")
        for value in (self.completion_threshold, self.recovery_threshold, self.acceptance_threshold):
            if not math.isfinite(value) or not 0 <= value <= 1:
                raise ValueError("thresholds must be in [0,1]")
        if min(self.max_iterations, self.max_observation_repeats, self.chunk_steps, self.timeout) <= 0:
            raise ValueError("harness budgets must be positive")
        if self.max_localization_attempts is not None and self.max_localization_attempts < 1:
            raise ValueError("localization attempts must be positive")
        if self.libero_diagnostic not in (None, "policy_probe", "collect_transitions"):
            raise ValueError("unknown LIBERO diagnostic")
        if self.libero_diagnostic and (self.mode != "active" or self.policy_backend != "vla"):
            raise ValueError("LIBERO diagnostics require active mode and VLA")
        if (self.libero_eval_guard or self.libero_official_completion) and (
                self.mode != "active" or self.policy_backend != "vla" or self.libero_diagnostic):
            raise ValueError("LIBERO evaluation options require active VLA mode")


def localization_outcome(result):
    if isinstance(result, str):
        try:
            result = json.loads(result)
        except ValueError:
            return "error"
    if not isinstance(result, dict) or result.get("status") != "success":
        return "error"
    output = result.get("output")
    objects = output.get("objects") if isinstance(output, dict) else None
    if not isinstance(objects, list):
        return "error"
    if any(isinstance(obj, dict) and obj.get("found") is True for obj in objects):
        return "found"
    if all(isinstance(obj, dict) and obj.get("found") is False for obj in objects):
        return "not_found"
    return "error"


class DecisionHarness:
    """host supplies snapshot(), actions(task, state), async execute(action).

    The host retains control of real tools, controller cancellation and leases.
    The model never supplies executable tool arguments.
    """
    def __init__(self, host, backend, config, workspace, run_id=None):
        self.host, self.backend, self.config = host, backend, config
        self.external_run_id = run_id
        self.trace = Path(workspace)/"artifacts/decisions/trace.jsonl"

    def record(self, event, **values):
        self.trace.parent.mkdir(parents=True, exist_ok=True)
        payload = {"event": event, "episode_id": self.task["episode_id"], "run_id": self.run_id,
                   "timestamp": time.time(), **values}
        with self.trace.open("a", encoding="utf-8") as f:
            f.write(json.dumps(payload, ensure_ascii=False, allow_nan=False, default=str)+"\n")

    def begin(self, task):
        self.task = {"benchmark": "interactive", **task}
        if not isinstance(self.task.get("instruction"), str) or not self.task["instruction"].strip():
            raise ValueError("task needs an instruction")
        guarded = self.config.libero_eval_guard or self.config.libero_official_completion
        benchmarks = ("libero", "libero-pro", "libero-plus") if guarded else ("libero",)
        if (guarded or self.config.libero_diagnostic) and (self.task["benchmark"] not in benchmarks
                or type(self.task.get("task_id")) is not int or not self.task.get("suite")):
            raise ValueError("these policies are restricted to LIBERO benchmark episodes with task metadata")
        if (self.config.pro_v2 or self.config.pro_recheck) and (
                self.task["benchmark"] != "libero-pro" or not self.config.libero_eval_guard):
            raise ValueError("PRO options require guarded PRO evaluation")
        if self.config.pro_training_tool and (
                self.config.pro_training_tool not in ("object_location", "task_verification")
                or not self.config.pro_v2 or self.task.get("trial") not in range(11, 16)):
            raise ValueError("Tool capture is restricted to PRO V2 training scenes")
        self.rechecked = set()
        self.task.setdefault("episode_id", uuid4().hex)
        self.run_id, self.history = self.external_run_id or uuid4().hex, []
        self.usage = {}
        self.verified_version, self.repeats = None, 0
        self.verification_attempt, self.verification_handoff = None, None
        self.localization_key, self.localization_attempts, self.location = None, 0, None
        self.record("run_started", task=observable(self.task), config=asdict(self.config))

    async def ask(self, node, decision):
        key = uuid4().hex
        try:
            if self.config.libero_diagnostic:
                raw = self.diagnostic_prediction(node, decision)
            else:
                raw = await self.backend.predict(decision)
            prediction = validate_prediction(decision, raw)
        except Exception as exc:
            self.record("decision_error", node=node, error=str(exc))
            raise
        self.record("decision", decision_id=key, node=node, input=decision.to_dict(), prediction=prediction)
        return key, prediction

    def diagnostic_prediction(self, node, decision):
        if node == "completion":
            choice = "false"
        elif node == "recovery":
            choice = "true" if self.location in ("not_found", "error") else "false"
        elif self.config.libero_diagnostic == "policy_probe" or self.location == "found":
            choice = "execute_policy"
        elif self.location is None:
            choice = "object_location"
        else:
            choice = "observe"
        if not any(c.id == choice and c.legal for c in decision.candidates):
            raise ValueError(f"diagnostic action is unavailable: {choice}")
        return {"choice": choice, "probabilities": {c.id: float(c.id == choice) for c in decision.candidates},
                "source": self.config.libero_diagnostic}

    def context(self):
        snapshot = self.host.snapshot()
        phase = (self.host.phase_instruction(self.task) if hasattr(self.host, "phase_instruction")
                 else self.task.get("phase_instruction", self.task["instruction"]))
        state = {"instruction": self.task["instruction"], "benchmark": self.task["benchmark"],
                 "phase_instruction": phase,
                 "robot": observable(snapshot), "state_version": version(snapshot),
                 "recent_history": self.history[-4:]}
        if self.config.pro_v2:
            state.update(suite=self.task["suite"], task_id=self.task["task_id"])
            state = pro_state(state)
        return snapshot, state

    def current_version(self, snapshot):
        if self.config.pro_v2:
            return pro_state({"robot": snapshot, "recent_history": []})["state_version"]
        return version(snapshot)

    async def suggestions(self):
        snapshot, state = self.context()
        binary = (Candidate("true", "Yes"), Candidate("false", "No"))
        truth = terminal_status(snapshot)
        recovery_query = Decision(state, "Should we observe, verify or recover before executing more robot motion?", binary)
        if self.config.libero_official_completion and truth is not None:
            if truth:
                return snapshot, state, None, [], None
            # The LIBERO evaluator supplies completion. Recovery and action choice still see only observations.
            done = {"choice": "false", "probabilities": {"true": 0.0, "false": 1.0}}
            _, recovery = await self.ask("recovery", recovery_query)
        else:
            (done_id, done), (_, recovery) = await asyncio.gather(
                self.ask("completion", Decision(state, "Is the entire task complete, based on current observable evidence?", binary)),
                self.ask("recovery", recovery_query))
            if truth is not None:
                self.record("annotation", decision_id=done_id, label=str(truth).lower(), source="official_success")
        actions = self.host.actions(self.task, snapshot)
        inhibit = (done["probabilities"]["true"] >= self.config.completion_threshold or
                   recovery["probabilities"]["true"] >= self.config.recovery_threshold)
        if inhibit:
            actions = [replace(a, legal=False) if a.tool == "execute_robot_action" else a for a in actions]
        key = state["phase_instruction"], state["state_version"]
        limit = self.config.max_localization_attempts
        if limit is not None and self.localization_key == key and (self.location == "found"
                or self.localization_attempts >= limit):
            blocked_ids = ["object_location"]
            if (self.location == "found" and not inhibit
                    and done["choice"] == recovery["choice"] == "false"):
                # Both gates already agreed to proceed from this localized state.
                # A completion check becomes eligible again if either gate requests it.
                blocked_ids.append("task_verification")
            actions = [replace(a, legal=False) if a.id in blocked_ids else a for a in actions]
            self.record("localization_guard", state_version=state["state_version"], outcome=self.location,
                        attempts=self.localization_attempts, blocked_actions=blocked_ids)
        if self.verification_attempt is not None:
            checked_key, checked_action, outcome = self.verification_attempt
            if key == checked_key and any(a.id == checked_action and a.legal for a in actions):
                actions = [replace(a, legal=False) if a.id == checked_action else a for a in actions]
                self.record("verification_guard", state_version=state["state_version"],
                            outcome=outcome, blocked_actions=[checked_action])
        if self.config.pro_training_tool and not self.history:
            # Diagnostic collection restricts the initial menu to a non-motion tool.
            name = self.config.pro_training_tool
            actions = [replace(a, legal=False) if a.id != name or a.tool != "delegate_subagent"
                       or a.arguments.get("agent_name") != name else a for a in actions]
        if self.config.pro_recheck:
            actions = [replace(a, legal=False) if (key, a.id) in self.rechecked else a for a in actions]
        decision = Decision(state, "Which bound request should execute next?", tuple(a.candidate() for a in actions))
        return snapshot, state, done, actions, decision

    async def shadow(self):
        _, _, _, _, decision = await self.suggestions()
        await self.ask("skill_selection", decision)

    async def run(self, task):
        self.begin(task)
        if self.config.mode == "shadow":
            await self.shadow()
            return {"finish_reason":"shadow_observation", "iterations":1, "tools_used":[], "usage":{}}
        used = []
        for iteration in range(1, self.config.max_iterations+1):
            snapshot, state, done, actions, decision = await self.suggestions()
            latest_version = self.current_version(self.host.snapshot())
            if latest_version != state["state_version"]:
                self.record("stale_decision", expected=state["state_version"], actual=latest_version)
                continue
            truth = terminal_status(snapshot)
            verified = (truth is None and self.verified_version == state["state_version"] and
                        done["probabilities"]["true"] >= self.config.completion_threshold)
            if truth is True or verified:
                self.record("terminal", reason="verified_success", evidence="official_success" if truth else "independent_verifier")
                return {"finish_reason": "verified_success", "iterations": iteration, "tools_used": used, "usage": self.usage}
            if self.repeats >= self.config.max_observation_repeats:
                return self.halt("repeated_observation", iteration, used)
            observation = state["phase_instruction"], state["state_version"]
            legal = {a.id: a for a in actions if a.legal}
            handoff = (not (self.config.pro_recheck or self.config.pro_v2) and self.config.libero_eval_guard
                       and truth is False and self.verification_attempt is not None
                       and self.verification_attempt[0] == observation and self.verification_handoff != observation
                       and "execute_policy" in legal and legal.keys() <= {"observe", "execute_policy"})
            if handoff:
                action = legal["execute_policy"]
            else:
                _, prediction = await self.ask("skill_selection", decision)
                if prediction["confidence"] < self.config.acceptance_threshold:
                    if self.config.pro_recheck:
                        tools = [k for k in ("object_location", "task_verification")
                                 if k in legal and legal[k].tool == "delegate_subagent"
                                 and legal[k].arguments.get("agent_name") == k]
                        if not tools:
                            return self.halt("low_confidence", iteration, used)
                        action = legal[max(tools, key=prediction["probabilities"].get)]
                        self.record("pro_recheck", action=action.id, confidence=prediction["confidence"])
                    elif not self.config.planner_on_low_confidence:
                        return self.halt("low_confidence", iteration, used)
                    else:
                        plan = await self.host.plan(decision, actions)
                        self.record("planner", **plan)
                        for key,value in plan.get("usage", {}).items():
                            self.usage[key] = self.usage.get(key, 0)+value
                        action = next((a for a in legal.values() if a.id == plan.get("choice")), None)
                        if action is None:
                            return self.halt("planner_did_not_select_legal_binding", iteration, used)
                else:
                    action = legal[prediction["choice"]]
            before = self.current_version(self.host.snapshot())
            if before != state["state_version"]:
                self.record("stale_decision", selected=action.id, expected=state["state_version"], actual=before)
                continue
            if handoff:
                self.verification_handoff = observation
                self.record("verification_handoff", state_version=before, action=action.id,
                            outcome=self.verification_attempt[2])
            if self.config.pro_recheck and action.id in ("object_location", "task_verification"):
                self.rechecked.add((observation, action.id))
            started = time.perf_counter()
            if action.tool == "execute_robot_action":
                self.verified_version = None
            try:
                result = await self.host.execute(action)
            except asyncio.CancelledError:
                self.record("action_cancelled", action=asdict(action))
                raise
            except Exception as exc:
                self.record("action_error", action=asdict(action), error=str(exc))
                raise
            after_snapshot = self.host.snapshot()
            after = self.current_version(after_snapshot)
            parsed = result
            if isinstance(result, str):
                try:
                    parsed = json.loads(result)
                except ValueError:
                    pass
            failed = (isinstance(result, str) and result.startswith("Error")) or (isinstance(parsed, dict) and parsed.get("status") in ("failed", "blocked", "timed_out", "cancelled"))
            if before != after:
                self.verification_attempt, self.verification_handoff = None, None
            verification = None
            if action.tool == "delegate_subagent" and action.arguments.get("agent_name") == "task_verification":
                if isinstance(parsed, dict) and parsed.get("status") == "success" and isinstance(parsed.get("output"), dict):
                    verification = parsed["output"].get("outcome")
                if before == after:
                    if verification == "achieved":
                        self.verified_version = after
                    elif verification == "not_achieved":
                        self.verified_version = None
                    if verification == "not_achieved" or self.config.libero_eval_guard:
                        key = state["phase_instruction"], after
                        self.verification_attempt = key, action.id, verification or "error"
            self.record("action", action=asdict(action), result=result, failed=failed, before=before, after=after,
                        latency_s=time.perf_counter()-started, actual_success=terminal_status(after_snapshot))
            cleaned = observable(result)
            feedback = {"action": action.id, "result": str(cleaned)[:2000], "failed": failed}
            if verification in ("achieved", "not_achieved", "uncertain"):
                feedback["verification_outcome"] = verification
            if action.id == "object_location" and (self.config.max_localization_attempts is not None
                    or self.config.libero_diagnostic):
                key = state["phase_instruction"], before
                self.localization_attempts = self.localization_attempts + 1 if self.localization_key == key else 1
                self.localization_key = key
                self.location = localization_outcome(result)
                feedback["location_outcome"] = self.location
            self.history.append(feedback)
            used.append(action.tool)
            if self.config.pro_training_tool and action.tool == "execute_robot_action":
                return self.halt("training_transition_captured", iteration, used)
            self.repeats = self.repeats+1 if action.id == "observe" else 0
        return self.halt("iteration_budget", self.config.max_iterations, used)

    def halt(self, reason, iterations, used):
        self.record("halted", reason=reason)
        return {"finish_reason": "decision_deferred", "iterations": iterations, "tools_used": used, "usage": self.usage}

