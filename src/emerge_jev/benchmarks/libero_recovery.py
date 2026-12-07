"""Opt-in, simulator-side LIBERO recovery pilot."""

import asyncio
from dataclasses import dataclass
from time import monotonic

from loguru import logger
import numpy as np

from robot.mujoco_simulation.mujuco_env_eval import MujocoEvalEnvManager
from robot.mujoco_simulation.mujoco_actions import MujocoActionController
from robot.mujoco_simulation.pose_utils import PoseUtils
from robot.vla.mujoco_policy_executor import VLAExecutor

from ..decision.backend import HTTPDecisionBackend
from ..jevlocal.schema import Candidate, Decision


@dataclass(frozen=True)
class Disturbance:
    kind: str = "clean"
    duration_steps: int = 14
    occlusion_start: int = 28

    def __post_init__(self):
        if self.kind not in ("clean", "grasp", "occlusion"):
            raise ValueError(f"Unknown disturbance {self.kind}")
        if self.duration_steps < 1 or self.occlusion_start < 1:
            raise ValueError("Disturbance timing must be positive")


class RecoveryEnvironment(MujocoEvalEnvManager):
    """The evaluator injects faults without adding their labels to observations."""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.disturbance = Disturbance(**self.evaluation_config.get("disturbance", {}))
        self._clear_recovery_state()

    def _clear_recovery_state(self):
        self.grasp_start = None
        self.exposed_steps = 0
        self.close_run = 0
        self.gripper_command = -1.0
        self.grasp_entry = None
        self.preclose_opening = None
        self._masked_obs = None

    def _reset_from_official_state(self):
        self._clear_recovery_state()
        return super()._reset_from_official_state()

    @property
    def action_steps(self):
        return self._action_steps

    @property
    def latest_obs(self):
        raw = super().latest_obs
        fault = self.disturbance
        if fault.kind != "occlusion" or not (
            fault.occlusion_start <= self.action_steps < fault.occlusion_start + fault.duration_steps
        ):
            return raw
        if self._masked_obs is None:
            wrist = raw["robot0_eye_in_hand_image"].copy()
            height, width = wrist.shape[:2]
            wrist[height // 4 : 3 * height // 4, width // 4 : 3 * width // 4] = 0
            self._masked_obs = {**raw, "robot0_eye_in_hand_image": wrist}
        return self._masked_obs

    def step(self, action7, *, publish_observation=True):
        if self._latest_done or self._episode_success or (
            self._max_action_steps is not None and self.action_steps >= self._max_action_steps
        ):
            return self._latest_obs, self._latest_reward, True, self._latest_info
        action = np.asarray(action7, dtype=np.float32).reshape(-1)
        if action.size != 7 or not np.all(np.isfinite(action)):
            raise ValueError("LIBERO action must have seven finite controls")
        self._masked_obs = None
        fault = self.disturbance
        closing = action[6] > 0.5
        if closing and self.close_run == 0:
            self.grasp_entry = tuple(value.copy() for value in self.get_eef_pose())
            self.preclose_opening = float(np.abs(self.get_gripper_qpos()).sum())
            if fault.kind == "grasp" and self.grasp_start is None:
                self.grasp_start = self.action_steps
        self.close_run = self.close_run + 1 if closing else 0
        self.gripper_command = float(np.clip(action[6], -1.0, 1.0))
        if fault.kind == "grasp" and closing and (
            self.grasp_start <= self.action_steps < self.grasp_start + fault.duration_steps
        ):
            action = action.copy()
            action[6] = -1.0
            self.exposed_steps += 1
        if fault.kind == "occlusion" and (
            fault.occlusion_start <= self.action_steps < fault.occlusion_start + fault.duration_steps
        ):
            self.exposed_steps += 1
        _, reward, done, info = super().step(action, publish_observation=publish_observation)
        return self.latest_obs, reward, done, info

    def _write_evaluation_status(self, *, ready):
        # This file is owned by the evaluator and lives outside the Agent workspace.
        self._evaluation_metadata["disturbance"] = {
            "kind": self.disturbance.kind,
            "grasp_start_step": self.grasp_start,
            "exposed_steps": self.exposed_steps,
        }
        super()._write_evaluation_status(ready=ready)


def wrist_contrast(obs):
    image = obs["robot0_eye_in_hand_image"]
    height, width = image.shape[:2]
    # Spatial variance per channel avoids treating a uniform colored patch as texture.
    center = image[3 * height // 8 : 5 * height // 8 : 4, 3 * width // 8 : 5 * width // 8 : 4]
    return float(center.std(axis=(0, 1)).mean())


class RecoveryMonitor:
    def __init__(self, replan_steps):
        self.replan_steps = replan_steps
        self.next_check = 0
        self.occluded_chunks = 0

    def assess(self, env):
        if env.action_steps < self.next_check:
            return None
        self.next_check = env.action_steps + self.replan_steps
        position, _ = env.get_eef_pose()
        opening = float(np.abs(env.get_gripper_qpos()).sum())
        contrast = wrist_contrast(env.latest_obs)
        self.occluded_chunks = self.occluded_chunks + 1 if contrast < 4.0 else 0
        anchor = env.grasp_entry
        lift = float(position[2] - anchor[0][2]) if anchor is not None else 0.0
        maximum = float(env.config.get("gripper_max_opening_m", 0.08))
        still_open = anchor is not None and (
            opening > 0.80 * maximum and abs(opening - env.preclose_opening) < 0.003
        )
        retry_legal = (
            anchor is not None and np.linalg.norm(position - anchor[0]) <= 0.07
            and env.close_run >= 3 and lift >= 0.008
            and (still_open or opening < 0.0015)
        )
        if not retry_legal and self.occluded_chunks < 2:
            return None
        return {
            "grasp_failure_evidence": bool(retry_legal),
            "wrist_view_low_contrast_chunks": self.occluded_chunks,
            "wrist_center_contrast": round(contrast, 3),
            "gripper_opening_m": round(opening, 4),
            "consecutive_close_commands": env.close_run,
            "lift_after_closure_m": round(lift, 4),
            "eef_position_m": position.tolist(),
        }

    def cooldown(self, step):
        self.next_check = step + 2 * self.replan_steps
        self.occluded_chunks = 0


class BoundaryClient:
    """Track the natural replan boundary without shortening policy chunks."""

    def __init__(self, client, env, replan_steps, deadline):
        self.client, self.env, self.replan_steps = client, env, replan_steps
        self.deadline = deadline
        self.request_timeout = client._client.timeout
        self.boundary = None

    def health_check(self):
        return self.client.health_check()

    def infer(self, element):
        remaining = self.deadline - monotonic()
        if remaining <= 0:
            raise TimeoutError("LIBERO episode deadline reached")
        self.client._client.timeout = min(self.request_timeout, remaining)
        result = self.client.infer(element)
        size = min(len(result["actions"]), self.replan_steps)
        if size < 1:
            raise ValueError("OpenPI returned an empty action chunk")
        self.boundary = self.env.action_steps + size
        return result

    def close(self):
        self.client.close()


class RecoveryVLA(VLAExecutor):
    def __init__(self, env, *, config, deadline):
        super().__init__(env, config=config)
        self.deadline = deadline

    def _get_client(self):
        client = super()._get_client()
        if not isinstance(client, BoundaryClient):
            self._client = BoundaryClient(client, self._environment, self.replan_steps, self.deadline)
        return self._client


def recovery_choice(mode, evidence, instruction, backend, threshold):
    rule_choice = "retry_grasp" if evidence["grasp_failure_evidence"] else "observe"
    if mode == "rule":
        return rule_choice, None
    candidates = (
        Candidate("execute_policy", "Continue the original task with the policy; let it self-correct."),
        Candidate("observe", "Take a nearby wrist viewpoint, holding the current gripper command."),
        Candidate("retry_grasp", "Open the gripper, return to the recent pre-grasp pose and resume the original policy.",
                  evidence["grasp_failure_evidence"]),
    )
    decision = Decision(
        {"benchmark": "libero", "instruction": instruction, "phase_instruction": instruction,
         "robot": evidence, "recent_history": []},
        "Which bound request should execute next?", candidates,
    )
    prediction = asyncio.run(backend.predict(decision))
    choice = prediction["choice"] if prediction["confidence"] >= threshold else "execute_policy"
    return choice, {"question": decision.to_dict(), "prediction": prediction}


def resolve_target(client, target, env, remaining):
    """Check whether the target category is still visible in the original front view."""
    image = np.ascontiguousarray(env.latest_obs["agentview_image"][::-1, ::-1])
    result = client.infer(
        {"views": [{"name": "agentview", "rgb": image}],
         "targets": [{"object_key": "target", "prompt": target}], "max_instances": 2},
        timeout=min(10.0, remaining),
    )
    detections = result["views"][0]["targets"]
    visible = [item for item in detections if item["found"] and item["confidence"] >= 0.65]
    return len(visible) == 1


def perform_recovery(choice, env, driver, stop):
    controller = MujocoActionController(env, driver.get("motion"), enabled_policy_backends={"vla"})
    if choice == "retry_grasp":
        position, orientation = env.grasp_entry
        released = controller.execute("set_gripper", {"command": "open", "steps": 4}, cancel_check=stop)
        if stop():
            return released
    else:
        position, orientation = env.get_eef_pose()
        # Preserve grip while rotating the wrist 12 degrees from its current view.
        angle = np.deg2rad(6)
        delta = np.array([0.0, np.sin(angle), 0.0, np.cos(angle)])
        orientation = PoseUtils.quaternion_multiply(orientation, delta)
        # The upstream execution controller preserves the last explicit command.
        controller._gripper_command = env.gripper_command
    return controller.execute(
        "move_to_pose",
        {"position_m": position.tolist(), "orientation_quat": orientation.tolist(), "steps": 12},
        cancel_check=stop,
    )


def run_policy(env, driver, mode, instruction, action_budget, deadline, *,
               jev_endpoint, threshold, max_interventions, sam3=None, target=None):
    """Return recovery events and the rollout termination reason."""
    cfg = {**driver["vla"], "publish_observation": False, "stop_on_success": True}
    executor = RecoveryVLA(env, config=cfg, deadline=deadline)
    monitor = RecoveryMonitor(executor.replan_steps)
    events, pending = [], None

    def expired():
        return "episode_timeout" if monotonic() >= deadline else None

    def stop_motion():
        if env._episode_success or env._latest_done:
            return "environment_terminal"
        return expired()

    def at_boundary():
        nonlocal pending
        stop = expired()
        if stop or mode == "native" or len(events) >= max_interventions:
            return stop
        client = executor._client
        if client.boundary == env.action_steps:
            client.boundary = None
            started = monotonic()
            evidence = monitor.assess(env)
            if evidence:
                pending = {"step": env.action_steps, "evidence": evidence, "monitor_s": monotonic() - started}
                return "recovery_requested"
        return None

    try:
        while not stop_motion():
            result = executor.execute(instruction, action_budget - env.action_steps, cancel_check=at_boundary)
            if result.reason != "interrupted" or not pending:
                reason = ("success" if env._episode_success else env._termination_reason
                          or expired() or result.reason)
                if not expired() and result.reason in {"error", "server_unavailable"}:
                    logger.error("OpenPI rollout failed after {} actions: {}", env.action_steps, result.error_message)
                    reason = f"infrastructure_error:openpi:{result.reason}"
                return events, reason

            event, pending = pending, None
            events.append(event)
            started = monotonic()
            timeout = min(12.0, deadline - started)
            if timeout <= 0:
                break
            backend = HTTPDecisionBackend(jev_endpoint, timeout=timeout) if mode == "jev" else None
            try:
                choice, prediction = recovery_choice(mode, event["evidence"], instruction, backend, threshold)
                event.update(choice=choice, decision=prediction)
            except Exception as exc:
                event.update(choice="execute_policy", decision_error=f"{type(exc).__name__}: {exc}")
                choice = "execute_policy"
            if (choice == "observe" and event["evidence"]["wrist_view_low_contrast_chunks"] >= 2
                    and sam3 is not None and target and not stop_motion()):
                try:
                    event["category_visible"] = resolve_target(sam3, target, env, deadline - monotonic())
                except Exception as exc:
                    event["perception_error"] = f"{type(exc).__name__}: {exc}"
                if event.get("category_visible"):
                    choice = "execute_policy"
            if choice != "execute_policy" and not stop_motion():
                event["result"] = perform_recovery(choice, env, driver, stop_motion)
            event.update(executed=choice, recovery_steps=env.action_steps - event["step"],
                         intervention_s=monotonic() - started)
            monitor.cooldown(env.action_steps)
        return events, "success" if env._episode_success else env._termination_reason or expired()
    finally:
        executor.close()


def watchdog_main():
    """Run the original EMERGE watchdog with the same evaluator-level disturbances."""
    from robot import controller
    from robot.mujoco_simulation import mujuco_env_eval

    mujuco_env_eval.MujocoEvalEnvManager = RecoveryEnvironment
    controller.main()


if __name__ == "__main__":
    watchdog_main()
