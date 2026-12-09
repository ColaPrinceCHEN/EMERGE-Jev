"""Publish complete decision traces from LIBERO demonstrations or new policy rollouts."""

import argparse
import base64
import hashlib
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import h5py
import numpy as np

from ..decision.state import BoundAction, observable, version
from ..io import read_json, write_jsonl
from ..jevlocal.schema import Candidate, Decision
from .libero_series import load_runner


CAMERAS = {
    name: {"mode": "existing", "width": 256, "height": 256, "depth": False}
    for name in ("agentview", "robot0_eye_in_hand")
}
BINARY = (Candidate("true", "Yes"), Candidate("false", "No"))


def initial_id(state):
    # MuJoCo's first slot is clock time, which is not scene identity.
    rounded = np.round(np.asarray(state, dtype="<f8")[1:], 7)
    rounded[rounded == 0] = 0
    return hashlib.sha256(rounded.tobytes()).hexdigest()


def teacher_image(rgb):
    height, width = rgb.shape[:2]
    if max(height, width) > 224:
        scale = 224 / max(height, width)
        rgb = cv2.resize(rgb, (round(width * scale), round(height * scale)), interpolation=cv2.INTER_AREA)
    ok, encoded = cv2.imencode(".jpg", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 80])
    if not ok:
        raise ValueError("failed to encode the LIBERO camera frame")
    return base64.b64encode(encoded).decode("ascii")


def build_events(episode, scene_id, spec, manager, point, chunk_steps, images, history):
    robot = manager.get_robot_state()
    success = robot.pop("success")
    robot.pop("done")
    snapshot = {"robots": {"libero_mujoco": observable(robot)}}
    instruction = spec["instruction"]
    state = {"instruction": instruction, "benchmark": spec.get("benchmark", "libero"), "phase_instruction": instruction,
             "suite": spec["suite"], "task_id": spec["task_id"], "robot": snapshot,
             "state_version": version(snapshot), "recent_history": history[-4:]}

    def record(node, question, choices):
        event = {"event": "decision", "episode_id": episode, "initial_state_id": scene_id,
                 "decision_id": f"{episode}:{point}:{node}", "node": node,
                 "input": Decision(state, question, choices).to_dict()}
        if node != "completion":
            event["teacher_images"] = [teacher_image(image) for image in images]
        return event

    complete = record("completion", "Is the entire task complete, based on current observable evidence?", BINARY)
    yield complete
    yield {"event": "annotation", "decision_id": complete["decision_id"], "label": str(success).lower(),
           "source": "official_success"}
    if success:
        return
    yield record("recovery", "Should we observe, verify or recover before executing more robot motion?", BINARY)
    actions = [BoundAction("observe", "Read the latest robot state", "read_file", {"path": "ROBOT_STATE.md"})]
    for name in ("object_location", "task_verification"):
        actions.append(BoundAction(name, f"Delegate to {name}", "delegate_subagent", {
            "agent_name": name, "task": f"Task: {instruction}\nCurrent phase: {instruction}"}))
    actions.append(BoundAction("execute_policy", "Execute a bounded policy chunk", "execute_robot_action", {
        "action_type": "vla_execute", "parameters": {"instruction": instruction, "step": chunk_steps},
        "reasoning": "Selected from the local decision harness bound menu"}))
    yield record("skill_selection", "Which bound request should execute next?", tuple(a.candidate() for a in actions))


def expert_trace(target, episode, scene_id, spec, manager, demo, points, chunk_steps, convention):
    if target.is_file():
        return
    states = demo["states"]
    events, history = [], []
    indices = np.unique(np.linspace(0, len(states) - 1, points, dtype=int))
    for point in indices.tolist():
        manager._latest_obs = dict(manager._environment.set_init_state(states[point]))
        images = [np.asarray(demo["obs"][camera][point]) for camera in ("agentview_rgb", "eye_in_hand_rgb")]
        if convention == "opengl":
            images = [image[::-1] for image in images]
        events.extend(build_events(episode, scene_id, spec, manager, point, chunk_steps, images, history))
        history.append({"tool": "execute_robot_action", "result": "Replayed recorded expert actions"})
    write_jsonl(target, events)


def interrupted_trace(target, episode, scene_id, spec, manager, demo, trial, points, chunk_steps):
    if target.is_file():
        return
    manager.reset()
    manager._latest_obs = dict(manager._environment.set_init_state(demo["states"][0]))
    actions = np.asarray(demo["actions"], dtype=np.float32).copy()
    # Execute a genuine rollout with a bounded interval of motion commands omitted.
    # Retain the previous gripper command during the interruption.
    start = max(1, len(actions) * (3 + trial % 4) // 10)
    finish = min(len(actions), start + 16 + 8 * (trial % 3))
    actions[start:finish, :6] = 0
    actions[start:finish, 6] = actions[start - 1, 6]
    sample_at = set(np.linspace(0, len(actions), points, dtype=int).tolist()) | {start, finish}
    events, history = [], []
    for point in range(len(actions) + 1):
        success = manager.check_success()
        if point in sample_at or success:
            images = [manager.sim.render(camera_name=camera, width=160, height=160)[::-1]
                      for camera in CAMERAS]
            events.extend(build_events(episode, scene_id, spec, manager, point, chunk_steps, images, history))
        if success or point == len(actions):
            break
        manager.step(actions[point], publish_observation=False)
        if point + 1 == finish:
            history.append({"tool": "execute_robot_action", "result": "No arm motion during the preceding action segment"})
    write_jsonl(target, events)


def formal_traces(args, spec, suite, config, workspace, excluded, phase="all"):
    from robot.mujoco_simulation.mujoco_env import MujocoEnvManager

    demo_path = args.raw / suite.get_task_demonstration(spec["task_id"])
    prefix = f"libero:{spec['suite']}:{spec['task_id']}"
    config = dict(config, env_kwargs={**config.get("env_kwargs", {}), "use_camera_obs": False, "ignore_done": True})
    with h5py.File(demo_path, "r") as file:
        demos = file["data"]
        convention = demos.attrs.get("macros_image_convention", "opencv")
        if isinstance(convention, bytes):
            convention = convention.decode()
        eligible, seen = [], set(excluded)
        for key in sorted(demos, key=lambda name: int(name.split("_")[-1])):
            scene = initial_id(demos[key]["states"][0])
            if scene not in seen:
                seen.add(scene)
                eligible.append((key, scene))
        if len(eligible) < 50:
            raise ValueError(f"{demo_path}: found {len(eligible)} independent expert trajectories, expected 50")
        manager = MujocoEnvManager(libero_config=config, camera_config=CAMERAS, workspace=workspace)
        try:
            manager.create()
            if phase != "remaining":
                for index in range(40, 50):
                    key, scene = eligible[index]
                    identity = key if phase == "all" else f"demo_{index}"
                    episode = f"{prefix}:expert:{identity}"
                    expert_trace(args.output / "traces-dev" / f"{episode}.jsonl", episode, scene, spec,
                                 manager, demos[key], 3, args.chunk_steps, convention)
            indices = {"all": range(40), "bootstrap": range(1), "remaining": range(1, 40)}[phase]
            for index in indices:
                key, scene = eligible[index]
                identity = key if phase == "all" else f"demo_{index}"
                episode = f"{prefix}:expert:{identity}"
                expert_trace(args.output / "traces-train" / f"{episode}.jsonl", episode, scene, spec,
                             manager, demos[key], args.points, args.chunk_steps, convention)
            if phase != "bootstrap":
                for index in range(10):
                    key, scene = eligible[index * 4]
                    episode = f"{prefix}:interrupted:{index:02d}"
                    interrupted_trace(args.output / "traces-train" / f"{episode}.jsonl", episode, scene, spec,
                                      manager, demos[key], index, args.points, args.chunk_steps)
        finally:
            manager.close()
    print(f"{prefix}: formal replay phase {phase} complete", flush=True)


def expert_traces(args, spec, suite, config, workspace, excluded):
    from robot.mujoco_simulation.mujoco_env import MujocoEnvManager

    demo_path = args.raw / suite.get_task_demonstration(spec["task_id"])
    with h5py.File(demo_path, "r") as file:
        demos = file["data"]
        convention = demos.attrs.get("macros_image_convention", "opencv")
        if isinstance(convention, bytes):
            convention = convention.decode()
        remaining = args.episodes_per_task
        selected = set(excluded)
        config = dict(config, env_kwargs={**config.get("env_kwargs", {}), "use_camera_obs": False})
        manager = MujocoEnvManager(libero_config=config, camera_config=CAMERAS, workspace=workspace)
        try:
            manager.create()
            for key in sorted(demos.keys(), key=lambda name: int(name.split("_")[-1])):
                if remaining == 0:
                    break
                demo = demos[key]
                states = demo["states"]
                scene_id = initial_id(states[0])
                if scene_id in selected:
                    continue
                selected.add(scene_id)
                remaining -= 1
                episode = f"libero:{spec['suite']}:{spec['task_id']}:expert:{key}"
                target = args.output / f"{episode}.jsonl"
                if not target.exists():
                    expert_trace(target, episode, scene_id, spec, manager, demo, args.points, args.chunk_steps, convention)
                    print(f"{target.name}: {min(args.points, len(states))} observations", flush=True)
        finally:
            manager.close()
        if remaining:
            raise ValueError(f"{demo_path}: {remaining} eligible independent demonstrations missing")


def policy_traces(args, spec, config, workspace, excluded, vla, max_steps):
    from robot.mujoco_simulation.mujuco_env_eval import MujocoEvalEnvManager
    from robot.vla.mujoco_policy_executor import VLAExecutor

    for trial in range(args.episodes_per_task):
        episode = f"libero:{spec['suite']}:{spec['task_id']}:policy:{args.split}:{args.seed}:{trial}"
        target = args.output / f"{episode}.jsonl"
        if target.exists():
            continue
        # Train/dev use separate seed ranges. Neither path loads the official test states.
        suite_index = ("libero_spatial", "libero_object", "libero_goal", "libero_10", "libero_90").index(spec["suite"])
        seed = args.seed * 1_000_000 + suite_index * 10000 + spec["task_id"] * 100 + trial
        seed += 1_000_000_000 if args.split == "dev" else 0
        manager = MujocoEvalEnvManager(libero_config=config, camera_config=CAMERAS, workspace=workspace,
            evaluation_config={"seed": seed, "num_steps_wait": 10, "max_action_steps": max_steps})
        executor = VLAExecutor(manager, config={**vla, "publish_observation": False, "stop_on_success": True})
        try:
            manager.create()
            scene_id = initial_id(manager.sim.get_state().flatten())
            if scene_id in excluded:
                raise ValueError(f"{episode}: generated an official or expert initial state")
            events, point = policy_events(episode, scene_id, spec, manager, executor, max_steps, args.chunk_steps)
            write_jsonl(target, events)
            print(f"{target.name}: {point} actions, success={manager.check_success()}", flush=True)
        finally:
            executor.close()
            manager.close()


def policy_events(episode, scene_id, spec, manager, executor, max_steps, chunk_steps):
    events, history, steps = [], [], 0
    while True:
        images = [manager.latest_obs[key][::-1, ::-1] for key in ("agentview_image", "robot0_eye_in_hand_image")]
        events.extend(build_events(episode, scene_id, spec, manager, steps, chunk_steps, images, history))
        if manager.check_success() or steps >= max_steps:
            return events, steps
        result = executor.execute(spec["instruction"], min(chunk_steps, max_steps - steps))
        if result.reason in {"error", "server_unavailable", "interrupted"} or result.total_steps < 1:
            raise RuntimeError(f"{episode}: {result}")
        steps += result.total_steps
        history.append({"tool": "execute_robot_action", "result": f"Executed {result.total_steps} action steps"})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, choices=("expert", "policy", "formal"))
    parser.add_argument("--split", choices=("train", "dev"), default="train")
    parser.add_argument("--raw", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--driver-config", required=True, type=Path)
    parser.add_argument("--suite", action="append", required=True)
    parser.add_argument("--task-ids", default="all")
    parser.add_argument("--episodes-per-task", type=int)
    parser.add_argument("--points", type=int, default=10)
    parser.add_argument("--chunk-steps", type=int, default=32)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--formal-bootstrap-first", action="store_true",
                        help="Generate validation and one training demo per task before remaining traces")
    args = parser.parse_args()
    if args.formal_bootstrap_first and args.source != "formal":
        parser.error("--formal-bootstrap-first requires --source formal")
    if args.source == "expert" and args.split == "dev":
        parser.error("validation uses newly generated policy rollouts")
    if args.source != "formal" and (args.episodes_per_task is None or not 1 <= args.episodes_per_task <= 50):
        parser.error("use 1–50 episodes per task")
    if args.points < 2 or args.chunk_steps < 1:
        parser.error("use 1–50 episodes, at least two expert points and positive chunk size")
    os.environ.setdefault("MUJOCO_GL", "osmesa")
    os.environ.setdefault("NUMBA_DISABLE_JIT", "1")
    root = Path(__file__).resolve().parents[3]
    driver = read_json(args.driver_config)
    budgets = read_json(root / "configs/libero-experiment.json")["suites"]
    base, _ = load_runner("libero", root / "third_party/EMERGE-Policy")
    args.output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory() as tmp:
        workspace = Path(tmp)
        os.environ.setdefault("MPLCONFIGDIR", str(workspace / ".matplotlib"))
        base._prepare_libero_config(workspace, Path(driver["libero"]["libero_source_path"]))
        registry, get_path = base._load_benchmark_api()
        phases = ("bootstrap", "remaining") if args.formal_bootstrap_first else ("all",)
        for phase in phases:
            for name in args.suite:
                suite = registry.get_benchmark_dict()[name]()
                for task_id in base.parse_task_ids(args.task_ids, task_count=suite.n_tasks):
                    spec = {"suite": name, "task_id": task_id, "instruction": suite.get_task(task_id).language}
                    config = dict(driver["libero"], bddl_root=get_path("bddl_files"),
                                  bddl_file_name=suite.get_task_bddl_file_path(task_id))
                    excluded = {initial_id(state) for state in suite.get_task_init_states(task_id)}
                    if args.source == "formal":
                        formal_traces(args, spec, suite, config, workspace, excluded, phase)
                    elif args.source == "expert":
                        expert_traces(args, spec, suite, config, workspace, excluded)
                    else:
                        demo_path = args.raw / suite.get_task_demonstration(task_id)
                        with h5py.File(demo_path, "r") as file:
                            excluded.update(initial_id(demo["states"][0]) for demo in file["data"].values())
                        policy_traces(args, spec, config, workspace, excluded, driver["vla"], budgets[name]["max_action_steps"])


if __name__ == "__main__":
    main()
