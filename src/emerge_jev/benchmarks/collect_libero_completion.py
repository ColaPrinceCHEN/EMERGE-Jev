"""Collect completion decisions from real LIBERO rollouts of a fixed pi0.5 policy."""

import argparse
from dataclasses import asdict
import hashlib
import json
import os
from pathlib import Path
from time import monotonic

from ..decision.state import observable, version
from ..io import read_json, write_json, write_jsonl
from ..jevlocal.schema import Candidate, Decision
from .libero_series import load_runner


def collect_episode(spec, config, output, chunk_steps, max_steps):
    import cv2
    from robot.mujoco_simulation.mujuco_env_eval import MujocoEvalEnvManager
    from robot.vla.mujoco_policy_executor import VLAExecutor

    output.mkdir(parents=True)
    cameras = {
        name: {"mode": "existing", "width": 256, "height": 256, "depth": False}
        for name in ("agentview", "robot0_eye_in_hand")
    }
    manager = MujocoEvalEnvManager(
        libero_config=dict(config["libero"], bddl_root=spec["bddl_root"], bddl_file_name=spec["bddl_file"]),
        camera_config=cameras,
        workspace=output,
        evaluation_config={
            "initial_state": spec["initial_state"], "seed": spec["seed"], "num_steps_wait": 10,
            "max_action_steps": max_steps, "status_path": str(output / "status.json"),
        },
    )
    executor = VLAExecutor(manager, config={**config["vla"], "publish_observation": False,
                                            "stop_on_success": True})
    candidates = (Candidate("true", "Yes"), Candidate("false", "No"))
    question = "Is the entire task complete, based on current observable evidence?"
    episode_id = f"pi05:{spec['key']}"
    rows, history = [], []
    video = cv2.VideoWriter(str(output / "rollout.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 5, (256, 256))
    try:
        if not video.isOpened():
            raise RuntimeError("Could not open the LIBERO rollout video writer")
        manager.create()
        started = monotonic()
        while True:
            robot = manager.get_robot_state()
            status = read_json(output / "status.json")
            success = status["success"]
            if success != robot["success"]:
                raise RuntimeError("LIBERO success disagrees with evaluator status")
            visible_robot = observable({key: value for key, value in robot.items() if key != "done"})
            snapshot = {"robots": {"libero_mujoco": visible_robot}}
            state = {
                "instruction": spec["instruction"], "benchmark": "libero",
                "phase_instruction": spec["instruction"], "robot": snapshot,
                "state_version": version(snapshot), "recent_history": history[-4:],
            }
            decision = Decision(state, question, candidates)
            rows.append({
                **decision.to_dict(), "uid": f"{episode_id}:{status['action_steps']}",
                "episode_id": episode_id, "node": "completion",
                "label": str(success).lower(), "label_source": "official_success",
            })
            image = manager.latest_obs["agentview_image"][::-1, ::-1]
            video.write(cv2.cvtColor(image, cv2.COLOR_RGB2BGR))
            if success or status["action_steps"] >= max_steps or robot["done"]:
                break
            result = executor.execute(spec["instruction"], min(chunk_steps, max_steps - status["action_steps"]))
            if result.reason in {"error", "server_unavailable", "interrupted"} or result.total_steps < 1:
                raise RuntimeError(f"VLA rollout failed: {asdict(result)}")
            history.append({"tool": "execute_robot_action", "result": f"Executed {result.total_steps} action steps"})
        write_jsonl(output / "completion.jsonl", rows)
        summary = {"episode_id": episode_id, "instruction": spec["instruction"], "success": success,
                   "action_steps": status["action_steps"], "decisions": len(rows), "video_fps": 5,
                   "termination_reason": status["termination_reason"],
                   "rollout_duration_s": round(monotonic() - started, 3),
                   "initial_state_sha256": hashlib.sha256(
                       json.dumps(spec["initial_state"], separators=(",", ":"), allow_nan=False).encode()
                   ).hexdigest(),
                   "video_sampling": "one frame per decision", "policy": config["vla"].get("model_id", "pi05_libero")}
        write_json(output / "summary.json", summary)
        print(summary, flush=True)
        return rows
    finally:
        video.release()
        executor.close()
        manager.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--driver-config", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--suite", default="libero_goal")
    parser.add_argument("--task-ids", default="0")
    parser.add_argument("--initial-states-file", type=Path,
                        help="Use the same per-task initial states as a Harness evaluation.")
    parser.add_argument("--trials-per-task", type=int, default=1)
    parser.add_argument("--start-trial", type=int, default=0)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--chunk-steps", type=int, default=16)
    parser.add_argument("--max-steps", type=int, default=300)
    args = parser.parse_args()
    if min(args.trials_per_task, args.chunk_steps, args.max_steps) < 1 or args.start_trial < 0:
        parser.error("trials, chunk steps and max steps must be positive; start trial must be nonnegative")

    os.environ.setdefault("MUJOCO_GL", "osmesa")
    os.environ.setdefault("NUMBA_DISABLE_JIT", "1")
    output = args.output_dir.resolve()
    output.mkdir(parents=True)
    os.environ.setdefault("MPLCONFIGDIR", str(output / ".matplotlib"))
    config = read_json(args.driver_config)
    root = Path(__file__).resolve().parents[3]
    base, _ = load_runner("libero", root / "third_party/EMERGE-Policy")
    base._prepare_libero_config(output, Path(config["libero"]["libero_source_path"]))
    initial_states = read_json(args.initial_states_file) if args.initial_states_file else None
    if args.initial_states_file and not isinstance(initial_states, dict):
        parser.error("--initial-states-file must contain a JSON object")
    specs = base._build_episode_specs(suite_names=[args.suite], task_ids_text=args.task_ids,
                                      trials_per_task=args.trials_per_task, start_trial=args.start_trial, seed=args.seed,
                                      initial_states_by_task=initial_states)
    records = []
    for spec in specs:
        case = output / spec["suite"] / f"task-{spec['task_id']:02d}-trial-{spec['trial']:02d}"
        records.extend(collect_episode(spec, config, case, args.chunk_steps, args.max_steps))
    write_jsonl(output / "completion.jsonl", records)


if __name__ == "__main__":
    main()
