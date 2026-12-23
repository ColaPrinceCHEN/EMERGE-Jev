"""RoboTwin 2.0 closed-loop evaluation with the official success predicate and task step limits."""

import argparse
import asyncio
from contextlib import contextmanager
from io import BytesIO
from multiprocessing import Pipe
import os
from pathlib import Path
import random
from statistics import mean
import subprocess
import sys
from time import perf_counter

import numpy as np

from .robotwin2 import CAMERAS, choose_action, observation, questions
from ..decision.backend import HTTPDecisionBackend
from ..decision.harness import DecisionHarness, HarnessConfig
from ..io import read_json, write_json


@contextmanager
def frozen_policy(python, model, log):
    command = [python, "-u", "-m", "emerge_jev.benchmarks.robotwin2_policy", model]
    print(f"Loading π0.5 from {model}. See {log}", flush=True)
    started = perf_counter()
    with log.open("ab") as output, pipe_connection() as (client, worker):
        process = subprocess.Popen(command + ["--fd", str(worker.fileno())], pass_fds=(worker.fileno(),),
                                   stderr=subprocess.STDOUT, stdout=output)
        worker.close()
        try:
            if not client.poll(600) or client.recv_bytes() != b"ready":
                raise RuntimeError(f"π0.5 load timeout, see {log}")
            print(f"π0.5 ready in {perf_counter() - started:.1f} s", flush=True)
            yield client
        except EOFError as error:
            raise RuntimeError(f"π0.5 worker exited. See {log}") from error
        finally:
            client.close()
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()


@contextmanager
def pipe_connection():
    client, worker = Pipe()
    with client, worker:
        yield client, worker


def predict(pipe, joints, images, instruction, seed, reset):
    buffer = BytesIO()
    np.savez(buffer, joints=joints, instruction=instruction, seed=seed, reset=reset, **images)
    pipe.send_bytes(buffer.getvalue())
    if not pipe.poll(180):
        raise TimeoutError("No π0.5 response in 180 seconds")
    actions = np.frombuffer(pipe.recv_bytes(), dtype="<f4").reshape(50, 14)
    if not np.isfinite(actions).all():
        raise ValueError("π0.5 returned non-finite actions")
    return actions


async def rollout(env, task, instruction, seed, p, pipe, backend, folder):
    start = perf_counter()
    deadline = start + p.get("episode_timeout_s", float("inf"))
    if backend:
        harness = DecisionHarness(env, backend, HarnessConfig(chunk_steps=p["chunk_steps"]), folder)
        harness.begin({"benchmark": "robotwin2", "instruction": instruction,
                       "episode_id": f"robotwin2:{folder.parent.parent.name}:{task}:{seed}"})
    calls = decisions = 0
    decision_s = policy_s = 0.
    while not env.eval_success and env.take_action_cnt < env.step_lim and perf_counter() < deadline:
        obs = env.get_obs()
        joints = obs["joint_action"]["vector"]
        images = {key: obs["observation"][name]["rgb"] for key, name in
                  zip(CAMERAS, ("head_camera", "left_camera", "right_camera"))}
        state = observation(task, instruction, joints, images)
        horizon = p["chunk_steps"]
        if backend:
            before = perf_counter()
            preds = {}
            for node, query in questions(state, p).items():
                if perf_counter() >= deadline:
                    break
                _, preds[node] = await harness.ask(node, query)
                decisions += 1
            if perf_counter() >= deadline:
                break
            selected = choose_action(preds, p)
            horizon = selected.arguments["steps"]
            harness.record("dispatch", action=selected.id, requested_steps=horizon, at_step=env.take_action_cnt)
            decision_s += perf_counter() - before
        if perf_counter() >= deadline:
            break
        before = perf_counter()
        chunk = predict(pipe, joints, images, instruction, seed, calls == 0)
        policy_s += perf_counter() - before
        calls += 1
        prior = env.take_action_cnt
        for action in chunk[:horizon]:
            if perf_counter() >= deadline:
                break
            env.take_action(action.copy(), action_type="qpos")
            if env.eval_success or env.take_action_cnt >= env.step_lim:
                break
        if env.take_action_cnt <= prior and perf_counter() < deadline:
            raise RuntimeError("RoboTwin did not execute any robot action")
    end = perf_counter()
    reason = "episode_timeout" if end >= deadline else ("success" if env.eval_success else "step_limit")
    return {"task": task, "seed": seed, "instruction": instruction, "success": reason == "success",
            "termination_reason": reason, "steps": int(env.take_action_cnt), "limit": int(env.step_lim),
            "duration_s": end - start,
            "policy_calls": calls, "decision_calls": decisions, "policy_s": policy_s, "decision_s": decision_s}


def summary(rows):
    output = {}
    for name in [*sorted({r["scene"] for r in rows}), "all"]:
        group = [r for r in rows if name == "all" or r["scene"] == name]
        if not group:
            continue
        successes = [r for r in group if r["success"]]
        output[name] = {"episodes": len(group), "successes": len(successes),
                        "success_rate": len(successes) / len(group),
                        "mean_success_s": mean(r["duration_s"] for r in successes) if successes else None,
                        **{f"mean_{k}": mean(r[k] for r in group)
                           for k in ("duration_s", "steps", "policy_calls", "decision_calls", "policy_s", "decision_s")}}
    return output


def start_scene(api, env, config, i, seed, trials, instruction_type):
    # Match the upstream serial evaluator's expert qualification. Do not skip dependency or policy failures.
    for candidate in range(seed, seed + 50):
        random.seed(candidate)
        try:
            env.setup_demo(now_ep_num=i, seed=candidate, is_test=True, **config)
            info = env.play_once()
            passed = env.plan_success and env.check_success()
        except api.UnStableError:
            passed = False
        finally:
            api.safe_close_env(env)
        if not passed:
            continue
        random.seed(candidate)
        try:
            env.setup_demo(now_ep_num=i, seed=candidate, is_test=True, **config)
        except api.UnStableError:
            api.safe_close_env(env)
            continue
        instruction = api.build_instruction(config, info, instruction_type, trials, candidate)
        if not instruction or instruction == config["task_name"]:
            raise RuntimeError(f"Failed to generate {instruction_type} instruction for seed {candidate}")
        env.set_instruction(instruction=instruction)
        return candidate, instruction
    raise RuntimeError(f"No expert-qualified seed after 50 attempts starting at {seed}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path)
    parser.add_argument("--policy-python", required=True, type=Path)
    parser.add_argument("--port", type=int)
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()
    work = args.work
    plan = read_json(work / "plan.json")
    p = plan["protocol"]
    sys.path.insert(0, os.getcwd())
    from scripts import eval_policy_xpolicylab as api

    configs = {}
    for scene in plan["scenes"]:
        if scene == "demo_randomized" and not Path("assets/background_texture/unseen").is_dir():
            raise FileNotFoundError("Randomized scenes require the RoboTwin background textures")
        for task in plan["tasks"]:
            cfg, robot = api.load_task_args({"task_name": task, "task_config": scene, "policy_name": plan["mode"]})
            if robot != p["embodiment"]:
                raise ValueError(f"Wrong embodiment: {robot}")
            cfg.update(eval_mode=True, eval_video_log=False, render_freq=0, eval_instruction=p["instruction_type"])
            configs[scene, task] = cfg
    if args.check_only:
        subprocess.run([args.policy_python, "-m", "emerge_jev.benchmarks.robotwin2_policy", plan["policy"]],
                       check=True)
        return
    backend = HTTPDecisionBackend(f"http://127.0.0.1:{args.port}", timeout=180) if plan["mode"] == "jev" else None
    rows = []
    with frozen_policy(args.policy_python, plan["policy"], work / "policy.log") as pipe:
        for (scene, task), cfg in configs.items():
            env = api.class_decorator(task)
            next_seed = 100000 * (1 + p["seed"])
            for trial in range(plan["trials"]):
                folder = work / "validation" / scene / task / f"trial-{trial:03d}"
                path = folder / "result.json"
                if path.exists():
                    row = read_json(path)
                    if (row["scene"], row["task"], row["trial"]) != (scene, task, trial) or row["seed"] < next_seed:
                        raise ValueError(f"Unexpected result at {path}")
                else:
                    episode_start = perf_counter()
                    print(f"Checking expert and resetting {scene} {task} trial {trial}, first seed {next_seed}",
                          flush=True)
                    try:
                        seed, instruction = start_scene(api, env, cfg, trial, next_seed, plan["trials"], p["instruction_type"])
                        try:
                            result = asyncio.run(rollout(env, task, instruction, seed, p, pipe, backend, folder))
                        finally:
                            api.safe_close_env(env, clear_cache=(trial + 1) % cfg["clear_cache_freq"] == 0)
                    except Exception as exc:
                        # Keep the failed attempt separate so resume reuses the same qualified-seed search.
                        write_json(folder / "error.json", {
                            "scene": scene, "task": task, "trial": trial, "success": False,
                            "termination_reason": f"infrastructure_error:{type(exc).__name__}",
                            "steps": 0, "duration_s": None, "episode_s": perf_counter() - episode_start,
                        }, overwrite=True)
                        raise
                    row = {**result, "scene": scene, "trial": trial, "episode_s": perf_counter() - episode_start}
                    write_json(path, row)
                next_seed = row["seed"] + 1
                rows.append(row)
                write_json(work / "summary.json", summary(rows), overwrite=True)
                print(f"\n[{len(rows)}/{len(configs) * plan['trials']}] {scene} {task} seed={row['seed']} "
                      f"success={row['success']} steps={row['steps']} duration={row['duration_s']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
