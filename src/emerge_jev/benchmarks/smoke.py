"""Exercise real LIBERO reset, cameras, 7D actions and evaluator termination.

This does not measure policy performance and does not need a model server.
Run each benchmark in a fresh process so the three `libero` packages stay isolated.
"""
import argparse
import contextlib
import io
import json
import os
from pathlib import Path
import time

from .libero_series import ENTRYPOINTS, load_runner


def prepare_specs(benchmark, root, config, output, generate_environment=False):
    base, module = load_runner(benchmark, root)
    source = Path(config["libero"]["libero_source_path"]).resolve()
    if benchmark == "libero-plus":
        module._ensure_imagemagick_env()
        module._install_robosuite_compat()
    elif benchmark == "libero-pro":
        module._install_robosuite_compat()
    if benchmark == "libero-pro":
        data = Path(config["libero"]["libero_data_path"]).resolve()
        if generate_environment:
            cache, _ = module.prepare_environment_cache(
                source, Path(config["libero"]["libero_environment_cache_path"]), protected_roots=(data,))
            data = module.prepare_data_overlay(output, data, cache)
        module._prepare_libero_pro_config(output, source, data)
        dimensions = module._available_dimensions(data)
        benchmarks = module._load_benchmark_dict(source)
        selected, _ = module._select_task_ids_by_dimension(benchmarks, dimensions,
                                                         tasks_per_dimension=1, seed=7)
        specs = module._build_episode_specs(benchmarks, data, selected, dimensions,
                                            trials_per_task=1, start_trial=0, seed=7)
    else:
        base._prepare_libero_config(output, source)
        if benchmark == "libero-plus":
            categories = module._load_task_categories(source)
            dimensions = list(module.DIMENSION_ORDER)
            selected = module._select_task_ids_by_dimension(categories, dimensions,
                                                            episodes_per_dimension=1, seed=7)
            specs = module._build_dimension_specs(selected_task_ids=selected, dimensions=dimensions,
                                                  start_trial=0, seed=7)
            module._validate_bddl_sources(specs)
        else:
            specs = base._build_episode_specs(suite_names=base.SUITES, task_ids_text="0",
                                              trials_per_task=1, start_trial=0, seed=7)
    loaded = __import__("libero.libero", fromlist=["__file__"])
    if not Path(loaded.__file__).resolve().is_relative_to(source):
        raise RuntimeError("Imported the wrong LIBERO source tree")
    return specs, str(loaded.__file__)


def run_case(spec, config, output, steps, image_size):
    import numpy as np
    from PIL import Image
    from robot.mujoco_simulation.mujuco_env_eval import MujocoEvalEnvManager

    case = output/spec["suite"]/str(spec["task_id"])
    case.mkdir(parents=True, exist_ok=True)
    libero = dict(config["libero"], bddl_root=spec["bddl_root"], bddl_file_name=spec["bddl_file"])
    cameras = {name: {"mode": "existing", "width": image_size, "height": image_size,
                      "depth": False, "flip_vertical": True}
               for name in ("agentview", "robot0_eye_in_hand")}
    manager = MujocoEvalEnvManager(
        libero_config=libero, camera_config=cameras, workspace=case,
        evaluation_config={"initial_state": spec["initial_state"], "seed": spec["seed"],
                           "num_steps_wait": 2, "max_action_steps": steps,
                           "status_path": str(case/"status.json")})
    started = time.monotonic()
    try:
        manager.create()
        manager.reset()
        for _ in range(steps):
            obs, reward, done, _ = manager.step(np.array([0.0]*6+[-1.0], dtype=np.float32))
            if not np.isfinite(reward):
                raise RuntimeError("Non-finite environment reward")
            if done:
                break
        images = {}
        for key in ("agentview_image", "robot0_eye_in_hand_image"):
            image = np.asarray(obs[key])
            if image.shape != (image_size, image_size, 3) or image.dtype != np.uint8:
                raise RuntimeError(f"Invalid camera observation: {key} {image.shape} {image.dtype}")
            if image.std() < 1:
                raise RuntimeError(f"Camera image is effectively blank: {key}")
            Image.fromarray(image[::-1]).save(case/(key+".png"))
            images[key] = {"shape": list(image.shape), "std": round(float(image.std()), 2)}
        state = manager.get_robot_state()
        if not np.isfinite(manager.get_eef_pose()[0]).all():
            raise RuntimeError("Non-finite end-effector position")
        status = json.loads((case/"status.json").read_text())
        if status["action_steps"] > steps or not status["ready"]:
            raise RuntimeError("Evaluator step limit or readiness check failed")
        if not status["success"] and status["termination_reason"] != "step_limit":
            raise RuntimeError("Evaluator did not enforce its action budget")
        return {"suite": spec["suite"], "task_id": spec["task_id"],
                "dimension": spec.get("dimension"), "passed": True,
                "images": images, "official_success": state["success"],
                "action_steps": status["action_steps"], "termination_reason": status["termination_reason"],
                "seconds": round(time.monotonic()-started, 2)}
    finally:
        manager.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("benchmark", choices=ENTRYPOINTS)
    parser.add_argument("--driver-config", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=3)
    parser.add_argument("--image-size", type=int, default=128)
    parser.add_argument("--generate-environment", action="store_true",
                        help="Generate Pro's absent Environment BDDLs and 50 official initial states/task")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--enumerate-only", action="store_true")
    args = parser.parse_args()
    if args.steps < 1 or args.image_size < 32 or (args.limit is not None and args.limit < 1):
        parser.error("steps/limit must be positive and image-size >= 32")
    project = Path(__file__).resolve().parents[3]
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    path = args.driver_config or project/"configs"/(args.benchmark+"-local.json")
    config = json.loads(path.read_text())
    os.environ["NUMBA_DISABLE_JIT"] = "1"
    os.environ.setdefault("MUJOCO_GL", "osmesa")
    os.environ.setdefault("MPLCONFIGDIR", str(output/".matplotlib"))
    report = {"benchmark": args.benchmark, "kind": "environment_smoke",
              "is_policy_evaluation": False, "renderer": os.environ["MUJOCO_GL"], "cases": []}
    try:
        specs, package_file = prepare_specs(args.benchmark, project/"third_party/EMERGE-Policy",
                                             config, output, args.generate_environment)
        report["imported_package"] = package_file
        report["enumerated_cases"] = len(specs)
        for spec in specs[:args.limit] if args.limit else specs:
            if args.enumerate_only:
                result = {"suite": spec["suite"], "task_id": spec["task_id"],
                          "dimension": spec.get("dimension"), "enumerated": True}
            else:
                result = run_case(spec, config, output, args.steps, args.image_size)
            report["cases"].append(result)
            print(json.dumps(result), flush=True)
        report["passed"] = True
    except Exception as error:
        report["passed"] = False
        report["error"] = str(error)
        raise
    finally:
        (output/"smoke_report.json").write_text(json.dumps(report, indent=2)+"\n")


if __name__ == "__main__":
    main()
