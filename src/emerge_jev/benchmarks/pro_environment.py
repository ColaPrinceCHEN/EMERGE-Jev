"""Generate Pro's missing Environment states with the official generator.

Each of the four suites runs in its own process. Image rendering is disabled
only during state generation; model construction and state sampling still run
through the official OffScreenRenderEnv and generate_init_states functions.
"""
import concurrent.futures
import hashlib
import importlib
import json
import os
from pathlib import Path
import runpy
import shutil
import subprocess
import sys


def install_generation_adapter():
    upstream = importlib.import_module("environment_dimension")
    if getattr(upstream, "_emerge_jev_parallel_generation", False):
        return
    original_digest = upstream._input_digest
    adapter_hash = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()

    def digest(source):
        return hashlib.sha256((original_digest(source)+"\0"+adapter_hash).encode()).hexdigest()

    def generate(source, output):
        config_dir = output/".libero_config"
        upstream._write_generation_config(config_dir, source, output)
        env = dict(os.environ, LIBERO_CONFIG_PATH=str(config_dir.resolve()),
                   NUMBA_DISABLE_JIT="1", PYTHONDONTWRITEBYTECODE="1",
                   OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1",
                   MPLCONFIGDIR=str(output/".matplotlib"))
        env["PYTHONPATH"] = os.pathsep.join([str(source.resolve()),
            str(Path(__file__).resolve().parents[2]), str(source.parents[1]), env.get("PYTHONPATH", "")])
        logs = output/"generation_logs"
        logs.mkdir()

        def suite_job(suite):
            derived = suite+"_env"
            target = output/"init_files"/derived
            target.mkdir(parents=True)
            with (logs/(derived+".log")).open("w") as log:
                result = subprocess.run([sys.executable, "-m", __name__, str(source),
                                         str(output/"bddl_files"/derived), str(target),
                                         str(upstream.NUM_INIT_STATES)],
                                        env=env, cwd=output, stdout=log, stderr=subprocess.STDOUT)
            if result.returncode:
                raise RuntimeError(f"Environment init generation failed; inspect {logs/(derived+'.log')}")
            print(json.dumps({"generated_environment_suite": derived, "tasks": 10,
                              "states_per_task": upstream.NUM_INIT_STATES}), flush=True)

        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
            list(pool.map(suite_job, upstream.BASE_SUITE_ORDER))
        for transient in (config_dir, output/"datasets", output/".matplotlib"):
            if transient.exists():
                shutil.rmtree(transient)

    original_manifest = upstream._write_manifest

    def write_manifest(output, source, digest, written):
        manifest = original_manifest(output, source, digest, written)
        manifest["generation_adapter"] = {"sha256": adapter_hash, "suite_workers": 4,
                                           "render_images_during_generation": False,
                                           "states_are_locally_generated": True}
        (output/upstream.MANIFEST_NAME).write_text(json.dumps(manifest, indent=2)+"\n")
        return manifest

    upstream._input_digest = digest
    upstream._generate_official_init_states = generate
    upstream._write_manifest = write_manifest
    upstream._emerge_jev_parallel_generation = True


def worker():
    source, bddl, output, count = sys.argv[1:]
    sys.path.insert(0, source)
    from robot.mujoco_simulation.mujoco_env import RobosuiteCompatibility
    RobosuiteCompatibility.install()
    official = runpy.run_path(str(Path(source)/"notebooks/generate_init_states.py"))
    RobosuiteCompatibility.patch_libero_robot_models()
    original_env = official["OffScreenRenderEnv"]

    def state_only_env(**kwargs):
        kwargs.update(use_camera_obs=False, has_offscreen_renderer=False)
        return original_env(**kwargs)

    function = official["generate_init_states"]
    function.__globals__["OffScreenRenderEnv"] = state_only_env
    function(bddl_base_dir=bddl, output_dir=output, num_inits=int(count))


if __name__ == "__main__":
    worker()
