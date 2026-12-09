"""Extend the official EMERGE runners, including their spawned headless processes."""
import argparse
from hashlib import sha256
import importlib
import json
import os
import re
import signal
import subprocess
import sys
from functools import lru_cache
from pathlib import Path

import httpx

from ..decision.harness import HarnessConfig
from ..io import read_json
from .context import DEFAULT_EPISODE_TIMEOUT_S, EpisodeContext, bind_evaluation_identity


ENTRYPOINTS = {"libero": "scripts/Libero_eval/eval_libero_agent.py",
               "libero-plus": "scripts/LiberoPlus_eval/eval_libero_plus_agent.py",
               "libero-pro": "scripts/LiberoPro_eval/eval_libero_pro_agent.py"}


def checked_pro_protocol(protocol):
    splits = protocol["splits"]
    allowed = {"train": range(11, 45), "dev": range(45, 50), "test": range(1, 11)}
    if set(splits) != set(allowed):
        raise ValueError("Pro requires train, dev, and test splits")
    for split, budget in splits.items():
        start, count = budget["start_trial"], budget["trials_per_task"]
        if type(start) is not int or type(count) is not int or count < 1 or any(
            index not in allowed[split] for index in range(start, start + count)
        ):
            raise ValueError(f"Pro {split} indices must be within {allowed[split].start}–{allowed[split].stop - 1}")
    if splits["test"] != {"start_trial": 1, "trials_per_task": 10}:
        raise ValueError("The Pro test split must cover states 1–10")
    if sorted(protocol["dimensions"]) != ["position", "task"] or protocol["tasks_per_dimension"] != 40:
        raise ValueError("The matched Pro protocol requires all position and task perturbations")
    return protocol


def load_runner(benchmark, root):
    """Load exactly one benchmark runner per process, before importing libero."""
    os.environ["NUMBA_DISABLE_JIT"] = "1"
    for path in (root, root/"scripts/Libero_eval", (root/ENTRYPOINTS[benchmark]).parent):
        sys.path.insert(0, str(path))
    base = importlib.import_module("eval_libero_agent")
    name = Path(ENTRYPOINTS[benchmark]).stem
    module = base if benchmark == "libero" else importlib.import_module(name)
    if benchmark == "libero-plus":
        original_build = module._build_dimension_specs

        def build_specs(**kwargs):
            from robot.mujoco_simulation.mujoco_env import MujocoEnvManager
            specs = original_build(**kwargs)
            for spec in specs:
                physical = MujocoEnvManager._bddl_source_file(Path(spec["bddl_file"]))
                spec["instruction"] = bddl_language(physical)
                spec["instruction_source"] = "bddl_language"
            return specs

        module._build_dimension_specs = build_specs
    if benchmark == "libero-pro":
        # The EMERGE reference excludes 11 difficult/no-op tasks for its own
        # experiments. Evaluate the official task set unless explicitly opted in.
        module.EXCLUDED_BDDLS = {}
        from .pro_environment import install_generation_adapter
        install_generation_adapter()
    return base, module


@lru_cache(maxsize=16384)
def bddl_language(path):
    """Read the actual task instruction, preserving Plus language perturbations.

    These task definitions use flat language clauses. Strip BDDL comments and
    normalize case/whitespace like the official BDDL tokenizer; reject missing
    or malformed clauses rather than using camera/reset metadata as language.
    """
    text = re.sub(r";[^\n]*", "", Path(path).read_text())
    match = re.search(r"\(\s*:language\s+([^()]*)\)", text, flags=re.IGNORECASE)
    if match is None or not match.group(1).strip():
        raise ValueError(f"Missing flat BDDL language clause: {path}")
    return " ".join(match.group(1).lower().split())


def select_all_plus_tasks(module):
    """Use every classified task, despite the upstream equal-count sampler."""
    def select(categories, dimensions, **_):
        return {dimension: {
            suite: sorted(i for i, category in categories.get(suite, {}).items()
                          if category == dimension)
            for suite in module.LIBERO_PLUS_SUITES
        } for dimension in dimensions}

    original_write = module._write_evaluation_plan

    def write(output_dir, **kwargs):
        kwargs["episodes_per_dimension"] = None
        original_write(output_dir, **kwargs)
        path = output_dir/"evaluation_plan.json"
        plan = read_json(path)
        plan["selection_policy"] = "all_classified_tasks"
        plan["actual_episodes_per_dimension"] = {
            dim: sum(len(ids) for ids in suites.values())
            for dim, suites in kwargs["selected_task_ids"].items()
        }
        module.base._atomic_write_json(path, plan)
        print("LIBERO-Plus selection: ALL classified tasks; equal-count sampling is disabled. "
              f"Actual counts: {plan['actual_episodes_per_dimension']}", flush=True)

    module._select_task_ids_by_dimension = select
    module._write_evaluation_plan = write


def select_libero_episodes(base, selection):
    """Filter the official episode list without renumbering trials."""
    if not isinstance(selection, dict) or not selection or any(
        not isinstance(key, str) or (
            value is not None and (not isinstance(value, str) or not re.fullmatch(r"[0-9a-f]{64}", value))
        )
        for key, value in selection.items()
    ):
        raise ValueError("episode selection must map keys to initial-state SHA256 hashes or null")
    original_build = base._build_episode_specs

    def build_specs(**kwargs):
        selected = [spec for spec in original_build(**kwargs) if spec["key"] in selection]
        missing = selection.keys() - {spec["key"] for spec in selected}
        if missing:
            raise ValueError(f"selected episodes were not found: {', '.join(sorted(missing)[:5])}")
        for spec in selected:
            expected = selection[spec["key"]]
            if expected is None:
                continue
            state = json.dumps(spec["initial_state"], separators=(",", ":"), allow_nan=False)
            if sha256(state.encode()).hexdigest() != expected:
                raise ValueError(f"initial state changed for {spec['key']}")
        return selected

    base._build_episode_specs = build_specs


def terminate_process_group(process, *, grace_s=15.0):
    """Give each evaluator child bounded cleanup without losing the episode result."""
    if process is None:
        return
    for signum, timeout in ((signal.SIGINT, grace_s), (signal.SIGTERM, 5.0), (signal.SIGKILL, 5.0)):
        if process.poll() is not None:
            return
        try:
            os.killpg(process.pid, signum)
        except ProcessLookupError:
            pass
        try:
            process.wait(timeout=timeout)
            return
        except subprocess.TimeoutExpired:
            pass
    print(f"Warning: evaluator child {process.pid} has not exited after SIGKILL. "
          "Continuing episode finalization.", file=sys.stderr, flush=True)


def patch_common(base, decision_config, benchmark):
    config_path = Path(decision_config).resolve()
    payload = read_json(config_path)
    cfg = HarnessConfig(**{k:v for k,v in payload.items() if k != "specialists"})
    original_prepare = base._prepare_workspace
    original_checks = base._check_model_services

    def prepare(workspace, spec):
        original_prepare(workspace, spec)
        EpisodeContext.from_spec(spec, benchmark).write(workspace)

    def checks(args, config):
        if cfg.libero_diagnostic:
            return original_checks(args, config)
        with httpx.Client(timeout=cfg.timeout, trust_env=False) as client:
            response = client.get(cfg.endpoint.rstrip("/")+"/health")
            response.raise_for_status()
            health = response.json()
            if health.get("ready") is not True:
                raise RuntimeError("local decision model is not ready")
        result = original_checks(args, config)
        result["jevlocal"] = {"endpoint": cfg.endpoint, "model_id":health.get("model"), "health":health}
        return result

    base._prepare_workspace, base._check_model_services = prepare, checks
    if os.name == "posix":
        base._terminate_process = terminate_process_group
    if not hasattr(base, "_server_is_ready"):
        # The pinned Pro runner still calls this older helper, which the shared
        # runner replaced with _check_model_services. Restore its real discovery semantics.
        def server_ready(expectation):
            try:
                with httpx.Client(timeout=cfg.timeout, trust_env=False) as client:
                    response = client.get(cfg.endpoint.rstrip("/")+"/health")
                    response.raise_for_status()
                    if response.json().get("ready") is not True:
                        return False
                discovery = base.ServiceDiscovery(base.DiscoveryConfig())
                endpoint = discovery.resolve(expectation)
                expectation.check(discovery.probe(endpoint, expectation=expectation))
                return True
            except Exception:
                return False
        base._server_is_ready = server_ready
    # Rewrite the module name of the original headless child. The official
    # runner retains request serialization, rollout budgets and result handling.
    original_subprocess = base.subprocess

    class ChildProcessAdapter:
        def __getattr__(self, name):
            return getattr(original_subprocess, name)

        def Popen(self, command, *args, **kwargs):
            if isinstance(command, list) and "Emerge.cli.headless" in command:
                command = list(command)
                index = command.index("Emerge.cli.headless")
                command[index] = "emerge_jev.integration.headless"
                command.extend(["--decision-config", str(config_path)])
                env = dict(kwargs.get("env", os.environ))
                src = str(Path(__file__).resolve().parents[2])
                env["PYTHONPATH"] = os.pathsep.join([src, str(base.REPO_ROOT), env.get("PYTHONPATH", "")])
                kwargs["env"] = env
            return original_subprocess.Popen(command, *args, **kwargs)

    base.subprocess = ChildProcessAdapter()


def main(argv=None):
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("benchmark", choices=ENTRYPOINTS)
    parser.add_argument("--decision-config", required=True)
    parser.add_argument("--emerge-root", default=str(Path(__file__).resolve().parents[3]/"third_party/EMERGE-Policy"))
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--agent-config", type=Path)
    parser.add_argument("--episode-selection-file", type=Path,
                        help="LIBERO: filter episodes by key and verify their initial-state hashes")
    parser.add_argument("--no-episode-timeout", action="store_true",
                        help="LIBERO: evaluate without a rollout wall-clock limit.")
    parser.add_argument("--all-tasks", action="store_true",
                        help="LIBERO-Plus: evaluate every classified perturbation task")
    parser.add_argument("--plus-holdout-protocol", type=Path,
                        help="LIBERO-Plus: restrict evaluation to the canonical test tasks")
    parser.add_argument("--canonical-libero-source", type=Path)
    args, remaining = parser.parse_known_args(argv)
    if args.episode_selection_file and args.benchmark != "libero":
        parser.error("--episode-selection-file only applies to LIBERO")
    has_timeout = any(v.split("=")[0] == "--episode-timeout-s" for v in remaining)
    if args.no_episode_timeout and (args.benchmark != "libero" or has_timeout):
        parser.error("--no-episode-timeout only applies to LIBERO and replaces --episode-timeout-s")
    root, config = Path(args.emerge_root).resolve(), Path(args.decision_config).resolve()
    output = Path(args.output_dir).resolve()
    if not (root/"Emerge").is_dir():
        raise FileNotFoundError(f"EMERGE checkout missing: {root}")
    bind_evaluation_identity(output, read_json(config))
    base, module = load_runner(args.benchmark, root)
    patch_common(base, config, args.benchmark)
    if args.plus_holdout_protocol:
        if args.benchmark != "libero-plus" or args.canonical_libero_source is None:
            parser.error("A Plus holdout requires LIBERO-Plus and the canonical LIBERO source")
        from .plus_protocol import checked_plus_protocol, split_categories

        protocol = checked_plus_protocol(read_json(args.plus_holdout_protocol))
        module._load_task_categories = lambda source: split_categories(
            module, source, args.canonical_libero_source, protocol)[0]["test"]
    if args.episode_selection_file:
        select_libero_episodes(base, read_json(args.episode_selection_file))
    if args.all_tasks:
        if args.benchmark != "libero-plus":
            parser.error("--all-tasks applies to LIBERO-Plus; use --full for LIBERO or --count 40 for Pro")
        if any(v.split("=")[0] in ("--episodes-per-dimension", "--count") for v in remaining):
            parser.error("--all-tasks cannot be combined with --episodes-per-dimension/--count")
        select_all_plus_tasks(module)
        remaining.extend(["--episodes-per-dimension", "1"])
    if not any(v.split("=")[0] == "--driver-config" for v in remaining):
        project = Path(__file__).resolve().parents[3]
        remaining.extend(["--driver-config", str(project/"configs"/(args.benchmark+"-local.json"))])
    if not any(v.split("=")[0] == "--policy-backend" for v in remaining):
        remaining.extend(["--policy-backend", payload_backend(config)])
    if args.no_episode_timeout:
        write_plan = module._write_evaluation_plan

        def write_unlimited_plan(output_dir, *, args, **kwargs):
            plan_args = argparse.Namespace(**vars(args))
            plan_args.episode_timeout_s = None
            write_plan(output_dir, args=plan_args, **kwargs)

        module._write_evaluation_plan = write_unlimited_plan
        # The upstream episode loop adds this to a monotonic time and compares against it.
        remaining.extend(["--episode-timeout-s", "inf"])
    elif not has_timeout:
        remaining.extend(["--episode-timeout-s", str(DEFAULT_EPISODE_TIMEOUT_S)])
    if args.agent_config is not None:
        remaining.extend(["--agent-config", str(args.agent_config.expanduser().resolve())])
    sys.argv = [str(root/ENTRYPOINTS[args.benchmark]), "--output-dir", str(output), *remaining]
    return module.main()


def payload_backend(config):
    return read_json(config).get("policy_backend", "vla")


if __name__ == "__main__":
    raise SystemExit(main())

