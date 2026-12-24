"""Run comparable Jev evaluations on LIBERO and RoboTwin 2.0."""
import argparse
from contextlib import contextmanager, nullcontext
import fcntl
import hashlib
import os
from pathlib import Path
import subprocess
import sys

from emerge_jev.io import digest, file_hash, read_json, write_json
from jev_eval_report import report_for, summary

ROOT = Path(__file__).resolve().parents[1]
MODELS = {
    "40": ("ColaPrince/EMERGE-Jev-LIBERO40", "fb24075d99c55b17866d1f7ccc92764b54221565", 25854,
           ("26869ce98da228fb3ce74c08569e93830819d24190dd6700ea87032fc564453c",
            "628801333a9b89024ce2bc44639ee6b039381885135d9af62eb83086ac1fd232")),
    "90": ("ColaPrince/EMERGE-Jev-LIBERO90", "d71b316caabf74fbd72b50ea66dccf1878c365e8", 19394,
           ("b0345b30721d74d248a0053763e144b5ab3b64685baf55b38a5cfe142c1aeed7",
            "4a31d2d8c479abf105a19c39dc8888cd551dcc70f9f28611b6cc1a8088193d65")),
    "plus": ("ColaPrince/EMERGE-Jev-LIBERO-Plus", "683d40cb646a8121cdd9ec0e153ceb8588f05ef4", 5394,
             ("e9d97b175cd01646a29f9b19124d201c0e4074d527ab77c0a221d03ba7694937",
              "bfc25a38abec90795679e81f922caaacc09c18efe33c20eaa3901918bb13f86c")),
}

# A task20 budget is shared across all conditions of a base task.
COUNTS = {
    "smoke":  {"40": 4,    "90": 1,    "pro": 2,   "plus": 7,    "robotwin": 2},
    "quick":  {"40": 40,   "90": 90,   "pro": 80,  "plus": 84,   "robotwin": 100},
    "task20": {"40": 800,  "90": 1800, "pro": 800, "plus": 800,  "robotwin": 1000},
    "full":   {"40": 2000, "90": 4500, "pro": 800, "plus": 9638, "robotwin": 5000},
}
NAMES = {"40": "libero40", "90": "libero90", "pro": "libero-pro", "plus": "libero-plus",
         "robotwin": "robotwin2"}


@contextmanager
def gpu_samples(out, gpus):
    """Device-wide samples, including startup. Never infer per-process GPU use."""
    with (out / "gpu.csv").open("a") as stream:
        if stream.tell() == 0:
            stream.write("timestamp,index,uuid,name,used_MiB,utilization_pct,power_W\n")
            stream.flush()
        monitor = subprocess.Popen([
            "nvidia-smi", "--id=" + ",".join(map(str, gpus)),
            "--query-gpu=timestamp,index,uuid,name,memory.used,utilization.gpu,power.draw",
            "--format=csv,noheader,nounits", "--loop=15"], stdout=stream)
        try:
            yield
        finally:
            if monitor.poll() is None:
                monitor.terminate()
            monitor.wait()


def find_checkpoint(model):
    repo, revision, _, _ = MODELS[model]
    roots = [ROOT / "checkpoints"]
    if os.environ.get("EMERGE_MODEL_ROOT"):
        roots.append(Path(os.environ["EMERGE_MODEL_ROOT"]).expanduser())
    for root in roots:
        for folder in (root / f"emerge-jev-{NAMES[model]}",
                       root / "jev-eval-hub" / ("models--" + repo.replace("/", "--")) / "snapshots" / revision):
            if (folder / "jevlocal.json").is_file():
                return folder.resolve()
    if model == "90":
        latest = ROOT / "artifacts/libero90-formal-online/latest-training-path.txt"
        if latest.exists():
            folder = Path(latest.read_text().strip()) / "checkpoint"
            if (folder / "jevlocal.json").is_file():
                return folder.resolve()
    from huggingface_hub import snapshot_download
    print(f"Resolving {repo}@{revision} using the local Hugging Face login and cache.")
    return Path(snapshot_download(repo_id=repo, revision=revision)).resolve()


def hash_weights(path):
    """Reuse a local checksum between preflight and resume only for an unchanged file."""
    path = path.resolve(strict=True)
    cache = ROOT / "artifacts/jev-eval/.hashes" / (digest(str(path)) + ".json")

    def identity():
        info = path.stat()
        return [info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns]

    before = identity()
    if cache.exists():
        saved = read_json(cache)
        if saved["identity"] == before:
            return saved["sha256"]
    with path.open("rb") as stream:
        checksum = hashlib.file_digest(stream, "sha256").hexdigest()
    if identity() != before:
        raise ValueError(f"Checkpoint changed during verification: {path}")
    write_json(cache, {"identity": before, "sha256": checksum}, overwrite=True)
    return checksum


def checkpoint(model, supplied=None):
    if model == "robotwin":
        from emerge_jev.benchmarks.robotwin2 import latest_checkpoint, validate_episodes
        supplied = supplied or latest_checkpoint()
    path = supplied.expanduser().resolve(strict=True) if supplied else find_checkpoint(model)
    meta = read_json(path / "jevlocal.json")
    if model == "robotwin":
        validate_episodes(meta)
    if (meta.get("format") != "emerge_jev.local.v1" or meta.get("training_mode") != "stage1"
            or not isinstance(meta.get("step"), int) or not isinstance(meta.get("network"), dict)):
        raise ValueError(f"Expected a Stage 1 Jev checkpoint at {path}")
    for name in ("config.json", "tokenizer_config.json", "tokenizer.json"):
        if not (path / name).is_file():
            raise FileNotFoundError(path / name)
    index = path / "model.safetensors.index.json"
    files = sorted(set(read_json(index)["weight_map"].values())) if index.exists() else ["model.safetensors"]
    if not files or any(Path(n).name != n or not n.endswith(".safetensors") for n in files):
        raise ValueError(f"Invalid checkpoint index in {path}")
    hashes = []
    for filename in files:
        print(f"Checking SHA-256: {path.name}/{filename}", flush=True)
        hashes.append(hash_weights(path / filename))
    if supplied:
        metadata = {name: file_hash(path / name) for name in
                    ("jevlocal.json", "config.json", "tokenizer.json", "tokenizer_config.json")}
        revision = digest({"weights": hashes, "metadata": metadata})
        repo, label = "local", f"local-{meta['step']}-{revision[:10]}"
    else:
        repo, revision, step, pinned = MODELS[model]
        if meta["step"] != step or tuple(hashes) != pinned:
            raise ValueError(f"Unexpected weights in {path}. Use --checkpoint for a separate evaluation.")
        if model == "plus" and len(meta.get("train_episodes", [])) != 392:
            raise ValueError(f"Expected the 392 training variants in {path}/jevlocal.json")
        label = model
    print(f"Verified Jev {label}, step {meta['step']} at {path}", flush=True)
    return path, label, {"repo": repo, "revision": revision, "step": meta["step"], "weights_sha256": hashes}


def jobs(args):
    if args.model == "both":
        pairs = [("90", "90"), ("plus", "plus")]
        return pairs + ([("90", "plus"), ("plus", "90")] if args.cross else [])
    suites = NAMES if args.model == "all" else [args.model]
    return [("40" if suite == "pro" else suite, suite) for suite in suites]


def build_command(args, suite, path, out, exclude=None):
    expected = COUNTS[args.mode][suite]
    common = ["--gpus", *map(str, args.gpus), "--checkpoint", path, "--port-base", str(args.port_base),
              "--episode-timeout-s", "900"]
    for option in ("min_free_mib", "policy_min_free_mib"):
        if getattr(args, option) is not None:
            common += ["--" + option.replace("_", "-"), str(getattr(args, option))]
    if args.wait_for_gpus:
        common.append("--wait-for-gpus")
    if args.check_only:
        common.append("--check-only")
    if suite == "robotwin":
        selector = ["--smoke"] if args.mode == "smoke" else ["--trials-per-task", str(expected // 100)]
        return [sys.executable, "-u", "scripts/run_robotwin2.py", "eval", *common,
                "--work-dir", out, "--scene", "both", *selector]
    cmd = [sys.executable, "-u", "scripts/evaluate_libero_checkpoints.py", *common, "--run", out,
           "--output-dir", out, "--local-vision-cuda", "--harness-config", "configs/harness-libero-guard.json",
           "--workers", "1", "--official-initial-states", "--max-agent-feedback-rounds", "0",
           "--profile", NAMES[suite], "--no-plot"]
    if suite in ("40", "90"):
        cmd += ["--trials-per-task", str(max(1, expected // int(suite)))]
        if args.mode == "smoke":
            for name in read_json(ROOT / "configs/libero-experiment.json")["profiles"][NAMES[suite]]:
                cmd += ["--task", name, "0"]
    elif suite == "pro":
        for flag in ("pro_v2", "pro_recheck"):
            if getattr(args, flag, False):
                cmd.append("--" + flag.replace("_", "-"))
        cmd += ["--start-trial", "1", "--trials-per-task", str(max(1, expected // 80))]
        if args.mode == "smoke":
            cmd += ["--pro-smoke"]
    else:
        cmd += ["--plus-exclude-training", exclude]
        if args.mode == "task20":
            cmd += ["--plus-per-base-task", "20"]
        elif args.mode != "full":
            cmd += ["--plus-per-dimension", str(expected // 7)]
    return cmd


def execute(args, cmd, out):
    print(f"GPUs {args.gpus}, log: {out}/run.log")
    monitor = nullcontext() if args.check_only else gpu_samples(out, args.gpus)
    with monitor, (out / "run.log").open("a") as log:
        print(f"Start {out.name}: check_only={args.check_only}, physical GPUs={args.gpus}", file=log, flush=True)
        with subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, cwd=ROOT,
                              env={**os.environ, "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"}) as proc:
            for line in proc.stdout:
                print(line, end="")
                log.write(line)
                log.flush()
            if proc.wait():
                raise SystemExit(f"Evaluation stopped, see {out}/run.log. Repeat this command to resume.")


def run(args, root):
    resolved = {}
    for model, suite in jobs(args):
        if suite != "robotwin":
            required = ("EMERGE_AGENT_PYTHON", "EMERGE_SIM_PYTHON", "OPENPI_PYTHON", "OPENPI_CONFIG",
                        "OPENPI_CHECKPOINT", "SAM3_CHECKPOINT", "VGGT_CHECKPOINT")
            missing = [name for name in required if not os.environ.get(name)]
            if missing:
                setup = "libero90" if suite in ("40", "90") else f"libero_{suite}"
                raise SystemExit(f"Missing {', '.join(missing)}. Check configs/machine.env or run "
                                 f"bash scripts/setup_{setup}.sh --with-eval")
        if model not in resolved:
            resolved[model] = checkpoint(model, args.checkpoint)
        path, label, identity = resolved[model]
        out = root / f"{label}-on-{suite}"
        expected = COUNTS[args.mode][suite]
        config = {**identity, "seed": 7, "suite": suite, "episodes": expected,
                  "timeout_s": 900, "workers": 1, "settle_steps": None if suite == "robotwin" else 10,
                  "exclude_training_revision": None}
        if suite == "pro" and (args.pro_v2 or args.pro_recheck):
            config.update(pro_v2=args.pro_v2, pro_recheck=args.pro_recheck)
        exclude = None
        if suite == "plus":
            if args.checkpoint:
                exclude = path / "jevlocal.json"
                if not read_json(exclude).get("train_episodes"):
                    raise ValueError("For Plus, use the adapted checkpoint with train_episodes or --cross.")
                config["exclude_training_revision"] = file_hash(exclude)
                if args.mode == "full":
                    keys = read_json(exclude)["train_episodes"]
                    config["episodes"] = expected = 10030 - len({tuple(k.split(":")[1:3]) for k in keys})
            else:
                if "plus" not in resolved:
                    resolved["plus"] = checkpoint("plus")
                exclude = resolved["plus"][0] / "jevlocal.json"
                config["exclude_training_revision"] = MODELS["plus"][1]
        if (out / "config.json").exists():
            if read_json(out / "config.json") != config:
                raise ValueError(f"Evaluation identity changed at {out}. Use a separate --output-root.")
        else:
            write_json(out / "config.json", config)
        prior = report_for(out, label, suite, expected, step=config["step"])
        if prior and not prior["pending"] and not args.check_only:
            print(f"Already complete: {out.name}")
            continue
        cmd = build_command(args, suite, path, out, exclude)
        print(f"{out.name}: {expected} episodes", flush=True)
        execute(args, cmd, out)
        result = report_for(out, label, suite, expected, step=config["step"])
        if result is None or (not args.check_only and result["pending"]):
            raise SystemExit(f"Incomplete run: {out}. Inspect run.log and resume with the same command.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=COUNTS)
    parser.add_argument("--model", choices=(*NAMES, "both", "all"), default="both",
                        help="Pro defaults to LIBERO-40. RoboTwin uses the latest formal RoboTwin Jev run.")
    parser.add_argument("--checkpoint", type=Path, help="Use your own Jev checkpoint for the selected benchmark")
    parser.add_argument("--pro-v2", action="store_true", help="Use the aligned PRO observation format")
    parser.add_argument("--pro-recheck", action="store_true", help="Try unused legal tools on uncertain PRO choices")
    parser.add_argument("--cross", action="store_true", help="Compare 90 and Plus on both suites")
    parser.add_argument("--gpus", type=int, nargs=2, metavar=("POLICY", "JEV"))
    parser.add_argument("--min-free-mib", type=int, help="Jev GPU free memory threshold")
    parser.add_argument("--policy-min-free-mib", type=int, help="Policy GPU free memory threshold")
    parser.add_argument("--port-base", type=int, default=18460)
    parser.add_argument("--wait-for-gpus", action="store_true")
    parser.add_argument("--output-root", type=Path, default=ROOT / "artifacts/jev-eval")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--check-only", action="store_true", help="Resolve weights and verify the simulator plan")
    group.add_argument("--summary", action="store_true", help="Refresh results for this mode without model loading")
    group.add_argument("--plan", action="store_true", help="Print budgets only, without downloads or GPU access")
    args = parser.parse_args()
    root = args.output_root.expanduser().resolve() / args.mode
    if (args.pro_v2 or args.pro_recheck) and args.model != "pro":
        parser.error("--pro-v2 and --pro-recheck require --model pro")
    if args.summary:
        return summary(root)
    if args.cross and args.model != "both":
        parser.error("--cross requires --model both")
    if args.checkpoint and args.model in ("both", "all"):
        parser.error("Select a single --model for --checkpoint")
    if args.plan:
        total = 0
        for model, suite in jobs(args):
            count = COUNTS[args.mode][suite]
            if args.checkpoint and args.mode == "full" and suite == "plus":
                count = "all variants excluding this checkpoint's training IDs"
            else:
                total += count
            print(f"{args.checkpoint or model} -> {NAMES[suite]}: {count} episodes")
        if args.model in ("all", "both"):
            print(f"Total: {total} episodes")
        return
    if args.check_only and not args.gpus:
        args.gpus = [0, 1]
    if not args.gpus or min(args.gpus) < 0 or len(set(args.gpus)) != 2:
        parser.error("Specify two distinct physical GPU indices with --gpus POLICY JEV")
    if any(x is not None and x < 1 for x in (args.min_free_mib, args.policy_min_free_mib)):
        parser.error("GPU memory thresholds must be positive")
    if not 1024 <= args.port_base <= 65531:
        parser.error("Select a port base between 1024 and 65531")
    root.mkdir(parents=True, exist_ok=True)
    with (root.parent / "evaluation.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.error("Another evaluation is active. Use --summary for progress.")
        try:
            run(args, root)
        finally:
            summary(root)


if __name__ == "__main__":
    main()
