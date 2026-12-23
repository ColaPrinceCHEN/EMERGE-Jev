"""Download immutable RoboTwin 2.0 resources. Never add credentials or binaries to Git."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import subprocess
import sys
from zipfile import ZipFile

from emerge_jev.benchmarks.robotwin2 import LOCK, ROOT, verify

SIM = ROOT / "third_party/RoboTwin"
DATA = ROOT / "data/robotwin2"
POLICY = ROOT / "checkpoints/pi05_robotwin"


def checkout(path, repo, revision):
    if not path.exists():
        path.mkdir(parents=True)
        subprocess.run(["git", "init", "-q", path], check=True)
        subprocess.run(["git", "remote", "add", "origin", repo], cwd=path, check=True)
    if not (path / ".git").exists():
        raise ValueError(f"Expected a Git checkout at {path}")
    head = subprocess.run(["git", "rev-parse", "--verify", "--quiet", "HEAD"], cwd=path, text=True,
                          stdout=subprocess.PIPE).stdout.strip()
    if not head:
        subprocess.run(["git", "fetch", "--depth", "1", "origin", revision], cwd=path, check=True)
        subprocess.run(["git", "checkout", "--detach", revision], cwd=path, check=True)
    elif head != revision:
        raise ValueError(f"{path} has revision {head}. Set up a fresh checkout for {revision}.")


def download(url, target, spec):
    target.parent.mkdir(parents=True, exist_ok=True)
    if not target.exists():
        partial = target.with_name(target.name + ".partial")
        if not partial.exists() or partial.stat().st_size != spec["bytes"]:
            subprocess.run(["curl", "-fsSL", "--retry", "8", "--retry-all-errors", "--continue-at", "-",
                            "--connect-timeout", "30", "--speed-limit", "1000", "--speed-time", "90",
                            "--output", partial, url], check=True)
        verify(partial, spec)
        partial.replace(target)
    else:
        verify(target, spec)
    print(f"Verified {target}", flush=True)


def install_asset(path):
    assets = SIM / "assets"
    marker = assets / f".installed-{path.stem}"
    if marker.exists() and (assets / path.stem).is_dir():
        return
    with ZipFile(path) as archive:
        for item in archive.namelist():
            if not (assets / item).resolve().is_relative_to(assets.resolve()):
                raise ValueError(f"Invalid asset path {item}")
        archive.extractall(assets)
    if not (assets / path.stem).is_dir():
        raise ValueError(f"Missing asset folder for {path}")
    marker.touch()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=6)
    setup = parser.add_mutually_exclusive_group()
    setup.add_argument("--eval-only", action="store_true", help="Skip training demonstrations")
    setup.add_argument("--train-only", action="store_true", help="Skip simulation assets and π0.5")
    parser.add_argument("--checkouts-only", action="store_true")
    args = parser.parse_args()
    checkout(SIM, "https://github.com/RoboTwin-Platform/RoboTwin.git", LOCK["simulator"])
    if not args.train_only:
        checkout(SIM / "envs/curobo", "https://github.com/NVlabs/curobo.git", LOCK["curobo"])
    if args.checkouts_only:
        return
    dataset, policy = LOCK["dataset"], LOCK["policy"]
    source = f"https://huggingface.co/datasets/{dataset['repo']}/resolve/{dataset['revision']}"
    jobs = [(f"{source}/dataset/{task}/demo_clean.zip", DATA / f"{task}.zip", spec)
            for task, spec in dataset["demos"].items()]
    if args.eval_only:
        jobs = []
    if not args.train_only:
        url = f"https://huggingface.co/{policy['repo']}/resolve/{policy['revision']}"
        jobs += [(f"{url}/{name}", POLICY / name, spec) for name, spec in policy["files"].items()]
        jobs.append((LOCK["tokenizer"]["url"], POLICY / "paligemma_tokenizer.model", LOCK["tokenizer"]))
        jobs += [(f"{source}/{name}", DATA / name, spec) for name, spec in dataset["assets"].items()]
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for future in [pool.submit(download, *job) for job in jobs]:
            future.result()
    if not args.train_only:
        for name in dataset["assets"]:
            install_asset(DATA / name)
        subprocess.run([sys.executable, "scripts/update_embodiment_config_path.py"], cwd=SIM, check=True)


if __name__ == "__main__":
    main()
