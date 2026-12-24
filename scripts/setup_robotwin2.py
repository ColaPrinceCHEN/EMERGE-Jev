"""Download immutable RoboTwin 2.0 resources. Never add credentials or binaries to Git."""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import subprocess
import sys
from threading import Event
from zipfile import ZipFile

from emerge_jev.benchmarks.robotwin2 import LOCK, ROOT, base_path, verify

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


# Old curl releases don't retry truncated bodies with --retry. Reopen the
# original URL each time so redirects and the resume offset are both fresh.
TRANSIENT_CURL = {5, 6, 7, 16, 18, 28, 35, 52, 55, 56, 92}
STALL_LIMIT = 16


def fetch_partial(url, partial, size, stop):
    stalls = 0
    while not stop.is_set():
        start = partial.stat().st_size if partial.exists() else 0
        if start >= size:
            return
        print(f"Downloading {partial.name} from {start}/{size} bytes", flush=True)
        result = subprocess.run(
            ["curl", "-fsSL", "--http1.1", "--continue-at", "-", "--connect-timeout", "30",
             "--speed-limit", "1000", "--speed-time", "90", "--write-out", "%{http_code}",
             "--output", partial, url], capture_output=True, text=True)
        end = partial.stat().st_size if partial.exists() else 0
        if end >= size or stop.is_set():
            return
        status = result.stdout.strip()
        code = result.returncode
        retry = (code in TRANSIENT_CURL or code == 0 or
                 (code == 22 and (status in {"408", "429"} or status.startswith("5"))))
        stalls = stalls + 1 if end <= start else 0
        if not retry or stalls >= STALL_LIMIT:
            detail = result.stderr.strip() or f"curl exit {code}, HTTP {status}"
            raise RuntimeError(f"{partial}: stopped at {end}/{size} bytes. {detail}")
        delay = min(60, 2 ** stalls)
        if status == "429":
            delay = max(30, delay)
        print(f"{partial.name}: curl {code}, HTTP {status}, saved {end}/{size} bytes. "
              f"Resuming in {delay}s.", flush=True)
        stop.wait(delay)


def download(url, target, spec, stop):
    if stop.is_set():
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    if not target.exists():
        partial = target.with_name(target.name + ".partial")
        fetch_partial(url, partial, spec["bytes"], stop)
        if stop.is_set():
            return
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
    parser.add_argument("--workers", type=int, default=2, help="Simultaneous downloads (default: 2)")
    setup = parser.add_mutually_exclusive_group()
    setup.add_argument("--eval-only", action="store_true", help="Skip training demonstrations")
    setup.add_argument("--train-only", action="store_true", help="Skip simulation assets and π0.5")
    parser.add_argument("--checkouts-only", action="store_true")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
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
    else:
        base = LOCK["jev_base"]
        url = f"https://huggingface.co/{base['repo']}/resolve/{base['revision']}"
        target = base_path()
        jobs += [(f"{url}/{name}", target / name, spec) for name, spec in base["files"].items()]
    if not args.train_only:
        url = f"https://huggingface.co/{policy['repo']}/resolve/{policy['revision']}"
        jobs += [(f"{url}/{name}", POLICY / name, spec) for name, spec in policy["files"].items()]
        jobs.append((LOCK["tokenizer"]["url"], POLICY / "paligemma_tokenizer.model", LOCK["tokenizer"]))
        jobs += [(f"{source}/{name}", DATA / name, spec) for name, spec in dataset["assets"].items()]
    stop = Event()
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        try:
            futures = [pool.submit(download, *job, stop) for job in jobs]
            for future in as_completed(futures):
                future.result()
        finally:
            stop.set()
    if not args.train_only:
        for name in dataset["assets"]:
            install_asset(DATA / name)
        subprocess.run([sys.executable, "scripts/update_embodiment_config_path.py"], cwd=SIM, check=True)


if __name__ == "__main__":
    main()
