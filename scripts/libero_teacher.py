#!/usr/bin/env python3
"""Install and locate the frozen LIBERO-90 teacher used in the experiments."""

import hashlib
import json
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory


ROOT = Path(__file__).resolve().parents[1]
LOCK = ROOT / "configs/libero-teacher.lock.json"
RUNTIME_PATH = Path("ollama-runtime/lib/ollama/llama-server")
BLOB_PATH = Path("ollama-models/blobs")


def install_root():
    return Path(os.environ.get("EMERGE_MODEL_ROOT", ROOT / "checkpoints")) / "libero-teacher"


def teacher_files(root=None, weights=None):
    if root is None:
        root = install_root()
        legacy = ROOT / "artifacts/new-server/libero-training-prep-path.txt"
        if not (root / RUNTIME_PATH).is_file() and legacy.is_file():
            root = Path(legacy.read_text().strip())
            if weights is None:
                weights = ROOT / "artifacts/libero40-formal-online/teacher-weights.txt"
    if weights is None:
        blobs = json.loads(LOCK.read_text())["blobs"]
        names = [f"sha256-{blobs[k]['sha256']}" for k in ("model", "projector")]
    else:
        names = weights.read_text().split()
    if len(names) != 2 or any(Path(name).name != name for name in names):
        raise ValueError("The teacher weights file needs two blob filenames, model first and projector second.")
    binary = root / RUNTIME_PATH
    if not binary.is_file() and os.environ.get("LIBERO_LLAMA_SERVER"):
        binary = Path(os.environ["LIBERO_LLAMA_SERVER"]).expanduser().resolve()
    elif not binary.is_file() and root == install_root() and os.environ.get("EMERGE_MODEL_ROOT"):
        sibling = root.parent.parent / "ollama/lib/ollama/llama-server"
        if sibling.is_file():
            binary = sibling
    paths = (binary, *(root / BLOB_PATH / name for name in names))
    for path in paths:
        if not path.is_file() or not path.stat().st_size:
            raise FileNotFoundError(f"Missing LIBERO teacher file: {path}. Run bash scripts/setup_libero90.sh.")
    return paths


def verified(path, spec):
    if path.stat().st_size != spec["bytes"]:
        return False
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024**2), b""):
            digest.update(block)
    return digest.hexdigest() == spec["sha256"]


def download(path, url, spec):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.is_file() and verified(path, spec):
        return
    if path.exists():
        raise ValueError(f"Existing file does not match the lock: {path}")
    partial = path.with_name(path.name + ".partial")
    if not partial.is_file() or partial.stat().st_size != spec["bytes"]:
        subprocess.run(["curl", "--fail", "--location", "--retry", "3", "--continue-at", "-",
                        "--output", str(partial), url], check=True)
    if not verified(partial, spec):
        raise ValueError(f"Downloaded data does not match the lock: {partial}")
    partial.replace(path)


def main():
    root = install_root()
    spec = json.loads(LOCK.read_text())
    runtime, registry = spec["runtime"], spec["registry"]
    for blob in spec["blobs"].values():
        digest = blob["sha256"]
        download(root / BLOB_PATH / f"sha256-{digest}", f"{registry}/sha256:{digest}", blob)
    if not (root / RUNTIME_PATH).is_file():
        archive = root / "ollama-linux-amd64.tar.zst"
        download(archive, runtime["url"], runtime)
        with TemporaryDirectory(prefix=".ollama-", dir=root) as temporary:
            staging = Path(temporary) / "ollama-runtime"
            staging.mkdir()
            subprocess.run(["tar", "--zstd", "-xf", str(archive), "-C", str(staging)], check=True)
            if not (staging / "lib/ollama/llama-server").is_file():
                raise FileNotFoundError("The pinned Ollama archive is missing llama-server")
            staging.rename(root / "ollama-runtime")
    teacher_files(root)
    print(f"Pinned LIBERO teacher ready at {root}.", flush=True)


if __name__ == "__main__":
    main()
