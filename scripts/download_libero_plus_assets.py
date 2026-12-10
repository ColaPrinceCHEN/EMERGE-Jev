#!/usr/bin/env python3
"""Resume official LIBERO-Plus assets with bounded parallel HTTP ranges.

Requires requests and huggingface_hub. No credentials or alternative mirrors are
needed. A completed file is accepted only after the official LFS SHA256 matches.
"""
import argparse
import concurrent.futures
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import threading
import time

import requests
from huggingface_hub import HfApi, hf_hub_url

LOCK = json.loads((Path(__file__).resolve().parents[1] / "configs/benchmarks.lock.json").read_text())["libero_plus_assets"]
REPO, REVISION = LOCK["repo"], LOCK["revision"]


def atomic_json(path, data):
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(data, indent=2) + "\n")
    os.replace(tmp, path)


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024**2), b""):
            digest.update(block)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=32)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    root = args.directory.resolve()
    root.mkdir(parents=True, exist_ok=True)
    info = HfApi(endpoint="https://huggingface.co", token=False).dataset_info(
        REPO, revision=REVISION, files_metadata=True, timeout=60)
    item = next(f for f in info.siblings if f.rfilename == "assets.zip")
    expected_hash = item.lfs.sha256
    if item.size != LOCK["bytes"] or expected_hash != LOCK["sha256"]:
        raise ValueError("LIBERO-Plus asset metadata differs from configs/benchmarks.lock.json")
    destination = root / "assets.zip"
    if destination.is_file():
        if destination.stat().st_size == item.size and sha256(destination) == expected_hash:
            atomic_json(root / "assets.download.json", {
                "repo": REPO, "revision": REVISION, "file": "assets.zip", "bytes": item.size,
                "sha256": expected_hash, "verified": True,
            })
            print("Official asset archive already verified.", flush=True)
            return
        raise RuntimeError("Existing assets.zip failed verification; preserved for inspection")
    chunk = 4 * 1024**2
    partial = root / "assets.zip.partial"
    manifest = root / "assets.zip.progress.json"
    completed = set()
    if manifest.is_file() and partial.is_file() and partial.stat().st_size == item.size:
        previous = json.loads(manifest.read_text())
        if (previous["revision"], previous["size"], previous["chunk"]) == (REVISION, item.size, chunk):
            completed = set(previous["completed"])
    count = (item.size + chunk - 1) // chunk
    if any(not isinstance(i, int) or not 0 <= i < count for i in completed):
        raise ValueError("Invalid resume manifest")
    remaining = item.size - sum(min(chunk, item.size-i*chunk) for i in completed)
    if shutil.disk_usage(root).free < remaining + 512*1024**2:
        raise RuntimeError("Insufficient disk space for the asset archive")
    fd = os.open(partial, os.O_RDWR | os.O_CREAT, 0o664)
    os.ftruncate(fd, item.size)
    local = threading.local()
    stop = threading.Event()
    done_bytes = [item.size - remaining]
    url = hf_hub_url(REPO, "assets.zip", repo_type="dataset", revision=REVISION)

    def persist():
        atomic_json(manifest, {"repo": REPO, "revision": REVISION,
                              "size": item.size, "chunk": chunk, "completed": sorted(completed)})

    def heartbeat():
        while not stop.wait(25):
            print(json.dumps({"downloaded_GiB": round(done_bytes[0]/1024**3, 3),
                              "total_GiB": round(item.size/1024**3, 3)}), flush=True)

    def fetch(index):
        start = index * chunk
        end = min(start + chunk, item.size) - 1
        if not hasattr(local, "session"):
            local.session = requests.Session()
        for attempt in range(6):
            try:
                with local.session.get(
                    url + f"?download=true&segment={start}-{end}&attempt={attempt}",
                    headers={"Range": f"bytes={start}-{end}", "Accept-Encoding": "identity"},
                    stream=True, timeout=(20, 45),
                ) as response:
                    response.raise_for_status()
                    match = re.fullmatch(r"bytes (\d+)-(\d+)/(\d+)", response.headers.get("Content-Range", ""))
                    if response.status_code != 206 or not match or tuple(map(int, match.groups())) != (start, end, item.size):
                        raise RuntimeError("Server returned an unexpected byte range")
                    cursor = start
                    started = time.monotonic()
                    for block in response.iter_content(256*1024):
                        if time.monotonic()-started > 90:
                            raise TimeoutError("Range transfer deadline")
                        if cursor + len(block) > end + 1:
                            raise RuntimeError("Range overrun")
                        view = memoryview(block)
                        while view:
                            n = os.pwrite(fd, view, cursor)
                            if n <= 0:
                                raise OSError("Short write")
                            cursor += n
                            view = view[n:]
                    if cursor != end + 1:
                        raise RuntimeError("Truncated range")
                return index, end-start+1
            except Exception as error:
                if attempt == 5:
                    # Avoid printing signed CDN URLs or environment credentials.
                    raise RuntimeError(f"Range {index} failed: {type(error).__name__}") from None
                print(json.dumps({"retry_part": index, "attempt": attempt+1,
                                  "error": type(error).__name__}), flush=True)
                time.sleep(min(2**attempt, 8))

    progress = threading.Thread(target=heartbeat, daemon=True)
    progress.start()
    try:
        persist()
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
            pending = [pool.submit(fetch, i) for i in range(count) if i not in completed]
            for future in concurrent.futures.as_completed(pending):
                index, size = future.result()
                completed.add(index)
                done_bytes[0] += size
                persist()
        os.fsync(fd)
    finally:
        os.close(fd)
        stop.set()
        progress.join(timeout=2)
    actual = sha256(partial)
    if actual != expected_hash:
        raise RuntimeError("Official SHA256 mismatch; partial archive preserved")
    os.replace(partial, destination)
    manifest.unlink()
    atomic_json(root / "assets.download.json", {
        "repo": REPO, "revision": REVISION, "file": "assets.zip", "bytes": item.size,
        "sha256": actual, "verified": True,
    })
    print(json.dumps({"complete": str(destination), "sha256_verified": True}), flush=True)


if __name__ == "__main__":
    main()
