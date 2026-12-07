#!/usr/bin/env python3
"""Download resources excluded from a code-only migration bundle.

Existing bundled Python sources (including local LIBERO changes) are preserved.
Official repositories are fetched at pinned commits into a separate cache, and
their BDDL/init/assets directories are linked into the source snapshots.
"""
import argparse
import filecmp
import json
import os
from pathlib import Path
import subprocess


def checkout(url, revision, target):
    if (target/".git").exists():
        result = subprocess.run(["git", "-C", str(target), "rev-parse", "HEAD"], capture_output=True, text=True)
        if result.returncode == 0:
            if result.stdout.strip() != revision:
                raise RuntimeError(f"Cache has a different revision; preserved: {target}")
            return
        origin = subprocess.check_output(["git", "-C", str(target), "remote", "get-url", "origin"], text=True).strip()
        if origin != url:
            raise RuntimeError(f"Incomplete cache has a different remote; preserved: {target}")
        initialize = []
    else:
        if target.exists() and any(target.iterdir()):
            raise FileExistsError(f"Nonempty source cache preserved: {target}")
        target.mkdir(parents=True, exist_ok=True)
        initialize = [["git", "init", str(target)],
                      ["git", "-C", str(target), "remote", "add", "origin", url]]
    env = dict(os.environ, GIT_LFS_SKIP_SMUDGE="1")
    for command in initialize + [
        ["git", "-C", str(target), "fetch", "--depth", "1", "origin", revision],
        ["git", "-C", str(target), "checkout", "--detach", "FETCH_HEAD"],
    ]:
        subprocess.run(command, env=env, check=True)


def link_asset_tree(link, target):
    """Restore missing assets alongside files retained in the source bundle."""
    for asset in sorted(target.iterdir()):
        local = link/asset.name
        if local.is_symlink():
            if local.resolve() != asset.resolve():
                raise RuntimeError(f"Existing resource link points elsewhere: {local}")
        elif not local.exists():
            local.symlink_to(asset.resolve(), target_is_directory=asset.is_dir())
        elif local.is_dir() and asset.is_dir():
            link_asset_tree(local, asset)
        elif not local.is_file() or not asset.is_file() or not filecmp.cmp(local, asset, shallow=False):
            raise FileExistsError(f"Existing resources preserved; inspect before replacing: {local}")


def link_resources(source, cache, names):
    for name in names:
        target = cache/"libero/libero"/name
        link = source/"libero/libero"/name
        if not target.is_dir():
            raise FileNotFoundError(f"Official resource directory missing: {target}")
        link.parent.mkdir(parents=True, exist_ok=True)
        if link.is_symlink():
            if link.resolve() != target.resolve():
                raise RuntimeError(f"Existing resource link points elsewhere: {link}")
            continue
        if name == "assets" and link.is_dir():
            link_asset_tree(link, target)
            continue
        if link.exists():
            raise FileExistsError(f"Existing resources preserved; inspect before replacing: {link}")
        link.symlink_to(target.resolve(), target_is_directory=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path)
    parser.add_argument("--perception-code", action="store_true", help="Also fetch pinned VGGT/SAM3 code")
    parser.add_argument("--plan-only", action="store_true", help="Print the plan without writing/downloading")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    machine = root/"configs/machine-paths.json"
    paths = json.loads(machine.read_text()) if machine.exists() else {}
    data = (args.data_root or Path(paths.get("EMERGE_DATA_ROOT", root/"data"))).expanduser().resolve()
    lock = json.loads((root/"configs/benchmarks.lock.json").read_text())
    upstream = root/"third_party/EMERGE-Policy"
    specs = [
        ("LIBERO", lock["libero_source"], root/"third_party/LIBERO", ["assets", "bddl_files", "init_files"]),
        ("LIBERO-Plus", lock["libero_plus_source"], upstream/"third_party/libero_plus", ["bddl_files", "init_files"]),
        ("LIBERO-Pro", lock["libero_pro_source"], upstream/"third_party/libero_pro", ["assets", "bddl_files", "init_files"]),
    ]
    plan = {"resource_cache": str(data/"source-cache"), "repositories": [
        {"name": name, "url": spec["repository"], "revision": spec["revision"], "link_into": str(source),
         "resource_directories": names} for name, spec, source, names in specs],
        "pro_data": {"repo": lock["libero_pro_data"]["repo"], "revision": lock["libero_pro_data"]["revision"],
                     "destination": str(data/"benchmarks/libero-pro-data")},
        "plus_assets_next_step": "Run download_libero_plus_assets.py and install_libero_plus_assets.py separately",
        "training_started": False}
    print(json.dumps(plan, indent=2), flush=True)
    if args.plan_only:
        return
    for name, spec, source, names in specs:
        cache = data/"source-cache"/name
        checkout(spec["repository"], spec["revision"], cache)
        # If upstream starts storing these resources with Git LFS, materialize
        # only the resource trees (not unrelated checkpoints or datasets).
        pointers = False
        for folder in names:
            for path in (cache/"libero/libero"/folder).rglob("*"):
                if path.is_file() and path.stat().st_size < 1024:
                    with path.open("rb") as stream:
                        if stream.read(48).startswith(b"version https://git-lfs.github.com/spec/v1"):
                            pointers = True
                            break
            if pointers:
                break
        if pointers:
            includes = ",".join(f"libero/libero/{name}/**" for name in names)
            subprocess.run(["git", "-C", str(cache), "lfs", "pull", f"--include={includes}"], check=True)
        link_resources(source, cache, names)
    from huggingface_hub import snapshot_download
    pro = lock["libero_pro_data"]
    snapshot_download(pro["repo"], repo_type="dataset", revision=pro["revision"],
                      local_dir=str(data/"benchmarks/libero-pro-data"), token=False, max_workers=8)
    if args.perception_code:
        manifest = json.loads((root/"migration/source-manifest.json").read_text())
        for spec in manifest["optional_repositories"]:
            checkout(spec["url"], spec["commit"], root/spec["bundle_path"])
    print("Benchmark task resources restored. Plus asset ZIP still needs its separate installer.", flush=True)


if __name__ == "__main__":
    main()
