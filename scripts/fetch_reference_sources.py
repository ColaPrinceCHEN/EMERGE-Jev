#!/usr/bin/env python3
"""Checkout the pinned external runtime and apply the project patches."""

import argparse
import json
from pathlib import Path
import subprocess

from restore_benchmark_resources import checkout


def apply_patch(repository, patch):
    command = ["git", "-C", str(repository), "apply"]
    installed = subprocess.run([*command, "--reverse", "--check", str(patch)], capture_output=True)
    if installed.returncode == 0:
        return
    subprocess.run([*command, "--check", str(patch)], check=True)
    subprocess.run([*command, str(patch)], check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--perception-code", action="store_true", help="Also checkout VGGT and SAM3.")
    parser.add_argument("--benchmark", choices=("all", "libero90", "libero-pro", "libero-plus"), default="all")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    migration = root / "migration"
    manifest = json.loads((migration / "source-manifest.json").read_text())
    sources = manifest["repositories"]
    names = {"libero90": {"EMERGE-Policy", "openpi", "LIBERO"},
             "libero-pro": {"EMERGE-Policy", "openpi", "libero_pro"},
             "libero-plus": {"EMERGE-Policy", "openpi", "libero_plus", "LIBERO", "imagemagick_env"}}
    if args.benchmark in names:
        sources = [entry for entry in sources if entry["name"] in names[args.benchmark]]
    if args.perception_code:
        sources += manifest["optional_repositories"]
    for entry in sources:
        checkout(entry["url"], entry["commit"], root / entry["bundle_path"])
    for name in ("EMERGE-Policy", "LIBERO") if args.benchmark in {"all", "libero90"} else ("EMERGE-Policy",):
        apply_patch(root / "third_party" / name, migration / f"{name}-local.patch")


if __name__ == "__main__":
    main()
