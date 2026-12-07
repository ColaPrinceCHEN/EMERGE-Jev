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
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    migration = root / "migration"
    manifest = json.loads((migration / "source-manifest.json").read_text())
    sources = manifest["repositories"]
    if args.perception_code:
        sources += manifest["optional_repositories"]
    for entry in sources:
        checkout(entry["url"], entry["commit"], root / entry["bundle_path"])
    for name in ("EMERGE-Policy", "LIBERO"):
        apply_patch(root / "third_party" / name, migration / f"{name}-local.patch")


if __name__ == "__main__":
    main()
