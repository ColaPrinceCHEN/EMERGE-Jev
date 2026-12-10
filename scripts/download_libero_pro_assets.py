#!/usr/bin/env python3
"""Download Jev initialization, optional Pro data, and evaluation weights."""

import argparse
import hashlib
import json
import os
from pathlib import Path

from huggingface_hub import hf_hub_download, snapshot_download


ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark", choices=("libero90", "libero-pro", "libero-plus"), default="libero-pro")
    parser.add_argument("--with-eval", action="store_true", help="Download the VGGT and SAM3 evaluation weights")
    args = parser.parse_args()
    models = Path(os.environ.get("EMERGE_MODEL_ROOT", ROOT / "checkpoints"))
    data = Path(os.environ.get("EMERGE_DATA_ROOT", ROOT / "data"))
    if args.benchmark == "libero90":
        qwen = Path(os.environ.get("EMERGE_JEV_MODEL_PATH", models / "Qwen3-1.7B"))
        snapshot_download("Qwen/Qwen3-1.7B", revision="70d244cc86ccca08cf5af4e1e306ecf908b1ad5e",
                          token=False, local_dir=qwen, allow_patterns=["*.json", "*.safetensors", "*.txt"])
        if not args.with_eval:
            return
    if args.benchmark == "libero-pro":
        pro = json.loads((ROOT / "configs/benchmarks.lock.json").read_text())["libero_pro_data"]
        snapshot_download(pro["repo"], repo_type="dataset", revision=pro["revision"], token=False,
                          allow_patterns=["bddl_files/*_swap/*.bddl", "bddl_files/*_task/*.bddl",
                                          "init_files/*_swap/*", "init_files/*_task/*"],
                          local_dir=data / "benchmarks/libero-pro-data")
    path = Path(snapshot_download("ColaPrince/EMERGE-Jev-LIBERO40",
                                  revision="fb24075d99c55b17866d1f7ccc92764b54221565", token=True,
                                  local_dir=models / "emerge-jev-libero40"))
    if json.loads((path / "jevlocal.json").read_text())["step"] != 25854:
        raise ValueError("The expected LIBERO-40 initialization checkpoint is step 25854")
    print(f"Jev initialization: {path}", flush=True)
    if args.with_eval:
        lock = json.loads((ROOT / "migration/optional-models.lock.json").read_text())
        for repo, folder in (("facebook/VGGT-1B", "vggt"), ("facebook/sam3", "sam3")):
            spec = lock[repo]
            weights = models / folder / spec["file"]
            if not weights.is_file():
                weights = Path(hf_hub_download(repo, spec["file"], revision=spec["revision"],
                                               local_dir=models / folder))
            with weights.open("rb") as stream:
                checksum = hashlib.file_digest(stream, "sha256").hexdigest()
            if weights.stat().st_size != spec["bytes"] or checksum != spec["sha256"]:
                raise ValueError(f"Perception checkpoint does not match the pinned release: {weights}")
            if repo == "facebook/sam3":
                link = weights.with_name("model.pt")
                if not link.exists() and not link.is_symlink():
                    link.symlink_to(weights.name)
                if link.resolve() != weights.resolve():
                    raise ValueError(f"SAM3 path is already bound to another file: {link}")


if __name__ == "__main__":
    main()
