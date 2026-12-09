#!/usr/bin/env python3
"""Verify and extract the official asset archive without overwriting a checkout."""
import argparse
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import shutil
import stat
import zipfile


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--destination", type=Path, required=True,
                        help="Empty destination directory for the extracted assets")
    parser.add_argument("--source", type=Path, required=True, help="LIBERO-Plus checkout")
    args = parser.parse_args()
    destination = args.destination.resolve()
    source_assets = args.source.resolve()/"libero/libero/assets"
    installed = destination/".installation.json"
    if installed.is_file():
        if source_assets.resolve() != destination:
            raise RuntimeError("Installed asset directory is not linked to the selected source")
        print("Assets are already installed.")
        return
    receipt = json.loads(args.archive.with_name("assets.download.json").read_text())
    if not receipt["verified"] or args.archive.stat().st_size != receipt["bytes"]:
        raise ValueError("Missing or invalid verified-download receipt")
    if destination.exists() and any(destination.iterdir()):
        raise FileExistsError("Nonempty destination preserved; inspect before retrying installation")
    if source_assets.exists() or source_assets.is_symlink():
        raise FileExistsError(f"Existing source assets preserved: {source_assets}")
    digest = hashlib.sha256()
    with args.archive.open("rb") as stream:
        for block in iter(lambda: stream.read(8*1024**2), b""):
            digest.update(block)
    if digest.hexdigest() != receipt["sha256"]:
        raise ValueError("Archive SHA256 no longer matches the official download")
    with zipfile.ZipFile(args.archive) as archive:
        members = archive.infolist()
        # The official ZIP includes the author's original directory prefix.
        # Find its single assets/ subtree and strip only that shared prefix.
        prefixes = set()
        for member in members:
            path = PurePosixPath(member.filename)
            if path.is_absolute() or ".." in path.parts or stat.S_ISLNK(member.external_attr >> 16):
                raise ValueError(f"Unsafe archive member: {member.filename}")
            if "assets" in path.parts:
                prefixes.add(path.parts[:path.parts.index("assets")+1])
        if len(prefixes) != 1:
            raise ValueError("Archive does not contain one unambiguous assets subtree")
        prefix = PurePosixPath(*prefixes.pop())
        for member in members:
            path = PurePosixPath(member.filename)
            if not path.is_relative_to(prefix):
                raise ValueError(f"Unexpected archive member outside assets: {member.filename}")
        required = sum(m.file_size for m in members)
        destination.parent.mkdir(parents=True, exist_ok=True)
        if shutil.disk_usage(destination.parent).free < required + 512*1024**2:
            raise RuntimeError("Not enough disk space to extract the asset archive")
        stage = destination.with_name(destination.name+".extracting")
        if stage.exists():
            raise FileExistsError(f"Previous extraction staging directory preserved: {stage}")
        stage.mkdir()
        print(json.dumps({"extracting_files": len(members), "uncompressed_GiB": required/1024**3}), flush=True)
        extracted = stage/"assets"
        extracted.mkdir()
        for member in members:
            relative = PurePosixPath(member.filename).relative_to(prefix)
            target = extracted/relative
            if member.is_dir():
                target.mkdir(parents=True, exist_ok=True)
            else:
                target.parent.mkdir(parents=True, exist_ok=True)
                with archive.open(member) as reader, target.open("wb") as writer:
                    shutil.copyfileobj(reader, writer, length=1024**2)
        for name in ["articulated_objects", "new_objects", "scenes", "stable_hope_objects",
                     "stable_scanned_objects", "textures", "turbosquid_objects"]:
            if not (extracted/name).is_dir():
                raise FileNotFoundError(f"Extracted assets missing {name}")
        if destination.exists():
            destination.rmdir()
        os.replace(extracted, destination)
        stage.rmdir()
    source_assets.symlink_to(destination, target_is_directory=True)
    installed.write_text(json.dumps({**receipt, "source": str(args.source.resolve()),
                                    "archive_prefix": str(prefix),
                                    "extracted_bytes": required, "archive_members": len(members),
                                    "zip_crc_verified": True}, indent=2)+"\n")
    print(json.dumps({"installed": str(destination), "linked_from": str(source_assets)}), flush=True)


if __name__ == "__main__":
    main()
