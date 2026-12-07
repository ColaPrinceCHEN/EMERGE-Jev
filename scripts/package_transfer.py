#!/usr/bin/env python3
"""Build a code-only tar.gz, with source provenance and per-file SHA256s.

No symlinks, Git databases, model parameters, simulator assets, BDDL/init data,
environments, private .env files, dataset files or runtime outputs are copied.
"""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import tarfile
import tempfile
from datetime import datetime, timezone

SKIP_DIRS = {".git", ".venv", "venv", ".env", ".cache", "__pycache__", ".pytest_cache", "node_modules",
             "data", "datasets", "dataset", "results", "outputs", "runs", "logs", "artifacts", "checkpoints",
             "assets", "bddl_files", "init_files", "dist", "build", "transfer"}
SKIP_SUFFIXES = {".pyc", ".pyo", ".safetensors", ".pt", ".pth", ".bin", ".onnx", ".pkl", ".pickle",
                 ".npy", ".npz", ".hdf5", ".h5", ".parquet", ".arrow", ".mp4", ".avi", ".mov",
                 ".png", ".jpg", ".jpeg", ".gif", ".webp", ".pdf", ".obj", ".msh", ".stl",
                 ".zip", ".gz", ".bz2", ".xz", ".tar", ".init", ".pruned_init", ".log"}


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8*1024**2), b""):
            h.update(block)
    return h.hexdigest()


def git(repo, *args):
    return subprocess.check_output(["git", "-C", str(repo), *args])


def allowed(path, *, own=False):
    hard_skip = {".git", ".venv", "venv", ".env", ".cache", "__pycache__", ".pytest_cache", "node_modules"}
    if any(part in hard_skip or part.endswith(".egg-info") for part in path.parts[:-1]):
        return False
    if any(part in SKIP_DIRS for part in path.parts[:-1]) and path.suffix not in {".py", ".sh", ".toml"}:
        return False  # Retain Python loaders/generators, not their datasets/results.
    if path.name in {".git", "machine.env", "machine-paths.json"} or path.name.startswith(".env"):
        return False
    if path.suffix.lower() in SKIP_SUFFIXES:
        return False
    if path.suffix.lower() == ".jsonl" and not (own and path.parts[0] == "examples"):
        return False
    return True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--jevharness-source", type=Path)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    archive = args.output.expanduser().resolve()
    archive.parent.mkdir(parents=True, exist_ok=True)
    if archive.exists():
        raise FileExistsError(archive)
    references = json.loads((root/"references.lock.json").read_text())
    benchmarks = json.loads((root/"configs/benchmarks.lock.json").read_text())
    upstream = root/"third_party/EMERGE-Policy"
    repos = []
    for name, spec in references["repositories"].items():
        source = args.jevharness_source if name == "JevHarness" and args.jevharness_source else root/spec["path"]
        repos.append((name, source, Path(spec["path"]), spec["url"], spec["commit"]))
    for name, rel, url in [
        ("openpi", "third_party/openpi", "https://github.com/Physical-Intelligence/openpi.git"),
        ("libero_plus", "third_party/libero_plus", benchmarks["libero_plus_source"]["repository"]),
        ("libero_pro", "third_party/libero_pro", benchmarks["libero_pro_source"]["repository"]),
        ("imagemagick_env", "third_party/imagemagick_env", benchmarks["imagemagick"]["repository"]),
    ]:
        source = upstream/rel
        repos.append((name, source, source.relative_to(root), url, git(source, "rev-parse", "HEAD").decode().strip()))
    source = Path(benchmarks["libero_source"]["path"])
    repos.append(("LIBERO", source, Path("third_party/LIBERO"), benchmarks["libero_source"]["repository"],
                  benchmarks["libero_source"]["revision"]))
    optional = []
    for name in ("vggt", "sam3"):
        rel = "third_party/"+name
        entry = git(upstream, "ls-tree", "HEAD", rel).decode().split()
        optional.append({"name": name, "url": f"https://github.com/facebookresearch/{name}.git",
                         "commit": entry[2], "bundle_path": str(Path("third_party/EMERGE-Policy")/rel)})
    with tempfile.TemporaryDirectory(prefix="emerge-code-bundle-") as temp:
        bundle = Path(temp)/"EMERGE-Jev"
        bundle.mkdir()
        copied, omitted = [], 0

        def copy(source, relative):
            nonlocal omitted
            if source.is_symlink() or not source.is_file():
                omitted += 1
                return
            if source.stat().st_size > 8*1024**2:
                raise RuntimeError(f"Unexpected large source file; inspect before packaging: {source}")
            target = bundle/relative
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, target)
            copied.append(str(relative))

        for folder in ["src", "scripts", "configs", "docs", "tests", "examples", "migration"]:
            for source in sorted((root/folder).rglob("*")):
                relative = source.relative_to(root)
                if allowed(relative, own=True):
                    copy(source, relative)
        for source in root.iterdir():
            if source.is_file() and source.suffix in {".md", ".toml", ".txt", ".json"}:
                copy(source, Path(source.name))
        copy(root/".gitignore", Path(".gitignore"))
        provenance = []
        for name, source, destination, url, revision in repos:
            if not source.is_dir():
                raise FileNotFoundError(f"Source checkout required for code bundle: {source}")
            actual = git(source, "rev-parse", "HEAD").decode().strip()
            if actual != revision:
                raise RuntimeError(f"Source revision mismatch: {name}: {actual} != {revision}")
            paths = git(source, "ls-files", "-z").decode().split("\0")
            before = len(copied)
            for name_in_repo in paths:
                if not name_in_repo:
                    continue
                relative = Path(name_in_repo)
                if name in {"JevAgentHarness", "OpenRLCD"} and relative.suffix in {".json", ".jsonl"}:
                    continue  # Reference benchmark inventories/corpora are not runtime code.
                if allowed(relative):
                    copy(source/relative, destination/relative)
            status = git(source, "status", "--porcelain", "--untracked-files=no").decode()
            provenance.append({"name": name, "url": url, "commit": revision, "bundle_path": str(destination),
                               "included_files": len(copied)-before, "tracked_worktree_changes": status.splitlines()})
            if name == "LIBERO":
                patch = git(source, "diff", "--", "libero/libero/benchmark/__init__.py")
                patch_path = bundle/"migration/LIBERO-local.patch"
                patch_path.parent.mkdir(exist_ok=True)
                patch_path.write_bytes(patch)
        manifest = {"created_utc": datetime.now(timezone.utc).isoformat(), "code_only": True,
                    "git_history_included": False, "models_included": False, "datasets_included": False,
                    "environments_included": False, "repositories": provenance,
                    "optional_repositories": optional, "training_started": False}
        (bundle/"migration/source-manifest.json").write_text(json.dumps(manifest, indent=2)+"\n")
        files = sorted(p for p in bundle.rglob("*") if p.is_file())
        hashes = [f"{digest(path)}  {path.relative_to(bundle).as_posix()}" for path in files]
        (bundle/"SHA256SUMS").write_text("\n".join(hashes)+"\n")
        with tarfile.open(archive, "w:gz", compresslevel=6, dereference=False) as tar:
            for path in sorted(bundle.rglob("*")):
                if path.is_file():
                    tar.add(path, arcname=str(Path("EMERGE-Jev")/path.relative_to(bundle)), recursive=False)
        with tarfile.open(archive, "r:gz") as tar:
            members = tar.getmembers()
            if any(not m.isfile() or m.name.startswith("/") or ".." in Path(m.name).parts for m in members):
                raise RuntimeError("Bundle contains a non-file or unsafe member")
        checksum = digest(archive)
        archive.with_name(archive.name+".sha256").write_text(f"{checksum}  {archive.name}\n")
        guide = root/"docs/MIGRATION_ZH.md"
        shutil.copy2(guide, archive.parent/"MIGRATION_ZH.md")
        report = {**manifest, "archive": str(archive), "archive_sha256": checksum,
                  "compressed_bytes": archive.stat().st_size, "source_file_count": len(members),
                  "uncompressed_bytes": sum(m.size for m in members)}
        archive.with_name(archive.name+".manifest.json").write_text(json.dumps(report, indent=2)+"\n")
        print(json.dumps({k:report[k] for k in ["archive", "archive_sha256", "compressed_bytes", "source_file_count",
                                               "uncompressed_bytes", "models_included", "datasets_included"]}, indent=2))


if __name__ == "__main__":
    main()
