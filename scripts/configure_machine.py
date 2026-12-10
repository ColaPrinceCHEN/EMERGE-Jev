#!/usr/bin/env python3
"""Rewrite machine-local paths after extracting the code on another server.

Only JSON configs and configs/machine.env are written. No packages or model
weights are loaded, and no training, inference or downloads are started.
"""
import argparse
import json
from pathlib import Path
import shlex


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--model-root", type=Path)
    parser.add_argument("--data-root", type=Path)
    parser.add_argument("--env-only", action="store_true", help="Write local environment files without rewriting tracked JSON")
    parser.add_argument("--env-root", type=Path, required=True,
                        help="Parent of jevlocal/, EmergePolicy/ and pi05_server/ conda environments")
    args = parser.parse_args()
    root = args.root.expanduser().resolve()
    models = (args.model_root or root/"checkpoints").expanduser().resolve()
    data = (args.data_root or root/"data").expanduser().resolve()
    envs = args.env_root.expanduser().resolve()
    upstream = root/"third_party/EMERGE-Policy"
    modified = []
    for path in [] if args.env_only else sorted((root/"configs").glob("*.json")):
        config = json.loads(path.read_text())
        network = config.get("network", config)
        if isinstance(network, dict) and "model_path" in network:
            network["model_path"] = str(models/"Qwen3-1.7B")
        if path.name in {"libero-local.json", "libero-plus-local.json", "libero-pro-local.json"}:
            benchmark = path.name.removesuffix("-local.json")
            source = {"libero": root/"third_party/LIBERO", "libero-plus": upstream/"third_party/libero_plus",
                      "libero-pro": upstream/"third_party/libero_pro"}[benchmark]
            config["libero"]["libero_source_path"] = str(source)
            if benchmark == "libero-pro":
                config["libero"]["libero_data_path"] = str(data/"benchmarks/libero-pro-data")
                config["libero"]["libero_environment_cache_path"] = str(data/"benchmarks/libero-pro-environment")
        if path.name == "benchmarks.lock.json":
            config["libero_demonstrations"]["path"] = str(data/"libero")
            if "libero90_demonstrations" in config:
                config["libero90_demonstrations"]["path"] = str(data/"libero90-raw")
            config["libero_source"]["path"] = str(root/"third_party/LIBERO")
            config["libero_pro_data"]["path"] = str(data/"benchmarks/libero-pro-data")
            config["libero_plus_assets"]["archive_directory"] = str(data/"benchmarks/libero-plus-download")
            config["libero_plus_assets"]["assets_directory"] = str(data/"benchmarks/libero-plus-assets")
        previous = path.read_text()
        updated = json.dumps(config, ensure_ascii=False, indent=2)+"\n"
        if updated != previous:
            path.write_text(updated)
            modified.append(path.name)
    values = {
        "PROJECT_ROOT": str(root), "MODEL_ROOT": str(models), "DATA_ROOT": str(data), "ENV_ROOT": str(envs),
        "EMERGE_PROJECT_ROOT": str(root), "EMERGE_MODEL_ROOT": str(models), "EMERGE_DATA_ROOT": str(data),
        "EMERGE_SIM_PYTHON": str(envs/"EmergePolicy/bin/python"),
        "EMERGE_AGENT_PYTHON": str(envs/"jevlocal/bin/python"),
        "EMERGE_PERCEPTION_PYTHON": str(envs/"perception_server/bin/python"),
        "EMERGE_JEV_MODEL_PATH": str(models/"Qwen3-1.7B"),
        "OPENPI_PYTHON": str(envs/"pi05_server/bin/python"),
        "OPENPI_CONFIG": "pi05_libero", "OPENPI_CHECKPOINT": str(models/"pi05_libero_pytorch"),
        "OPENPI_DATA_HOME": str(models/"openpi-cache"),
        "VGGT_CHECKPOINT": str(models/"vggt/model.pt"), "SAM3_CHECKPOINT": str(models/"sam3/model.pt"),
        "PERCEPTION_ENV": "EmergePolicy", "OPENPI_ENV": "pi05_server",
    }
    # Shell quoting is intentional: a project/model path may contain spaces.
    lines = ["# Generated machine-local defaults. Explicit environment overrides take precedence."]
    for key, value in values.items():
        lines.append(f'if [ -z "${{{key}:-}}" ]; then export {key}={shlex.quote(value)}; fi')
    (root/"configs/machine.env").write_text("\n".join(lines)+"\n")
    (root/"configs/machine-paths.json").write_text(json.dumps(values, indent=2)+"\n")
    print(json.dumps({"modified_configs": modified, "machine_environment": str(root/"configs/machine.env"),
                      "paths": values, "training_started": False}, indent=2))


if __name__ == "__main__":
    main()
