import importlib.util
import json
from pathlib import Path
import shutil
import subprocess
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]


def script(name):
    spec = importlib.util.spec_from_file_location("migration_"+name, ROOT/"scripts"/(name+".py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_relocation_rewrites_all_models_and_quotes_machine_paths(tmp_path):
    root = tmp_path/"New Project"
    shutil.copytree(ROOT/"configs", root/"configs", ignore=shutil.ignore_patterns("machine.env", "machine-paths.json"))
    models, data, envs = tmp_path/"models $literal", tmp_path/"data directory", tmp_path/"conda envs"
    subprocess.run([sys.executable, str(ROOT/"scripts/configure_machine.py"), "--root", str(root),
                    "--model-root", str(models), "--data-root", str(data), "--env-root", str(envs)],
                   check=True, capture_output=True)
    for path in (root/"configs").glob("*.json"):
        config = json.loads(path.read_text())
        network = config.get("network", config)
        if "model_path" in network:
            assert network["model_path"] == str(models/"Qwen3-1.7B")
    pro = json.loads((root/"configs/libero-pro-local.json").read_text())
    assert pro["libero"]["libero_data_path"] == str(data/"benchmarks/libero-pro-data")
    command = ['bash', '-c', 'unset EMERGE_JEV_MODEL_PATH; source "$1"; printf "%s" "$EMERGE_JEV_MODEL_PATH"',
               'migration-check', str(root/"configs/machine.env")]
    assert subprocess.check_output(command, text=True) == str(models/"Qwen3-1.7B")


def test_resource_links_preserve_code_and_reject_unrelated_data(tmp_path):
    module = script("restore_benchmark_resources")
    source, cache = tmp_path/"snapshot", tmp_path/"download-cache"
    code = source/"libero/libero/benchmark/__init__.py"
    code.parent.mkdir(parents=True)
    code.write_text("# preserved local modification\n")
    (cache/"libero/libero/init_files").mkdir(parents=True)
    module.link_resources(source, cache, ["init_files"])
    module.link_resources(source, cache, ["init_files"])
    assert (source/"libero/libero/init_files").resolve() == cache/"libero/libero/init_files"
    assert code.read_text() == "# preserved local modification\n"
    with pytest.raises(RuntimeError, match="elsewhere"):
        other = tmp_path/"other"
        (other/"libero/libero/init_files").mkdir(parents=True)
        module.link_resources(source, other, ["init_files"])


def test_code_bundle_filters_keep_loaders_but_drop_resources():
    allowed = script("package_transfer").allowed
    for name in ["assets/model.pt", "data/episodes.parquet", "libero/libero/init_files/task.pruned_init",
                 "libero/libero/bddl_files/task.bddl", ".venv/site-packages/model.py", "configs/machine.env"]:
        assert not allowed(Path(name))
    assert allowed(Path("src/agent/datasets/loader.py"))
    assert allowed(Path("src/agent/model.py"))
