"""Collect teacher-label inputs on LIBERO-Plus training and validation variants."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from .libero_series import load_runner
from .plus_protocol import checked_plus_protocol, split_categories
from ..io import read_json


ROOT = Path(__file__).resolve().parents[3]


def plan(work, driver, protocol, canonical_source):
    base, runner = load_runner("libero-plus", ROOT / "third_party/EMERGE-Policy")
    source = (ROOT / driver["libero"]["libero_source_path"]).resolve()
    runner._ensure_imagemagick_env()
    runner._install_robosuite_compat()
    from .collect_libero_stream import initial_id

    base._prepare_libero_config(work, source)
    categories, parents = split_categories(runner, source, canonical_source, protocol)
    dimensions = list(runner.DIMENSION_ORDER)
    splits = {}
    for split in ("train", "dev"):
        count = protocol["splits"][split]["episodes_per_dimension"]
        selected = runner._select_task_ids_by_dimension(categories[split], dimensions,
                                                         episodes_per_dimension=count, seed=protocol["seed"])
        specs = runner._build_dimension_specs(selected_task_ids=selected, dimensions=dimensions,
                                              start_trial=0, seed=protocol["seed"])
        runner._validate_bddl_sources(specs)
        if len(specs) != count * len(dimensions):
            raise ValueError(f"Incomplete Plus task coverage in {split}")
        for spec in specs:
            spec.update(benchmark="libero-plus", base_suite=spec["suite"],
                        canonical_task=parents[spec["suite"], spec["task_id"]],
                        initial_state_id=initial_id(spec["initial_state"]))
        splits[split] = specs
    return splits, sum(map(len, categories["test"].values()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work-dir", required=True, type=Path)
    parser.add_argument("--driver-config", required=True, type=Path)
    parser.add_argument("--protocol", required=True, type=Path)
    parser.add_argument("--canonical-libero-source", required=True, type=Path)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("workers must be positive")
    work = args.work_dir.resolve()
    work.mkdir(parents=True, exist_ok=True)
    driver = read_json(args.driver_config)
    protocol = checked_plus_protocol(read_json(args.protocol))
    splits, test_size = plan(work, driver, protocol, args.canonical_libero_source)
    from .collect_libero_pro import collect, write_plan

    write_plan(work, splits, protocol, args.driver_config)
    budgets = read_json(ROOT / "configs/libero-experiment.json")["suites"]
    print(f"Plus split sizes: train={len(splits['train'])}, dev={len(splits['dev'])}, test={test_size}", flush=True)
    if args.check_only:
        representatives = {spec["dimension"]: spec for spec in splits["dev"]}
        for spec in representatives.values():
            collect(work, "dev", spec, driver, protocol, budgets, reset_only=True)
        return
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for split in ("dev", "train"):
            for _ in pool.map(lambda spec: collect(work, split, spec, driver, protocol, budgets), splits[split]):
                pass


if __name__ == "__main__":
    main()
