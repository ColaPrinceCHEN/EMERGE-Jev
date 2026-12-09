"""Split LIBERO-Plus adaptation by canonical task across all perturbations."""

from hashlib import sha256
from pathlib import Path
from runpy import run_path

from ..io import read_json


def checked_plus_protocol(protocol):
    splits = protocol["splits"]
    if set(splits) != {"train", "dev", "test"}:
        raise ValueError("Plus requires train, dev and test splits")
    counts = [split["base_tasks_per_suite"] for split in splits.values()]
    if any(type(count) is not int or count < 1 for count in counts) or sum(counts) != 10:
        raise ValueError("Allocate all ten canonical tasks in every suite to nonempty splits")
    for split in ("train", "dev"):
        count = splits[split]["episodes_per_dimension"]
        if type(count) is not int or count < 1:
            raise ValueError("Plus collection budgets must be positive integers")
    return protocol


def split_categories(runner, source, canonical_source, protocol):
    canonical_map = Path(canonical_source) / "libero/libero/benchmark/libero_suite_task_map.py"
    names = run_path(str(canonical_map))["libero_task_map"]
    classification = read_json(runner._task_classification_path(source))
    categories = {split: {} for split in ("train", "dev", "test")}
    parents = {}
    for suite in runner.LIBERO_PLUS_SUITES:
        canonical_tasks = sorted(names[suite], key=lambda name: sha256(
            f"{protocol['seed']}:{suite}:{name}".encode()).digest())
        if len(canonical_tasks) != 10 or len(set(canonical_tasks)) != 10:
            raise ValueError(f"Plus needs the ten unique canonical tasks for {suite}")
        assignment, start = {}, 0
        for split in categories:
            count = protocol["splits"][split]["base_tasks_per_suite"]
            assignment.update((name, split) for name in canonical_tasks[start:start + count])
            categories[split][suite] = {}
            start += count
        prefixes = sorted(canonical_tasks, key=len, reverse=True)
        for entry in classification[suite]:
            name, index, dimension = entry["name"], int(entry["id"]) - 1, entry["category"]
            parent = next((item for item in prefixes if name.lower().startswith(item.lower() + "_")), None)
            if parent is None or index < 0 or (suite, index) in parents or dimension not in runner.DIMENSION_ORDER:
                raise ValueError(f"Unrecognized or duplicate Plus variant: {suite}/{name}")
            parents[suite, index] = parent
            categories[assignment[parent]][suite][index] = dimension
    return categories, parents
