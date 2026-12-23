"""Read completed episodes without starting any model or simulator."""
from collections import defaultdict
from statistics import mean

from emerge_jev.io import publish, read_json, write_json
from summarize_libero40 import SUITES, read_results, summarize

FOLDERS = {"40": SUITES, "90": ("libero_90",), "plus": ("libero-plus",), "pro": ("libero-pro",)}
STEPS = {"40": 25854, "90": 19394, "plus": 5394}


def metrics(rows, expected):
    result = summarize(rows, expected)
    valid = [r for r in rows if not r["termination_reason"].startswith("infrastructure_error:")]
    for metric, field in (("mean_rollout_s", "rollout_duration_s"), ("mean_episode_s", "duration_s")):
        result[metric] = mean(r[field] for r in valid) if valid else None
    result["timeouts"] = sum(r["termination_reason"] == "episode_timeout" for r in valid)
    return result


def robotwin_results(out, expected):
    path = out / "plan.json"
    if not path.exists():
        return None
    plan = read_json(path)
    if len(plan["tasks"]) * len(plan["scenes"]) * plan["trials"] != expected:
        raise ValueError(f"Unexpected RoboTwin plan at {path}")
    groups = {}
    all_rows = []
    for scene in plan["scenes"]:
        rows = []
        for task in plan["tasks"]:
            for trial in range(plan["trials"]):
                result = out / "validation" / scene / task / f"trial-{trial:03d}" / "result.json"
                error = result.with_name("error.json")
                if not result.exists() and not error.exists():
                    continue
                row = read_json(result if result.exists() else error)
                if (row["scene"], row["task"], row["trial"]) != (scene, task, trial):
                    raise ValueError(f"Unexpected RoboTwin result at {result}")
                elapsed = row["duration_s"]
                rows.append({**row, "rollout_duration_s": elapsed, "duration_s": row["episode_s"],
                             "time_to_success_s": elapsed if row["success"] else None,
                             "action_steps": row["steps"]})
        groups[scene] = metrics(rows, len(plan["tasks"]) * plan["trials"])
        all_rows.extend(rows)
    return {**metrics(all_rows, expected), "by_scene": groups}


def report_for(out, model, suite, expected, *, step=None):
    if suite == "robotwin":
        return robotwin_results(out, expected)
    step = step if step is not None else STEPS[model]
    folder = out / "validation" / f"step-{step:06d}"
    rows, groups = [], {}
    seen = set()
    for name in FOLDERS[suite]:
        plan = folder / name / "evaluation_plan.json"
        if not plan.is_file():
            if suite == "40" and (folder / name / "results.jsonl").exists():
                raise ValueError(f"Missing plan for saved results at {plan}")
            continue
        keys = read_json(plan)["episode_keys"]
        planned = set(keys)
        records = read_results([folder], name)
        if (len(keys) != expected // len(FOLDERS[suite]) or len(planned) != len(keys)
                or seen & planned or {r["episode_key"] for r in records} - planned):
            raise ValueError(f"Unexpected episode selection in {folder / name}")
        seen.update(planned)
        rows.extend(records)
        groups[name] = metrics(records, len(keys))
    if not seen:
        return None
    report = metrics(rows, expected)
    if suite in ("plus", "pro"):
        counts = defaultdict(int)
        for key in seen:
            counts[key.split(":")[0]] += 1
        if len(counts) != (7 if suite == "plus" else 2):
            raise ValueError(f"Unexpected perturbation dimensions in {folder}")
        report["by_dimension"] = {
            group: metrics([r for r in rows if r["episode_key"].startswith(group + ":")], counts[group])
            for group in sorted(counts)}
    else:
        report["by_suite"] = groups
    return report


def paired(root, suite):
    """Compare only identical episode IDs, states and action budgets."""
    tables = []
    for model in ("90", "plus"):
        folder = root / f"{model}-on-{suite}" / "validation" / f"step-{STEPS[model]:06d}"
        rows = read_results([folder], FOLDERS[suite][0])
        tables.append({r["episode_key"]: r for r in rows
                       if not r["termination_reason"].startswith("infrastructure_error:")})
    left, right = tables
    common = left.keys() & right.keys()
    if not common:
        return None
    for key in common:
        if any(left[key][field] != right[key][field] for field in ("initial_state_sha256", "max_action_steps")):
            raise ValueError(f"Unmatched episodes: {key}")
    wins = [sum(t[k]["success"] and not other[k]["success"] for k in common)
            for t, other in ((left, right), (right, left))]
    return {"paired": len(common), "90_only_success": wins[0], "plus_only_success": wins[1],
            "plus_minus_90_pp": 100 * (wins[1] - wins[0]) / len(common)}


def summary(root):
    lines = ["| Jev | 测试集 | 有效/计划 | 成功 | 成功率 | 每局执行(s) | 成功用时(s) | 成功动作步数 | 超时 | 基础设施错误 |",
             "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    results = {}
    for path in sorted(root.glob("*-on-*/config.json")):
        cfg = read_json(path)
        out = path.parent
        model, suite = out.name.rsplit("-on-", 1)
        if cfg["suite"] != suite:
            raise ValueError(f"Unexpected suite in {path}")
        row = report_for(out, model, suite, cfg["episodes"], step=cfg["step"])
        if row is None:
            continue
        results[out.name] = {**row, "checkpoint_step": cfg["step"], "suite": suite}
        rate = "—" if not row["valid"] else f"{row['success_rate']:.2%}"
        times = [row[k] for k in ("mean_rollout_s", "mean_success_time_s", "mean_success_action_steps")]
        cells = " | ".join("—" if t is None else f"{t:.1f}" for t in times)
        label = {"40": "libero_40", "90": "libero_90", "robotwin": "robotwin2"}.get(suite, f"libero-{suite}")
        lines.append(f"| {model} ({cfg['step']}) | {label} | {row['valid']}/{row['planned']} | "
                     f"{row['successes']} | {rate} | {cells} | {row['timeouts']} | {row['infrastructure_errors']} |")
    if not results:
        print("No evaluation plans yet.")
        return
    for suite in ("90", "plus"):
        if f"90-on-{suite}" in results and f"plus-on-{suite}" in results:
            comparison = paired(root, suite)
            if comparison:
                results[f"paired-on-{suite}"] = comparison
                lines.extend(["", f"{suite} 共同完成 {comparison['paired']} 局，"
                              f"Plus 减 90 的成功率差为 {comparison['plus_minus_90_pp']:+.2f} 个百分点。"])
    table = "\n".join(lines) + "\n"
    print(table)
    publish(root / "summary.md", table, overwrite=True)
    write_json(root / "efficiency.json", results, overwrite=True)
