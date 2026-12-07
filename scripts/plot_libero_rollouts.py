#!/usr/bin/env python3
"""Plot measured LIBERO checkpoint success and paired time-budget success."""

import argparse
import json
from math import isfinite
from pathlib import Path
from statistics import median
import sys
from tempfile import TemporaryDirectory


def read_evaluation(directory):
    files = sorted(directory.rglob("results.jsonl"))
    if not files:
        raise ValueError(f"No completed rollout results in {directory}")
    episodes = {}
    identity = {}
    budgets = set()
    for file in files:
        plan = json.loads(file.with_name("evaluation_plan.json").read_text(encoding="utf-8"))
        timing = plan.get("timing", {})
        if timing.get("protocol") != "environment_ready_to_terminal_v1":
            raise ValueError(f"{file}: missing comparable timing records")
        budgets.add(timing["episode_timeout_s"])
        with file.open("rb") as stream:
            rows = [json.loads(line) for line in stream if line.endswith(b"\n")]
        # A resumed evaluation can append a replacement for an infrastructure error.
        latest = {row["episode_key"]: row for row in rows}
        if latest.keys() != set(plan["episode_keys"]):
            raise ValueError(f"{file}: expected {len(plan['episode_keys'])} episodes, found {len(latest)}")
        if episodes.keys() & latest.keys():
            raise ValueError(f"{file}: contains episodes also recorded in another suite directory")
        for key, row in latest.items():
            latency = row["time_to_success_s"]
            if row["success"] and (latency is None or not isfinite(latency) or latency < 0):
                raise ValueError(f"{file}: successful episode {key} lacks completion time")
            if not row["success"] and latency is not None:
                raise ValueError(f"{file}: failed episode {key} has a recorded completion time")
            identity[key] = (row["initial_state_sha256"], row["max_action_steps"], timing)
        episodes.update(latest)
    if len(budgets) != 1:
        raise ValueError(f"{directory}: suites use different time budgets")
    return episodes, identity, budgets.pop()


def paired_evaluations(sources):
    series = {}
    reference = None
    for label, directory in sources:
        episodes, identity, budget = read_evaluation(Path(directory))
        if reference is None:
            reference = identity
        if identity != reference:
            raise ValueError(f"{directory}: initial states, seeds or evaluation budgets do not match")
        if label in series:
            raise ValueError(f"Duplicate evaluation label {label}")
        series[label] = (episodes, budget)
    return series


def aggregate(episodes):
    successes = [row for row in episodes.values() if row["success"]]
    return {
        "episodes": len(episodes),
        "successes": len(successes),
        "success_rate": len(successes) / len(episodes),
        "median_success_time_s": median(row["time_to_success_s"] for row in successes) if successes else None,
        "median_success_action_steps": median(row["action_steps"] for row in successes) if successes else None,
        "infrastructure_failures": sum(
            row["termination_reason"].startswith("infrastructure_error:") for row in episodes.values()
        ),
    }


def time_curve(episodes, budget):
    if budget is None:
        budget = max(row["rollout_duration_s"] or 0.0 for row in episodes.values())
    times = sorted(row["time_to_success_s"] for row in episodes.values()
                   if row["success"] and row["time_to_success_s"] <= budget)
    # The denominator includes every episode, regardless of its termination reason.
    rates = [i / len(episodes) for i in range(len(times) + 1)]
    return [0, *times, budget], [*rates, rates[-1]]


def plot(checkpoints, comparison, destination):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.font_manager import FontProperties
    from matplotlib.ticker import PercentFormatter

    if not comparison:
        comparison = {f"第 {step} 步": item for step, item in checkpoints.items()}
    font = FontProperties(fname="/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")
    panels = 2 if checkpoints else 1
    fig, axes = plt.subplots(1, panels, figsize=(6.3 * panels, 4.35),
                             squeeze=False, layout="constrained")
    fig.suptitle("LIBERO 闭环评测", fontproperties=font, fontsize=16)
    if checkpoints:
        ax = axes[0, 0]
        ax.plot(list(checkpoints),
                [aggregate(episodes)["success_rate"] for episodes, _ in checkpoints.values()],
                marker="o", color="#087598")
        ax.set_title("验证成功率随训练变化", fontproperties=font)
        ax.set_xlabel("优化步", fontproperties=font)
        ax.set_ylabel("官方任务成功率", fontproperties=font)
    cost = axes[0, -1]
    for name, (episodes, budget) in comparison.items():
        summary = aggregate(episodes)
        label = f"{name}  {summary['successes']}/{summary['episodes']}"
        cost.step(*time_curve(episodes, budget), where="post", label=label, linewidth=2)
    cost.set_xlim(left=0)
    cost.set_title("限时成功率", fontproperties=font)
    cost.set_xlabel("从环境就绪起的时间预算（秒）", fontproperties=font)
    cost.set_ylabel("在预算内成功的局数占比", fontproperties=font)
    cost.legend(frameon=False, prop=font)
    for ax in axes[0]:
        ax.set_ylim(-.02, 1.02)
        ax.yaxis.set_major_formatter(PercentFormatter(1))
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#e0e6ed")
        ax.spines[["top", "right"]].set_visible(False)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent) as tmp:
        staged = Path(tmp) / destination.name
        fig.savefig(staged, dpi=175)
        staged.replace(destination)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", nargs=2, metavar=("STEP", "DIR"), action="append", default=[])
    parser.add_argument("--compare", nargs=2, metavar=("NAME", "DIR"), action="append", default=[])
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if not (args.checkpoint or args.compare):
        parser.error("provide checkpoint evaluations or paired comparison runs")
    steps = sorted((int(step), directory) for step, directory in args.checkpoint)
    checkpoints = paired_evaluations(steps)
    comparison = paired_evaluations(args.compare)
    summary = json.dumps({
        "checkpoints": {step: aggregate(episodes) for step, (episodes, _) in checkpoints.items()},
        "comparison": {name: aggregate(episodes) for name, (episodes, _) in comparison.items()},
    }, ensure_ascii=False, indent=2)
    report = args.out.with_suffix(".json")
    report.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=report.parent) as tmp:
        staged = Path(tmp) / report.name
        staged.write_text(summary + "\n", encoding="utf-8")
        staged.replace(report)
    print(summary, flush=True)
    try:
        plot(checkpoints, comparison, args.out)
    except ModuleNotFoundError as exc:
        if exc.name != "matplotlib":
            raise
        print(f"Saved {report}. The image renderer requires Matplotlib.", file=sys.stderr)


if __name__ == "__main__":
    main()
