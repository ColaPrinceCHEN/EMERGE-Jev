#!/usr/bin/env python3
"""Plot a running Jev job and save selected inference checkpoints for rollouts."""

import argparse
import json
import os
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
from time import monotonic, sleep


def archive_checkpoint(source, destination):
    metadata = source / "jevlocal.json"
    try:
        step = json.loads(metadata.read_text(encoding="utf-8"))["step"]
    except FileNotFoundError:
        return None
    target = destination / f"step-{step:06d}"
    if not target.is_dir():
        destination.mkdir(parents=True, exist_ok=True)
        # The trainer publishes complete checkpoints by renaming a directory.
        # Hard links preserve the inference weights when it rotates checkpoints.
        with TemporaryDirectory(dir=destination) as tmp:
            staged = Path(tmp) / "checkpoint"
            try:
                shutil.copytree(source, staged, copy_function=os.link,
                                ignore=shutil.ignore_patterns("training.pt"))
            except (FileNotFoundError, shutil.Error):
                if not source.exists():
                    return None
                raise
            staged.rename(target)
        print(f"Archived inference checkpoint at step {step}: {target}", flush=True)
    return step


def read_training_history(log, before_step=None):
    with log.open("rb") as file:
        entries = [json.loads(line) for line in file if line.endswith(b"\n")]
    if before_step is not None:
        entries = [row for row in entries if row["step"] < before_step]
    if not entries:
        return entries, []
    config_path = log.with_name("config.json")
    if not config_path.is_file():
        return entries, []
    resume = json.loads(config_path.read_text(encoding="utf-8")).get("resume")
    if not resume:
        return entries, []
    previous_log = Path(resume).resolve().parent / log.name
    if previous_log == log.resolve() or not previous_log.is_file():
        return entries, []
    # A failed run can have logged steps after the checkpoint used to resume.
    first_step = entries[0]["step"]
    previous, resume_steps = read_training_history(previous_log, before_step=first_step)
    if previous:
        resume_steps.append(first_step - 1)
    return previous + entries, resume_steps


def plot_training(log, destination):
    entries, resume_steps = read_training_history(log)
    if not entries:
        return

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.font_manager import FontProperties
    from matplotlib.ticker import PercentFormatter
    import numpy as np

    validation = [row for row in entries if "dev" in row]
    panels = 2 if validation else 1
    fig, axes = plt.subplots(panels, 1, figsize=(9, 3.3 * panels + .65),
                             sharex=True, squeeze=False, layout="constrained")
    steps = np.array([row["step"] for row in entries])
    scores = np.array([row["proper_score"] for row in entries])
    window = min(50, len(steps))
    average = np.convolve(scores, np.full(window, 1 / window), mode="valid")

    font = FontProperties(fname="/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")
    fig.suptitle(f"Jev Stage 1 · LIBERO-40 · 第 {steps[0]}–{steps[-1]} 步",
                 fontproperties=font, fontsize=15)
    train = axes[0, 0]
    train.scatter(steps, scores, alpha=.22, s=8, color="#8ba2b2", label="单步得分")
    train.plot(steps[window - 1:], average, color="#057391", label=f"{window} 步滑动平均")
    train.set_ylabel("训练决策得分（Proper score）", fontproperties=font)
    train.set_ylim(-1.03, 1.03)
    for index, step in enumerate(resume_steps):
        for axis in axes[:, 0]:
            axis.axvline(step, color="#64748b", linestyle="--", linewidth=1,
                         label="续训 checkpoint" if index == 0 and axis is train else None)
    train.legend(frameon=False, loc="lower right", prop=font)
    if validation:
        dev = axes[1, 0]
        nodes = {"overall": "总体", "completion": "完成判断", "recovery": "恢复决策",
                 "skill_selection": "技能选择"}
        for node, label in nodes.items():
            points = []
            for row in validation:
                group = row["dev"] if node == "overall" else row["dev"]["by_node"].get(node, {})
                if group:
                    points.append((row["step"], group["accuracy_or_soft_target_agreement"]))
            if points:
                dev.plot(*zip(*points), marker="o", markersize=3, label=label)
        dev.set_ylabel("固定验证集决策一致率", fontproperties=font)
        dev.set_ylim(-.02, 1.02)
        dev.yaxis.set_major_formatter(PercentFormatter(1))
        dev.legend(frameon=False, ncol=2, loc="lower right", prop=font)
    axes[-1, 0].set_xlabel("优化步", fontproperties=font)
    for axis in axes[:, 0]:
        axis.set_axisbelow(True)
        axis.grid(axis="y", color="#e0e6ed")
        axis.spines[["top", "right"]].set_visible(False)
    with TemporaryDirectory(dir=destination.parent) as tmp:
        staged = Path(tmp) / destination.name
        fig.savefig(staged, dpi=170)
        staged.replace(destination)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--archive-steps", type=int, nargs="+", required=True)
    parser.add_argument("--watch", action="store_true")
    parser.add_argument("--archive-only", action="store_true", help="Archive inference checkpoints only.")
    args = parser.parse_args()
    run = args.run.resolve(strict=True)
    config = json.loads((run / "config.json").read_text(encoding="utf-8"))
    if any(step <= 0 or step % config["save_every"] for step in args.archive_steps):
        parser.error("archive steps must be positive multiples of save_every")

    log = run / "updates.jsonl"
    archive = run / "rollout-evaluation" / "checkpoints"
    plot_signature = None
    last_plot = -float("inf")
    while True:
        for step in sorted(set(args.archive_steps)):
            archive_checkpoint(run / f"checkpoint-{step:06d}", archive)
        final_step = archive_checkpoint(run / "checkpoint", archive)
        if not args.archive_only:
            signature = log.stat().st_size
            if signature != plot_signature and (monotonic() - last_plot >= 120 or final_step):
                plot_training(log, run / "training-curve.png")
                plot_signature = signature
                last_plot = monotonic()
        if final_step or not args.watch:
            return
        sleep(15)


if __name__ == "__main__":
    main()
