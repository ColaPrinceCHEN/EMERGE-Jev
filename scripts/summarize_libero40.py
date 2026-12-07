#!/usr/bin/env python3
"""Summarize observed LIBERO-40 success and wall-clock rollout cost."""

import argparse
import json
from pathlib import Path
from statistics import mean, median


SUITES = ("libero_spatial", "libero_object", "libero_goal", "libero_10")
TIME_BUDGETS_S = (120, 300, 900)


def read_results(directories, suite):
    latest = {}
    for directory in directories:
        path = directory / suite / "results.jsonl"
        if not path.is_file():
            continue
        with path.open("rb") as stream:
            for line in stream:
                if not line.endswith(b"\n"):
                    continue
                row = json.loads(line)
                key = row["episode_key"]
                previous = latest.get(key)
                if previous and row["initial_state_sha256"] != previous["initial_state_sha256"]:
                    raise ValueError(f"Initial state differs for {key} in {path}")
                latest[key] = row
    return list(latest.values())


def summarize(rows, planned):
    valid = [row for row in rows if not row["termination_reason"].startswith("infrastructure_error:")]
    times = [row["time_to_success_s"] for row in valid if row["success"]]
    steps = [row["action_steps"] for row in valid if row["success"]]
    used_time = sum(row["rollout_duration_s"] for row in valid)
    return {
        "planned": planned,
        "valid": len(valid),
        "pending": planned - len(valid),
        "infrastructure_errors": len(rows) - len(valid),
        "successes": len(times),
        "success_rate": len(times) / len(valid) if valid else None,
        "mean_success_time_s": mean(times) if times else None,
        "median_success_time_s": median(times) if times else None,
        "mean_success_action_steps": mean(steps) if steps else None,
        "rollout_seconds_per_success_including_failures": used_time / len(times) if times else None,
        "success_rate_by_time_s": {
            budget: sum(time <= budget for time in times) / len(valid) if valid else None
            for budget in TIME_BUDGETS_S
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path, nargs="+",
                        help="Directories containing suite results, ordered from oldest to newest.")
    parser.add_argument("--trials-per-task", type=int, choices=range(1, 51), default=50)
    parser.add_argument("--out", type=Path, help="Also save a JSON copy of the report.")
    args = parser.parse_args()
    planned = 10 * args.trials_per_task
    suites = {suite: summarize(read_results(args.results, suite), planned) for suite in SUITES}
    if not any(row["valid"] or row["infrastructure_errors"] for row in suites.values()):
        parser.error("no LIBERO-40 episode records found")
    report = json.dumps({"sources_oldest_first": [str(p.resolve()) for p in args.results],
                         "suites": suites}, indent=2)
    if args.out:
        args.out.write_text(report + "\n", encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
