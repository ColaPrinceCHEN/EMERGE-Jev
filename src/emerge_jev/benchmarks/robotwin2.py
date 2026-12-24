"""RoboTwin 2.0 Aloha observation and decision contract, shared by offline and live runs."""

import hashlib
import math
import os
from collections import Counter
from pathlib import Path

from ..decision.state import BoundAction
from ..io import read_json
from ..jevlocal.schema import Candidate, Decision

ROOT = Path(__file__).resolve().parents[3]
LOCK = read_json(ROOT / "configs/robotwin2.lock.json")
TASKS = tuple(sorted(LOCK["dataset"]["demos"]))
CAMERAS = ("cam_head", "cam_left_wrist", "cam_right_wrist")
JOINTS = ("left_arm_joint_states", "left_ee_joint_states", "right_arm_joint_states", "right_ee_joint_states")
NODES = ("completion", "recovery", "skill_selection")
BINARY = (Candidate("true", "Yes"), Candidate("false", "No"))
ISSUES = ("none", "target_not_visible", "failed_grasp", "slip_or_drop")
TRAIN_DIR = ROOT / "artifacts/robotwin2-qwen-formal"


def base_path():
    models = Path(os.environ.get("EMERGE_MODEL_ROOT", ROOT / "checkpoints"))
    path = Path(os.environ.get("EMERGE_JEV_MODEL_PATH", models / "Qwen3-1.7B")).expanduser().resolve()
    if any((path / name).exists() for name in ("jevlocal.json", "adapter_config.json", "model.safetensors")):
        raise ValueError(f"Expected the original sharded Qwen3-1.7B base at {path}, without Jev or adapter weights")
    return path


def latest_checkpoint():
    latest = TRAIN_DIR / "latest-training-path.txt"
    if latest.is_file():
        run = latest.read_text().strip()
        if run and (Path(run) / "checkpoint/jevlocal.json").is_file():
            return Path(run) / "checkpoint"
    raise FileNotFoundError("No final RoboTwin Jev checkpoint. Train Stage 1 or specify --checkpoint.")


def validate_episodes(meta):
    episodes = meta.get("train_episodes")
    if not episodes or not all(key.startswith("robotwin2:") for key in episodes):
        raise ValueError("Expected a RoboTwin Stage 1 checkpoint with RoboTwin training episodes")


def teacher_labels(completion, skill_selection, issue):
    if issue not in ISSUES or completion not in {"true", "false"}:
        raise ValueError("Unknown teacher observation")
    done = completion == "true"
    recover = not done and issue != "none"
    if done:
        skill_selection = "task_verification"
    elif recover:
        skill_selection = "replan"
    return {"completion": completion, "recovery": "true" if recover else "false", "skill_selection": skill_selection}


def protocol(path):
    p = read_json(path)
    if (p["training_scene"] != "demo_clean" or p["embodiment"] != "aloha-agilex"
            or p["test_scenes"] != ["demo_clean", "demo_randomized"]
            or p["instruction_type"] not in ("seen", "unseen")):
        raise ValueError("Expected Aloha AgileX, Clean demonstrations and Clean/Randomized evaluation")
    for key in ("seed", "train_per_task", "dev_per_task", "frames_per_demo", "training_passes", "batch_size",
                "save_every", "eval_every", "trials_per_task", "chunk_steps", "replan_steps", "verify_steps"):
        if type(p[key]) is not int or p[key] < (0 if key == "seed" else 1):
            raise ValueError(f"Invalid {key}")
    if not math.isfinite(p["stage1_ce_weight"]) or p["stage1_ce_weight"] < 0:
        raise ValueError("Expected a finite, nonnegative Stage 1 cross-entropy coefficient")
    if (p["train_per_task"] < 2 or p["train_per_task"] + p["dev_per_task"] != 50 or p["batch_size"] % 2
            or not 1 <= p["verify_steps"] < p["replan_steps"] < p["chunk_steps"] <= 50):
        raise ValueError("Use 50 distinct demonstrations per task, even batch size and increasing horizons <= 50")
    return p


def split_ids(p, smoke=False):
    boundary = p["train_per_task"]
    return {"dev": range(boundary, boundary + 1 if smoke else 50),
            "train": range(2 if smoke else boundary)}


def label_jobs(plan):
    """Start with training, then spread held-out work across the first training pass."""
    ids = split_ids(plan["protocol"], plan["smoke"])
    tasks = plan["tasks"]
    dev = iter((task, "dev", i) for i in ids["dev"] for task in tasks)
    train = ((task, "train", i) for i in ids["train"] for task in tasks)
    for n, job in enumerate(train, 1):
        yield job
        if n >= 4 and (n - 4) % 3 == 0:
            held_out = next(dev, None)
            if held_out:
                yield held_out
    yield from dev


def verify(path, spec, *, checksum=True):
    if not path.is_file() or path.stat().st_size != spec["bytes"]:
        raise ValueError(f"Missing or incomplete file {path}. Run bash scripts/setup_robotwin2.sh")
    if checksum:
        sha = hashlib.sha256()
        with path.open("rb") as f:
            for chunk in iter(lambda: f.read(8 * 1024**2), b""):
                sha.update(chunk)
        if sha.hexdigest() != spec["sha256"]:
            raise ValueError(f"SHA-256 mismatch for {path}")


def observation(task, instruction, joints, images):
    """No simulator success, hidden poses, future actions, episode IDs, or time-to-end."""
    import numpy as np

    q = np.asarray(joints, dtype=np.float32)
    if q.shape != (14,) or not np.isfinite(q).all():
        raise ValueError("Expected 14 finite Aloha joint values")
    if not isinstance(instruction, str) or not instruction.strip():
        raise ValueError("Missing task instruction")
    colors = {}
    for camera in CAMERAS:
        rgb = np.asarray(images[camera])
        if rgb.ndim != 3 or rgb.shape[-1] != 3 or min(rgb.shape[:2]) < 2 or rgb.dtype != np.uint8:
            raise ValueError(f"Expected uint8 RGB from {camera}")
        # Jev is text-only. Keep a compact observable summary, shared with the live adapter.
        colors[camera] = [tile.mean(axis=(0, 1)).round().astype(int).tolist()
                          for row in np.array_split(rgb, 2) for tile in np.array_split(row, 2, axis=1)]
    return {"benchmark": "robotwin2", "suite": "aloha-agilex", "task_id": TASKS.index(task),
            "instruction": instruction, "robot": {"left": [round(float(x), 4) for x in q[:7]],
            "right": [round(float(x), 4) for x in q[7:]], "rgb_quadrants": colors}}


def actions(p):
    return (
        BoundAction("execute_policy", "Continue the full bimanual policy chunk.", "execute_robot_action",
                    {"steps": p["chunk_steps"]}),
        BoundAction("replan", "Use a short motion and replan from all three cameras for delicate contact or recovery.",
                    "execute_robot_action", {"steps": p["replan_steps"]}),
        BoundAction("task_verification", "Check near-completion with minimal motion before the next observation.",
                    "execute_robot_action", {"steps": p["verify_steps"]}),
    )


def questions(state, p):
    return {
        "completion": Decision(state, "Is the entire task complete, based on current observable evidence?", BINARY),
        "recovery": Decision(state, "Must we recover or reacquire a lost target before another full motion chunk?",
                             BINARY),
        "skill_selection": Decision(state, "Which bound request should execute next?",
                                    tuple(action.candidate() for action in actions(p))),
    }


def choose_action(predictions, p):
    """Both gates may shorten a chunk. Only the simulator can terminate with success."""
    choices = {a.id: a for a in actions(p)}
    selected = choices[predictions["skill_selection"]["choice"]]
    if predictions["completion"]["probabilities"]["true"] >= .95:
        return choices["task_verification"]
    if predictions["recovery"]["probabilities"]["true"] >= .80 and selected.id == "execute_policy":
        return choices["replan"]
    return selected


def expected_counts(p, tasks, smoke=False):
    demos = {split: len(tasks) * len(ids) for split, ids in split_ids(p, smoke).items()}
    rows = {split: count * len(NODES) * p["frames_per_demo"] for split, count in demos.items()}
    return {"episodes": demos, "rows": rows,
            "updates": math.ceil(rows["train"] / p["batch_size"]) * p["training_passes"]}


def label_distribution(rows, *, full=False):
    counts = {node: dict(Counter(r["label"] for r in rows if r["node"] == node)) for node in NODES}
    # Small samples and successful demonstrations can legitimately contain no failures.
    if full and (len(counts["completion"]) < 2 or len(counts["skill_selection"]) < 2):
        raise ValueError(f"Constant completion or skill labels across the full training split. Inspect teacher.log. {counts}")
    return counts
