"""Read pinned XPolicyLab demonstrations in place, label and cache complete episodes."""

import argparse
import base64
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
import json
from pathlib import Path
import sys
from time import sleep
from zipfile import ZipFile

import cv2
import h5py
import numpy as np

from .label_libero_trace import request_json
from .robotwin2 import CAMERAS, ISSUES, JOINTS, LOCK, ROOT, label_jobs, observation, questions, teacher_labels, verify
from ..io import read_json, write_jsonl
from ..jevlocal.schema import target_values


def demo_frames(archive, task, number, count, decode):
    member = f"{task}/aloha_agilex/data/episode_{number:07d}.hdf5"
    with h5py.File(BytesIO(archive.read(member)), "r") as f:
        instructions = json.loads(f["instructions"][()])
        if not instructions or not isinstance(instructions, list):
            raise ValueError(f"No instructions in {member}")
        joints = np.concatenate([f["state"][key][:] for key in JOINTS], axis=1)
        if len(joints) < count or not np.isfinite(joints).all() or joints.shape[1] != 14:
            raise ValueError(f"Invalid state in {member}")
        times = np.linspace(0, len(joints) - 1, count, dtype=int)
        for frame in times:
            images = {name: decode(f["vision"][name]["colors"][frame]) for name in CAMERAS}
            state = observation(task, instructions[number % len(instructions)], joints[frame], images)
            yield int(frame), state, images


def jpeg(images):
    # A single image, left to right: head, left wrist, right wrist.
    strip = np.hstack([cv2.resize(images[name], (512, 384), interpolation=cv2.INTER_AREA) for name in CAMERAS])
    ok, image = cv2.imencode(".jpg", cv2.cvtColor(strip, cv2.COLOR_RGB2BGR))
    if not ok:
        raise ValueError("Failed to encode teacher observation")
    return base64.b64encode(image).decode("ascii")


def annotate(url, queries, images):
    properties = {"evidence": {"type": "string"}}
    properties.update({key: {"type": "string", "enum": [c.id for c in d.candidates if c.legal]}
                       for key, d in queries.items() if key != "recovery"})
    properties["issue"] = {"type": "string", "enum": list(ISSUES)}
    schema = {"type": "object", "additionalProperties": False, "required": list(properties),
              "properties": properties}
    state = queries["completion"].state
    prompt = (f"Task: {state['instruction']}\n"
              "Describe the visible target, grippers and contact in one short sentence (evidence). "
              "Is the entire goal already achieved (completion)? Select the next skill (skill_selection). "
              "For approach or transport choose execute_policy. For alignment, contact, grasping or a retry "
              "choose replan. For an apparent final goal state choose task_verification. "
              "Identify any observable issue: none for ordinary progress, target_not_visible if the required "
              "target is absent from all views, failed_grasp or slip_or_drop only with direct evidence.")
    body = {"model": "robotwin-teacher", "temperature": 0, "max_tokens": 192, "stream": False,
            "response_format": {"type": "json_schema", "json_schema": {"name": "labels", "schema": schema}},
            "messages": [{"role": "system", "content":
                          "Inspect this RoboTwin dual-arm scene. The image shows the head, left wrist and "
                          "right wrist views side by side. Use only the visible scene and task."},
                         {"role": "user", "content": [
                          {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + jpeg(images)}},
                          {"type": "text", "text": prompt}]}]}
    for attempt in range(3):
        try:
            result = request_json(url + "/v1/chat/completions", 300, body)
            answer = json.loads(result["choices"][0]["message"]["content"])
            if not isinstance(answer, dict) or set(answer) != set(properties):
                raise ValueError("Invalid teacher response")
            evidence = answer.pop("evidence")
            if not isinstance(evidence, str) or not evidence.strip():
                raise ValueError("Teacher returned no visual evidence")
            labels = teacher_labels(**answer)
            for node, decision in queries.items():
                target_values({"label": labels[node]}, decision)
            return labels, evidence, answer["issue"]
        except (OSError, ValueError, KeyError, IndexError) as exc:
            if attempt == 2:
                raise RuntimeError("Unable to label RoboTwin frame") from exc
            sleep(2 ** attempt)


def read_data(work, url, workers, check):
    plan = read_json(work / "plan.json")
    p, tasks = plan["protocol"], plan["tasks"]
    sys.path.insert(0, str(ROOT / "third_party/RoboTwin"))
    from data.decode_image_bit import decode_image_bit

    def episode(item):
        task, split, number = item
        key = f"robotwin2:{task}:demo_clean:{number:02d}"
        target = work / f"labels-{split}" / (key + ".jsonl")
        if target.is_file() and not check:
            return
        rows = []
        with ZipFile(Path(plan["data"]) / (task + ".zip")) as archive:
            for frame, state, images in demo_frames(archive, task, number, p["frames_per_demo"], decode_image_bit):
                queries = questions(state, p)
                if check:
                    jpeg(images)
                    return
                labels, evidence, issue = annotate(url, queries, images)
                for node, decision in queries.items():
                    rows.append({**decision.to_dict(), "uid": f"{key}:{frame}:{node}", "node": node,
                                 "episode_id": key, "initial_state_id": key, "label": labels[node],
                                 "label_source": "teacher_agent", "teacher_evidence": evidence,
                                 "teacher_issue": issue, "teacher_sha256": plan["teacher_sha256"]})
        write_jsonl(target, rows)

    for task in tasks:
        path = Path(plan["data"]) / (task + ".zip")
        verify(path, LOCK["dataset"]["demos"][task])
        with ZipFile(path) as archive:
            names = set(archive.namelist())
            for i in range(50):
                if f"{task}/aloha_agilex/data/episode_{i:07d}.hdf5" not in names:
                    raise ValueError(f"Missing episode {i} in {path}")
    print(f"Verified {len(tasks)} archives with 50 episodes each.", flush=True)
    if check:
        for task in tasks:
            episode((task, "train", 0))
        return
    with ThreadPoolExecutor(max_workers=workers) as pool:
        jobs = list(label_jobs(plan))
        progress = {"train": 0, "dev": 0}
        for (_, split, _), _result in zip(jobs, pool.map(episode, jobs)):
            progress[split] += 1
            print(f"{split} labels {progress[split]}/{plan['counts']['episodes'][split]}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path)
    parser.add_argument("--url")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()
    read_data(args.work, args.url, args.workers, args.check_only)
