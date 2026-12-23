"""Annotate recovery and skill choices in a LIBERO shadow trace with a frozen Ollama teacher."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import Request, urlopen

from ..decision.state import observable
from ..io import jsonl
from ..jevlocal.data import export_annotations, read_rows
from ..jevlocal.schema import Decision
from ..jevlocal.stream import DecisionStream


TEACHER_NODES = {"recovery", "skill_selection"}
TEACHER_INSTRUCTIONS = (
    "You are the teacher for a LIBERO simulation robot. Answer the given decision using the "
    "current observations, task, and recent history. Pick exactly one supplied legal candidate. "
    "For recovery, choose true only when additional observation, verification, or recovery is "
    "needed before more motion. For skill selection, choose the next grounded action that makes "
    "progress. If the supplied evidence cannot justify a choice, abstain. Do not infer success "
    "from the episode identity or guess what happened later."
)


def request_json(url, timeout, body=None):
    request = Request(url, data=None if body is None else json.dumps(body).encode(),
                      headers={"Content-Type": "application/json"})
    with urlopen(request, timeout=timeout) as response:
        return json.load(response)


def teacher_input(node, value):
    decision = Decision.from_dict(observable(value))
    candidates = [c for c in decision.to_dict()["candidates"] if c.get("legal", True)]
    choices = [candidate["id"] for candidate in candidates]
    return {"node": node, "state": decision.state, "question": decision.question, "candidates": candidates}, choices


def ask_teacher(url, model, timeout, items, images, *, api="ollama"):
    questions, allowed = {}, {}
    for key, node, value in items:
        questions[key], allowed[key] = teacher_input(node, value)
    schema = {"type": "object", "properties": {key: {"type": "string", "enum": choices + ["__abstain__"]}
              for key, choices in allowed.items()}, "required": list(allowed), "additionalProperties": False}
    content = questions.get("choice", questions)
    if len(items) > 1:
        first = next(iter(questions.values()))["state"]
        if all(question["state"] == first for question in questions.values()):
            content = {"state": first, "questions": {
                key: {name: value for name, value in question.items() if name != "state"}
                for key, question in questions.items()}}
    user = {"role": "user", "content": json.dumps(content, ensure_ascii=False, separators=(",", ":"))}
    instructions = TEACHER_INSTRUCTIONS
    if api == "pro_v2":
        if not images or len(images) != 2:
            raise ValueError("PRO V2 needs both camera frames")
        instructions += (
            " The images are the external and wrist views. The frozen policy sees both and can "
            "approach, grasp and replan. An unfinished task, an open gripper, a new episode or an "
            "object outside the wrist view alone is not evidence of a failure. Request recovery "
            "only for observable obstruction, failed manipulation, stalled progress or unresolved "
            "ambiguity requiring a tool before motion. Consider the most recent tool outcome. "
            "Give a consistent pair: recovery=true forbids execute_policy. For recovery=false "
            "choose a legal action making progress. Abstain on both if evidence is insufficient."
        )
    elif len(items) > 1:
        instructions += " Answer both questions independently and return one candidate ID per question."
    if api == "openai":
        if images:
            user["content"] = [{"type": "text", "text": user["content"]}] + [
                {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{image}"}} for image in images]
        body = {"model": model, "stream": False, "temperature": 0, "max_tokens": 96,
                "response_format": {"type": "json_schema", "json_schema": {"name": "decision", "schema": schema}},
                "messages": [{"role": "system", "content": instructions}, user]}
        response = request_json(f"{url}/v1/chat/completions", timeout, body)["choices"][0]["message"]
    else:
        if images:
            user["images"] = images
        body = {"model": model, "stream": False, "format": schema, "options": {"temperature": 0},
                "messages": [{"role": "system", "content": instructions}, user]}
        if len(items) > 1:
            body["options"].update(num_ctx=8192, num_predict=96, num_thread=8)
        response = request_json(f"{url}/api/chat", timeout, body)["message"]
    raw = json.loads(response["content"])
    selected = []
    for key, choices in allowed.items():
        answer = raw[key]
        if answer != "__abstain__" and answer not in choices:
            raise ValueError(f"teacher returned an unknown or illegal choice: {answer!r}")
        selected.append(None if answer == "__abstain__" else answer)
    return selected


def teacher_choice(url, model, timeout, node, value, images=None):
    choice, = ask_teacher(url, model, timeout, [("choice", node, value)], images)
    return choice


def label_trace(trace, annotations, url, model, timeout, *, joint=False, api="ollama", teacher_digest=None):
    if trace.resolve() == annotations.resolve():
        raise ValueError("annotation output must be separate from the input trace")
    events = list(jsonl(trace))
    decisions = {event["decision_id"] for event in events if event.get("event") == "decision"}
    if teacher_digest is None:
        listing = request_json(f"{url}/api/tags", timeout)
        digests = {item["name"]: item["digest"] for item in listing["models"]}
        if model not in digests:
            raise ValueError(f"teacher model not available: {model}")
        teacher_digest = digests[model]
    annotated = set()
    if annotations.exists():
        for row in jsonl(annotations):
            if row["decision_id"] not in decisions or row["decision_id"] in annotated:
                raise ValueError("existing annotations contain an unknown or duplicate decision ID")
            if row.get("source") == "teacher_agent" and row.get("teacher_digest") != teacher_digest:
                raise ValueError("existing annotations were written with different teacher weights")
            annotated.add(row["decision_id"])
    annotations.parent.mkdir(parents=True, exist_ok=True)
    counts = {"official_success": 0, "teacher_agent": 0, "abstained": 0}
    with annotations.open("a", encoding="utf-8") as file:
        for index, event in enumerate(events):
            node, key = event.get("node"), event.get("decision_id")
            if key in annotated:
                continue
            if event.get("event") == "annotation" and event.get("source") == "official_success":
                row = {"decision_id": key, "source": "official_success", "label": event["label"]}
            elif event.get("event") == "decision" and node in TEACHER_NODES:
                grouped = [event]
                following = events[index + 1] if index + 1 < len(events) else {}
                if (joint and node == "recovery" and following.get("node") == "skill_selection"
                        and following["decision_id"] not in annotated
                        and following["input"]["state"] == event["input"]["state"]
                        and following.get("teacher_images") == event.get("teacher_images")):
                    grouped.append(following)
                keys = [(item["node"], item["node"], item["input"]) for item in grouped]
                answers = (ask_teacher(url, model, timeout, keys, event.get("teacher_images"), api=api) if joint else
                           [teacher_choice(url, model, timeout, node, event["input"], event.get("teacher_images"))])
                for item, selected in zip(grouped, answers):
                    teacher_key = item["decision_id"]
                    annotated.add(teacher_key)
                    if selected is None:
                        counts["abstained"] += 1
                        continue
                    row = {"decision_id": teacher_key, "source": "teacher_agent", "label": selected,
                           "teacher_model": model, "teacher_digest": teacher_digest}
                    file.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
                    counts["teacher_agent"] += 1
                file.flush()
                continue
            else:
                continue
            file.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
            file.flush()
            annotated.add(key)
            counts[row["source"]] += 1
    return counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trace", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--url", default="http://127.0.0.1:11484")
    parser.add_argument("--model", required=True)
    parser.add_argument("--timeout", type=float, default=120)
    parser.add_argument("--stream", type=Path, help="Publish each labeled episode into this existing decision stream")
    parser.add_argument("--joint", action="store_true", help="Ask recovery and skill questions in one vision request")
    args = parser.parse_args()
    result = label_trace(args.trace, args.out, args.url.rstrip("/"), args.model, args.timeout, joint=args.joint)
    if args.stream:
        with TemporaryDirectory() as directory:
            exported = Path(directory) / "labeled.jsonl"
            export_annotations(args.trace, exported, args.out)
            rows = read_rows(exported)
            DecisionStream(args.stream).publish(rows)
        result["published_decisions"] = len(rows)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
