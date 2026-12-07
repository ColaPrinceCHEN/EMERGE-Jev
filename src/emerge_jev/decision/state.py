import json
import re
from dataclasses import dataclass
from pathlib import Path

from ..io import digest
from ..jevlocal.schema import Candidate

ORACLE_KEYS = {"success", "actual_success", "goal_state", "initial_state", "bddl_file", "bddl_root"}
TIME_KEYS = {"updated_at", "timestamp", "last_updated", "last_update_time"}
JSON_BLOCK = re.compile(r"```json\s*(.*?)\s*```", re.I | re.S)


def observable(value):
    if isinstance(value, dict):
        return {k: observable(v) for k,v in value.items() if k.lower() not in ORACLE_KEYS}
    if isinstance(value, (list, tuple)):
        return [observable(v) for v in value]
    if isinstance(value, str):
        try:
            parsed = json.loads(value)
            if isinstance(parsed, (dict, list)):
                return observable(parsed)
        except ValueError:
            pass
        def clean_block(match):
            try:
                return "```json\n"+json.dumps(observable(json.loads(match[1])), ensure_ascii=False)+"\n```"
            except ValueError:
                return "[Unparseable structured feedback omitted]"
        return JSON_BLOCK.sub(clean_block, value)
    return value


def stable(value):
    if isinstance(value, dict):
        return {k: stable(v) for k,v in value.items() if k not in TIME_KEYS}
    if isinstance(value, list):
        return [stable(v) for v in value]
    return value


def version(snapshot):
    return digest(stable(snapshot))


def read_snapshot(workspace):
    path = Path(workspace)/"ROBOT_STATE.md"
    if not path.is_file():
        raise FileNotFoundError(f"robot state is missing: {path}")
    text = path.read_text(encoding="utf-8")
    block = JSON_BLOCK.search(text)
    payload = json.loads(block[1] if block else text)
    if not isinstance(payload, dict) or not payload:
        raise ValueError("robot state must be a nonempty JSON object")
    return payload


def terminal_status(snapshot):
    if isinstance(snapshot.get("success"), bool):
        return snapshot["success"]
    robots = snapshot.get("robots", [])
    if isinstance(robots, dict):
        robots = list(robots.values())
    flags = [r["success"] for r in robots if isinstance(r, dict) and isinstance(r.get("success"), bool)]
    return all(flags) if flags else None


@dataclass(frozen=True)
class BoundAction:
    id: str
    description: str
    tool: str
    arguments: dict
    legal: bool = True

    def candidate(self):
        detail = json.dumps(observable({"tool": self.tool, "arguments": self.arguments}), ensure_ascii=False, sort_keys=True)
        return Candidate(self.id, self.description + "\nBound request: " + detail, self.legal)

