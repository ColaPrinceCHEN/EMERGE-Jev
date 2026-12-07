import json
import math
from dataclasses import asdict, dataclass
from typing import Any


@dataclass(frozen=True)
class Candidate:
    id: str
    description: str
    legal: bool = True

    def __post_init__(self):
        if not isinstance(self.id, str) or not self.id.strip():
            raise ValueError("candidate id must be a nonempty string")
        if not isinstance(self.description, str) or not isinstance(self.legal, bool):
            raise ValueError("candidate description/legality have invalid types")


@dataclass(frozen=True)
class Decision:
    state: Any
    question: str
    candidates: tuple[Candidate, ...]

    def __post_init__(self):
        if not isinstance(self.question, str) or not self.question.strip():
            raise ValueError("question must be nonempty")
        if not 2 <= len(self.candidates) <= 26:
            raise ValueError("decision needs 2..26 candidates")
        ids = [c.id for c in self.candidates]
        if len(set(ids)) != len(ids) or not any(c.legal for c in self.candidates):
            raise ValueError("candidate IDs must be unique with at least one legal choice")
        json.dumps(self.state, allow_nan=False)

    @classmethod
    def from_dict(cls, row):
        if row.get("type") in ("binary", "noul"):
            if "candidates" in row:
                raise ValueError("binary inputs cannot also specify candidates")
            candidates = (Candidate("true", "Yes"), Candidate("false", "No"))
        else:
            candidates = tuple(Candidate(**c) for c in row["candidates"])
        return cls(row["state"], row["question"], candidates)

    def to_dict(self):
        return asdict(self)


def target_values(row, decision):
    if ("label" in row) == ("target" in row):
        raise ValueError("specify exactly one of label and target")
    ids = {c.id for c in decision.candidates}
    if "label" in row:
        if not isinstance(row["label"], str):
            raise ValueError("label must be a candidate ID string")
        target = {row["label"]: 1.0}
    else:
        target = row["target"]
    if not isinstance(target, dict) or not set(target) <= ids:
        raise ValueError("target contains unknown candidates")
    for c in decision.candidates:
        p = target.get(c.id, 0.0)
        if isinstance(p, bool) or not isinstance(p, (int, float)) or not math.isfinite(p) or p < 0:
            raise ValueError("target mass must be finite and nonnegative")
        if not c.legal and p != 0:
            raise ValueError("target gives mass to an illegal candidate")
    if not math.isclose(sum(target.values()), 1.0, abs_tol=1e-6):
        raise ValueError("target mass must sum to one")
    return [float(target.get(c.id, 0.0)) for c in decision.candidates if c.legal]


def validate_prediction(decision, prediction):
    probabilities = prediction["probabilities"]
    if set(probabilities) != {c.id for c in decision.candidates}:
        raise ValueError("prediction candidate IDs do not match request")
    for c in decision.candidates:
        p = probabilities[c.id]
        if isinstance(p, bool) or not isinstance(p, (int, float)) or not math.isfinite(p) or not 0 <= p <= 1:
            raise ValueError("invalid predicted probability")
        if not c.legal and p != 0:
            raise ValueError("illegal candidate has nonzero probability")
    if not math.isclose(sum(probabilities.values()), 1, abs_tol=1e-5):
        raise ValueError("prediction is not normalized")
    choice = prediction["choice"]
    if choice not in probabilities or not any(c.id == choice and c.legal for c in decision.candidates):
        raise ValueError("invalid choice")
    confidence = max(probabilities.values())
    if not math.isclose(probabilities[choice], confidence, abs_tol=1e-7):
        raise ValueError("choice must be an argmax")
    return {**prediction, "confidence": confidence}

