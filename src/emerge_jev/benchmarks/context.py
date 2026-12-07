from dataclasses import asdict, dataclass
from pathlib import Path

from ..io import digest, read_json, write_json

DEFAULT_EPISODE_TIMEOUT_S = 400


@dataclass(frozen=True)
class EpisodeContext:
    episode_id: str
    benchmark: str
    instruction: str
    suite: str
    task_id: int
    trial: int
    seed: int
    dimension: str | None = None

    @classmethod
    def from_spec(cls, spec, benchmark):
        return cls(episode_id=spec["key"], benchmark=benchmark, instruction=spec["instruction"],
                   suite=spec["suite"], task_id=spec["task_id"], trial=spec["trial"],
                   seed=spec["seed"], dimension=spec.get("dimension"))

    def write(self, workspace):
        # Evaluator-owned inputs such as hidden initial state never enter this file.
        write_json(Path(workspace)/"DECISION_TASK.json", asdict(self), overwrite=True)


def bind_evaluation_identity(out, config):
    identity = {"schema_version":"emerge_jev.evaluation.v1", "config":config, "sha256":digest(config)}
    path = Path(out)/"decision_identity.json"
    if path.exists():
        if read_json(path) != identity:
            raise ValueError("evaluation output contains a different decision configuration")
    else:
        write_json(path, identity)
    return identity

