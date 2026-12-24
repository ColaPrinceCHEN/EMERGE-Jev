import asyncio
import json
from types import SimpleNamespace

import numpy as np
import pytest

from emerge_jev.benchmarks import robotwin2_eval as evaluation
from emerge_jev.benchmarks.robotwin2 import (
    CAMERAS, NODES, ROOT, TASKS, choose_action, expected_counts, label_distribution, observation, protocol,
    questions, split_ids, teacher_labels, verify,
)

P = protocol(ROOT / "configs/robotwin2-experiment.json")
TASK = "beat_block_hammer"
IMAGES = {cam: np.full((4, 6, 3), i, dtype=np.uint8) for i, cam in enumerate(CAMERAS)}


def test_protocol_and_episode_split():
    assert len(TASKS) == 50
    ids = split_ids(P)
    assert not set(ids["train"]).intersection(ids["dev"])
    assert set(ids["train"]).union(ids["dev"]) == set(range(50))
    assert expected_counts(P, TASKS) == {
        "episodes": {"train": 2250, "dev": 250},
        "rows": {"train": 27000, "dev": 3000},
        "updates": 6750,
    }
    assert expected_counts(P, [TASK], smoke=True)["updates"] == 6
    assert P["trials_per_task"] * len(P["test_scenes"]) * len(TASKS) == 1000


@pytest.mark.parametrize("changes", [{"verify_steps": 50}, {"dev_per_task": 6}, {"training_scene": "demo_randomized"},
                                     {"stage1_ce_weight": -1}, {"batch_size": 1}])
def test_invalid_protocol(tmp_path, changes):
    path = tmp_path / "invalid.json"
    path.write_text(json.dumps({**P, **changes}))
    with pytest.raises(ValueError):
        protocol(path)


def test_checksum_and_length_are_both_required(tmp_path):
    path = tmp_path / "partial"
    path.write_bytes(b"123")
    with pytest.raises(ValueError, match="incomplete"):
        verify(path, {"bytes": 4})
    with pytest.raises(ValueError, match="SHA-256"):
        verify(path, {"bytes": 3, "sha256": "0" * 64})


def test_full_dataset_detects_constant_teacher_outputs():
    rows = [{"node": key, "label": value} for key, value in zip(NODES, ("false", "false", "execute_policy"))]
    assert label_distribution(rows)["skill_selection"] == {"execute_policy": 1}
    with pytest.raises(ValueError, match="Constant"):
        label_distribution(rows, full=True)
    rows.extend([{"node": "completion", "label": "true"}, {"node": "skill_selection", "label": "replan"}])
    assert label_distribution(rows, full=True)["recovery"] == {"false": 1}


def test_unfinished_does_not_imply_recovery():
    assert teacher_labels("false", "execute_policy", "none") == {
        "completion": "false", "recovery": "false", "skill_selection": "execute_policy",
    }
    for issue in ("target_not_visible", "failed_grasp", "slip_or_drop"):
        assert teacher_labels("false", "execute_policy", issue) == {
            "completion": "false", "recovery": "true", "skill_selection": "replan",
        }
    assert teacher_labels("true", "execute_policy", "none")["skill_selection"] == "task_verification"
    with pytest.raises(ValueError):
        teacher_labels("false", "replan", "unknown")


def test_state_and_candidate_contract():
    state = observation(TASK, "hit the block", np.arange(14), IMAGES)
    assert set(state) == {"benchmark", "suite", "task_id", "instruction", "robot"}
    robot = state["robot"]
    assert robot["left"] + robot["right"] == list(range(14))
    assert robot["rgb_quadrants"][CAMERAS[2]] == [[2, 2, 2]] * 4
    queries = questions(state, P)
    assert tuple(queries) == NODES
    assert all(q.state is state for q in queries.values())
    assert [c.id for c in queries["skill_selection"].candidates] == ["execute_policy", "replan", "task_verification"]
    for invalid in (np.zeros(7), np.full(14, np.nan)):
        with pytest.raises(ValueError):
            observation(TASK, "hit the block", invalid, IMAGES)


@pytest.mark.parametrize("done,recover,choice,horizon", [
    (0, 0, "execute_policy", 50), (0, .8, "execute_policy", 10),
    (.95, 1, "replan", 3), (0, 1, "task_verification", 3),
])
def test_chunk_gates(done, recover, choice, horizon):
    preds = {"completion": {"probabilities": {"true": done}}, "recovery": {"probabilities": {"true": recover}},
             "skill_selection": {"choice": choice}}
    assert choose_action(preds, P).arguments["steps"] == horizon


class Scene:
    step_lim = 8
    eval_success = False
    take_action_cnt = 0

    def __init__(self, succeed_at):
        self.succeed_at = succeed_at

    def get_obs(self):
        cameras = ("head_camera", "left_camera", "right_camera")
        return {"joint_action": {"vector": np.arange(14)},
                "observation": {name: {"rgb": img} for name, img in zip(cameras, IMAGES.values())}}

    def take_action(self, action, action_type):
        assert action_type == "qpos" and action.shape == (14,)
        self.take_action_cnt += 1
        self.eval_success = self.take_action_cnt == self.succeed_at


class AlwaysDone:
    async def predict(self, query):
        choice = query.candidates[0].id
        return {"choice": choice, "probabilities": {c.id: int(c.id == choice) for c in query.candidates}}


def test_only_simulator_can_claim_success(monkeypatch, tmp_path):
    resets = []

    def predict(pipe, joints, images, instruction, seed, reset):
        resets.append(reset)
        return np.zeros((50, 14))

    monkeypatch.setattr(evaluation, "predict", predict)
    result = asyncio.run(evaluation.rollout(Scene(None), TASK, "hit the block", 7, P, None, AlwaysDone(), tmp_path))
    assert not result["success"] and result["steps"] == 8
    assert result["policy_calls"] == 3 and result["decision_calls"] == 9
    assert resets == [True, False, False]
    trace = (tmp_path / "artifacts/decisions/trace.jsonl").read_text().splitlines()
    assert sum(json.loads(line)["event"] == "dispatch" for line in trace) == 3
    other = asyncio.run(evaluation.rollout(Scene(4), TASK, "hit the block", 7, P, None, None, tmp_path))
    assert other["success"] and other["steps"] == 4 and other["decision_calls"] == 0
    stats = evaluation.summary([{**result, "scene": "demo_clean"}, {**other, "scene": "demo_randomized"}])
    assert stats["all"]["success_rate"] == .5
    assert stats["demo_clean"]["mean_success_s"] is None
    assert stats["all"]["mean_success_s"] == other["duration_s"]


def test_qualified_seed_is_reset_for_policy():
    calls = []

    class Env:
        plan_success = True

        def setup_demo(self, seed, **kwargs):
            self.seed = seed
            calls.append(seed)

        def play_once(self):
            return {"info": {}}

        def check_success(self):
            return self.seed == 8

        def set_instruction(self, instruction):
            self.instruction = instruction

    api = SimpleNamespace(safe_close_env=lambda env: None, UnStableError=RuntimeError,
                          build_instruction=lambda *args: "hit the block")
    env = Env()
    assert evaluation.start_scene(api, env, {"task_name": TASK}, 0, 7, 1, "unseen") == (8, "hit the block")
    assert calls == [7, 8, 8] and env.instruction == "hit the block"


def test_timeout_prevents_late_action(monkeypatch, tmp_path):
    clock = [0.0]
    monkeypatch.setattr(evaluation, "perf_counter", lambda: clock[0])

    def late_prediction(*args):
        clock[0] = 901.0
        return np.zeros((50, 14))

    monkeypatch.setattr(evaluation, "predict", late_prediction)
    result = asyncio.run(evaluation.rollout(Scene(1), TASK, "hit the block", 7,
                                            {**P, "episode_timeout_s": 900}, None, None, tmp_path))
    assert not result["success"] and result["termination_reason"] == "episode_timeout"
    assert result["steps"] == 0


def test_independent_jev_base(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    import run_robotwin2 as runner

    monkeypatch.delenv("EMERGE_JEV_MODEL_PATH", raising=False)
    monkeypatch.setenv("EMERGE_MODEL_ROOT", str(tmp_path))
    base = tmp_path / "Qwen3-1.7B"
    base.mkdir()
    assert runner.LOCK["jev_base"]["repo"] == "Qwen/Qwen3-1.7B"
    assert runner.LOCK["policy"]["repo"] == "SidneyXie/pi05_robotwin"
    checked = []
    monkeypatch.setattr(runner, "verify", lambda path, spec: checked.append(path))
    net = runner.initial_network()
    assert net["model_path"] == str(base) and net["checkpoint"] is None
    assert base / "model-00001-of-00002.safetensors" in checked
    monkeypatch.setenv("EMERGE_JEV_MODEL_PATH", str(tmp_path))
    (tmp_path / "jevlocal.json").write_text("{}")
    with pytest.raises(ValueError, match="original sharded"):
        runner.initial_network()


def test_robotwin_checkpoint_selection(tmp_path, monkeypatch):
    from emerge_jev.benchmarks import robotwin2 as bench

    monkeypatch.setattr(bench, "TRAIN_DIR", tmp_path)
    with pytest.raises(FileNotFoundError, match="No final RoboTwin"):
        bench.latest_checkpoint()
    (tmp_path / "latest-training-path.txt").write_text(str(tmp_path / "run"))
    folder = tmp_path / "run/checkpoint"
    folder.mkdir(parents=True)
    (folder / "jevlocal.json").write_text("{}")
    assert bench.latest_checkpoint() == folder
    episode = "robotwin2:adjust_bottle:demo_clean:00"
    bench.validate_episodes({"train_episodes": [episode]})
    for bad in ({}, {"train_episodes": [episode, "libero40:task"]}):
        with pytest.raises(ValueError, match="RoboTwin Stage 1"):
            bench.validate_episodes(bad)
