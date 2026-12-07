from time import monotonic
from types import SimpleNamespace

import numpy as np
import pytest

from emerge_jev.benchmarks import libero_recovery as recovery


class Episode:
    def __init__(self, limit=31, occluded=False):
        self.limit = limit
        self.occluded = occluded
        self.action_steps = 0
        self.close_run = 0
        self.grasp_entry = None
        self._episode_success = False
        self._latest_done = False
        self._termination_reason = None
        self.config = {}
        self.calls = []
        self.textured = np.random.default_rng(5).integers(0, 256, (64, 64, 3), dtype=np.uint8)

    @property
    def latest_obs(self):
        blank = self.occluded and self.action_steps >= 7
        return {"robot0_eye_in_hand_image": np.zeros_like(self.textured) if blank else self.textured}

    def step(self, action, *, publish_observation=True):
        assert not publish_observation
        self.action_steps += 1
        self._latest_done = self.action_steps >= self.limit
        if self._latest_done:
            self._termination_reason = "step_limit"
        return {}, 0.0, self._latest_done, {}

    def check_success(self):
        return self._episode_success

    def refresh_cameras(self):
        pass

    def get_eef_pose(self):
        return np.array([0.1, 0.0, 0.3]), np.array([0, 0, 0, 1])

    def get_gripper_qpos(self):
        return np.array([0.04, -0.04])


class PiClient:
    def __init__(self, env):
        self.env = env
        self._client = SimpleNamespace(timeout=30.0)

    def health_check(self):
        return True

    def infer(self, element):
        assert element["prompt"] == "pick up the bowl"
        self.env.calls.append(self.env.action_steps)
        return {"actions": np.zeros((50, 7), dtype=np.float32)}

    def close(self):
        pass


@pytest.fixture
def policy(monkeypatch):
    def get_client(executor):
        if executor._client is None:
            executor._client = PiClient(executor._environment)
        return executor._client

    monkeypatch.setattr(recovery.VLAExecutor, "_get_client", get_client)
    monkeypatch.setattr(recovery.VLAExecutor, "_build_element", lambda _, text: {"prompt": text})

    def run(env, arm, deadline=None):
        return recovery.run_policy(
            env, {"vla": {"replan_steps": 7}}, arm, "pick up the bowl", env.limit,
            monotonic() + 20 if deadline is None else deadline, jev_endpoint="",
            threshold=0.8, max_interventions=1,
        )
    return run


@pytest.mark.parametrize("arm", ("native", "rule", "jev"))
def test_clean_rollout_keeps_native_chunks_without_jev_requests(policy, monkeypatch, arm):
    def unexpected(*args, **kwargs):
        pytest.fail("clean episode made an intervention")

    monkeypatch.setattr(recovery, "HTTPDecisionBackend", unexpected)
    monkeypatch.setattr(recovery, "perform_recovery", unexpected)
    env = Episode()
    assert policy(env, arm) == ([], "step_limit")
    assert env.calls == [0, 7, 14, 21, 28]


def test_jev_intervenes_only_at_replan_and_receives_only_observations(policy, monkeypatch):
    class Backend:
        def __init__(self, endpoint, timeout):
            assert timeout <= 12

        async def predict(self, decision):
            assert not {"success", "disturbance", "initial_state"} & decision.state.keys()
            assert not next(option for option in decision.candidates if option.id == "retry_grasp").legal
            assert decision.state["robot"]["wrist_view_low_contrast_chunks"] == 2
            return {"choice": "observe", "confidence": 0.9}

    monkeypatch.setattr(recovery, "HTTPDecisionBackend", Backend)

    def move(choice, env, driver, stop):
        assert env.action_steps == 14
        assert choice == "observe"
        env.step(None, publish_observation=False)
        return "wrist moved"

    monkeypatch.setattr(recovery, "perform_recovery", move)
    env = Episode(occluded=True)
    events, reason = policy(env, "jev")
    assert reason == "step_limit"
    assert env.calls == [0, 7, 15, 22, 29]
    assert len(events) == 1
    assert events[0]["recovery_steps"] == 1


def test_expired_episode_does_not_call_policy(policy):
    env = Episode()
    assert policy(env, "jev", monotonic() - 1) == ([], "episode_timeout")
    assert not env.calls
