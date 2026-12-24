import json
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import pytest

from emerge_jev.benchmarks.libero_series import exclude_plus_training, sample_plus_by_base


def test_plus_task20_balanced_reproducible_and_excludes_training():
    dims = [f"dim{i}" for i in range(7)]
    names = {f"suite{s}": ["pick", "pick_up"] + [f"move{i}" for i in range(8)] for s in range(4)}
    variants, categories = {}, {}
    for suite, parents in names.items():
        variants[suite] = {i: f"{parent}_{i}" for n, parent in enumerate(parents)
                           for i in range(n * 35, (n + 1) * 35)}
        categories[suite] = {i: dims[i % 7] for i in variants[suite] if i != 0}
    selected, manifest = sample_plus_by_base(categories, dims, names, variants, 20, 7)
    reversed_ids = {suite: dict(reversed(items.items())) for suite, items in categories.items()}
    assert (selected, manifest) == sample_plus_by_base(reversed_ids, dims, names, variants, 20, 7)
    totals = [sum(map(len, suites.values())) for suites in selected.values()]
    assert sum(totals) == 800 and max(totals) - min(totals) == 1
    for suite, groups in manifest.items():
        ids = [i for by_suite in selected.values() for i in by_suite[suite]]
        assert len(ids) == len(set(ids)) == 200 and 0 not in ids
        for parent, chosen in groups.items():
            assert len(chosen) == 20
            assert all(variants[suite][i].rsplit("_", 1)[0] == parent for i in chosen)
            assert sorted(Counter(categories[suite][i] for i in chosen).values()) == [2] + [3] * 6


def test_plus_task20_never_repeats_variants_to_fill_shortfall():
    with pytest.raises(ValueError, match="Only 1 variants available"):
        sample_plus_by_base({"s": {1: "dim"}}, ["dim"], {"s": ["pick"]},
                            {"s": {1: "pick_light_1"}}, 20, 7)


def test_checkpoint_gpu_wait_is_opt_in_and_dry_run_does_not_poll(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import evaluate_libero_checkpoints as runner

    args = SimpleNamespace(check_only=True, checkpoint="saved", wait_for_gpus=False,
                           gpus=[1, 6], min_free_mib=40960, policy_min_free_mib=32768)
    busy = (None, ["too little memory"])
    ready = (["uuid-policy", "uuid-jev"], [])
    samples = iter([busy, busy, ready])
    sleeps = []

    def select(indices, minimum, policy_minimum):
        assert (indices, minimum, policy_minimum) == ([1, 6], 40960, 32768)
        return next(samples)

    monkeypatch.setattr(runner, "gpu_selection", select)
    monkeypatch.setattr(runner, "sleep", sleeps.append)
    assert runner.evaluation_gpus(args) is None
    args.check_only = False
    with pytest.raises(RuntimeError, match="too little memory"):
        runner.evaluation_gpus(args)
    args.wait_for_gpus = True
    assert runner.evaluation_gpus(args) == ready[0]
    assert sleeps == [5]


def test_exclude_by_suite_and_variant_across_trials():
    module = SimpleNamespace(_load_task_categories=lambda _: {"a": {1: "Camera", 2: "Camera"}, "b": {1: "Light"}},
                             _dimension_slug=str.lower)
    exclude_plus_training(module, ["camera:a:task-01:trial-03:seed-9", "camera:a:task-01:trial-00:seed-7"])
    assert module._load_task_categories(None) == {"a": {2: "Camera"}, "b": {1: "Light"}}
    exclude_plus_training(module, ["camera:b:task-01:trial-00:seed-7"])
    with pytest.raises(ValueError, match="classification changed"):
        module._load_task_categories(None)


def test_summary_counts_timeouts_and_retries_once(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from jev_eval_report import report_for

    folder = tmp_path / "validation/step-019394/libero_90"
    folder.mkdir(parents=True)
    (folder / "evaluation_plan.json").write_text(json.dumps({"episode_keys": ["a", "b", "c", "d"]}))
    def episode(key, reason, seconds):
        return json.dumps(dict(episode_key=key, initial_state_sha256=key, success=reason == "success",
                               termination_reason=reason, action_steps=20, duration_s=seconds,
                               rollout_duration_s=seconds, time_to_success_s=seconds if reason == "success" else None))
    (folder / "results.jsonl").write_text("\n".join([
        episode("a", "infrastructure_error:agent", None), episode("a", "success", 20),
        episode("b", "episode_timeout", 900), episode("c", "infrastructure_error:agent", None), ""]))
    summary = report_for(tmp_path, "90", "90", 4)
    assert summary["pending"] == 2 and summary["infrastructure_errors"] == 1
    assert summary["success_rate"] == 0.5 and summary["timeouts"] == 1
    assert summary["mean_rollout_s"] == 460 and summary["mean_success_time_s"] == 20
    assert summary["rollout_seconds_per_success_including_failures"] == 920


def test_paired_only_compares_matching_trials(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from jev_eval_report import paired

    for model, step in (("90", "019394"), ("plus", "005394")):
        folder = tmp_path / f"{model}-on-90/validation/step-{step}/libero_90"
        folder.mkdir(parents=True)
        row = dict(episode_key="a", success=model == "plus", initial_state_sha256="abc",
                   max_action_steps=400, termination_reason="success" if model == "plus" else "step_limit")
        path = folder / "results.jsonl"
        path.write_text(json.dumps(row) + "\n")
    assert paired(tmp_path, "90")["plus_minus_90_pp"] == 100
    path.write_text(json.dumps(dict(row, initial_state_sha256="other")) + "\n")
    with pytest.raises(ValueError, match="Unmatched"):
        paired(tmp_path, "90")


@pytest.fixture
def launcher(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import jev_eval
    return jev_eval


def test_task20_budget_and_backends(launcher, tmp_path):
    args = SimpleNamespace(model="all", mode="task20", gpus=[5, 7], min_free_mib=None,
                           policy_min_free_mib=32768, wait_for_gpus=True, check_only=True, port_base=18460)
    assert dict((suite, model) for model, suite in launcher.jobs(args)) == {
        "40": "40", "90": "90", "pro": "40", "plus": "plus", "robotwin": "robotwin"}
    assert sum(launcher.COUNTS["task20"].values()) == 5200
    for name, total in {"40": 800, "90": 1800, "pro": 800, "plus": 800, "robotwin": 1000}.items():
        assert launcher.COUNTS["task20"][name] == total
        cmd = launcher.build_command(args, name, tmp_path, tmp_path, tmp_path / "jevlocal.json")
        assert cmd[cmd.index("--gpus") + 1:cmd.index("--gpus") + 3] == ["5", "7"]
        assert cmd[cmd.index("--episode-timeout-s") + 1] == "900"
        assert "--wait-for-gpus" in cmd and "--check-only" in cmd
        if name == "plus":
            assert cmd[cmd.index("--plus-per-base-task") + 1] == "20"
            assert "--plus-exclude-training" in cmd and "--trials-per-task" not in cmd
        else:
            assert cmd[cmd.index("--trials-per-task") + 1] == ("20" if name in ("40", "90") else "10")
        if name == "pro":
            assert cmd[cmd.index("--start-trial") + 1] == "1"
        if name == "robotwin":
            assert cmd[cmd.index("--scene") + 1] == "both"


def test_robotwin_summary_counts_errors_and_retries(launcher, tmp_path):
    from jev_eval_report import robotwin_results

    plan = {"tasks": ["a"], "scenes": ["demo_clean", "demo_randomized"], "trials": 1}
    (tmp_path / "plan.json").write_text(json.dumps(plan))
    for scene in plan["scenes"]:
        folder = tmp_path / "validation" / scene / "a/trial-000"
        folder.mkdir(parents=True)
        row = dict(task="a", scene=scene, trial=0, steps=2, duration_s=4.5, episode_s=7, success=False)
        if scene == "demo_clean":
            row["termination_reason"] = "episode_timeout"
            (folder / "result.json").write_text(json.dumps(row))
        else:
            row["termination_reason"] = "infrastructure_error:ValueError"
            (folder / "error.json").write_text(json.dumps(row))
    report = robotwin_results(tmp_path, 2)
    assert (report["pending"], report["infrastructure_errors"], report["timeouts"]) == (1, 1, 1)
    row.update(termination_reason="success", success=True)
    (folder / "result.json").write_text(json.dumps(row))
    report = robotwin_results(tmp_path, 2)
    assert report["valid"] == 2 and report["success_rate"] == .5 and report["infrastructure_errors"] == 0
    assert report["mean_episode_s"] == 7 and report["mean_success_time_s"] == 4.5
    assert report["by_scene"]["demo_randomized"]["successes"] == 1


def test_partial_libero40_report_keeps_overall_budget(launcher, tmp_path):
    out = tmp_path / "40-on-40"
    folder = out / "validation/step-025854/libero_spatial"
    folder.mkdir(parents=True)
    (folder / "evaluation_plan.json").write_text(json.dumps({"episode_keys": ["key"]}))
    (folder / "results.jsonl").write_text(json.dumps(dict(episode_key="key", success=True,
        duration_s=12, rollout_duration_s=10, action_steps=33, time_to_success_s=10,
        termination_reason="success")) + "\n")
    report = launcher.report_for(out, "40", "40", 4)
    assert report["valid"] == 1 and report["pending"] == 3
    assert report["by_suite"]["libero_spatial"]["mean_success_action_steps"] == 33


def test_custom_weights_have_separate_identity(launcher, tmp_path, monkeypatch):
    monkeypatch.setattr(launcher, "ROOT", tmp_path)
    for name in ("config.json", "tokenizer_config.json", "tokenizer.json", "model.safetensors"):
        (tmp_path / name).write_text("{}")
    (tmp_path / "jevlocal.json").write_text(json.dumps(dict(
        format="emerge_jev.local.v1", training_mode="stage1", step=123, network={})))
    _, label, cfg = launcher.checkpoint("40", tmp_path)
    assert label.startswith("local-123-") and cfg["step"] == 123
    with monkeypatch.context() as patch:
        patch.setattr(launcher.hashlib, "file_digest", lambda *args: pytest.fail("cache not used"))
        assert launcher.checkpoint("40", tmp_path)[1] == label
    (tmp_path / "model.safetensors").write_text("[]")
    assert launcher.checkpoint("40", tmp_path)[1] != label


def test_cli_plan_needs_no_models_or_gpus(launcher, monkeypatch, capsys):
    monkeypatch.setattr(launcher.sys, "argv", ["jev_eval.py", "task20", "--model", "all", "--plan"])
    monkeypatch.setattr(launcher, "checkpoint", lambda *args: pytest.fail("loaded weights"))
    monkeypatch.setattr(launcher, "execute", lambda *args: pytest.fail("launched evaluation"))
    launcher.main()
    output = capsys.readouterr().out
    assert "40 -> libero-pro: 800" in output and "robotwin -> robotwin2: 1000" in output
    assert "Total: 5200 episodes" in output


def test_unconfigured_server_gets_setup_hint_before_download(launcher, monkeypatch, tmp_path):
    monkeypatch.delenv("EMERGE_SIM_PYTHON", raising=False)
    monkeypatch.setattr(launcher, "checkpoint", lambda *args: pytest.fail("loaded weights"))
    with pytest.raises(SystemExit, match="setup_libero_pro.sh --with-eval"):
        launcher.run(SimpleNamespace(model="pro"), tmp_path)


def test_pro_evaluation_flags_are_explicit(monkeypatch, tmp_path):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from jev_eval import build_command

    args = SimpleNamespace(mode="full", gpus=[2, 4], port_base=18460, check_only=True,
                           wait_for_gpus=False, min_free_mib=None, policy_min_free_mib=None,
                           pro_v2=True, pro_recheck=True)
    cmd = build_command(args, "pro", tmp_path, tmp_path)
    assert "--pro-v2" in cmd and "--pro-recheck" in cmd
    assert cmd[cmd.index("--trials-per-task") + 1] == "10"
    args.pro_v2 = args.pro_recheck = False
    cmd = build_command(args, "pro", tmp_path, tmp_path)
    assert "--pro-v2" not in cmd and "--pro-recheck" not in cmd


def test_service_initialization_failure_does_not_wait_for_timeout(monkeypatch, tmp_path):
    import io
    from urllib.error import HTTPError
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import evaluate_libero_checkpoints as runner

    def failed(*args, **kwargs):
        raise HTTPError("http://localhost", 503, "Unavailable", {},
                        io.BytesIO(b'{"status":"failed","service":"sam3"}'))

    stopped = []
    process = SimpleNamespace(poll=lambda: None, terminate=lambda: stopped.append(True),
                              wait=lambda timeout: None)
    monkeypatch.setattr(runner.subprocess, "Popen", lambda *a, **k: process)
    monkeypatch.setattr(runner, "build_opener", lambda *a: SimpleNamespace(open=failed))
    monkeypatch.setattr(runner, "sleep", lambda _: pytest.fail("should not retry a failed service"))
    with pytest.raises(RuntimeError, match="initialization failed"):
        with runner.server(["dummy"], 0, "0", tmp_path / "sam3.log"):
            pytest.fail("invalid service accepted")
    assert stopped == [True]
