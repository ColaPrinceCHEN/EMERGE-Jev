import asyncio
import json
import os
from pathlib import Path
import signal
import subprocess
from types import SimpleNamespace

import pytest

from emerge_jev.benchmarks.libero_series import bddl_language, checked_pro_protocol, select_all_plus_tasks, terminate_process_group
from emerge_jev.benchmarks.plus_protocol import checked_plus_protocol, split_categories


@pytest.mark.parametrize(("split", "bad_start"), [("train", 1), ("dev", 11), ("test", 11)])
def test_pro_protocol_rejects_using_test_or_training_states_in_other_splits(split, bad_start):
    path = Path(__file__).resolve().parents[1] / "configs/libero-pro-experiment.json"
    protocol = json.loads(path.read_text())
    assert checked_pro_protocol(protocol) == protocol
    protocol["splits"][split]["start_trial"] = bad_start
    with pytest.raises(ValueError, match=f"Pro {split} indices"):
        checked_pro_protocol(protocol)


@pytest.mark.skipif(os.name != "posix", reason="requires POSIX process groups")
def test_episode_cleanup_allows_result_save_when_child_still_exiting(monkeypatch, capsys):
    signals, waits = [], []

    def wait(timeout):
        waits.append(timeout)
        raise subprocess.TimeoutExpired("headless", timeout)

    child = SimpleNamespace(pid=123, poll=lambda: None, wait=wait)
    monkeypatch.setattr(os, "killpg", lambda pid, sig: signals.append((pid, sig)))
    terminate_process_group(child, grace_s=0.1)

    assert signals == [(123, signal.SIGINT), (123, signal.SIGTERM), (123, signal.SIGKILL)]
    assert waits == [0.1, 5.0, 5.0]
    assert "has not exited after SIGKILL" in capsys.readouterr().err


def test_sam3_view_limit_preserves_per_request_view_order():
    from external_model_server.sam3_server import SAM3InferenceService

    batches = []

    def segment(views):
        batches.append([name for _, name, *_ in views])
        return [SimpleNamespace(view_name=name, image_shape=rgb.shape[:2], targets=[])
                for rgb, name, *_ in views]

    def request(names):
        return {"views": [{"name": name, "rgb": [[[0, 0, 0]]]} for name in names],
                "targets": [{"object_key": "bowl", "prompt": "bowl"}]}

    backend = SimpleNamespace(segment_views_batched=segment)
    service = SAM3InferenceService({"max_views_per_forward": 2}, backend=backend)
    result = service.infer_batch([request(["a", "b", "c"]), request(["d", "e"])])
    assert batches == [["a", "b"], ["c", "d"], ["e"]]
    assert [[view["view_name"] for view in r["views"]] for r in result] == [["a", "b", "c"], ["d", "e"]]


def test_localization_reuses_unchanged_frames_and_segmentation(tmp_path, monkeypatch):
    from PIL import Image

    from Emerge.subagents.object_location.tools.location.engine import LocationEngine
    from Emerge.subagents.object_location.tools.observation import ObservationStore
    from Emerge.subagents.object_location.tools.observe_scene import ObserveSceneTool
    from Emerge.subagents.object_location.tools.segment_candidates import SegmentCandidatesTool

    store = ObservationStore(tmp_path)
    store.manifest_path.parent.mkdir(parents=True)
    Image.new("RGB", (8, 8)).save(tmp_path / "camera.png")
    manifest = {"revision": 1, "reference_view": "camera",
                "views": [{"name": "camera", "image_path": "camera.png",
                           "intrinsics": [], "T_world_camera": []}]}
    store.manifest_path.write_text(json.dumps(manifest))
    engine = LocationEngine(store, timeout=1, point_conf_threshold=.3, min_points=80,
                            bbox_padding_pixels=4, view_center_tolerance_m=.08,
                            ray_consensus_tolerance_m=.02, min_consistent_views=2)
    observed = ObserveSceneTool(store)
    segmented = SegmentCandidatesTool(engine)
    calls = []

    async def geometry():
        return {"views": [{"name": view.name, "rgb": view.rgb} for view in store.current().views]}

    async def infer(request):
        calls.append(request)
        return {"views": [{"view_name": "camera", "targets": []}]}

    monkeypatch.setattr(engine, "_get_geometry", geometry)
    monkeypatch.setattr(engine, "_infer_sam3", infer)
    candidates = [{"candidate_id": "bowls", "target_key": "bowl_near_box", "prompt": "bowl"}]

    async def exercise():
        try:
            assert (await observed.execute()).content
            assert not (await observed.execute()).content
            assert (await segmented.execute(candidates)).content
            assert not (await segmented.execute(candidates)).content
            assert len(calls) == 1
            manifest["revision"] = 2
            store.manifest_path.write_text(json.dumps(manifest))
            assert (await observed.execute()).content
            with pytest.raises(RuntimeError, match="current observation"):
                engine.locate_candidates([])
            assert (await segmented.execute(candidates)).content
            assert len(calls) == 2
        finally:
            await engine.close()

    asyncio.run(exercise())


def test_plus_instruction_keeps_paraphrase_without_filename_metadata(tmp_path):
    task = tmp_path/"pick_up_the_bowl_language_3_view_0_0_100_0_0_initstate_0_noise_10.bddl"
    task.write_text("; (:language wrong comment)\n(define (problem test)\n"
                    "(:language Gently lift the bowl\n and place it on the dish)\n)")
    assert bddl_language(task) == "gently lift the bowl and place it on the dish"
    broken = tmp_path/"pick_up_the_bowl_view_10_initstate_0.bddl"
    broken.write_text("(define (problem test))")
    with pytest.raises(ValueError, match="language clause"):
        bddl_language(broken)


def test_full_plus_keeps_unequal_dimension_sizes_and_records_real_counts(tmp_path):
    def write_plan(output_dir, **kwargs):
        (output_dir/"evaluation_plan.json").write_text(json.dumps({
            "episodes_per_dimension": kwargs["episodes_per_dimension"],
            "total_episodes": sum(len(ids) for dim in kwargs["selected_task_ids"].values()
                                  for ids in dim.values()),
        }))

    module = SimpleNamespace(LIBERO_PLUS_SUITES=("libero_spatial", "libero_goal"),
                             _write_evaluation_plan=write_plan,
                             base=SimpleNamespace(_atomic_write_json=lambda p, d: p.write_text(json.dumps(d))))
    select_all_plus_tasks(module)
    selected = module._select_task_ids_by_dimension(
        {"libero_spatial": {0: "Camera", 1: "Camera", 2: "Language"},
         "libero_goal": {3: "Camera"}}, ["Camera", "Language"], episodes_per_dimension=1, seed=7)
    assert selected == {"Camera": {"libero_spatial": [0, 1], "libero_goal": [3]},
                        "Language": {"libero_spatial": [2], "libero_goal": []}}
    module._write_evaluation_plan(tmp_path, episodes_per_dimension=1, selected_task_ids=selected)
    report = json.loads((tmp_path/"evaluation_plan.json").read_text())
    assert report["total_episodes"] == 4
    assert report["episodes_per_dimension"] is None
    assert report["actual_episodes_per_dimension"] == {"Camera": 3, "Language": 1}


def test_plus_keeps_all_variants_of_each_canonical_task_in_one_split(tmp_path):
    canonical = tmp_path / "libero/libero/benchmark"
    canonical.mkdir(parents=True)
    suite = "libero_goal"
    names = [f"task_{index}" for index in range(10)]
    (canonical / "libero_suite_task_map.py").write_text(f"libero_task_map = {{'{suite}': {names!r}}}")
    catalog = tmp_path / "catalog.json"
    catalog.write_text(json.dumps({suite: [
        {"id": 2 * index + offset + 1, "name": f"{name}_{dimension}_{index}", "category": dimension}
        for index, name in enumerate(names) for offset, dimension in enumerate(("view", "language"))
    ]}))
    runner = SimpleNamespace(LIBERO_PLUS_SUITES=(suite,), DIMENSION_ORDER=("view", "language"),
                             _task_classification_path=lambda _: catalog)
    protocol = checked_plus_protocol(json.loads(
        (Path(__file__).resolve().parents[1] / "configs/libero-plus-experiment.json").read_text()))
    categories, parents = split_categories(runner, tmp_path, tmp_path, protocol)
    assert [len(split[suite]) for split in categories.values()] == [12, 4, 4]
    for split in categories.values():
        for index in split[suite]:
            sibling = index ^ 1
            assert sibling in split[suite] and parents[suite, index] == parents[suite, sibling]


def test_dataset_audit_rejects_missing_video_and_frame_gaps(tmp_path):
    pa = pytest.importorskip("pyarrow")
    import pyarrow.parquet as pq
    from emerge_jev.benchmarks.dataset_audit import audit_lerobot_v3

    (tmp_path/"meta/episodes").mkdir(parents=True)
    (tmp_path/"data/chunk-000").mkdir(parents=True)
    (tmp_path/"meta/info.json").write_text(json.dumps({
        "codebase_version": "v3.0", "total_episodes": 1, "total_frames": 2,
        "total_tasks": 1, "fps": 10, "data_path": "data/chunk-{chunk_index:03d}/file-{file_index:03d}.parquet",
        "video_path": "videos/{video_key}/chunk-{chunk_index:03d}/file-{file_index:03d}.mp4",
        "features": {"image": {"dtype": "video"}},
    }))
    pq.write_table(pa.Table.from_pylist([{"task_index": 0}]), tmp_path/"meta/tasks.parquet")
    pq.write_table(pa.Table.from_pylist([{"x": 1}, {"x": 2}]), tmp_path/"data/chunk-000/file-000.parquet")
    pq.write_table(pa.Table.from_pylist([{
        "episode_index": 0, "length": 2, "dataset_from_index": 1, "dataset_to_index": 3,
        "data/chunk_index": 0, "data/file_index": 0,
        "videos/image/chunk_index": 0, "videos/image/file_index": 0,
        "videos/image/from_timestamp": 0., "videos/image/to_timestamp": .2,
    }]), tmp_path/"meta/episodes/file-000.parquet")
    report = audit_lerobot_v3(tmp_path)
    assert not report["valid"]
    assert any("gap or overlap" in error for error in report["errors"])
    assert any("Missing video" in error for error in report["errors"])
