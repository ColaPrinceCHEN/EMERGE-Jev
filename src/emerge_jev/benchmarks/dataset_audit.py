"""Structural checks for the existing LeRobot v3 LIBERO demonstrations."""
import argparse
import json
from pathlib import Path


def audit_lerobot_v3(root):
    import pyarrow.parquet as pq

    root = Path(root)
    info = json.loads((root/"meta/info.json").read_text())
    if info["codebase_version"] != "v3.0":
        raise ValueError("This audit expects LeRobot v3; v2 has a different episode layout")
    episodes = []
    for p in sorted((root/"meta/episodes").rglob("*.parquet")):
        episodes.extend(pq.read_table(p).to_pylist())
    errors = []
    ids = [r["episode_index"] for r in episodes]
    if sorted(ids) != list(range(info["total_episodes"])):
        errors.append("Missing, duplicate, or unexpected episode indices")
    if sum(r["length"] for r in episodes) != info["total_frames"]:
        errors.append("Episode lengths do not sum to total_frames")
    cursor = 0
    for r in sorted(episodes, key=lambda r: r["episode_index"]):
        if r["dataset_from_index"] != cursor or r["dataset_to_index"]-cursor != r["length"]:
            errors.append(f"Episode {r['episode_index']} has a gap or overlap in frame indices")
        cursor = r["dataset_to_index"]
        data = info["data_path"].format(chunk_index=r["data/chunk_index"], file_index=r["data/file_index"])
        if not (root/data).is_file():
            errors.append(f"Missing data file {data}")
        for key, feature in info["features"].items():
            if feature["dtype"] != "video":
                continue
            prefix = "videos/"+key
            video = info["video_path"].format(video_key=key, chunk_index=r[prefix+"/chunk_index"],
                                              file_index=r[prefix+"/file_index"])
            if not (root/video).is_file():
                errors.append(f"Missing video {video}")
            start, end = r[prefix+"/from_timestamp"], r[prefix+"/to_timestamp"]
            if start < 0 or end <= start or abs((end-start)*info["fps"]-r["length"]) > 1.1:
                errors.append(f"Episode {r['episode_index']} has inconsistent video timestamps")
    data_files = sorted((root/"data").rglob("*.parquet"))
    frame_count = sum(pq.ParquetFile(p).metadata.num_rows for p in data_files)
    if frame_count != info["total_frames"]:
        errors.append("Parquet frame count does not match total_frames")
    tasks = pq.read_table(root/"meta/tasks.parquet")
    if tasks.num_rows != info["total_tasks"]:
        errors.append("Task table does not match total_tasks")
    return {"path": str(root.resolve()), "format": "LeRobot v3", "episodes": len(episodes),
            "frames": frame_count, "tasks": tasks.num_rows, "data_files": len(data_files),
            "video_files": len(list((root/"videos").rglob("*.mp4"))),
            "valid": not errors, "errors": errors}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    report = audit_lerobot_v3(args.dataset)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=2)+"\n")
    print(json.dumps(report, indent=2))
    return 0 if report["valid"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
