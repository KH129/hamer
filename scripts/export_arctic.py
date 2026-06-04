#!/usr/bin/env python3
"""
Export HaPTIC-preprocessed ARCTIC clip labels to HaMeR-compatible per-frame pkl files.

Reads:
  - HaPTIC ARCTIC top-level clip index (*.data.pyd)
  - HaPTIC per-clip label files (*.pyd)
  - ARCTIC official cropped_images/images_zips sequence zip files

Writes:
  {out_dir}/{subject}_{seq}_view{view}/{frame_idx:06d}_{hand}.pkl

Each pkl contains:
  {__key__, jpg, data.pyd, mask}

The output contract matches hamer_clean/scripts/chunk_dataset.py.
"""

from __future__ import annotations

import argparse
import io
import os
import pickle
import re
import sys
import time
import zipfile
from collections import defaultdict
from multiprocessing import Pool
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import cv2
import numpy as np


MIN_VALID_FRAMES = 128
ZIP_CACHE: Dict[str, zipfile.ZipFile] = {}
CLUSTER_PREFIXES = (
    "/is/cluster/shared/datasets/ps/arctic/v1_0/data/images_zips/",
    "/is/cluster/shared/datasets/ps/arctic/v1_0/data/cropped_images/",
    "/is/cluster/fast/yye/data/arctic/",
)


def load_pickle(path: Path):
    with open(path, "rb") as f:
        return pickle.load(f)


def infer_dataset_name(data_pyd_path: Path) -> str:
    name = data_pyd_path.name
    for suffix in ("_clip.data.pyd", ".data.pyd", ".pyd"):
        if name.endswith(suffix):
            name = name[: -len(suffix)]
            break
    return name.replace("_", "-")


def normalize_rel_image_path(imgname: str) -> str:
    s = str(imgname).replace("\\", "/")
    for prefix in CLUSTER_PREFIXES:
        if s.startswith(prefix):
            return s[len(prefix) :].lstrip("/")
    match = re.search(r"(s\d{2}/.+)", s)
    if match:
        return match.group(1)
    return s.lstrip("/")


def parse_label_relpath(relpath: str) -> Tuple[str, str, str, int, int]:
    rel = str(relpath).replace("\\", "/")
    parts = rel.split("/")
    if len(parts) < 4:
        raise ValueError(f"Unexpected label path: {relpath}")
    subject, seq, view = parts[0], parts[1], parts[2]
    clip_name = parts[-1].replace(".pyd", "")
    start_s, end_s = clip_name.split("_")
    return subject, seq, view, int(start_s), int(end_s)


def frame_id_from_imgname(imgname: str) -> int:
    stem = Path(str(imgname)).stem
    return int(stem)


def longest_contiguous_run(frame_ids: Sequence[int]) -> int:
    if not frame_ids:
        return 0
    longest = 1
    current = 1
    prev = frame_ids[0]
    for frame_id in frame_ids[1:]:
        if frame_id == prev + 1:
            current += 1
        else:
            longest = max(longest, current)
            current = 1
        prev = frame_id
    return max(longest, current)


def get_selected_views(view_arg: str) -> set[str]:
    if view_arg == "ego":
        return {"0"}
    if view_arg == "exo":
        return {str(i) for i in range(1, 9)}
    if view_arg == "all":
        return {str(i) for i in range(0, 9)}
    raise ValueError(f"Unsupported --view={view_arg}")


def get_zip_handle(zip_path: Path) -> zipfile.ZipFile:
    zip_key = str(zip_path)
    zf = ZIP_CACHE.get(zip_key)
    if zf is None:
        zf = zipfile.ZipFile(zip_path, "r")
        ZIP_CACHE[zip_key] = zf
    return zf


def decode_rgb_image(buf: bytes, image_source: str) -> np.ndarray:
    arr = np.frombuffer(buf, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError(f"Failed to decode image bytes from {image_source}")
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def load_image(images_root: Path, rel_img: str) -> np.ndarray:
    rel_img = normalize_rel_image_path(rel_img)
    direct_path = images_root / rel_img
    if direct_path.exists():
        img = cv2.imread(str(direct_path), cv2.IMREAD_COLOR)
        if img is None:
            raise ValueError(f"Failed to read image {direct_path}")
        return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    parts = rel_img.split("/")
    if len(parts) < 4:
        raise FileNotFoundError(f"Could not resolve ARCTIC image path: {rel_img}")
    subject, seq = parts[0], parts[1]
    inner_candidates = [
        "/".join(parts[2:]),
        "/".join(parts[1:]),
        rel_img,
    ]
    zip_candidates = [
        images_root / subject / f"{seq}.zip",
        images_root / f"{seq}.zip",
        images_root / rel_img.replace(".jpg", ".zip"),
    ]

    for zip_path in zip_candidates:
        if not zip_path.exists():
            continue
        zf = get_zip_handle(zip_path)
        for inner_name in inner_candidates:
            try:
                with zf.open(inner_name, "r") as f:
                    return decode_rgb_image(f.read(), f"{zip_path}:{inner_name}")
            except KeyError:
                continue
        raise FileNotFoundError(
            f"Found zip {zip_path}, but none of {inner_candidates} exist inside it"
        )

    raise FileNotFoundError(
        f"Could not find ARCTIC image for {rel_img}; tried direct file and zip roots under {images_root}"
    )


def build_keypoints_2d(clip_data: dict, idx: int) -> np.ndarray:
    if "hand_keypoints_2d" in clip_data:
        kp2_src = np.asarray(clip_data["hand_keypoints_2d"][idx], dtype=np.float32)
    else:
        kp2_src = np.zeros((21, 3), dtype=np.float32)
    if "hand_keypoints_3d" in clip_data:
        kp3_src = np.asarray(clip_data["hand_keypoints_3d"][idx], dtype=np.float32)
    else:
        kp3_src = np.zeros((21, 4), dtype=np.float32)
    kp2 = np.zeros((21, 3), dtype=np.float32)
    kp2[:, :2] = kp2_src[:, :2]
    if kp3_src.shape[1] >= 4:
        valid = kp3_src[:, 3]
    elif kp2_src.shape[1] >= 3:
        valid = np.isfinite(kp2_src[:, 2]).astype(np.float32) * (kp2_src[:, 2] != 0).astype(np.float32)
    else:
        valid = np.ones(21, dtype=np.float32)
    kp2[:, 2] = valid.astype(np.float32)
    return kp2


def build_keypoints_3d(clip_data: dict, idx: int) -> np.ndarray:
    if "hand_keypoints_3d" in clip_data:
        kp3_src = np.asarray(clip_data["hand_keypoints_3d"][idx], dtype=np.float32)
    else:
        kp3_src = np.zeros((21, 4), dtype=np.float32)
    kp3 = np.zeros((21, 4), dtype=np.float32)
    kp3[:, :3] = kp3_src[:, :3]
    if kp3_src.shape[1] >= 4:
        kp3[:, 3] = kp3_src[:, 3].astype(np.float32)
    else:
        kp3[:, 3] = np.isfinite(kp3[:, :3]).all(axis=1).astype(np.float32)
    return kp3


def scalar_or_default(array_dict: dict, key: str, idx: int, default, dtype=None):
    if key not in array_dict:
        return default
    value = array_dict[key][idx]
    if dtype is not None:
        return dtype(value)
    return value


def array_or_default(array_dict: dict, key: str, idx: int, shape: Tuple[int, ...], default_value=0.0) -> np.ndarray:
    if key not in array_dict:
        return np.full(shape, default_value, dtype=np.float32)
    return np.asarray(array_dict[key][idx], dtype=np.float32)


def frame_is_valid(frame_meta: dict) -> bool:
    scale = frame_meta["scale"]
    kp3 = frame_meta["keypoints_3d"]
    if not np.isfinite(scale).all() or not np.isfinite(frame_meta["center"]).all():
        return False
    if (scale * 200.0 < 1.0).any():
        return False
    if not np.isfinite(kp3[:, :3]).any():
        return False
    return True


def build_frame_records(label_root: Path, clip_rel_paths: Sequence[str]) -> Dict[int, dict]:
    frame_records: Dict[int, dict] = {}
    for clip_rel in sorted(clip_rel_paths, key=lambda p: parse_label_relpath(p)[3]):
        clip_path = label_root / clip_rel
        clip_data = load_pickle(clip_path)
        num_frames = len(clip_data["imgname"])
        for idx in range(num_frames):
            rel_img = normalize_rel_image_path(clip_data["imgname"][idx])
            frame_id = frame_id_from_imgname(rel_img)
            extra_info = scalar_or_default(clip_data, "extra_info", idx, {})
            if not isinstance(extra_info, dict):
                extra_info = {}
            cTw = array_or_default(clip_data, "cTw", idx, (4, 4), default_value=0.0)
            focal = array_or_default(clip_data, "focal", idx, (3, 3), default_value=0.0)
            if frame_id in frame_records:
                continue
            frame_records[frame_id] = {
                "rel_img": rel_img,
                "center": np.asarray(clip_data["center"][idx], dtype=np.float32),
                "scale": np.asarray(clip_data["scale"][idx], dtype=np.float32).reshape(-1),
                "right": np.float32(scalar_or_default(clip_data, "right", idx, 1.0, float)),
                "hand_pose": array_or_default(clip_data, "hand_pose", idx, (48,), 0.0),
                "betas": array_or_default(clip_data, "betas", idx, (10,), 0.0),
                "has_hand_pose": np.float32(scalar_or_default(clip_data, "has_hand_pose", idx, 0.0, float)),
                "has_betas": np.float32(scalar_or_default(clip_data, "has_betas", idx, 0.0, float)),
                "personid": int(scalar_or_default(clip_data, "person_id", idx, 0, int)),
                "keypoints_2d": build_keypoints_2d(clip_data, idx),
                "keypoints_3d": build_keypoints_3d(clip_data, idx),
                "extra_info": {
                    **extra_info,
                    "source_clip": clip_rel,
                    "source_imgname": rel_img,
                    "frame_id": frame_id,
                    "cTw": cTw.astype(np.float32),
                    "focal": focal.astype(np.float32),
                },
            }
            if "hand_tsl" in clip_data:
                frame_records[frame_id]["extra_info"]["hand_tsl"] = np.asarray(
                    clip_data["hand_tsl"][idx], dtype=np.float32
                )
            scale = frame_records[frame_id]["scale"]
            if scale.size == 1:
                frame_records[frame_id]["scale"] = np.repeat(scale, 2).astype(np.float32)
            frame_records[frame_id]["valid"] = frame_is_valid(frame_records[frame_id])
    return frame_records


def export_one_frame(task: dict) -> Tuple[str, Optional[str]]:
    output_path = Path(task["output_path"])
    if output_path.exists():
        return "exists", None
    try:
        image = load_image(Path(task["images_root"]), task["rel_img"])
        mask = np.ones((image.shape[0], image.shape[1]), dtype=bool)
        item = {
            "__key__": task["pkl_key"],
            "jpg": image.astype(np.uint8),
            "mask": mask,
            "data.pyd": {
                "keypoints_2d": task["keypoints_2d"].astype(np.float32),
                "keypoints_3d": task["keypoints_3d"].astype(np.float32),
                "center": task["center"].astype(np.float32),
                "scale": task["scale"].astype(np.float32),
                "hand_pose": task["hand_pose"].astype(np.float32),
                "betas": task["betas"].astype(np.float32),
                "right": np.float32(task["right"]),
                "has_hand_pose": np.float32(task["has_hand_pose"]),
                "has_betas": np.float32(task["has_betas"]),
                "personid": int(task["personid"]),
                "extra_info": task["extra_info"],
            },
        }
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, "wb") as f:
            pickle.dump(item, f, protocol=pickle.HIGHEST_PROTOCOL)
        return "written", None
    except Exception as e:  # pragma: no cover - best-effort exporter
        return "error", f"{task['output_path']}: {e}"


def build_export_tasks(
    images_root: Path,
    out_dir: Path,
    dataset_name: str,
    subject: str,
    seq: str,
    view: str,
    frame_records: Dict[int, dict],
    max_frames: Optional[int] = None,
) -> List[dict]:
    video_name = f"{subject}_{seq}_view{view}"
    hand_name = None
    tasks = []
    valid_frame_ids = sorted([fid for fid, rec in frame_records.items() if rec["valid"]])
    for frame_id in valid_frame_ids:
        if max_frames is not None and len(tasks) >= max_frames:
            break
        rec = frame_records[frame_id]
        right = float(rec["right"])
        hand_name = "right" if right >= 0.5 else "left"
        frame_stub = f"{frame_id:06d}_{hand_name}"
        tasks.append(
            {
                "images_root": str(images_root),
                "rel_img": rec["rel_img"],
                "center": rec["center"],
                "scale": rec["scale"],
                "right": rec["right"],
                "hand_pose": rec["hand_pose"],
                "betas": rec["betas"],
                "has_hand_pose": rec["has_hand_pose"],
                "has_betas": rec["has_betas"],
                "personid": rec["personid"],
                "keypoints_2d": rec["keypoints_2d"],
                "keypoints_3d": rec["keypoints_3d"],
                "extra_info": rec["extra_info"],
                "output_path": str(out_dir / video_name / f"{frame_stub}.pkl"),
                "pkl_key": f"{dataset_name}/{video_name}/{frame_stub}",
            }
        )
    return tasks


def process_video(job: dict) -> dict:
    frame_records = build_frame_records(Path(job["label_root"]), job["clip_rel_paths"])
    valid_frame_ids = sorted([fid for fid, rec in frame_records.items() if rec["valid"]])
    longest_run = longest_contiguous_run(valid_frame_ids)
    stats = {
        "video_name": f"{job['subject']}_{job['seq']}_view{job['view']}",
        "candidate_frames": len(frame_records),
        "valid_frames": len(valid_frame_ids),
        "longest_run": longest_run,
        "written": 0,
        "exists": 0,
        "errors": [],
        "skipped_short": False,
    }
    if longest_run < MIN_VALID_FRAMES:
        stats["skipped_short"] = True
        return stats

    tasks = build_export_tasks(
        images_root=Path(job["images_root"]),
        out_dir=Path(job["out_dir"]),
        dataset_name=job["dataset_name"],
        subject=job["subject"],
        seq=job["seq"],
        view=job["view"],
        frame_records=frame_records,
        max_frames=job.get("max_frames"),
    )
    for task in tasks:
        status, error = export_one_frame(task)
        if status == "written":
            stats["written"] += 1
        elif status == "exists":
            stats["exists"] += 1
        else:
            stats["errors"].append(error)
    return stats


def main() -> None:
    parser = argparse.ArgumentParser(description="Export ARCTIC HaPTIC clip labels to HaMeR pkl format")
    parser.add_argument("--data_pyd", type=str, required=True, help="Path to arctic_{train,val}-{ego,exo}_clip.data.pyd")
    parser.add_argument("--images_root", type=str, required=True, help="Root containing ARCTIC images_zips/ or cropped_images/")
    parser.add_argument("--out_dir", type=str, required=True, help="Output directory for per-frame pkl files")
    parser.add_argument("--view", type=str, default="all", choices=["ego", "exo", "all"], help="Views to export")
    parser.add_argument("--workers", type=int, default=8, help="Parallel video workers")
    parser.add_argument("--limit", type=int, default=None, help="Optional max number of frames to export (sequential mode)")
    args = parser.parse_args()

    data_pyd_path = Path(args.data_pyd)
    label_root = data_pyd_path.parent
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    images_root = Path(args.images_root)
    if not images_root.exists():
        raise FileNotFoundError(f"--images_root does not exist: {images_root}")

    t0 = time.time()
    meta = load_pickle(data_pyd_path)
    if not isinstance(meta, dict) or "labelname" not in meta:
        raise ValueError(f"Unexpected top-level format in {data_pyd_path}")

    selected_views = get_selected_views(args.view)
    dataset_name = infer_dataset_name(data_pyd_path)

    grouped: Dict[Tuple[str, str, str], List[str]] = defaultdict(list)
    for rel in meta["labelname"]:
        subject, seq, view, _start, _end = parse_label_relpath(rel)
        if view not in selected_views:
            continue
        grouped[(subject, seq, view)].append(rel)

    video_jobs = []
    for (subject, seq, view), clip_rel_paths in sorted(grouped.items()):
        video_jobs.append(
            {
                "label_root": str(label_root),
                "images_root": str(images_root),
                "out_dir": str(out_dir),
                "dataset_name": dataset_name,
                "subject": subject,
                "seq": seq,
                "view": view,
                "clip_rel_paths": sorted(clip_rel_paths, key=lambda p: parse_label_relpath(p)[3]),
            }
        )

    print(f"Loaded {len(meta['labelname'])} clip entries from {data_pyd_path}")
    print(f"Selected {len(video_jobs)} videos for view={args.view}")
    print(f"Output dataset prefix: {dataset_name}")
    if args.limit is not None:
        print(f"Frame limit enabled: {args.limit} (sequential mode)")

    results = []
    total_written = 0
    total_exists = 0
    skipped_short = 0
    error_count = 0

    if args.limit is not None or args.workers <= 1:
        remaining = args.limit
        for job in video_jobs:
            if remaining is not None and remaining <= 0:
                break
            if remaining is not None:
                job = {**job, "max_frames": remaining}
            result = process_video(job)
            results.append(result)
            total_written += result["written"]
            total_exists += result["exists"]
            skipped_short += int(result["skipped_short"])
            error_count += len(result["errors"])
            if remaining is not None:
                remaining -= result["written"] + result["exists"]
            print(
                f"[{result['video_name']}] candidates={result['candidate_frames']} valid={result['valid_frames']} "
                f"run={result['longest_run']} written={result['written']} exists={result['exists']} errors={len(result['errors'])}"
            )
            if result["skipped_short"]:
                print(f"  skipped: longest contiguous valid run < {MIN_VALID_FRAMES}")
            for err in result["errors"][:10]:
                print(f"  error: {err}")
    else:
        with Pool(processes=args.workers) as pool:
            for result in pool.imap_unordered(process_video, video_jobs, chunksize=1):
                results.append(result)
                total_written += result["written"]
                total_exists += result["exists"]
                skipped_short += int(result["skipped_short"])
                error_count += len(result["errors"])
                print(
                    f"[{result['video_name']}] candidates={result['candidate_frames']} valid={result['valid_frames']} "
                    f"run={result['longest_run']} written={result['written']} exists={result['exists']} errors={len(result['errors'])}"
                )
                if result["skipped_short"]:
                    print(f"  skipped: longest contiguous valid run < {MIN_VALID_FRAMES}")
                for err in result["errors"][:5]:
                    print(f"  error: {err}")

    dt = time.time() - t0
    print(
        f"Done in {dt/60.0:.1f} min | videos={len(results)} written={total_written} "
        f"exists={total_exists} skipped_short={skipped_short} errors={error_count}"
    )


if __name__ == "__main__":
    main()
