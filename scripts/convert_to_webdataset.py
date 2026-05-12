"""
Convert chunked NPZ video datasets into WebDataset tar shards.

Each sample in the output is a pre-packed 128-frame temporal window stored as
a single NPZ inside a tar. This enables pure sequential streaming during training.

Processes datasets by parts: reads chunks from source (local or fuse-mounted blob),
assembles windows, writes shards locally, then uploads to Azure blob.

Usage:
    python scripts/convert_to_webdataset.py \
        --input_dir /path/to/chunked_data_dir \
        --output_dir /path/to/output_shards \
        --window_size 128 \
        --stride 64 \
        --windows_per_shard 100 \
        --num_workers 8 \
        --seed 42
"""
import argparse
import io
import json
import os
import re
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

try:
    import webdataset as wds
except ImportError:
    print("webdataset not installed. Run: pip install webdataset")
    sys.exit(1)


# Fields to keep in output windows (drop metadata-only fields)
KEEP_FIELDS = {
    "img", "keypoints_2d", "keypoints_3d", "keypoints_2d_patch",
    "mano_params.global_orient", "mano_params.hand_pose", "mano_params.betas",
    "has_mano_params", "mano_params_is_axis_angle",
    "right", "box_size", "box_center", "mask",
    "orig_keypoints_2d",
}

# Fields to skip (metadata not needed for training)
SKIP_FIELDS = {"imgname", "data_name", "_scale", "_trans", "img_size"}


def load_index(index_file: str) -> Dict[str, List[Dict]]:
    """Load index2.jsonl -> dict mapping video_id to sorted chunk list."""
    video_metadata: Dict[str, List[Dict]] = {}
    chunk_dir = str(Path(index_file).parent)

    with open(index_file, "r") as f:
        for line in f:
            entry = json.loads(line.strip())
            video_id = entry["data_name"]
            if video_id not in video_metadata:
                video_metadata[video_id] = []
            video_metadata[video_id].append({
                "chunk_id": entry["chunk_id"],
                "chunk_path": os.path.join(chunk_dir, entry["chunk_path"]),
                "length": entry["length"],
            })

    # Sort chunks within each video by chunk_id
    for vid in video_metadata:
        video_metadata[vid].sort(key=lambda x: x["chunk_id"])

    return video_metadata


def build_windows(video_metadata: Dict[str, List[Dict]],
                  window_size: int, stride: int) -> List[Tuple]:
    """
    Build list of (video_id, start_chunk_idx, start_frame_offset)
    for every valid window position.
    """
    valid = []
    for video_id, chunks in video_metadata.items():
        total_frames = sum(c["length"] for c in chunks)
        if total_frames < window_size:
            continue
        for global_start in range(0, total_frames - window_size + 1, stride):
            cumulative = 0
            for chunk_idx, chunk in enumerate(chunks):
                if cumulative + chunk["length"] > global_start:
                    frame_offset = global_start - cumulative
                    valid.append((video_id, chunk_idx, frame_offset))
                    break
                cumulative += chunk["length"]
    return valid


def load_chunk(chunk_path: str) -> Dict[str, np.ndarray]:
    """Load a chunk NPZ file."""
    for attempt in range(3):
        try:
            with np.load(chunk_path, allow_pickle=True) as npz:
                return {key: npz[key] for key in npz.files if key not in SKIP_FIELDS}
        except Exception as e:
            if attempt == 2:
                raise RuntimeError(f"Failed to load {chunk_path}: {e}")
            time.sleep(2 ** attempt)


def assemble_window(video_metadata: Dict[str, List[Dict]],
                    video_id: str, start_chunk_idx: int,
                    start_frame_offset: int, window_size: int,
                    chunk_cache: Dict[str, Dict]) -> Dict[str, np.ndarray]:
    """Assemble a single window from chunks."""
    chunks = video_metadata[video_id]
    collected: Dict[str, list] = defaultdict(list)
    remaining = window_size
    chunk_idx = start_chunk_idx
    frame_offset = start_frame_offset

    while remaining > 0 and chunk_idx < len(chunks):
        chunk_meta = chunks[chunk_idx]
        cp = chunk_meta["chunk_path"]

        if cp not in chunk_cache:
            chunk_cache[cp] = load_chunk(cp)
        chunk_data = chunk_cache[cp]

        take = min(remaining, chunk_meta["length"] - frame_offset)

        for key in chunk_data:
            collected[key].append(chunk_data[key][frame_offset:frame_offset + take])

        remaining -= take
        chunk_idx += 1
        frame_offset = 0

    # Concatenate along temporal axis
    window = {}
    for key, parts in collected.items():
        try:
            arr = np.concatenate(parts, axis=0)
        except (ValueError, TypeError):
            # Object arrays — flatten and re-concatenate
            flat = []
            for p in parts:
                if p.dtype == object:
                    flat.extend(list(p))
                else:
                    flat.extend(list(p))
            arr = np.array(flat, dtype=object)
        window[key] = arr

    assert window["img"].shape[0] == window_size, (
        f"Expected {window_size} frames, got {window['img'].shape[0]}"
    )

    return window


def normalize_window(window: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
    """Normalize dtypes and convert to compact representation."""
    # Convert img to float16 to save space
    if "img" in window:
        window["img"] = window["img"].astype(np.float16)

    # Ensure numeric types for object arrays
    if "right" in window:
        arr = window["right"]
        if arr.dtype == object:
            window["right"] = np.array([float(x) for x in arr], dtype=np.float32)
        else:
            window["right"] = arr.astype(np.float32)

    if "box_size" in window:
        arr = window["box_size"]
        if arr.dtype == object:
            window["box_size"] = np.array([float(x) for x in arr], dtype=np.float32)
        else:
            window["box_size"] = arr.astype(np.float32)

    # Normalize has_mano_params: may be (N, 3) float or object array of dicts
    if "has_mano_params" in window:
        arr = window["has_mano_params"]
        if arr.dtype == object and len(arr) > 0 and isinstance(arr[0], dict):
            # Convert list of dicts to (N, 3) array [global_orient, hand_pose, betas]
            keys = ["global_orient", "hand_pose", "betas"]
            window["has_mano_params"] = np.array(
                [[float(d[k]) for k in keys] for d in arr], dtype=np.float32
            )
        else:
            window["has_mano_params"] = arr.astype(np.float32)

    # Normalize mano_params_is_axis_angle: may be object array of dicts
    if "mano_params_is_axis_angle" in window:
        arr = window["mano_params_is_axis_angle"]
        if arr.dtype == object and len(arr) > 0 and isinstance(arr[0], dict):
            keys = ["global_orient", "hand_pose", "betas"]
            window["mano_params_is_axis_angle"] = np.array(
                [[float(d[k]) for k in keys] for d in arr], dtype=np.float32
            )
        else:
            window["mano_params_is_axis_angle"] = arr.astype(np.float32)

    # Remove skeleton images (large, not needed for training)
    window.pop("skeleton_img", None)
    window.pop("skeleton_img_w_bg", None)

    return window


def pack_window_to_npz_bytes(window: Dict[str, np.ndarray]) -> bytes:
    """Pack a window dict into compressed NPZ bytes."""
    buf = io.BytesIO()
    np.savez_compressed(buf, **window)
    return buf.getvalue()


def main():
    parser = argparse.ArgumentParser(description="Convert chunked NPZ to WebDataset shards")
    parser.add_argument("--input_dir", type=str, required=True,
                        help="Directory containing index2.jsonl and chunk_*.npz files")
    parser.add_argument("--output_dir", type=str, required=True,
                        help="Output directory for tar shards")
    parser.add_argument("--window_size", type=int, default=128)
    parser.add_argument("--stride", type=int, default=64)
    parser.add_argument("--windows_per_shard", type=int, default=100,
                        help="Number of windows per tar shard")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max_cache_chunks", type=int, default=500,
                        help="Max chunks to keep in memory cache")
    parser.add_argument("--start_shard", type=int, default=0,
                        help="Resume from this shard index (skip earlier windows)")
    parser.add_argument("--max_shards", type=int, default=None,
                        help="Stop after writing this many shards (for partial processing)")
    parser.add_argument("--split", type=str, default=None, choices=["train", "val"],
                        help="If set, split videos by holding out last video per object category for val")
    args = parser.parse_args()

    # Setup
    input_dir = Path(args.input_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    index_file = str(input_dir / "index2.jsonl")
    if not os.path.exists(index_file):
        print(f"ERROR: index2.jsonl not found at {index_file}")
        sys.exit(1)

    print(f"Loading index from {index_file}...")
    video_metadata = load_index(index_file)
    print(f"  Found {len(video_metadata)} videos")

    # Apply train/val split if requested (hold out last video per object category)
    if args.split:
        categories = defaultdict(list)
        for vid in video_metadata.keys():
            # Extract short name (e.g. "ABF10" from "ho3d-train/ABF10")
            short = vid.split("/")[-1]
            cat = re.match(r'^([A-Za-z]+)', short).group(1)
            categories[cat].append(vid)

        val_videos = set()
        for cat, vids in categories.items():
            # Sort by numeric suffix to pick the last one
            vids_sorted = sorted(vids, key=lambda v: int(re.search(r'(\d+)$', v.split("/")[-1]).group(1)))
            val_videos.add(vids_sorted[-1])

        if args.split == "train":
            keep = {v for v in video_metadata if v not in val_videos}
        else:
            keep = val_videos

        video_metadata = {v: chunks for v, chunks in video_metadata.items() if v in keep}
        print(f"  Split={args.split}: kept {len(video_metadata)} videos "
              f"(held out {len(val_videos)} val videos)")
        if args.split == "val":
            print(f"  Val videos: {sorted([v.split('/')[-1] for v in val_videos])}")

    print(f"Building windows (size={args.window_size}, stride={args.stride})...")
    windows = build_windows(video_metadata, args.window_size, args.stride)
    print(f"  Total windows: {len(windows)}")

    # Shuffle windows for better training randomization
    rng = np.random.default_rng(args.seed)
    indices = np.arange(len(windows))
    rng.shuffle(indices)
    windows = [windows[i] for i in indices]

    # Calculate shard info
    total_shards = (len(windows) + args.windows_per_shard - 1) // args.windows_per_shard
    print(f"  Total shards: {total_shards} ({args.windows_per_shard} windows/shard)")

    # Handle resume
    start_window = args.start_shard * args.windows_per_shard
    if start_window > 0:
        print(f"  Resuming from shard {args.start_shard} (window {start_window})")

    # Process
    chunk_cache: Dict[str, Dict] = {}
    global_idx = start_window
    shards_written = 0
    t0 = time.time()

    for shard_idx in range(args.start_shard, total_shards):
        if args.max_shards and shards_written >= args.max_shards:
            print(f"Reached max_shards={args.max_shards}, stopping.")
            break

        shard_path = str(output_dir / f"{shard_idx:06d}.tar")
        shard_start = shard_idx * args.windows_per_shard
        shard_end = min(shard_start + args.windows_per_shard, len(windows))

        with wds.TarWriter(shard_path) as sink:
            for win_idx in range(shard_start, shard_end):
                video_id, start_chunk_idx, frame_offset = windows[win_idx]

                try:
                    window = assemble_window(
                        video_metadata, video_id,
                        start_chunk_idx, frame_offset,
                        args.window_size, chunk_cache
                    )
                    window = normalize_window(window)
                    npz_bytes = pack_window_to_npz_bytes(window)

                    sink.write({
                        "__key__": f"window_{global_idx:08d}",
                        "npz": npz_bytes,
                    })
                except Exception as e:
                    print(f"  WARNING: Failed window {win_idx} "
                          f"(video={video_id}, chunk={start_chunk_idx}, "
                          f"offset={frame_offset}): {e}")
                    continue

                global_idx += 1

                # Evict old cache entries
                if len(chunk_cache) > args.max_cache_chunks:
                    # Remove oldest half
                    keys = list(chunk_cache.keys())
                    for k in keys[:len(keys) // 2]:
                        del chunk_cache[k]

        shards_written += 1
        elapsed = time.time() - t0
        rate = shards_written / elapsed * 3600 if elapsed > 0 else 0
        print(f"  Shard {shard_idx:06d} written ({shard_end - shard_start} windows) | "
              f"{shards_written}/{total_shards - args.start_shard} | "
              f"{rate:.0f} shards/hr | "
              f"elapsed {elapsed/60:.1f}min")

    print(f"\nDone! Wrote {shards_written} shards to {output_dir}")
    print(f"Total time: {(time.time() - t0)/60:.1f} minutes")


if __name__ == "__main__":
    main()
