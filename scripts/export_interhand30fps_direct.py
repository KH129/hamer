"""
Export InterHand2.6M 30fps raw images + annotations directly to chunked NPZ format.

Combines the export and chunking steps to avoid creating intermediate pkl files
(which would require ~1.6TB of disk space).

Pipeline: raw images + annotations → crop/normalize → chunked NPZ + index2.jsonl

Usage:
    python scripts/export_interhand30fps_direct.py \
        --image_dir /home/t-zeyihuang/interhand30fps_images/train \
        --annot_dir /datadisk/t-zeyihuang/interhand_30fps_annotations/annotations/train \
        --output_dir /datadisk/t-zeyihuang/interhand30fps_chunked \
        --min_frames 128 \
        --chunk_size 8 \
        --num_workers 16
"""
import argparse
import json
import os
import sys
import time
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

# Add parent to path for hamer imports
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from hamer.datasets.utils import expand_to_aspect_ratio, get_example
from hamer.datasets.image_dataset import FLIP_KEYPOINT_PERMUTATION

DEFAULT_MEAN = 255. * np.array([0.485, 0.456, 0.406])
DEFAULT_STD = 255. * np.array([0.229, 0.224, 0.225])
DEFAULT_IMG_SIZE = 256
DEFAULT_BBOX_SHAPE = [192, 256]


def world2cam(world_coord, R, t):
    cam_coord = np.dot(R, world_coord.T).T + t.reshape(1, 3)
    return cam_coord


def cam2pixel(cam_coord, f, c):
    x = cam_coord[:, 0] / (cam_coord[:, 2] + 1e-8) * f[0] + c[0]
    y = cam_coord[:, 1] / (cam_coord[:, 2] + 1e-8) * f[1] + c[1]
    z = cam_coord[:, 2]
    return np.stack([x, y, z], axis=1)


def get_bbox(joint_img, joint_valid, expansion_factor=1.5):
    valid_mask = joint_valid.flatten() > 0.5
    if valid_mask.sum() < 2:
        return None
    x = joint_img[valid_mask, 0]
    y = joint_img[valid_mask, 1]
    xmin, xmax = x.min(), x.max()
    ymin, ymax = y.min(), y.max()
    cx = (xmin + xmax) / 2
    cy = (ymin + ymax) / 2
    w = (xmax - xmin) * expansion_factor
    h = (ymax - ymin) * expansion_factor
    return np.array([cx, cy]), np.array([w / 200., h / 200.])


def process_frame_direct(image_path, hand_idx, world_coord, joint_valid,
                         mano_params, cam_R, cam_t, focal, princpt, key):
    """Process a single frame from raw data directly to chunked format."""
    if not os.path.exists(image_path):
        return None

    img = cv2.imread(image_path)
    if img is None:
        return None
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    # Select joints for this hand (0:21 = right, 21:42 = left)
    joints_3d_world = np.array(world_coord[hand_idx*21:(hand_idx+1)*21], dtype=np.float32)
    jv = np.array(joint_valid[hand_idx*21:(hand_idx+1)*21], dtype=np.float32).flatten()

    # Transform to camera coords
    joints_3d_cam = world2cam(joints_3d_world, cam_R, cam_t)
    joints_3d_cam_m = joints_3d_cam / 1000.0

    # Project to 2D
    joints_2d = cam2pixel(joints_3d_cam, focal, princpt)

    # Get bbox from 2D joints
    bbox_result = get_bbox(joints_2d[:, :2], jv)
    if bbox_result is None:
        return None
    center, scale = bbox_result

    # Construct keypoints
    keypoints_2d = np.zeros((21, 3), dtype=np.float32)
    keypoints_2d[:, :2] = joints_2d[:, :2]
    keypoints_2d[:, 2] = jv

    root = joints_3d_cam_m[0:1].copy()
    keypoints_3d = np.zeros((21, 4), dtype=np.float32)
    keypoints_3d[:, :3] = joints_3d_cam_m - root
    keypoints_3d[:, 3] = jv

    # MANO parameters
    has_hand_pose = 0.0
    has_betas = 0.0
    hand_pose = np.zeros(48, dtype=np.float32)
    betas = np.zeros(10, dtype=np.float32)
    if mano_params is not None:
        hand_pose = np.array(mano_params['pose'], dtype=np.float32)
        betas = np.array(mano_params['shape'], dtype=np.float32)
        has_hand_pose = 1.0
        has_betas = 1.0

    is_right = 1.0 if hand_idx == 0 else 0.0

    # --- Now do the chunk_dataset processing (crop/normalize) ---
    bbox_size = expand_to_aspect_ratio(scale * 200, target_aspect_ratio=DEFAULT_BBOX_SHAPE).max()
    if bbox_size < 1:
        return None

    mano_dict = {
        'global_orient': hand_pose[:3],
        'hand_pose': hand_pose[3:],
        'betas': betas,
    }
    has_mano_dict = {
        'global_orient': np.float32(has_hand_pose),
        'hand_pose': np.float32(has_hand_pose),
        'betas': np.float32(has_betas),
    }

    mask = np.ones((img.shape[0], img.shape[1]), dtype=np.uint8) * 255
    img_rgba = np.concatenate([img, mask[:, :, None]], axis=2)

    orig_keypoints_2d = keypoints_2d.copy()

    result = get_example(
        img_rgba,
        center[0], center[1],
        bbox_size, bbox_size,
        keypoints_2d, keypoints_3d,
        mano_dict, has_mano_dict,
        FLIP_KEYPOINT_PERMUTATION,
        DEFAULT_IMG_SIZE, DEFAULT_IMG_SIZE,
        DEFAULT_MEAN, DEFAULT_STD, False, is_right, None,
        is_bgr=False, return_trans=True,
        use_skimage_antialias=False,
        border_mode=cv2.BORDER_CONSTANT,
    )

    img_patch_rgba, kp2d, kp3d, mano_out, has_mano_out, img_size, trans = result

    img_patch = img_patch_rgba[:3, :, :]
    mask_patch = (img_patch_rgba[3, :, :] / 255.0).clip(0, 1)
    if (mask_patch < 0.5).all():
        mask_patch = np.ones_like(mask_patch)

    kp2d_patch = kp2d.copy()
    kp2d_patch[:, :-1] = kp2d_patch[:, :-1] * 2.0

    prefix_split = key.split('/')
    data_name = '/'.join(prefix_split[:-1])

    frame_data = {
        'img': img_patch,
        'mask': mask_patch,
        'right': is_right,
        'keypoints_2d': kp2d.astype(np.float32),
        'keypoints_2d_patch': kp2d_patch.astype(np.float32),
        'keypoints_3d': kp3d.astype(np.float32),
        'orig_keypoints_2d': orig_keypoints_2d,
        'box_center': center.copy(),
        'box_size': bbox_size,
        'img_size': 1.0 * img_size[::-1].copy(),
        'has_mano_params': np.array([has_mano_out['global_orient'],
                                      has_mano_out['hand_pose'],
                                      has_mano_out['betas']]),
        'mano_params_is_axis_angle': np.array([True, True, False]),
        'imgname': key,
        '_scale': scale,
        '_trans': trans,
        'data_name': data_name,
        'mano_params.global_orient': mano_out['global_orient'],
        'mano_params.hand_pose': mano_out['hand_pose'],
        'mano_params.betas': mano_out['betas'],
    }
    return frame_data


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--image_dir", type=str, required=True)
    parser.add_argument("--annot_dir", type=str, required=True)
    parser.add_argument("--output_dir", type=str, required=True)
    parser.add_argument("--min_frames", type=int, default=128)
    parser.add_argument("--chunk_size", type=int, default=8)
    parser.add_argument("--captures", type=str, default=None,
                        help="Comma-separated capture IDs to process (default: all)")
    parser.add_argument("--float16", action='store_true',
                        help="Store images as float16 to save disk space")
    parser.add_argument("--resume", action='store_true')
    args = parser.parse_args()

    MEAN, STD = DEFAULT_MEAN, DEFAULT_STD
    IMG_SIZE = DEFAULT_IMG_SIZE

    print("Loading annotations...", flush=True)
    t0 = time.time()

    data_json_path = os.path.join(args.annot_dir, "InterHand2.6M_train_data.json")
    print(f"  Loading {data_json_path}...", flush=True)
    with open(data_json_path) as f:
        data_json = json.load(f)
    images_list = data_json['images']
    annotations_list = data_json['annotations']
    print(f"  {len(images_list)} images, {len(annotations_list)} annotations")

    id_to_img = {img['id']: img for img in images_list}
    id_to_annot = {ann['image_id']: ann for ann in annotations_list}

    mano_path = os.path.join(args.annot_dir, "InterHand2.6M_train_MANO_NeuralAnnot.json")
    print(f"  Loading {mano_path}...", flush=True)
    with open(mano_path) as f:
        mano_data = json.load(f)

    j3d_path = os.path.join(args.annot_dir, "InterHand2.6M_train_joint_3d.json")
    print(f"  Loading {j3d_path}...", flush=True)
    with open(j3d_path) as f:
        joint_3d_data = json.load(f)

    cam_path = os.path.join(args.annot_dir, "InterHand2.6M_train_camera.json")
    print(f"  Loading {cam_path}...", flush=True)
    with open(cam_path) as f:
        camera_data = json.load(f)

    print(f"  Annotations loaded in {time.time()-t0:.1f}s", flush=True)

    # Group images into video sequences
    print("Grouping images into video sequences...", flush=True)
    videos = defaultdict(list)
    for img_info in images_list:
        cap = str(img_info['capture'])
        seq = img_info['seq_name']
        cam = img_info['camera']
        key = (cap, seq, cam)
        videos[key].append(img_info)

    long_videos = {}
    for key, frames in videos.items():
        if len(frames) >= args.min_frames:
            frames.sort(key=lambda x: x['frame_idx'])
            long_videos[key] = frames

    print(f"  Total videos: {len(videos)}")
    print(f"  Videos >= {args.min_frames} frames: {len(long_videos)}")

    if args.captures:
        cap_filter = set(args.captures.split(','))
        long_videos = {k: v for k, v in long_videos.items() if k[0] in cap_filter}

    # For each hand type, separate into different video tracks
    # Build video_tracks: dict mapping video_dir_name -> list of (img_info, hand_idx, hand_name)
    video_tracks = defaultdict(list)
    for (cap, seq, cam), frames in long_videos.items():
        for img_info in frames:
            annot = id_to_annot.get(img_info['id'])
            if annot is None:
                continue
            hand_type = annot['hand_type']
            hands = []
            if hand_type == 'right':
                hands = [(0, 'right')]
            elif hand_type == 'left':
                hands = [(1, 'left')]
            elif hand_type == 'interacting':
                hands = [(0, 'right'), (1, 'left')]

            for hand_idx, hand_name in hands:
                video_dir_name = f"Capture{cap}_{seq}_cam{cam}_{hand_name}"
                video_tracks[video_dir_name].append((img_info, cap, hand_idx, hand_name))

    # Filter tracks to min_frames again (some frames may be dropped per hand)
    video_tracks = {k: v for k, v in video_tracks.items() if len(v) >= args.min_frames}

    total_frames = sum(len(v) for v in video_tracks.values())
    print(f"  Video tracks (per-hand): {len(video_tracks)}")
    print(f"  Total frames to process: {total_frames}", flush=True)

    # Resume support
    os.makedirs(args.output_dir, exist_ok=True)
    index_path = os.path.join(args.output_dir, 'index2.jsonl')
    processed_videos = set()
    global_chunk_idx = 0
    existing_records = []

    if args.resume and os.path.exists(index_path):
        with open(index_path) as f:
            for line in f:
                rec = json.loads(line)
                existing_records.append(rec)
                processed_videos.add(rec['video_dir'])
                global_chunk_idx = max(global_chunk_idx, rec['chunk_id'] + 1)
        print(f"  Resuming from chunk {global_chunk_idx}, {len(processed_videos)} videos done")

    remaining_tracks = {k: v for k, v in video_tracks.items() if k not in processed_videos}
    print(f"  Remaining video tracks: {len(remaining_tracks)}", flush=True)

    # Process each video track sequentially, write chunks
    t_start = time.time()
    total_processed = 0
    total_failed = 0
    total_chunks = global_chunk_idx
    all_records = list(existing_records)

    index_f = open(index_path, 'a' if args.resume else 'w')

    for vid_idx, (video_dir_name, track_frames) in enumerate(sorted(remaining_tracks.items())):
        cap = track_frames[0][1]
        cam_info = camera_data[cap]
        # Extract camera from the video_dir_name: ...cam{CAMID}_{hand}
        parts = video_dir_name.rsplit('_', 1)  # split off hand_name
        cam_part = parts[0].rsplit('_', 1)[1]  # "cam400002"
        # Camera JSON keys don't have 'cam' prefix
        cam_id = cam_part.replace('cam', '')  # "400002"

        cam_R = np.array(cam_info['camrot'][cam_id], dtype=np.float64)
        cam_t_pos = np.array(cam_info['campos'][cam_id], dtype=np.float64)
        cam_t = -np.dot(cam_R, cam_t_pos.reshape(3, 1)).flatten()
        focal_arr = np.array(cam_info['focal'][cam_id], dtype=np.float64)
        princpt_arr = np.array(cam_info['princpt'][cam_id], dtype=np.float64)

        # Process all frames in this track
        chunk_frames = []
        video_frame_idx = 0

        for img_info, cap_id, hand_idx, hand_name in track_frames:
            frame_idx_str = str(img_info['frame_idx'])

            # Get 3D joints
            j3d_frame = joint_3d_data.get(cap_id, {}).get(frame_idx_str)
            if j3d_frame is None:
                total_failed += 1
                continue

            # Check valid joints for this hand
            jv = np.array(j3d_frame['joint_valid'][hand_idx*21:(hand_idx+1)*21]).flatten()
            if jv.sum() < 4:
                total_failed += 1
                continue

            # Get MANO params
            mano_frame = mano_data.get(cap_id, {}).get(frame_idx_str)
            mano_params = None
            if mano_frame and hand_name in mano_frame:
                mp = mano_frame[hand_name]
                if mp is not None and mp.get('pose') is not None:
                    mano_params = mp

            image_path = os.path.join(args.image_dir, img_info['file_name'])
            key = f"interhand30fps-train/{video_dir_name}/image{img_info['frame_idx']:06d}"

            frame_data = process_frame_direct(
                image_path, hand_idx,
                j3d_frame['world_coord'], j3d_frame['joint_valid'],
                mano_params, cam_R, cam_t, focal_arr, princpt_arr, key
            )

            if frame_data is None:
                total_failed += 1
                continue

            chunk_frames.append(frame_data)
            total_processed += 1

            # Write chunk when full
            if len(chunk_frames) == args.chunk_size:
                chunk_path = f"chunk_{total_chunks:06d}.npz"
                save_dict = {}
                for ci, fd in enumerate(chunk_frames):
                    save_dict[f"frame_{ci:04d}"] = fd

                # Stack arrays for efficient storage
                stacked = {}
                array_keys = list(chunk_frames[0].keys())
                for ak in array_keys:
                    vals = [fd[ak] for fd in chunk_frames]
                    try:
                        stacked[ak] = np.array(vals)
                    except:
                        stacked[ak] = np.array(vals, dtype=object)

                if args.float16 and 'img' in stacked:
                    stacked['img'] = stacked['img'].astype(np.float16)
                    stacked['mask'] = stacked['mask'].astype(np.float16)

                np.savez(os.path.join(args.output_dir, chunk_path), **stacked)

                record = {
                    'chunk_id': total_chunks,
                    'chunk_path': chunk_path,
                    'length': args.chunk_size,
                    'data_name': f"interhand30fps-train/{video_dir_name}",
                    'video_dir': video_dir_name,
                    'start_idx_in_video': video_frame_idx - args.chunk_size + 1,
                }
                index_f.write(json.dumps(record) + '\n')
                index_f.flush()
                total_chunks += 1
                chunk_frames = []

            video_frame_idx += 1

        # Write remaining frames as partial chunk
        if len(chunk_frames) > 0:
            chunk_path = f"chunk_{total_chunks:06d}.npz"
            stacked = {}
            array_keys = list(chunk_frames[0].keys())
            for ak in array_keys:
                vals = [fd[ak] for fd in chunk_frames]
                try:
                    stacked[ak] = np.array(vals)
                except:
                    stacked[ak] = np.array(vals, dtype=object)

            if args.float16 and 'img' in stacked:
                stacked['img'] = stacked['img'].astype(np.float16)
                stacked['mask'] = stacked['mask'].astype(np.float16)

            np.savez(os.path.join(args.output_dir, chunk_path), **stacked)

            record = {
                'chunk_id': total_chunks,
                'chunk_path': chunk_path,
                'length': len(chunk_frames),
                'data_name': f"interhand30fps-train/{video_dir_name}",
                'video_dir': video_dir_name,
                'start_idx_in_video': video_frame_idx - len(chunk_frames),
            }
            index_f.write(json.dumps(record) + '\n')
            index_f.flush()
            total_chunks += 1
            chunk_frames = []

        if (vid_idx + 1) % 10 == 0 or vid_idx == 0:
            elapsed = time.time() - t_start
            rate = total_processed / max(elapsed, 1)
            remaining = total_frames - total_processed - total_failed
            eta = remaining / max(rate, 1) / 60
            print(f"  [{vid_idx+1}/{len(remaining_tracks)}] {video_dir_name}: "
                  f"{total_processed} OK, {total_failed} fail, {total_chunks} chunks | "
                  f"{rate:.0f} frames/s, ETA {eta:.1f}min", flush=True)

    index_f.close()
    elapsed = time.time() - t_start
    print(f"\nDone! {total_processed} frames, {total_failed} failed, "
          f"{total_chunks} chunks in {elapsed/60:.1f}min")


if __name__ == "__main__":
    main()
