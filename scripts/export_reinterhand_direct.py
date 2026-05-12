"""
Export Re:InterHand raw images + annotations directly to chunked NPZ format.

Re:InterHand uses Mugsy_cameras/envmap_per_segment (5 cameras, 30fps).
Each capture has:
  - frame_list.txt: "segment_name frame_idx" per line
  - Mugsy_cameras/cam_params.json: camera params per camera name
  - Mugsy_cameras/envmap_per_segment/images/{cam_name}/{frame_idx:06d}.png
  - mano_fits/params/{frame_idx}_{hand}.json: MANO params per frame

Pipeline: raw images + annotations → crop/normalize → chunked NPZ + index2.jsonl

Usage:
    conda run -n hamer python scripts/export_reinterhand_direct.py \
        --data_dir /home/t-zeyihuang/reinterhand_images/{capture_id} \
        --mano_dir /datadisk/t-zeyihuang/reinterhand/{capture_id}/mano_fits/params \
        --output_dir /home/t-zeyihuang/reinterhand_chunked/{capture_id} \
        --min_frames 128 \
        --chunk_size 8 \
        --float16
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

# Re:InterHand MANO joint ordering (48 joints):
# 0-23: right hand (includes R_Thumb_0, R_Pinky_0, R_Forearm_Stub)
# 24-47: left hand
# We need to map to standard 21-joint format (wrist + 5 fingers × 4 joints)
# Re:InterHand joints per hand:
#   Wrist, Thumb_0, Thumb_1, Thumb_2, Thumb_3, Thumb_4,
#   Index_1, Index_2, Index_3, Index_4,
#   Middle_1, Middle_2, Middle_3, Middle_4,
#   Ring_1, Ring_2, Ring_3, Ring_4,
#   Pinky_0, Pinky_1, Pinky_2, Pinky_3, Pinky_4,
#   Forearm_Stub
# That's 24 joints per hand. We use 21 by skipping Thumb_0, Pinky_0, Forearm_Stub.
# Mapping to InterHand 21-joint order (which HaMeR expects):
#   0=Wrist, 1-4=Thumb(1-4), 5-8=Index(1-4), 9-12=Middle(1-4),
#   13-16=Ring(1-4), 17-20=Pinky(1-4)

# Indices within the 24-joint Re:InterHand per-hand layout:
# 0:Wrist, 1:Thumb_0, 2:Thumb_1, 3:Thumb_2, 4:Thumb_3, 5:Thumb_4
# 6:Index_1, 7:Index_2, 8:Index_3, 9:Index_4
# 10:Middle_1, 11:Middle_2, 12:Middle_3, 13:Middle_4
# 14:Ring_1, 15:Ring_2, 16:Ring_3, 17:Ring_4
# 18:Pinky_0, 19:Pinky_1, 20:Pinky_2, 21:Pinky_3, 22:Pinky_4
# 23:Forearm_Stub
# -> Pick 21 in HaMeR order: Wrist, Thumb1-4, Index1-4, Mid1-4, Ring1-4, Pinky1-4
REINTERHAND_TO_HAMER_21 = [0, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 19, 20, 21, 22]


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


def process_frame_direct(image_path, mano_params, cam_R, cam_t, focal, princpt, is_right, key):
    """Process a single frame from raw data directly to chunked format.
    
    For Re:InterHand, MANO trans is in meters in world/capture space.
    Camera params (R, t) are in mm. We convert MANO trans to mm,
    then apply world-to-camera transform for projection.
    """
    if not os.path.exists(image_path):
        return None

    img = cv2.imread(image_path)
    if img is None:
        return None
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    hand_pose = np.array(mano_params['pose'], dtype=np.float32)
    betas = np.array(mano_params['shape'], dtype=np.float32)
    trans = np.array(mano_params['trans'], dtype=np.float64)

    # MANO trans is in meters (world space), camera params are in mm
    trans_mm = trans * 1000.0
    
    # World-to-camera transform: wrist_cam = R @ wrist_world + t
    wrist_cam = (cam_R @ trans_mm.reshape(3, 1)).flatten() + cam_t
    
    # Project to 2D
    wrist_cam_2d = wrist_cam.reshape(1, 3)
    wrist_2d = cam2pixel(wrist_cam_2d, focal, princpt)
    
    z_depth = wrist_cam[2]
    if z_depth < 100:  # too close or behind camera (mm)
        return None
    
    # Approximate hand size: ~200mm physical, projected to image
    hand_size_mm = 200.0
    hand_size_px = hand_size_mm * focal[0] / z_depth
    
    center = wrist_2d[0, :2].copy()
    scale = np.array([hand_size_px / 200., hand_size_px / 200.], dtype=np.float32)
    
    # Dummy keypoints (we rely on MANO params for supervision)
    keypoints_2d = np.zeros((21, 3), dtype=np.float32)
    keypoints_2d[:, 2] = 0.0  # All invalid
    
    keypoints_3d = np.zeros((21, 4), dtype=np.float32)
    keypoints_3d[:, 3] = 0.0  # All invalid

    has_hand_pose = np.float32(1.0)
    has_betas = np.float32(1.0)

    is_right_val = np.float32(1.0 if is_right else 0.0)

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
        DEFAULT_MEAN, DEFAULT_STD, False, is_right_val, None,
        is_bgr=False, return_trans=True,
        use_skimage_antialias=False,
        border_mode=cv2.BORDER_CONSTANT,
    )

    img_patch_rgba, kp2d, kp3d, mano_out, has_mano_out, img_size, trans_mat = result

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
        'right': is_right_val,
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
        '_trans': trans_mat,
        'data_name': data_name,
        'mano_params.global_orient': mano_out['global_orient'],
        'mano_params.hand_pose': mano_out['hand_pose'],
        'mano_params.betas': mano_out['betas'],
    }
    return frame_data


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", type=str, required=True,
                        help="Path to extracted capture dir with Mugsy_cameras/ subdir")
    parser.add_argument("--mano_dir", type=str, required=True,
                        help="Path to mano_fits/params/ for this capture")
    parser.add_argument("--output_dir", type=str, required=True)
    parser.add_argument("--capture_name", type=str, default=None,
                        help="Short name for this capture (for keys). Auto-detected if not set.")
    parser.add_argument("--min_frames", type=int, default=128)
    parser.add_argument("--chunk_size", type=int, default=8)
    parser.add_argument("--float16", action='store_true',
                        help="Store images as float16 to save disk space")
    parser.add_argument("--resume", action='store_true')
    args = parser.parse_args()

    # Auto-detect capture name from data_dir
    capture_name = args.capture_name or os.path.basename(args.data_dir.rstrip('/'))

    print(f"Processing Re:InterHand capture: {capture_name}", flush=True)
    t0 = time.time()

    # Load frame list
    frame_list_path = os.path.join(args.data_dir, 'frame_list.txt')
    if not os.path.exists(frame_list_path):
        # Try parent (mano_fits might be separate from images)
        frame_list_path = os.path.join(os.path.dirname(args.mano_dir.rstrip('/')), '..', 'frame_list.txt')
    
    print(f"  Loading frame list from {frame_list_path}...", flush=True)
    segments = defaultdict(list)
    with open(frame_list_path) as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) == 2:
                seg_name, frame_idx = parts[0], int(parts[1])
                segments[seg_name].append(frame_idx)
    
    # Sort frames within each segment
    for seg_name in segments:
        segments[seg_name].sort()
    
    total_frames = sum(len(v) for v in segments.values())
    print(f"  {len(segments)} segments, {total_frames} total frames", flush=True)

    # Load camera params
    cam_params_path = os.path.join(args.data_dir, 'Mugsy_cameras', 'cam_params.json')
    print(f"  Loading camera params from {cam_params_path}...", flush=True)
    with open(cam_params_path) as f:
        cam_params = json.load(f)
    
    # Find which cameras have images
    img_base = os.path.join(args.data_dir, 'Mugsy_cameras', 'envmap_per_segment', 'images')
    available_cams = []
    for cam_name in cam_params.keys():
        cam_dir = os.path.join(img_base, cam_name)
        if os.path.isdir(cam_dir):
            available_cams.append(cam_name)
    
    print(f"  {len(cam_params)} cameras in params, {len(available_cams)} have images", flush=True)
    if not available_cams:
        print("ERROR: No cameras with images found!")
        return

    # Check available MANO params
    mano_files = set(os.listdir(args.mano_dir))
    print(f"  {len(mano_files)} MANO param files available", flush=True)

    # Build video tracks: capture × segment × camera × hand
    # Each track is a temporally coherent sequence
    video_tracks = defaultdict(list)
    
    for seg_name, frame_indices in segments.items():
        for frame_idx in frame_indices:
            for hand in ['right', 'left']:
                mano_file = f"{frame_idx}_{hand}.json"
                if mano_file not in mano_files:
                    continue
                for cam_name in available_cams:
                    img_path = os.path.join(img_base, cam_name, f"{frame_idx:06d}.png")
                    track_name = f"{seg_name}_cam{cam_name}_{hand}"
                    video_tracks[track_name].append({
                        'frame_idx': frame_idx,
                        'img_path': img_path,
                        'mano_file': mano_file,
                        'cam_name': cam_name,
                        'hand': hand,
                        'seg_name': seg_name,
                    })

    # Filter to min_frames
    video_tracks = {k: sorted(v, key=lambda x: x['frame_idx']) 
                    for k, v in video_tracks.items() if len(v) >= args.min_frames}

    total_track_frames = sum(len(v) for v in video_tracks.values())
    print(f"  Video tracks (>= {args.min_frames} frames): {len(video_tracks)}")
    print(f"  Total frames to process: {total_track_frames}", flush=True)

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

    # Process each track
    t_start = time.time()
    total_processed = 0
    total_failed = 0
    total_chunks = global_chunk_idx

    index_f = open(index_path, 'a' if args.resume else 'w')
    
    # Cache for MANO params (avoid re-reading same file for multiple cameras)
    mano_cache = {}

    for vid_idx, (track_name, track_frames) in enumerate(sorted(remaining_tracks.items())):
        cam_name = track_frames[0]['cam_name']
        hand = track_frames[0]['hand']
        is_right = (hand == 'right')

        # Camera params
        cam_p = cam_params[cam_name]
        cam_R = np.array(cam_p['R'], dtype=np.float64)
        cam_t = np.array(cam_p['t'], dtype=np.float64).flatten()
        focal = np.array(cam_p['focal'], dtype=np.float64).flatten()
        princpt = np.array(cam_p['princpt'], dtype=np.float64).flatten()

        chunk_frames = []
        video_frame_idx = 0

        for frame_info in track_frames:
            frame_idx = frame_info['frame_idx']
            mano_file = frame_info['mano_file']
            
            # Load MANO params (with cache)
            if mano_file not in mano_cache:
                mano_path = os.path.join(args.mano_dir, mano_file)
                try:
                    with open(mano_path) as f:
                        mano_cache[mano_file] = json.load(f)
                except:
                    total_failed += 1
                    continue
            mano_params = mano_cache[mano_file]

            key = f"reinterhand-train/{track_name}/image{frame_idx:06d}"

            frame_data = process_frame_direct(
                frame_info['img_path'],
                mano_params, cam_R, cam_t, focal, princpt,
                is_right, key
            )

            if frame_data is None:
                total_failed += 1
                continue

            chunk_frames.append(frame_data)
            total_processed += 1

            # Write chunk when full
            if len(chunk_frames) == args.chunk_size:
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

                full_path = os.path.join(args.output_dir, chunk_path)
                np.savez(full_path, **stacked)

                # Debug: verify file was actually written
                if total_chunks == 0:
                    print(f"  DEBUG: First chunk written to {full_path}, exists={os.path.exists(full_path)}, "
                          f"size={os.path.getsize(full_path) if os.path.exists(full_path) else 'N/A'}", flush=True)
                    print(f"  DEBUG: output_dir contents: {len(os.listdir(args.output_dir))} files", flush=True)

                record = {
                    'chunk_id': total_chunks,
                    'chunk_path': chunk_path,
                    'length': args.chunk_size,
                    'data_name': f"reinterhand-train/{track_name}",
                    'video_dir': track_name,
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
                'data_name': f"reinterhand-train/{track_name}",
                'video_dir': track_name,
                'start_idx_in_video': video_frame_idx - len(chunk_frames),
            }
            index_f.write(json.dumps(record) + '\n')
            index_f.flush()
            total_chunks += 1
            chunk_frames = []

        # Clear MANO cache periodically to avoid memory issues
        if vid_idx % 50 == 49:
            mano_cache.clear()

        # Progress
        if (vid_idx + 1) % 10 == 0 or vid_idx == 0:
            elapsed = time.time() - t_start
            fps = total_processed / max(elapsed, 1)
            remaining_frames = total_track_frames - total_processed - total_failed
            eta = remaining_frames / max(fps, 1) / 60
            print(f"  [{vid_idx+1}/{len(remaining_tracks)}] {track_name}: "
                  f"{total_processed} OK, {total_failed} fail, {total_chunks} chunks | "
                  f"{fps:.0f} frames/s, ETA {eta:.1f}min", flush=True)

    index_f.close()

    elapsed = time.time() - t_start
    
    # Final verification: check files actually exist on disk
    actual_files = len([f for f in os.listdir(args.output_dir) if f.endswith('.npz')])
    print(f"\nDone! {total_processed} frames, {total_failed} failed, "
          f"{total_chunks} chunks in {elapsed/60:.1f}min", flush=True)
    print(f"  Verification: {actual_files} npz files on disk in {args.output_dir}", flush=True)


if __name__ == '__main__':
    main()
