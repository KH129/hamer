"""
Export InterHand2.6M 30fps raw images + annotations to HaMeR-compatible pkl format.

Reads:
  - Raw JPEG images (from extracted tar)
  - InterHand2.6M_train_data.json (bboxes, hand_type)
  - InterHand2.6M_train_joint_3d.json (3D world coords)
  - InterHand2.6M_train_MANO_NeuralAnnot.json (MANO params)
  - InterHand2.6M_train_camera.json (camera intrinsics/extrinsics)

Outputs:
  Per-frame pkl files in video directory structure, matching the format
  expected by chunk_dataset.py:
    {__key__, jpg, data.pyd, mask}

Only processes sequences with >= min_frames frames (for temporal training).

Usage:
    python scripts/export_interhand30fps.py \
        --image_dir /home/t-zeyihuang/interhand30fps_images/train \
        --annot_dir /datadisk/t-zeyihuang/interhand_30fps_annotations/annotations/train \
        --output_dir /datadisk/t-zeyihuang/interhand30fps_export \
        --min_frames 128 \
        --num_workers 16
"""
import argparse
import json
import os
import pickle
import sys
import time
from collections import defaultdict
from multiprocessing import Pool, cpu_count
from pathlib import Path

import cv2
import numpy as np


def world2cam(world_coord, R, t):
    """Convert world coordinates to camera coordinates."""
    cam_coord = np.dot(R, world_coord.T).T + t.reshape(1, 3)
    return cam_coord


def cam2pixel(cam_coord, f, c):
    """Project camera coordinates to pixel coordinates."""
    x = cam_coord[:, 0] / (cam_coord[:, 2] + 1e-8) * f[0] + c[0]
    y = cam_coord[:, 1] / (cam_coord[:, 2] + 1e-8) * f[1] + c[1]
    z = cam_coord[:, 2]
    return np.stack([x, y, z], axis=1)


def get_bbox(joint_img, joint_valid, expansion_factor=1.5):
    """Get bounding box from visible 2D joints."""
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


def process_frame(args):
    """Process a single frame and save as pkl."""
    (image_path, capture_id, frame_idx, camera_id, hand_type, hand_idx,
     world_coord, joint_valid, mano_params,
     cam_R, cam_t, focal, princpt, output_path, pkl_key) = args
    
    # Skip if already exists
    if os.path.exists(output_path):
        return True
    
    # Load image
    if not os.path.exists(image_path):
        return False
    
    img = cv2.imread(image_path)
    if img is None:
        return False
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    
    # Select joints for this hand (0:21 = right, 21:42 = left)
    joints_3d_world = np.array(world_coord[hand_idx*21:(hand_idx+1)*21], dtype=np.float32)
    jv = np.array(joint_valid[hand_idx*21:(hand_idx+1)*21], dtype=np.float32).flatten()
    
    # Transform to camera coords
    joints_3d_cam = world2cam(joints_3d_world, cam_R, cam_t)
    # mm to m for consistency with HaMeR
    joints_3d_cam_m = joints_3d_cam / 1000.0
    
    # Project to 2D
    joints_2d = cam2pixel(joints_3d_cam, focal, princpt)
    
    # Get bbox from 2D joints
    bbox_result = get_bbox(joints_2d[:, :2], jv)
    if bbox_result is None:
        return False
    center, scale = bbox_result
    
    # Construct keypoints_2d: (21, 3) with confidence
    keypoints_2d = np.zeros((21, 3), dtype=np.float32)
    keypoints_2d[:, :2] = joints_2d[:, :2]
    keypoints_2d[:, 2] = jv
    
    # Construct keypoints_3d: (21, 4) - relative to root, in meters
    # Root joint is index 0 (wrist)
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
    
    # Determine right/left
    is_right = 1.0 if hand_idx == 0 else 0.0
    
    # Build data.pyd (same format as existing HaMeR tars)
    data_pyd = {
        'keypoints_2d': keypoints_2d,
        'keypoints_3d': keypoints_3d,
        'center': center,
        'scale': scale,
        'right': np.float32(is_right),
        'hand_pose': hand_pose,
        'betas': betas,
        'has_hand_pose': np.float32(has_hand_pose),
        'has_betas': np.float32(has_betas),
        'personid': 0,
        'extra_info': {},
    }
    
    # Build mask (all ones since no segmentation available)
    mask = np.ones((img.shape[0], img.shape[1]), dtype=bool)
    
    # Save pkl
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    item = {
        '__key__': pkl_key,
        'jpg': img,
        'data.pyd': data_pyd,
        'mask': mask,
    }
    
    with open(output_path, 'wb') as f:
        pickle.dump(item, f)
    
    return True


def main():
    parser = argparse.ArgumentParser(description="Export InterHand 30fps to HaMeR pkl format")
    parser.add_argument("--image_dir", type=str, required=True,
                        help="Root directory of extracted InterHand images (containing Capture0/, Capture1/, etc.)")
    parser.add_argument("--annot_dir", type=str, required=True,
                        help="Directory with annotation JSONs")
    parser.add_argument("--output_dir", type=str, required=True,
                        help="Output directory for pkl files")
    parser.add_argument("--min_frames", type=int, default=128,
                        help="Minimum frames per video sequence to process")
    parser.add_argument("--num_workers", type=int, default=8)
    parser.add_argument("--captures", type=str, default=None,
                        help="Comma-separated capture IDs to process (default: all)")
    args = parser.parse_args()
    
    print("Loading annotations...", flush=True)
    t0 = time.time()
    
    # Load data.json for image metadata
    data_json_path = os.path.join(args.annot_dir, "InterHand2.6M_train_data.json")
    print(f"  Loading {data_json_path}...", flush=True)
    with open(data_json_path) as f:
        data_json = json.load(f)
    images_list = data_json['images']
    annotations_list = data_json['annotations']
    print(f"  {len(images_list)} images, {len(annotations_list)} annotations")
    
    # Build image_id -> image info mapping
    id_to_img = {img['id']: img for img in images_list}
    # Build annotation by image_id
    id_to_annot = {ann['image_id']: ann for ann in annotations_list}
    
    # Load MANO params
    mano_path = os.path.join(args.annot_dir, "InterHand2.6M_train_MANO_NeuralAnnot.json")
    print(f"  Loading {mano_path}...", flush=True)
    with open(mano_path) as f:
        mano_data = json.load(f)
    
    # Load 3D joints
    j3d_path = os.path.join(args.annot_dir, "InterHand2.6M_train_joint_3d.json")
    print(f"  Loading {j3d_path}...", flush=True)
    with open(j3d_path) as f:
        joint_3d_data = json.load(f)
    
    # Load camera params
    cam_path = os.path.join(args.annot_dir, "InterHand2.6M_train_camera.json")
    print(f"  Loading {cam_path}...", flush=True)
    with open(cam_path) as f:
        camera_data = json.load(f)
    
    print(f"  Annotations loaded in {time.time()-t0:.1f}s", flush=True)
    
    # Group images by (capture, seq_name, camera) to find long sequences
    print("Grouping images into video sequences...", flush=True)
    videos = defaultdict(list)
    for img_info in images_list:
        cap = str(img_info['capture'])
        seq = img_info['seq_name']
        cam = img_info['camera']
        key = (cap, seq, cam)
        videos[key].append(img_info)
    
    # Filter to long sequences
    long_videos = {}
    for key, frames in videos.items():
        if len(frames) >= args.min_frames:
            # Sort by frame_idx for temporal ordering
            frames.sort(key=lambda x: x['frame_idx'])
            long_videos[key] = frames
    
    print(f"  Total videos: {len(videos)}")
    print(f"  Videos >= {args.min_frames} frames: {len(long_videos)}")
    total_frames = sum(len(v) for v in long_videos.values())
    print(f"  Total frames to process: {total_frames}")
    
    # Filter by capture if specified
    if args.captures:
        cap_filter = set(args.captures.split(','))
        long_videos = {k: v for k, v in long_videos.items() if k[0] in cap_filter}
        total_frames = sum(len(v) for v in long_videos.values())
        print(f"  After capture filter: {len(long_videos)} videos, {total_frames} frames")
    
    # Process frames
    print(f"\nProcessing {total_frames} frames with {args.num_workers} workers...", flush=True)
    
    tasks = []
    for (cap, seq, cam), frames in long_videos.items():
        # Get camera parameters
        cam_info = camera_data[cap]
        cam_R = np.array(cam_info['camrot'][cam], dtype=np.float64)
        cam_t = np.array(cam_info['campos'][cam], dtype=np.float64)
        # Convert campos (world position) to translation vector
        # t = -R @ campos
        cam_t = -np.dot(cam_R, cam_t.reshape(3, 1)).flatten()
        focal = np.array(cam_info['focal'][cam], dtype=np.float64)
        princpt = np.array(cam_info['princpt'][cam], dtype=np.float64)
        
        for img_info in frames:
            frame_idx = str(img_info['frame_idx'])
            image_path = os.path.join(args.image_dir, img_info['file_name'])
            
            # Get annotation
            annot = id_to_annot.get(img_info['id'])
            if annot is None:
                continue
            
            hand_type = annot['hand_type']
            
            # Get 3D joints
            j3d_frame = joint_3d_data.get(cap, {}).get(frame_idx)
            if j3d_frame is None:
                continue
            world_coord = j3d_frame['world_coord']
            joint_valid = j3d_frame['joint_valid']
            
            # Determine which hand(s) to export
            hands_to_process = []
            if hand_type == 'right':
                hands_to_process = [(0, 'right')]
            elif hand_type == 'left':
                hands_to_process = [(1, 'left')]
            elif hand_type == 'interacting':
                # Export both hands separately
                hands_to_process = [(0, 'right'), (1, 'left')]
            
            for hand_idx, hand_name in hands_to_process:
                # Check if this hand has valid joints
                hv = np.array(joint_valid[hand_idx*21:(hand_idx+1)*21]).flatten()
                if hv.sum() < 4:
                    continue
                
                # Get MANO params for this hand
                mano_frame = mano_data.get(cap, {}).get(frame_idx)
                mano_params = None
                if mano_frame and hand_name in mano_frame:
                    mp = mano_frame[hand_name]
                    if mp is not None and mp.get('pose') is not None:
                        mano_params = mp
                
                # Output path - flat directory structure for chunk_dataset.py
                # Each (capture, seq, camera, hand) combo = one video directory
                video_dir_name = f"Capture{cap}_{seq}_cam{cam}_{hand_name}"
                out_dir = os.path.join(args.output_dir, video_dir_name)
                out_file = os.path.join(out_dir, f"image{img_info['frame_idx']:06d}.pkl")
                
                # Build key for the pkl
                # data_name (all but last component) identifies the video sequence
                key = f"interhand30fps-train/{video_dir_name}/image{img_info['frame_idx']:06d}"
                
                tasks.append((
                    image_path, cap, frame_idx, cam, hand_type, hand_idx,
                    world_coord, joint_valid, mano_params,
                    cam_R, cam_t, focal, princpt, out_file, key
                ))
    
    print(f"  Tasks prepared: {len(tasks)}", flush=True)
    
    # Process with multiprocessing
    completed = 0
    failed = 0
    t_start = time.time()
    
    if args.num_workers > 1:
        with Pool(args.num_workers) as pool:
            for i, result in enumerate(pool.imap_unordered(process_frame, tasks, chunksize=100)):
                if result:
                    completed += 1
                else:
                    failed += 1
                if (i + 1) % 10000 == 0:
                    elapsed = time.time() - t_start
                    rate = (i + 1) / elapsed
                    eta = (len(tasks) - i - 1) / rate / 60
                    print(f"  Progress: {i+1}/{len(tasks)} ({rate:.0f} frames/s, "
                          f"ETA {eta:.1f}min) | OK={completed}, fail={failed}", flush=True)
    else:
        for i, task in enumerate(tasks):
            result = process_frame(task)
            if result:
                completed += 1
            else:
                failed += 1
            if (i + 1) % 1000 == 0:
                elapsed = time.time() - t_start
                rate = (i + 1) / elapsed
                print(f"  Progress: {i+1}/{len(tasks)} ({rate:.0f} frames/s) | "
                      f"OK={completed}, fail={failed}", flush=True)
    
    elapsed = time.time() - t_start
    print(f"\nDone! Processed {completed} frames, {failed} failed, in {elapsed/60:.1f} min")


if __name__ == "__main__":
    main()
