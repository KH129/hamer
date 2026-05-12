"""
Chunk exported pkl files into SeqDataset-compatible npz chunks.

Reads per-frame pkl files from sequence directories, processes each frame
through the cropping/normalization pipeline, groups into chunks of N frames,
and saves as chunked .npz files with an index2.jsonl.

Works for any dataset whose pkl files have the standard format:
  __key__, jpg, data.pyd, mask  (e.g. DexYCB, InterHand26M)

Usage:
    python scripts/chunk_dataset.py \
        --input_dir /mnt/t-zeyihuang/data/hamer_training_data/video_data/dexs0-train \
        --output_dir /mnt/output/dexs0-train/chunked_data \
        --chunk_size 8 \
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

# Add parent to path for hamer imports
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from hamer.datasets.utils import expand_to_aspect_ratio, get_example
from hamer.datasets.image_dataset import FLIP_KEYPOINT_PERMUTATION

# Standard ImageNet normalization
DEFAULT_MEAN = 255. * np.array([0.485, 0.456, 0.406])
DEFAULT_STD = 255. * np.array([0.229, 0.224, 0.225])
DEFAULT_IMG_SIZE = 256
DEFAULT_BBOX_SHAPE = [192, 256]


def process_single_frame(pkl_path, MEAN, STD, IMG_SIZE, BBOX_SHAPE):
    """Process a single pkl frame through the image pipeline."""
    with open(pkl_path, 'rb') as f:
        item = pickle.load(f)

    key = item['__key__']
    prefix_split = key.split('/')
    # Use all path components except the last (frame id) as data_name
    # e.g. "dexs0-train/20200709-subject-01/20200709_141754/836212060125" or
    #      "interhand26m-train/Capture0/0000_neutral_relaxed/cam400002"
    data_name = '/'.join(prefix_split[:-1])

    image = item['jpg']
    data = item['data.pyd']
    mask = item['mask']

    keypoints_2d = data['keypoints_2d']
    keypoints_3d = data['keypoints_3d']
    center = data['center']
    scale = data['scale']
    hand_pose = data['hand_pose']
    betas = data['betas']
    right = data['right']
    has_hand_pose = data['has_hand_pose']
    has_betas = data['has_betas']

    orig_keypoints_2d = keypoints_2d.copy()
    center_x = center[0]
    center_y = center[1]
    bbox_size = expand_to_aspect_ratio(scale * 200, target_aspect_ratio=BBOX_SHAPE).max()

    if bbox_size < 1:
        return None

    mano_params = {
        'global_orient': hand_pose[:3],
        'hand_pose': hand_pose[3:],
        'betas': betas
    }
    has_mano_params = {
        'global_orient': has_hand_pose,
        'hand_pose': has_hand_pose,
        'betas': has_betas
    }

    # Concatenate image + mask for RGBA processing
    img_rgba = np.concatenate([image, mask.astype(np.uint8)[:, :, None] * 255], axis=2)

    result = get_example(
        img_rgba,
        center_x, center_y,
        bbox_size, bbox_size,
        keypoints_2d, keypoints_3d,
        mano_params, has_mano_params,
        FLIP_KEYPOINT_PERMUTATION,
        IMG_SIZE, IMG_SIZE,
        MEAN, STD, False, right, None,
        is_bgr=False, return_trans=True,
        use_skimage_antialias=False,
        border_mode=cv2.BORDER_CONSTANT,
    )

    img_patch_rgba, keypoints_2d, keypoints_3d, mano_params, has_mano_params, img_size, trans = result

    img_patch = img_patch_rgba[:3, :, :]
    mask_patch = (img_patch_rgba[3, :, :] / 255.0).clip(0, 1)
    if (mask_patch < 0.5).all():
        mask_patch = np.ones_like(mask_patch)

    keypoints_2d_patch = keypoints_2d.copy()
    keypoints_2d_patch[:, :-1] = keypoints_2d_patch[:, :-1] * 2.0

    frame_data = {
        'img': img_patch,
        'mask': mask_patch,
        'right': right,
        'keypoints_2d': keypoints_2d.astype(np.float32),
        'keypoints_2d_patch': keypoints_2d_patch.astype(np.float32),
        'keypoints_3d': keypoints_3d.astype(np.float32),
        'orig_keypoints_2d': orig_keypoints_2d,
        'box_center': center.copy(),
        'box_size': bbox_size,
        'img_size': 1.0 * img_size[::-1].copy(),
        'has_mano_params': np.array([has_mano_params['global_orient'],
                                      has_mano_params['hand_pose'],
                                      has_mano_params['betas']]),
        'mano_params_is_axis_angle': np.array([True, True, False]),
        'imgname': key,
        '_scale': scale,
        '_trans': trans,
        'data_name': data_name,
        'mano_params.global_orient': mano_params['global_orient'],
        'mano_params.hand_pose': mano_params['hand_pose'],
        'mano_params.betas': mano_params['betas'],
    }
    return frame_data


def process_video_dir(args):
    """Process a single video directory and return chunk data."""
    video_dir, output_dir, chunk_size, global_chunk_start = args

    MEAN = DEFAULT_MEAN
    STD = DEFAULT_STD
    IMG_SIZE = DEFAULT_IMG_SIZE
    BBOX_SHAPE = DEFAULT_BBOX_SHAPE

    video_path = Path(video_dir)
    pkl_files = sorted([p for p in video_path.iterdir() if p.suffix == '.pkl'])

    if len(pkl_files) == 0:
        return [], 0

    chunks_written = []
    processed_frames = []

    for pkl_path in pkl_files:
        try:
            frame_data = process_single_frame(str(pkl_path), MEAN, STD, IMG_SIZE, BBOX_SHAPE)
            if frame_data is not None:
                processed_frames.append(frame_data)
        except Exception as e:
            # Skip problematic frames
            continue

    if len(processed_frames) == 0:
        return [], 0

    data_name = processed_frames[0]['data_name']
    chunk_idx = global_chunk_start
    total_frames = 0

    for chunk_start in range(0, len(processed_frames), chunk_size):
        chunk_end = min(chunk_start + chunk_size, len(processed_frames))
        chunk_frames = processed_frames[chunk_start:chunk_end]

        # Discard partial chunks (less than chunk_size frames)
        if len(chunk_frames) < chunk_size:
            break

        # Stack all fields
        chunk_data = {}
        for key in chunk_frames[0].keys():
            values = [f[key] for f in chunk_frames]
            if isinstance(values[0], np.ndarray):
                chunk_data[key] = np.stack(values, axis=0)
            else:
                chunk_data[key] = np.array(values, dtype=object)

        chunk_rel = f"chunk_{chunk_idx:06d}.npz"
        chunk_path = os.path.join(output_dir, chunk_rel)
        np.savez_compressed(chunk_path, **chunk_data)

        rec = {
            'chunk_id': chunk_idx,
            'chunk_path': chunk_rel,
            'length': len(chunk_frames),
            'data_name': data_name,
            'video_dir': video_path.name,
            'start_idx_in_video': chunk_start,
        }
        chunks_written.append(rec)
        chunk_idx += 1
        total_frames += len(chunk_frames)

    return chunks_written, total_frames


def main():
    parser = argparse.ArgumentParser(description='Chunk dataset into SeqDataset format')
    parser.add_argument('--input_dir', type=str, required=True,
                        help='Path to InterHand pkl directories')
    parser.add_argument('--output_dir', type=str, required=True,
                        help='Output directory for chunked_data')
    parser.add_argument('--chunk_size', type=int, default=8)
    parser.add_argument('--num_workers', type=int, default=16)
    parser.add_argument('--resume', action='store_true',
                        help='Resume from existing index2.jsonl')
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    input_path = Path(args.input_dir)
    video_dirs = sorted([p for p in input_path.iterdir() if p.is_dir() and p.name != 'chunked_data'])
    print(f"Found {len(video_dirs)} video directories")

    # Resume support
    existing_records = []
    processed_video_dirs = set()
    global_chunk_idx = 0
    if args.resume:
        index_path = os.path.join(args.output_dir, 'index2.jsonl')
        if os.path.exists(index_path):
            with open(index_path, 'r') as f:
                for line in f:
                    rec = json.loads(line)
                    existing_records.append(rec)
                    processed_video_dirs.add(rec['video_dir'])
                    global_chunk_idx = max(global_chunk_idx, rec['chunk_id'] + 1)
            print(f"Resuming from chunk {global_chunk_idx}, {len(processed_video_dirs)} dirs already done")

    # Filter out already-processed dirs
    video_dirs = [d for d in video_dirs if d.name not in processed_video_dirs]
    print(f"Remaining video directories to process: {len(video_dirs)}")

    # Process sequentially (to maintain chunk ordering) but with parallel frame processing
    # Actually, we'll batch video dirs and process them serially to manage chunk IDs
    total_frames = 0
    total_chunks = global_chunk_idx
    all_records = list(existing_records)
    start_time = time.time()

    # Process in batches for periodic progress
    batch_size = 100
    index_path = os.path.join(args.output_dir, 'index2.jsonl')

    for batch_start in range(0, len(video_dirs), batch_size):
        batch_end = min(batch_start + batch_size, len(video_dirs))
        batch_dirs = video_dirs[batch_start:batch_end]

        # Prepare args with sequential chunk IDs
        batch_args = []
        chunk_offset = global_chunk_idx
        for vdir in batch_dirs:
            # Estimate chunks per video (we'll fix IDs after)
            batch_args.append((str(vdir), args.output_dir, args.chunk_size, chunk_offset))
            # Conservative estimate: most dirs have 3-50 frames = 1-7 chunks
            chunk_offset += 100  # Leave room (will be renumbered)

        # Process batch with multiprocessing
        with Pool(args.num_workers) as pool:
            results = pool.map(process_video_dir, batch_args)

        # Renumber chunks sequentially and rename files
        for (chunks, nframes), vdir in zip(results, batch_dirs):
            for rec in chunks:
                old_chunk_id = rec['chunk_id']
                new_chunk_id = global_chunk_idx

                # Rename file if IDs don't match
                if old_chunk_id != new_chunk_id:
                    old_path = os.path.join(args.output_dir, f"chunk_{old_chunk_id:06d}.npz")
                    new_path = os.path.join(args.output_dir, f"chunk_{new_chunk_id:06d}.npz")
                    if os.path.exists(old_path):
                        os.rename(old_path, new_path)

                rec['chunk_id'] = new_chunk_id
                rec['chunk_path'] = f"chunk_{new_chunk_id:06d}.npz"
                all_records.append(rec)
                global_chunk_idx += 1

            total_frames += nframes

        total_chunks = global_chunk_idx
        elapsed = time.time() - start_time
        dirs_done = batch_end
        dirs_total = len(video_dirs)
        fps = total_frames / elapsed if elapsed > 0 else 0
        eta = (dirs_total - dirs_done) / (dirs_done / elapsed) if dirs_done > 0 else 0

        print(f"[{dirs_done}/{dirs_total} dirs] {total_chunks} chunks, "
              f"{total_frames} frames, {fps:.1f} f/s, "
              f"elapsed={elapsed/60:.1f}min, ETA={eta/60:.1f}min")

        # Write index periodically
        with open(index_path, 'w') as f:
            for rec in all_records:
                f.write(json.dumps(rec) + '\n')

    print(f"\nDone! Created {total_chunks} chunks ({total_frames} frames) in {args.output_dir}")
    print(f"Index file: {index_path}")


if __name__ == '__main__':
    main()
