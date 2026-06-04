"""
Diagnose window-boundary jitter in chunked eval.

For a single video, run the windowed-eval path twice:
  - with --reset_cache_per_window  (old buggy behavior)
  - without it                     (new fix: cache carried across windows)

For each, print per-frame inter-frame keypoint deltas around the
window boundaries (frame W-1 → W, 2W-1 → 2W, …) and compare against
the median inter-frame delta of the whole video. A "spike" is a
boundary delta that is dramatically larger than the median.

Usage:
    python diagnose_boundary_jitter.py \
        --checkpoint /mnt/output/exp_h1_w128_c128_from10k/checkpoints/'epoch=*-step=30000.ckpt' \
        --dataset HO3D-VAL --window_size 128 --chunk_size 128 \
        --video_id SM1 --max_frames 1024
"""
import argparse
import glob
import os
import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from hamer.configs import dataset_eval_config
from hamer.datasets import create_dataset
from hamer.models import load_hamer
from hamer.utils import recursive_to
from eval_video import (
    build_eval_windows,
    run_chunked_inference,
    _model_max_cache_len,
)


def collect_video_preds(model, model_cfg, dataset_cfg, args, reset_per_window: bool):
    dataset = create_dataset(
        model_cfg, dataset_cfg, train=False,
        window_size=args.window_size, rescale_factor=args.rescale_factor,
    )
    eval_windows, _ = build_eval_windows(dataset.video_metadata, args.window_size)
    # filter to the requested video only
    if args.video_id is not None:
        eval_windows = [w for w in eval_windows if w[0] == args.video_id]
        if not eval_windows:
            raise SystemExit(f"No windows for video_id={args.video_id}; "
                             f"available: {list(dataset.video_metadata)[:5]}…")
    dataset.valid_sequences = [(vid, ci, fo) for vid, ci, fo, _ in eval_windows]

    loader = DataLoader(dataset, batch_size=1, shuffle=False, num_workers=0)
    max_cache_len = _model_max_cache_len(model_cfg)

    decoder_past_kv = None
    encoder_past_kv = None
    cur_video_id = None
    cur_frame_in_video = 0
    all_joints = []

    for i, batch in enumerate(tqdm(loader, desc=f"reset={reset_per_window}")):
        if args.max_frames and len(all_joints) * args.window_size >= args.max_frames:
            break
        batch = recursive_to(batch, 'cuda')
        video_id, chunk_idx, frame_offset, keep_from = eval_windows[i]
        chunks_meta = dataset.video_metadata[video_id]
        window_start = sum(c['length'] for c in chunks_meta[:chunk_idx]) + frame_offset

        new_video = (video_id != cur_video_id)
        tail_shift = (keep_from > 0)
        if new_video or tail_shift or reset_per_window:
            decoder_past_kv = None
            encoder_past_kv = None
            cur_video_id = video_id
            cur_frame_in_video = window_start

        with torch.no_grad():
            output, decoder_past_kv, encoder_past_kv, _global_beta_state = run_chunked_inference(
                model, batch, args.window_size, args.chunk_size,
                decoder_past_kv=decoder_past_kv,
                encoder_past_kv=encoder_past_kv,
                pe_start_pos=cur_frame_in_video,
                max_cache_len=max_cache_len,
            )
            cur_frame_in_video = window_start + args.window_size
            joints = output['pred_keypoints_3d'][keep_from:].cpu().numpy()  # (T, 21, 3)
            all_joints.append(joints)
    return np.concatenate(all_joints, axis=0)  # (Ttotal, 21, 3)


def report(joints: np.ndarray, window_size: int, tag: str):
    # per-frame inter-frame L2 delta on root-relative joints, in mm
    diff = joints[1:] - joints[:-1]            # (T-1, 21, 3)
    delta = np.linalg.norm(diff, axis=-1).mean(axis=-1) * 1000.0  # (T-1,) in mm
    median = float(np.median(delta))
    p95 = float(np.percentile(delta, 95))

    # Boundary indices: frame i==W-1 means delta between W-1 and W
    boundary_idx = [w - 1 for w in range(window_size, len(delta) + 1, window_size)
                    if w - 1 < len(delta)]
    boundary_vals = [float(delta[i]) for i in boundary_idx]
    non_boundary_mask = np.ones(len(delta), dtype=bool)
    non_boundary_mask[boundary_idx] = False
    nb_median = float(np.median(delta[non_boundary_mask])) if non_boundary_mask.any() else float('nan')

    print(f"\n[{tag}]  Ttotal={len(joints)}  window={window_size}")
    print(f"  per-frame Δjoint  median={median:.3f}mm  p95={p95:.3f}mm")
    print(f"  non-boundary frames    median={nb_median:.3f}mm")
    print(f"  boundary frames (n={len(boundary_vals)})  "
          f"mean={np.mean(boundary_vals):.3f}mm  max={np.max(boundary_vals):.3f}mm")
    ratio = (np.mean(boundary_vals) / nb_median) if nb_median > 0 else float('nan')
    print(f"  boundary/non-boundary ratio = {ratio:.2f}×   "
          f"(=1.0× means jitter spikes are gone)")
    return {
        'median': median, 'p95': p95,
        'nb_median': nb_median,
        'boundary_mean': float(np.mean(boundary_vals)),
        'boundary_max': float(np.max(boundary_vals)),
        'ratio': ratio,
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--checkpoint', required=True)
    p.add_argument('--dataset', default='HO3D-VAL')
    p.add_argument('--window_size', type=int, default=128)
    p.add_argument('--chunk_size', type=int, default=128)
    p.add_argument('--rescale_factor', type=float, default=2.0)
    p.add_argument('--video_id', default=None,
                   help='Restrict to one video for fast diagnosis.')
    p.add_argument('--max_frames', type=int, default=0,
                   help='Stop after this many frames (0 = whole video).')
    args = p.parse_args()

    # Resolve glob in checkpoint path
    matches = sorted(glob.glob(args.checkpoint))
    if matches:
        args.checkpoint = matches[-1]
        print(f"Using ckpt: {args.checkpoint}")

    model, model_cfg = load_hamer(args.checkpoint)
    model = model.cuda().eval()
    ds_cfg = dataset_eval_config()[args.dataset]

    print("\n--- OLD behavior (reset KV cache at every window boundary) ---")
    joints_old = collect_video_preds(model, model_cfg, ds_cfg, args, reset_per_window=True)
    stats_old = report(joints_old, args.window_size, tag='reset_per_window=True')

    print("\n--- NEW behavior (cache carried across windows within a video) ---")
    joints_new = collect_video_preds(model, model_cfg, ds_cfg, args, reset_per_window=False)
    stats_new = report(joints_new, args.window_size, tag='reset_per_window=False')

    print("\n=== Summary ===")
    print(f"OLD  boundary/non-boundary ratio = {stats_old['ratio']:.2f}×")
    print(f"NEW  boundary/non-boundary ratio = {stats_new['ratio']:.2f}×")
    if stats_new['ratio'] < stats_old['ratio']:
        print("✅ NEW path reduces boundary spike vs OLD.")
    else:
        print("⚠️  NEW path did NOT reduce boundary spike — check fix.")


if __name__ == '__main__':
    main()
