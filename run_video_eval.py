"""
Quick video eval script — runs chunked temporal inference on SeqDataset
and computes wrist-aligned joint error vs GT.
"""
import sys, os, json, time
import numpy as np
import torch
from pathlib import Path

from hamer.configs import dataset_eval_config
from hamer.datasets import create_dataset
from hamer.models import load_hamer
from hamer.utils import recursive_to
from hamer.utils.geometry import aa_to_rotmat
from eval_video import build_eval_windows, run_chunked_inference


def eval_checkpoint(ckpt_path, dataset_name='HO3D-SEQ-TRAIN', window_size=16, chunk_size=8, max_windows=None):
    print(f'\n{"="*60}', flush=True)
    print(f'Checkpoint: {ckpt_path}', flush=True)
    print(f'{"="*60}', flush=True)

    print('Loading model...', flush=True)
    model, model_cfg = load_hamer(ckpt_path)
    model = model.cuda().eval()

    print('Loading dataset...', flush=True)
    ds_cfg_all = dataset_eval_config()
    ds_cfg = ds_cfg_all[dataset_name]
    dataset = create_dataset(model_cfg, ds_cfg, train=False, window_size=window_size)

    print('Building eval windows...', flush=True)
    windows, total_frames = build_eval_windows(dataset.video_metadata, window_size)
    dataset.valid_sequences = [(vid, ci, fo) for vid, ci, fo, _ in windows]
    keep_from_list = [kf for _, _, _, kf in windows]

    if max_windows:
        windows = windows[:max_windows]
        dataset.valid_sequences = dataset.valid_sequences[:max_windows]
        keep_from_list = keep_from_list[:max_windows]

    print(f'Eval windows: {len(windows)}, total frames: {total_frames}', flush=True)

    dataloader = torch.utils.data.DataLoader(dataset, batch_size=1, shuffle=False, num_workers=0)

    all_joint_errors = []
    all_vert_errors = []
    t0 = time.time()

    for i, batch in enumerate(dataloader):
        if max_windows and i >= max_windows:
            break

        batch = recursive_to(batch, 'cuda')
        keep_from = keep_from_list[i]

        with torch.no_grad():
            output, _, _ = run_chunked_inference(model, batch, window_size, chunk_size)

            # Compute GT from MANO params
            gt_mano = {k: v.squeeze(0) for k, v in batch['mano_params'].items()}
            is_aa = batch.get('mano_params_is_axis_angle', {})
            for k in list(gt_mano.keys()):
                if isinstance(is_aa, dict) and is_aa.get(k, torch.tensor(False)).all():
                    T_frames = gt_mano[k].shape[0]
                    gt_mano[k] = aa_to_rotmat(gt_mano[k].reshape(-1, 3).float()).reshape(T_frames, -1, 3, 3)
            gt_output = model.mano(**{k: v.float() for k, v in gt_mano.items()}, pose2rot=False)
            gt_joints = gt_output.joints[:, :21, :]  # (T, 21, 3)
            gt_verts = gt_output.vertices  # (T, 778, 3)

        # Slice off overlap prefix
        pred_joints = output['pred_keypoints_3d'][keep_from:]  # (T', 21, 3)
        pred_verts = output['pred_vertices'][keep_from:]
        gt_joints = gt_joints[keep_from:]
        gt_verts = gt_verts[keep_from:]

        # Wrist-aligned error (joint 0 = wrist)
        pred_aligned = pred_joints - pred_joints[:, 0:1, :]
        gt_aligned = gt_joints - gt_joints[:, 0:1, :]
        joint_err = (pred_aligned - gt_aligned).norm(dim=-1).mean(dim=-1)  # (T',)
        all_joint_errors.append(joint_err.cpu().numpy())

        pred_v_aligned = pred_verts - pred_joints[:, 0:1, :]
        gt_v_aligned = gt_verts - gt_joints[:, 0:1, :]
        vert_err = (pred_v_aligned - gt_v_aligned).norm(dim=-1).mean(dim=-1)
        all_vert_errors.append(vert_err.cpu().numpy())

        if (i + 1) % 200 == 0 or i == 0:
            elapsed = time.time() - t0
            rate = (i + 1) / elapsed
            running_joint = np.concatenate(all_joint_errors).mean() * 1000
            running_vert = np.concatenate(all_vert_errors).mean() * 1000
            print(f'  [{i+1}/{len(windows)}] {rate:.1f} win/s | '
                  f'joint_err={running_joint:.2f}mm  vert_err={running_vert:.2f}mm',
                  flush=True)

    all_joint_errors = np.concatenate(all_joint_errors)
    all_vert_errors = np.concatenate(all_vert_errors)
    elapsed = time.time() - t0

    results = {
        'checkpoint': ckpt_path,
        'dataset': dataset_name,
        'num_windows': len(windows),
        'num_frames': len(all_joint_errors),
        'mean_joint_error_mm': float(all_joint_errors.mean() * 1000),
        'std_joint_error_mm': float(all_joint_errors.std() * 1000),
        'mean_vert_error_mm': float(all_vert_errors.mean() * 1000),
        'std_vert_error_mm': float(all_vert_errors.std() * 1000),
        'elapsed_s': elapsed,
    }

    print(f'\nResults for {Path(ckpt_path).stem}:', flush=True)
    print(f'  Joint error: {results["mean_joint_error_mm"]:.2f} ± {results["std_joint_error_mm"]:.2f} mm', flush=True)
    print(f'  Vertex error: {results["mean_vert_error_mm"]:.2f} ± {results["std_vert_error_mm"]:.2f} mm', flush=True)
    print(f'  Frames: {results["num_frames"]}, Time: {elapsed:.1f}s', flush=True)

    return results


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--checkpoints', nargs='+', required=True)
    parser.add_argument('--dataset', default='HO3D-SEQ-TRAIN')
    parser.add_argument('--window_size', type=int, default=16)
    parser.add_argument('--chunk_size', type=int, default=8)
    parser.add_argument('--max_windows', type=int, default=None,
                        help='Limit number of windows for quick test')
    parser.add_argument('--output', default='results/video_eval_results.json')
    args = parser.parse_args()

    all_results = []
    for ckpt in args.checkpoints:
        r = eval_checkpoint(ckpt, args.dataset, args.window_size, args.chunk_size, args.max_windows)
        all_results.append(r)

    # Summary
    print(f'\n{"="*60}', flush=True)
    print('SUMMARY', flush=True)
    print(f'{"="*60}', flush=True)
    for r in all_results:
        name = Path(r['checkpoint']).stem
        print(f'  {name}: joint={r["mean_joint_error_mm"]:.2f}mm  vert={r["mean_vert_error_mm"]:.2f}mm', flush=True)

    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    with open(args.output, 'w') as f:
        json.dump(all_results, f, indent=2)
    print(f'\nResults saved to {args.output}', flush=True)
