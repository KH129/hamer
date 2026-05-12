import argparse
import os
import json
from pathlib import Path
import traceback
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
import torch
from filelock import FileLock
from hamer.configs import dataset_eval_config
from hamer.datasets import create_dataset
from hamer.utils import Evaluator, recursive_to
from tqdm import tqdm

from hamer.configs import CACHE_DIR_HAMER
from hamer.models import download_models, load_hamer, DEFAULT_CHECKPOINT
from hamer.utils.geometry import aa_to_rotmat


def _detach_past_kv(past_kv):
    """Detach KV cache tensors to free the computation graph."""
    if past_kv is None:
        return None
    detached = []
    for layer_kv in past_kv:
        if layer_kv is None:
            detached.append(None)
            continue
        k, v = layer_kv
        detached.append((k.detach(), v.detach()))
    return detached


def run_chunked_inference(model, batch: Dict, window_size: int, chunk_size: int) -> Dict:
    """
    Run chunk-by-chunk inference with KV cache, matching the TBPTT
    training loop in hamer._tbptt_forward.

    Args:
        model: HAMER model in eval mode.
        batch: dict with batch['img'] shape (1, T, C, H, W).
        window_size: total number of frames in the window.
        chunk_size: number of frames per chunk.

    Returns:
        output: dict with predictions concatenated across all chunks.
    """
    decoder_past_kv = None
    encoder_past_kv = None
    all_outputs = []

    for start_idx in range(0, window_size, chunk_size):
        actual_chunk = min(chunk_size, window_size - start_idx)
        output_chunk, decoder_past_kv, encoder_past_kv = model.forward_step_chunk(
            batch, start_pos=start_idx, chunk_size=actual_chunk,
            decoder_past_kv=decoder_past_kv, encoder_past_kv=encoder_past_kv,
            train=False,
        )
        all_outputs.append(output_chunk)
        decoder_past_kv = _detach_past_kv(decoder_past_kv)
        encoder_past_kv = _detach_past_kv(encoder_past_kv)

    # Concatenate chunk outputs along the temporal (=batch) dimension
    output = {}
    for key in all_outputs[0]:
        if key == 'pred_mano_params':
            output[key] = {}
            for k in all_outputs[0][key]:
                output[key][k] = torch.cat([o[key][k] for o in all_outputs], dim=0)
        elif isinstance(all_outputs[0][key], torch.Tensor):
            output[key] = torch.cat([o[key] for o in all_outputs], dim=0)
        else:
            output[key] = all_outputs[-1][key]

    return output


def flatten_temporal_for_evaluator(output: Dict, batch: Dict) -> tuple:
    """
    Reshape sequence output and batch so that the Evaluator sees each frame
    as an independent sample (T → B).

    The model outputs have shape (T, ...) and batch tensors from SeqDataset
    via DataLoader have shape (1, T, ...).  The Evaluator expects (B, ...).

    Also computes bbox_expand_factor from _scale and box_size so the
    Evaluator can compute 2D keypoint metrics.
    """
    T = output['pred_keypoints_3d'].shape[0]
    device = output['pred_keypoints_3d'].device

    flat_output = {
        'pred_keypoints_3d': output['pred_keypoints_3d'],    # (T, 21, 3)
        'pred_vertices': output['pred_vertices'],            # (T, 778, 3)
        'pred_keypoints_2d': output['pred_keypoints_2d'],    # (T, 21, 2)
    }
    if 'gt_vertices' in output:
        flat_output['gt_vertices'] = output['gt_vertices']   # (T, 778, 3)
    if 'gt_keypoints_3d' in output:
        flat_output['gt_keypoints_3d'] = output['gt_keypoints_3d']  # (T, 21, 3)

    flat_batch = {}

    # Squeeze the DataLoader batch dim (1) → keep temporal dim as batch dim
    # Pass through all keys that the Evaluator / EvaluatorPCK may need
    for key in ['keypoints_3d', 'keypoints_2d', 'right', 'box_size',
                'box_center', 'orig_keypoints_2d']:
        if key in batch:
            flat_batch[key] = batch[key].squeeze(0)  # (1, T, ...) → (T, ...)

    # Compute per-frame bbox_expand_factor from stored scale and box_size
    if '_scale' in batch and 'box_size' in batch:
        scale = batch['_scale'].squeeze(0)       # (T, 2)
        box_size = batch['box_size'].squeeze(0)  # (T,)
        scale_max = scale.max(dim=-1).values     # (T,)
        bbox_expand_factor = box_size / (scale_max * 200.0 + 1e-8)
        flat_batch['bbox_expand_factor'] = bbox_expand_factor
    else:
        # Fallback: constant factor
        flat_batch['bbox_expand_factor'] = torch.ones(T, device=device) * 2.0

    return flat_output, flat_batch


def _global_to_chunk_local(chunks, global_frame: int):
    """Convert a global frame offset to (chunk_idx, frame_offset_within_chunk)."""
    cumulative = 0
    for chunk_idx, chunk in enumerate(chunks):
        if global_frame < cumulative + chunk['length']:
            return chunk_idx, global_frame - cumulative
        cumulative += chunk['length']
    raise ValueError(f"global_frame {global_frame} exceeds total frames {cumulative}")


def build_eval_windows(video_metadata, window_size: int):
    """
    Build non-overlapping windows that cover ALL frames in every video.

    For a video with T frames:
      - Full windows at offsets 0, W, 2W, ...
      - If T is not a multiple of W, the last window starts at T-W
        (overlapping with the previous), and we only keep the tail frames.

    Returns:
        windows: list of (video_id, chunk_idx, frame_offset, keep_from)
            keep_from: how many frames to skip from the start of this window's
            predictions (0 for non-overlapping, >0 for the shifted tail window).
        total_frames: total number of unique frames across all videos.
    """
    windows = []
    total_frames = 0

    for video_id, chunks in video_metadata.items():
        T = sum(c['length'] for c in chunks)
        if T < window_size:
            continue  # skip short videos

        total_frames += T

        # Non-overlapping windows
        for start in range(0, T - window_size + 1, window_size):
            ci, fo = _global_to_chunk_local(chunks, start)
            windows.append((video_id, ci, fo, 0))

        # Tail: if T is not a multiple of window_size, add a shifted window
        last_full_end = (T // window_size) * window_size
        if last_full_end < T and last_full_end > 0:
            # The shifted window starts at T - window_size
            tail_start = T - window_size
            keep_from = window_size - (T - last_full_end)  # skip overlapping prefix
            ci, fo = _global_to_chunk_local(chunks, tail_start)
            windows.append((video_id, ci, fo, keep_from))
        elif last_full_end == 0 and T == window_size:
            pass  # already covered by the loop above

    return windows, total_frames


def main():
    parser = argparse.ArgumentParser(description='Evaluate trained models on video sequences')
    parser.add_argument('--checkpoint', type=str, default=DEFAULT_CHECKPOINT,
                        help='Path to pretrained model checkpoint')
    parser.add_argument('--results_folder', type=str, default='results',
                        help='Path to results folder')
    parser.add_argument('--dataset', type=str, default='HO3D-SEQ-TRAIN',
                        help='Comma-separated list of dataset names from datasets_eval.yaml')
    parser.add_argument('--num_workers', type=int, default=0,
                        help='Number of workers for data loading')
    parser.add_argument('--log_freq', type=int, default=10,
                        help='How often to log results')
    parser.add_argument('--shuffle', action='store_true', default=False,
                        help='Shuffle the dataset during evaluation')
    parser.add_argument('--exp_name', type=str, default=None,
                        help='Experiment name')
    parser.add_argument('--window_size', type=int, default=128,
                        help='Number of frames per sequence window')
    parser.add_argument('--chunk_size', type=int, default=16,
                        help='Number of frames per chunk (for KV-cache inference)')
    parser.add_argument('--full_window', action='store_true', default=False,
                        help='Use full-window inference instead of chunked')
    parser.add_argument('--rescale_factor', type=float, default=2,
                        help='Rescale factor for bounding box (used by dataset)')
    parser.add_argument('--save_gt', action='store_true', default=False,
                        help='Save GT keypoints_3d and vertices (reconstructed from MANO params) as JSON')

    args = parser.parse_args()

    # Download demo data only when using default checkpoint
    if args.checkpoint == DEFAULT_CHECKPOINT:
        download_models(CACHE_DIR_HAMER)
    model, model_cfg = load_hamer(args.checkpoint)

    # Setup model
    device = torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu')
    model = model.to(device)
    model.eval()

    # Load eval dataset config
    dataset_cfg_all = dataset_eval_config()

    print('Evaluating on datasets: {}'.format(args.dataset), flush=True)
    for dataset_name in args.dataset.split(','):
        ds_cfg = dataset_cfg_all[dataset_name]
        run_eval(model, model_cfg, ds_cfg, dataset_name, device, args)


def run_eval(model, model_cfg, dataset_cfg, dataset_name: str, device, args):
    """Run evaluation on a single dataset, covering every frame in every video."""

    # Metrics configuration — match reference eval.py per dataset
    if dataset_name in ['FREIHAND-VAL', 'HO3D-VAL', 'HO3D-SEQ-TRAIN', 'HO3D-SEQ-VAL', 'FREIHAND-TRAIN']:
        metrics = None
        preds = ['vertices', 'keypoints_3d']
        if args.save_gt:
            preds = ['vertices', 'keypoints_3d', 'gt_vertices', 'gt_keypoints_3d']
        pck_thresholds = None
    else:
        metrics = ['mode_kpl2']
        preds = None
        pck_thresholds = [0.05, 0.1, 0.15]

    # Create SeqDataset
    dataset = create_dataset(
        model_cfg, dataset_cfg, train=False,
        window_size=args.window_size,
        rescale_factor=args.rescale_factor,
    )

    # Build non-overlapping eval windows that cover all frames per video.
    # Tail frames are covered by a shifted last window; keep_from marks
    # how many prefix frames to discard to avoid double-counting.
    eval_windows, total_frames = build_eval_windows(
        dataset.video_metadata, args.window_size
    )
    dataset.valid_sequences = [(vid, ci, fo) for vid, ci, fo, _ in eval_windows]
    keep_from_list = [kf for _, _, _, kf in eval_windows]

    print(f"Eval windows: {len(eval_windows)}, total unique frames: {total_frames}", flush=True)

    # Batch size must be 1: each item is already a full window of T frames
    dataloader = torch.utils.data.DataLoader(
        dataset, batch_size=1, shuffle=args.shuffle,
        num_workers=args.num_workers,
    )

    evaluator = Evaluator(
        dataset_length=total_frames,
        dataset=dataset_name,
        keypoint_list=dataset_cfg.KEYPOINT_LIST,
        pelvis_ind=model_cfg.EXTRA.PELVIS_IND,
        metrics=metrics,
        preds=preds,
        pck_thresholds=pck_thresholds,
    )

    try:
        for i, batch in enumerate(tqdm(dataloader)):
            batch = recursive_to(batch, device)

            with torch.no_grad():
                if args.full_window:
                    output = model.forward_step(batch, train=False)
                else:
                    output = run_chunked_inference(
                        model, batch, args.window_size, args.chunk_size,
                    )

            # For tail windows, slice off the overlapping prefix
            keep_from = keep_from_list[i]
            if keep_from > 0:
                for k in list(output.keys()):
                    if k == 'pred_mano_params':
                        output[k] = {mk: mv[keep_from:] for mk, mv in output[k].items()}
                    elif isinstance(output[k], torch.Tensor):
                        output[k] = output[k][keep_from:]
                # Slice batch tensors along temporal dim (dim=1 under DataLoader batch dim)
                for k in list(batch.keys()):
                    if k == 'mano_params':
                        batch[k] = {mk: mv[:, keep_from:] for mk, mv in batch[k].items()}
                    elif isinstance(batch[k], torch.Tensor) and batch[k].dim() >= 2:
                        batch[k] = batch[k][:, keep_from:]

            # Compute GT vertices and joints from MANO params (for --save_gt)
            if args.save_gt:
                with torch.no_grad():
                    gt_mano = {k: v.squeeze(0) for k, v in batch['mano_params'].items()}
                    is_axis_angle = batch.get('mano_params_is_axis_angle', {})
                    for k in list(gt_mano.keys()):
                        if isinstance(is_axis_angle, dict) and is_axis_angle.get(k, torch.tensor(False)).all():
                            # axis-angle: (T, N*3) → rotmat (T, N, 3, 3)
                            T_frames = gt_mano[k].shape[0]
                            gt_mano[k] = aa_to_rotmat(gt_mano[k].reshape(-1, 3).float()).reshape(T_frames, -1, 3, 3)
                    gt_mano_output = model.mano(**{k: v.float() for k, v in gt_mano.items()}, pose2rot=False)
                    output['gt_vertices'] = gt_mano_output.vertices      # (T, 778, 3)
                    output['gt_keypoints_3d'] = gt_mano_output.joints[:, :21, :]  # (T, 21, 3) OpenPose order

            # Flatten (T,) → (B,) for the Evaluator
            flat_output, flat_batch = flatten_temporal_for_evaluator(output, batch)
            evaluator(flat_output, flat_batch)

            if i % args.log_freq == args.log_freq - 1:
                evaluator.log()
        evaluator.log()
        error = None
    except (Exception, KeyboardInterrupt) as e:
        traceback.print_exc()
        error = repr(e)
        i = 0

    # Persist results
    os.makedirs(args.results_folder, exist_ok=True)
    if metrics is not None:
        metrics_dict = evaluator.get_metrics_dict()
        results_csv = os.path.join(args.results_folder, 'eval_regression.csv')
        save_eval_result(
            results_csv, metrics_dict, args.checkpoint, dataset_name,
            error=error, iters_done=i, exp_name=args.exp_name,
        )
    if preds is not None:
        results_json = os.path.join(args.results_folder, '%s.json' % dataset_name.lower())
        preds_dict = evaluator.get_preds_dict()
        save_preds_result(results_json, preds_dict, save_gt=args.save_gt)


def save_eval_result(
    csv_path: str,
    metric_dict: dict,
    checkpoint_path: str,
    dataset_name: str,
    error: Optional[str] = None,
    iters_done=None,
    exp_name=None,
) -> None:
    """Save evaluation results for a single dataset to a common CSV file."""
    timestamp = pd.Timestamp.now()
    exists: bool = os.path.exists(csv_path)
    exp_name = exp_name or Path(checkpoint_path).parent.parent.name

    metric_names = list(metric_dict.keys())
    metric_values = list(metric_dict.values())
    N = len(metric_names)
    df = pd.DataFrame(
        dict(
            timestamp=[timestamp] * N,
            checkpoint_path=[checkpoint_path] * N,
            exp_name=[exp_name] * N,
            dataset=[dataset_name] * N,
            metric_name=metric_names,
            metric_value=metric_values,
            error=[error] * N,
            iters_done=[iters_done] * N,
        ),
        index=list(range(N)),
    )

    lock = FileLock(f"{csv_path}.lock", timeout=10)
    with lock:
        df.to_csv(csv_path, mode="a", header=not exists, index=False)


def save_preds_result(
    pred_out_path: str,
    preds_dict: dict,
    save_gt: bool = False,
) -> None:
    """Save predictions into a JSON file. Optionally save GT as separate files."""
    xyz_pred_list = [x.tolist() for x in preds_dict['keypoints_3d']]
    verts_pred_list = [x.tolist() for x in preds_dict['vertices']]

    # Always save predictions in standard 2-element format
    with open(pred_out_path, 'w') as fo:
        json.dump([xyz_pred_list, verts_pred_list], fo)
    print('Dumped %d joints and %d verts predictions to %s' % (
        len(xyz_pred_list), len(verts_pred_list), pred_out_path))

    # Save GT as separate files (for HO3D eval compatibility)
    if save_gt and 'gt_keypoints_3d' in preds_dict and 'gt_vertices' in preds_dict:
        gt_dir = os.path.dirname(pred_out_path)
        xyz_gt_list = [x.tolist() for x in preds_dict['gt_keypoints_3d']]
        verts_gt_list = [x.tolist() for x in preds_dict['gt_vertices']]

        gt_xyz_path = os.path.join(gt_dir, 'training_xyz.json')
        with open(gt_xyz_path, 'w') as fo:
            json.dump(xyz_gt_list, fo)
        print('Dumped %d GT joints to %s' % (len(xyz_gt_list), gt_xyz_path))

        gt_verts_path = os.path.join(gt_dir, 'training_verts.json')
        with open(gt_verts_path, 'w') as fo:
            json.dump(verts_gt_list, fo)
        print('Dumped %d GT verts to %s' % (len(verts_gt_list), gt_verts_path))


if __name__ == '__main__':
    main()
