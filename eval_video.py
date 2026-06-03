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


def _imgname_to_key(imgname):
    """Convert 'AP10/rgb/0000.png' or 'ho3d-train/AP10/rgb/0000' -> 'AP10/0000'"""
    parts = imgname.replace('.png', '').replace('.jpg', '').split('/')
    if len(parts) == 4:
        # 'ho3d-train/AP10/rgb/0000' -> 'AP10/0000'
        return f'{parts[1]}/{parts[3]}'
    elif len(parts) == 3:
        return f'{parts[0]}/{parts[2]}'
    elif len(parts) == 2:
        return f'{parts[0]}/{parts[1]}'
    return imgname


def _load_all_chunk_imgnames(video_metadata):
    """Load all frame names from chunk npz files for each video."""
    all_names = {}
    for video_id, chunks in video_metadata.items():
        names = []
        for chunk in chunks:
            d = np.load(chunk['chunk_path'], allow_pickle=True)
            names.extend(d['imgname'].tolist())
        all_names[video_id] = names
    return all_names


def _reorder_preds_to_eval_txt(preds_dict, frame_keys, eval_txt_path):
    """
    Reorder predictions from processing order to evaluation.txt order.

    Args:
        preds_dict: dict with 'keypoints_3d' (N,21,3), 'vertices' (N,778,3), etc.
        frame_keys: list of frame keys in evaluator/processing order.
        eval_txt_path: path to evaluation.txt with target frame ordering.

    Returns:
        reordered preds_dict with frames in evaluation.txt order.
    """
    with open(eval_txt_path) as f:
        eval_order = [l.strip() for l in f if l.strip()]

    # Build key -> index mapping from processing order
    key_to_idx = {}
    for i, key in enumerate(frame_keys):
        if key not in key_to_idx:
            key_to_idx[key] = i

    # Reorder
    reordered = {}
    for pred_name, pred_array in preds_dict.items():
        out = np.zeros_like(pred_array[:len(eval_order)])
        matched = 0
        for target_idx, eval_key in enumerate(eval_order):
            if eval_key in key_to_idx:
                src_idx = key_to_idx[eval_key]
                if target_idx < out.shape[0] and src_idx < pred_array.shape[0]:
                    out[target_idx] = pred_array[src_idx]
                    matched += 1
        reordered[pred_name] = out

    print(f'Reordered {matched}/{len(eval_order)} frames to evaluation.txt order', flush=True)
    return reordered


def _clamp_pe_pos(pos: int, max_cache_len: int, chunk_size: int) -> int:
    """
    Clamp/wrap a positional-encoding offset so it stays within the model's
    training distribution (start_pos ∈ [0, max_cache_len) during training).

    For sinusoidal PE this preserves relative offsets (PE is approximately
    shift-invariant inside attention) while avoiding extrapolation to absolute
    positions never seen at training time. For learned PE the wrap was already
    being done inside the model (% max_cache_len); doing it here too makes the
    two paths identical regardless of pe_type.

    We wrap to a fixed offset = max_cache_len - chunk_size whenever pos would
    exceed that, so cached past keys "sit at" positions [0, max_cache_len - chunk_size)
    and the current chunk's queries sit at [max_cache_len - chunk_size, max_cache_len) —
    matching the training-time picture where the cache is full and the new chunk
    is appended at the very end.
    """
    cap = max(0, max_cache_len - chunk_size)
    return pos if pos <= cap else cap


def run_chunked_inference(model, batch: Dict, window_size: int, chunk_size: int,
                          decoder_past_kv=None, encoder_past_kv=None,
                          pe_start_pos: int = 0, max_cache_len: int = 128,
                          global_beta_state=None) -> tuple:
    """
    Run chunk-by-chunk inference with KV cache, matching the TBPTT
    training loop in hamer._tbptt_forward.

    Args:
        model: HAMER model in eval mode.
        batch: dict with batch['img'] shape (1, T, C, H, W).
        window_size: total number of frames in the window.
        chunk_size: number of frames per chunk.
        decoder_past_kv / encoder_past_kv: optional KV caches carried over from
            the previous window (within the same video). Pass None for the first
            window of a video to start with a cold cache (matches training).
        pe_start_pos: absolute frame offset for positional encoding (e.g. the
            frame index within the video at which this window starts). Clamped to
            [0, max_cache_len) internally so it stays in the training range.
        max_cache_len: model's KV-cache cap. Used for PE clamping.

    Returns:
        (output, decoder_past_kv, encoder_past_kv) where output is a dict with
        predictions concatenated across all chunks of this window.
    """
    all_outputs = []

    for start_idx in range(0, window_size, chunk_size):
        actual_chunk = min(chunk_size, window_size - start_idx)
        abs_pe_pos = _clamp_pe_pos(
            pe_start_pos + start_idx, max_cache_len, actual_chunk
        )
        output_chunk, decoder_past_kv, encoder_past_kv, global_beta_state = model.forward_step_chunk(
            batch, start_pos=start_idx, chunk_size=actual_chunk,
            decoder_past_kv=decoder_past_kv, encoder_past_kv=encoder_past_kv,
            global_beta_state=global_beta_state,
            train=False, pe_start_pos=abs_pe_pos,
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

    return output, decoder_past_kv, encoder_past_kv, global_beta_state


def run_streaming_inference(model, batch: Dict, chunk_size: int,
                            decoder_past_kv=None, encoder_past_kv=None,
                            global_start_pos: int = 0,
                            max_cache_len: int = 128,
                            global_beta_state=None) -> tuple:
    """
    Streaming inference: process a batch of frames chunk-by-chunk while
    carrying KV cache from previous calls. Unlike run_chunked_inference,
    the cache persists across calls, enabling true infinite-length streaming.

    Args:
        model: HAMER model in eval mode.
        batch: dict with batch['img'] shape (1, T, C, H, W).
        chunk_size: number of frames per chunk.
        decoder_past_kv: KV cache from previous window (or None for first).
        encoder_past_kv: Encoder KV cache from previous window (or None).
        global_start_pos: absolute frame position for positional encoding.
            Clamped to [0, max_cache_len - chunk_size] internally so PE stays
            within the model's training range even on long videos.
        max_cache_len: model's KV-cache cap. Used for PE clamping.

    Returns:
        (output, decoder_past_kv, encoder_past_kv, new_global_start_pos)
    """
    T = batch['img'].shape[1]
    all_outputs = []

    for start_idx in range(0, T, chunk_size):
        actual_chunk = min(chunk_size, T - start_idx)
        # Use local start_idx for batch slicing, clamped global position for PE
        abs_pe_pos = _clamp_pe_pos(
            global_start_pos + start_idx, max_cache_len, actual_chunk
        )
        output_chunk, decoder_past_kv, encoder_past_kv, global_beta_state = model.forward_step_chunk(
            batch, start_pos=start_idx, chunk_size=actual_chunk,
            decoder_past_kv=decoder_past_kv, encoder_past_kv=encoder_past_kv,
            global_beta_state=global_beta_state,
            train=False, pe_start_pos=abs_pe_pos,
        )
        all_outputs.append(output_chunk)
        decoder_past_kv = _detach_past_kv(decoder_past_kv)
        encoder_past_kv = _detach_past_kv(encoder_past_kv)

    # Concatenate chunk outputs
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

    new_global_start_pos = global_start_pos + T
    return output, decoder_past_kv, encoder_past_kv, new_global_start_pos, global_beta_state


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


def build_streaming_chunks(video_metadata, chunk_size: int):
    """
    Build consecutive chunk-sized windows for streaming eval.
    Each video is split into non-overlapping chunks of chunk_size frames.
    The KV cache is carried across chunks within the same video.

    Tail frames (T % chunk_size) are dropped — at most chunk_size-1 frames
    per video, negligible for long sequences.

    Returns:
        chunks_list: list of (video_id, chunk_idx, frame_offset)
        total_frames: total number of frames that will be evaluated.
        video_boundaries: list of indices where a new video starts (cache reset).
    """
    chunks_list = []
    total_frames = 0
    video_boundaries = [0]

    for video_id, chunks in video_metadata.items():
        T = sum(c['length'] for c in chunks)
        if T < chunk_size:
            continue

        # Only full chunks — drop tail
        n_full_chunks = T // chunk_size
        total_frames += n_full_chunks * chunk_size

        for start in range(0, n_full_chunks * chunk_size, chunk_size):
            ci, fo = _global_to_chunk_local(chunks, start)
            chunks_list.append((video_id, ci, fo))

        video_boundaries.append(len(chunks_list))

    return chunks_list, total_frames, video_boundaries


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
    parser.add_argument('--streaming', action='store_true', default=False,
                        help='Streaming eval: carry KV cache across the entire video (true streaming)')
    parser.add_argument('--reset_cache_per_window', action='store_true', default=False,
                        help='[Debug] In windowed eval, reset the KV cache at every '
                             'window boundary (old buggy behavior — kept for comparison '
                             'with previous results). Default: cache is carried across '
                             'windows within the same video.')
    parser.add_argument('--rescale_factor', type=float, default=2,
                        help='Rescale factor for bounding box (used by dataset)')
    parser.add_argument('--save_gt', action='store_true', default=False,
                        help='Save GT keypoints_3d and vertices (reconstructed from MANO params) as JSON')
    parser.add_argument('--eval_txt', type=str, default='/datadisk/t-zeyihuang/HO3D/evaluation.txt',
                        help='Path to evaluation.txt for frame ordering (HO3D format)')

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

    if args.streaming:
        _run_eval_streaming(model, model_cfg, dataset_cfg, dataset_name, device, args,
                            metrics, preds, pck_thresholds)
    else:
        _run_eval_windowed(model, model_cfg, dataset_cfg, dataset_name, device, args,
                           metrics, preds, pck_thresholds)


def _model_max_cache_len(model_cfg) -> int:
    """Read the MANO head's MAX_CACHE_LEN from the model config (default 128)."""
    try:
        return int(model_cfg.MODEL.MANO_HEAD.get('MAX_CACHE_LEN', 128))
    except Exception:
        return 128


def _run_eval_streaming(model, model_cfg, dataset_cfg, dataset_name, device, args,
                         metrics, preds, pck_thresholds):
    """Streaming eval: carry KV cache across the entire video (true streaming)."""

    # Create dataset with chunk_size as window_size so each item is one chunk
    dataset = create_dataset(
        model_cfg, dataset_cfg, train=False,
        window_size=args.chunk_size,
        rescale_factor=args.rescale_factor,
    )

    # Build consecutive chunks for streaming
    streaming_chunks, total_frames, video_boundaries = build_streaming_chunks(
        dataset.video_metadata, args.chunk_size
    )
    dataset.valid_sequences = [(vid, ci, fo) for vid, ci, fo in streaming_chunks]

    print(f"Streaming eval: {len(streaming_chunks)} chunks, {total_frames} total frames, "
          f"{len(video_boundaries)-1} videos", flush=True)

    # Load frame names for eval_txt reordering
    all_chunk_imgnames = _load_all_chunk_imgnames(dataset.video_metadata)

    dataloader = torch.utils.data.DataLoader(
        dataset, batch_size=1, shuffle=False,  # must be sequential for streaming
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

    # Track which video boundary we're at
    boundary_set = set(video_boundaries)
    decoder_past_kv = None
    encoder_past_kv = None
    global_start_pos = 0
    global_beta_state = None
    frame_keys = []  # Track frame keys in processing order
    max_cache_len = _model_max_cache_len(model_cfg)

    try:
        for i, batch in enumerate(tqdm(dataloader)):
            batch = recursive_to(batch, device)

            # Reset KV cache at video boundaries
            if i in boundary_set:
                decoder_past_kv = None
                encoder_past_kv = None
                global_start_pos = 0
                global_beta_state = None

            with torch.no_grad():
                output, decoder_past_kv, encoder_past_kv, global_start_pos, global_beta_state = \
                    run_streaming_inference(
                        model, batch, args.chunk_size,
                        decoder_past_kv=decoder_past_kv,
                        encoder_past_kv=encoder_past_kv,
                        global_start_pos=global_start_pos,
                        max_cache_len=max_cache_len,
                        global_beta_state=global_beta_state,
                    )

            # Track frame keys for this chunk
            video_id, chunk_idx, frame_offset = streaming_chunks[i]
            chunks_meta = dataset.video_metadata[video_id]
            global_start = sum(c['length'] for c in chunks_meta[:chunk_idx]) + frame_offset
            vid_names = all_chunk_imgnames[video_id]
            for t in range(args.chunk_size):
                gidx = global_start + t
                if gidx < len(vid_names):
                    frame_keys.append(_imgname_to_key(vid_names[gidx]))

            # Flatten and evaluate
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
            error=error, iters_done=i,
            exp_name=(args.exp_name or '') + '_streaming',
        )
    if preds is not None:
        results_json = os.path.join(args.results_folder, '%s_streaming.json' % dataset_name.lower())
        preds_dict = evaluator.get_preds_dict()
        # Reorder to evaluation.txt order if available
        if args.eval_txt and os.path.exists(args.eval_txt):
            preds_dict = _reorder_preds_to_eval_txt(preds_dict, frame_keys, args.eval_txt)
        save_preds_result(results_json, preds_dict, save_gt=args.save_gt)


def _run_eval_windowed(model, model_cfg, dataset_cfg, dataset_name, device, args,
                        metrics, preds, pck_thresholds):
    """Original windowed eval: independent 128-frame windows with cache reset."""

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

    print(f"Eval windows: {len(eval_windows)}, total unique frames: {total_frames}", flush=True)

    # Load frame names for eval_txt reordering
    all_chunk_imgnames = _load_all_chunk_imgnames(dataset.video_metadata)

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

    frame_keys = []  # Track frame keys in processing order
    max_cache_len = _model_max_cache_len(model_cfg)

    # Cross-window KV cache (carried within the same video). Resets at video
    # boundaries (when video_id changes between consecutive windows) and at the
    # tail "shifted" window (keep_from > 0), where the prefix overlap means
    # treating it as a fresh start is simplest and there's no double-counting risk.
    decoder_past_kv = None
    encoder_past_kv = None
    global_beta_state = None
    cur_video_id = None
    cur_frame_in_video = 0  # absolute frame index within current video at which next window starts

    try:
        for i, batch in enumerate(tqdm(dataloader)):
            batch = recursive_to(batch, device)

            video_id, chunk_idx, frame_offset, keep_from = eval_windows[i]
            chunks_meta = dataset.video_metadata[video_id]
            window_start_in_video = sum(c['length'] for c in chunks_meta[:chunk_idx]) + frame_offset

            # Reset cache at video boundary, at the shifted tail window, or if the
            # user opted into per-window resets for backward-compat / debug.
            new_video = (video_id != cur_video_id)
            tail_shift = (keep_from > 0)
            if new_video or tail_shift or args.reset_cache_per_window:
                decoder_past_kv = None
                encoder_past_kv = None
                cur_video_id = video_id
                cur_frame_in_video = window_start_in_video
            if new_video:
                global_beta_state = None

            with torch.no_grad():
                if args.full_window:
                    output = model.forward_step(batch, train=False)
                    new_decoder_kv, new_encoder_kv = None, None
                else:
                    output, new_decoder_kv, new_encoder_kv, global_beta_state = run_chunked_inference(
                        model, batch, args.window_size, args.chunk_size,
                        decoder_past_kv=decoder_past_kv,
                        encoder_past_kv=encoder_past_kv,
                        pe_start_pos=cur_frame_in_video,
                        max_cache_len=max_cache_len,
                        global_beta_state=global_beta_state,
                    )
                decoder_past_kv = new_decoder_kv
                encoder_past_kv = new_encoder_kv
                cur_frame_in_video = window_start_in_video + args.window_size

            # For tail windows, slice off the overlapping prefix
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

            # Track frame keys for this window
            global_start = window_start_in_video
            global_start += keep_from
            vid_names = all_chunk_imgnames[video_id]
            n_frames = output['pred_keypoints_3d'].shape[0]
            for t in range(n_frames):
                gidx = global_start + t
                if gidx < len(vid_names):
                    frame_keys.append(_imgname_to_key(vid_names[gidx]))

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
        # Reorder to evaluation.txt order if available
        if args.eval_txt and os.path.exists(args.eval_txt):
            preds_dict = _reorder_preds_to_eval_txt(preds_dict, frame_keys, args.eval_txt)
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
