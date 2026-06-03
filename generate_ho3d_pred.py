"""
Generate per-frame predictions on HO3D evaluation split for official submission.
Output: pred.json = [joints_list, verts_list]
  - joints_list: list of (21,3) arrays, one per frame in evaluation.txt order
  - verts_list:  list of (778,3) arrays, one per frame in evaluation.txt order

Usage:
  python generate_ho3d_pred.py --checkpoint path/to/ckpt --output_dir results/ho3d_submission
"""
import os, sys, json, time, argparse
import numpy as np
import torch
from pathlib import Path
from collections import OrderedDict

from hamer.configs import dataset_eval_config
from hamer.datasets import create_dataset
from hamer.models import load_hamer
from hamer.utils import recursive_to
from eval_video import build_eval_windows, run_chunked_inference, build_streaming_chunks, run_streaming_inference, _model_max_cache_len


def imgname_to_key(imgname):
    """Convert 'AP10/rgb/0000.png' -> 'AP10/0000'"""
    parts = imgname.replace('.png', '').replace('.jpg', '').split('/')
    # format: VIDEO/rgb/FRAME -> VIDEO/FRAME
    if len(parts) == 3:
        return f'{parts[0]}/{parts[2]}'
    elif len(parts) == 2:
        return f'{parts[0]}/{parts[1]}'
    return imgname


def main(args):
    print(f'\n{"="*70}', flush=True)
    print(f'GENERATING HO3D PREDICTIONS', flush=True)
    print(f'Checkpoint: {args.checkpoint}', flush=True)
    print(f'{"="*70}', flush=True)

    # Load evaluation.txt frame ordering
    eval_txt = args.eval_txt
    with open(eval_txt) as f:
        eval_order = [l.strip() for l in f if l.strip()]
    print(f'evaluation.txt: {len(eval_order)} frames', flush=True)

    # Load model
    print('Loading model...', flush=True)
    model, model_cfg = load_hamer(args.checkpoint)
    model = model.cuda().eval()

    # Load dataset (HO3D-SEQ-VAL) — override WINDOW_SIZE to match eval
    print(f'Loading dataset {args.dataset}...', flush=True)
    model_cfg.defrost()
    model_cfg.TRAIN.WINDOW_SIZE = args.window_size
    model_cfg.freeze()
    ds_cfg_all = dataset_eval_config()
    ds_cfg = ds_cfg_all[args.dataset]

    if args.streaming:
        # Streaming mode: chunk_size windows, carry KV cache
        dataset = create_dataset(model_cfg, ds_cfg, train=False, window_size=args.chunk_size)
        print('Building streaming chunks...', flush=True)
        streaming_chunks, total_frames, video_boundaries = build_streaming_chunks(
            dataset.video_metadata, args.chunk_size
        )
        dataset.valid_sequences = [(vid, ci, fo) for vid, ci, fo in streaming_chunks]
        print(f'Streaming chunks: {len(streaming_chunks)}, total frames: {total_frames}', flush=True)
    else:
        dataset = create_dataset(model_cfg, ds_cfg, train=False, window_size=args.window_size)
        # Build non-overlapping eval windows covering all frames
        print('Building eval windows...', flush=True)
        windows, total_frames = build_eval_windows(dataset.video_metadata, args.window_size)
        dataset.valid_sequences = [(vid, ci, fo) for vid, ci, fo, _ in windows]
        keep_from_list = [kf for _, _, _, kf in windows]
        print(f'Eval windows: {len(windows)}, total frames: {total_frames}', flush=True)

    # Pre-load all imgnames from chunk npz files (they aren't returned by __getitem__)
    print('Loading frame names from chunks...', flush=True)
    all_chunk_imgnames = {}  # video_id -> list of imgnames (global frame order)
    for video_id, chunks in dataset.video_metadata.items():
        names = []
        for chunk in chunks:
            d = np.load(chunk['chunk_path'], allow_pickle=True)
            names.extend(d['imgname'].tolist())
        all_chunk_imgnames[video_id] = names
        print(f'  {video_id}: {len(names)} frames', flush=True)

    dataloader = torch.utils.data.DataLoader(
        dataset, batch_size=1, shuffle=False, num_workers=0
    )

    # Collect per-frame predictions keyed by frame name
    frame_preds = {}  # key -> (joints_21x3, verts_778x3)
    t0 = time.time()

    if args.streaming:
        boundary_set = set(video_boundaries)
        decoder_past_kv = None
        encoder_past_kv = None
        global_start_pos = 0
        global_beta_state = None

        for i, batch in enumerate(dataloader):
            if i >= len(streaming_chunks):
                break

            batch = recursive_to(batch, 'cuda')
            video_id, chunk_idx, frame_offset = streaming_chunks[i]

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
                        global_beta_state=global_beta_state,
                    )

            # Map predictions to frame names
            openpose_to_mano = [0, 5, 6, 7, 9, 10, 11, 17, 18, 19, 13, 14, 15, 1, 2, 3, 4, 8, 12, 16, 20]
            pred_j = output['pred_keypoints_3d'][:, openpose_to_mano].cpu().numpy()
            pred_v = output['pred_vertices'].cpu().numpy()

            chunks_meta = dataset.video_metadata[video_id]
            global_start = sum(c['length'] for c in chunks_meta[:chunk_idx]) + frame_offset
            vid_names = all_chunk_imgnames[video_id]

            for t in range(pred_j.shape[0]):
                gidx = global_start + t
                name = vid_names[gidx]
                key = imgname_to_key(name)
                frame_preds[key] = (pred_j[t], pred_v[t])

            if (i + 1) % 100 == 0 or i == 0:
                elapsed = time.time() - t0
                print(f'  [{i+1}/{len(streaming_chunks)}] {elapsed:.1f}s | '
                      f'{len(frame_preds)} unique frames', flush=True)
    else:
        max_cache_len = _model_max_cache_len(model_cfg)
        decoder_past_kv = None
        encoder_past_kv = None
        global_beta_state = None
        cur_video_id = None
        cur_frame_in_video = 0

        for i, batch in enumerate(dataloader):
            if i >= len(windows):
                break

            batch = recursive_to(batch, 'cuda')
            keep_from = keep_from_list[i]
            video_id, chunk_idx, frame_offset, _ = windows[i]

            chunks_meta_w = dataset.video_metadata[video_id]
            window_start = sum(c['length'] for c in chunks_meta_w[:chunk_idx]) + frame_offset

            new_video = (video_id != cur_video_id)
            tail_shift = (keep_from > 0)
            if (not args.carry_cache) or new_video or tail_shift:
                decoder_past_kv = None
                encoder_past_kv = None
                cur_video_id = video_id
                cur_frame_in_video = window_start
            if new_video or (not args.carry_cache):
                global_beta_state = None

            with torch.no_grad():
                if args.carry_cache:
                    output, decoder_past_kv, encoder_past_kv, global_beta_state = run_chunked_inference(
                        model, batch, args.window_size, args.chunk_size,
                        decoder_past_kv=decoder_past_kv,
                        encoder_past_kv=encoder_past_kv,
                        pe_start_pos=cur_frame_in_video,
                        max_cache_len=max_cache_len,
                        global_beta_state=global_beta_state,
                    )
                    cur_frame_in_video = window_start + args.window_size
                else:
                    output, _, _, _ = run_chunked_inference(
                        model, batch, args.window_size, args.chunk_size,
                        global_beta_state=global_beta_state,
                    )

            # Model outputs joints in OpenPose order; convert to MANO order for HO3D eval
            openpose_to_mano = [0, 5, 6, 7, 9, 10, 11, 17, 18, 19, 13, 14, 15, 1, 2, 3, 4, 8, 12, 16, 20]
            pred_j = output['pred_keypoints_3d'][keep_from:][:, openpose_to_mano].cpu().numpy()
            pred_v = output['pred_vertices'][keep_from:].cpu().numpy()

            # Map window frames to global frame indices to get imgnames
            chunks_meta = dataset.video_metadata[video_id]
            global_start = sum(c['length'] for c in chunks_meta[:chunk_idx]) + frame_offset
            global_start += keep_from
            vid_names = all_chunk_imgnames[video_id]

            for t in range(pred_j.shape[0]):
                gidx = global_start + t
                name = vid_names[gidx]
                key = imgname_to_key(name)
                frame_preds[key] = (pred_j[t], pred_v[t])

            if (i + 1) % 100 == 0 or i == 0:
                elapsed = time.time() - t0
                print(f'  [{i+1}/{len(windows)}] {elapsed:.1f}s | '
                      f'{len(frame_preds)} unique frames', flush=True)

    elapsed = time.time() - t0
    print(f'\nInference done: {len(frame_preds)} unique frames in {elapsed:.1f}s', flush=True)

    # Now assemble pred.json in evaluation.txt order
    joints_list = []
    verts_list = []
    missing = []
    for frame_key in eval_order:
        if frame_key in frame_preds:
            j, v = frame_preds[frame_key]
            joints_list.append(j.tolist())
            verts_list.append(v.tolist())
        else:
            missing.append(frame_key)
            # Fill with zeros if missing
            joints_list.append(np.zeros((21, 3)).tolist())
            verts_list.append(np.zeros((778, 3)).tolist())

    if missing:
        print(f'\nWARNING: {len(missing)} frames missing from predictions!', flush=True)
        print(f'  First 10 missing: {missing[:10]}', flush=True)
    else:
        print(f'\nAll {len(eval_order)} frames matched!', flush=True)

    # Save pred.json
    os.makedirs(args.output_dir, exist_ok=True)
    pred_path = os.path.join(args.output_dir, 'pred.json')
    pred_json = [joints_list, verts_list]
    print(f'Saving pred.json ({len(joints_list)} frames)...', flush=True)
    with open(pred_path, 'w') as f:
        json.dump(pred_json, f)
    print(f'Saved to {pred_path}', flush=True)

    # Save metadata
    meta = {
        'checkpoint': args.checkpoint,
        'dataset': args.dataset,
        'window_size': args.window_size,
        'chunk_size': args.chunk_size,
        'streaming': args.streaming,
        'carry_cache': args.carry_cache,
        'total_frames': len(eval_order),
        'matched_frames': len(eval_order) - len(missing),
        'missing_frames': len(missing),
        'elapsed_s': elapsed,
    }
    meta_path = os.path.join(args.output_dir, 'pred_meta.json')
    with open(meta_path, 'w') as f:
        json.dump(meta, f, indent=2)
    print(f'Metadata saved to {meta_path}', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--dataset', default='HO3D-SEQ-VAL')
    parser.add_argument('--eval_txt', default='/datadisk/t-zeyihuang/HO3D/evaluation.txt')
    parser.add_argument('--window_size', type=int, default=128)
    parser.add_argument('--chunk_size', type=int, default=16)
    parser.add_argument('--streaming', action='store_true', default=False,
                        help='Use streaming inference (carry KV cache across entire video)')
    parser.add_argument('--carry_cache', action='store_true', default=False,
                        help='Chunked-eval window-boundary fix: carry decoder/encoder KV cache '
                             'across windows within a video (and clamp PE via pe_start_pos). '
                             'No effect when --streaming is set.')
    parser.add_argument('--output_dir', default='results/ho3d_submission')
    args = parser.parse_args()
    main(args)
