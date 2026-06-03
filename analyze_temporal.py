"""
Temporal attention analysis tool for Video HaMeR.

Three analysis modes:
1. --ablation: Run with temporal attention disabled (current-frame-only mask)
   to test whether temporal attention helps or hurts.
2. --per_sequence: Break down predictions by HO3D sequence to see where
   temporal attention helps vs hurts.
3. --visualize_attention: Capture and save attention patterns from the
   causal encoder and decoder for visualization.

Usage:
  # Ablation: current-frame-only eval
  python analyze_temporal.py --checkpoint <ckpt> --ablation --output_dir results/ablation_noattn

  # Per-sequence breakdown (compares two pred.json files)
  python analyze_temporal.py --per_sequence --pred_temporal results/X/pred.json --pred_perframe results/Y/pred.json

  # Attention visualization
  python analyze_temporal.py --checkpoint <ckpt> --visualize_attention --output_dir results/attn_vis --num_windows 5
"""

import os, sys, json, time, argparse
import numpy as np
import torch
import torch.nn.functional as F
from pathlib import Path
from collections import OrderedDict, defaultdict

# ─────────────────────────────────────────────────────────────────────
#  Mode 1: Ablation — disable temporal attention at eval time
# ─────────────────────────────────────────────────────────────────────

def patch_model_no_temporal(model):
    """Monkey-patch the model to disable all temporal attention.

    Encoder: replace _build_block_causal_mask to produce identity mask
             (each frame attends only to itself).
    Decoder: disable KV cache so each frame is decoded independently.
    """
    import importlib
    vit_causal_module = importlib.import_module('hamer.models.backbones.vit_causal')

    original_build_mask = vit_causal_module._build_block_causal_mask

    def _build_identity_mask(q_len, kv_len, patches_per_frame, device):
        """Each frame only attends to patches from the SAME frame."""
        q_start = kv_len - q_len
        q_pos = torch.arange(q_start, kv_len, device=device)
        k_pos = torch.arange(kv_len, device=device)
        q_frames = q_pos // patches_per_frame
        k_frames = k_pos // patches_per_frame
        return q_frames[:, None] == k_frames[None, :]  # identity instead of causal

    vit_causal_module._build_block_causal_mask = _build_identity_mask

    # Patch decoder: disable KV cache by wrapping forward_step_chunk
    original_forward_step_chunk = model.forward_step_chunk.__func__

    def forward_step_chunk_no_cache(self, batch, start_pos, chunk_size,
                                     decoder_past_kv=None, encoder_past_kv=None,
                                     train=False):
        # Always pass None for past KV — no temporal memory in decoder
        return original_forward_step_chunk(
            self, batch, start_pos, chunk_size,
            decoder_past_kv=None, encoder_past_kv=None,
            train=train,
        )

    import types
    model.forward_step_chunk = types.MethodType(forward_step_chunk_no_cache, model)

    return model, original_build_mask


def run_ablation(args):
    """Run eval with temporal attention disabled and generate pred.json."""
    from hamer.configs import dataset_eval_config
    from hamer.datasets import create_dataset
    from hamer.models import load_hamer
    from hamer.utils import recursive_to
    from eval_video import build_eval_windows, run_chunked_inference
    from generate_ho3d_pred import imgname_to_key

    print(f'\n{"="*70}')
    print(f'ABLATION: Temporal attention DISABLED (current-frame-only)')
    print(f'Checkpoint: {args.checkpoint}')
    print(f'{"="*70}\n')

    # Load eval order
    with open(args.eval_txt) as f:
        eval_order = [l.strip() for l in f if l.strip()]

    # Load model and patch it
    model, model_cfg = load_hamer(args.checkpoint)
    model = model.cuda().eval()
    model, _ = patch_model_no_temporal(model)
    print('Model patched: temporal attention disabled\n')

    # Load dataset
    model_cfg.defrost()
    model_cfg.TRAIN.WINDOW_SIZE = args.window_size
    model_cfg.freeze()
    ds_cfg_all = dataset_eval_config()
    ds_cfg = ds_cfg_all[args.dataset]
    dataset = create_dataset(model_cfg, ds_cfg, train=False, window_size=args.window_size)

    # Build eval windows
    windows, total_frames = build_eval_windows(dataset.video_metadata, args.window_size)
    dataset.valid_sequences = [(vid, ci, fo) for vid, ci, fo, _ in windows]
    keep_from_list = [kf for _, _, _, kf in windows]

    # Load frame names
    all_chunk_imgnames = {}
    for video_id, chunks in dataset.video_metadata.items():
        names = []
        for chunk in chunks:
            d = np.load(chunk['chunk_path'], allow_pickle=True)
            names.extend(d['imgname'].tolist())
        all_chunk_imgnames[video_id] = names

    dataloader = torch.utils.data.DataLoader(dataset, batch_size=1, shuffle=False, num_workers=0)

    frame_preds = {}
    t0 = time.time()

    for i, batch in enumerate(dataloader):
        if i >= len(windows):
            break
        batch = recursive_to(batch, 'cuda')
        keep_from = keep_from_list[i]
        video_id, chunk_idx, frame_offset, _ = windows[i]

        with torch.no_grad():
            output, _, _ = run_chunked_inference(model, batch, args.window_size, args.chunk_size)

        openpose_to_mano = [0, 5, 6, 7, 9, 10, 11, 17, 18, 19, 13, 14, 15, 1, 2, 3, 4, 8, 12, 16, 20]
        pred_j = output['pred_keypoints_3d'][keep_from:][:, openpose_to_mano].cpu().numpy()
        pred_v = output['pred_vertices'][keep_from:].cpu().numpy()

        chunks_meta = dataset.video_metadata[video_id]
        global_start = sum(c['length'] for c in chunks_meta[:chunk_idx]) + frame_offset + keep_from
        vid_names = all_chunk_imgnames[video_id]

        for t in range(pred_j.shape[0]):
            gidx = global_start + t
            name = vid_names[gidx]
            key = imgname_to_key(name)
            frame_preds[key] = (pred_j[t], pred_v[t])

        if (i + 1) % 100 == 0 or i == 0:
            elapsed = time.time() - t0
            print(f'  [{i+1}/{len(windows)}] {elapsed:.1f}s | {len(frame_preds)} unique frames', flush=True)

    elapsed = time.time() - t0
    print(f'\nInference done: {len(frame_preds)} unique frames in {elapsed:.1f}s')

    # Assemble pred.json
    joints_list, verts_list, missing = [], [], []
    for frame_key in eval_order:
        if frame_key in frame_preds:
            j, v = frame_preds[frame_key]
            joints_list.append(j.tolist())
            verts_list.append(v.tolist())
        else:
            missing.append(frame_key)
            joints_list.append(np.zeros((21, 3)).tolist())
            verts_list.append(np.zeros((778, 3)).tolist())

    if missing:
        print(f'WARNING: {len(missing)} frames missing!')
    else:
        print(f'All {len(eval_order)} frames matched!')

    os.makedirs(args.output_dir, exist_ok=True)
    pred_path = os.path.join(args.output_dir, 'pred.json')
    with open(pred_path, 'w') as f:
        json.dump([joints_list, verts_list], f)
    print(f'Saved to {pred_path}')

    meta = {
        'checkpoint': args.checkpoint, 'mode': 'ablation_no_temporal',
        'total_frames': len(eval_order), 'matched_frames': len(eval_order) - len(missing),
        'elapsed_s': elapsed,
    }
    with open(os.path.join(args.output_dir, 'pred_meta.json'), 'w') as f:
        json.dump(meta, f, indent=2)


# ─────────────────────────────────────────────────────────────────────
#  Mode 2: Per-sequence breakdown
# ─────────────────────────────────────────────────────────────────────

def run_per_sequence(args):
    """Compare two pred.json files per HO3D sequence."""
    print(f'\n{"="*70}')
    print(f'PER-SEQUENCE COMPARISON')
    print(f'{"="*70}\n')

    # Load eval order to get sequence info
    with open(args.eval_txt) as f:
        eval_order = [l.strip() for l in f if l.strip()]

    # Load ground truth
    gt_dir = args.gt_dir
    print(f'Loading GT from {gt_dir}...')

    # Load both predictions
    print(f'Loading temporal pred: {args.pred_temporal}')
    with open(args.pred_temporal) as f:
        pred_t = json.load(f)
    joints_t = np.array(pred_t[0])  # (N, 21, 3)

    print(f'Loading per-frame pred: {args.pred_perframe}')
    with open(args.pred_perframe) as f:
        pred_pf = json.load(f)
    joints_pf = np.array(pred_pf[0])  # (N, 21, 3)

    # Group frames by sequence
    seq_frames = defaultdict(list)
    for i, frame_key in enumerate(eval_order):
        seq_name = frame_key.split('/')[0]
        seq_frames[seq_name].append(i)

    # Load GT and compute per-sequence metrics
    print(f'\nPer-sequence results:')
    print(f'{"Sequence":<12} {"Frames":>6} {"Temporal_AUC":>13} {"PerFrame_AUC":>13} {"Delta":>8} {"Better":>8}')
    print('-' * 70)

    all_results = {}
    for seq_name in sorted(seq_frames.keys()):
        indices = seq_frames[seq_name]
        n = len(indices)

        # Load GT for this sequence
        gt_joints_list = []
        for idx in indices:
            frame_key = eval_order[idx]
            seq, frame_id = frame_key.split('/')
            gt_path = os.path.join(gt_dir, seq, 'meta', f'{frame_id}.pkl')
            if os.path.exists(gt_path):
                import pickle
                with open(gt_path, 'rb') as f:
                    gt_data = pickle.load(f)
                gt_joints_list.append(gt_data.get('handJoints3D', np.zeros((21, 3))))
            else:
                gt_joints_list.append(None)

        # Compute AUC for both
        def compute_auc(pred_joints, gt_list, indices):
            """Compute Procrustes-aligned AUC over frames with GT."""
            from hamer.utils.geometry import compute_procrustes_auc
            errors = []
            for j, idx in enumerate(indices):
                if gt_list[j] is None:
                    continue
                pred = pred_joints[idx]
                gt = gt_list[j]
                # Procrustes alignment
                err = procrustes_error(pred, gt)
                errors.append(err)
            if not errors:
                return None
            errors = np.array(errors)
            return auc_from_errors(errors)

        # Simple per-frame L2 error (without Procrustes for speed)
        def mean_joint_error(pred_joints, gt_list, indices):
            errors = []
            for j, idx in enumerate(indices):
                if gt_list[j] is None:
                    continue
                pred = pred_joints[idx]
                gt = gt_list[j]
                err = np.sqrt(((pred - gt) ** 2).sum(axis=-1)).mean()  # mean over 21 joints
                errors.append(err)
            if not errors:
                return None
            return np.mean(errors)

        err_t = mean_joint_error(joints_t, gt_joints_list, indices)
        err_pf = mean_joint_error(joints_pf, gt_joints_list, indices)

        if err_t is not None and err_pf is not None:
            delta = err_pf - err_t  # positive = temporal is better
            better = "temporal" if delta > 0 else "perframe"
            print(f'{seq_name:<12} {n:>6} {err_t:>13.4f} {err_pf:>13.4f} {delta:>+8.4f} {better:>8}')
            all_results[seq_name] = {
                'frames': n, 'err_temporal': float(err_t), 'err_perframe': float(err_pf),
                'delta': float(delta), 'better': better
            }
        else:
            print(f'{seq_name:<12} {n:>6} {"no GT":>13} {"no GT":>13}')

    # Also compute temporal consistency (jitter)
    print(f'\n{"="*70}')
    print(f'TEMPORAL CONSISTENCY (lower = smoother)')
    print(f'{"Sequence":<12} {"Frames":>6} {"Temporal_jitter":>15} {"PerFrame_jitter":>15} {"Smoother":>10}')
    print('-' * 70)

    for seq_name in sorted(seq_frames.keys()):
        indices = seq_frames[seq_name]
        if len(indices) < 2:
            continue
        sorted_idx = sorted(indices)
        jt = joints_t[sorted_idx]
        jpf = joints_pf[sorted_idx]

        # Jitter = mean frame-to-frame joint displacement
        jitter_t = np.sqrt(((jt[1:] - jt[:-1]) ** 2).sum(axis=-1)).mean()
        jitter_pf = np.sqrt(((jpf[1:] - jpf[:-1]) ** 2).sum(axis=-1)).mean()
        smoother = "temporal" if jitter_t < jitter_pf else "perframe"

        print(f'{seq_name:<12} {len(indices):>6} {jitter_t:>15.5f} {jitter_pf:>15.5f} {smoother:>10}')

        if seq_name in all_results:
            all_results[seq_name]['jitter_temporal'] = float(jitter_t)
            all_results[seq_name]['jitter_perframe'] = float(jitter_pf)
            all_results[seq_name]['smoother'] = smoother

    # Save results
    if args.output_dir:
        os.makedirs(args.output_dir, exist_ok=True)
        out_path = os.path.join(args.output_dir, 'per_sequence_comparison.json')
        with open(out_path, 'w') as f:
            json.dump(all_results, f, indent=2)
        print(f'\nResults saved to {out_path}')


# ─────────────────────────────────────────────────────────────────────
#  Mode 3: Attention visualization
# ─────────────────────────────────────────────────────────────────────

def run_visualize_attention(args):
    """Capture and save attention weight patterns."""
    from hamer.configs import dataset_eval_config
    from hamer.datasets import create_dataset
    from hamer.models import load_hamer
    from hamer.utils import recursive_to
    from eval_video import build_eval_windows

    print(f'\n{"="*70}')
    print(f'ATTENTION VISUALIZATION')
    print(f'Checkpoint: {args.checkpoint}')
    print(f'{"="*70}\n')

    model, model_cfg = load_hamer(args.checkpoint)
    model = model.cuda().eval()

    # Hook into encoder attention layers to capture patterns
    attention_maps = {}

    def make_encoder_hook(layer_idx):
        def hook_fn(module, input, output):
            # output is (x, new_kv) tuple
            # We need to recompute attention weights since SDPA doesn't expose them
            # Instead, register a pre-hook on the attention call
            pass
        return hook_fn

    # We need a different approach: replace scaled_dot_product_attention
    # with a version that saves attention weights
    import importlib
    vit_causal_module = importlib.import_module('hamer.models.backbones.vit_causal')

    captured_attentions = []

    original_sdpa = F.scaled_dot_product_attention

    def capturing_sdpa(q, k, v, attn_mask=None, dropout_p=0.0, **kwargs):
        """Wrapper that captures attention weights before using SDPA."""
        # Compute attention weights manually
        scale = q.shape[-1] ** -0.5
        attn_weights = torch.matmul(q, k.transpose(-2, -1)) * scale
        if attn_mask is not None:
            if attn_mask.dtype == torch.bool:
                attn_weights = attn_weights.masked_fill(~attn_mask, float('-inf'))
            else:
                attn_weights = attn_weights + attn_mask
        attn_probs = torch.softmax(attn_weights, dim=-1)

        # Save mean attention across heads: (q_len, kv_len)
        captured_attentions.append(attn_probs.mean(dim=1).detach().cpu())

        # Use original SDPA for the actual computation (more efficient)
        return original_sdpa(q, k, v, attn_mask=attn_mask, dropout_p=dropout_p, **kwargs)

    # Also capture decoder attention
    import hamer.models.components.pose_transformer as pt
    decoder_attentions = []

    original_decoder_forward = pt.CausalSelfAttentionWithCache.forward

    def capturing_decoder_forward(self, x, past_kv=None, use_cache=True,
                                   max_cache_len=128, kv_drop_rate=0.0):
        from einops import rearrange
        B, T, D = x.shape
        q = rearrange(self.to_q(x), "b t (h d) -> b h t d", h=self.heads)
        k = rearrange(self.to_k(x), "b t (h d) -> b h t d", h=self.heads)
        v = rearrange(self.to_v(x), "b t (h d) -> b h t d", h=self.heads)

        if past_kv is not None:
            past_k, past_v = past_kv
            k_all = torch.cat([past_k, k], dim=2)
            v_all = torch.cat([past_v, v], dim=2)
        else:
            k_all, v_all = k, v

        S_total = k_all.shape[2]
        S_past = S_total - T
        idx_q = torch.arange(T, device=x.device)
        idx_k = torch.arange(S_total, device=x.device)
        allowed = idx_k.unsqueeze(0) <= (S_past + idx_q).unsqueeze(1)

        dots = torch.matmul(q, k_all.transpose(-1, -2)) * self.scale
        dots = dots.masked_fill(~allowed.unsqueeze(0).unsqueeze(0), float("-inf"))
        attn = self.attend(dots)

        # Capture decoder attention pattern
        decoder_attentions.append(attn.mean(dim=1).detach().cpu())

        out = torch.matmul(attn, v_all)
        out = rearrange(out, "b h t d -> b t (h d)")
        out = self.to_out(out)

        new_past = None
        if use_cache:
            if S_total > max_cache_len:
                k_keep = k_all[:, :, -max_cache_len:, :].contiguous()
                v_keep = v_all[:, :, -max_cache_len:, :].contiguous()
            else:
                k_keep, v_keep = k_all, v_all
            new_past = (k_keep, v_keep)

        return out, new_past

    # Load dataset
    model_cfg.defrost()
    model_cfg.TRAIN.WINDOW_SIZE = args.window_size
    model_cfg.freeze()
    ds_cfg_all = dataset_eval_config()
    ds_cfg = ds_cfg_all[args.dataset]
    dataset = create_dataset(model_cfg, ds_cfg, train=False, window_size=args.window_size)

    windows, total_frames = build_eval_windows(dataset.video_metadata, args.window_size)
    dataset.valid_sequences = [(vid, ci, fo) for vid, ci, fo, _ in windows]
    keep_from_list = [kf for _, _, _, kf in windows]

    # Load frame names
    all_chunk_imgnames = {}
    for video_id, chunks in dataset.video_metadata.items():
        names = []
        for chunk in chunks:
            d = np.load(chunk['chunk_path'], allow_pickle=True)
            names.extend(d['imgname'].tolist())
        all_chunk_imgnames[video_id] = names

    dataloader = torch.utils.data.DataLoader(dataset, batch_size=1, shuffle=False, num_workers=0)

    os.makedirs(args.output_dir, exist_ok=True)

    # Patch attention functions
    F.scaled_dot_product_attention = capturing_sdpa
    pt.CausalSelfAttentionWithCache.forward = capturing_decoder_forward

    num_windows = min(args.num_windows, len(windows))
    print(f'Processing {num_windows} windows...\n')

    for i, batch in enumerate(dataloader):
        if i >= num_windows:
            break

        captured_attentions.clear()
        decoder_attentions.clear()

        batch = recursive_to(batch, 'cuda')
        video_id, chunk_idx, frame_offset, _ = windows[i]

        with torch.no_grad():
            # Run full window (not chunked) to see complete attention pattern
            output = model.forward_step(batch, train=False)

        # Save encoder attention maps
        enc_data = {
            'video_id': video_id,
            'chunk_idx': chunk_idx,
            'frame_offset': frame_offset,
            'window_size': args.window_size,
            'encoder_attentions': [a.numpy() for a in captured_attentions],
            'decoder_attentions': [a.numpy() for a in decoder_attentions],
        }

        save_path = os.path.join(args.output_dir, f'attention_window_{i:03d}.npz')
        np.savez_compressed(save_path, **{
            'video_id': video_id,
            'num_encoder_layers': len(captured_attentions),
            'num_decoder_layers': len(decoder_attentions),
            **{f'enc_attn_{j}': a.numpy() for j, a in enumerate(captured_attentions)},
            **{f'dec_attn_{j}': a.numpy() for j, a in enumerate(decoder_attentions)},
        })

        print(f'  Window {i}: {video_id} | '
              f'{len(captured_attentions)} enc layers, {len(decoder_attentions)} dec layers | '
              f'saved to {save_path}')

        # Print summary of temporal attention pattern for last encoder layer
        if captured_attentions:
            last_enc = captured_attentions[-1][0]  # (q_len, kv_len)
            T = args.window_size
            ppf = last_enc.shape[0] // T  # patches per frame
            # Aggregate to frame-level attention
            frame_attn = torch.zeros(T, T)
            for qt in range(T):
                for kt in range(T):
                    frame_attn[qt, kt] = last_enc[
                        qt*ppf:(qt+1)*ppf, kt*ppf:(kt+1)*ppf
                    ].mean()

            print(f'    Frame-level attention (last encoder layer):')
            print(f'    Self-attention (diagonal): {frame_attn.diag().mean():.4f}')
            past_attn = []
            for t in range(1, T):
                past_attn.append(frame_attn[t, :t].mean().item())
            if past_attn:
                print(f'    Attention to past frames: {np.mean(past_attn):.4f}')

    # Restore original functions
    F.scaled_dot_product_attention = original_sdpa
    pt.CausalSelfAttentionWithCache.forward = original_decoder_forward

    print(f'\nAttention data saved to {args.output_dir}/')


# ─────────────────────────────────────────────────────────────────────
#  Main
# ─────────────────────────────────────────────────────────────────────

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Temporal attention analysis')

    # Common args
    parser.add_argument('--checkpoint', type=str, help='Model checkpoint path')
    parser.add_argument('--dataset', default='HO3D-SEQ-VAL')
    parser.add_argument('--eval_txt', default='/datadisk/t-zeyihuang/HO3D/evaluation.txt')
    parser.add_argument('--gt_dir', default='/datadisk/t-zeyihuang/HO3D/evaluation',
                        help='HO3D GT directory for per-sequence comparison')
    parser.add_argument('--window_size', type=int, default=16)
    parser.add_argument('--chunk_size', type=int, default=8)
    parser.add_argument('--output_dir', default='results/temporal_analysis')

    # Mode selection
    parser.add_argument('--ablation', action='store_true',
                        help='Run with temporal attention disabled')
    parser.add_argument('--per_sequence', action='store_true',
                        help='Per-sequence comparison of two pred.json files')
    parser.add_argument('--visualize_attention', action='store_true',
                        help='Capture and save attention patterns')

    # Per-sequence specific
    parser.add_argument('--pred_temporal', type=str,
                        help='Path to temporal model pred.json')
    parser.add_argument('--pred_perframe', type=str,
                        help='Path to per-frame model pred.json')

    # Visualization specific
    parser.add_argument('--num_windows', type=int, default=5,
                        help='Number of windows to visualize')

    args = parser.parse_args()

    if args.ablation:
        run_ablation(args)
    elif args.per_sequence:
        if not args.pred_temporal or not args.pred_perframe:
            parser.error('--per_sequence requires --pred_temporal and --pred_perframe')
        run_per_sequence(args)
    elif args.visualize_attention:
        if not args.checkpoint:
            parser.error('--visualize_attention requires --checkpoint')
        run_visualize_attention(args)
    else:
        parser.error('Must specify one of: --ablation, --per_sequence, --visualize_attention')
