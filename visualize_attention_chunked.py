"""
Chunked attention visualization for Video HaMeR.

Processes a 128-frame window in 8 chunks of 16 frames (matching TBPTT training),
capturing encoder and decoder attention patterns per chunk. This shows how
attention evolves as KV cache accumulates across chunks.

Reports per-chunk self-ratio (fraction of attention to current chunk's frames
vs past frames in KV cache) for both encoder and decoder.
"""

import os, sys, json, argparse
import numpy as np
import torch
import torch.nn.functional as F
from pathlib import Path
from collections import defaultdict


def run_chunked_visualization(args):
    from hamer.configs import dataset_eval_config
    from hamer.datasets import create_dataset
    from hamer.models import load_hamer
    from hamer.utils import recursive_to
    from eval_video import build_eval_windows

    print(f'\n{"="*70}')
    print(f'CHUNKED ATTENTION VISUALIZATION')
    print(f'Checkpoint: {args.checkpoint}')
    print(f'Window: {args.window_size}, Chunk: {args.chunk_size}')
    print(f'{"="*70}\n')

    model, model_cfg = load_hamer(args.checkpoint)
    model = model.cuda().eval()

    # Check if model has causal encoder
    causal_encoder = model_cfg.MODEL.get('CAUSAL_ENCODER', True)
    print(f'Causal encoder: {causal_encoder}')
    if not causal_encoder:
        print("WARNING: Model does not use causal encoder. Encoder attention will be standard (no temporal).")

    # --- Hook into encoder attention ---
    import importlib
    vit_causal_module = importlib.import_module('hamer.models.backbones.vit_causal')
    import hamer.models.components.pose_transformer as pt

    encoder_attentions = []  # list of (q_len, kv_len) per layer per SDPA call
    decoder_attentions = []

    original_sdpa = F.scaled_dot_product_attention

    def capturing_sdpa(q, k, v, attn_mask=None, dropout_p=0.0, **kwargs):
        scale = q.shape[-1] ** -0.5
        attn_weights = torch.matmul(q, k.transpose(-2, -1)) * scale
        if attn_mask is not None:
            if attn_mask.dtype == torch.bool:
                attn_weights = attn_weights.masked_fill(~attn_mask, float('-inf'))
            else:
                attn_weights = attn_weights + attn_mask
        attn_probs = torch.softmax(attn_weights, dim=-1)
        # Mean over heads: (batch, q_len, kv_len)
        encoder_attentions.append(attn_probs.mean(dim=1).detach().cpu())
        return original_sdpa(q, k, v, attn_mask=attn_mask, dropout_p=dropout_p, **kwargs)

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

    dataloader = torch.utils.data.DataLoader(dataset, batch_size=1, shuffle=False, num_workers=0)

    os.makedirs(args.output_dir, exist_ok=True)

    # Patch attention functions
    F.scaled_dot_product_attention = capturing_sdpa
    pt.CausalSelfAttentionWithCache.forward = capturing_decoder_forward

    num_windows = min(args.num_windows, len(windows))
    print(f'Processing {num_windows} windows of {args.window_size} frames '
          f'in chunks of {args.chunk_size}...\n')

    chunk_size = args.chunk_size
    num_chunks = args.window_size // chunk_size
    num_encoder_layers = len(model.backbone.blocks)  # typically 32

    # Collect per-chunk, per-layer self-ratio stats
    all_chunk_stats = []  # list of dicts per window

    for win_idx, batch in enumerate(dataloader):
        if win_idx >= num_windows:
            break

        batch = recursive_to(batch, 'cuda')
        video_id, chunk_idx_ds, frame_offset, _ = windows[win_idx]

        print(f'Window {win_idx}: {video_id} (chunk_idx={chunk_idx_ds})')

        # Run chunked inference matching TBPTT
        encoder_past_kv = None
        decoder_past_kv = None

        window_stats = {
            'video_id': video_id,
            'chunks': []
        }

        for ci in range(num_chunks):
            encoder_attentions.clear()
            decoder_attentions.clear()

            start_pos = ci * chunk_size

            with torch.no_grad():
                output, decoder_past_kv, encoder_past_kv, _ = model.forward_step_chunk(
                    batch, start_pos=start_pos, chunk_size=chunk_size,
                    decoder_past_kv=decoder_past_kv, encoder_past_kv=encoder_past_kv,
                    train=False,
                )

            # Analyze encoder attention for this chunk
            # encoder_attentions has num_encoder_layers entries
            # Each entry: (batch, q_len, kv_len) where q_len = chunk_size * patches_per_frame
            # kv_len = (ci+1) * chunk_size * patches_per_frame (accumulated)

            chunk_info = {
                'chunk_idx': ci,
                'start_frame': start_pos,
                'end_frame': start_pos + chunk_size,
                'total_visible_frames': (ci + 1) * chunk_size,
                'encoder_self_ratios': [],
                'decoder_self_ratios': [],
            }

            if encoder_attentions:
                ppf = encoder_attentions[0].shape[1] // chunk_size  # patches per frame (for query)
                for layer_idx, attn in enumerate(encoder_attentions):
                    # attn shape: (batch, q_len, kv_len)
                    # q_len = chunk_size * ppf (current chunk queries)
                    # kv_len = (ci+1) * chunk_size * ppf (all accumulated KV)
                    a = attn[0]  # (q_len, kv_len)
                    q_len, kv_len = a.shape

                    # Current chunk's KV starts at ci * chunk_size * ppf
                    curr_kv_start = ci * chunk_size * ppf
                    # Self-ratio: how much attention goes to current chunk's KV entries
                    self_attn = a[:, curr_kv_start:].sum(dim=-1).mean().item()
                    past_attn = a[:, :curr_kv_start].sum(dim=-1).mean().item() if curr_kv_start > 0 else 0.0

                    # Also compute per-frame self-ratio within current chunk
                    frame_self_ratios = []
                    for f in range(chunk_size):
                        q_start = f * ppf
                        q_end = (f + 1) * ppf
                        k_self_start = curr_kv_start + f * ppf
                        k_self_end = curr_kv_start + (f + 1) * ppf
                        # Attention from frame f's queries to frame f's keys
                        frame_self = a[q_start:q_end, k_self_start:k_self_end].sum(dim=-1).mean().item()
                        frame_self_ratios.append(frame_self)

                    chunk_info['encoder_self_ratios'].append({
                        'layer': layer_idx,
                        'chunk_self_ratio': self_attn,
                        'past_ratio': past_attn,
                        'frame_self_ratio_mean': np.mean(frame_self_ratios),
                        'frame_self_ratio_std': np.std(frame_self_ratios),
                    })

            # Analyze decoder attention
            if decoder_attentions:
                for layer_idx, attn in enumerate(decoder_attentions):
                    a = attn[0]  # (q_len=chunk_size, kv_len=(ci+1)*chunk_size)
                    q_len, kv_len = a.shape
                    curr_kv_start = ci * chunk_size
                    self_attn = a[:, curr_kv_start:].sum(dim=-1).mean().item()
                    past_attn = a[:, :curr_kv_start].sum(dim=-1).mean().item() if curr_kv_start > 0 else 0.0

                    frame_self_ratios = []
                    for f in range(chunk_size):
                        k_self = curr_kv_start + f
                        frame_self = a[f, k_self].item()
                        frame_self_ratios.append(frame_self)

                    chunk_info['decoder_self_ratios'].append({
                        'layer': layer_idx,
                        'chunk_self_ratio': self_attn,
                        'past_ratio': past_attn,
                        'frame_self_ratio_mean': np.mean(frame_self_ratios),
                        'frame_self_ratio_std': np.std(frame_self_ratios),
                    })

            window_stats['chunks'].append(chunk_info)

            # Print summary for this chunk
            if chunk_info['encoder_self_ratios']:
                first_enc = chunk_info['encoder_self_ratios'][0]
                last_enc = chunk_info['encoder_self_ratios'][-1]
                print(f'  Chunk {ci} (frames {start_pos}-{start_pos+chunk_size-1}, '
                      f'visible: {(ci+1)*chunk_size}):')
                print(f'    Encoder L0:  chunk_self={first_enc["chunk_self_ratio"]:.4f}, '
                      f'past={first_enc["past_ratio"]:.4f}, '
                      f'frame_self={first_enc["frame_self_ratio_mean"]:.4f}')
                print(f'    Encoder L{len(chunk_info["encoder_self_ratios"])-1}: '
                      f'chunk_self={last_enc["chunk_self_ratio"]:.4f}, '
                      f'past={last_enc["past_ratio"]:.4f}, '
                      f'frame_self={last_enc["frame_self_ratio_mean"]:.4f}')

            if chunk_info['decoder_self_ratios']:
                first_dec = chunk_info['decoder_self_ratios'][0]
                last_dec = chunk_info['decoder_self_ratios'][-1]
                print(f'    Decoder L0:  chunk_self={first_dec["chunk_self_ratio"]:.4f}, '
                      f'past={first_dec["past_ratio"]:.4f}, '
                      f'frame_self={first_dec["frame_self_ratio_mean"]:.4f}')
                print(f'    Decoder L{len(chunk_info["decoder_self_ratios"])-1}: '
                      f'chunk_self={last_dec["chunk_self_ratio"]:.4f}, '
                      f'past={last_dec["past_ratio"]:.4f}, '
                      f'frame_self={last_dec["frame_self_ratio_mean"]:.4f}')

        all_chunk_stats.append(window_stats)

    # Restore original functions
    F.scaled_dot_product_attention = original_sdpa
    pt.CausalSelfAttentionWithCache.forward = original_decoder_forward

    # --- Aggregate and print summary across windows ---
    print(f'\n{"="*70}')
    print(f'AGGREGATE SUMMARY (averaged over {len(all_chunk_stats)} windows)')
    print(f'{"="*70}\n')

    # Collect per-chunk encoder self-ratios (averaged over layers and windows)
    for ci in range(num_chunks):
        enc_chunk_self = []
        enc_frame_self = []
        enc_past = []
        dec_chunk_self = []
        dec_frame_self = []
        dec_past = []

        for ws in all_chunk_stats:
            chunk = ws['chunks'][ci]
            # Average over all encoder layers
            for lr in chunk['encoder_self_ratios']:
                enc_chunk_self.append(lr['chunk_self_ratio'])
                enc_frame_self.append(lr['frame_self_ratio_mean'])
                enc_past.append(lr['past_ratio'])
            for lr in chunk['decoder_self_ratios']:
                dec_chunk_self.append(lr['chunk_self_ratio'])
                dec_frame_self.append(lr['frame_self_ratio_mean'])
                dec_past.append(lr['past_ratio'])

        visible = (ci + 1) * chunk_size
        print(f'Chunk {ci} (frames {ci*chunk_size}-{(ci+1)*chunk_size-1}, '
              f'{visible} visible):')
        if enc_chunk_self:
            print(f'  Encoder: chunk_self={np.mean(enc_chunk_self):.4f} ± {np.std(enc_chunk_self):.4f}, '
                  f'frame_self={np.mean(enc_frame_self):.4f}, '
                  f'past={np.mean(enc_past):.4f}')
        if dec_chunk_self:
            print(f'  Decoder: chunk_self={np.mean(dec_chunk_self):.4f} ± {np.std(dec_chunk_self):.4f}, '
                  f'frame_self={np.mean(dec_frame_self):.4f}, '
                  f'past={np.mean(dec_past):.4f}')

        # Uniform baselines
        uniform_chunk_self = chunk_size / visible
        uniform_frame_self = 1 / visible
        print(f'  Uniform baseline: chunk_self={uniform_chunk_self:.4f}, '
              f'frame_self={uniform_frame_self:.4f}')
        print()

    # --- Per-layer analysis for first and last chunks ---
    print(f'\n{"="*70}')
    print(f'PER-LAYER ENCODER SELF-RATIO (chunk_self, averaged over windows)')
    print(f'{"="*70}\n')

    header = f'{"Layer":>6}'
    for ci in range(num_chunks):
        header += f'  {"Chunk"+str(ci):>10}'
    print(header)
    print('-' * (8 + 12 * num_chunks))

    if all_chunk_stats and all_chunk_stats[0]['chunks'][0]['encoder_self_ratios']:
        n_layers = len(all_chunk_stats[0]['chunks'][0]['encoder_self_ratios'])
        for li in range(n_layers):
            row = f'{li:>6}'
            for ci in range(num_chunks):
                vals = [ws['chunks'][ci]['encoder_self_ratios'][li]['chunk_self_ratio']
                        for ws in all_chunk_stats]
                row += f'  {np.mean(vals):>10.4f}'
            print(row)

    print(f'\n{"="*70}')
    print(f'PER-LAYER DECODER SELF-RATIO (chunk_self, averaged over windows)')
    print(f'{"="*70}\n')

    if all_chunk_stats and all_chunk_stats[0]['chunks'][0]['decoder_self_ratios']:
        n_layers = len(all_chunk_stats[0]['chunks'][0]['decoder_self_ratios'])
        header = f'{"Layer":>6}'
        for ci in range(num_chunks):
            header += f'  {"Chunk"+str(ci):>10}'
        print(header)
        print('-' * (8 + 12 * num_chunks))
        for li in range(n_layers):
            row = f'{li:>6}'
            for ci in range(num_chunks):
                vals = [ws['chunks'][ci]['decoder_self_ratios'][li]['chunk_self_ratio']
                        for ws in all_chunk_stats]
                row += f'  {np.mean(vals):>10.4f}'
            print(row)

    # Save raw data
    save_path = os.path.join(args.output_dir, 'chunked_attention_stats.json')
    # Convert numpy types for JSON serialization
    def to_serializable(obj):
        if isinstance(obj, np.floating):
            return float(obj)
        if isinstance(obj, np.integer):
            return int(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        return obj

    with open(save_path, 'w') as f:
        json.dump(all_chunk_stats, f, indent=2, default=to_serializable)
    print(f'\nRaw stats saved to {save_path}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Chunked attention visualization')
    parser.add_argument('--checkpoint', type=str, required=True)
    parser.add_argument('--dataset', default='HO3D-SEQ-VAL')
    parser.add_argument('--window_size', type=int, default=128)
    parser.add_argument('--chunk_size', type=int, default=16)
    parser.add_argument('--num_windows', type=int, default=3)
    parser.add_argument('--output_dir', default='results/chunked_attn_vis')
    args = parser.parse_args()
    run_chunked_visualization(args)
