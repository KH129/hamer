"""Visualize chunk-size sweep effect on a single HO3D-VAL sequence.

Generates two figure sets:
  A) Per-frame 3D position of a chosen joint (x/y/z subplots) overlaid for each config.
  B) Per-frame PA-MPJPE + per-frame Accel-Err curves for each config.

GT is loaded from evaluation_xyz.json; sequence groupings from evaluation.txt.
"""
import argparse
import json
import os
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt


# Procrustes (uniform scale) alignment used by HO3D PA-MPJPE protocol.
def pa_align(pred, gt):
    pred = np.asarray(pred, dtype=np.float64)
    gt = np.asarray(gt, dtype=np.float64)
    pc = pred - pred.mean(0, keepdims=True)
    gc = gt - gt.mean(0, keepdims=True)
    H = pc.T @ gc
    U, _, Vt = np.linalg.svd(H)
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    D = np.diag([1, 1, d])
    R = Vt.T @ D @ U.T
    var_p = (pc * pc).sum()
    if var_p < 1e-12:
        s = 1.0
    else:
        s = np.trace(D @ np.diag(np.linalg.svd(H, compute_uv=False))) / var_p
    t = gt.mean(0) - s * (R @ pred.mean(0))
    return s * (pred @ R.T) + t


def load_seq_groups(eval_txt):
    """Return dict: seq_name -> (start_idx, end_idx) into the flat 11524 list."""
    lines = []
    with open(eval_txt) as f:
        for l in f:
            l = l.strip()
            if l:
                lines.append(l)
    groups = {}
    last_seq = None
    start = 0
    for i, l in enumerate(lines):
        seq = l.split('/')[0]
        if seq != last_seq:
            if last_seq is not None:
                groups[last_seq] = (start, i)
            start = i
            last_seq = seq
    groups[last_seq] = (start, len(lines))
    return groups


def per_frame_pa_mpjpe(pred, gt):
    """Returns array of len T: mean PA-aligned per-joint distance for each frame (mm)."""
    T = pred.shape[0]
    out = np.zeros(T)
    for t in range(T):
        aligned = pa_align(pred[t], gt[t])
        out[t] = np.linalg.norm(aligned - gt[t], axis=-1).mean() * 1000.0
    return out


def per_frame_accel_err(pred, gt):
    """VIBE-style acceleration error: ||pred_accel - gt_accel||, per frame (mm/frame^2).
    Computed on PA-aligned (per-frame procrustes) predictions so methods in
    different coordinate frames are compared fairly."""
    aligned = np.stack([pa_align(pred[t], gt[t]) for t in range(pred.shape[0])], axis=0)
    pa = aligned[:-2] - 2 * aligned[1:-1] + aligned[2:]
    ga = gt[:-2] - 2 * gt[1:-1] + gt[2:]
    err = np.linalg.norm(pa - ga, axis=-1).mean(axis=-1) * 1000.0
    out = np.zeros(pred.shape[0])
    out[1:-1] = err
    return out


def per_frame_accel_mag(pred, gt=None):
    """||pred_accel|| per frame (mm/frame^2). If gt provided, PA-align each
    frame to GT first so methods in different coordinate frames are comparable."""
    if gt is not None:
        p = np.stack([pa_align(pred[t], gt[t]) for t in range(pred.shape[0])], axis=0)
    else:
        p = pred
    pa = p[:-2] - 2 * p[1:-1] + p[2:]
    out = np.zeros(p.shape[0])
    out[1:-1] = np.linalg.norm(pa, axis=-1).mean(axis=-1) * 1000.0
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--gt-xyz', default='/datadisk/t-zeyihuang/mercury-t-zeyihuang2/data/ho3d_gt/evaluation_xyz.json')
    ap.add_argument('--eval-txt', default='/datadisk/t-zeyihuang/mercury-t-zeyihuang2/data/ho3d_gt/evaluation.txt')
    ap.add_argument('--bench-root', default='/datadisk/t-zeyihuang/mercury-t-zeyihuang2/bench')
    ap.add_argument('--seq', default='SM1', help='Sequence name to visualize')
    ap.add_argument('--joint', type=int, default=20, help='Joint index (20 = index fingertip in MANO)')
    ap.add_argument('--start', type=int, default=0, help='Start frame within sequence')
    ap.add_argument('--end', type=int, default=None, help='End frame within sequence')
    ap.add_argument('--step', default='step30000', help='Checkpoint step folder prefix')
    ap.add_argument('--out', default='/datadisk/t-zeyihuang/hamer_clean/viz_out')
    args = ap.parse_args()

    # Configs to compare: label -> (exp_dir, step_subdir_pattern)
    configs = [
        ('c=16 W=16 (base)',  'exp_h1_4g_acc2',                  f'{args.step}_wautocauto_sfalse'),
        ('c=16 W=128 (f10k)', 'exp_h1_w128_4g_acc2_from10k',     f'{args.step}_wautocauto_sfalse'),
        ('c=64 W=128 (f10k)', 'exp_h1_w128_c64_4g_acc2_from10k', f'{args.step}_wautocauto_sfalse'),
        ('c=128 W=128 (f10k)','exp_h1_w128_c128_from10k',        f'{args.step}_w128c128_sfalse'),
        ('HaPTIC',            'haptic_pretrained',               'p1_baseline'),
    ]

    print(f'Loading GT...')
    with open(args.gt_xyz) as f:
        gt_all = np.array(json.load(f))  # (11524, 21, 3)
    groups = load_seq_groups(args.eval_txt)
    if args.seq not in groups:
        raise SystemExit(f'Unknown seq {args.seq!r}; choices: {list(groups)}')
    s, e = groups[args.seq]
    print(f'Sequence {args.seq}: frames [{s}, {e}), total {e - s}')

    end = args.end if args.end is not None else (e - s)
    sub = slice(args.start, end)
    gt_seq = gt_all[s:e][sub]  # (T_sub, 21, 3)
    T_sub = gt_seq.shape[0]
    print(f'Visualizing frames {args.start}..{end} of {args.seq} (T={T_sub})')

    results = []
    for label, exp_dir, step_dir in configs:
        p = Path(args.bench_root) / exp_dir / step_dir / 'pred.json'
        if not p.exists():
            print(f'  SKIP {label}: {p} missing')
            continue
        with open(p) as f:
            pred = json.load(f)
        pred_joints = np.array(pred[0])  # (11524, 21, 3)
        pred_seq = pred_joints[s:e][sub]
        print(f'  loaded {label}: shape {pred_seq.shape}')
        results.append((label, pred_seq))

    os.makedirs(args.out, exist_ok=True)

    # ---- Figure A: trajectory of one joint, wrist-relative ----
    # Subtract joint 0 (wrist) to cancel the camera-frame translation offset.
    def wrist_rel(arr):
        return arr - arr[:, 0:1, :]

    fig, axes = plt.subplots(3, 1, figsize=(14, 8), sharex=True)
    coord_names = ['X', 'Y', 'Z']
    j = args.joint
    t_axis = np.arange(T_sub)
    gt_wr = wrist_rel(gt_seq)
    for c, ax in enumerate(axes):
        ax.plot(t_axis, gt_wr[:, j, c] * 1000.0, 'k--', lw=1.5, label='GT', alpha=0.8)
        for label, pred_seq in results:
            pr = wrist_rel(pred_seq)
            ax.plot(t_axis, pr[:, j, c] * 1000.0, lw=1.1, label=label, alpha=0.85)
        # Mark W=128 eval-window boundaries
        for b in range(128, T_sub, 128):
            ax.axvline(b, color='gray', ls=':', lw=0.7, alpha=0.5)
        ax.set_ylabel(f'{coord_names[c]} (mm, wrist-rel)')
        ax.grid(alpha=0.3)
    axes[0].legend(loc='upper right', fontsize=9, ncol=5)
    axes[0].set_title(f'Joint {j} wrist-relative trajectory — {args.seq} [{args.start}:{end}]  (gray dotted = W=128 boundaries)')
    axes[-1].set_xlabel('Frame index')
    fig.tight_layout()
    fa = Path(args.out) / f'A_traj_{args.seq}_j{j}_{args.step}.png'
    fig.savefig(fa, dpi=130)
    print(f'wrote {fa}')

    # ---- Figure A_zoom: zoom around a W=128 boundary ----
    if T_sub > 256:
        boundary = 256
        zs, ze = boundary - 30, boundary + 30
        fig_z, axes_z = plt.subplots(3, 1, figsize=(10, 7), sharex=True)
        zoom_t = np.arange(zs, ze)
        for c, ax in enumerate(axes_z):
            ax.plot(zoom_t, gt_wr[zs:ze, j, c] * 1000.0, 'k--', lw=1.8, label='GT', alpha=0.9)
            for label, pred_seq in results:
                pr = wrist_rel(pred_seq)
                ax.plot(zoom_t, pr[zs:ze, j, c] * 1000.0, lw=1.4, label=label, alpha=0.9, marker='.', markersize=3)
            ax.axvline(boundary, color='red', ls='-', lw=1, alpha=0.5, label='W=128 boundary' if c == 0 else None)
            ax.set_ylabel(f'{coord_names[c]} (mm)')
            ax.grid(alpha=0.3)
        axes_z[0].legend(loc='best', fontsize=8, ncol=3)
        axes_z[0].set_title(f'Zoom: joint {j} around frame {boundary} (W=128 eval-window boundary) — {args.seq}')
        axes_z[-1].set_xlabel('Frame index')
        fig_z.tight_layout()
        faz = Path(args.out) / f'A_zoom_{args.seq}_j{j}_{args.step}.png'
        fig_z.savefig(faz, dpi=130)
        print(f'wrote {faz}')

    # ---- Figure A2: per-frame acceleration magnitude (smoothness viz) ----
    fig2, ax = plt.subplots(1, 1, figsize=(14, 4))
    gt_acc = per_frame_accel_mag(gt_seq, gt=gt_seq)
    ax.plot(t_axis, gt_acc, 'k--', lw=1.5, label='GT', alpha=0.8)
    for label, pred_seq in results:
        ax.plot(t_axis, per_frame_accel_mag(pred_seq, gt=gt_seq), lw=1.1, label=label, alpha=0.85)
    ax.set_xlabel('Frame index')
    ax.set_ylabel('||accel|| (mm/frame²), mean over 21 joints')
    ax.set_title(f'Per-frame acceleration magnitude — {args.seq} [{args.start}:{end}]')
    ax.legend(fontsize=9, ncol=5)
    ax.grid(alpha=0.3)
    fig2.tight_layout()
    fa2 = Path(args.out) / f'A2_accel_{args.seq}_{args.step}.png'
    fig2.savefig(fa2, dpi=130)
    print(f'wrote {fa2}')

    # ---- Figure B: per-frame PA-MPJPE + per-frame Accel-Err ----
    fig3, axes3 = plt.subplots(2, 1, figsize=(14, 7), sharex=True)
    for label, pred_seq in results:
        axes3[0].plot(t_axis, per_frame_pa_mpjpe(pred_seq, gt_seq), lw=1.1, label=label, alpha=0.85)
        axes3[1].plot(t_axis, per_frame_accel_err(pred_seq, gt_seq), lw=1.1, label=label, alpha=0.85)
    axes3[0].set_ylabel('PA-MPJPE (mm)')
    axes3[0].set_title(f'Per-frame metrics — {args.seq} [{args.start}:{end}]')
    axes3[0].legend(fontsize=9, ncol=4)
    axes3[0].grid(alpha=0.3)
    axes3[1].set_ylabel('Accel-Err (mm/frame²)')
    axes3[1].set_xlabel('Frame index')
    axes3[1].grid(alpha=0.3)
    fig3.tight_layout()
    fb = Path(args.out) / f'B_perframe_{args.seq}_{args.step}.png'
    fig3.savefig(fb, dpi=130)
    print(f'wrote {fb}')


if __name__ == '__main__':
    main()
