"""
Compute temporal smoothness metrics for hand pose predictions on HO3D-eval.

Metrics:
- Jitter (||pred_accel||): mean per-joint acceleration MAGNITUDE
  Equivalent to ||p[t+1] - 2*p[t] + p[t-1]||
  Computed per-sequence (no cross-sequence finite differences).
  Lower = smoother predictions in absolute terms.

- Accel-Err (real MPJAE, VIBE-style): mean per-joint acceleration ERROR vs GT
  ||pred_accel - gt_accel||
  Standard temporal-pose metric (Kocabas et al., VIBE, CVPR'20).
  Lower = predicted motion better matches GT motion's acceleration.

- MPJVE: mean per-joint velocity error vs GT
  ||pred_vel - gt_vel||
  Lower = predicted motion better matches GT motion's velocity.

- vel_std: std of per-joint velocity magnitudes (legacy)

Usage:
  python compute_jitter.py pred.json
  python compute_jitter.py pred.json --gt-xyz evaluation_xyz.json --eval-txt evaluation.txt
"""

import argparse
import json
import sys
import numpy as np
from pathlib import Path
from collections import OrderedDict


def load_predictions(path):
    """Load pred.json -> (N_frames, 21, 3) joints array."""
    with open(path) as f:
        data = json.load(f)
    joints = np.array(data[0])  # (N, 21, 3)
    return joints


def load_gt_grouped(gt_xyz_path, eval_txt_path):
    """
    Load HO3D GT joints and group frame indices by sequence prefix.
    Returns (gt_joints (N,21,3), {seq_name: [indices]}).
    Sequences are SM1, MPM10..14, SB11, SB13, AP10..14.
    Within each sequence, indices are in temporal order, so consecutive
    indices in the list correspond to consecutive video frames.
    """
    with open(gt_xyz_path) as f:
        gt = json.load(f)
    gt = np.array(gt)  # (N, 21, 3)
    with open(eval_txt_path) as f:
        names = [line.strip() for line in f if line.strip()]
    if len(names) != gt.shape[0]:
        raise ValueError(
            f"evaluation.txt has {len(names)} lines but GT has {gt.shape[0]} frames"
        )
    seq_groups = OrderedDict()
    for i, nm in enumerate(names):
        seq = nm.split("/")[0]
        seq_groups.setdefault(seq, []).append(i)
    return gt, seq_groups


def _per_sequence_finite_diff(joints, seq_groups, order):
    """
    Yield (seq_name, finite_diff_tensor) for each sequence with enough frames.
    order=1 -> velocity (n-1, J, 3); order=2 -> acceleration (n-2, J, 3).
    """
    for seq, idxs in seq_groups.items():
        if len(idxs) < order + 1:
            continue
        p = joints[np.asarray(idxs)]  # (n, J, 3) in temporal order
        if order == 1:
            yield seq, p[1:] - p[:-1]
        elif order == 2:
            yield seq, p[2:] - 2 * p[1:-1] + p[:-2]


def jitter_per_seq(joints, seq_groups):
    """Per-sequence ||pred_accel|| (no GT). Mean over all joints/frames/sequences."""
    mags = []
    for _, accel in _per_sequence_finite_diff(joints, seq_groups, order=2):
        mags.append(np.linalg.norm(accel, axis=-1).flatten())
    if not mags:
        return float("nan")
    return float(np.concatenate(mags).mean())


def accel_err(pred, gt, seq_groups):
    """VIBE-style Accel-Err = mean ||pred_accel - gt_accel|| within each sequence."""
    errs = []
    for seq, idxs in seq_groups.items():
        if len(idxs) < 3:
            continue
        ix = np.asarray(idxs)
        p, g = pred[ix], gt[ix]
        pa = p[2:] - 2 * p[1:-1] + p[:-2]
        ga = g[2:] - 2 * g[1:-1] + g[:-2]
        errs.append(np.linalg.norm(pa - ga, axis=-1).flatten())
    if not errs:
        return float("nan")
    return float(np.concatenate(errs).mean())


def mpjve(pred, gt, seq_groups):
    """Mean per-joint velocity error = ||pred_vel - gt_vel|| within sequences."""
    errs = []
    for seq, idxs in seq_groups.items():
        if len(idxs) < 2:
            continue
        ix = np.asarray(idxs)
        p, g = pred[ix], gt[ix]
        pv = p[1:] - p[:-1]
        gv = g[1:] - g[:-1]
        errs.append(np.linalg.norm(pv - gv, axis=-1).flatten())
    if not errs:
        return float("nan")
    return float(np.concatenate(errs).mean())


def velocity_std_per_seq(joints, seq_groups):
    """Per-sequence std of velocity magnitudes, then mean across joints+sequences."""
    per_seq_means = []
    for _, vel in _per_sequence_finite_diff(joints, seq_groups, order=1):
        mag = np.linalg.norm(vel, axis=-1)  # (n-1, J)
        per_seq_means.append(mag.std(axis=0).mean())  # mean over joints
    if not per_seq_means:
        return float("nan")
    return float(np.mean(per_seq_means))


def compute_metrics(pred, seq_groups=None, gt=None):
    """All metrics. If gt and seq_groups given, includes Accel-Err and MPJVE."""
    out = {"n_frames": int(pred.shape[0])}
    if seq_groups is None:
        # Legacy single-stream finite difference (assumes one contiguous sequence)
        accel = pred[2:] - 2 * pred[1:-1] + pred[:-2]
        vel = pred[1:] - pred[:-1]
        out["jitter"] = float(np.linalg.norm(accel, axis=-1).mean())
        out["vel_std"] = float(np.linalg.norm(vel, axis=-1).std(axis=0).mean())
    else:
        out["jitter"] = jitter_per_seq(pred, seq_groups)
        out["vel_std"] = velocity_std_per_seq(pred, seq_groups)
        if gt is not None:
            out["accel_err"] = accel_err(pred, gt, seq_groups)
            out["mpjve"] = mpjve(pred, gt, seq_groups)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("pred", nargs="+", help="pred.json file(s)")
    ap.add_argument("--gt-xyz", default=None,
                    help="evaluation_xyz.json (enables Accel-Err / MPJVE)")
    ap.add_argument("--eval-txt", default=None,
                    help="evaluation.txt (frame name order, for sequence grouping)")
    args = ap.parse_args()

    seq_groups, gt = None, None
    if args.gt_xyz and args.eval_txt:
        gt, seq_groups = load_gt_grouped(args.gt_xyz, args.eval_txt)

    results = {}
    for p in args.pred:
        name = Path(p).parent.name
        joints = load_predictions(p)
        if seq_groups is not None and joints.shape[0] != gt.shape[0]:
            print(f"[warn] {name}: pred has {joints.shape[0]} frames, "
                  f"GT has {gt.shape[0]} — falling back to no-GT mode for this file",
                  file=sys.stderr)
            m = compute_metrics(joints, seq_groups=None, gt=None)
        else:
            m = compute_metrics(joints, seq_groups=seq_groups, gt=gt)
        results[name] = m
        print(f"\n{'='*60}")
        print(f"  {name}")
        print(f"{'='*60}")
        print(f"  Frames:        {m['n_frames']}")
        print(f"  Jitter:        {m['jitter']:.6f}   (||pred_accel||, m/frame^2)")
        print(f"  Vel std:       {m['vel_std']:.6f}   (m/frame)")
        if "accel_err" in m:
            print(f"  Accel-Err:     {m['accel_err']:.6f}   (||pred_accel - gt_accel||, m/frame^2)")
            print(f"  MPJVE:         {m['mpjve']:.6f}   (||pred_vel - gt_vel||, m/frame)")

    if len(results) >= 2:
        names = list(results.keys())
        print(f"\n{'='*60}\n  Comparison\n{'='*60}")
        print(f"{'name':40s} {'jitter':>10} {'accel_err':>10} {'mpjve':>10}")
        for n in names:
            r = results[n]
            ae = f"{r['accel_err']:.5f}" if 'accel_err' in r else '—'
            mv = f"{r['mpjve']:.5f}" if 'mpjve' in r else '—'
            print(f"{n:40s} {r['jitter']:>10.5f} {ae:>10} {mv:>10}")


if __name__ == "__main__":
    main()
