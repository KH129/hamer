"""Shape-consistency evaluation across H7 / H8 / H10 / HaPTIC on SM1.

Two complementary metrics — both measure "how much does the predicted hand
identity (β / size) flicker frame-to-frame?":

  (1) β-vector dispersion:
        sigma_b   = mean over dims of std_t(beta[t, k])      (raw)
        sigma_dbeta = mean over dims of std_t(beta[t] - beta[t-1])  (1st diff)
        Lower = more temporally consistent β.

  (2) Canonical-mesh bone-length coefficient of variation:
        For each frame t pose a *canonical* (zero-θ) MANO with that frame's
        β_t; measure 20 MANO bone lengths; CV = std_t/mean_t per bone.
        Aggregated as mean across bones. This is identity-only, decoupled
        from pose.

A bonus also reports CV computed on the actually-predicted (β_t, θ_t) mesh,
which mixes pose and shape jitter (matches Test 1 in analysis_haptic_problems.py).

Outputs:
  - prints a comparison table
  - viz_out/shape_consistency_SM1.png  (bar chart)
  - viz_out/shape_consistency_SM1.json (machine-readable)
"""
import argparse
import json
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import torch

from hamer.models import load_hamer


MANO_BONES = []
for finger_start in (1, 5, 9, 13, 17):
    MANO_BONES.append((0, finger_start))
    for k in range(3):
        MANO_BONES.append((finger_start + k, finger_start + k + 1))
assert len(MANO_BONES) == 20


def bone_lengths_from_joints(joints):
    out = np.empty((joints.shape[0], 20), dtype=np.float64)
    for b, (p, c) in enumerate(MANO_BONES):
        out[:, b] = np.linalg.norm(joints[:, c] - joints[:, p], axis=-1)
    return out


def pose_joints(model, theta_rotmat, betas, device, canonical=False):
    """theta_rotmat: (T,16,3,3), betas: (T,10) -> joints (T,21,3) in canonical/cam frame.

    If canonical=True, zero out hand_pose and global_orient so only β shape
    contributes to bone lengths (Joints differ only in identity-driven layout).
    """
    th = torch.from_numpy(theta_rotmat).float().to(device)
    bt = torch.from_numpy(betas).float().to(device)
    if canonical:
        I = torch.eye(3, device=device).unsqueeze(0).unsqueeze(0).expand_as(th)
        th = I.clone()
    out = model.mano(global_orient=th[:, [0]], hand_pose=th[:, 1:], betas=bt, pose2rot=False)
    return out.joints.detach().cpu().numpy()


def beta_metrics(betas):
    """betas: (T,10). Returns (mean σ across dims, mean Δβ σ across dims, max σ across dims)."""
    sigma = betas.std(axis=0)
    d = np.diff(betas, axis=0)
    dsigma = d.std(axis=0)
    return float(sigma.mean()), float(dsigma.mean()), float(sigma.max())


def cv_metric(bone_len):
    """bone_len: (T, 20). Per-bone CV; return mean and max."""
    mu = bone_len.mean(0)
    sd = bone_len.std(0)
    cv = sd / np.maximum(mu, 1e-6)
    return float(cv.mean()), float(cv.max())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--h7-npz',     default='viz_out/h7_sm1_chunked_params.npz')
    ap.add_argument('--h8-npz',     default='viz_out/h8_sm1_chunked_params.npz')
    ap.add_argument('--h10-npz',    default='viz_out/h10_sm1_chunked_params.npz')
    ap.add_argument('--haptic-npz', default='viz_out/haptic_sm1_full_params.npz')
    ap.add_argument('--start', type=int, default=200)
    ap.add_argument('--end',   type=int, default=320)
    ap.add_argument('--checkpoint',
        default='/datadisk/t-zeyihuang/mercury-t-zeyihuang2/exp_h7_w128_4g_acc2_from10k/checkpoints/epoch=0-step=30000.ckpt')
    ap.add_argument('--out-png',  default='viz_out/shape_consistency_SM1.png')
    ap.add_argument('--out-json', default='viz_out/shape_consistency_SM1.json')
    args = ap.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print('Loading MANO via load_hamer (no inference, just wrapper)')
    model, _ = load_hamer(args.checkpoint)
    model = model.to(device).eval()

    methods = [
        ('H7',     args.h7_npz),
        ('H8',     args.h8_npz),
        ('H10',    args.h10_npz),
        ('HaPTIC', args.haptic_npz),
    ]

    results = {}
    for name, path in methods:
        d = dict(np.load(path))
        # Slice to overlapping range
        fidx = d['frame_idx']
        mask = (fidx >= args.start) & (fidx < args.end)
        if not mask.any():
            print(f'  WARN: {name} has no frames in [{args.start},{args.end})')
            continue
        betas = d['betas'][mask]
        theta = d['theta_rotmat'][mask]
        T = betas.shape[0]
        print(f'\n=== {name}  T={T} frames ===')

        # 1) β dispersion
        s_b, s_db, s_max = beta_metrics(betas)
        print(f'  β:  σ/dim mean={s_b:.4f}  Δβ σ/dim mean={s_db:.4f}  σ max={s_max:.4f}')

        # 2) Canonical bone-length CV (shape only)
        j_can = pose_joints(model, theta, betas, device, canonical=True)
        bl_can = bone_lengths_from_joints(j_can)
        cv_can_mean, cv_can_max = cv_metric(bl_can)
        print(f'  canonical bone CV: mean={cv_can_mean*100:.3f}%  max={cv_can_max*100:.3f}%')

        # Bonus: posed bone-length CV (shape + pose)
        j_posed = pose_joints(model, theta, betas, device, canonical=False)
        bl_posed = bone_lengths_from_joints(j_posed)
        cv_pose_mean, cv_pose_max = cv_metric(bl_posed)
        print(f'  posed     bone CV: mean={cv_pose_mean*100:.3f}%  max={cv_pose_max*100:.3f}%')

        results[name] = dict(
            n=int(T),
            beta_sigma_mean=s_b, beta_dsigma_mean=s_db, beta_sigma_max=s_max,
            canonical_bone_cv_mean=cv_can_mean, canonical_bone_cv_max=cv_can_max,
            posed_bone_cv_mean=cv_pose_mean,    posed_bone_cv_max=cv_pose_max,
        )

    # ---- summary table ----
    print('\n' + '=' * 78)
    print(f'{"method":<8} {"βσ":>8} {"Δβσ":>8} {"can.CV%":>9} {"posed.CV%":>10}')
    print('-' * 78)
    for n, r in results.items():
        print(f'{n:<8} {r["beta_sigma_mean"]:>8.4f} {r["beta_dsigma_mean"]:>8.4f} '
              f'{r["canonical_bone_cv_mean"]*100:>9.3f} {r["posed_bone_cv_mean"]*100:>10.3f}')
    print('=' * 78)

    # ---- bar chart ----
    names = list(results.keys())
    metric_names = ['β σ', 'Δβ σ', 'canonical bone CV (%)', 'posed bone CV (%)']
    vals = np.array([
        [results[n]['beta_sigma_mean']      for n in names],
        [results[n]['beta_dsigma_mean']     for n in names],
        [results[n]['canonical_bone_cv_mean']*100 for n in names],
        [results[n]['posed_bone_cv_mean']*100     for n in names],
    ])
    fig, axes = plt.subplots(1, 4, figsize=(16, 4))
    colors = {'H7': '#88a0d4', 'H8': '#e69640', 'H10': '#5fb96b', 'HaPTIC': '#d97b6c'}
    for ax, mname, row in zip(axes, metric_names, vals):
        bars = ax.bar(names, row, color=[colors.get(n, '#888') for n in names])
        ax.set_title(mname)
        ax.grid(alpha=0.3, axis='y')
        for b, v in zip(bars, row):
            ax.text(b.get_x() + b.get_width()/2, v, f'{v:.3f}',
                    ha='center', va='bottom', fontsize=9)
    fig.suptitle(f'Shape consistency on SM1 frames [{args.start},{args.end})  — lower is better')
    fig.tight_layout()
    Path(args.out_png).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out_png, dpi=130)
    plt.close(fig)
    print(f'Saved {args.out_png}')

    Path(args.out_json).write_text(json.dumps(results, indent=2))
    print(f'Saved {args.out_json}')


if __name__ == '__main__':
    main()
