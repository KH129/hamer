"""Per-frame flicker timeline for H7/H8/H10/HaPTIC on SM1.

For each method and each frame t, plot:
  - Δθ_t  = ||R_t - R_{t-1}||_F over hand_pose joints (15)  [chordal pose velocity]
  - Δβ_t  = ||β_t - β_{t-1}||_2
  - ΔKP3D_t = mean over joints of ||kp3d_t - kp3d_{t-1}||_2  (mm-ish, depends on units)

If H10's posed_bone_cv signal is dominated by a few flicker spikes (visible
as peaks in Δθ_t), then targeting θ-velocity is the right move. If the
Δθ is uniformly elevated (continuous flicker), same conclusion. If it's
flat (no flicker in θ space), the posed_bone_cv metric is measuring
something else and we should reconsider.
"""
import argparse
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def hand_pose_dR(theta_rotmat):
    """theta_rotmat: (T, 16, 3, 3) -> per-frame Frobenius dist between
    consecutive frames on the 15 hand-pose joints (excludes global_orient[0]).
    Returns (T-1,) vector."""
    R = theta_rotmat[:, 1:]  # (T, 15, 3, 3)  hand_pose only
    dR = R[1:] - R[:-1]      # (T-1, 15, 3, 3)
    # mean over (joints, 3, 3) -> per-frame scalar
    return np.sqrt((dR ** 2).sum(axis=(1, 2, 3)) / R.shape[1])  # rms Frobenius per joint


def beta_d(betas):
    return np.linalg.norm(np.diff(betas, axis=0), axis=1)  # (T-1,)


def kp3d_d(theta, betas, mano):
    """Compute Δ MANO joints (in canonical/cam frame) per frame."""
    import torch
    th = torch.from_numpy(theta).float()
    bt = torch.from_numpy(betas).float()
    out = mano(global_orient=th[:, [0]], hand_pose=th[:, 1:], betas=bt, pose2rot=False)
    j = out.joints.detach().cpu().numpy()  # (T,21,3)
    return np.linalg.norm(np.diff(j, axis=0), axis=2).mean(axis=1)  # (T-1,)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--h7-npz",     default="viz_out/h7_sm1_chunked_params.npz")
    ap.add_argument("--h8-npz",     default="viz_out/h8_sm1_chunked_params.npz")
    ap.add_argument("--h10-npz",    default="viz_out/h10_sm1_chunked_params.npz")
    ap.add_argument("--haptic-npz", default="viz_out/haptic_sm1_full_params.npz")
    ap.add_argument("--start", type=int, default=200)
    ap.add_argument("--end",   type=int, default=320)
    ap.add_argument("--checkpoint",
        default="/datadisk/t-zeyihuang/mercury-t-zeyihuang2/exp_h7_w128_4g_acc2_from10k/checkpoints/epoch=0-step=30000.ckpt")
    ap.add_argument("--out", default="viz_out/perframe_flicker_SM1.png")
    args = ap.parse_args()

    from hamer.models import load_hamer
    model, _ = load_hamer(args.checkpoint)
    model = model.eval()

    methods = [
        ("H7",     args.h7_npz,     "#5278b3"),
        ("H8",     args.h8_npz,     "#e69640"),
        ("H10",    args.h10_npz,    "#3da354"),
        ("HaPTIC", args.haptic_npz, "#c0392b"),
    ]

    fig, axes = plt.subplots(3, 1, figsize=(12, 8), sharex=True)
    for name, path, color in methods:
        d = dict(np.load(path))
        fidx = d["frame_idx"]
        mask = (fidx >= args.start) & (fidx < args.end)
        if not mask.any():
            continue
        f = fidx[mask][1:]  # diff loses one frame
        theta = d["theta_rotmat"][mask]
        betas = d["betas"][mask]
        dtheta = hand_pose_dR(theta)
        dbeta = beta_d(betas)
        dkp = kp3d_d(theta, betas, model.mano) * 1000  # to mm
        axes[0].plot(f, dtheta, color=color, label=f"{name}  mean={dtheta.mean():.4f}", linewidth=1.2)
        axes[1].plot(f, dbeta,  color=color, label=f"{name}  mean={dbeta.mean():.4f}",  linewidth=1.2)
        axes[2].plot(f, dkp,    color=color, label=f"{name}  mean={dkp.mean():.2f}mm",  linewidth=1.2)

    axes[0].set_ylabel(r"$\|\Delta R\|_F$  (hand_pose, 15 joints, rms)")
    axes[0].set_title("Per-frame pose-rotation change (θ flicker)")
    axes[1].set_ylabel(r"$\|\Delta\beta\|_2$")
    axes[1].set_title("Per-frame shape-vector change (β flicker)")
    axes[2].set_ylabel(r"mean joint $\|\Delta j\|_2$ (mm)")
    axes[2].set_title("Per-frame keypoint-3D change (combined)")
    axes[2].set_xlabel("SM1 frame index")
    for ax in axes:
        ax.grid(alpha=0.3)
        ax.legend(loc="upper right", fontsize=8, ncol=2)
    fig.tight_layout()
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=130)
    print(f"Saved {args.out}")


if __name__ == "__main__":
    main()
