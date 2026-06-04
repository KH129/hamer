"""Cross-benchmark check: does HaPTIC show shape drift / per-frame error issues
on DexYCB that are absent on HO3D?

Uses our DexYCB NPZ chunks (which carry GT keypoints_3d, GT betas, and a real
hand mask per frame) + HaPTIC predictions on those chunks.
"""

import json
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import sys
sys.path.insert(0, str(Path(__file__).parent))
from viz_chunk_sweep import pa_align
from analysis_haptic_problems import MANO_BONES, bone_lengths

OUT_DIR = Path("/datadisk/t-zeyihuang/hamer_clean/viz_out")
OUT_DIR.mkdir(parents=True, exist_ok=True)

# HO3D OpenPose-order GT must be reordered to MANO for comparison with predictions
# (predictions came out in MANO order via OPENPOSE_TO_MANO; in our chunker we
# stored GT keypoints_3d directly from the per-frame pkl, which is HaMeR/OpenPose order)
OPENPOSE_TO_MANO = [0, 5, 6, 7, 9, 10, 11, 17, 18, 19, 13, 14, 15, 1, 2, 3, 4, 8, 12, 16, 20]


def load_dex_data(chunks_root):
    """Load GT joints, GT betas, occlusion proxy (1 - cropped_mask_area/area) per frame."""
    chunks_root = Path(chunks_root)
    pieces = {"kp3": [], "betas": [], "occ_visfrac": [], "imgnames": []}
    seq_groups = {}
    for seq_dir in sorted(chunks_root.iterdir()):
        if not seq_dir.is_dir():
            continue
        start = len(pieces["imgnames"])
        for cp in sorted(seq_dir.glob("chunk_*.npz")):
            d = np.load(cp, allow_pickle=True)
            kp3 = np.asarray(d["keypoints_3d"], dtype=np.float64)[..., :3]
            kp3 = kp3[:, OPENPOSE_TO_MANO]
            pieces["kp3"].append(kp3)
            pieces["betas"].append(np.asarray(d["mano_params.betas"], dtype=np.float64))
            # Visible-hand-fraction: cropped mask area / (256 * 256).
            # Higher = more visible. Use as occlusion proxy.
            mask = np.asarray(d["mask"], dtype=np.float64)  # (8, 256, 256)
            vis = mask.reshape(mask.shape[0], -1).sum(axis=1) / (256 * 256)
            pieces["occ_visfrac"].append(vis)
            pieces["imgnames"].extend([str(x) for x in d["imgname"].tolist()])
        end = len(pieces["imgnames"])
        seq_groups[seq_dir.name] = (start, end)
    pieces["kp3"] = np.concatenate(pieces["kp3"], 0)
    pieces["betas"] = np.concatenate(pieces["betas"], 0)
    pieces["occ_visfrac"] = np.concatenate(pieces["occ_visfrac"], 0)
    return pieces, seq_groups


def load_pred(path):
    with open(path) as f:
        d = json.load(f)
    return np.asarray(d[0], dtype=np.float64)


def per_frame_pa_mpjpe_mm(pred, gt):
    out = np.empty(pred.shape[0])
    for t in range(pred.shape[0]):
        a = pa_align(pred[t], gt[t])
        out[t] = np.linalg.norm(a - gt[t], axis=-1).mean() * 1000.0
    return out


def main():
    chunks_root = "/datadisk/t-zeyihuang/dexycb_val_chunks_v2"
    pred_path = "/datadisk/t-zeyihuang/dexycb_haptic_pred_v2/pred.json"
    data, seqs = load_dex_data(chunks_root)
    pred = load_pred(pred_path)
    gt = data["kp3"]
    print(f"Loaded {pred.shape[0]} pred frames, {gt.shape[0]} GT frames across {len(seqs)} sequences")
    print(f"(GT β std > 0 across subjects — see test 0 below)")

    # ---- 0. GT β stability (sanity: should be ~0 for same subject) ----
    print("\n" + "=" * 70)
    print("0 :: GT β stability (subject-01 across all sequences)")
    print("=" * 70)
    print(f"  GT β mean (10 coeffs): {data['betas'].mean(0).round(3).tolist()}")
    print(f"  GT β std  (10 coeffs): {data['betas'].std(0).round(4).tolist()}")
    print(f"  GT β CV mean: {(data['betas'].std(0) / np.maximum(np.abs(data['betas'].mean(0)), 1e-6)).mean():.4f}")

    # ---- 1. Bone-length CV (predictions): does HaPTIC drift more on DexYCB? ----
    print("\n" + "=" * 70)
    print("1 :: Bone-length CV on DexYCB (HaPTIC pred) vs HO3D (reference 4.16% on SM1)")
    print("=" * 70)
    print(f"  {'seq':<55}  pred_CV   GT_CV")
    pred_cvs, gt_cvs = [], []
    for seq, (s, e) in seqs.items():
        pj = pred[s:e]
        gj = gt[s:e]
        bp = bone_lengths(pj)  # (n, 20)
        bg = bone_lengths(gj)
        cv_p = (bp.std(0) / np.maximum(bp.mean(0), 1e-6)).mean()
        cv_g = (bg.std(0) / np.maximum(bg.mean(0), 1e-6)).mean()
        pred_cvs.append(cv_p)
        gt_cvs.append(cv_g)
        print(f"  {seq:<55}  {cv_p*100:6.3f}%   {cv_g*100:6.3f}%")
    print(f"  {'OVERALL (mean across seqs)':<55}  {np.mean(pred_cvs)*100:6.3f}%   {np.mean(gt_cvs)*100:6.3f}%")
    print(f"  Reference (HO3D SM1 HaPTIC):                              4.158%   0.000%")

    # ---- 2. Per-frame PA-MPJPE distribution ----
    print("\n" + "=" * 70)
    print("2 :: Per-frame PA-MPJPE on DexYCB (mm)")
    print("=" * 70)
    per = per_frame_pa_mpjpe_mm(pred, gt)
    print(f"  mean: {per.mean():.2f} mm")
    print(f"  median: {np.median(per):.2f} mm")
    print(f"  p10/p25/p50/p75/p90: "
          f"{np.percentile(per,10):.2f} / {np.percentile(per,25):.2f} / "
          f"{np.percentile(per,50):.2f} / {np.percentile(per,75):.2f} / "
          f"{np.percentile(per,90):.2f}")
    print(f"  Reference (HO3D HaPTIC overall): ~5.2 mm mean")

    # ---- 3. Occlusion-binned PA-MPJPE (using cropped hand-mask area / 256²) ----
    print("\n" + "=" * 70)
    print("3 :: PA-MPJPE vs hand visible fraction (mask area / 256², per-subject β-aware)")
    print("=" * 70)
    vis = data["occ_visfrac"]
    print(f"  visible-fraction percentiles 10/25/50/75/90: "
          f"{np.percentile(vis,10):.3f} / {np.percentile(vis,25):.3f} / "
          f"{np.percentile(vis,50):.3f} / {np.percentile(vis,75):.3f} / "
          f"{np.percentile(vis,90):.3f}")
    bins = [(0.0, 0.5), (0.5, 0.8), (0.8, 0.95), (0.95, 1.0001)]
    print(f"  {'visible_frac':<20}  {'n':<6}  {'PA-MPJPE (mm)':<15}  {'bone_CV (%)':<10}")
    for a, b in bins:
        mask = (vis >= a) & (vis < b)
        n = int(mask.sum())
        if n == 0:
            continue
        b_pred = bone_lengths(pred[mask])
        cv_p = (b_pred.std(0) / np.maximum(b_pred.mean(0), 1e-6)).mean() * 100
        print(f"  [{a:.2f},{b:.2f})         {n:<6}  {per[mask].mean():.2f}            {cv_p:.2f}")
    print(f"  Higher visible_frac = more visible hand (less occluded).")

    # =========================================================================
    # Figures (mirror HO3D figures naming: cross_test1 / cross_test2 / cross_test3)
    # =========================================================================
    seq_labels = [s.split("_", 1)[0].replace("20200", "S") + "/" + s.split("_")[-1][-4:]
                  for s in seqs.keys()]

    # ---- Figure 1: per-seq bone-CV (pred vs GT) + HO3D reference line ----
    fig, ax = plt.subplots(figsize=(11, 4.2))
    x = np.arange(len(seq_labels)); w = 0.4
    ax.bar(x - w/2, [c*100 for c in gt_cvs], w,
           label=f"GT noise floor (mean={np.mean(gt_cvs)*100:.2f}%)", color="#7aa6c2")
    ax.bar(x + w/2, [c*100 for c in pred_cvs], w,
           label=f"HaPTIC pred (mean={np.mean(pred_cvs)*100:.2f}%)", color="#e58e26")
    ax.axhline(4.16, ls="--", color="red", alpha=0.6,
               label="HaPTIC on HO3D-VAL SM1 ≈ 4.16%")
    ax.set_xticks(x); ax.set_xticklabels(seq_labels, rotation=80, fontsize=7)
    ax.set_ylabel("Bone-length CV (%)")
    ax.set_title("Shape drift: HaPTIC on DexYCB (in mix_all train) vs HO3D-VAL")
    ax.legend(loc="upper left", fontsize=8)
    plt.tight_layout()
    plt.savefig(OUT_DIR / "cross_test1_bone_CV.png", dpi=130)
    plt.close()

    # ---- Figure 2: PA-MPJPE histogram with HO3D reference ----
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.hist(per, bins=40, color="#27ae60", alpha=0.8)
    ax.axvline(per.mean(), ls="--", color="black",
               label=f"DexYCB mean = {per.mean():.2f} mm")
    ax.axvline(5.2, ls="--", color="red", alpha=0.7,
               label="HaPTIC on HO3D-VAL ≈ 5.2 mm")
    ax.set_xlabel("PA-MPJPE (mm)"); ax.set_ylabel("frame count")
    ax.set_title(f"HaPTIC per-frame error: DexYCB (n={len(per)}) vs HO3D")
    ax.legend(); plt.tight_layout()
    plt.savefig(OUT_DIR / "cross_test2_pampjpe.png", dpi=130)
    plt.close()

    # ---- Figure 3: occlusion-binned PA-MPJPE ----
    fig, ax = plt.subplots(figsize=(7, 4))
    labels, means, ns = [], [], []
    for a, b in bins:
        m = (vis >= a) & (vis < b)
        n = int(m.sum())
        if n == 0:
            continue
        labels.append(f"[{a:.2f},{b:.2f})")
        means.append(per[m].mean())
        ns.append(n)
    colors = ["#c0392b", "#e74c3c", "#f39c12", "#27ae60"][: len(labels)]
    ax.bar(labels, means, color=colors, alpha=0.85)
    for i, (m, n) in enumerate(zip(means, ns)):
        ax.text(i, m + 0.05, f"n={n}\n{m:.2f}mm", ha="center", fontsize=9)
    ax.set_ylabel("PA-MPJPE (mm)")
    ax.set_xlabel("Visible-hand fraction (cropped mask area / 256²)")
    ax.set_title("HaPTIC accuracy by occlusion level on DexYCB")
    plt.tight_layout()
    plt.savefig(OUT_DIR / "cross_test3_occlusion.png", dpi=130)
    plt.close()

    print(f"\nSaved figures: cross_test1_bone_CV.png, cross_test2_pampjpe.png, cross_test3_occlusion.png in {OUT_DIR}")


if __name__ == "__main__":
    main()
