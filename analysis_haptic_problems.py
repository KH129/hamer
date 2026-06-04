"""
Three empirical tests of whether long-context-relevant problems actually exist
in HaPTIC's outputs on HO3D-VAL, vs HaMeR-single-frame and our chunk-sweep configs.

Test 1: Bone-length drift (shape/identity instability)
  Within each sequence, MANO bone lengths should be constant (same hand).
  Std/mean over frames quantifies per-frame shape re-estimation drift.

Test 2: Occlusion-binned PA-MPJPE
  Occlusion proxy = IoU(object_bbox_2d, hand_bbox) from HO3D meta pkls.
  Bin frames by occlusion; if HaPTIC's advantage over single-frame grows
  with occlusion, 8-frame context helps and more context might help further.

Test 5: Long-sequence drift on SB11 / SB13 (1687 frames each)
  Per-frame PA-MPJPE vs frame index. Linear trend test.

Outputs:
  viz_out/test1_bone_lengths.png + printed summary
  viz_out/test2_occlusion_bins.png + printed summary
  viz_out/test5_drift_SB11.png, test5_drift_SB13.png + printed summary
"""

import argparse
import json
import pickle
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Reuse helpers from viz_chunk_sweep
import sys
sys.path.insert(0, str(Path(__file__).parent))
from viz_chunk_sweep import pa_align, load_seq_groups, per_frame_pa_mpjpe


# Standard MANO 21-joint topology: bones = (parent, child).
# Joint 0 is wrist; for each finger group [1..4],[5..8],...,[17..20]
# the proximal joint connects to wrist, others to previous in chain.
MANO_BONES = []
for finger_start in (1, 5, 9, 13, 17):
    MANO_BONES.append((0, finger_start))  # wrist -> MCP
    for k in range(3):
        MANO_BONES.append((finger_start + k, finger_start + k + 1))
assert len(MANO_BONES) == 20


# --------------------- data loading ---------------------

def load_pred(path):
    with open(path) as f:
        d = json.load(f)
    return np.array(d[0], dtype=np.float64)  # (N, 21, 3)


def load_gt(gt_path):
    with open(gt_path) as f:
        return np.array(json.load(f), dtype=np.float64)


# --------------------- TEST 1: bone-length drift ---------------------

def bone_lengths(joints):
    """joints (N,21,3) -> (N, 20) bone lengths (meters)."""
    out = np.empty((joints.shape[0], 20))
    for b, (p, c) in enumerate(MANO_BONES):
        out[:, b] = np.linalg.norm(joints[:, c] - joints[:, p], axis=-1)
    return out


def test_bone_lengths(methods, seq_groups, gt_joints, out_dir):
    """For each method, per-sequence per-bone (std / mean) of bone length.
    Aggregate: mean across bones across sequences.
    Also include GT as reference (should be ~0 if MANO-consistent).
    """
    print("\n" + "=" * 70)
    print("TEST 1 :: Bone-length drift  (per-bone std/mean, lower = stabler shape)")
    print("=" * 70)
    rows = []
    method_curves = {}   # method -> list of per-bone cv values for plotting
    method_perseq = {}   # method -> dict seq -> mean cv

    methods_with_gt = list(methods) + [("GT", gt_joints)]

    for name, joints in methods_with_gt:
        all_cv = []  # collected per (bone,seq) coefficient of variation
        per_seq_mean = {}
        for seq, (s, e) in seq_groups.items():
            jb = bone_lengths(joints[s:e])  # (n, 20)
            mu = jb.mean(0)                  # (20,)
            sd = jb.std(0)                   # (20,)
            cv = sd / np.maximum(mu, 1e-6)   # dimensionless
            all_cv.append(cv)
            per_seq_mean[seq] = cv.mean()
        all_cv = np.stack(all_cv, axis=0)    # (n_seq, 20)
        method_curves[name] = all_cv.mean(0)  # mean per bone over sequences
        method_perseq[name] = per_seq_mean
        rows.append((name,
                     all_cv.mean() * 100,         # overall CV in %
                     (all_cv.std(0).mean()) * 100,
                     all_cv.max() * 100))
        print(f"  {name:<22} CV={all_cv.mean()*100:6.3f}%   "
              f"per-bone-std={all_cv.std(0).mean()*100:6.3f}%   "
              f"max-CV={all_cv.max()*100:6.3f}%")

    # Plot: per-bone CV bars across methods
    fig, ax = plt.subplots(figsize=(13, 5))
    x = np.arange(20)
    w = 0.8 / len(methods_with_gt)
    for i, (name, _) in enumerate(methods_with_gt):
        ax.bar(x + i * w, method_curves[name] * 100, width=w, label=name)
    ax.set_xticks(x + w * (len(methods_with_gt) - 1) / 2)
    ax.set_xticklabels([f"{p}-{c}" for p, c in MANO_BONES], rotation=60, fontsize=7)
    ax.set_ylabel("Bone length coefficient of variation (%)")
    ax.set_title("Per-bone shape instability across sequences (lower = more stable identity)")
    ax.legend(ncol=2, fontsize=8)
    ax.grid(alpha=0.3)
    out = out_dir / "test1_bone_lengths.png"
    fig.tight_layout()
    fig.savefig(out, dpi=130)
    plt.close(fig)
    print(f"  saved {out}")

    # Per-sequence table for HaPTIC vs HaMeR-single (the two key references)
    print("\n  Per-sequence mean CV (%):")
    seqs = list(seq_groups.keys())
    header = "  " + "seq".ljust(10) + "".join(f"{m:>14}" for m, _ in methods_with_gt)
    print(header)
    for seq in seqs:
        print("  " + seq.ljust(10)
              + "".join(f"{method_perseq[m][seq]*100:>14.3f}" for m, _ in methods_with_gt))


# --------------------- TEST 5: long-sequence drift ---------------------

def test_drift(methods, seq_groups, gt_joints, out_dir, seqs=("SB11", "SB13")):
    print("\n" + "=" * 70)
    print("TEST 5 :: Per-frame PA-MPJPE vs frame index on long sequences")
    print("=" * 70)
    for seq in seqs:
        if seq not in seq_groups:
            print(f"  {seq}: not present; skipped")
            continue
        s, e = seq_groups[seq]
        gt_seq = gt_joints[s:e]
        n = e - s
        fig, ax = plt.subplots(figsize=(12, 4.5))
        print(f"\n  Sequence {seq} (n={n})")
        for name, joints in methods:
            pj = joints[s:e]
            per = per_frame_pa_mpjpe(pj, gt_seq) * 1000.0  # mm
            # Linear trend (mm per frame)
            t = np.arange(n)
            slope, intercept = np.polyfit(t, per, 1)
            mean_err = per.mean()
            ax.plot(t, per, lw=0.7, alpha=0.7,
                    label=f"{name}  (mean={mean_err:.1f}mm, slope={slope*1000:+.3f}μm/frame)")
            print(f"    {name:<22}  mean={mean_err:7.2f} mm   slope={slope*1000:+7.3f} μm/frame  "
                  f"(start50={per[:50].mean():.2f} → end50={per[-50:].mean():.2f})")
        ax.set_xlabel("Frame index within sequence")
        ax.set_ylabel("PA-MPJPE (mm)")
        ax.set_title(f"{seq}: per-frame error vs time")
        ax.legend(fontsize=8, loc="upper right")
        ax.grid(alpha=0.3)
        out = out_dir / f"test5_drift_{seq}.png"
        fig.tight_layout()
        fig.savefig(out, dpi=130)
        plt.close(fig)
        print(f"    saved {out}")


# --------------------- TEST 2: occlusion-binned error ---------------------

def project_pts(pts3d, K):
    z = pts3d[:, 2:3]
    z = np.where(np.abs(z) < 1e-6, 1e-6, z)
    uv = (pts3d[:, :2] / z) @ K[:2, :2].T + K[:2, 2]
    return uv


def bbox_iou(a, b):
    """a,b = (x1,y1,x2,y2)."""
    x1 = max(a[0], b[0]); y1 = max(a[1], b[1])
    x2 = min(a[2], b[2]); y2 = min(a[3], b[3])
    iw = max(0.0, x2 - x1); ih = max(0.0, y2 - y1)
    inter = iw * ih
    ua = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    ub = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    return inter / max(ua + ub - inter, 1e-6), inter / max(ua, 1e-6)  # iou, overlap_fraction_of_hand


def _load_one(args):
    i, ln, ho3d_root = args
    seq, frame = ln.split("/")
    meta = Path(ho3d_root) / seq / "meta" / f"{frame}.pkl"
    try:
        with open(meta, "rb") as f:
            m = pickle.load(f)
        hb = m["handBoundingBox"]
        hb = (float(hb[0]), float(hb[1]), float(hb[2]), float(hb[3]))
        corners = np.asarray(m["objCorners3D"], dtype=np.float64)
        K = np.asarray(m["camMat"], dtype=np.float64)
        uv = project_pts(corners, K)
        ob = (float(uv[:, 0].min()), float(uv[:, 1].min()),
              float(uv[:, 0].max()), float(uv[:, 1].max()))
        _, frac = bbox_iou(hb, ob)
        return i, frac
    except Exception:
        return i, np.nan


def compute_occlusion(eval_lines, ho3d_root):
    """Parallel pkl loading from blob mount."""
    from concurrent.futures import ThreadPoolExecutor
    import time
    occ = np.full(len(eval_lines), np.nan)
    args = [(i, ln, ho3d_root) for i, ln in enumerate(eval_lines)]
    t0 = time.time()
    print(f"  loading {len(args)} pkls in parallel...", flush=True)
    with ThreadPoolExecutor(max_workers=32) as ex:
        for done, (i, frac) in enumerate(ex.map(_load_one, args), 1):
            occ[i] = frac
            if done % 1000 == 0:
                print(f"    {done}/{len(args)}  ({time.time()-t0:.0f}s)", flush=True)
    print(f"  pkl load done in {time.time()-t0:.0f}s", flush=True)
    return occ


def test_occlusion(methods, seq_groups, gt_joints, eval_lines, ho3d_root, out_dir):
    print("\n" + "=" * 70)
    print("TEST 2 :: Per-frame PA-MPJPE vs object-hand occlusion")
    print("=" * 70)
    occ = compute_occlusion(eval_lines, ho3d_root)
    print(f"  occlusion computed for {(~np.isnan(occ)).sum()}/{len(occ)} frames")
    print(f"  occlusion percentiles 25/50/75/90: "
          f"{np.nanpercentile(occ,25):.3f}/{np.nanpercentile(occ,50):.3f}/"
          f"{np.nanpercentile(occ,75):.3f}/{np.nanpercentile(occ,90):.3f}")

    # Per-frame PA-MPJPE for each method, across full eval set, then bin by occ
    method_err = {}
    for name, joints in methods:
        per = np.empty(joints.shape[0])
        for _, (s, e) in seq_groups.items():
            per[s:e] = per_frame_pa_mpjpe(joints[s:e], gt_joints[s:e]) * 1000.0
        method_err[name] = per

    bins = [(0.0, 0.05), (0.05, 0.20), (0.20, 0.50), (0.50, 1.0)]
    bin_labels = [f"[{a:.2f},{b:.2f})" for a, b in bins]

    print(f"\n  {'method':<22}" + "".join(f"  bin{ci}({lab})".rjust(18) for ci, lab in enumerate(bin_labels)) + "    n")
    bin_table = {name: [] for name, _ in methods}
    counts = []
    for ci, (a, b) in enumerate(bins):
        mask = (occ >= a) & (occ < b)
        n = int(mask.sum())
        counts.append(n)
        for name, _ in methods:
            bin_table[name].append(float(method_err[name][mask].mean()) if n else float("nan"))
    for name, _ in methods:
        row = "  " + name.ljust(22)
        for ci in range(len(bins)):
            row += f"{bin_table[name][ci]:>18.2f}"
        print(row + f"   {counts}")

    # Plot per-bin error for each method
    fig, ax = plt.subplots(figsize=(8, 4.5))
    x = np.arange(len(bins))
    w = 0.8 / len(methods)
    for i, (name, _) in enumerate(methods):
        ax.bar(x + i * w, bin_table[name], width=w, label=name)
    ax.set_xticks(x + w * (len(methods) - 1) / 2)
    ax.set_xticklabels([f"{lab}\nn={counts[ci]}" for ci, lab in enumerate(bin_labels)])
    ax.set_ylabel("PA-MPJPE (mm)")
    ax.set_xlabel("Object-hand bbox overlap fraction (proxy for occlusion)")
    ax.set_title("Per-bin error: does HaPTIC's advantage grow with occlusion?")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3, axis="y")
    out = out_dir / "test2_occlusion_bins.png"
    fig.tight_layout()
    fig.savefig(out, dpi=130)
    plt.close(fig)
    print(f"  saved {out}")


# --------------------- driver ---------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="viz_out")
    ap.add_argument("--gt", default="/datadisk/t-zeyihuang/mercury-t-zeyihuang2/data/ho3d_gt/evaluation_xyz.json")
    ap.add_argument("--eval_txt", default="/datadisk/t-zeyihuang/mercury-t-zeyihuang2/data/ho3d_gt/evaluation.txt")
    ap.add_argument("--ho3d_root", default="/datadisk/t-zeyihuang/mercury-t-zeyihuang2/data/HO3D/HO3D/evaluation")
    args = ap.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    bench_root = Path("/datadisk/t-zeyihuang/mercury-t-zeyihuang2/bench")
    step = "step30000_wautocauto_sfalse"
    method_paths = [
        ("HaPTIC",        bench_root / "haptic_pretrained/p1_baseline/pred.json"),
        ("HaMeR-single",  bench_root / "hamer_single_frame_local/pred.json"),
        ("ours c=16",     bench_root / f"exp_h1_4g_acc2/{step}/pred.json"),
        ("ours c=128",    bench_root / "exp_h1_w128_c128_from10k/step30000_w128c128_sfalse/pred.json"),
    ]
    methods = []
    for name, p in method_paths:
        if not p.exists():
            print(f"WARN: {name} missing at {p}; skipping")
            continue
        methods.append((name, load_pred(p)))
    print(f"Loaded {len(methods)} methods")

    gt = load_gt(args.gt)
    seq_groups = load_seq_groups(args.eval_txt)
    eval_lines = Path(args.eval_txt).read_text().splitlines()

    test_bone_lengths(methods, seq_groups, gt, out_dir)
    test_drift(methods, seq_groups, gt, out_dir)
    test_occlusion(methods, seq_groups, gt, eval_lines, args.ho3d_root, out_dir)


if __name__ == "__main__":
    main()
