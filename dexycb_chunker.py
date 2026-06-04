"""Build HaPTIC-format 8-frame NPZ chunks from DexYCB per-frame pkls.

Reads the dexs0-train pkl shards already on disk and emits ./<seq>/chunk_NNNNNN.npz
files with the same field schema as the HO3D-VAL chunks HaPTIC reads, so the
existing `generate_ho3d_pred_haptic.py` can be pointed at them unchanged.

Per-frame pkl layout (already verified):
  jpg     (480,640,3) uint8
  mask    (480,640)   bool       (hand mask, used as occlusion ground truth)
  data.pyd.keypoints_3d  (21,4)  GT 3D joints in camera frame
  data.pyd.center, .scale, .betas, .hand_pose, .right
"""

import argparse
import pickle
from pathlib import Path

import cv2
import numpy as np

from hamer.datasets.utils import generate_image_patch_cv2

IMG_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMG_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def crop_norm(jpg, center, scale, patch=256):
    bb_w = bb_h = float(scale[0]) * 200.0
    patch_bgr, _ = generate_image_patch_cv2(
        jpg[:, :, ::-1], float(center[0]), float(center[1]), bb_w, bb_h,
        patch, patch, do_flip=False, scale=1.0, rot=0.0)
    img = cv2.cvtColor(patch_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    img = (img - IMG_MEAN) / IMG_STD
    return img.transpose(2, 0, 1).astype(np.float32)  # (3,256,256)


def crop_mask(mask, center, scale, patch=256):
    bb_w = bb_h = float(scale[0]) * 200.0
    m3 = np.stack([mask.astype(np.uint8) * 255] * 3, -1)
    p, _ = generate_image_patch_cv2(m3, float(center[0]), float(center[1]),
                                    bb_w, bb_h, patch, patch,
                                    do_flip=False, scale=1.0, rot=0.0)
    return (p[:, :, 0] > 127).astype(np.float32)


def make_chunk(frames, seq_id):
    """frames: list of 8 dicts with keys: pkl_data, frame_idx."""
    imgs, masks, kp3, kp2, rights, betas, hand_poses, glob_orients = [], [], [], [], [], [], [], []
    centers, sizes, imgnames, occ_ratios = [], [], [], []
    for fr in frames:
        d = fr["pkl"]
        meta = d["data.pyd"]
        c = meta["center"]
        s = meta["scale"]
        imgs.append(crop_norm(d["jpg"], c, s))
        m_full = d["mask"]
        m_crop = crop_mask(m_full, c, s)
        masks.append(m_crop)
        occ_ratios.append(float(m_full.sum()))  # raw hand-mask pixel count
        kp3.append(np.asarray(meta["keypoints_3d"], dtype=np.float32))
        kp2.append(np.asarray(meta["keypoints_2d"], dtype=np.float32))
        rights.append(np.float32(meta["right"]))
        b = meta["betas"].astype(np.float32)
        hp = meta["hand_pose"].astype(np.float32)
        betas.append(b)
        glob_orients.append(hp[:3])
        hand_poses.append(hp[3:])
        centers.append(c.astype(np.float64))
        sizes.append(np.float64(s[0] * 200.0))
        imgnames.append(f"{seq_id}/color_{fr['frame_idx']:06d}.png")
    return {
        "img": np.stack(imgs, 0),
        "mask": np.stack(masks, 0),
        "keypoints_3d": np.stack(kp3, 0),
        "keypoints_2d": np.stack(kp2, 0),
        "right": np.array(rights, dtype=object),
        "box_center": np.stack(centers, 0),
        "box_size": np.array(sizes, dtype=object),
        "imgname": np.array(imgnames, dtype=object),
        "mano_params.betas": np.stack(betas, 0),
        "mano_params.global_orient": np.stack(glob_orients, 0),
        "mano_params.hand_pose": np.stack(hand_poses, 0),
        "occ_ratio_raw_pixels": np.array(occ_ratios, dtype=np.float32),
    }


def process_seq(seq_dir, out_dir, max_frames=None, start_frame=0):
    pkls = sorted(seq_dir.glob("color_*.pkl"))
    pkls = pkls[start_frame:]
    if max_frames:
        pkls = pkls[:max_frames]
    out_dir.mkdir(parents=True, exist_ok=True)
    n_chunks = len(pkls) // 8
    for ci in range(n_chunks):
        frames = []
        for j in range(8):
            with open(pkls[ci * 8 + j], "rb") as f:
                pd = pickle.load(f)
            stem = pkls[ci * 8 + j].stem
            fidx = int(stem.split("_")[1])
            frames.append({"pkl": pd, "frame_idx": fidx})
        chunk = make_chunk(frames, seq_id=seq_dir.name)
        np.savez(out_dir / f"chunk_{ci:06d}.npz", **chunk)
    return n_chunks, len(pkls)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="/datadisk/t-zeyihuang/mercury-t-zeyihuang2/data/hamer_training_data/video_data/dexs0-train")
    ap.add_argument("--out", default="/datadisk/t-zeyihuang/dexycb_val_chunks")
    ap.add_argument("--n_seqs", type=int, default=10)
    ap.add_argument("--max_frames_per_seq", type=int, default=80)
    ap.add_argument("--seq_pattern", default=None,
                    help="Only sequences whose name starts with this prefix (e.g. '20201022' to hold out subject-10)")
    ap.add_argument("--start_frame", type=int, default=0, help="Skip first N frames of each clip")
    ap.add_argument("--subjects", default=None,
                    help="Comma-separated list of subject prefixes (e.g. '01,03,05,07,09'). "
                         "Picks ~n_seqs/k clips from each.")
    args = ap.parse_args()

    src = Path(args.src)
    out = Path(args.out)
    all_seqs = sorted([d for d in src.iterdir() if d.is_dir()])
    if args.subjects:
        subjects = [s.strip() for s in args.subjects.split(",")]
        per_subj = max(1, args.n_seqs // len(subjects))
        seqs = []
        for subj in subjects:
            matches = [d for d in all_seqs if f"subject-{subj}" in d.name]
            seqs.extend(matches[:per_subj])
        seqs = seqs[: args.n_seqs]
    elif args.seq_pattern:
        seqs = [s for s in all_seqs if s.name.startswith(args.seq_pattern)][: args.n_seqs]
    else:
        seqs = all_seqs[: args.n_seqs]
    print(f"Selected {len(seqs)} sequences", flush=True)
    for s in seqs:
        print(f"  - {s.name}", flush=True)

    eval_lines = []
    total_frames = 0
    for s in seqs:
        seq_out = out / s.name
        n_chunks, n_frames = process_seq(s, seq_out, max_frames=args.max_frames_per_seq,
                                          start_frame=args.start_frame)
        n_used = n_chunks * 8
        total_frames += n_used
        all_fis = sorted([int(p.stem.split("_")[1]) for p in s.glob("color_*.pkl")])
        chosen = all_fis[args.start_frame:args.start_frame + n_used]
        for fi in chosen:
            eval_lines.append(f"{s.name}/color_{fi:06d}")
        print(f"  {s.name}: {n_chunks} chunks ({n_used} frames, start={args.start_frame})", flush=True)

    (out / "evaluation.txt").write_text("\n".join(eval_lines) + "\n")
    print(f"Wrote {total_frames} frames across {len(seqs)} seqs → {out}", flush=True)


if __name__ == "__main__":
    main()
