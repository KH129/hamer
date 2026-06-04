"""Run vanilla HaPTIC on SM1 chunks and dump per-frame θ + β + cam_t.

Output: viz_out/haptic_sm1_full_params.npz containing one row per matched SM1
frame (in numeric order). Used by render_median_beta_haptic_pair.py to add a
"HaPTIC per-frame β" + "HaPTIC median β" pair to the overlay video.
"""
import os
import re
import sys
import time
import types
import argparse
from pathlib import Path

import numpy as np
import torch


# --- pytorch3d stub (HaPTIC pulls it in via the visualizer; we don't render) ---
def _stub(name, attrs=None):
    m = types.ModuleType(name)
    for k, v in (attrs or {}).items():
        setattr(m, k, v)
    sys.modules[name] = m
    return m


for n, a in [
    ("pytorch3d", None),
    ("pytorch3d.renderer", {n_: type(n_, (), {}) for n_ in [
        "TexturesVertex", "MeshRenderer", "MeshRasterizer",
        "RasterizationSettings", "SoftPhongShader", "PointLights",
        "HardFlatShader", "BlendParams"]} | {"look_at_view_transform": lambda *a, **k: (None, None)}),
    ("pytorch3d.renderer.cameras", {n_: type(n_, (), {}) for n_ in [
        "PerspectiveCameras", "FoVPerspectiveCameras", "OrthographicCameras"]} | {"look_at_view_transform": lambda *a, **k: (None, None)}),
    ("pytorch3d.structures", {"Meshes": type("Meshes", (), {})}),
    ("pytorch3d.ops", {"sample_points_from_meshes": lambda *a, **k: None}),
    ("pytorch3d.loss", {"chamfer_distance": lambda *a, **k: (None, None)}),
    ("pytorch3d.transforms", {n_: lambda *a, **k: None for n_ in [
        "matrix_to_axis_angle", "axis_angle_to_matrix", "rotation_6d_to_matrix",
        "matrix_to_rotation_6d", "quaternion_to_matrix"]}),
    ("pytorch3d.io", {"save_obj": lambda *a, **k: None, "load_obj": lambda *a, **k: None}),
    ("pytorch3d.vis", None),
    ("pytorch3d.vis.plotly_vis", {"plot_scene": lambda *a, **k: None}),
    ("pytorch3d.utils", {"cameras_from_opencv_projection": lambda *a, **k: None,
                          "ico_sphere": lambda *a, **k: None}),
    ("nnutils.visualizer", {
        "Visualizer": type("Visualizer", (), {"__init__": lambda self, *a, **k: None}),
        "draw_world": lambda *a, **k: None, "vis_in_cam": lambda *a, **k: None,
        "vis_in_world": lambda *a, **k: None, "vis_quad": lambda *a, **k: None}),
]:
    _stub(n, a)

os.environ.setdefault("HAPTIC_ROOT", "/datadisk/t-zeyihuang/haptic")
sys.path.insert(0, "/datadisk/t-zeyihuang/haptic_tbptt")
sys.path.insert(0, "/datadisk/t-zeyihuang/haptic")

from omegaconf import OmegaConf  # noqa: E402
from haptic.models.haptic import HAPTIC  # noqa: E402


CHUNKS_ROOT = Path("/datadisk/t-zeyihuang/mercury-t-zeyihuang2/data/hamer_training_data/video_data/ho3d-val/chunked_data")
CKPT = "/datadisk/t-zeyihuang/mercury-t-zeyihuang2/_pretrained/haptic/checkpoints/output/release/mix_all/checkpoints/last.ckpt"
CFG  = "/datadisk/t-zeyihuang/mercury-t-zeyihuang2/_pretrained/haptic/checkpoints/output/release/mix_all/config.yaml"


def list_sm1_chunks():
    """Find chunks containing SM1 frames by streaming through chunked_data."""
    chunks = []
    for p in sorted(CHUNKS_ROOT.glob("chunk_*.npz")):
        try:
            d = np.load(p, allow_pickle=True)
            imgs = d["imgname"].tolist() if "imgname" in d.files else []
        except Exception:
            continue
        if any(str(x).startswith("SM1/") for x in imgs):
            chunks.append(p)
    return chunks


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seq", default="SM1")
    ap.add_argument("--out", default="/datadisk/t-zeyihuang/hamer_clean/viz_out/haptic_sm1_full_params.npz")
    args = ap.parse_args()

    print(f"Loading HaPTIC from {CKPT}")
    cfg = OmegaConf.load(CFG)
    if cfg.MODEL.BACKBONE.get("PRETRAINED_WEIGHTS", None):
        cfg.MODEL.BACKBONE.PRETRAINED_WEIGHTS = None
    model = HAPTIC(cfg, init_renderer=False)
    sd = torch.load(CKPT, map_location="cpu", weights_only=False)
    if "state_dict" in sd:
        sd = sd["state_dict"]
    miss, unexp = model.load_state_dict(sd, strict=False)
    print(f"  load: missing={len(miss)} unexpected={len(unexp)}")
    model = model.cuda().eval()

    print(f"Scanning chunked_data for {args.seq} ...")
    chunks = list_sm1_chunks() if args.seq == "SM1" else [
        p for p in sorted(CHUNKS_ROOT.glob("chunk_*.npz"))
        if any(str(x).startswith(f"{args.seq}/")
               for x in np.load(p, allow_pickle=True).get("imgname", []))
    ]
    print(f"  {len(chunks)} chunks contain {args.seq} frames")

    per_frame = {}  # key=frame_idx (int)
    t0 = time.time()
    for i, cp in enumerate(chunks):
        d = np.load(cp, allow_pickle=True)
        T = d["img"].shape[0]
        img = torch.from_numpy(d["img"]).float().cuda().unsqueeze(0)  # (1,T,3,256,256)
        batch = {"img": img, "orig_img": img}
        with torch.no_grad():
            out = model.forward_step(batch, train=False, num_frames=-1)
        go = out["pred_mano_params"]["global_orient"].reshape(T, 1, 3, 3).cpu().numpy()
        hp = out["pred_mano_params"]["hand_pose"].reshape(T, 15, 3, 3).cpu().numpy()
        bt = out["pred_mano_params"]["betas"].reshape(T, 10).cpu().numpy()
        full_cam = out["full_cam_t"].reshape(T, 3).cpu().numpy()
        pred_cam_t = out["pred_cam_t"].reshape(T, 3).cpu().numpy()
        focal = out["focal_length"].reshape(T, 2).cpu().numpy()
        imgs = d["imgname"].tolist()
        for t in range(T):
            nm = str(imgs[t])
            if not nm.startswith(f"{args.seq}/"):
                continue
            m = re.search(r"(\d+)\.(?:png|jpg)$", nm)
            if not m:
                continue
            fidx = int(m.group(1))
            per_frame[fidx] = dict(
                global_orient=go[t], hand_pose=hp[t], betas=bt[t],
                full_cam_t=full_cam[t], pred_cam_t=pred_cam_t[t], focal=focal[t],
            )
        if (i + 1) % 20 == 0:
            print(f"  [{i+1}/{len(chunks)}] {time.time()-t0:.1f}s | {len(per_frame)} frames")

    keys = sorted(per_frame.keys())
    print(f"Collected {len(keys)} {args.seq} frames; range [{keys[0]}, {keys[-1]}]")
    arrs = dict(
        frame_idx     = np.array(keys, dtype=np.int32),
        theta_rotmat  = np.stack([np.concatenate([per_frame[k]["global_orient"],
                                                  per_frame[k]["hand_pose"]], axis=0) for k in keys]).astype(np.float32),
        betas         = np.stack([per_frame[k]["betas"] for k in keys]).astype(np.float32),
        full_cam_t    = np.stack([per_frame[k]["full_cam_t"] for k in keys]).astype(np.float32),
        pred_cam_t    = np.stack([per_frame[k]["pred_cam_t"] for k in keys]).astype(np.float32),
        focal         = np.stack([per_frame[k]["focal"] for k in keys]).astype(np.float32),
    )
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    np.savez(args.out, **arrs)
    print(f"Saved {args.out} ({sum(a.nbytes for a in arrs.values())/1e6:.1f} MB)")


if __name__ == "__main__":
    main()
