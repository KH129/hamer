"""Render a 5-column side-by-side video on SM1 showing the median-β effect for
BOTH our model (H7) and HaPTIC.

Columns: RGB | Ours per-frame β | Ours median β | HaPTIC per-frame β | HaPTIC median β

Requires:
  - viz_out/h7_sm1_full_params.npz       (from infer_and_render_sm1_median_beta.py)
  - viz_out/haptic_sm1_full_params.npz   (from infer_haptic_sm1.py)
  - MANO model loaded via load_hamer (only used as a MANO wrapper)
"""
import argparse
import os
import pickle
import subprocess
import re
from pathlib import Path

import cv2
import imageio_ffmpeg
import numpy as np
import torch

from hamer.models import load_hamer
from hamer.utils.renderer import Renderer

LIGHT_BLUE = (0.65, 0.74, 0.86)
LIGHT_RED  = (0.85, 0.55, 0.45)
LIGHT_GREEN = (0.40, 0.75, 0.45)
LIGHT_ORANGE = (0.95, 0.65, 0.20)

CHUNKS_ROOT = Path("/datadisk/t-zeyihuang/mercury-t-zeyihuang2/data/hamer_training_data/video_data/ho3d-val/chunked_data")
IMG_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)[:, None, None]
IMG_STD  = np.array([0.229, 0.224, 0.225], dtype=np.float32)[:, None, None]


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ours-npz',   default='/datadisk/t-zeyihuang/hamer_clean/viz_out/h7_sm1_full_params.npz')
    ap.add_argument('--haptic-npz', default='/datadisk/t-zeyihuang/hamer_clean/viz_out/haptic_sm1_full_params.npz')
    ap.add_argument('--rgb-root', default='/datadisk/t-zeyihuang/mercury-t-zeyihuang2/data/HO3D/HO3D/evaluation')
    ap.add_argument('--seq', default='SM1')
    ap.add_argument('--start', type=int, default=200)
    ap.add_argument('--end',   type=int, default=320)
    ap.add_argument('--out', default='/datadisk/t-zeyihuang/hamer_clean/viz_out/sidebyside_median_beta_with_haptic_SM1.mp4')
    ap.add_argument('--fps', type=int, default=15)
    ap.add_argument('--tile-size', type=int, default=380)
    ap.add_argument('--checkpoint', default=(
        '/datadisk/t-zeyihuang/mercury-t-zeyihuang2/exp_h7_w128_4g_acc2_from10k/'
        'checkpoints/epoch=0-step=30000.ckpt'))
    return ap.parse_args()


def crop_to_hand(rgb, bbox, target):
    x1, y1, x2, y2 = bbox
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    size = max(x2 - x1, y2 - y1) * 1.8
    H, W = rgb.shape[:2]
    x1c = int(round(cx - size / 2)); x2c = int(round(cx + size / 2))
    y1c = int(round(cy - size / 2)); y2c = int(round(cy + size / 2))
    pad_l = max(0, -x1c); pad_t = max(0, -y1c)
    pad_r = max(0, x2c - W); pad_b = max(0, y2c - H)
    if max(pad_l, pad_t, pad_r, pad_b) > 0:
        rgb = cv2.copyMakeBorder(rgb, pad_t, pad_b, pad_l, pad_r,
                                 cv2.BORDER_CONSTANT, value=(255, 255, 255))
        x1c += pad_l; x2c += pad_l; y1c += pad_t; y2c += pad_t
    crop = rgb[y1c:y2c, x1c:x2c]
    return cv2.resize(crop, (target, target))


def render_overlay_on(img_rgb_u8, verts, cam_t, focal_length, color, renderer):
    """Render a MANO mesh (verts canonical, cam_t translates to cam) on top of
    the RGB image. Returns uint8 RGB."""
    H, W = img_rgb_u8.shape[:2]
    rgba = renderer.render_rgba(
        verts, cam_t=cam_t,
        render_res=[W, H], focal_length=focal_length,
        mesh_base_color=color, scene_bg_color=(1, 1, 1), is_right=1,
    )
    base = img_rgb_u8.astype(np.float32) / 255.0
    out  = base * (1 - rgba[:, :, 3:]) + rgba[:, :, :3] * rgba[:, :, 3:]
    return (out * 255.0).astype(np.uint8)


def re_pose(model, theta_rotmat, betas, device):
    th = torch.from_numpy(theta_rotmat).float().to(device)
    bt = torch.from_numpy(betas).float().to(device)
    if bt.ndim == 1:
        bt = bt.unsqueeze(0).expand(th.shape[0], -1)
    out = model.mano(global_orient=th[:, [0]], hand_pose=th[:, 1:], betas=bt, pose2rot=False)
    return out.vertices.detach().cpu().numpy()


def realign(v_new, v_ref):
    """Match centroid so only shape changes, not global position."""
    return v_new - v_new.mean(1, keepdims=True) + v_ref.mean(1, keepdims=True)


def build_frame_to_chunk(seq):
    """frame_idx -> (chunk_path, t_index_in_chunk). Built by scanning once."""
    mapping = {}
    for p in sorted(CHUNKS_ROOT.glob('chunk_*.npz')):
        try:
            d = np.load(p, allow_pickle=True)
            imgs = d['imgname'].tolist() if 'imgname' in d.files else []
        except Exception:
            continue
        for t, nm in enumerate(imgs):
            nm = str(nm)
            if nm.startswith(f'{seq}/'):
                m = re.search(r'(\d+)\.(?:png|jpg)$', nm)
                if m:
                    mapping[int(m.group(1))] = (p, t)
    return mapping


def main():
    args = parse_args()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    print('Loading params NPZs')
    ours   = dict(np.load(args.ours_npz))
    haptic = dict(np.load(args.haptic_npz))

    print('Loading model (for MANO + renderer)')
    model, model_cfg = load_hamer(args.checkpoint)
    model = model.to(device).eval()
    renderer = Renderer(model_cfg, faces=model.mano.faces)

    # ---- Subset to [start, end) ------------------------------------------
    rng = np.arange(args.start, args.end)
    o_idx = {int(f): i for i, f in enumerate(ours['frame_idx'])}
    h_idx = {int(f): i for i, f in enumerate(haptic['frame_idx'])}
    frames = [f for f in rng if int(f) in o_idx and int(f) in h_idx]
    print(f'Common frames in range: {len(frames)}')

    sel_o = [o_idx[int(f)] for f in frames]
    sel_h = [h_idx[int(f)] for f in frames]

    # ---- Compute median β across the ENTIRE saved range (not just the slice)
    ours_beta_med = np.median(ours['betas'], axis=0)
    haptic_beta_med = np.median(haptic['betas'], axis=0)
    print(f'Ours   β median: {ours_beta_med.round(3)} | σ/dim={ours["betas"].std(0).round(3)}')
    print(f'HaPTIC β median: {haptic_beta_med.round(3)} | σ/dim={haptic["betas"].std(0).round(3)}')

    # ---- Pre-compute re-posed verts for both regimes ---------------------
    T = len(frames)
    ours_theta   = ours['theta_rotmat'][sel_o]
    ours_beta    = ours['betas'][sel_o]
    haptic_theta = haptic['theta_rotmat'][sel_h]
    haptic_beta  = haptic['betas'][sel_h]

    print('Re-posing meshes...')
    ours_v_per = re_pose(model, ours_theta, ours_beta, device)
    ours_v_med = re_pose(model, ours_theta, np.broadcast_to(ours_beta_med,   (T, 10)).copy(), device)
    ours_v_med = realign(ours_v_med, ours_v_per)
    hap_v_per  = re_pose(model, haptic_theta, haptic_beta, device)
    hap_v_med  = re_pose(model, haptic_theta, np.broadcast_to(haptic_beta_med, (T, 10)).copy(), device)
    hap_v_med  = realign(hap_v_med, hap_v_per)

    # ---- Build chunk lookup once -----------------------------------------
    print('Scanning chunk index for SM1')
    f2chunk = build_frame_to_chunk(args.seq)

    # ---- Video writer ----------------------------------------------------
    tile = args.tile_size
    header = 32
    n_cols = 5
    canvas_w = tile * n_cols
    canvas_h = tile + header

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    proc = subprocess.Popen([
        ffmpeg, '-y', '-loglevel', 'warning',
        '-f', 'rawvideo', '-vcodec', 'rawvideo',
        '-s', f'{canvas_w}x{canvas_h}', '-pix_fmt', 'rgb24',
        '-r', str(args.fps), '-i', '-',
        '-an', '-vcodec', 'libx264', '-pix_fmt', 'yuv420p',
        '-crf', '20', args.out,
    ], stdin=subprocess.PIPE)

    rgb_dir = Path(args.rgb_root) / args.seq / 'rgb'
    meta_dir = Path(args.rgb_root) / args.seq / 'meta'
    font = cv2.FONT_HERSHEY_SIMPLEX

    chunk_cache = {}  # path -> loaded dict (small enough for ~100 frames)

    for i, f in enumerate(frames):
        # ---- Column 0: RGB cropped around hand --------------------------
        img_bgr = cv2.imread(str(rgb_dir / f'{int(f):04d}.png'))
        img_rgb = img_bgr[:, :, ::-1]
        with open(meta_dir / f'{int(f):04d}.pkl', 'rb') as fp:
            meta = pickle.load(fp, encoding='latin1')
        bb = meta['handBoundingBox']
        rgb_tile = crop_to_hand(img_rgb, bb, tile)

        # ---- Columns 1-2: Ours per-frame and median β on full RGB -------
        i_o = sel_o[i]
        cam_t = ours['pred_cam_t_full'][i_o]
        foc   = float(ours['focal_full'][i_o])
        ov1 = render_overlay_on(img_rgb, ours_v_per[i], cam_t, foc, LIGHT_BLUE, renderer)
        ov2 = render_overlay_on(img_rgb, ours_v_med[i], cam_t, foc, LIGHT_RED,  renderer)
        ours_per_tile = crop_to_hand(ov1, bb, tile)
        ours_med_tile = crop_to_hand(ov2, bb, tile)

        # ---- Columns 3-4: HaPTIC pair on its 256x256 input crop ---------
        cp, t_idx = f2chunk[int(f)]
        if cp not in chunk_cache:
            if len(chunk_cache) > 8:
                chunk_cache.clear()  # bound memory
            chunk_cache[cp] = np.load(cp, allow_pickle=True)
        ch = chunk_cache[cp]
        crop_normed = ch['img'][t_idx]                       # (3,256,256) float
        crop_01 = crop_normed * IMG_STD + IMG_MEAN           # (3,256,256) in [0,1]
        crop_u8 = (np.clip(crop_01, 0, 1).transpose(1, 2, 0) * 255).astype(np.uint8)
        # focal in 256-pixel units; cam_t in same convention
        hap_cam_t = haptic['pred_cam_t'][sel_h[i]]
        hap_focal = float(haptic['focal'][sel_h[i], 0])
        ov3 = render_overlay_on(crop_u8, hap_v_per[i], hap_cam_t, hap_focal, LIGHT_GREEN, renderer)
        ov4 = render_overlay_on(crop_u8, hap_v_med[i], hap_cam_t, hap_focal, LIGHT_ORANGE, renderer)
        hap_per_tile = cv2.resize(ov3, (tile, tile))
        hap_med_tile = cv2.resize(ov4, (tile, tile))

        # ---- Compose 5-column canvas ------------------------------------
        canvas = np.full((canvas_h, canvas_w, 3), 245, dtype=np.uint8)
        cols = [
            (rgb_tile,      'RGB'),
            (ours_per_tile, 'Ours: per-frame β'),
            (ours_med_tile, 'Ours: median β'),
            (hap_per_tile,  'HaPTIC: per-frame β'),
            (hap_med_tile,  'HaPTIC: median β'),
        ]
        for c, (tile_img, label) in enumerate(cols):
            x0 = c * tile
            canvas[header:header + tile, x0:x0 + tile] = tile_img
            cv2.putText(canvas, label, (x0 + 6, 22), font, 0.55, (20, 20, 20), 1, cv2.LINE_AA)
            if c > 0:
                canvas[:, x0 - 1:x0 + 1] = 200
        cv2.putText(canvas, f'{args.seq} frame {int(f)}  ({i+1}/{T})',
                    (canvas_w - 230, 22), font, 0.5, (60, 60, 60), 1, cv2.LINE_AA)
        proc.stdin.write(canvas.tobytes())
        if i % 20 == 0:
            print(f'  rendered {i+1}/{T}')

    proc.stdin.close()
    proc.wait()
    print(f'Wrote {args.out}  ({os.path.getsize(args.out)/1e6:.1f} MB)')


if __name__ == '__main__':
    main()
