"""5-column comparison video on SM1: RGB | H7 | H8 (sink-4) | H10 (global β) | HaPTIC.

Each method column shows the per-frame predicted MANO mesh overlaid on the RGB
(for ours) or on the HaPTIC 256×256 crop (for HaPTIC). Same camera convention
as render_pair_with_haptic.py.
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

H7_COLOR     = (0.65, 0.74, 0.86)  # blue
H8_COLOR     = (0.95, 0.65, 0.20)  # orange
H10_COLOR    = (0.40, 0.75, 0.45)  # green
HAPTIC_COLOR = (0.85, 0.55, 0.45)  # red-ish

CHUNKS_ROOT = Path("/datadisk/t-zeyihuang/mercury-t-zeyihuang2/data/hamer_training_data/video_data/ho3d-val/chunked_data")
IMG_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)[:, None, None]
IMG_STD  = np.array([0.229, 0.224, 0.225], dtype=np.float32)[:, None, None]


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument('--h7-npz',     default='viz_out/h7_sm1_chunked_params.npz')
    ap.add_argument('--h8-npz',     default='viz_out/h8_sm1_chunked_params.npz')
    ap.add_argument('--h10-npz',    default='viz_out/h10_sm1_chunked_params.npz')
    ap.add_argument('--haptic-npz', default='viz_out/haptic_sm1_full_params.npz')
    ap.add_argument('--rgb-root',
        default='/datadisk/t-zeyihuang/mercury-t-zeyihuang2/data/HO3D/HO3D/evaluation')
    ap.add_argument('--seq', default='SM1')
    ap.add_argument('--start', type=int, default=200)
    ap.add_argument('--end',   type=int, default=320)
    ap.add_argument('--out', default='viz_out/sidebyside_H7_H8_H10_HaPTIC_SM1.mp4')
    ap.add_argument('--fps', type=int, default=15)
    ap.add_argument('--tile-size', type=int, default=380)
    ap.add_argument('--checkpoint',
        default='/datadisk/t-zeyihuang/mercury-t-zeyihuang2/exp_h7_w128_4g_acc2_from10k/checkpoints/epoch=0-step=30000.ckpt')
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


def build_frame_to_chunk(seq):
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

    print('Loading NPZs')
    h7  = dict(np.load(args.h7_npz))
    h8  = dict(np.load(args.h8_npz))
    h10 = dict(np.load(args.h10_npz))
    hap = dict(np.load(args.haptic_npz))

    print('Loading model (for MANO + renderer)')
    model, model_cfg = load_hamer(args.checkpoint)
    model = model.to(device).eval()
    renderer = Renderer(model_cfg, faces=model.mano.faces)

    rng = np.arange(args.start, args.end)
    h7_idx  = {int(f): i for i, f in enumerate(h7['frame_idx'])}
    h8_idx  = {int(f): i for i, f in enumerate(h8['frame_idx'])}
    h10_idx = {int(f): i for i, f in enumerate(h10['frame_idx'])}
    hap_idx = {int(f): i for i, f in enumerate(hap['frame_idx'])}
    frames = [f for f in rng if all(int(f) in d for d in (h7_idx, h8_idx, h10_idx, hap_idx))]
    print(f'Common frames: {len(frames)}')

    sel_h7  = [h7_idx[int(f)]  for f in frames]
    sel_h8  = [h8_idx[int(f)]  for f in frames]
    sel_h10 = [h10_idx[int(f)] for f in frames]
    sel_hap = [hap_idx[int(f)] for f in frames]
    T = len(frames)

    print(f'Pre-posing meshes (T={T})')
    h7_v   = re_pose(model, h7['theta_rotmat'][sel_h7],   h7['betas'][sel_h7],   device)
    h8_v   = re_pose(model, h8['theta_rotmat'][sel_h8],   h8['betas'][sel_h8],   device)
    h10_v  = re_pose(model, h10['theta_rotmat'][sel_h10], h10['betas'][sel_h10], device)
    hap_v  = re_pose(model, hap['theta_rotmat'][sel_hap], hap['betas'][sel_hap], device)

    print('Scanning chunk index for HaPTIC crops')
    f2chunk = build_frame_to_chunk(args.seq)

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
    chunk_cache = {}

    for i, f in enumerate(frames):
        img_bgr = cv2.imread(str(rgb_dir / f'{int(f):04d}.png'))
        img_rgb = img_bgr[:, :, ::-1]
        with open(meta_dir / f'{int(f):04d}.pkl', 'rb') as fp:
            meta = pickle.load(fp, encoding='latin1')
        bb = meta['handBoundingBox']
        rgb_tile = crop_to_hand(img_rgb, bb, tile)

        # Ours (H7/H8/H10): full-res overlay then crop
        def render_ours(npz, sel_i, verts, color):
            cam_t = npz['pred_cam_t_full'][sel_i]
            foc = float(npz['focal_full'][sel_i])
            ov = render_overlay_on(img_rgb, verts, cam_t, foc, color, renderer)
            return crop_to_hand(ov, bb, tile)

        h7_tile  = render_ours(h7,  sel_h7[i],  h7_v[i],  H7_COLOR)
        h8_tile  = render_ours(h8,  sel_h8[i],  h8_v[i],  H8_COLOR)
        h10_tile = render_ours(h10, sel_h10[i], h10_v[i], H10_COLOR)

        # HaPTIC: render on its 256×256 crop
        cp, t_idx = f2chunk[int(f)]
        if cp not in chunk_cache:
            if len(chunk_cache) > 8:
                chunk_cache.clear()
            chunk_cache[cp] = np.load(cp, allow_pickle=True)
        ch = chunk_cache[cp]
        crop_normed = ch['img'][t_idx]
        crop_01 = crop_normed * IMG_STD + IMG_MEAN
        crop_u8 = (np.clip(crop_01, 0, 1).transpose(1, 2, 0) * 255).astype(np.uint8)
        hap_cam_t = hap['pred_cam_t'][sel_hap[i]]
        hap_focal = float(hap['focal'][sel_hap[i], 0])
        ov = render_overlay_on(crop_u8, hap_v[i], hap_cam_t, hap_focal, HAPTIC_COLOR, renderer)
        hap_tile = cv2.resize(ov, (tile, tile))

        canvas = np.full((canvas_h, canvas_w, 3), 245, dtype=np.uint8)
        cols = [
            (rgb_tile, 'RGB'),
            (h7_tile,  'H7  (baseline)'),
            (h8_tile,  'H8  (+sink4)'),
            (h10_tile, 'H10 (global beta)'),
            (hap_tile, 'HaPTIC'),
        ]
        for c, (tile_img, label) in enumerate(cols):
            x0 = c * tile
            canvas[header:header + tile, x0:x0 + tile] = tile_img
            cv2.putText(canvas, label, (x0 + 6, 22), font, 0.55, (20, 20, 20), 1, cv2.LINE_AA)
            if c > 0:
                canvas[:, x0 - 1:x0 + 1] = 200
        cv2.putText(canvas, f'{args.seq} f{int(f)}  ({i+1}/{T})',
                    (canvas_w - 200, 22), font, 0.5, (60, 60, 60), 1, cv2.LINE_AA)
        proc.stdin.write(canvas.tobytes())
        if i % 20 == 0:
            print(f'  rendered {i+1}/{T}')

    proc.stdin.close()
    proc.wait()
    print(f'Wrote {args.out}  ({os.path.getsize(args.out)/1e6:.1f} MB)')


if __name__ == '__main__':
    main()
