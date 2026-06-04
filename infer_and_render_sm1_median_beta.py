"""
Option 1 — visual effect of replacing per-frame β with a single video-level
median β on actual mesh predictions (overlaid on RGB).

Pipeline:
  1. Run H7-step30k single-frame inference on SM1 frames using the bbox from
     each frame's meta.pkl, saving θ (rotmat), β, cam_t per frame.
  2. Compute median β across all frames.
  3. For each frame, render TWO meshes onto the full RGB image:
       - per-frame β prediction
       - median-β prediction (same θ, same cam_t, β := median)
  4. Write side-by-side video: RGB | per-frame β | median β.

Output: viz_out/sidebyside_median_beta_overlay_SM1.mp4
"""
import argparse
import os
import pickle
import subprocess
from pathlib import Path

import cv2
import imageio_ffmpeg
import numpy as np
import torch

from hamer.datasets.vitdet_dataset import ViTDetDataset, DEFAULT_MEAN, DEFAULT_STD
from hamer.models import load_hamer
from hamer.utils import recursive_to
from hamer.utils.renderer import Renderer, cam_crop_to_full

LIGHT_BLUE = (0.65098039, 0.74117647, 0.85882353)
LIGHT_RED  = (0.85, 0.55, 0.45)


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument('--checkpoint', default=(
        '/datadisk/t-zeyihuang/mercury-t-zeyihuang2/exp_h7_w128_4g_acc2_from10k/'
        'checkpoints/epoch=0-step=30000.ckpt'))
    ap.add_argument('--rgb-root', default='/datadisk/t-zeyihuang/mercury-t-zeyihuang2/data/HO3D/HO3D/evaluation')
    ap.add_argument('--seq', default='SM1')
    ap.add_argument('--start', type=int, default=200)
    ap.add_argument('--end', type=int, default=320)
    ap.add_argument('--out-video', default='/datadisk/t-zeyihuang/hamer_clean/viz_out/sidebyside_median_beta_overlay_SM1.mp4')
    ap.add_argument('--out-npz',   default='/datadisk/t-zeyihuang/hamer_clean/viz_out/h7_sm1_full_params.npz')
    ap.add_argument('--fps', type=int, default=15)
    ap.add_argument('--tile-size', type=int, default=420)
    ap.add_argument('--reuse-npz', action='store_true',
                    help='Skip inference if --out-npz exists.')
    return ap.parse_args()


def load_bboxes(rgb_root, seq, start, end):
    """Return list of (frame_idx, bbox xyxy) using meta.pkl handBoundingBox."""
    out = []
    meta_dir = Path(rgb_root) / seq / 'meta'
    for t in range(start, end):
        p = meta_dir / f'{t:04d}.pkl'
        if not p.exists():
            continue
        with open(p, 'rb') as f:
            meta = pickle.load(f, encoding='latin1')
        bb = meta.get('handBoundingBox', None)
        if bb is None or len(bb) != 4:
            continue
        x1, y1, x2, y2 = [float(v) for v in bb]
        out.append((t, np.array([x1, y1, x2, y2], dtype=np.float32)))
    return out


def run_inference(args, device):
    print(f'Loading checkpoint {args.checkpoint}')
    model, model_cfg = load_hamer(args.checkpoint)
    model = model.to(device).eval()

    frame_data = load_bboxes(args.rgb_root, args.seq, args.start, args.end)
    print(f'{len(frame_data)} frames to process')

    rgb_dir = Path(args.rgb_root) / args.seq / 'rgb'

    out_theta_full = []   # (T, 16, 3, 3) global_orient[0] + hand_pose[15]
    out_betas = []        # (T, 10)
    out_cam = []          # (T, 3)
    out_cam_t = []        # (T, 3) in CROP frame
    out_cam_t_full = []   # (T, 3) in FULL-IMAGE frame
    out_box_center = []   # (T, 2)
    out_box_size = []     # (T,)
    out_img_size = []     # (T, 2)
    out_focal_full = []   # (T,) scalar scaled focal
    out_frame_idx = []
    out_pred_verts = []   # (T, 778, 3) in pred frame (centered around cam_t)

    for i, (t, bbox) in enumerate(frame_data):
        rgb_path = rgb_dir / f'{t:04d}.png'
        img_cv2 = cv2.imread(str(rgb_path))
        if img_cv2 is None:
            print(f'  WARN: missing {rgb_path}')
            continue
        boxes = bbox[None, :]
        right = np.array([1], dtype=np.int32)
        ds = ViTDetDataset(model_cfg, img_cv2, boxes, right, rescale_factor=2.0)
        batch = torch.utils.data.default_collate([ds[0]])
        batch = recursive_to(batch, device)
        with torch.no_grad():
            out = model(batch)
        # MANO params (rotmat form, pose2rot=False compatible)
        global_orient = out['pred_mano_params']['global_orient'][0].cpu().numpy()  # (1,3,3)
        hand_pose     = out['pred_mano_params']['hand_pose'][0].cpu().numpy()      # (15,3,3)
        betas         = out['pred_mano_params']['betas'][0].cpu().numpy()          # (10,)
        pred_cam      = out['pred_cam'][0].cpu().numpy()                           # (3,)
        pred_cam_t    = out['pred_cam_t'][0].cpu().numpy()                         # (3,) in crop frame
        verts         = out['pred_vertices'][0].cpu().numpy()                      # (778,3)
        box_center    = batch['box_center'][0].float().cpu().numpy()               # (2,)
        box_size_v    = float(batch['box_size'][0].float().cpu().numpy())
        img_size      = batch['img_size'][0].float().cpu().numpy()                 # (2,) (W,H)
        scaled_focal  = model_cfg.EXTRA.FOCAL_LENGTH / model_cfg.MODEL.IMAGE_SIZE * float(img_size.max())
        cam_t_full = cam_crop_to_full(
            out['pred_cam'].float(),
            batch['box_center'].float(), batch['box_size'].float(),
            batch['img_size'].float(), scaled_focal,
        )[0].cpu().numpy()

        theta_full = np.concatenate([global_orient, hand_pose], axis=0)  # (16,3,3)
        out_theta_full.append(theta_full)
        out_betas.append(betas)
        out_cam.append(pred_cam)
        out_cam_t.append(pred_cam_t)
        out_cam_t_full.append(cam_t_full)
        out_box_center.append(box_center)
        out_box_size.append(box_size_v)
        out_img_size.append(img_size)
        out_focal_full.append(scaled_focal)
        out_frame_idx.append(t)
        out_pred_verts.append(verts)

        if i % 30 == 0:
            print(f'  inferred {i+1}/{len(frame_data)} (frame {t})  β[:3]={betas[:3]}')

    arrs = dict(
        frame_idx     = np.array(out_frame_idx, dtype=np.int32),
        theta_rotmat  = np.stack(out_theta_full).astype(np.float32),
        betas         = np.stack(out_betas).astype(np.float32),
        pred_cam      = np.stack(out_cam).astype(np.float32),
        pred_cam_t    = np.stack(out_cam_t).astype(np.float32),
        pred_cam_t_full = np.stack(out_cam_t_full).astype(np.float32),
        box_center    = np.stack(out_box_center).astype(np.float32),
        box_size      = np.array(out_box_size, dtype=np.float32),
        img_size      = np.stack(out_img_size).astype(np.float32),
        focal_full    = np.array(out_focal_full, dtype=np.float32),
        pred_vertices = np.stack(out_pred_verts).astype(np.float32),
    )
    os.makedirs(os.path.dirname(args.out_npz), exist_ok=True)
    np.savez(args.out_npz, **arrs)
    print(f'Saved {args.out_npz}  ({sum(a.nbytes for a in arrs.values())/1e6:.1f} MB)')
    return arrs, model, model_cfg


def re_pose_with_betas(model, theta_rotmat_np, betas_np, device):
    """Re-run MANO with given θ (rotmat) and β. Returns (T,778,3) vertices."""
    T = theta_rotmat_np.shape[0]
    th = torch.from_numpy(theta_rotmat_np).float().to(device)  # (T,16,3,3)
    bt = torch.from_numpy(betas_np).float().to(device)         # (T,10) or (10,) broadcast
    if bt.ndim == 1:
        bt = bt.unsqueeze(0).expand(T, -1)
    mano_out = model.mano(
        global_orient=th[:, [0]], hand_pose=th[:, 1:],
        betas=bt, pose2rot=False,
    )
    return mano_out.vertices.detach().cpu().numpy()  # (T,778,3)


def realign_to_predicted(new_verts, pred_verts):
    """Realign re-posed mesh so its wrist matches the predicted mesh's wrist
    (frame 0 of MANO joints is the wrist). This way, replacing β only changes
    shape, not the global position the renderer places the hand at."""
    # Use vertex centroid alignment instead of wrist: simpler, no joints saved.
    # But to keep the comparison fair we re-anchor by the wrist joint index in MANO.
    # MANO 'joints' has wrist at idx 0. We can recover it by the MANO formula:
    # for now, anchor by the mean — sufficient for visualizing shape diff.
    src_anchor = pred_verts.mean(axis=1, keepdims=True)
    new_anchor = new_verts.mean(axis=1, keepdims=True)
    return new_verts - new_anchor + src_anchor


def render_overlay(renderer, img_cv2, verts, cam_t, focal_length, color):
    """Render mesh overlaid on the full RGB image."""
    H, W = img_cv2.shape[:2]
    cam_view = renderer.render_rgba(
        verts, cam_t=cam_t,
        render_res=[W, H], focal_length=focal_length,
        mesh_base_color=color, scene_bg_color=(1, 1, 1),
        is_right=1,
    )
    input_img = img_cv2.astype(np.float32)[:, :, ::-1] / 255.0
    overlay = input_img * (1 - cam_view[:, :, 3:]) + cam_view[:, :, :3] * cam_view[:, :, 3:]
    return (overlay * 255.0).astype(np.uint8)


def crop_to_hand(rgb_full, bbox, target):
    """Crop a square region around bbox center, pad if needed, resize to target."""
    x1, y1, x2, y2 = bbox
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    size = max(x2 - x1, y2 - y1) * 1.8
    H, W = rgb_full.shape[:2]
    x1c = int(round(cx - size / 2)); x2c = int(round(cx + size / 2))
    y1c = int(round(cy - size / 2)); y2c = int(round(cy + size / 2))
    pad_l = max(0, -x1c); pad_t = max(0, -y1c)
    pad_r = max(0, x2c - W); pad_b = max(0, y2c - H)
    if max(pad_l, pad_t, pad_r, pad_b) > 0:
        rgb_full = cv2.copyMakeBorder(rgb_full, pad_t, pad_b, pad_l, pad_r,
                                      cv2.BORDER_CONSTANT, value=(255, 255, 255))
        x1c += pad_l; x2c += pad_l; y1c += pad_t; y2c += pad_t
    crop = rgb_full[y1c:y2c, x1c:x2c]
    return cv2.resize(crop, (target, target))


def render_video(args, arrs, model, model_cfg, device):
    renderer = Renderer(model_cfg, faces=model.mano.faces)

    theta = arrs['theta_rotmat']                  # (T,16,3,3)
    betas_per = arrs['betas']                     # (T,10)
    cam_t_full = arrs['pred_cam_t_full']          # (T,3)
    focal = arrs['focal_full']                    # (T,)
    frame_idx = arrs['frame_idx']                 # (T,)
    pred_verts = arrs['pred_vertices']            # (T,778,3) — in crop frame

    T = theta.shape[0]
    betas_med = np.median(betas_per, axis=0)       # (10,)
    print(f'β statistics:  median = {betas_med.round(3)}')
    print(f'                σ/dim = {betas_per.std(0).round(3)}')

    # Recompute vertices for both β regimes from the SAME θ (the model's pred):
    # - "per-frame" should equal pred_verts (sanity check)
    # - "median"   gives the visual effect we want
    v_per = re_pose_with_betas(model, theta, betas_per, device)
    v_med = re_pose_with_betas(model, theta, np.broadcast_to(betas_med, (T, 10)).copy(), device)
    # Re-anchor v_med to v_per's wrist so only SHAPE changes, not position.
    v_med = realign_to_predicted(v_med, v_per)

    tile = args.tile_size
    header = 32
    canvas_w = tile * 3
    canvas_h = tile + header

    os.makedirs(os.path.dirname(args.out_video), exist_ok=True)
    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    proc = subprocess.Popen([
        ffmpeg, '-y', '-loglevel', 'warning',
        '-f', 'rawvideo', '-vcodec', 'rawvideo',
        '-s', f'{canvas_w}x{canvas_h}', '-pix_fmt', 'rgb24',
        '-r', str(args.fps), '-i', '-',
        '-an', '-vcodec', 'libx264', '-pix_fmt', 'yuv420p',
        '-crf', '20', args.out_video,
    ], stdin=subprocess.PIPE)

    rgb_dir = Path(args.rgb_root) / args.seq / 'rgb'
    meta_dir = Path(args.rgb_root) / args.seq / 'meta'
    font = cv2.FONT_HERSHEY_SIMPLEX

    for t_i, t_global in enumerate(frame_idx):
        rgb_path = rgb_dir / f'{int(t_global):04d}.png'
        img_cv2 = cv2.imread(str(rgb_path))
        if img_cv2 is None:
            continue
        # Use crop frame's vertices (centered around pred_cam_t) for overlay.
        # We render onto the full image using pred_cam_t_full + scaled focal.
        ov_per = render_overlay(renderer, img_cv2, v_per[t_i], cam_t_full[t_i],
                                focal[t_i], LIGHT_BLUE)
        ov_med = render_overlay(renderer, img_cv2, v_med[t_i], cam_t_full[t_i],
                                focal[t_i], LIGHT_RED)
        # crop all three to hand bbox for visual focus
        with open(meta_dir / f'{int(t_global):04d}.pkl', 'rb') as f:
            meta = pickle.load(f, encoding='latin1')
        bb = meta['handBoundingBox']

        rgb_crop = crop_to_hand(img_cv2[:, :, ::-1], bb, tile)
        per_crop = crop_to_hand(ov_per, bb, tile)
        med_crop = crop_to_hand(ov_med, bb, tile)

        canvas = np.full((canvas_h, canvas_w, 3), 245, dtype=np.uint8)
        for col, tile_img, label in [
            (0, rgb_crop, 'RGB (input)'),
            (1, per_crop, 'per-frame β (current model)'),
            (2, med_crop, 'median β (option 1 fix)'),
        ]:
            x0 = col * tile
            canvas[header:header + tile, x0:x0 + tile] = tile_img
            cv2.putText(canvas, label, (x0 + 8, 22), font, 0.6, (20, 20, 20), 1, cv2.LINE_AA)
            if col > 0:
                canvas[:, x0 - 1:x0 + 1] = 200
        cv2.putText(canvas, f'{args.seq} frame {int(t_global)}  ({t_i+1}/{T})',
                    (canvas_w - 230, 22), font, 0.5, (60, 60, 60), 1, cv2.LINE_AA)

        proc.stdin.write(canvas.tobytes())
        if t_i % 30 == 0:
            print(f'  rendered {t_i+1}/{T}')

    proc.stdin.close()
    proc.wait()
    print(f'Wrote {args.out_video}  ({os.path.getsize(args.out_video)/1e6:.1f} MB)')


def main():
    args = parse_args()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    if args.reuse_npz and os.path.exists(args.out_npz):
        print(f'Reusing {args.out_npz}')
        arrs = dict(np.load(args.out_npz))
        # Still need model for re-posing
        model, model_cfg = load_hamer(args.checkpoint)
        model = model.to(device).eval()
    else:
        arrs, model, model_cfg = run_inference(args, device)

    render_video(args, arrs, model, model_cfg, device)


if __name__ == '__main__':
    main()
