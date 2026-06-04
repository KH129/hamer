"""Render side-by-side MANO mesh videos for chunk-size sweep comparison.

For a chosen HO3D-VAL sequence, loads predicted vertices from each config's
pred.json and renders the meshes from a fixed camera, side-by-side.

Adds per-frame metric overlay (PA-MPJPE, Accel-Err) and marks W=128 boundaries.
Encodes the result to mp4 using imageio-ffmpeg.
"""
import argparse
import json
import os
import pickle
import subprocess
from pathlib import Path

os.environ.setdefault('PYOPENGL_PLATFORM', 'egl')

import numpy as np
import pyrender
import trimesh
import cv2
import imageio_ffmpeg


def load_seq_groups(eval_txt):
    lines = [l.strip() for l in open(eval_txt) if l.strip()]
    groups = {}
    last_seq, start = None, 0
    for i, l in enumerate(lines):
        seq = l.split('/')[0]
        if seq != last_seq:
            if last_seq is not None:
                groups[last_seq] = (start, i)
            start = i
            last_seq = seq
    groups[last_seq] = (start, len(lines))
    return groups


def pa_align(pred, gt):
    pred = np.asarray(pred, dtype=np.float64)
    gt = np.asarray(gt, dtype=np.float64)
    pc = pred - pred.mean(0, keepdims=True)
    gc = gt - gt.mean(0, keepdims=True)
    H = pc.T @ gc
    U, _, Vt = np.linalg.svd(H)
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    D = np.diag([1, 1, d])
    R = Vt.T @ D @ U.T
    var_p = (pc * pc).sum()
    s = 1.0 if var_p < 1e-12 else (np.trace(D @ np.diag(np.linalg.svd(H, compute_uv=False))) / var_p)
    t = gt.mean(0) - s * (R @ pred.mean(0))
    return s * (pred @ R.T) + t


def per_frame_pa_mpjpe(pred, gt):
    out = np.zeros(pred.shape[0])
    for t in range(pred.shape[0]):
        a = pa_align(pred[t], gt[t])
        out[t] = np.linalg.norm(a - gt[t], axis=-1).mean() * 1000.0
    return out


def per_frame_accel_mag(pred, gt=None):
    """||accel|| per frame (mm/frame^2). If gt provided, PA-align each frame to GT
    first — removes coordinate-frame and global-rotation differences so methods
    in different conventions (camera-frame vs hand-canonical-frame) compare fairly."""
    if gt is not None:
        p = np.stack([pa_align(pred[t], gt[t]) for t in range(pred.shape[0])], axis=0)
    else:
        p = pred - pred[:, 0:1, :]
    pa = p[:-2] - 2 * p[1:-1] + p[2:]
    out = np.zeros(p.shape[0])
    out[1:-1] = np.linalg.norm(pa, axis=-1).mean(axis=-1) * 1000.0
    return out


def make_renderer(width, height):
    return pyrender.OffscreenRenderer(width, height)


def render_mesh(renderer, verts, faces, cam_pose, color=(0.65, 0.74, 0.85, 1.0)):
    """Render a single mesh on a transparent background."""
    scene = pyrender.Scene(bg_color=[0, 0, 0, 0], ambient_light=[0.25, 0.25, 0.25])

    tri = trimesh.Trimesh(vertices=verts, faces=faces, process=False)
    rot = trimesh.transformations.rotation_matrix(np.pi, [1, 0, 0])
    tri.apply_transform(rot)
    material = pyrender.MetallicRoughnessMaterial(
        metallicFactor=0.1, roughnessFactor=0.7,
        baseColorFactor=color, alphaMode='OPAQUE',
    )
    mesh = pyrender.Mesh.from_trimesh(tri, material=material)
    scene.add(mesh)

    camera = pyrender.PerspectiveCamera(yfov=np.pi / 3.5, aspectRatio=1.0)
    scene.add(camera, pose=cam_pose)

    for light_pos in [[1, 1, 2], [-1, 1, 2], [0, -1, 2]]:
        light = pyrender.DirectionalLight(color=np.ones(3), intensity=2.5)
        lp = np.eye(4); lp[:3, 3] = light_pos
        scene.add(light, pose=lp)

    color_img, _ = renderer.render(scene, flags=pyrender.RenderFlags.RGBA)
    return color_img  # (H, W, 4) uint8


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--gt-xyz', default='/datadisk/t-zeyihuang/mercury-t-zeyihuang2/data/ho3d_gt/evaluation_xyz.json')
    ap.add_argument('--eval-txt', default='/datadisk/t-zeyihuang/mercury-t-zeyihuang2/data/ho3d_gt/evaluation.txt')
    ap.add_argument('--bench-root', default='/datadisk/t-zeyihuang/mercury-t-zeyihuang2/bench')
    ap.add_argument('--mano-pkl', default='/datadisk/t-zeyihuang/hamer_clean/_DATA/data/mano/MANO_RIGHT.pkl')
    ap.add_argument('--rgb-root', default='/datadisk/t-zeyihuang/mercury-t-zeyihuang2/data/HO3D/HO3D/evaluation')
    ap.add_argument('--gt-verts', default='/datadisk/t-zeyihuang/mercury-t-zeyihuang2/data/ho3d_gt/evaluation_verts.json')
    ap.add_argument('--seq', default='SM1')
    ap.add_argument('--start', type=int, default=200)
    ap.add_argument('--end', type=int, default=320)  # 120 frames straddling boundary 256
    ap.add_argument('--step', default='step30000')
    ap.add_argument('--tile-size', type=int, default=320)
    ap.add_argument('--fps', type=int, default=15)
    ap.add_argument('--out', default='/datadisk/t-zeyihuang/hamer_clean/viz_out/sidebyside_boundary_fix_SM1.mp4')
    args = ap.parse_args()

    # Boundary-fix A/B (phase 1). All from exp_h7_w128_4g_acc2_from10k step30000.
    # (label, exp_dir, step_dir, color)
    # _sfalse_reset = chunked, cache reset every W frames (OLD, broken).
    # _sfalse_carry = chunked, cache carried across windows + PE clamped (FIX).
    # _strue        = single streaming pass over whole video (gold-standard ref).
    configs = [
        ('OLD: reset/window', 'exp_h7_w128_4g_acc2_from10k', f'{args.step}_wautocauto_sfalse_reset', (0.85, 0.30, 0.30, 1)),
        ('NEW: carry+clamp',  'exp_h7_w128_4g_acc2_from10k', f'{args.step}_wautocauto_sfalse_carry', (0.30, 0.55, 0.85, 1)),
        ('REF: streaming',    'exp_h7_w128_4g_acc2_from10k', f'{args.step}_wautocauto_strue',        (0.35, 0.75, 0.40, 1)),
    ]

    with open(args.mano_pkl, 'rb') as f:
        mano = pickle.load(f, encoding='latin1')
    faces = np.array(mano['f'], dtype=np.int32)

    groups = load_seq_groups(args.eval_txt)
    s, e = groups[args.seq]
    end = min(args.end, e - s)
    start = args.start
    T_sub = end - start
    print(f'Sequence {args.seq}: rendering frames [{start},{end}) of {e-s}, T={T_sub}')

    # Load GT joints + verts for the slice
    with open(args.gt_xyz) as f:
        gt_joints = np.array(json.load(f))[s:e]
    print('Loading GT verts...')
    with open(args.gt_verts) as f:
        gt_verts_full = np.array(json.load(f))[s:e]

    # HO3D verts are in OpenGL-style camera coords (Y-up, Z back).
    # Predictions are in PyTorch3D-style frame. Flip Y/Z signs on GT for
    # consistent rendering orientation after wrist-centering.
    flip_yz = np.array([[1, 0, 0], [0, -1, 0], [0, 0, -1]], dtype=np.float64)
    gt_verts_full = gt_verts_full @ flip_yz.T
    gt_joints_for_center = gt_joints @ flip_yz.T

    # GT row "reference" — record as a pseudo-result with GT verts/joints
    gt_row = {
        'label': 'GT',
        'color': (0.55, 0.55, 0.55, 1.0),
        'verts': gt_verts_full,
        'joints': gt_joints_for_center,
        'pa_err': np.zeros(gt_verts_full.shape[0]),  # not displayed
        'accel': per_frame_accel_mag(gt_joints_for_center, gt=gt_joints_for_center),
        'is_gt': True,
    }

    # Load each config's verts + joints for the requested slice
    results = []
    for label, exp_dir, step_dir, color in configs:
        p = Path(args.bench_root) / exp_dir / step_dir / 'pred.json'
        if not p.exists():
            print(f'SKIP {label}: missing {p}')
            continue
        print(f'Loading {label}...')
        with open(p) as f:
            pj = json.load(f)
        pj_joints = np.array(pj[0])[s:e]      # full seq for accel
        pj_verts  = np.array(pj[1])[s:e]      # full seq for centering consistency
        # Compute per-frame metrics on the FULL sequence (so accel uses correct neighbors)
        pa_err = per_frame_pa_mpjpe(pj_joints, gt_joints)
        ac_mag = per_frame_accel_mag(pj_joints, gt=gt_joints)
        results.append({
            'label': label, 'color': color,
            'verts': pj_verts, 'joints': pj_joints,
            'pa_err': pa_err, 'accel': ac_mag,
            'is_gt': False,
        })

    # Insert GT row right after RGB, before predictions
    results.insert(0, gt_row)

    # RGB column is column index 0; GT is column index 1; preds follow.
    n_cols = 1 + len(results)  # +1 for the RGB column
    tile = args.tile_size
    header = 40  # per-tile text header
    footer = 60  # bottom area for shared metric strip
    canvas_w = tile * n_cols
    canvas_h = tile + header + footer

    renderer = make_renderer(tile, tile)

    # Fixed camera pose: look at origin from +Z direction
    cam_pose = np.eye(4)
    cam_pose[:3, 3] = [0, 0, 0.45]

    # ffmpeg writer
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    proc = subprocess.Popen([
        ffmpeg, '-y',
        '-f', 'rawvideo', '-vcodec', 'rawvideo',
        '-s', f'{canvas_w}x{canvas_h}', '-pix_fmt', 'rgb24',
        '-r', str(args.fps), '-i', '-',
        '-an', '-vcodec', 'libx264', '-pix_fmt', 'yuv420p',
        '-crf', '20', args.out,
    ], stdin=subprocess.PIPE)

    font = cv2.FONT_HERSHEY_SIMPLEX

    rgb_dir = Path(args.rgb_root) / args.seq / 'rgb'

    for t_local in range(T_sub):
        t_global = start + t_local
        canvas = np.full((canvas_h, canvas_w, 3), 245, dtype=np.uint8)

        # --- Column 0: RGB image (with hand bbox crop) ---
        rgb_path = rgb_dir / f'{t_global:04d}.png'
        if rgb_path.exists():
            img_bgr = cv2.imread(str(rgb_path))
            if img_bgr is not None:
                img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
                # Crop around hand using meta bbox if available
                meta_path = Path(args.rgb_root) / args.seq / 'meta' / f'{t_global:04d}.pkl'
                if meta_path.exists():
                    try:
                        with open(meta_path, 'rb') as f:
                            meta = pickle.load(f, encoding='latin1')
                        bb = meta.get('handBoundingBox', None)
                        if bb is not None and len(bb) == 4:
                            x1, y1, x2, y2 = [int(v) for v in bb]
                            cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
                            size = int(max(x2 - x1, y2 - y1) * 1.5)
                            half = size // 2
                            H, W = img_rgb.shape[:2]
                            x1c = max(0, cx - half); x2c = min(W, cx + half)
                            y1c = max(0, cy - half); y2c = min(H, cy + half)
                            crop = img_rgb[y1c:y2c, x1c:x2c]
                            if crop.size > 0:
                                img_rgb = crop
                    except Exception:
                        pass
                img_resized = cv2.resize(img_rgb, (tile, tile))
                canvas[header:header + tile, 0:tile] = img_resized
        cv2.putText(canvas, 'RGB (input)', (8, 18), font, 0.55, (20, 20, 20), 1, cv2.LINE_AA)
        cv2.putText(canvas, f'frame {t_global}', (8, 35), font, 0.45, (60, 60, 60), 1, cv2.LINE_AA)

        # --- Columns 1..N: GT + each prediction ---
        for k, r in enumerate(results):
            verts = r['verts'][t_global].astype(np.float64)
            wrist = r['joints'][t_global, 0]
            v_centered = verts - wrist[None, :]
            img = render_mesh(renderer, v_centered, faces, cam_pose, color=r['color'])
            rgb = img[:, :, :3]
            col = k + 1
            x0 = col * tile
            canvas[header:header + tile, x0:x0 + tile] = rgb

            cv2.putText(canvas, r['label'], (x0 + 8, 18), font, 0.55, (20, 20, 20), 1, cv2.LINE_AA)
            if r.get('is_gt'):
                cv2.putText(canvas, '(reference mesh)', (x0 + 8, 35),
                            font, 0.45, (60, 60, 60), 1, cv2.LINE_AA)
            else:
                cv2.putText(canvas,
                            f"PA-MPJPE={r['pa_err'][t_global]:.1f} mm   |accel|={r['accel'][t_global]:.1f}",
                            (x0 + 8, 35), font, 0.45, (60, 60, 60), 1, cv2.LINE_AA)

            # Mark W=128 eval-window boundary frames on prediction columns only
            boundaries = set([128, 256, 384, 512, 640, 768])
            if t_global in boundaries and 'W=128' in r['label']:
                cv2.rectangle(canvas, (x0, header), (x0 + tile - 1, header + tile - 1),
                              (220, 20, 20), 4)
                cv2.putText(canvas, 'W=128 boundary',
                            (x0 + 8, header + tile - 10), font, 0.55,
                            (220, 20, 20), 2, cv2.LINE_AA)

            if col > 0:
                canvas[:, x0 - 1:x0 + 1] = 200

        # Footer: global info
        seq_label = f'{args.seq}  frame {t_global}  (rendering [{start},{end}))'
        cv2.putText(canvas, seq_label,
                    (10, canvas_h - 30), font, 0.6, (30, 30, 30), 1, cv2.LINE_AA)
        cv2.putText(canvas,
                    'Step 30K  |  Camera locked to wrist  |  Red border = W=128 eval-window boundary',
                    (10, canvas_h - 10), font, 0.45, (90, 90, 90), 1, cv2.LINE_AA)

        proc.stdin.write(canvas.tobytes())
        if t_local % 30 == 0:
            print(f'  frame {t_local}/{T_sub}')

    proc.stdin.close()
    proc.wait()
    renderer.delete()
    print(f'\nWrote {args.out}')
    print(f'Size: {os.path.getsize(args.out) / 1e6:.1f} MB')


if __name__ == '__main__':
    main()
