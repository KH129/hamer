"""Option 1 (median-beta) validation.

Loads pre-computed per-frame MANO betas for SM1 from viz_out/betas_SM1.npz,
quantifies per-video shape drift (std of beta over T frames), and renders the
"canonical T-pose" for both per-frame beta and median beta — visualizing exactly
how much the predicted hand identity morphs across the video.

This is a quick local sanity check before any Azure re-eval. To measure the
*pose* impact of median-beta we'd need to re-run inference with shared beta
(would require new bench job to also save theta & cam per frame).
"""
import os
import numpy as np
import torch
import pickle
import subprocess
from pathlib import Path

os.environ.setdefault('PYOPENGL_PLATFORM', 'egl')
import pyrender
import trimesh
import cv2
import imageio_ffmpeg

REPO = Path('/datadisk/t-zeyihuang/hamer_clean')
MANO_PKL = REPO / '_DATA/data/mano/MANO_RIGHT.pkl'
NPZ = REPO / 'viz_out/betas_SM1.npz'
OUT_DIR = REPO / 'viz_out'


def mano_shape_blend(betas: np.ndarray, mano: dict) -> np.ndarray:
    """T-pose vertices given betas (no pose). V = v_template + shapedirs @ betas.

    betas: (..., 10) — first 10 PCA components.
    Returns (..., 778, 3).
    """
    v_template = np.array(mano['v_template'])           # (778, 3)
    shapedirs = np.array(mano['shapedirs'])[:, :, :betas.shape[-1]]  # (778, 3, 10)
    # einsum: V = v_template + shapedirs · betas
    bs = np.einsum('vsk,...k->...vs', shapedirs, betas)  # (..., 778, 3)
    return v_template + bs


def make_renderer(width, height):
    return pyrender.OffscreenRenderer(width, height)


def render_mesh(renderer, verts, faces, cam_pose, color=(0.65, 0.74, 0.85, 1.0)):
    mesh = trimesh.Trimesh(vertices=verts, faces=faces, process=False)
    mat = pyrender.MetallicRoughnessMaterial(baseColorFactor=color, metallicFactor=0.1, roughnessFactor=0.5)
    pyr_mesh = pyrender.Mesh.from_trimesh(mesh, material=mat, smooth=True)
    scene = pyrender.Scene(bg_color=(0.96, 0.96, 0.96, 1.0), ambient_light=(0.35, 0.35, 0.35))
    scene.add(pyr_mesh)
    cam = pyrender.PerspectiveCamera(yfov=np.pi / 3.5, aspectRatio=1.0)
    scene.add(cam, pose=cam_pose)
    light = pyrender.DirectionalLight(color=np.ones(3), intensity=2.0)
    scene.add(light, pose=cam_pose)
    color, _ = renderer.render(scene)
    return color


def main():
    print('Loading MANO...')
    with open(MANO_PKL, 'rb') as f:
        mano = pickle.load(f, encoding='latin1')
    faces = np.array(mano['f'], dtype=np.int32)

    print(f'Loading betas from {NPZ}...')
    npz = np.load(NPZ, allow_pickle=True)
    models = list(npz.keys())
    print(f'Models: {models}')

    # --- 1. Statistics: shape drift quantification --------------------------
    print('\n=== Per-video β statistics on SM1 (890 frames) ===')
    print(f'{"Model":<22} | {"σ(β) per dim":>14} | {"||β_t-median(β)||_2 mean":>26} | {"max":>8}')
    print('-' * 84)
    stats = {}
    for m in models:
        b = npz[m]  # (T, 10)
        med = np.median(b, axis=0)
        sigma_per_dim = b.std(axis=0).mean()
        dev = np.linalg.norm(b - med[None], axis=-1)
        stats[m] = {'beta': b, 'median': med, 'sigma_per_dim': sigma_per_dim,
                    'mean_dev': dev.mean(), 'max_dev': dev.max()}
        print(f'{m:<22} | {sigma_per_dim:>14.4f} | {dev.mean():>26.4f} | {dev.max():>8.4f}')

    # --- 2. Translate β drift into vertex morph (T-pose space) --------------
    print('\n=== Per-frame T-pose vertex drift (mm, from canonical median-β T-pose) ===')
    print(f'{"Model":<22} | {"mean mm":>10} | {"p95 mm":>10} | {"max mm":>10}')
    print('-' * 60)
    vert_stats = {}
    for m in models:
        b = stats[m]['beta']                                  # (T, 10)
        v_perframe = mano_shape_blend(b, mano)                # (T, 778, 3)
        v_median   = mano_shape_blend(stats[m]['median'], mano)   # (778, 3)
        # Per-frame morphing magnitude vs the model's own median T-pose, in mm.
        diff_mm = np.linalg.norm(v_perframe - v_median[None], axis=-1) * 1000.0  # (T, 778)
        per_frame_max = diff_mm.max(axis=1)
        vert_stats[m] = {
            'mean': float(per_frame_max.mean()),
            'p95': float(np.percentile(per_frame_max, 95)),
            'max': float(per_frame_max.max()),
        }
        print(f'{m:<22} | {vert_stats[m]["mean"]:>10.2f} | '
              f'{vert_stats[m]["p95"]:>10.2f} | {vert_stats[m]["max"]:>10.2f}')

    # --- 3. Render side-by-side T-pose morphing video -----------------------
    print('\nRendering canonical-T-pose video showing morphing (per-frame β) vs constant (median β)...')
    tile = 280
    pad = 36
    label_h = 28
    n_models = len(models)
    canvas_w = pad + n_models * (2 * tile + pad)
    canvas_h = label_h + tile + label_h + 10

    renderer = make_renderer(tile, tile)
    cam_pose = np.eye(4)
    cam_pose[:3, 3] = [0, 0, 0.30]

    out = OUT_DIR / 'sidebyside_median_beta_SM1.mp4'
    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    fps = 15
    T = stats[models[0]]['beta'].shape[0]
    proc = subprocess.Popen([
        ffmpeg, '-y',
        '-f', 'rawvideo', '-vcodec', 'rawvideo',
        '-s', f'{canvas_w}x{canvas_h}', '-pix_fmt', 'rgb24',
        '-r', str(fps), '-i', '-',
        '-an', '-vcodec', 'libx264', '-pix_fmt', 'yuv420p',
        '-crf', '20', str(out),
    ], stdin=subprocess.PIPE)

    font = cv2.FONT_HERSHEY_SIMPLEX

    # Precompute median T-pose images (constant across frames)
    median_imgs = {}
    for m in models:
        v_med = mano_shape_blend(stats[m]['median'], mano)  # (778, 3)
        median_imgs[m] = render_mesh(renderer, v_med - v_med.mean(0), faces, cam_pose,
                                     color=(0.30, 0.55, 0.85, 1.0))

    for t in range(T):
        canvas = np.full((canvas_h, canvas_w, 3), 245, dtype=np.uint8)
        x = pad // 2
        for m in models:
            b_t = stats[m]['beta'][t]                         # (10,)
            v_t = mano_shape_blend(b_t, mano)                 # (778, 3)
            v_t = v_t - v_t.mean(0)
            img_pf = render_mesh(renderer, v_t, faces, cam_pose,
                                 color=(0.85, 0.30, 0.30, 1.0))
            # Per-frame tile (red)
            canvas[label_h:label_h + tile, x:x + tile] = img_pf
            cv2.putText(canvas, f'{m}: per-frame β', (x + 4, label_h - 8),
                        font, 0.45, (40, 40, 40), 1, cv2.LINE_AA)
            x += tile
            # Median tile (blue, constant)
            canvas[label_h:label_h + tile, x:x + tile] = median_imgs[m]
            cv2.putText(canvas, f'median β (constant)', (x + 4, label_h - 8),
                        font, 0.45, (40, 40, 40), 1, cv2.LINE_AA)
            x += tile + pad

        cv2.putText(canvas, f'SM1 frame {t}/{T} — left=per-frame morphing | right=shared median',
                    (pad // 2, canvas_h - 8), font, 0.45, (60, 60, 60), 1, cv2.LINE_AA)
        proc.stdin.write(canvas.astype(np.uint8).tobytes())

    proc.stdin.close()
    proc.wait()
    print(f'Wrote {out}')


if __name__ == '__main__':
    main()
