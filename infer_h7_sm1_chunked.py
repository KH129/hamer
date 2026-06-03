"""
Chunked H7 inference on SM1 to test mesh-shift hypothesis: H7 was trained as
W=128 C=16; single-frame inference (`model(batch)`, num_frames=1) likely
degrades pred_cam. This script feeds 16-frame chunks through forward_step_chunk
(matching training) and dumps per-frame θ/β/cam/cam_t/box_* like
infer_and_render_sm1_median_beta.py so render_pair_with_haptic.py can reuse.
"""
import argparse
import os
import pickle
from pathlib import Path

import cv2
import numpy as np
import torch

from hamer.datasets.vitdet_dataset import ViTDetDataset
from hamer.models import load_hamer
from hamer.utils import recursive_to
from hamer.utils.renderer import cam_crop_to_full

from eval_video import run_chunked_inference


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument('--checkpoint', default=(
        '/datadisk/t-zeyihuang/mercury-t-zeyihuang2/exp_h7_w128_4g_acc2_from10k/'
        'checkpoints/epoch=0-step=30000.ckpt'))
    ap.add_argument('--rgb-root', default='/datadisk/t-zeyihuang/mercury-t-zeyihuang2/data/HO3D/HO3D/evaluation')
    ap.add_argument('--seq', default='SM1')
    ap.add_argument('--start', type=int, default=200)
    ap.add_argument('--end', type=int, default=320)
    ap.add_argument('--chunk-size', type=int, default=16)
    ap.add_argument('--window-size', type=int, default=128)
    ap.add_argument('--out-npz', default='/datadisk/t-zeyihuang/hamer_clean/viz_out/h7_sm1_chunked_params.npz')
    return ap.parse_args()


def load_bboxes(rgb_root, seq, start, end):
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


def main():
    args = parse_args()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Loading {args.checkpoint}')
    model, model_cfg = load_hamer(args.checkpoint)
    model = model.to(device).eval()

    frame_data = load_bboxes(args.rgb_root, args.seq, args.start, args.end)
    print(f'{len(frame_data)} frames')

    # Preprocess each frame through ViTDetDataset; collect img + box meta.
    imgs, box_centers, box_sizes, img_sizes, frame_idxs = [], [], [], [], []
    rgb_dir = Path(args.rgb_root) / args.seq / 'rgb'
    for t, bbox in frame_data:
        img_cv2 = cv2.imread(str(rgb_dir / f'{t:04d}.png'))
        if img_cv2 is None:
            continue
        ds = ViTDetDataset(model_cfg, img_cv2, bbox[None, :],
                           np.array([1], dtype=np.int32), rescale_factor=2.0)
        item = ds[0]
        imgs.append(item['img'])  # (3, H, W) tensor
        box_centers.append(item['box_center'])
        box_sizes.append(float(item['box_size']))
        img_sizes.append(item['img_size'])
        frame_idxs.append(t)

    T = len(imgs)
    print(f'Preprocessed {T} frames')

    # Pad to multiple of chunk_size by repeating last frame
    chunk_size = args.chunk_size
    window_size = args.window_size
    pad = (chunk_size - T % chunk_size) % chunk_size
    if pad > 0:
        print(f'Padding {pad} frames')
        for _ in range(pad):
            imgs.append(imgs[-1])
            box_centers.append(box_centers[-1])
            box_sizes.append(box_sizes[-1])
            img_sizes.append(img_sizes[-1])
    T_pad = len(imgs)

    img_tensor = torch.stack([torch.as_tensor(x) for x in imgs]).unsqueeze(0).to(device)  # (1, T, C, H, W)
    print(f'Batch shape {tuple(img_tensor.shape)}')

    # Iterate window-by-window with KV cache carried across windows.
    out_theta, out_betas, out_cam, out_cam_t = [], [], [], []
    out_cam_t_full, out_pred_verts = [], []

    decoder_past_kv = None
    encoder_past_kv = None
    pe_start = 0

    with torch.no_grad():
        for w_start in range(0, T_pad, window_size):
            w_end = min(w_start + window_size, T_pad)
            actual_w = w_end - w_start
            window_batch = {'img': img_tensor[:, w_start:w_end]}
            output, decoder_past_kv, encoder_past_kv = run_chunked_inference(
                model, window_batch,
                window_size=actual_w, chunk_size=chunk_size,
                decoder_past_kv=decoder_past_kv, encoder_past_kv=encoder_past_kv,
                pe_start_pos=pe_start, max_cache_len=window_size,
            )
            # output tensors are (actual_w, ...)
            go = output['pred_mano_params']['global_orient'].cpu().numpy()  # (W,1,3,3)
            hp = output['pred_mano_params']['hand_pose'].cpu().numpy()       # (W,15,3,3)
            bt = output['pred_mano_params']['betas'].cpu().numpy()           # (W,10)
            pc = output['pred_cam'].cpu().numpy()                            # (W,3)
            pct = output['pred_cam_t'].cpu().numpy()                         # (W,3)
            pv = output['pred_vertices'].cpu().numpy()                       # (W,778,3)

            for j in range(actual_w):
                fi = w_start + j
                theta_full = np.concatenate([go[j], hp[j]], axis=0)  # (16,3,3)
                out_theta.append(theta_full)
                out_betas.append(bt[j])
                out_cam.append(pc[j])
                out_cam_t.append(pct[j])
                out_pred_verts.append(pv[j])
                # cam_crop_to_full per frame using stored box_center/box_size/img_size
                bc = torch.as_tensor(box_centers[fi]).float().unsqueeze(0).to(device)
                bs = torch.as_tensor([box_sizes[fi]]).float().to(device)
                is_ = torch.as_tensor(img_sizes[fi]).float().unsqueeze(0).to(device)
                scaled_focal = model_cfg.EXTRA.FOCAL_LENGTH / model_cfg.MODEL.IMAGE_SIZE * float(is_.max().item())
                ctf = cam_crop_to_full(
                    torch.as_tensor(pc[j]).float().unsqueeze(0).to(device),
                    bc, bs, is_, scaled_focal,
                )[0].cpu().numpy()
                out_cam_t_full.append(ctf)

            pe_start += actual_w
            # KV cap: clamp pe_start to max_cache_len (matches training PE wrap)
            print(f'  window {w_start}-{w_end} done, pe_start now {pe_start}')

    # Trim padding
    out_theta = out_theta[:T]
    out_betas = out_betas[:T]
    out_cam = out_cam[:T]
    out_cam_t = out_cam_t[:T]
    out_cam_t_full = out_cam_t_full[:T]
    out_pred_verts = out_pred_verts[:T]

    box_centers = [np.asarray(x) for x in box_centers[:T]]
    img_sizes = [np.asarray(x) for x in img_sizes[:T]]
    focal_full = [
        model_cfg.EXTRA.FOCAL_LENGTH / model_cfg.MODEL.IMAGE_SIZE * float(np.asarray(s).max())
        for s in img_sizes
    ]

    arrs = dict(
        frame_idx       = np.array(frame_idxs, dtype=np.int32),
        theta_rotmat    = np.stack(out_theta).astype(np.float32),
        betas           = np.stack(out_betas).astype(np.float32),
        pred_cam        = np.stack(out_cam).astype(np.float32),
        pred_cam_t      = np.stack(out_cam_t).astype(np.float32),
        pred_cam_t_full = np.stack(out_cam_t_full).astype(np.float32),
        box_center      = np.stack(box_centers).astype(np.float32),
        box_size        = np.array(box_sizes[:T], dtype=np.float32),
        img_size        = np.stack(img_sizes).astype(np.float32),
        focal_full      = np.array(focal_full, dtype=np.float32),
        pred_vertices   = np.stack(out_pred_verts).astype(np.float32),
    )
    os.makedirs(os.path.dirname(args.out_npz), exist_ok=True)
    np.savez(args.out_npz, **arrs)
    print(f'Saved {args.out_npz}')


if __name__ == '__main__':
    main()
