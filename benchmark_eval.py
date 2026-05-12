"""
Benchmark eval for HO3D — generates per-frame predictions from temporal model
and evaluates using official HO3D metrics (Procrustes, AUC, F-scores).

Usage:
  python benchmark_eval.py --checkpoint path/to/ckpt --split train
"""
import sys, os, json, time, pickle, argparse
import numpy as np
import torch
from pathlib import Path
from scipy.linalg import orthogonal_procrustes

# ── project imports ──────────────────────────────────────────────────────────
from hamer.configs import dataset_eval_config
from hamer.datasets import create_dataset
from hamer.models import load_hamer
from hamer.utils import recursive_to
from hamer.utils.geometry import aa_to_rotmat
from eval_video import build_eval_windows, run_chunked_inference


# ── Official HO3D eval utilities ────────────────────────────────────────────

class EvalUtil:
    """From official HO3D evaluation code."""
    def __init__(self, num_kp=21):
        self.data = [[] for _ in range(num_kp)]
        self.num_kp = num_kp

    def feed(self, keypoint_gt, keypoint_vis, keypoint_pred):
        keypoint_gt = np.squeeze(keypoint_gt)
        keypoint_pred = np.squeeze(keypoint_pred)
        keypoint_vis = np.squeeze(keypoint_vis).astype('bool')
        diff = keypoint_gt - keypoint_pred
        euclidean_dist = np.sqrt(np.sum(np.square(diff), axis=1))
        for i in range(keypoint_gt.shape[0]):
            if keypoint_vis[i]:
                self.data[i].append(euclidean_dist[i])

    def get_measures(self, val_min, val_max, steps):
        thresholds = np.linspace(val_min, val_max, steps)
        norm_factor = np.trapz(np.ones_like(thresholds), thresholds)
        epe_mean_all, auc_all, pck_curve_all = [], [], []
        for part_id in range(self.num_kp):
            if not self.data[part_id]:
                continue
            data = np.array(self.data[part_id])
            epe_mean_all.append(np.mean(data))
            pck_curve = [np.mean((data <= t).astype('float')) for t in thresholds]
            pck_curve = np.array(pck_curve)
            pck_curve_all.append(pck_curve)
            auc_all.append(np.trapz(pck_curve, thresholds) / norm_factor)
        return (np.mean(epe_mean_all), np.mean(auc_all),
                np.mean(pck_curve_all, 0), thresholds)


def align_w_scale(mtx1, mtx2):
    """Procrustes alignment: align mtx2 to mtx1."""
    t1, t2 = mtx1.mean(0), mtx2.mean(0)
    mtx1_t, mtx2_t = mtx1 - t1, mtx2 - t2
    s1 = np.linalg.norm(mtx1_t) + 1e-8
    s2 = np.linalg.norm(mtx2_t) + 1e-8
    mtx1_t /= s1
    mtx2_t /= s2
    R, s = orthogonal_procrustes(mtx1_t, mtx2_t)
    mtx2_t = np.dot(mtx2_t, R.T) * s
    return mtx2_t * s1 + t1


def align_sc_tr(gt, pred):
    """Scale-translation alignment using wrist (joint 4→0 bone)."""
    p = pred.copy()
    s = np.sqrt(np.sum(np.square(p[4] - p[0])))
    if s > 0:
        p = p / s
    sGT = np.sqrt(np.sum(np.square(gt[4] - gt[0])))
    p = p * sGT
    return (p - p[0:1, :]) + gt[0:1, :]


def calculate_fscore(gt, pr, th=0.01):
    from scipy.spatial import cKDTree
    tree_gt = cKDTree(gt)
    tree_pr = cKDTree(pr)
    d1, _ = tree_pr.query(gt, k=1)  # for each gt point, nearest pred
    d2, _ = tree_gt.query(pr, k=1)  # for each pred point, nearest gt
    if len(d1) and len(d2):
        recall = np.mean(d2 < th)
        precision = np.mean(d1 < th)
        fscore = 2 * recall * precision / (recall + precision) if (recall + precision) > 0 else 0.0
    else:
        fscore = 0.0
    return fscore


# ── Main benchmark ──────────────────────────────────────────────────────────

def run_benchmark(ckpt_path, dataset_name='HO3D-SEQ-TRAIN',
                  window_size=16, chunk_size=8, max_windows=None,
                  output_dir='results/benchmark'):
    print(f'\n{"="*70}', flush=True)
    print(f'BENCHMARK EVAL: {ckpt_path}', flush=True)
    print(f'{"="*70}', flush=True)

    # Load model
    print('Loading model...', flush=True)
    model, model_cfg = load_hamer(ckpt_path)
    model = model.cuda().eval()

    # Load dataset — override WINDOW_SIZE to match eval window_size
    print('Loading dataset...', flush=True)
    model_cfg.defrost()
    model_cfg.TRAIN.WINDOW_SIZE = window_size
    model_cfg.freeze()
    ds_cfg_all = dataset_eval_config()
    ds_cfg = ds_cfg_all[dataset_name]
    dataset = create_dataset(model_cfg, ds_cfg, train=False, window_size=window_size)

    # Build non-overlapping eval windows
    print('Building eval windows...', flush=True)
    windows, total_frames = build_eval_windows(dataset.video_metadata, window_size)
    dataset.valid_sequences = [(vid, ci, fo) for vid, ci, fo, _ in windows]
    keep_from_list = [kf for _, _, _, kf in windows]

    if max_windows:
        windows = windows[:max_windows]
        dataset.valid_sequences = dataset.valid_sequences[:max_windows]
        keep_from_list = keep_from_list[:max_windows]

    print(f'Eval windows: {len(windows)}, total frames: {total_frames}', flush=True)

    dataloader = torch.utils.data.DataLoader(dataset, batch_size=1, shuffle=False, num_workers=0)

    # Collect per-frame predictions and GT
    all_pred_joints = []  # list of (21, 3) arrays
    all_pred_verts = []   # list of (778, 3) arrays
    all_gt_joints = []    # list of (21, 3) arrays
    all_gt_verts = []     # list of (778, 3) arrays
    all_imgnames = []     # for ordering verification
    t0 = time.time()

    for i, batch in enumerate(dataloader):
        if max_windows and i >= max_windows:
            break

        batch = recursive_to(batch, 'cuda')
        keep_from = keep_from_list[i]

        with torch.no_grad():
            output = run_chunked_inference(model, batch, window_size, chunk_size)

            # GT from MANO params — convert axis-angle to rotmat
            gt_mano = {k: v.squeeze(0) for k, v in batch['mano_params'].items()}
            # global_orient: (T,3) aa → (T,1,3,3); hand_pose: (T,45) aa → (T,15,3,3)
            aa_dims = {3, 45}  # axis-angle dimensions for 1 and 15 joints
            for k in ('global_orient', 'hand_pose'):
                if k in gt_mano and gt_mano[k].shape[-1] in aa_dims:
                    T = gt_mano[k].shape[0]
                    gt_mano[k] = aa_to_rotmat(gt_mano[k].reshape(-1, 3).float()).reshape(T, -1, 3, 3)
            gt_output = model.mano(**{k: v.float() for k, v in gt_mano.items()}, pose2rot=False)

        # Slice off overlap prefix
        # Model outputs joints in OpenPose order; convert to MANO order for HO3D eval
        openpose_to_mano = [0, 5, 6, 7, 9, 10, 11, 17, 18, 19, 13, 14, 15, 1, 2, 3, 4, 8, 12, 16, 20]
        pred_j = output['pred_keypoints_3d'][keep_from:][:, openpose_to_mano].cpu().numpy()  # (T', 21, 3)
        pred_v = output['pred_vertices'][keep_from:].cpu().numpy()      # (T', 778, 3)
        gt_j = gt_output.joints[:, :21, :][:, openpose_to_mano, :][keep_from:].cpu().numpy()    # (T', 21, 3)
        gt_v = gt_output.vertices[keep_from:].cpu().numpy()             # (T', 778, 3)

        # Get image names for this window
        imgnames = batch.get('imgname', None)
        if imgnames is not None:
            names = [imgnames[0][t] for t in range(keep_from, len(imgnames[0]))]
        else:
            names = [f'win{i}_frame{t}' for t in range(pred_j.shape[0])]

        for t in range(pred_j.shape[0]):
            all_pred_joints.append(pred_j[t])
            all_pred_verts.append(pred_v[t])
            all_gt_joints.append(gt_j[t])
            all_gt_verts.append(gt_v[t])
            all_imgnames.append(names[t] if t < len(names) else f'win{i}_f{t}')

        if (i + 1) % 500 == 0 or i == 0:
            elapsed = time.time() - t0
            print(f'  [{i+1}/{len(windows)}] {(i+1)/elapsed:.1f} win/s | '
                  f'{len(all_pred_joints)} frames collected', flush=True)

    elapsed = time.time() - t0
    n_frames = len(all_pred_joints)
    print(f'\nInference done: {n_frames} frames in {elapsed:.1f}s', flush=True)

    # ── Run official metrics ────────────────────────────────────────────────
    print('\nComputing official HO3D metrics...', flush=True)

    eval_xyz = EvalUtil()
    eval_xyz_pa = EvalUtil()       # Procrustes aligned
    eval_xyz_sc_tr = EvalUtil()    # scale-translation aligned
    eval_mesh = EvalUtil(num_kp=778)
    eval_mesh_pa = EvalUtil(num_kp=778)
    f_scores = {5: [], 15: []}
    f_scores_pa = {5: [], 15: []}

    t_metric = time.time()
    for idx in range(n_frames):
        gt_j = all_gt_joints[idx]
        gt_v = all_gt_verts[idx]
        pred_j = all_pred_joints[idx]
        pred_v = all_pred_verts[idx]
        vis = np.ones(gt_j.shape[0])
        vis_v = np.ones(gt_v.shape[0])

        # Raw
        eval_xyz.feed(gt_j, vis, pred_j)
        eval_mesh.feed(gt_v, vis_v, pred_v)

        # Procrustes aligned
        pred_j_pa = align_w_scale(gt_j, pred_j)
        pred_v_pa = align_w_scale(gt_v, pred_v)
        eval_xyz_pa.feed(gt_j, vis, pred_j_pa)
        eval_mesh_pa.feed(gt_v, vis_v, pred_v_pa)

        # Scale-translation aligned
        pred_j_st = align_sc_tr(gt_j, pred_j)
        eval_xyz_sc_tr.feed(gt_j, vis, pred_j_st)

        # F-scores
        for th_mm in [5, 15]:
            th = th_mm / 1000.0
            f_scores[th_mm].append(calculate_fscore(gt_v, pred_v, th))
            f_scores_pa[th_mm].append(calculate_fscore(gt_v, pred_v_pa, th))

        if (idx + 1) % 1000 == 0:
            print(f'  Metrics: {idx+1}/{n_frames} frames ({time.time()-t_metric:.1f}s)', flush=True)

    # Gather results
    xyz_mean, xyz_auc, _, _ = eval_xyz.get_measures(0.0, 0.05, 100)
    xyz_pa_mean, xyz_pa_auc, _, _ = eval_xyz_pa.get_measures(0.0, 0.05, 100)
    xyz_st_mean, xyz_st_auc, _, _ = eval_xyz_sc_tr.get_measures(0.0, 0.05, 100)
    mesh_mean, mesh_auc, _, _ = eval_mesh.get_measures(0.0, 0.05, 100)
    mesh_pa_mean, mesh_pa_auc, _, _ = eval_mesh_pa.get_measures(0.0, 0.05, 100)

    results = {
        'checkpoint': ckpt_path,
        'dataset': dataset_name,
        'num_frames': n_frames,
        'elapsed_s': elapsed,
        # 3D Keypoint
        'xyz_mean3d_cm': float(xyz_mean * 100),
        'xyz_auc3d': float(xyz_auc),
        # Procrustes aligned
        'xyz_pa_mean3d_cm': float(xyz_pa_mean * 100),
        'xyz_pa_auc3d': float(xyz_pa_auc),
        # Scale-translation aligned
        'xyz_st_mean3d_cm': float(xyz_st_mean * 100),
        'xyz_st_auc3d': float(xyz_st_auc),
        # Mesh
        'mesh_mean3d_cm': float(mesh_mean * 100),
        'mesh_auc3d': float(mesh_auc),
        'mesh_pa_mean3d_cm': float(mesh_pa_mean * 100),
        'mesh_pa_auc3d': float(mesh_pa_auc),
        # F-scores
        'f5mm': float(np.mean(f_scores[5])),
        'f15mm': float(np.mean(f_scores[15])),
        'f5mm_aligned': float(np.mean(f_scores_pa[5])),
        'f15mm_aligned': float(np.mean(f_scores_pa[15])),
    }

    # Print results
    print(f'\n{"="*70}', flush=True)
    print(f'RESULTS: {Path(ckpt_path).stem}  ({n_frames} frames)', flush=True)
    print(f'{"="*70}', flush=True)
    print(f'  3D Keypoint:           mean={results["xyz_mean3d_cm"]:.2f}cm  AUC={results["xyz_auc3d"]:.3f}', flush=True)
    print(f'  3D KP Procrustes:      mean={results["xyz_pa_mean3d_cm"]:.2f}cm  AUC={results["xyz_pa_auc3d"]:.3f}', flush=True)
    print(f'  3D KP Scale-Trans:     mean={results["xyz_st_mean3d_cm"]:.2f}cm  AUC={results["xyz_st_auc3d"]:.3f}', flush=True)
    print(f'  3D Mesh:               mean={results["mesh_mean3d_cm"]:.2f}cm  AUC={results["mesh_auc3d"]:.3f}', flush=True)
    print(f'  3D Mesh Procrustes:    mean={results["mesh_pa_mean3d_cm"]:.2f}cm  AUC={results["mesh_pa_auc3d"]:.3f}', flush=True)
    print(f'  F@5mm={results["f5mm"]:.3f}  F@15mm={results["f15mm"]:.3f}', flush=True)
    print(f'  F@5mm_al={results["f5mm_aligned"]:.3f}  F@15mm_al={results["f15mm_aligned"]:.3f}', flush=True)

    # Save pred.json (official format)
    os.makedirs(output_dir, exist_ok=True)
    pred_json = [
        [j.tolist() for j in all_pred_joints],
        [v.tolist() for v in all_pred_verts],
    ]
    pred_path = os.path.join(output_dir, 'pred.json')
    with open(pred_path, 'w') as f:
        json.dump(pred_json, f)
    print(f'\nPredictions saved to {pred_path} ({n_frames} frames)', flush=True)

    # Save results
    res_path = os.path.join(output_dir, 'benchmark_results.json')
    with open(res_path, 'w') as f:
        json.dump(results, f, indent=2)
    print(f'Results saved to {res_path}', flush=True)

    return results


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Official HO3D benchmark eval')
    parser.add_argument('--checkpoint', required=True, help='Path to model checkpoint')
    parser.add_argument('--dataset', default='HO3D-SEQ-TRAIN')
    parser.add_argument('--window_size', type=int, default=16)
    parser.add_argument('--chunk_size', type=int, default=8)
    parser.add_argument('--max_windows', type=int, default=None)
    parser.add_argument('--output_dir', default='results/benchmark')
    args = parser.parse_args()

    run_benchmark(
        args.checkpoint, args.dataset,
        args.window_size, args.chunk_size,
        args.max_windows, args.output_dir,
    )
