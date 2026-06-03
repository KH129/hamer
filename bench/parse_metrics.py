"""
Consolidate per-checkpoint eval outputs into a single metrics.json.

Inputs (paths via flags):
  --auc_log     stdout capture of ho3d_eval/eval.py
  --scores_txt  eval_output/scores.txt produced by ho3d_eval/eval.py (preferred
                source for AUC numbers; auc_log is fallback).
  --jitter      stdout capture of compute_jitter.py
  --meta        pred_meta.json written by generate_ho3d_pred.py
  --wall        wall-clock seconds (int).
  --out         path to write metrics.json.

Outputs:
  metrics.json with keys:
    exp, step, ckpt_path, dataset,
    auc_kp, auc_mesh, auc_kp_procrustes, auc_kp_sc_tr, auc_mesh_aligned,
    f_at_5mm, f_at_15mm,
    mpjae, vel_std, n_frames,
    window_size, chunk_size, streaming,
    matched_frames, missing_frames,
    wall_seconds
Missing fields are written as null.
"""
from __future__ import print_function
import argparse
import json
import os
import re
import sys
from pathlib import Path


def _parse_scores_txt(path):
    """Return dict of key -> float read from ho3d_eval scores.txt."""
    out = {}
    if not path or not os.path.exists(path):
        return out
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line or ":" not in line:
                continue
            k, v = line.split(":", 1)
            try:
                out[k.strip()] = float(v.strip())
            except ValueError:
                pass
    return out


_AUC_LINE_RE = re.compile(r"auc\s*=\s*([0-9]*\.?[0-9]+)", re.IGNORECASE)


def _parse_auc_log(path):
    """Fallback: extract the five AUC values from eval.py stdout.
    Order matches eval.py print order:
        1. 3D KP                          -> auc_kp_raw
        2. 3D KP PROCRUSTES ALIGNED       -> auc_kp_procrustes
        3. 3D KP SCALE-TRANSLATION ALIGNED-> auc_kp_sc_tr
        4. 3D MESH                        -> auc_mesh_raw
        5. 3D MESH ALIGNED                -> auc_mesh_aligned

    The headline numbers reported by HO3D CodaLab (and used throughout
    plan.md / experiment_log.md) are the *aligned* variants:
        auc_kp   = auc_kp_procrustes
        auc_mesh = auc_mesh_aligned
    """
    if not path or not os.path.exists(path):
        return {}
    vals = []
    with open(path) as f:
        for line in f:
            m = _AUC_LINE_RE.search(line)
            if m:
                vals.append(float(m.group(1)))
    keys = ["auc_kp_raw", "auc_kp_procrustes", "auc_kp_sc_tr",
            "auc_mesh_raw", "auc_mesh_aligned"]
    return {k: v for k, v in zip(keys, vals)}


def _parse_jitter(path):
    """Parse compute_jitter.py stdout into mpjae / vel_std / n_frames."""
    out = {"mpjae": None, "vel_std": None, "n_frames": None}
    if not path or not os.path.exists(path):
        return out
    with open(path) as f:
        for raw in f:
            line = raw.strip()
            for key, label in (("mpjae", "MPJAE"),
                               ("vel_std", "Vel Std"),
                               ("n_frames", "Frames")):
                if line.startswith(label):
                    try:
                        val = line.split(":", 1)[1].strip().split()[0]
                        out[key] = int(val) if key == "n_frames" else float(val)
                    except (IndexError, ValueError):
                        pass
                    break
    return out


def _parse_meta(path):
    if not path or not os.path.exists(path):
        return {}
    with open(path) as f:
        return json.load(f)


def _infer_exp_and_step(ckpt_path):
    """ckpt_path like /mnt/output/<exp>/checkpoints/epoch=0-step=<N>.ckpt"""
    if not ckpt_path:
        return None, None
    p = Path(ckpt_path)
    step = None
    m = re.search(r"step=(\d+)", p.name)
    if m:
        step = int(m.group(1))
    exp = None
    # parent is checkpoints/, parent.parent is the experiment dir
    if p.parent.name == "checkpoints":
        exp = p.parent.parent.name
    return exp, step


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--auc_log", required=True)
    ap.add_argument("--scores_txt", default=None,
                    help="eval_output/scores.txt (preferred source for AUC).")
    ap.add_argument("--jitter", required=True)
    ap.add_argument("--meta", required=True)
    ap.add_argument("--wall", type=int, default=None)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    meta = _parse_meta(args.meta)
    jitter = _parse_jitter(args.jitter)
    scores = _parse_scores_txt(args.scores_txt)
    log_auc = _parse_auc_log(args.auc_log)

    # The CodaLab/plan.md convention for headline AUCs is the aligned
    # variants. Prefer scores.txt; fall back to auc.log values.
    # Aligned KP AUC = xyz_procrustes_al_auc3d
    # Aligned mesh AUC = mesh_al_auc3d
    auc_kp = scores.get("xyz_procrustes_al_auc3d", log_auc.get("auc_kp_procrustes"))
    auc_mesh = scores.get("mesh_al_auc3d", log_auc.get("auc_mesh_aligned"))
    # Also expose the raw (un-aligned) variants for completeness.
    auc_kp_raw       = scores.get("xyz_auc3d",                 log_auc.get("auc_kp_raw"))
    auc_kp_sc_tr     = scores.get("xyz_scale_trans_al_auc3d",  log_auc.get("auc_kp_sc_tr"))
    auc_mesh_raw     = scores.get("mesh_auc3d",                log_auc.get("auc_mesh_raw"))
    f_at_5mm         = scores.get("f_al_score_5",  scores.get("f_score_5"))
    f_at_15mm        = scores.get("f_al_score_15", scores.get("f_score_15"))

    exp, step = _infer_exp_and_step(meta.get("checkpoint"))

    out = {
        "exp": exp,
        "step": step,
        "ckpt_path": meta.get("checkpoint"),
        "dataset": meta.get("dataset"),
        # Headline aligned AUCs (CodaLab convention).
        "auc_kp": auc_kp,
        "auc_mesh": auc_mesh,
        # Other AUC variants and f-scores (for completeness).
        "auc_kp_raw": auc_kp_raw,
        "auc_kp_sc_tr": auc_kp_sc_tr,
        "auc_mesh_raw": auc_mesh_raw,
        "f_at_5mm": f_at_5mm,
        "f_at_15mm": f_at_15mm,
        "mpjae": jitter.get("mpjae"),
        "vel_std": jitter.get("vel_std"),
        "n_frames": jitter.get("n_frames"),
        "window_size": meta.get("window_size"),
        "chunk_size": meta.get("chunk_size"),
        "streaming": meta.get("streaming"),
        "matched_frames": meta.get("matched_frames"),
        "missing_frames": meta.get("missing_frames"),
        "wall_seconds": args.wall,
        "predict_elapsed_s": meta.get("elapsed_s"),
    }

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(out, f, indent=2)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
