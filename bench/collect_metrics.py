"""
Aggregate Azure-side per-job metrics.json files into a single leaderboard CSV.

Usage:
    python bench/collect_metrics.py \\
        --bench_root /datadisk/t-zeyihuang/mercury-t-zeyihuang2/bench \\
        --out leaderboard.csv

Walks <bench_root>/<exp>/<step_dir>/metrics.json and appends one row per
(exp, step, window_size, chunk_size, streaming) tuple keyed by the
ckpt_path. Idempotent: re-running over an existing CSV reuses rows by key.

Also prints a top-K table sorted by auc_kp (desc) and best-jitter (asc).
"""
from __future__ import print_function

import argparse
import csv
import glob
import json
import os
import sys
from pathlib import Path


CSV_FIELDS = [
    "exp", "step",
    "window_size", "chunk_size", "streaming",
    "auc_kp", "auc_mesh",
    "auc_kp_raw", "auc_kp_sc_tr", "auc_mesh_raw",
    "f_at_5mm", "f_at_15mm",
    "mpjae", "vel_std", "n_frames",
    "matched_frames", "missing_frames",
    "wall_seconds", "predict_elapsed_s",
    "ckpt_path", "metrics_path",
]

KEY_FIELDS = ("exp", "step", "window_size", "chunk_size", "streaming")


def _row_key(row):
    return tuple(str(row.get(k, "")) for k in KEY_FIELDS)


def _load_csv(path):
    """Return list of OrderedDicts; empty list if path is missing."""
    if not os.path.exists(path):
        return []
    rows = []
    with open(path) as f:
        rdr = csv.DictReader(f)
        for r in rdr:
            rows.append(r)
    return rows


def _write_csv(path, rows):
    parent = os.path.dirname(path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=CSV_FIELDS)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in CSV_FIELDS})


def _scan_metrics(bench_root):
    """Yield dicts loaded from every <bench_root>/<exp>/<*>/metrics.json."""
    root = Path(bench_root)
    if not root.exists():
        raise SystemExit(f"bench_root not found: {root}")
    for mp in sorted(root.glob("*/*/metrics.json")):
        try:
            with open(mp) as f:
                data = json.load(f)
        except (OSError, json.JSONDecodeError) as e:
            print(f"WARN: could not load {mp}: {e}", file=sys.stderr)
            continue
        data["metrics_path"] = str(mp)
        yield data


def _print_top_k(rows, k=20):
    def _num(x):
        try:
            return float(x)
        except (TypeError, ValueError):
            return None

    valid = [r for r in rows if _num(r.get("auc_kp")) is not None]
    print(f"\nTop {k} by KP AUC (of {len(valid)} valid rows):")
    print(f"{'exp':<40} {'step':>8} {'w':>4} {'c':>3} {'stream':>6} "
          f"{'auc_kp':>8} {'auc_mesh':>9} {'mpjae':>9} {'vel_std':>9}")
    valid.sort(key=lambda r: _num(r.get("auc_kp")) or -1, reverse=True)
    for r in valid[:k]:
        print(f"{r.get('exp', ''):<40} {r.get('step', ''):>8} "
              f"{r.get('window_size', ''):>4} {r.get('chunk_size', ''):>3} "
              f"{str(r.get('streaming', '')):>6} "
              f"{r.get('auc_kp', ''):>8} {r.get('auc_mesh', ''):>9} "
              f"{r.get('mpjae', ''):>9} {r.get('vel_std', ''):>9}")

    jvalid = [r for r in rows if _num(r.get("mpjae")) is not None]
    jvalid.sort(key=lambda r: _num(r.get("mpjae")) or float("inf"))
    print(f"\nTop {k} by smoothness (lowest MPJAE):")
    print(f"{'exp':<40} {'step':>8} {'mpjae':>9} {'vel_std':>9} {'auc_kp':>8}")
    for r in jvalid[:k]:
        print(f"{r.get('exp', ''):<40} {r.get('step', ''):>8} "
              f"{r.get('mpjae', ''):>9} {r.get('vel_std', ''):>9} "
              f"{r.get('auc_kp', ''):>8}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bench_root", required=True,
                    help="Local mount of bench output, "
                         "e.g. /datadisk/t-zeyihuang/mercury-t-zeyihuang2/bench")
    ap.add_argument("--out", default="leaderboard.csv",
                    help="Output CSV path (will be created or merged into).")
    ap.add_argument("--top_k", type=int, default=20)
    args = ap.parse_args()

    # Load existing rows so re-runs are idempotent (newer metrics override).
    existing = _load_csv(args.out)
    by_key = {_row_key(r): r for r in existing}

    n_new = 0
    n_updated = 0
    for data in _scan_metrics(args.bench_root):
        row = {k: data.get(k) for k in CSV_FIELDS}
        key = _row_key(row)
        if key in by_key:
            if by_key[key] != row:
                n_updated += 1
            by_key[key] = row
        else:
            by_key[key] = row
            n_new += 1

    rows = list(by_key.values())
    # Sort by exp/step/wsize for stable diffing.
    def _sort_key(r):
        try:
            step = int(r.get("step") or 0)
        except (TypeError, ValueError):
            step = 0
        return (str(r.get("exp", "")), step, str(r.get("window_size", "")),
                str(r.get("chunk_size", "")), str(r.get("streaming", "")))
    rows.sort(key=_sort_key)
    _write_csv(args.out, rows)

    print(f"Wrote {args.out}: {len(rows)} total rows "
          f"({n_new} new, {n_updated} updated)")
    _print_top_k(rows, k=args.top_k)


if __name__ == "__main__":
    main()
