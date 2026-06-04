# Azure Benchmark Pipeline — Implementation Plan

**For:** implementing agent
**Goal:** Replace the local benchmark loop (`auto_eval_*.sh`, schedule #18, manual pulls) with a one-shot Azure sweep that takes a list of `(experiment, milestone_step)` pairs, runs the full eval pipeline for each pair in parallel on Azure, and writes consolidated metrics back to blob storage for local aggregation.

**Trigger model:** one-shot batch. The user explicitly submits one sweep yaml after a training run has produced the milestones they care about. No polling, no orchestration daemon.

---

## 1. What the benchmark currently does (local)

Per checkpoint, the local pipeline runs three stages:

1. **Predict.** `generate_ho3d_pred.py --checkpoint <ckpt> --window_size 128 --chunk_size 16 [--streaming] --output_dir <out>` → `out/pred.json` containing per-frame `(joints_21x3, verts_778x3)` ordered to match `HO3D/evaluation.txt`.
2. **AUC.** `python3 extpose_local/ho3d_eval/eval.py <out_dir> <eval_out_dir>` — reads `pred.json` plus the two GT files (`evaluation_xyz.json`, `evaluation_verts.json`) and prints `auc=...` for KP and Mesh. (CodaLab-compatible eval, no internet needed.)
3. **Jitter.** `python compute_jitter.py <out>/pred.json` → MPJAE + velocity std (vs. baseline if provided).

Inputs already on the Azure mount (`/mnt/t-zeyihuang/data/`):

| Asset | Path on Azure mount | Status |
|---|---|---|
| HO3D-SEQ-VAL chunks (input to predict) | `hamer_training_data/video_data/ho3d-val/chunked_data/*.npz` | ✅ present |
| MANO data dir | `_DATA/data/` (used today as `++MANO.DATA_DIR=/mnt/t-zeyihuang/data/_DATA/data/`) | ✅ present |
| Training checkpoints | `/mnt/output/<exp_name>/checkpoints/epoch=0-step=<N>.ckpt` + `model_config.yaml` | ✅ produced by training jobs |

Inputs **NOT yet on Azure** (Phase 1 must fix this):

| Asset | Local path | Size |
|---|---|---|
| `evaluation.txt` (frame order) | `/datadisk/t-zeyihuang/HO3D/evaluation.txt` | 118 KB |
| `evaluation_xyz.json` (KP GT) | `/datadisk/t-zeyihuang/hamer_clean/ho3d_gt/evaluation_xyz.json` | 16 MB |
| `evaluation_verts.json` (mesh GT) | `/datadisk/t-zeyihuang/hamer_clean/ho3d_gt/evaluation_verts.json` | 595 MB |
| HO3D AUC eval script | `/datadisk/t-zeyihuang/extpose_local/ho3d_eval/` (eval.py + utils/) | <100 KB |

---

## 2. Deliverables

The implementing agent should produce exactly these artifacts in the repo:

1. `ho3d_eval/` — vendored copy of `extpose_local/ho3d_eval/{eval.py,utils/}` so `amlt run` ships it with the code. (Patch any local-path assumptions; see §4.2.)
2. `bench/azure_eval.sh` — single-checkpoint runner. Idempotent. Reads env vars `CKPT_PATH`, `MODEL_CONFIG`, `OUT_DIR`, `WINDOW_SIZE`, `CHUNK_SIZE`, `STREAMING`. Executes predict → AUC → jitter → writes `OUT_DIR/metrics.json`.
3. `bench/bench.yaml` — amlt sweep config. One job per `(exp, step)` pair. Uses the existing `igshare` storage account, same image stack as `exp_h6_v2.yaml`. Reads checkpoints from `/mnt/output/...`, writes to `/mnt/output/bench/<exp>/step<N>/`.
4. `bench/render_bench_yaml.py` — small Python script that takes a YAML or CLI list of `(exp, step)` pairs and emits `bench/bench.yaml` with the hyperdrive `sku` and per-job `env` blocks already templated. Run once locally before `amlt run`.
5. `bench/collect_metrics.py` — local aggregator. Reads `metrics.json` from blob fuse mount (`/datadisk/t-zeyihuang/mercury-t-zeyihuang2/bench/...` or via `amlt results download`) and emits one CSV row per `(exp, step)` with columns `exp, step, auc_kp, auc_mesh, mpjae, vel_std, run_id, wall_seconds`. Append-only with header.
6. `bench/README.md` — operator handbook (what to edit, how to submit, where results land, how to add a new metric).

No changes to training code. No changes to `hamer/` other than the vendor + a small read of the `pred.json` writer (see §4.2).

---

## 3. Phased implementation

### Phase 1 — One-time asset upload (~10 min)

```bash
# From the local machine where /mnt/t-zeyihuang/ is fuse-mounted
mkdir -p /mnt/t-zeyihuang/data/ho3d_gt
cp /datadisk/t-zeyihuang/hamer_clean/ho3d_gt/evaluation_xyz.json   /mnt/t-zeyihuang/data/ho3d_gt/
cp /datadisk/t-zeyihuang/hamer_clean/ho3d_gt/evaluation_verts.json /mnt/t-zeyihuang/data/ho3d_gt/
cp /datadisk/t-zeyihuang/HO3D/evaluation.txt                       /mnt/t-zeyihuang/data/ho3d_gt/
```

Validate with `ls -la /mnt/t-zeyihuang/data/ho3d_gt/`. The mesh GT file is large; expect a few minutes for the copy.

### Phase 2 — Vendor the AUC script

```bash
cp -r /datadisk/t-zeyihuang/extpose_local/ho3d_eval/ /datadisk/t-zeyihuang/hamer_clean/ho3d_eval/
```

Then edit `ho3d_eval/utils/fh_utils.py` and `ho3d_eval/eval.py` to remove any `/datadisk/...` or `/home/...` hardcoded paths. Specifically the script assumes `evaluation_xyz.json` and `evaluation_verts.json` live in the prediction directory — keep that contract. The runner script (Phase 3) symlinks them in before invoking eval. **Do not change the input format**; downstream comparability depends on byte-identical predictions.

### Phase 3 — Single-checkpoint runner (`bench/azure_eval.sh`)

```bash
#!/usr/bin/env bash
set -euo pipefail

: "${CKPT_PATH:?}"
: "${MODEL_CONFIG:?}"   # path to <exp>/model_config.yaml on /mnt/output
: "${OUT_DIR:?}"
: "${WINDOW_SIZE:=128}"
: "${CHUNK_SIZE:=16}"
: "${STREAMING:=false}" # set to "true" for streaming eval (KV-cache across chunks)
: "${GT_DIR:=/mnt/t-zeyihuang/data/ho3d_gt}"

mkdir -p "$OUT_DIR"
STREAM_FLAG=""
[ "$STREAMING" = "true" ] && STREAM_FLAG="--streaming"

# 1) Predict (writes OUT_DIR/pred.json, OUT_DIR/pred_meta.json)
python generate_ho3d_pred.py \
  --checkpoint  "$CKPT_PATH" \
  --window_size "$WINDOW_SIZE" \
  --chunk_size  "$CHUNK_SIZE" \
  --dataset HO3D-SEQ-VAL \
  --eval_txt "$GT_DIR/evaluation.txt" \
  --output_dir "$OUT_DIR" \
  $STREAM_FLAG

# 2) AUC (CodaLab-format). eval.py expects GT files alongside pred.json.
ln -sf "$GT_DIR/evaluation_xyz.json"   "$OUT_DIR/"
ln -sf "$GT_DIR/evaluation_verts.json" "$OUT_DIR/"
mkdir -p "$OUT_DIR/eval_output"
python3 ho3d_eval/eval.py "$OUT_DIR" "$OUT_DIR/eval_output" 2>&1 \
  | tee "$OUT_DIR/auc.log"

# 3) Jitter
python compute_jitter.py "$OUT_DIR/pred.json" \
  > "$OUT_DIR/jitter.txt" 2>&1 || true

# 4) Consolidate to metrics.json (tiny, parseable, append-friendly)
python bench/parse_metrics.py \
  --auc_log  "$OUT_DIR/auc.log" \
  --jitter   "$OUT_DIR/jitter.txt" \
  --meta     "$OUT_DIR/pred_meta.json" \
  --out      "$OUT_DIR/metrics.json"
```

`bench/parse_metrics.py` is a ~50-line helper that greps `auc=` lines from `auc.log`, reads MPJAE/vel-std from `jitter.txt`, and emits:

```json
{
  "exp": "frozen_tc_h4_fixed", "step": 8000,
  "auc_kp": 0.8475, "auc_mesh": 0.8421,
  "mpjae_mm_per_frame2": 1.42, "vel_std_mm_per_frame": 3.17,
  "window_size": 128, "chunk_size": 16, "streaming": false,
  "wall_seconds": 314.5
}
```

### Phase 4 — Sweep yaml (`bench/bench.yaml`)

Template — `render_bench_yaml.py` fills in the `jobs:` block from a `pairs.yaml` like:

```yaml
defaults:
  window_size: 128
  chunk_size: 16
  streaming: false
  sku: "NC_A100_v4:80G1"     # 1 GPU is plenty for eval
pairs:
  - { exp: frozen_tc_h1_fixed, step: 5000 }
  - { exp: frozen_tc_h1_fixed, step: 10000 }
  - { exp: frozen_tc_h4_fixed, step: 8000, streaming: true }   # override per-pair
  # ...
```

Generated `bench.yaml` mirrors the structure of `exp_h6_v2.yaml`:

- Same `target`, `storage`, `environment` blocks (image, setup, mounts).
- `code.local_dir: /datadisk/t-zeyihuang/hamer_clean` — ships the vendored `ho3d_eval/` and `bench/`.
- One `jobs:` entry per pair, name pattern `eval_<exp_short>_step<step>k`, with command:

  ```bash
  export OPENSSL_FIPS=0 OPENSSL_CONF=/dev/null && \
  CKPT_PATH=/mnt/output/<exp>/checkpoints/epoch=0-step=<step>.ckpt \
  MODEL_CONFIG=/mnt/output/<exp>/model_config.yaml \
  OUT_DIR=/mnt/output/bench/<exp>/step<step>/ \
  WINDOW_SIZE=<ws> CHUNK_SIZE=<cs> STREAMING=<bool> \
  bash bench/azure_eval.sh
  ```

- `sku: NC_A100_v4:80G1`, `process_count_per_node: 1`, `sla_tier: Basic`.
- Inherit the same env vars (`MKL_THREADING_LAYER`, `LD_PRELOAD`, `OPENSSL_*`) as training jobs to avoid the OpenSSL+sys-libstdc++ landmines.

Submit with:

```bash
cd /datadisk/t-zeyihuang/hamer_clean
python bench/render_bench_yaml.py bench/pairs.yaml > bench/bench.yaml
amlt run bench/bench.yaml bench_$(date +%Y%m%d_%H%M) -d "Eval sweep: <describe pairs>"
```

### Phase 5 — Local aggregation (`bench/collect_metrics.py`)

```bash
python bench/collect_metrics.py \
  --bench_root /datadisk/t-zeyihuang/mercury-t-zeyihuang2/bench \
  --out leaderboard.csv
```

Walks `<bench_root>/<exp>/step<N>/metrics.json`, appends rows to `leaderboard.csv` keyed by `(exp, step, window_size, chunk_size, streaming)`. Skips rows already present (idempotent re-runs). Prints a sorted table of top-K by `auc_kp` and best-jitter to stdout.

Fuse mount path `/datadisk/t-zeyihuang/mercury-t-zeyihuang2/bench` mirrors `/mnt/output/bench` from Azure once mounted; this is the same blob target as schedule #18 uses today for pulling checkpoints. Confirm the mount path on the runner machine — adjust the `--bench_root` flag if different.

### Phase 6 — Parity check (acceptance)

Before declaring done, run the new pipeline against **one already-evaluated checkpoint** and confirm metrics match local:

| Checkpoint | Reported local AUC_KP | Reported local AUC_Mesh | Local jitter (MPJAE) |
|---|---|---|---|
| `frozen_tc_h4 / step=8000` (window=128 streaming) | 0.848 (see plan.md "Best AUC: H4 8K") | (record from latest local run) | +11% vs baseline |
| HaMeR baseline (untrained, vanilla) | 0.8457 | 0.8415 | reference |

A successful parity check is **|Δauc_kp| ≤ 1e-4 AND |Δauc_mesh| ≤ 1e-4 AND |Δmpjae| ≤ 0.01 mm/frame²** for one common checkpoint. Differences larger than that indicate a config or data mismatch (check `WINDOW_SIZE`, `CHUNK_SIZE`, `STREAMING`, and that the same `model_config.yaml` is read).

---

## 4. Implementation details / pitfalls

### 4.1 Checkpoint loading expects yacs paths

`load_hamer(ckpt)` reads `model_config.yaml` from the directory two levels up (`<exp>/model_config.yaml`). On Azure, `MANO.DATA_DIR` will already be `/mnt/t-zeyihuang/data/_DATA/data/` from training; no override needed. Do **not** mutate `model_config.yaml` from the eval job.

### 4.2 GT-file location contract

The CodaLab `ho3d_eval/eval.py` expects `evaluation_xyz.json` and `evaluation_verts.json` to live **inside the prediction directory**. The runner script (§3 Phase 3) handles this with symlinks against `$GT_DIR`. Do not change `eval.py` to read GT from elsewhere — preserve byte-for-byte CodaLab parity.

### 4.3 `evaluation.txt` is the source of truth for frame order

`generate_ho3d_pred.py` defaults `--eval_txt` to `/datadisk/t-zeyihuang/HO3D/evaluation.txt`. The runner must pass `--eval_txt $GT_DIR/evaluation.txt` (with `$GT_DIR=/mnt/t-zeyihuang/data/ho3d_gt`) since the default path won't exist on Azure.

### 4.4 Streaming vs. windowed eval

- `--streaming` → `chunk_size`-window inference with KV cache carried across chunks (true online).
- default (no flag) → `window_size`-window inference, non-overlapping, with KV cache reset per window.

Default to **non-streaming, window=128, chunk=16**. This matches the "correct eval" called out in `plan.md` ("All CodaLab evaluations used wrong inference config (window=16/chunk=8 instead of 128/16)"). Allow per-pair override via the `streaming: true` knob in `pairs.yaml`.

### 4.5 SKU sizing

Eval is single-image-time inference, fits trivially on 1×A100. Do **not** request `80G4` like training jobs — it just wastes quota. Use `NC_A100_v4:80G1`. `sla_tier: Basic` is fine.

### 4.6 Job names

amlt job names have a 32-char limit and must be lowercase + dash/underscore-only. Use `eval_<exp_short>_s<step_k>k` where `exp_short` strips the `frozen_tc_` prefix. Example: `eval_h4_fixed_s8k`.

### 4.7 Failure isolation

One job per pair means a single checkpoint's failure (NaN, OOM, missing ckpt file) doesn't stop the sweep. Each job retries 0 times — eval is cheap, just re-submit the failed subjob.

### 4.8 What NOT to do

- Don't bundle multiple checkpoints into one job to "save submission overhead" — failure recovery becomes a mess.
- Don't write to `/tmp/` for outputs — it doesn't survive job end. Always `/mnt/output/bench/...`.
- Don't run multiple eval jobs from the same `OUT_DIR` — they'll race on the symlink writes. The yaml templating in §4.6 guarantees unique paths.
- Don't add this benchmark to `amlt map` / chained training — the user wants explicit, manual triggers.

---

## 5. Operator workflow (post-implementation)

```bash
# 1) Edit the list of pairs to evaluate
$EDITOR bench/pairs.yaml

# 2) Render + submit
cd /datadisk/t-zeyihuang/hamer_clean
python bench/render_bench_yaml.py bench/pairs.yaml > bench/bench.yaml
amlt run bench/bench.yaml bench_$(date +%Y%m%d_%H%M) -d "<description>"

# 3) Watch
amlt status bench_<tag>

# 4) When all jobs are pass, aggregate
python bench/collect_metrics.py \
  --bench_root /datadisk/t-zeyihuang/mercury-t-zeyihuang2/bench \
  --out leaderboard.csv

# 5) Inspect
head leaderboard.csv
```

---

## 6. Out of scope (deliberately)

- Attention visualization (`visualize_attention_chunked.py`) — separate workflow, not benchmarked.
- TensorBoard scalar export — already handled by training jobs.
- HO3D-VAL (single-image split, not video) — local `eval.py` covers it; not part of streaming-temporal benchmark.
- Multi-dataset (FreiHand, NewDays, EPICK, EGO4D) eval — currently not part of the H-series question. Add later as a new `dataset` knob in `pairs.yaml` if needed.
- Auto-polling / triggered eval — explicitly out of scope per user direction; one-shot only.

---

## 7. Acceptance checklist for the implementing agent

- [ ] All four GT/script assets present on `/mnt/t-zeyihuang/data/ho3d_gt/`.
- [ ] `ho3d_eval/` vendored into repo and free of hardcoded local paths.
- [ ] `bench/azure_eval.sh` runs end-to-end on one checkpoint in a debug `amlt run -t` and produces `metrics.json`.
- [ ] `render_bench_yaml.py` emits a valid amlt yaml passing `amlt schema show` validation.
- [ ] Parity check passes for one checkpoint vs. previously-recorded local metrics (§3 Phase 6).
- [ ] `bench/README.md` exists and documents the operator workflow.
- [ ] No changes to `hamer/` source code outside the vendored `ho3d_eval/` (and any minimal path edit there).
