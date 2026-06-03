#!/usr/bin/env bash
# Single-checkpoint Azure eval runner.
# Reads checkpoint, runs predict -> AUC -> jitter, writes metrics.json.
#
# Required env vars:
#   CKPT_PATH       Absolute path to .ckpt file (on /mnt/output/...).
#   MODEL_CONFIG    Absolute path to <exp>/model_config.yaml. Currently
#                   unused (load_hamer resolves it from ckpt_path/../..),
#                   but kept for forward compat and explicit logging.
#   OUT_DIR         Output directory (will be created). All artifacts land here.
#
# Optional env vars:
#   WINDOW_SIZE     Default "auto" (= read VIDEO.WINDOW_SIZE from MODEL_CONFIG).
#                   Pass an int to override.
#   CHUNK_SIZE      Default "auto" (= read VIDEO.CHUNK_SIZE  from MODEL_CONFIG).
#                   Pass an int to override.
#   STREAMING       "true" or "false" (default).
#   GT_DIR          Default /mnt/t-zeyihuang/data/ho3d_gt
#   HO3D_VAL_DIR    Path on Azure mount holding chunked_data/. Default
#                   /mnt/t-zeyihuang/data/hamer_training_data/video_data/ho3d-val
set -euo pipefail

: "${CKPT_PATH:?CKPT_PATH is required}"
: "${MODEL_CONFIG:?MODEL_CONFIG is required}"
: "${OUT_DIR:?OUT_DIR is required}"
# CKPT_PATH may be a glob (e.g., epoch=*-step=20000.ckpt) — resolve to first match.
if [[ "$CKPT_PATH" == *"*"* ]]; then
  resolved=$(ls $CKPT_PATH 2>/dev/null | head -1 || true)
  if [ -z "$resolved" ]; then
    echo "FATAL: no checkpoint matched $CKPT_PATH" >&2
    exit 2
  fi
  echo "Resolved CKPT_PATH glob -> $resolved"
  CKPT_PATH="$resolved"
fi
: "${WINDOW_SIZE:=auto}"
: "${CHUNK_SIZE:=auto}"
: "${STREAMING:=false}"
: "${CARRY_CACHE:=false}"
: "${GT_DIR:=/mnt/t-zeyihuang/data/ho3d_gt}"
: "${HO3D_VAL_DIR:=/mnt/t-zeyihuang/data/hamer_training_data/video_data/ho3d-val}"

# Resolve "auto" -> training-time value from MODEL_CONFIG.
# We grep the indented VIDEO block keys: "  WINDOW_SIZE: <N>" / "  CHUNK_SIZE: <N>".
_resolve_from_cfg() {
  local key="$1"
  local val
  val=$(grep -E "^[[:space:]]+${key}:[[:space:]]*[0-9]+" "$MODEL_CONFIG" \
        | head -1 | sed -E "s/^[[:space:]]+${key}:[[:space:]]*([0-9]+).*/\1/")
  if [ -z "$val" ]; then
    echo "FATAL: could not find ${key} in $MODEL_CONFIG" >&2
    exit 2
  fi
  echo "$val"
}
if [ "$WINDOW_SIZE" = "auto" ]; then
  WINDOW_SIZE=$(_resolve_from_cfg WINDOW_SIZE)
  echo "Resolved WINDOW_SIZE=auto -> $WINDOW_SIZE (from $MODEL_CONFIG)"
fi
if [ "$CHUNK_SIZE" = "auto" ]; then
  CHUNK_SIZE=$(_resolve_from_cfg CHUNK_SIZE)
  echo "Resolved CHUNK_SIZE=auto -> $CHUNK_SIZE (from $MODEL_CONFIG)"
fi

echo "==================================================================="
echo " Azure eval runner"
echo "  CKPT_PATH    = $CKPT_PATH"
echo "  MODEL_CONFIG = $MODEL_CONFIG"
echo "  OUT_DIR      = $OUT_DIR"
echo "  WINDOW_SIZE  = $WINDOW_SIZE"
echo "  CHUNK_SIZE   = $CHUNK_SIZE"
echo "  STREAMING    = $STREAMING"
echo "  CARRY_CACHE  = $CARRY_CACHE"
echo "  GT_DIR       = $GT_DIR"
echo "  HO3D_VAL_DIR = $HO3D_VAL_DIR"
echo "==================================================================="

# Sanity checks
for p in "$CKPT_PATH" "$MODEL_CONFIG"; do
  [ -f "$p" ] || { echo "FATAL: missing $p" >&2; exit 2; }
done
for p in "$GT_DIR/evaluation.txt" "$GT_DIR/evaluation_xyz.json" "$GT_DIR/evaluation_verts.json"; do
  [ -f "$p" ] || { echo "FATAL: missing GT file $p" >&2; exit 2; }
done
[ -d "$HO3D_VAL_DIR/chunked_data" ] || {
  echo "FATAL: HO3D-SEQ-VAL chunked_data not found at $HO3D_VAL_DIR/chunked_data" >&2; exit 2;
}

mkdir -p "$OUT_DIR"

# Patch dataset config (runtime-only; mutates the in-container copy of the repo
# so HO3D-SEQ-VAL points at the Azure mount instead of the local default).
DS_CFG="hamer/configs/datasets_eval.yaml"
if [ -f "$DS_CFG" ] && grep -q "/datadisk/t-zeyihuang/video_data_local/ho3d-val" "$DS_CFG"; then
  echo "Patching $DS_CFG: HO3D-SEQ-VAL DATASET_FILE -> $HO3D_VAL_DIR"
  sed -i "s|/datadisk/t-zeyihuang/video_data_local/ho3d-val|$HO3D_VAL_DIR|g" "$DS_CFG"
fi

t0=$(date +%s)

STREAM_FLAG=""
[ "$STREAMING" = "true" ] && STREAM_FLAG="--streaming"
CARRY_FLAG=""
[ "$CARRY_CACHE" = "true" ] && CARRY_FLAG="--carry_cache"

# 1) Predict
echo
echo "[1/3] Predict (window=$WINDOW_SIZE chunk=$CHUNK_SIZE streaming=$STREAMING carry_cache=$CARRY_CACHE)"
python generate_ho3d_pred.py \
  --checkpoint  "$CKPT_PATH" \
  --window_size "$WINDOW_SIZE" \
  --chunk_size  "$CHUNK_SIZE" \
  --dataset HO3D-SEQ-VAL \
  --eval_txt "$GT_DIR/evaluation.txt" \
  --output_dir "$OUT_DIR" \
  $STREAM_FLAG $CARRY_FLAG 2>&1 | tee "$OUT_DIR/predict.log"

# 2) AUC. eval.py expects evaluation_xyz.json + evaluation_verts.json next to pred.json.
echo
echo "[2/3] AUC"
ln -sf "$GT_DIR/evaluation_xyz.json"   "$OUT_DIR/evaluation_xyz.json"
ln -sf "$GT_DIR/evaluation_verts.json" "$OUT_DIR/evaluation_verts.json"
mkdir -p "$OUT_DIR/eval_output"
python3 ho3d_eval/eval.py "$OUT_DIR" "$OUT_DIR/eval_output" 2>&1 \
  | tee "$OUT_DIR/auc.log"

# 3) Jitter (non-fatal)
echo
echo "[3/3] Jitter"
python compute_jitter.py "$OUT_DIR/pred.json" 2>&1 \
  | tee "$OUT_DIR/jitter.txt" || true

t1=$(date +%s)
WALL=$((t1 - t0))
echo
echo "Total wall: ${WALL}s"

# 4) Consolidate metrics.json
echo
echo "[4/4] metrics.json"
python bench/parse_metrics.py \
  --auc_log     "$OUT_DIR/auc.log" \
  --scores_txt  "$OUT_DIR/eval_output/scores.txt" \
  --jitter      "$OUT_DIR/jitter.txt" \
  --meta        "$OUT_DIR/pred_meta.json" \
  --wall        "$WALL" \
  --out         "$OUT_DIR/metrics.json"

echo "DONE: $OUT_DIR/metrics.json"
cat "$OUT_DIR/metrics.json"
