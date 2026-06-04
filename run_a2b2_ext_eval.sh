#!/bin/bash
set -uo pipefail
RESULTS_DIR="/datadisk/t-zeyihuang/hamer_clean/results"
EVAL_SCRIPT="/datadisk/t-zeyihuang/extpose_local/ho3d_eval/eval.py"
GT_DIR="/datadisk/t-zeyihuang/hamer_clean/ho3d_gt"
PRED_SCRIPT="/datadisk/t-zeyihuang/hamer_clean/generate_ho3d_pred.py"
HAMER_DIR="/datadisk/t-zeyihuang/hamer_clean"

eval_one() {
  local ckpt=$1 name=$2
  local rdir="$RESULTS_DIR/$name"
  echo "========== $name =========="
  mkdir -p "$rdir/eval_output"
  if [ ! -f "$rdir/pred.json" ]; then
    echo "  [1/2] Generating pred.json..."
    cd "$HAMER_DIR"
    conda run -n hamer python3 "$PRED_SCRIPT" \
      --checkpoint "$ckpt" --output_dir "$rdir" \
      --window_size 128 --chunk_size 16 2>&1 | tail -3
  else
    echo "  pred.json exists, skipping generation"
  fi
  if [ ! -f "$rdir/eval_output/scores.txt" ]; then
    echo "  [2/2] Running eval..."
    ln -sf "$GT_DIR/evaluation_verts.json" "$rdir/evaluation_verts.json"
    ln -sf "$GT_DIR/evaluation_xyz.json" "$rdir/evaluation_xyz.json"
    python3 "$EVAL_SCRIPT" "$rdir" "$rdir/eval_output" 2>&1 | tail -1
  else
    echo "  eval already done, skipping"
  fi
  echo "  RESULT:"
  grep "procrustes_al_auc3d\|mesh_al_auc3d" "$rdir/eval_output/scores.txt" 2>/dev/null
  echo ""
}

# A2 frozen_bb 25K and 30K
eval_one /datadisk/t-zeyihuang/exp_a2_frozen_bb_ckpt/checkpoints/epoch=0-step=25000.ckpt a2_frozen_bb_25k
eval_one /datadisk/t-zeyihuang/exp_a2_frozen_bb_ckpt/checkpoints/epoch=0-step=30000.ckpt a2_frozen_bb_30k
# B2 no causal enc 25K and 30K
eval_one /datadisk/t-zeyihuang/exp_b2_frozen_bb_no_causal_enc_ckpt/checkpoints/epoch=0-step=25000.ckpt b2_no_causal_enc_25k
eval_one /datadisk/t-zeyihuang/exp_b2_frozen_bb_no_causal_enc_ckpt/checkpoints/epoch=0-step=30000.ckpt b2_no_causal_enc_30k

echo "========== SUMMARY =========="
for d in a2_frozen_bb_25k a2_frozen_bb_30k b2_no_causal_enc_25k b2_no_causal_enc_30k; do
  kp=$(grep "xyz_procrustes_al_auc3d" "$RESULTS_DIR/$d/eval_output/scores.txt" 2>/dev/null | awk '{print $2}')
  mesh=$(grep "mesh_al_auc3d" "$RESULTS_DIR/$d/eval_output/scores.txt" 2>/dev/null | awk '{print $2}')
  printf "%-25s KP: %s  Mesh: %s\n" "$d" "${kp:-N/A}" "${mesh:-N/A}"
done
