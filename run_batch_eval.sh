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
  
  # Skip if already done
  if [ -f "$rdir/eval_output/scores.txt" ]; then
    echo "  SKIP (already evaluated)"
    grep "procrustes_al_auc3d" "$rdir/eval_output/scores.txt"
    return
  fi
  
  mkdir -p "$rdir/eval_output"
  
  # Pred
  if [ ! -f "$rdir/pred.json" ]; then
    echo "  [1/2] Generating pred.json..."
    cd "$HAMER_DIR"
    conda run -n hamer python3 "$PRED_SCRIPT" \
      --checkpoint "$ckpt" \
      --output_dir "$rdir" \
      --window_size 128 \
      --chunk_size 16 2>&1 | tail -3
  else
    echo "  [1/2] pred.json exists, skipping"
  fi
  
  # Eval
  echo "  [2/2] Running eval..."
  ln -sf "$GT_DIR/evaluation_verts.json" "$rdir/evaluation_verts.json"
  ln -sf "$GT_DIR/evaluation_xyz.json" "$rdir/evaluation_xyz.json"
  python3 "$EVAL_SCRIPT" "$rdir" "$rdir/eval_output" 2>&1 | tail -1
  
  echo "  RESULT:"
  grep "procrustes_al_auc3d" "$rdir/eval_output/scores.txt"
  echo ""
}

# Run all 12
eval_one /datadisk/t-zeyihuang/exp_a1_trainable_ckpt/checkpoints/epoch=0-step=5000.ckpt   a1_trainable_5k
eval_one /datadisk/t-zeyihuang/exp_a1_trainable_ckpt/checkpoints/epoch=0-step=10000.ckpt  a1_trainable_10k
eval_one /datadisk/t-zeyihuang/exp_a2_frozen_bb_ckpt/checkpoints/epoch=0-step=5000.ckpt   a2_frozen_bb_5k
eval_one /datadisk/t-zeyihuang/exp_a2_frozen_bb_ckpt/checkpoints/epoch=0-step=10000.ckpt  a2_frozen_bb_10k
eval_one /datadisk/t-zeyihuang/exp_a3_frozen_pretrained_ckpt/checkpoints/epoch=0-step=25000.ckpt a3_frozen_pre_25k
eval_one /datadisk/t-zeyihuang/exp_a3_frozen_pretrained_ckpt/checkpoints/epoch=0-step=30000.ckpt a3_frozen_pre_30k
eval_one /datadisk/t-zeyihuang/exp_a1_blockwise_ckpt/checkpoints/epoch=0-step=5000.ckpt   a1_blockwise_5k
eval_one /datadisk/t-zeyihuang/exp_a1_blockwise_ckpt/checkpoints/epoch=0-step=10000.ckpt  a1_blockwise_10k
eval_one /datadisk/t-zeyihuang/exp_a2_blockwise_ckpt/checkpoints/epoch=0-step=5000.ckpt   a2_blockwise_5k
eval_one /datadisk/t-zeyihuang/exp_a2_blockwise_ckpt/checkpoints/epoch=0-step=10000.ckpt  a2_blockwise_10k
eval_one /datadisk/t-zeyihuang/exp_a3_blockwise_ckpt/checkpoints/epoch=0-step=20000.ckpt  a3_blockwise_20k
eval_one /datadisk/t-zeyihuang/exp_a3_blockwise_ckpt/checkpoints/epoch=0-step=22000.ckpt  a3_blockwise_22k

echo "========== ALL DONE =========="
echo ""
echo "SUMMARY:"
for d in a1_trainable_5k a1_trainable_10k a2_frozen_bb_5k a2_frozen_bb_10k a3_frozen_pre_25k a3_frozen_pre_30k a1_blockwise_5k a1_blockwise_10k a2_blockwise_5k a2_blockwise_10k a3_blockwise_20k a3_blockwise_22k; do
  kp=$(grep "xyz_procrustes_al_auc3d" "$RESULTS_DIR/$d/eval_output/scores.txt" 2>/dev/null | awk '{print $2}')
  mesh=$(grep "mesh_al_auc3d" "$RESULTS_DIR/$d/eval_output/scores.txt" 2>/dev/null | awk '{print $2}')
  printf "%-25s KP: %s  Mesh: %s\n" "$d" "${kp:-N/A}" "${mesh:-N/A}"
done
