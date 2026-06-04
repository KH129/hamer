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

wait_and_copy() {
  local blob_path=$1 local_path=$2 label=$3
  echo "Waiting for $label..."
  while [ ! -f "$blob_path" ]; do
    sleep 60
    echo "  still waiting for $label..."
  done
  echo "  $label found, copying..."
  cp "$blob_path" "$local_path"
  echo "  $label copied."
}

# B3 5K and 10K (already available)
eval_one /datadisk/t-zeyihuang/exp_b3_fully_bidirectional_ckpt/checkpoints/epoch=0-step=5000.ckpt b3_bidir_5k
eval_one /datadisk/t-zeyihuang/exp_b3_fully_bidirectional_ckpt/checkpoints/epoch=0-step=10000.ckpt b3_bidir_10k

# B4 5K (available now)
eval_one /datadisk/t-zeyihuang/exp_b4_causal_enc_bidir_dec_ckpt/checkpoints/epoch=0-step=5000.ckpt b4_causal_enc_bidir_dec_5k

# Wait for B4 10K then eval
wait_and_copy \
  "/datadisk/t-zeyihuang/mercury-t-zeyihuang2/exp_b4_causal_enc_bidir_dec/checkpoints/epoch=0-step=10000.ckpt" \
  "/datadisk/t-zeyihuang/exp_b4_causal_enc_bidir_dec_ckpt/checkpoints/epoch=0-step=10000.ckpt" \
  "B4 10K"
eval_one /datadisk/t-zeyihuang/exp_b4_causal_enc_bidir_dec_ckpt/checkpoints/epoch=0-step=10000.ckpt b4_causal_enc_bidir_dec_10k

# C1 5K (available now)
eval_one /datadisk/t-zeyihuang/exp_c1_frozen_bb_tc_loss_ckpt/checkpoints/epoch=0-step=5000.ckpt c1_tc_loss_5k

# Wait for C1 10K then eval
wait_and_copy \
  "/datadisk/t-zeyihuang/mercury-t-zeyihuang2/exp_c1_frozen_bb_tc_loss/checkpoints/epoch=0-step=10000.ckpt" \
  "/datadisk/t-zeyihuang/exp_c1_frozen_bb_tc_loss_ckpt/checkpoints/epoch=0-step=10000.ckpt" \
  "C1 10K"
eval_one /datadisk/t-zeyihuang/exp_c1_frozen_bb_tc_loss_ckpt/checkpoints/epoch=0-step=10000.ckpt c1_tc_loss_10k

echo "========== B3/B4/C1 SUMMARY =========="
for d in b3_bidir_5k b3_bidir_10k b4_causal_enc_bidir_dec_5k b4_causal_enc_bidir_dec_10k c1_tc_loss_5k c1_tc_loss_10k; do
  kp=$(grep "xyz_procrustes_al_auc3d" "$RESULTS_DIR/$d/eval_output/scores.txt" 2>/dev/null | awk '{print $2}')
  mesh=$(grep "mesh_al_auc3d" "$RESULTS_DIR/$d/eval_output/scores.txt" 2>/dev/null | awk '{print $2}')
  printf "%-35s KP: %s  Mesh: %s\n" "$d" "${kp:-N/A}" "${mesh:-N/A}"
done
