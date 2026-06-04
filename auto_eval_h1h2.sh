#!/bin/bash
# Auto-eval pipeline for H1 (encoder temporal) and H2 (decoder temporal) experiments
# Checks for checkpoints at 5K intervals up to 30K, evals each with eval_video.py + HO3D AUC
# Both use window_size=16, chunk_size=16

set +e

HAMER_DIR="/datadisk/t-zeyihuang/hamer_clean"
EVAL_SCRIPT="$HAMER_DIR/eval_video.py"
HO3D_EVAL_SCRIPT="/datadisk/t-zeyihuang/extpose_local/ho3d_eval/eval.py"
GT_DIR="$HAMER_DIR/ho3d_gt"
LOG_FILE="$HAMER_DIR/auto_eval_h1h2.log"

H1_SRC="/datadisk/t-zeyihuang/mercury-t-zeyihuang2/exp_h1_encoder_temporal"
H2_SRC="/datadisk/t-zeyihuang/mercury-t-zeyihuang2/exp_h2_decoder_temporal"

MILESTONES=(5 10 15 20 25 30)

log() {
    echo "[$(date '+%Y-%m-%d %H:%M:%S')] $1" | tee -a "$LOG_FILE"
}

setup_checkpoint() {
    local EXP=$1  # h1 or h2
    local N=$2
    local STEP=$((N * 1000))
    local DST_DIR="$HAMER_DIR/checkpoints/${EXP}_${N}k"
    local DST_CKPT_DIR="$DST_DIR/checkpoints"
    local CKPT_FILE="epoch=0-step=${STEP}.ckpt"
    
    if [ "$EXP" = "h1" ]; then
        local SRC_DIR="$H1_SRC"
    else
        local SRC_DIR="$H2_SRC"
    fi
    
    mkdir -p "$DST_CKPT_DIR"
    if [ ! -f "$DST_DIR/model_config.yaml" ]; then
        cp "$SRC_DIR/model_config.yaml" "$DST_DIR/model_config.yaml"
    fi
    if [ ! -f "$DST_CKPT_DIR/$CKPT_FILE" ]; then
        cp "$SRC_DIR/checkpoints/$CKPT_FILE" "$DST_CKPT_DIR/$CKPT_FILE"
    fi
}

run_eval_video() {
    local EXP=$1
    local N=$2
    local STEP=$((N * 1000))
    local CKPT="checkpoints/${EXP}_${N}k/checkpoints/epoch=0-step=${STEP}.ckpt"
    
    log "Running eval_video for ${EXP^^} ${N}K..."
    cd "$HAMER_DIR"
    conda run --no-capture-output -n hamer python "$EVAL_SCRIPT" \
        --checkpoint "$CKPT" \
        --window_size 16 --chunk_size 16 --dataset HO3D-SEQ-VAL
    
    if [ $? -ne 0 ]; then
        log "ERROR: eval_video failed for ${EXP^^} ${N}K"
        return 1
    fi
    
    local RESULT_DIR="$HAMER_DIR/results/${EXP}_${N}k"
    mkdir -p "$RESULT_DIR"
    cp "$HAMER_DIR/results/ho3d-seq-val.json" "$RESULT_DIR/pred.json"
    log "Predictions saved to $RESULT_DIR/pred.json"
}

run_ho3d_eval() {
    local EXP=$1
    local N=$2
    local RESULT_DIR="$HAMER_DIR/results/${EXP}_${N}k"
    local EVAL_OUTPUT="$RESULT_DIR/eval_output"
    
    ln -sf "$GT_DIR/evaluation_xyz.json" "$RESULT_DIR/"
    ln -sf "$GT_DIR/evaluation_verts.json" "$RESULT_DIR/"
    mkdir -p "$EVAL_OUTPUT"
    
    log "Running HO3D AUC eval for ${EXP^^} ${N}K..."
    cd /datadisk/t-zeyihuang/extpose_local/ho3d_eval
    conda run --no-capture-output -n hamer python3 "$HO3D_EVAL_SCRIPT" \
        "$RESULT_DIR" "$EVAL_OUTPUT" 2>&1 | grep -E "auc=|Evaluation" | tee -a "$LOG_FILE"
    
    log "HO3D eval complete for ${EXP^^} ${N}K."
}

wait_for_checkpoint() {
    local EXP=$1
    local N=$2
    local STEP=$((N * 1000))
    local CKPT_FILE="epoch=0-step=${STEP}.ckpt"
    
    if [ "$EXP" = "h1" ]; then
        local SRC_DIR="$H1_SRC/checkpoints"
    else
        local SRC_DIR="$H2_SRC/checkpoints"
    fi
    
    local LOCAL_CKPT="$HAMER_DIR/checkpoints/${EXP}_${N}k/checkpoints/$CKPT_FILE"
    
    # Wait for checkpoint
    while [ ! -f "$SRC_DIR/$CKPT_FILE" ] && [ ! -f "$LOCAL_CKPT" ]; do
        sleep 60
    done
    
    if [ -f "$LOCAL_CKPT" ]; then
        log "${EXP^^} ${N}K checkpoint already available locally"
        return 0
    fi
    
    # Stabilization wait for remote mount
    sleep 120
    local local_size=$(stat -c%s "$SRC_DIR/$CKPT_FILE" 2>/dev/null || echo 0)
    sleep 60
    local new_size=$(stat -c%s "$SRC_DIR/$CKPT_FILE" 2>/dev/null || echo 0)
    while [ "$local_size" != "$new_size" ]; do
        sleep 60
        local_size=$new_size
        new_size=$(stat -c%s "$SRC_DIR/$CKPT_FILE" 2>/dev/null || echo 0)
    done
    
    log "${EXP^^} ${N}K checkpoint ready (${new_size} bytes)"
}

log "=== H1/H2 Auto-Eval Pipeline Started ==="
log "H1: encoder temporal, H2: decoder temporal"
log "Milestones: ${MILESTONES[*]}K (window=16, chunk=16)"

# Process milestones - eval whichever is available first
for N in "${MILESTONES[@]}"; do
    for EXP in h1 h2; do
        log "Waiting for ${EXP^^} ${N}K checkpoint..."
        wait_for_checkpoint "$EXP" "$N"
        setup_checkpoint "$EXP" "$N"
        run_eval_video "$EXP" "$N"
        run_ho3d_eval "$EXP" "$N"
    done
done

log "=== H1/H2 Auto-Eval Pipeline Complete ==="
