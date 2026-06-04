#!/bin/bash
# Auto-eval pipeline for G1 checkpoints at even-K milestones (8K, 10K, 12K, ..., 20K)
# - Pulls from the mounted storage at mercury dir
# - Evals each checkpoint with eval_video.py
# - Runs HO3D AUC eval
# - Submits extension job (10K→20K) once 10K appears
# - Self-terminates when 20K is complete

set +e

HAMER_DIR="/datadisk/t-zeyihuang/hamer_clean"
SRC_CKPT_DIR="/datadisk/t-zeyihuang/mercury-t-zeyihuang2/exp_g1_bidir_16f/checkpoints"
EVAL_SCRIPT="$HAMER_DIR/eval_video.py"
HO3D_EVAL_SCRIPT="/datadisk/t-zeyihuang/extpose_local/ho3d_eval/eval.py"
GT_DIR="$HAMER_DIR/ho3d_gt"
MODEL_CONFIG="$HAMER_DIR/checkpoints/g1_model_config.yaml"
LOG_FILE="$HAMER_DIR/auto_eval_g1.log"
EXT_SUBMITTED=0

# Milestones to eval (12K/14K no longer available on mount, skip to 16K)
MILESTONES=(16 18 20)

log() {
    echo "[$(date '+%Y-%m-%d %H:%M:%S')] $1" | tee -a "$LOG_FILE"
}

setup_checkpoint() {
    local N=$1
    local STEP=$((N * 1000))
    local DST_DIR="$HAMER_DIR/checkpoints/g1_${N}k"
    local DST_CKPT_DIR="$DST_DIR/checkpoints"
    local CKPT_FILE="epoch=0-step=${STEP}.ckpt"
    local CKPT_V1="epoch=0-step=${STEP}-v1.ckpt"
    
    # Use -v1 if available
    local SRC_FILE="$CKPT_FILE"
    if [ -f "$SRC_CKPT_DIR/$CKPT_V1" ]; then
        SRC_FILE="$CKPT_V1"
    fi
    
    mkdir -p "$DST_CKPT_DIR"
    if [ ! -f "$DST_DIR/model_config.yaml" ]; then
        cp "$MODEL_CONFIG" "$DST_DIR/model_config.yaml"
    fi
    # Always save as the standard name (without -v1)
    if [ ! -f "$DST_CKPT_DIR/$CKPT_FILE" ]; then
        if [ -f "$SRC_CKPT_DIR/$SRC_FILE" ]; then
            cp "$SRC_CKPT_DIR/$SRC_FILE" "$DST_CKPT_DIR/$CKPT_FILE"
        else
            log "WARNING: Source checkpoint not found, skipping copy"
        fi
    fi
}

run_eval_video() {
    local N=$1
    local STEP=$((N * 1000))
    local CKPT="checkpoints/g1_${N}k/checkpoints/epoch=0-step=${STEP}.ckpt"
    
    log "Running eval_video for G1 ${N}K..."
    cd "$HAMER_DIR"
    conda run --no-capture-output -n hamer python "$EVAL_SCRIPT" \
        --checkpoint "$CKPT" \
        --window_size 16 --chunk_size 16 --dataset HO3D-SEQ-VAL
    
    # Move result to named file
    local RESULT_DIR="$HAMER_DIR/results/g1_${N}k"
    mkdir -p "$RESULT_DIR"
    cp "$HAMER_DIR/results/ho3d-seq-val.json" "$RESULT_DIR/pred.json"
    log "Predictions saved to $RESULT_DIR/pred.json"
}

run_ho3d_eval() {
    local N=$1
    local RESULT_DIR="$HAMER_DIR/results/g1_${N}k"
    local EVAL_OUTPUT="$RESULT_DIR/eval_output"
    
    # Symlink GT files
    ln -sf "$GT_DIR/evaluation_xyz.json" "$RESULT_DIR/"
    ln -sf "$GT_DIR/evaluation_verts.json" "$RESULT_DIR/"
    mkdir -p "$EVAL_OUTPUT"
    
    log "Running HO3D AUC eval for G1 ${N}K..."
    cd /datadisk/t-zeyihuang/extpose_local/ho3d_eval
    conda run --no-capture-output -n hamer python3 "$HO3D_EVAL_SCRIPT" \
        "$RESULT_DIR" "$EVAL_OUTPUT" 2>&1 | grep -E "auc=|Evaluation" | tee -a "$LOG_FILE"
    
    log "HO3D eval complete for G1 ${N}K. Results in $EVAL_OUTPUT/"
}

submit_extension() {
    log "Submitting G1 extension job (10K→20K)..."
    cd "$HAMER_DIR"
    amlt run exp_g1_bidir_16f_ext.yaml frozen_tc_g1_bidir_16f_ext --description "G1 extension: resume from 10K, train to 20K" 2>&1 | tee -a "$LOG_FILE"
    EXT_SUBMITTED=1
    log "Extension job submitted."
}

log "=== G1 Auto-Eval Pipeline Started ==="
log "Milestones: ${MILESTONES[*]}"

for N in "${MILESTONES[@]}"; do
    STEP=$((N * 1000))
    CKPT_FILE="epoch=0-step=${STEP}.ckpt"
    CKPT_V1="epoch=0-step=${STEP}-v1.ckpt"
    
    log "Waiting for checkpoint: $CKPT_FILE"
    
    # Wait for checkpoint to appear (try source dir with both plain and -v1, or already local)
    LOCAL_CKPT="$HAMER_DIR/checkpoints/g1_${N}k/checkpoints/$CKPT_FILE"
    while [ ! -f "$SRC_CKPT_DIR/$CKPT_FILE" ] && [ ! -f "$SRC_CKPT_DIR/$CKPT_V1" ] && [ ! -f "$LOCAL_CKPT" ]; do
        sleep 60
    done
    
    # If already local, skip stabilization wait
    if [ -f "$LOCAL_CKPT" ]; then
        log "Checkpoint $CKPT_FILE already available locally"
    else
        # Prefer -v1 if it exists (from extension job)
        if [ -f "$SRC_CKPT_DIR/$CKPT_V1" ]; then
            CKPT_FILE="$CKPT_V1"
        fi
        
        # Wait longer for file to finish writing on remote mount
        sleep 120
        local_size=$(stat -c%s "$SRC_CKPT_DIR/$CKPT_FILE" 2>/dev/null || echo 0)
        sleep 60
        new_size=$(stat -c%s "$SRC_CKPT_DIR/$CKPT_FILE" 2>/dev/null || echo 0)
        while [ "$local_size" != "$new_size" ]; do
            sleep 60
            local_size=$new_size
            new_size=$(stat -c%s "$SRC_CKPT_DIR/$CKPT_FILE" 2>/dev/null || echo 0)
        done
    fi
    
    log "Checkpoint $CKPT_FILE is ready (${new_size} bytes)"
    
    # Setup and eval
    setup_checkpoint $N
    run_eval_video $N
    run_ho3d_eval $N
    
    # Extension already submitted
    if [ $N -eq 10 ] && [ $EXT_SUBMITTED -eq 0 ]; then
        log "Extension job already running, skipping submission."
        EXT_SUBMITTED=1
    fi
done

log "=== G1 Auto-Eval Pipeline Complete (all milestones through 20K done) ==="
