#!/bin/bash
# Auto-eval pipeline: detect new checkpoints → generate pred.json → run official eval
# Usage: bash auto_eval_ho3d.sh [--once] (default: loop every 5 min)

set -uo pipefail

RESULTS_DIR="/datadisk/t-zeyihuang/hamer_clean/results"
EVAL_SCRIPT="/datadisk/t-zeyihuang/extpose_local/ho3d_eval/eval.py"
GT_DIR="/datadisk/t-zeyihuang/hamer_clean/ho3d_gt"
PRED_SCRIPT="/datadisk/t-zeyihuang/hamer_clean/generate_ho3d_pred.py"
HAMER_DIR="/datadisk/t-zeyihuang/hamer_clean"
CONDA_ENV="hamer"
LOG="/datadisk/t-zeyihuang/hamer_clean/auto_eval.log"

# Checkpoint directories
FROZEN_TC_DIR="/datadisk/t-zeyihuang/wds_deconly_frozen_tc_ho3d_ckpt"
FROZEN_DIR="/datadisk/t-zeyihuang/wds_deconly_frozen_ho3d_ckpt"

# Only evaluate these milestone steps
FROZEN_TC_MILESTONES="35000 40000 50000 60000 75000 100000"
FROZEN_MILESTONES="15000 20000 25000 30000"

# Expected checkpoint size (at least 1.5 GB to be valid)
MIN_CKPT_SIZE=$((2000 * 1024 * 1024))

LOOP=true
[[ "${1:-}" == "--once" ]] && LOOP=false

log() { echo "[$(date '+%Y-%m-%d %H:%M:%S')] $*" | tee -a "$LOG"; }

# Extract step number from checkpoint filename
get_step() {
    echo "$1" | grep -oP 'step=\K[0-9]+'
}

# Check if a checkpoint file is valid (not truncated)
is_valid_ckpt() {
    local f="$1"
    local size
    size=$(stat -c%s "$f" 2>/dev/null || echo 0)
    [[ $size -ge $MIN_CKPT_SIZE ]]
}

# Run pred generation + eval for a single checkpoint
eval_checkpoint() {
    local ckpt_path="$1"
    local experiment="$2"  # "frozen_tc" or "frozen"
    local step
    step=$(get_step "$(basename "$ckpt_path")")
    local result_name="ho3d_${experiment}_step${step}"
    local result_dir="${RESULTS_DIR}/${result_name}"

    # Skip if already has eval_output
    if [[ -f "${result_dir}/eval_output/scores.txt" ]]; then
        log "SKIP $result_name — already evaluated"
        return 0
    fi

    # Check ckpt validity
    if ! is_valid_ckpt "$ckpt_path"; then
        log "SKIP $result_name — checkpoint too small (truncated?)"
        return 1
    fi

    log "START $result_name"

    # Step 1: Generate pred.json
    if [[ ! -f "${result_dir}/pred.json" ]]; then
        log "  Generating pred.json for $result_name ..."
        mkdir -p "$result_dir"
        cd "$HAMER_DIR"
        conda run -n "$CONDA_ENV" python3 "$PRED_SCRIPT" \
            --checkpoint "$ckpt_path" \
            --output_dir "$result_dir" \
            --window_size 128 \
            --chunk_size 16 \
            2>&1 | tee -a "$LOG"
        if [[ ! -f "${result_dir}/pred.json" ]]; then
            log "  FAILED to generate pred.json for $result_name"
            return 1
        fi
        log "  pred.json generated for $result_name"
    else
        log "  pred.json already exists for $result_name"
    fi

    # Step 2: Symlink GT files
    ln -sf "${GT_DIR}/evaluation_xyz.json" "${result_dir}/evaluation_xyz.json"
    ln -sf "${GT_DIR}/evaluation_verts.json" "${result_dir}/evaluation_verts.json"

    # Step 3: Run official eval
    log "  Running official HO3D eval for $result_name ..."
    mkdir -p "${result_dir}/eval_output"
    cd /datadisk/t-zeyihuang/extpose_local/ho3d_eval
    conda run -n "$CONDA_ENV" python3 "$EVAL_SCRIPT" \
        "$result_dir" \
        "${result_dir}/eval_output" \
        --version v2 \
        2>&1 | tee -a "$LOG"

    if [[ -f "${result_dir}/eval_output/scores.txt" ]]; then
        log "  ✅ $result_name eval complete:"
        # Extract key metrics
        local kp_auc mesh_auc f5mm f15mm
        kp_auc=$(grep 'xyz_procrustes_al_auc3d' "${result_dir}/eval_output/scores.txt" | awk '{print $2}')
        mesh_auc=$(grep 'mesh_al_auc3d' "${result_dir}/eval_output/scores.txt" | awk '{print $2}')
        f5mm=$(grep 'f_al_score_5' "${result_dir}/eval_output/scores.txt" | awk '{print $2}')
        f15mm=$(grep 'f_al_score_15' "${result_dir}/eval_output/scores.txt" | awk '{print $2}')
        log "     KP AUC=${kp_auc} | Mesh AUC=${mesh_auc} | F@5mm=${f5mm} | F@15mm=${f15mm}"
    else
        log "  ❌ $result_name eval FAILED — no scores.txt"
        return 1
    fi
}

# Print summary table of all results for an experiment
print_summary() {
    local experiment="$1"
    log ""
    log "========== ${experiment} RESULTS SUMMARY =========="
    printf "%-8s | %-10s | %-10s | %-10s | %-10s\n" "Step" "KP AUC" "Mesh AUC" "F@5mm" "F@15mm" | tee -a "$LOG"
    printf "%-8s-+-%-10s-+-%-10s-+-%-10s-+-%-10s\n" "--------" "----------" "----------" "----------" "----------" | tee -a "$LOG"
    
    for scores_file in $(ls "${RESULTS_DIR}"/ho3d_${experiment}_step*/eval_output/scores.txt 2>/dev/null | sort -t'p' -k2 -n); do
        local dir_name
        dir_name=$(basename "$(dirname "$(dirname "$scores_file")")")
        local step
        step=$(echo "$dir_name" | grep -oP 'step\K[0-9]+')
        local kp_auc mesh_auc f5mm f15mm
        kp_auc=$(grep 'xyz_procrustes_al_auc3d' "$scores_file" | awk '{printf "%.4f", $2}')
        mesh_auc=$(grep 'mesh_al_auc3d' "$scores_file" | awk '{printf "%.4f", $2}')
        f5mm=$(grep 'f_al_score_5' "$scores_file" | awk '{printf "%.4f", $2}')
        f15mm=$(grep 'f_al_score_15' "$scores_file" | awk '{printf "%.4f", $2}')
        printf "%-8s | %-10s | %-10s | %-10s | %-10s\n" "${step}" "$kp_auc" "$mesh_auc" "$f5mm" "$f15mm" | tee -a "$LOG"
    done
    log "================================================="
}

# Main loop
run_cycle() {
    log "=== Checking for new checkpoints ==="

    # Frozen+TC checkpoints — only milestones
    for step in $FROZEN_TC_MILESTONES; do
        ckpt=$(ls "$FROZEN_TC_DIR"/epoch=*-step=${step}.ckpt 2>/dev/null | head -1)
        [[ -n "$ckpt" && -f "$ckpt" ]] || continue
        eval_checkpoint "$ckpt" "frozen_tc" || true
    done

    # Frozen (no TC) checkpoints — only milestones
    for step in $FROZEN_MILESTONES; do
        # Handle -v1 suffix in filename
        ckpt=$(ls "$FROZEN_DIR"/epoch=*-step=${step}.ckpt "$FROZEN_DIR"/epoch=*-step=${step}-v1.ckpt 2>/dev/null | head -1)
        [[ -n "$ckpt" && -f "$ckpt" ]] || continue
        eval_checkpoint "$ckpt" "frozen" || true
    done

    # Print summaries
    print_summary "frozen_tc"
    print_summary "frozen"
}

run_cycle

if $LOOP; then
    while true; do
        log "Sleeping 300s before next check..."
        sleep 300
        run_cycle
    done
fi
