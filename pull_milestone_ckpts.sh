#!/bin/bash
# Automatically pull milestone checkpoints from blob storage for evaluation.
# Monitors both frozen+TC (30K->100K) and frozen (10K->30K) resume jobs.
# Run in background: nohup bash pull_milestone_ckpts.sh &

STORAGE_ACCOUNT="igshare"
CONTAINER="t-zeyihuang"
AUTH="--auth-mode login"

# Frozen+TC milestones (resume from 30K)
FROZEN_TC_BLOB_PREFIX="hamer_deconly_frozen_tc_ho3d/checkpoints"
FROZEN_TC_LOCAL="/datadisk/t-zeyihuang/wds_deconly_frozen_tc_ho3d_ckpt"
FROZEN_TC_MILESTONES=(35000 40000 50000 60000 75000 100000)

# Frozen (no TC) milestones (resume from 10K)
FROZEN_BLOB_PREFIX="hamer_deconly_frozen_ho3d/checkpoints"
FROZEN_LOCAL="/datadisk/t-zeyihuang/wds_deconly_frozen_ho3d_ckpt"
FROZEN_MILESTONES=(15000 20000 25000 30000)

POLL_INTERVAL=300  # 5 minutes
LOG_FILE="/datadisk/t-zeyihuang/hamer_clean/pull_milestone_ckpts.log"

mkdir -p "$FROZEN_TC_LOCAL" "$FROZEN_LOCAL"

log() {
    echo "[$(date '+%Y-%m-%d %H:%M:%S')] $*" | tee -a "$LOG_FILE"
}

pull_checkpoint() {
    local blob_prefix="$1"
    local local_dir="$2"
    local step="$3"

    # Find the blob name matching this step (epoch varies)
    local blob_name
    blob_name=$(az storage blob list --account-name "$STORAGE_ACCOUNT" \
        --container-name "$CONTAINER" --prefix "$blob_prefix/" \
        $AUTH --query "[?contains(name, 'step=${step}.ckpt') && !contains(name, '-v')].name" \
        -o tsv 2>/dev/null | head -1)

    if [ -z "$blob_name" ]; then
        return 1  # Not available yet
    fi

    local filename
    filename=$(basename "$blob_name")
    local local_path="$local_dir/$filename"

    if [ -f "$local_path" ]; then
        return 2  # Already downloaded
    fi

    log "Downloading: $blob_name -> $local_path"
    local tmp_path="${local_path}.tmp"
    az storage blob download --account-name "$STORAGE_ACCOUNT" \
        --container-name "$CONTAINER" --name "$blob_name" \
        --file "$tmp_path" $AUTH --no-progress 2>>"$LOG_FILE"
    
    local dl_size
    dl_size=$(stat -c%s "$tmp_path" 2>/dev/null || echo 0)
    if [ "$dl_size" -gt 1000000000 ]; then
        mv "$tmp_path" "$local_path"
        local size_gb
        size_gb=$(python3 -c "print(f'{$dl_size/1e9:.2f}')")
        log "Downloaded: $filename (${size_gb} GB)"
        return 0
    else
        rm -f "$tmp_path"
        log "FAILED/truncated download: $blob_name (${dl_size} bytes)"
        return 3
    fi
}

log "=== Milestone checkpoint monitor started ==="
log "Frozen+TC milestones: ${FROZEN_TC_MILESTONES[*]}"
log "Frozen milestones: ${FROZEN_MILESTONES[*]}"

# Track which milestones are done
declare -A done_tc done_frozen

while true; do
    all_done=true

    # Check frozen+TC milestones
    for step in "${FROZEN_TC_MILESTONES[@]}"; do
        [ "${done_tc[$step]}" = "1" ] && continue
        pull_checkpoint "$FROZEN_TC_BLOB_PREFIX" "$FROZEN_TC_LOCAL" "$step"
        rc=$?
        if [ $rc -eq 0 ]; then
            log "✅ Frozen+TC step $step pulled successfully"
            done_tc[$step]=1
        elif [ $rc -eq 2 ]; then
            done_tc[$step]=1
        else
            all_done=false
        fi
    done

    # Check frozen milestones
    for step in "${FROZEN_MILESTONES[@]}"; do
        [ "${done_frozen[$step]}" = "1" ] && continue
        pull_checkpoint "$FROZEN_BLOB_PREFIX" "$FROZEN_LOCAL" "$step"
        rc=$?
        if [ $rc -eq 0 ]; then
            log "✅ Frozen step $step pulled successfully"
            done_frozen[$step]=1
        elif [ $rc -eq 2 ]; then
            done_frozen[$step]=1
        else
            all_done=false
        fi
    done

    if $all_done; then
        log "=== All milestone checkpoints pulled! Monitor exiting. ==="
        break
    fi

    log "Sleeping ${POLL_INTERVAL}s before next check..."
    sleep "$POLL_INTERVAL"
done
