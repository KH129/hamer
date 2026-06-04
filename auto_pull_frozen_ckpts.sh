#!/bin/bash
# Auto-pull new checkpoints from frozen experiment
SRC="/datadisk/t-zeyihuang/mercury-t-zeyihuang2/hamer_deconly_frozen_ho3d/checkpoints"
DST="/datadisk/t-zeyihuang/wds_deconly_frozen_ho3d_ckpt"
LOG="/datadisk/t-zeyihuang/wds_deconly_frozen_ho3d_ckpt/pull_log.txt"

mkdir -p "$DST"
echo "$(date): Starting auto-pull monitor" >> "$LOG"

while true; do
    # List remote checkpoints
    for f in "$SRC"/*.ckpt; do
        [ -f "$f" ] || continue
        fname=$(basename "$f")
        if [ ! -f "$DST/$fname" ]; then
            echo "$(date): Pulling $fname ..." >> "$LOG"
            cp "$f" "$DST/$fname" 2>> "$LOG"
            if [ $? -eq 0 ]; then
                echo "$(date): Done pulling $fname ($(du -h "$DST/$fname" | cut -f1))" >> "$LOG"
            else
                echo "$(date): FAILED to pull $fname" >> "$LOG"
            fi
        fi
    done
    # Check every 5 minutes
    sleep 300
done
