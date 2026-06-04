#!/bin/bash
SRC="/datadisk/t-zeyihuang/mercury-t-zeyihuang2/hamer_deconly_frozen_tc_ho3d/checkpoints"
DST="/datadisk/t-zeyihuang/wds_deconly_frozen_tc_ho3d_ckpt"
LOG="$DST/pull_log.txt"
mkdir -p "$DST"
echo "$(date): Starting auto-pull monitor for frozen+TC" >> "$LOG"
while true; do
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
    sleep 300
done
