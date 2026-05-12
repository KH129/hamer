#!/bin/bash
# Monitor v8 and v9 jobs, report status every 2 minutes
cd /datadisk/t-zeyihuang/hamer_clean

while true; do
    echo "=== $(date) ==="
    amlt list 2>&1 | grep -E "v[89]" | grep "w128c16" | grep -v "enc_ndv4"
    echo ""
    sleep 120
done
