#!/usr/bin/env bash
# Stream-batch DexYCB chunking:
#   Copy batches of video dirs from fuse → chunk locally → write output LOCALLY → bulk upload at end
#
# Usage: bash scripts/chunk_dexycb_stream.sh

set -e

FUSE_INPUT="/datadisk/t-zeyihuang/mercury-t-zeyihuang2/data/hamer_training_data/video_data/dexs0-train"
LOCAL_BATCH="/datadisk/t-zeyihuang/dexycb_batch"
OUTPUT_DIR="/datadisk/t-zeyihuang/dexycb_chunked_output"
PYTHON="/home/t-zeyihuang/miniconda3/envs/hamer/bin/python"
SCRIPT="/datadisk/t-zeyihuang/hamer_clean/scripts/chunk_dataset.py"
BATCH_SIZE=500  # video dirs per batch (larger = less overhead)
CHUNK_SIZE=8
NUM_WORKERS=20

mkdir -p "$LOCAL_BATCH"
mkdir -p "$OUTPUT_DIR"

# Get list of all video dirs (cached to avoid repeated slow ls on fuse)
DIRLIST="/datadisk/t-zeyihuang/dexycb_dirlist.txt"
if [ ! -f "$DIRLIST" ]; then
    echo "Listing video dirs from fuse (this takes a while)..."
    ls "$FUSE_INPUT" | grep -v "chunked_data" > "$DIRLIST"
    echo "Found $(wc -l < "$DIRLIST") video dirs"
fi

TOTAL_DIRS=$(wc -l < "$DIRLIST")
echo "Total video dirs: $TOTAL_DIRS"

# Check resume state
RESUME_FILE="/datadisk/t-zeyihuang/dexycb_chunk_progress.txt"
START_LINE=1
if [ -f "$RESUME_FILE" ]; then
    START_LINE=$(cat "$RESUME_FILE")
    echo "Resuming from line $START_LINE"
fi

BATCH_NUM=0
while [ $START_LINE -le $TOTAL_DIRS ]; do
    END_LINE=$((START_LINE + BATCH_SIZE - 1))
    if [ $END_LINE -gt $TOTAL_DIRS ]; then
        END_LINE=$TOTAL_DIRS
    fi
    BATCH_NUM=$((BATCH_NUM + 1))
    
    echo ""
    echo "=========================================="
    echo "Batch $BATCH_NUM: dirs $START_LINE-$END_LINE / $TOTAL_DIRS"
    echo "=========================================="
    
    # Clean local batch dir
    rm -rf "$LOCAL_BATCH"/*
    
    # Copy batch of video dirs locally (parallel)
    echo "Copying batch from fuse (8 parallel)..."
    COPY_START=$(date +%s)
    sed -n "${START_LINE},${END_LINE}p" "$DIRLIST" | xargs -P 8 -I {} cp -r "$FUSE_INPUT/{}" "$LOCAL_BATCH/" 2>/dev/null || true
    COPY_END=$(date +%s)
    echo "  Copy done in $((COPY_END - COPY_START))s"
    
    # Run chunking on local batch → output to LOCAL disk
    echo "Chunking batch..."
    $PYTHON "$SCRIPT" \
        --input_dir "$LOCAL_BATCH" \
        --output_dir "$OUTPUT_DIR" \
        --chunk_size $CHUNK_SIZE \
        --num_workers $NUM_WORKERS \
        --resume
    
    # Update progress
    START_LINE=$((END_LINE + 1))
    echo "$START_LINE" > "$RESUME_FILE"
    
    # Clean up local batch
    rm -rf "$LOCAL_BATCH"/*
    
    echo "Batch $BATCH_NUM done. Next start: $START_LINE"
done

echo ""
echo "All batches done! Output at: $OUTPUT_DIR"
echo "Chunk count: $(ls $OUTPUT_DIR/chunk_*.npz 2>/dev/null | wc -l)"
echo ""
echo "Now upload to fuse..."
FUSE_OUTPUT="/datadisk/t-zeyihuang/mercury-t-zeyihuang2/data/hamer_training_data/video_data/dexs0-train/chunked_data"
mkdir -p "$FUSE_OUTPUT"
cp "$OUTPUT_DIR"/* "$FUSE_OUTPUT/"
echo "Upload done!"
rm -rf "$LOCAL_BATCH"
