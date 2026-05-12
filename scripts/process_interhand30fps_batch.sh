#!/bin/bash
# Process InterHand 30fps per-capture to manage disk space.
# For each capture: chunk → WebDataset → delete chunks
set -e

SCRIPT_DIR="/datadisk/t-zeyihuang/hamer_clean/scripts"
IMAGE_DIR="/home/t-zeyihuang/interhand30fps_images/train"
ANNOT_DIR="/datadisk/t-zeyihuang/interhand_30fps_annotations/annotations/train"
CHUNK_DIR="/home/t-zeyihuang/interhand30fps_chunked"
WDS_DIR="/home/t-zeyihuang/webdataset_shards/interhand30fps-train"

mkdir -p "$WDS_DIR"

CAPTURES="0 1 2 3 4 5 6 7 8 9"

for CAP in $CAPTURES; do
    echo "========================================="
    echo "Processing Capture$CAP"
    echo "========================================="
    
    CAPTURE_CHUNK_DIR="${CHUNK_DIR}/Capture${CAP}"
    mkdir -p "$CAPTURE_CHUNK_DIR"
    
    # Step 1: Export + chunk with float16
    echo "[Capture$CAP] Step 1: Export + chunk..."
    conda run -n hamer python "$SCRIPT_DIR/export_interhand30fps_direct.py" \
        --image_dir "$IMAGE_DIR" \
        --annot_dir "$ANNOT_DIR" \
        --output_dir "$CAPTURE_CHUNK_DIR" \
        --min_frames 128 \
        --chunk_size 8 \
        --captures "$CAP" \
        --float16
    
    echo "[Capture$CAP] Step 1 done. Chunks:"
    du -sh "$CAPTURE_CHUNK_DIR"
    wc -l "${CAPTURE_CHUNK_DIR}/index2.jsonl"
    
    # Step 2: Convert chunks to WebDataset
    echo "[Capture$CAP] Step 2: Convert to WebDataset..."
    conda run -n hamer python "$SCRIPT_DIR/convert_to_webdataset.py" \
        --chunked_dir "$CAPTURE_CHUNK_DIR" \
        --output_dir "$WDS_DIR" \
        --window_size 128 \
        --stride 64 \
        --windows_per_shard 100 \
        --append
    
    echo "[Capture$CAP] Step 2 done. WebDataset shards:"
    du -sh "$WDS_DIR"
    
    # Step 3: Delete chunks to free space
    echo "[Capture$CAP] Step 3: Cleaning up chunks..."
    rm -rf "$CAPTURE_CHUNK_DIR"
    
    echo "[Capture$CAP] Done!"
    df -h /home | tail -1
    echo ""
done

echo "========================================="
echo "All captures processed!"
echo "Final WebDataset:"
du -sh "$WDS_DIR"
ls "$WDS_DIR"/*.tar | wc -l
echo "shards"
