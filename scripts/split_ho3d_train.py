"""
Split HO3D-train chunked data into train/val subsets by holding out
one video per object category for validation.

Creates two new index files:
  - index2_train.jsonl (subset of chunks for training videos)
  - index2_val.jsonl   (subset of chunks for held-out validation videos)

These can be used with SeqDataset by pointing URLS to the same chunked_data
directory but using a different index file.

Usage:
  python scripts/split_ho3d_train.py \
    --index /path/to/ho3d-train/chunked_data/index2.jsonl \
    --output_dir /path/to/ho3d-train/chunked_data/
"""
import argparse
import json
import os
from collections import defaultdict


def get_object_group(video_name):
    """Extract object category from video name (e.g., ABF10 -> ABF1)."""
    # Video names are like ABF10, BB14, GPMF14, etc.
    # The object is the prefix before the last digit(s) representing the sequence
    name = video_name
    # Strip trailing digits to get the object+subject prefix
    while name and name[-1].isdigit():
        name = name[:-1]
    return name


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--index', required=True, help='Path to index2.jsonl')
    parser.add_argument('--output_dir', required=True, help='Directory to write split index files')
    parser.add_argument('--val_ratio', type=float, default=0.2, help='Approx fraction for val (default: hold out last video per object)')
    args = parser.parse_args()

    # Load all entries
    entries = []
    with open(args.index) as f:
        for line in f:
            if line.strip():
                entries.append(json.loads(line))

    # Group by video
    video_entries = defaultdict(list)
    for e in entries:
        video_entries[e['data_name']].append(e)

    # Group videos by object category
    objects = defaultdict(list)
    for video_name in sorted(video_entries.keys()):
        short_name = video_name.split('/')[-1]
        obj = get_object_group(short_name)
        objects[obj].append(video_name)

    # Hold out last video from each object group (ensures diversity)
    val_videos = set()
    train_videos = set()
    for obj, vids in sorted(objects.items()):
        if len(vids) >= 2:
            val_videos.add(vids[-1])
            train_videos.update(vids[:-1])
        else:
            # Only 1 video for this object — keep in train
            train_videos.update(vids)

    # Write split index files
    train_entries = [e for e in entries if e['data_name'] in train_videos]
    val_entries = [e for e in entries if e['data_name'] in val_videos]

    train_path = os.path.join(args.output_dir, 'index2_train.jsonl')
    val_path = os.path.join(args.output_dir, 'index2_val.jsonl')

    with open(train_path, 'w') as f:
        for e in train_entries:
            f.write(json.dumps(e) + '\n')

    with open(val_path, 'w') as f:
        for e in val_entries:
            f.write(json.dumps(e) + '\n')

    # Summary
    train_frames = sum(e['length'] for e in train_entries)
    val_frames = sum(e['length'] for e in val_entries)
    print(f'Split complete:')
    print(f'  Train: {len(train_videos)} videos, {len(train_entries)} chunks, {train_frames} frames')
    print(f'  Val:   {len(val_videos)} videos, {len(val_entries)} chunks, {val_frames} frames')
    print(f'  Val videos: {sorted([v.split("/")[-1] for v in val_videos])}')
    print(f'  Written: {train_path}')
    print(f'  Written: {val_path}')


if __name__ == '__main__':
    main()
