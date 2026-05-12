"""
Sequential video WebDataset for HaMeR.

Loads pre-packed temporal windows from WebDataset tar shards.
Each sample in the tar is a single .npz file containing a complete
temporal window (e.g., 128 frames) with images, keypoints, and MANO params.

This is the streaming counterpart to SeqDataset (which loads from raw
chunked NPZ on blob/NFS). The windows are pre-assembled during the
convert_to_webdataset.py pipeline, so no windowing logic is needed here.
"""

import io
import os
from typing import Any, Dict, List

import numpy as np
import webdataset as wds

from .dataset import Dataset
from .image_dataset import expand_urls

# Fields to load from each window NPZ (skip large metadata-only fields)
KEEP_FIELDS = {
    "img", "keypoints_2d", "keypoints_3d",
    "mano_params.global_orient", "mano_params.hand_pose", "mano_params.betas",
    "has_mano_params", "mano_params_is_axis_angle",
    "right", "box_size", "box_center",
}


def decode_npz(sample: Dict) -> Dict:
    """Decode a WebDataset sample containing a .npz file into a numpy dict."""
    npz_bytes = sample.get("npz")
    if npz_bytes is None:
        raise ValueError(f"Sample {sample.get('__key__', '?')} has no .npz")

    with np.load(io.BytesIO(npz_bytes), allow_pickle=False) as npz:
        data = {}
        for key in npz.files:
            if key in KEEP_FIELDS:
                arr = npz[key]
                # Convert float16 images to float32 for training
                if key == "img" and arr.dtype == np.float16:
                    arr = arr.astype(np.float32)
                data[key] = arr

    # Reconstruct nested mano_params dict
    mano = {}
    mano_keys = [k for k in list(data.keys()) if k.startswith("mano_params.")]
    for k in mano_keys:
        mano[k[len("mano_params."):]] = data.pop(k)
    if mano:
        data["mano_params"] = mano

    # Ensure correct dtypes
    if "right" in data:
        data["right"] = data["right"].astype(np.float32)
    if "box_size" in data:
        data["box_size"] = data["box_size"].astype(np.float32)

    return data


class SeqWebDataset(Dataset):
    """
    WebDataset-based sequential video dataset.

    Each tar shard contains pre-packed temporal windows as .npz files.
    Uses wds.WebDataset for efficient streaming I/O with DDP-aware
    shard splitting and optional resampling for infinite training.
    """

    def __init__(self, cfg, **kwargs):
        super().__init__()

    @staticmethod
    def load_tars_as_webdataset(
        cfg,
        urls: str | List[str],
        train: bool,
        resampled: bool = False,
        epoch_size: int = None,
        window_size: int = None,
        **kwargs,
    ):
        """
        Build a WebDataset pipeline for streaming sequential video data.

        Args:
            cfg: Model config (CfgNode).
            urls: Shard URL pattern(s) with brace expansion support.
            train: Whether this is for training (enables shuffling/resampling).
            resampled: If True, resample shards infinitely (for training).
            epoch_size: Number of samples per epoch (enables resampled if set).
            window_size: Expected temporal window size (for validation only).
        """
        if epoch_size is not None:
            resampled = True

        dataset = wds.WebDataset(
            expand_urls(urls),
            nodesplitter=wds.split_by_node,
            shardshuffle=True,
            resampled=resampled,
        )

        if train:
            # Small buffer: each 128-frame window is ~25MB in float32
            dataset = dataset.shuffle(50)

        # Decode: raw bytes → numpy dict
        dataset = dataset.map(decode_npz)

        # Validate window size if specified
        if window_size is not None:
            def check_window(sample):
                t = sample["img"].shape[0]
                if t != window_size:
                    raise ValueError(
                        f"Expected window_size={window_size}, got {t}"
                    )
                return sample
            dataset = dataset.map(check_window)

        if epoch_size is not None:
            dataset = dataset.with_epoch(epoch_size)

        return dataset
