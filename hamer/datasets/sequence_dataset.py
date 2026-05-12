"""
Sequential video dataset for HaMeR.

Loads pre-processed .npz chunks organized by video, samples temporal windows
of consecutive frames for sequential/video training.

Data format (per chunk .npz):
  img:            (F, 3, H, W) float32 - preprocessed images
  keypoints_2d:   (F, 21, 3)  float32 - 2D keypoints (x, y, conf)
  keypoints_3d:   (F, 21, 4)  float32 - 3D keypoints (x, y, z, conf)
  mano_params.*:  various     float32 - MANO parameters (betas, hand_pose, global_orient)
  has_mano_params:          (F,) object (dicts)
  mano_params_is_axis_angle: (F,) object (dicts)
  right:          (F,) object
  box_size:       (F,) object
  box_center:     (F, 2) float64
  ...
"""

import json
import os
import random
from collections import defaultdict, OrderedDict
from typing import Any, Dict, List, Optional

import numpy as np

from .dataset import Dataset


class SeqDataset(Dataset):
    """
    Video sequence dataset that loads pre-chunked .npz files.

    Each .npz chunk contains `frames_per_file` consecutive frames from a video.
    An index file (index2.jsonl) maps chunk_id -> chunk metadata.
    At __getitem__ time, we load a window of `window_size` consecutive frames
    spanning one or more chunks.
    """

    def __init__(
        self,
        cfg,
        dataset_file: str,
        img_dir: str = "",
        train: bool = True,
        window_size: int = None,
        window_stride: int = None,
        index_file: str = None,
        **kwargs,
    ):
        super().__init__()
        self.train = train
        self.cfg = cfg
        # Per-dataset window_size/stride (from dataset config) takes priority,
        # then global TRAIN.WINDOW_SIZE, then default 16/1
        self.window_size = window_size if window_size is not None else cfg.TRAIN.get("WINDOW_SIZE", 16)
        self.window_stride = window_stride if window_stride is not None else cfg.TRAIN.get("WINDOW_STRIDE", 1)

        # Path to chunked data directory
        self.chunk_dir = os.path.join(dataset_file, "chunked_data")
        # Support custom index file via INDEX_FILE config (for train/val splits)
        index_name = index_file or cfg.TRAIN.get("INDEX_FILE", "index2.jsonl")
        idx_file = os.path.join(self.chunk_dir, index_name)

        # Load index and build sequence list
        self.video_metadata = self._load_index(idx_file)
        self.valid_sequences = self._build_valid_sequences()
        print(
            f"SeqDataset: {len(self.video_metadata)} videos, "
            f"{len(self.valid_sequences)} valid windows (size={self.window_size}, stride={self.window_stride})"
        )

        # LRU cache for loaded chunks — avoids repeated np.load from blob/NFS
        # Only cache training-relevant keys (~6.3MB/chunk vs 21MB full)
        # Full dataset: 10395 chunks × 6.3MB ≈ 65GB (fits in H200 node 2TB RAM)
        self._chunk_cache: OrderedDict[str, Dict[str, np.ndarray]] = OrderedDict()
        self._cache_max_size = 12000  # > total chunks, effectively unlimited
        import threading
        self._cache_lock = threading.Lock()
        self._skip_keys = frozenset({
            'skeleton_img', 'skeleton_img_w_bg', 'mask',
            'imgname', 'data_name', '_scale', '_trans',
            'img_size', 'orig_keypoints_2d', 'keypoints_2d_patch',
            'chunk_id', 'length',
        })

        # Start background cache warmup — loads chunks in a daemon thread
        # so training can begin immediately (keeping GPUs active to avoid
        # Singularity idle detection). The 7200s fetch timeout in
        # ThreadedPrefetchLoader handles any slow initial loads.
        self._warmup_thread = None
        if not os.environ.get('HAMER_SKIP_WARMUP'):
            self._start_background_warmup()

        if train:
            random.seed(42)
            random.shuffle(self.valid_sequences)

    # ------------------------------------------------------------------
    # Cache warmup (background)
    # ------------------------------------------------------------------

    def _start_background_warmup(self):
        """Launch a daemon thread that pre-loads all chunks into the cache."""
        import threading
        self._warmup_thread = threading.Thread(
            target=self._warmup_cache, daemon=True
        )
        self._warmup_thread.start()

    def _warmup_cache(self):
        """Pre-load all chunks into memory to avoid blob I/O during training."""
        import time
        all_chunk_paths = set()
        for video_id, chunks in self.video_metadata.items():
            for chunk in chunks:
                all_chunk_paths.add(chunk["chunk_path"])

        total = len(all_chunk_paths)
        print(f"[SeqDataset] Background cache warmup: {total} chunks (~{total * 6.3 / 1000:.1f}GB)...")
        t0 = time.time()
        loaded = 0
        for i, path in enumerate(sorted(all_chunk_paths)):
            try:
                self._load_chunk(path)
                loaded += 1
            except Exception as e:
                print(f"[SeqDataset] WARNING: Failed to load chunk {path}: {e}")
            if (i + 1) % 500 == 0:
                elapsed = time.time() - t0
                rate = (i + 1) / elapsed
                eta = (total - i - 1) / rate
                print(f"[SeqDataset]   {i+1}/{total} chunks loaded ({rate:.1f} chunks/s, ETA {eta:.0f}s)")

        elapsed = time.time() - t0
        print(f"[SeqDataset] Cache warm done: {loaded}/{total} chunks in {elapsed:.0f}s "
              f"({loaded * 6.3 / 1000:.1f}GB in memory)")

    # ------------------------------------------------------------------
    # Index loading
    # ------------------------------------------------------------------

    def _load_index(self, index_file: str) -> Dict[str, List[Dict]]:
        """Load index2.jsonl → dict mapping video_id to sorted chunk list."""
        video_metadata: Dict[str, List[Dict]] = {}

        with open(index_file, "r") as f:
            for line in f:
                entry = json.loads(line.strip())
                video_id = entry["data_name"]
                if video_id not in video_metadata:
                    video_metadata[video_id] = []
                video_metadata[video_id].append(
                    {
                        "chunk_id": entry["chunk_id"],
                        "chunk_path": os.path.join(
                            self.chunk_dir, entry["chunk_path"]
                        ),
                        "length": entry["length"],
                    }
                )

        # Sort chunks within each video by chunk_id
        for vid in video_metadata:
            video_metadata[vid].sort(key=lambda x: x["chunk_id"])

        return video_metadata

    def _build_valid_sequences(self) -> List[tuple]:
        """
        Build list of (video_id, start_chunk_idx, start_frame_offset)
        for every valid window position, stepping by self.window_stride.
        """
        valid = []
        stride = self.window_stride
        for video_id, chunks in self.video_metadata.items():
            total_frames = sum(c["length"] for c in chunks)
            if total_frames < self.window_size:
                continue

            # Generate global start positions with the given stride
            for global_start in range(0, total_frames - self.window_size + 1, stride):
                # Convert global_start to (chunk_idx, frame_offset)
                cumulative = 0
                for chunk_idx, chunk in enumerate(chunks):
                    if cumulative + chunk["length"] > global_start:
                        frame_offset = global_start - cumulative
                        valid.append((video_id, chunk_idx, frame_offset))
                        break
                    cumulative += chunk["length"]
        return valid

    # ------------------------------------------------------------------
    # Chunk loading with LRU cache
    # ------------------------------------------------------------------

    def _load_chunk(self, chunk_path: str) -> Dict[str, np.ndarray]:
        """Load a chunk .npz, using an in-memory LRU cache to avoid repeated blob I/O.
        Thread-safe: background warmup and training dataloader may call concurrently."""
        with self._cache_lock:
            if chunk_path in self._chunk_cache:
                self._chunk_cache.move_to_end(chunk_path)
                return self._chunk_cache[chunk_path]

        # Retry with backoff for transient blob/NFS failures
        last_err = None
        for attempt in range(3):
            try:
                with np.load(chunk_path, allow_pickle=True) as npz:
                    data = {key: npz[key] for key in npz.files
                            if key not in self._skip_keys}
                break
            except Exception as e:
                last_err = e
                import time
                time.sleep(2 ** attempt)
        else:
            raise RuntimeError(f"Failed to load {chunk_path} after 3 attempts: {last_err}")

        with self._cache_lock:
            self._chunk_cache[chunk_path] = data
            if len(self._chunk_cache) > self._cache_max_size:
                self._chunk_cache.popitem(last=False)
        return data

    # ------------------------------------------------------------------
    # Data loading
    # ------------------------------------------------------------------

    def __len__(self) -> int:
        return len(self.valid_sequences)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        video_id, start_chunk_idx, start_frame_offset = self.valid_sequences[idx]
        chunks = self.video_metadata[video_id]

        collected: Dict[str, list] = defaultdict(list)
        remaining = self.window_size
        chunk_idx = start_chunk_idx
        frame_offset = start_frame_offset

        while remaining > 0 and chunk_idx < len(chunks):
            chunk_meta = chunks[chunk_idx]
            chunk_data = self._load_chunk(chunk_meta["chunk_path"])

            take = min(remaining, chunk_meta["length"] - frame_offset)

            for key in chunk_data:
                collected[key].append(
                    chunk_data[key][frame_offset : frame_offset + take]
                )

            remaining -= take
            chunk_idx += 1
            frame_offset = 0

        # Concatenate along temporal axis
        item = {}
        for key, parts in collected.items():
            try:
                item[key] = np.concatenate(parts, axis=0)
            except ValueError:
                item[key] = parts

        # Reconstruct nested mano_params dict
        item = self._process_mano_params(item)

        assert item["img"].shape[0] == self.window_size, (
            f"Expected {self.window_size} frames, got {item['img'].shape[0]}"
        )

        # Clean up metadata keys not needed for training
        item.pop("imgname", None)
        item.pop("data_name", None)

        # Ensure correct dtypes
        item["right"] = item["right"].astype(np.float32)
        item["box_size"] = item["box_size"].astype(np.float32)

        return item

    # ------------------------------------------------------------------
    # MANO parameter processing
    # ------------------------------------------------------------------

    @staticmethod
    def _process_mano_params(item: Dict) -> Dict:
        """
        Convert flat 'mano_params.X' keys into nested dict item['mano_params']['X'].
        Also stack has_mano_params / mano_params_is_axis_angle if they are lists of dicts.
        """
        mano = {}
        mano_keys = [k for k in list(item.keys()) if k.startswith("mano_params.")]
        for k in mano_keys:
            mano[k[len("mano_params.") :]] = item.pop(k)
        if mano:
            item["mano_params"] = mano

        for special_key in ("has_mano_params", "mano_params_is_axis_angle"):
            if special_key in item and len(item[special_key]) > 0:
                lod = item[special_key]
                if isinstance(lod[0], dict):
                    out = {}
                    for key in lod[0].keys():
                        vals = [d[key] for d in lod]
                        try:
                            out[key] = np.stack(vals, axis=0)
                        except ValueError:
                            out[key] = np.concatenate(vals, axis=0)
                    item[special_key] = out

        return item

    # ------------------------------------------------------------------
    # WebDataset compatibility (called by create_webdataset)
    # ------------------------------------------------------------------

    @staticmethod
    def load_tars_as_webdataset(cfg, urls, train: bool, **kwargs):
        """Compatibility shim: SeqDataset doesn't use tars but needs this interface."""
        return SeqDataset(cfg, dataset_file=urls, train=train, **kwargs)
