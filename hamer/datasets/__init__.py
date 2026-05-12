from typing import Dict, Optional
import os
import random

import torch
import numpy as np
import pytorch_lightning as pl
from yacs.config import CfgNode

import webdataset as wds
from ..configs import to_lower
from .dataset import Dataset
from .image_dataset import ImageDataset
from .mocap_dataset import MoCapDataset
from .sequence_dataset import SeqDataset
from .seq_webdataset import SeqWebDataset

def create_dataset(cfg: CfgNode, dataset_cfg: CfgNode, train: bool = True, **kwargs) -> Dataset:
    """
    Instantiate a dataset from a config file.
    Args:
        cfg (CfgNode): Model configuration file.
        dataset_cfg (CfgNode): Dataset configuration info.
        train (bool): Variable to select between train and val datasets.
    """

    dataset_type = Dataset.registry[dataset_cfg.TYPE]
    return dataset_type(cfg, **to_lower(dataset_cfg), train=train, **kwargs)

def create_webdataset(cfg: CfgNode, dataset_cfg: CfgNode, train: bool = True) -> Dataset:
    """
    Like `create_dataset` but load data from tars.
    """
    dataset_type = Dataset.registry[dataset_cfg.TYPE]
    return dataset_type.load_tars_as_webdataset(cfg, **to_lower(dataset_cfg), train=train)


class MixedWebDataset(wds.WebDataset):
    def __init__(self, cfg: CfgNode, dataset_cfg: CfgNode, train: bool = True) -> None:
        super(wds.WebDataset, self).__init__()
        dataset_list = cfg.DATASETS.TRAIN if train else cfg.DATASETS.VAL
        datasets = [create_webdataset(cfg, dataset_cfg[dataset], train=train) for dataset, v in dataset_list.items()]
        weights = np.array([v.WEIGHT for dataset, v in dataset_list.items()])
        weights = weights / weights.sum()  # normalize
        self.append(wds.RandomMix(datasets, weights))

class HAMERDataModule(pl.LightningDataModule):

    def __init__(self, cfg: CfgNode, dataset_cfg: CfgNode) -> None:
        """
        Initialize LightningDataModule for HAMER training
        Args:
            cfg (CfgNode): Config file as a yacs CfgNode containing necessary dataset info.
            dataset_cfg (CfgNode): Dataset configuration file
        """
        super().__init__()
        self.cfg = cfg
        self.dataset_cfg = dataset_cfg
        self.train_dataset = None
        self.val_dataset = None
        self.test_dataset = None
        self.mocap_dataset = None

    def setup(self, stage: Optional[str] = None) -> None:
        """
        Load datasets necessary for training
        Args:
            cfg (CfgNode): Config file as a yacs CfgNode containing necessary dataset info.
        """
        if self.train_dataset == None:
            self.train_dataset = MixedWebDataset(self.cfg, self.dataset_cfg, train=True).with_epoch(100_000).shuffle(4000)
            self.val_dataset = MixedWebDataset(self.cfg, self.dataset_cfg, train=False).shuffle(4000)
            self.mocap_dataset = MoCapDataset(**to_lower(self.dataset_cfg[self.cfg.DATASETS.MOCAP]))

    def train_dataloader(self) -> Dict:
        """
        Setup training data loader.
        Returns:
            Dict: Dictionary containing image and mocap data dataloaders
        """
        train_dataloader = torch.utils.data.DataLoader(self.train_dataset, self.cfg.TRAIN.BATCH_SIZE, drop_last=True, num_workers=self.cfg.GENERAL.NUM_WORKERS, prefetch_factor=self.cfg.GENERAL.PREFETCH_FACTOR)
        mocap_dataloader = torch.utils.data.DataLoader(self.mocap_dataset, self.cfg.TRAIN.NUM_TRAIN_SAMPLES * self.cfg.TRAIN.BATCH_SIZE, shuffle=True, drop_last=True, num_workers=1)
        return {'img': train_dataloader, 'mocap': mocap_dataloader}

    def val_dataloader(self) -> torch.utils.data.DataLoader:
        """
        Setup val data loader.
        Returns:
            torch.utils.data.DataLoader: Validation dataloader  
        """
        val_dataloader = torch.utils.data.DataLoader(self.val_dataset, self.cfg.TRAIN.BATCH_SIZE, drop_last=True, num_workers=self.cfg.GENERAL.NUM_WORKERS)
        return val_dataloader


class LoopingIterableDataset(torch.utils.data.IterableDataset):
    """Wraps a finite map-style dataset into an infinite IterableDataset."""

    def __init__(self, dataset):
        super().__init__()
        self._dataset = dataset
        self._length = len(dataset)

    def __iter__(self):
        # Shard across DDP ranks so each GPU sees different data
        rank = 0
        world_size = 1
        if torch.distributed.is_initialized():
            rank = torch.distributed.get_rank()
            world_size = torch.distributed.get_world_size()
        epoch = 0
        while True:
            # All ranks use the same seed per epoch for identical shuffle,
            # then each rank takes its shard (non-overlapping)
            rng = random.Random(42 + epoch)
            indices = list(range(self._length))
            rng.shuffle(indices)
            shard = indices[rank::world_size]
            for idx in shard:
                yield self._dataset[idx]
            epoch += 1

    def __len__(self):
        # Account for DDP sharding
        world_size = 1
        if torch.distributed.is_initialized():
            world_size = torch.distributed.get_world_size()
        return self._length // world_size


class ThreadedPrefetchLoader:
    """
    Wraps a DataLoader (num_workers=0) and prefetches the next batch in a
    background thread, overlapping data I/O with GPU compute.
    """

    def __init__(self, dataloader: torch.utils.data.DataLoader, prefetch_size: int = 2):
        self._dataloader = dataloader
        self._prefetch_size = prefetch_size
        self._queue = None
        self._thread = None
        self._stop_event = None

    def _prefetch_loop(self):
        try:
            for batch in self._iterator:
                if self._stop_event.is_set():
                    break
                self._queue.put(("data", batch))
            self._queue.put(("stop", None))
        except Exception as e:
            self._queue.put(("error", e))

    def __iter__(self):
        import threading
        import queue as _queue
        if self._stop_event is not None:
            self._stop_event.set()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=10)

        self._stop_event = threading.Event()
        self._queue = _queue.Queue(maxsize=self._prefetch_size)
        self._iterator = iter(self._dataloader)
        self._thread = threading.Thread(target=self._prefetch_loop, daemon=True)
        self._thread.start()
        return self

    def __next__(self):
        import queue as _queue
        try:
            tag, payload = self._queue.get(timeout=7200)
        except _queue.Empty:
            raise RuntimeError("Data fetch stalled for 7200s")
        if tag == "data":
            return payload
        elif tag == "stop":
            raise StopIteration
        else:
            raise payload

    def shutdown_workers(self):
        pass

    def __len__(self):
        return len(self._dataloader)

    def __getattr__(self, name):
        return getattr(self._dataloader, name)

    def __del__(self):
        if self._stop_event is not None:
            self._stop_event.set()


class VideoDataModule(pl.LightningDataModule):
    """
    DataModule for sequential/video training with SeqDataset.

    When ADVERSARIAL loss weight > 0, also provides a mocap dataloader
    so the discriminator can be trained alongside the generator.
    """

    def __init__(self, cfg, dataset_cfg) -> None:
        super().__init__()
        self.cfg = cfg
        self.dataset_cfg = dataset_cfg
        self.train_dataset = None
        self.val_dataset = None
        self.mocap_dataset = None

    def setup(self, stage=None) -> None:
        if self.train_dataset is not None:
            return

        # Build train dataset using MixedWebDataset (reuses Dataset.registry)
        train_list = self.cfg.DATASETS.TRAIN
        val_list = self.cfg.DATASETS.VAL

        # For video, we typically have a single SeqDataset, but support mixing
        train_datasets = []
        for dataset_name, v in train_list.items():
            ds = create_webdataset(self.cfg, self.dataset_cfg[dataset_name], train=True)
            if not isinstance(ds, torch.utils.data.IterableDataset):
                ds = LoopingIterableDataset(ds)
            train_datasets.append(ds)
        weights = np.array([v.WEIGHT for _, v in train_list.items()])
        weights = weights / weights.sum()

        if len(train_datasets) == 1:
            self.train_dataset = train_datasets[0]
        else:
            mixed = wds.WebDataset.__new__(wds.WebDataset)
            wds.DataPipeline.__init__(mixed)
            mixed.append(wds.RandomMix(train_datasets, weights))
            self.train_dataset = mixed

        # Val dataset
        val_datasets = []
        for dataset_name, v in val_list.items():
            ds = create_webdataset(self.cfg, self.dataset_cfg[dataset_name], train=False)
            if not isinstance(ds, torch.utils.data.IterableDataset):
                ds = LoopingIterableDataset(ds)
            val_datasets.append(ds)
        if len(val_datasets) == 1:
            self.val_dataset = val_datasets[0]
        else:
            mixed_val = wds.WebDataset.__new__(wds.WebDataset)
            wds.DataPipeline.__init__(mixed_val)
            val_weights = np.array([v.WEIGHT for _, v in val_list.items()])
            val_weights = val_weights / val_weights.sum()
            mixed_val.append(wds.RandomMix(val_datasets, val_weights))
            self.val_dataset = mixed_val

        # Mocap dataset for adversarial training (optional)
        if self.cfg.LOSS_WEIGHTS.get('ADVERSARIAL', 0) > 0:
            mocap_name = self.cfg.DATASETS.get('MOCAP', None)
            if mocap_name and mocap_name in self.dataset_cfg:
                self.mocap_dataset = MoCapDataset(**to_lower(self.dataset_cfg[mocap_name]))

    def train_dataloader(self):
        num_workers = int(os.environ.get('HAMER_NUM_WORKERS', '0'))
        dataloader = torch.utils.data.DataLoader(
            self.train_dataset,
            batch_size=self.cfg.TRAIN.BATCH_SIZE,
            drop_last=True,
            num_workers=num_workers,
            prefetch_factor=2 if num_workers > 0 else None,
            persistent_workers=num_workers > 0,
        )
        video_loader = ThreadedPrefetchLoader(dataloader, prefetch_size=4) if num_workers == 0 else dataloader
        if self.mocap_dataset is not None:
            mocap_loader = torch.utils.data.DataLoader(
                self.mocap_dataset,
                self.cfg.TRAIN.NUM_TRAIN_SAMPLES * self.cfg.TRAIN.BATCH_SIZE,
                shuffle=True, drop_last=True, num_workers=1,
            )
            return {'img': video_loader, 'mocap': mocap_loader}
        return video_loader

    def val_dataloader(self):
        return torch.utils.data.DataLoader(
            self.val_dataset,
            batch_size=self.cfg.TRAIN.BATCH_SIZE,
            drop_last=True,
            num_workers=0,
            prefetch_factor=None,
            persistent_workers=False,
        )
