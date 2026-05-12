"""
Training script for video/sequential HaMeR.

Uses VideoDataModule with SeqDataset instead of HAMERDataModule with
WebDataset tars. The model remains the same HAMER for now; later stages
will add causal attention, per-frame cross-attention, and TBPTT.

Auto-resume design for preemption resilience:
  - Checkpoints saved to blob mount (survive node death)
  - SIGTERM handler saves emergency checkpoint before SIGKILL
  - Auto-discovers latest valid checkpoint on restart
  - Tracks failed resume attempts to skip corrupted checkpoints
  - Cleans stale TB event files from preempted runs
"""

from typing import Optional, Tuple
import pyrootutils

root = pyrootutils.setup_root(
    search_from=__file__,
    indicator=[".git", "pyproject.toml", "setup.py"],
    pythonpath=True,
    dotenv=True,
)

import os
import glob as glob_mod
import datetime
from pathlib import Path

import hydra
import pytorch_lightning as pl
from omegaconf import DictConfig, OmegaConf
from pytorch_lightning import Trainer
from pytorch_lightning.loggers import TensorBoardLogger
from pytorch_lightning.plugins.environments import SLURMEnvironment
from pytorch_lightning.strategies import DDPStrategy

from yacs.config import CfgNode
from hamer.configs import dataset_config
from hamer.datasets import VideoDataModule
from hamer.models.hamer import HAMER
from hamer.utils.pylogger import get_pylogger
from hamer.utils.misc import task_wrapper, log_hyperparameters

import signal
signal.signal(signal.SIGUSR1, signal.SIG_DFL)

log = get_pylogger(__name__)


# ---------------------------------------------------------------------------
# Callbacks for preemption resilience
# ---------------------------------------------------------------------------

class ResumeMarkerClearer(pl.Callback):
    """Clear failed-resume marker after first successful training step.
    If we survive past the first training_step, the checkpoint is valid."""

    def __init__(self, marker_path):
        self.marker_path = marker_path
        self.cleared = False

    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
        if not self.cleared:
            try:
                if os.path.isfile(self.marker_path):
                    os.remove(self.marker_path)
                    log.info("Resume marker cleared — checkpoint is valid")
            except OSError:
                pass
            self.cleared = True


class PreemptionCheckpointSaver(pl.Callback):
    """Catch SIGTERM from scheduler and save emergency checkpoint
    before SIGKILL arrives (~30s grace period)."""

    def __init__(self, checkpoint_dir):
        self.checkpoint_dir = checkpoint_dir
        self._sigterm_received = False

    def on_train_start(self, trainer, pl_module):
        signal.signal(signal.SIGTERM, self._handle_sigterm)
        if trainer.global_rank == 0:
            log.info("[PreemptionSaver] SIGTERM handler registered")

    def _handle_sigterm(self, signum, frame):
        self._sigterm_received = True
        log.info("[PreemptionSaver] SIGTERM received — saving checkpoint at next batch end")

    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
        if self._sigterm_received:
            step = trainer.global_step
            ckpt_path = os.path.join(self.checkpoint_dir, f'epoch=0-step={step}.ckpt')
            if trainer.global_rank == 0:
                log.info(f"[PreemptionSaver] Saving emergency checkpoint at step={step}")
            try:
                trainer.save_checkpoint(ckpt_path)
                if trainer.global_rank == 0:
                    log.info(f"[PreemptionSaver] Emergency checkpoint saved: {ckpt_path}")
            except Exception as e:
                if trainer.global_rank == 0:
                    log.warning(f"[PreemptionSaver] Failed: {e}")
            trainer.should_stop = True


class CheckpointCleaner(pl.Callback):
    """Keep only the last `keep` checkpoints to avoid filling disk."""

    def __init__(self, checkpoint_dir, keep=5, min_size_gb=5.0):
        self.checkpoint_dir = checkpoint_dir
        self.keep = keep
        self.min_size_gb = min_size_gb

    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
        if trainer.global_rank != 0:
            return
        step = trainer.global_step
        if step == 0:
            return
        # Only run cleanup right after a checkpoint is saved
        ckpt_steps = trainer.checkpoint_callback._every_n_train_steps or 0
        if ckpt_steps == 0 or step % ckpt_steps != 0:
            return
        try:
            import glob as g
            ckpts = sorted(
                g.glob(os.path.join(self.checkpoint_dir, 'epoch=*-step=*.ckpt')),
                key=os.path.getmtime,
            )
            # Only consider valid (large enough) checkpoints
            valid = [c for c in ckpts if os.path.getsize(c) >= self.min_size_gb * 1e9]
            to_delete = valid[:-self.keep] if len(valid) > self.keep else []
            for p in to_delete:
                os.remove(p)
                log.info(f"[CheckpointCleaner] Removed old checkpoint: {os.path.basename(p)}")
        except Exception as e:
            log.warning(f"[CheckpointCleaner] Cleanup failed: {e}")


# ---------------------------------------------------------------------------
# Auto-resume logic
# ---------------------------------------------------------------------------

def find_resume_checkpoint(ckpt_dir: str, min_size_gb: float = 5.0) -> Optional[str]:
    """Find the latest valid checkpoint, skipping truncated or previously-failed ones.

    Args:
        ckpt_dir: Directory containing checkpoints on blob mount.
        min_size_gb: Minimum file size (GB) to consider a checkpoint valid.
                     Truncated checkpoints from preemption during write are smaller.
    Returns:
        Path to the best checkpoint, or None for fresh start.
    """
    min_size = int(min_size_gb * 1024 * 1024 * 1024)

    # Load set of previously-failed checkpoint paths
    failed_marker = os.path.join(ckpt_dir, '.failed_resume')
    failed_ckpts = set()
    if os.path.isfile(failed_marker):
        try:
            with open(failed_marker) as f:
                failed_ckpts = set(line.strip() for line in f if line.strip())
            log.warning(f"Found {len(failed_ckpts)} previously failed checkpoint(s)")
        except OSError:
            pass

    # Try last.ckpt first
    last_ckpt = os.path.join(ckpt_dir, 'last.ckpt')
    if (os.path.isfile(last_ckpt)
            and os.path.getsize(last_ckpt) >= min_size
            and last_ckpt not in failed_ckpts):
        log.info(f"Resuming from last.ckpt ({os.path.getsize(last_ckpt) / 1e9:.1f} GB)")
        return last_ckpt

    # Fall back to latest valid checkpoint by modification time
    all_ckpts = glob_mod.glob(os.path.join(ckpt_dir, '*.ckpt'))
    valid = []
    for c in all_ckpts:
        try:
            sz = os.path.getsize(c)
        except OSError:
            continue
        if c in failed_ckpts:
            log.warning(f"  Skipping failed checkpoint: {os.path.basename(c)}")
        elif sz >= min_size:
            valid.append(c)
            log.info(f"  Valid checkpoint: {os.path.basename(c)} ({sz / 1e9:.1f} GB)")
        else:
            log.warning(f"  Skipping truncated: {os.path.basename(c)} ({sz / 1e6:.0f} MB)")

    if valid:
        best = max(valid, key=os.path.getmtime)
        log.info(f"Resuming from: {best}")
        return best

    log.info("No valid checkpoint found — starting fresh")
    return None


def mark_resume_attempt(ckpt_dir: str, ckpt_path: str):
    """Write marker BEFORE attempting resume.
    If we SIGSEGV, next run will skip this checkpoint."""
    marker = os.path.join(ckpt_dir, '.failed_resume')
    try:
        with open(marker, 'a') as f:
            f.write(ckpt_path + '\n')
        log.info(f"Wrote resume-attempt marker for: {ckpt_path}")
    except OSError:
        pass


def cleanup_stale_tb_files(tb_dir: str):
    """Remove empty/stale TB event files from preempted runs.
    Header-only files are ~88 bytes; keep files with actual data (>128 bytes)."""
    for ef in glob_mod.glob(os.path.join(tb_dir, 'events.out.tfevents.*')):
        try:
            if os.path.getsize(ef) <= 128:
                log.info(f"Removing stale TB event file: {os.path.basename(ef)}")
                os.remove(ef)
        except OSError:
            pass


# ---------------------------------------------------------------------------
# Config helpers
# ---------------------------------------------------------------------------

@pl.utilities.rank_zero.rank_zero_only
def save_configs(model_cfg, dataset_cfg, rootdir: str):
    Path(rootdir).mkdir(parents=True, exist_ok=True)
    OmegaConf.save(config=model_cfg, f=os.path.join(rootdir, 'model_config.yaml'))
    with open(os.path.join(rootdir, 'dataset_config.yaml'), 'w') as f:
        f.write(dataset_cfg.dump())


# ---------------------------------------------------------------------------
# Main training function
# ---------------------------------------------------------------------------

@task_wrapper
def train(cfg: DictConfig) -> Tuple[dict, dict]:
    dataset_cfg_name = cfg.get('DATASET_CONFIG', 'datasets_video.yaml')
    dataset_cfg = dataset_config(dataset_cfg_name)
    save_configs(cfg, dataset_cfg, cfg.paths.output_dir)

    datamodule = VideoDataModule(cfg, dataset_cfg)
    model = HAMER(cfg)

    # Persistent directories on blob mount
    remote_ckpt_dir = os.path.join(cfg.paths.output_dir, 'checkpoints')
    os.makedirs(remote_ckpt_dir, exist_ok=True)

    tb_dir = os.path.join(cfg.paths.output_dir, 'tensorboard')
    os.makedirs(tb_dir, exist_ok=True)
    cleanup_stale_tb_files(tb_dir)

    logger = TensorBoardLogger(tb_dir, name='', version='', default_hp_metric=False)

    # Checkpoints: save_last=False to avoid DDP hang on slow blob mount;
    # save_top_k=-1 keeps all step-based checkpoints
    checkpoint_callback = pl.callbacks.ModelCheckpoint(
        dirpath=remote_ckpt_dir,
        every_n_train_steps=cfg.GENERAL.CHECKPOINT_STEPS,
        save_last=False,
        save_top_k=-1,
    )
    lr_monitor = pl.callbacks.LearningRateMonitor(logging_interval='step')

    resume_marker_path = os.path.join(remote_ckpt_dir, '.failed_resume')
    callbacks = [
        checkpoint_callback,
        lr_monitor,
        ResumeMarkerClearer(resume_marker_path),
        PreemptionCheckpointSaver(remote_ckpt_dir),
        CheckpointCleaner(remote_ckpt_dir, keep=5),
    ]

    # DDP strategy for multi-GPU
    devices = cfg.trainer.get("devices", 1)
    use_ddp = (isinstance(devices, int) and devices > 1) or (
        isinstance(devices, (list, str)) and str(devices) != "1"
    )
    nccl_timeout = cfg.GENERAL.get("NCCL_TIMEOUT", 1800)
    if use_ddp:
        strategy = DDPStrategy(
            find_unused_parameters=cfg.GENERAL.get("DDP_FIND_UNUSED", False),
            static_graph=cfg.GENERAL.get("DDP_STATIC_GRAPH", False),
            timeout=datetime.timedelta(seconds=nccl_timeout),
        )
    else:
        strategy = "auto"

    trainer: Trainer = hydra.utils.instantiate(
        cfg.trainer,
        callbacks=callbacks,
        logger=[logger],
        strategy=strategy,
        log_every_n_steps=10,
        plugins=(
            SLURMEnvironment(requeue_signal=signal.SIGUSR2)
            if cfg.get('launcher', None) is not None
            else None
        ),
    )

    object_dict = {
        "cfg": cfg, "datamodule": datamodule, "model": model,
        "callbacks": callbacks, "logger": logger, "trainer": trainer,
    }
    if logger:
        log_hyperparameters(object_dict)

    # Auto-resume from blob mount
    ckpt_path = find_resume_checkpoint(remote_ckpt_dir)
    if ckpt_path is not None:
        mark_resume_attempt(remote_ckpt_dir, ckpt_path)

    trainer.fit(model, datamodule=datamodule, ckpt_path=ckpt_path)
    log.info("Fitting done")


@hydra.main(version_base="1.2", config_path=str(root / "hamer/configs_hydra"), config_name="train.yaml")
def main(cfg: DictConfig) -> Optional[float]:
    train(cfg)


if __name__ == "__main__":
    main()
