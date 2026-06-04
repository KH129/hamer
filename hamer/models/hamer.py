import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import pytorch_lightning as pl
from contextlib import nullcontext
from typing import Any, Dict, List, Mapping, Optional, Tuple

from yacs.config import CfgNode

from ..utils import SkeletonRenderer, MeshRenderer
from ..utils.geometry import aa_to_rotmat, perspective_projection
from ..utils.pylogger import get_pylogger
from .backbones import create_backbone
from .heads import build_mano_head
from .discriminator import Discriminator
from .losses import Keypoint3DLoss, Keypoint2DLoss, ParameterLoss
from . import MANO

log = get_pylogger(__name__)


def _detach_past_kv(past_kv):
    """Detach KV cache tensors so TBPTT cuts the computation graph across chunks."""
    if past_kv is None:
        return None
    detached = []
    for layer_kv in past_kv:
        if layer_kv is None:
            detached.append(None)
            continue
        k, v = layer_kv
        detached.append((k.detach(), v.detach()))
    return detached


def _detach_global_beta_state(state):
    """Detach global-β running mean state across TBPTT chunks."""
    if state is None:
        return None
    sum_, count = state
    return (sum_.detach(), count)


def _detach_encoder_past_kv(encoder_past_kv):
    """Detach encoder KV cache (list of per-layer (k, v) tuples)."""
    if encoder_past_kv is None:
        return None
    return _detach_past_kv(encoder_past_kv)


def _pose_smoothness_loss(hand_pose_chunk: torch.Tensor,
                          prev_last_hand_pose: torch.Tensor = None):
    """Frobenius-distance pose-smoothness loss across consecutive frames.

    Penalizes ``mean((R_t - R_{t-1}) ** 2)`` on the 15 hand-pose joints, optionally
    bridging across TBPTT chunk boundaries via ``prev_last_hand_pose`` (which the
    caller is expected to have detached). Excludes ``global_orient`` so legitimate
    wrist/global motion is unaffected.

    Args:
        hand_pose_chunk: (B, T_chunk, 15, 3, 3) per-frame hand_pose rotmats.
        prev_last_hand_pose: optional (B, 1, 15, 3, 3) last frame from the previous
            chunk. If provided, the loss bridges chunk boundary (so a single chunk
            of length T gives the same loss as two chunks of length T/2 with
            bridging — verified by ``test_pose_smooth.py``).

    Returns:
        (loss_scalar, rms_diagnostic_scalar). Both are zero-tensors when
        ``hand_pose_chunk`` has length 1 and no bridge state is provided.
    """
    if prev_last_hand_pose is not None:
        seq = torch.cat([prev_last_hand_pose, hand_pose_chunk], dim=1)
    else:
        seq = hand_pose_chunk
    if seq.shape[1] < 2:
        zero = torch.zeros((), device=hand_pose_chunk.device, dtype=hand_pose_chunk.dtype)
        return zero, zero
    dR = seq[:, 1:] - seq[:, :-1]
    loss = dR.pow(2).mean()
    # Diagnostic: per-frame RMS Frobenius (matches what plot_perframe_flicker.py reports).
    rms = dR.pow(2).mean(dim=(2, 3, 4)).sqrt().mean()
    return loss, rms


class HAMER(pl.LightningModule):

    def __init__(self, cfg: CfgNode, init_renderer: bool = True):
        """
        Setup HAMER model
        Args:
            cfg (CfgNode): Config file as a yacs CfgNode
        """
        super().__init__()

        # Save hyperparameters
        self.save_hyperparameters(logger=False, ignore=['init_renderer'])

        self.cfg = cfg
        # Create backbone feature extractor
        self.backbone = create_backbone(cfg)
        # Match create_backbone's lookup order: top-level MODEL.CAUSAL_ENCODER preferred,
        # then MANO_HEAD.CAUSAL_ENCODER, fallback to MANO_HEAD.CAUSAL_ATTENTION.
        self.causal_encoder = cfg.MODEL.get('CAUSAL_ENCODER',
                                  cfg.MODEL.MANO_HEAD.get('CAUSAL_ENCODER',
                                      cfg.MODEL.MANO_HEAD.get('CAUSAL_ATTENTION', False)))
        if cfg.MODEL.BACKBONE.get('PRETRAINED_WEIGHTS', None):
            log.info(f'Loading backbone weights from {cfg.MODEL.BACKBONE.PRETRAINED_WEIGHTS}')
            self.backbone.load_state_dict(torch.load(cfg.MODEL.BACKBONE.PRETRAINED_WEIGHTS, map_location='cpu')['state_dict'])

        # Create MANO head
        self.mano_head = build_mano_head(cfg)

        # Optionally freeze backbone (only train temporal head)
        if cfg.MODEL.BACKBONE.get('FREEZE', False):
            log.info("Freezing backbone — only temporal head will be trained")
            for param in self.backbone.parameters():
                param.requires_grad = False

        # Optionally freeze MANO head/decoder (only train backbone/encoder)
        if cfg.MODEL.MANO_HEAD.get('FREEZE', False):
            log.info("Freezing MANO head (decoder) — only backbone/encoder will be trained")
            for param in self.mano_head.parameters():
                param.requires_grad = False

        # Optionally freeze all pretrained weights (only train new temporal layers)
        if cfg.MODEL.get('FREEZE_PRETRAINED', False):
            log.info("Freezing all pretrained weights — only training temporal attention layers")
            # Freeze backbone
            for param in self.backbone.parameters():
                param.requires_grad = False
            # Freeze mano head, then selectively unfreeze CausalSelfAttentionWithCache
            for param in self.mano_head.parameters():
                param.requires_grad = False
            from .components.pose_transformer import CausalSelfAttentionWithCache
            unfrozen = 0
            for module in self.mano_head.modules():
                if isinstance(module, CausalSelfAttentionWithCache):
                    for param in module.parameters():
                        param.requires_grad = True
                        unfrozen += 1
            log.info(f"  Unfroze {unfrozen} parameters in CausalSelfAttentionWithCache layers")

        # Create discriminator
        if self.cfg.LOSS_WEIGHTS.ADVERSARIAL > 0:
            self.discriminator = Discriminator()

        # Distillation: create a frozen bidirectional teacher head
        self.distill_weight = cfg.LOSS_WEIGHTS.get('DISTILLATION', 0.0)
        if self.distill_weight > 0:
            teacher_ckpt_path = cfg.MODEL.get('DISTILL_TEACHER_CKPT', None)
            assert teacher_ckpt_path is not None, "DISTILL_TEACHER_CKPT required when DISTILLATION > 0"
            log.info(f"Setting up distillation teacher from {teacher_ckpt_path}")
            # Build a bidirectional teacher head (same architecture, no causal)
            teacher_args = dict(
                num_tokens=1,
                token_dim=(self.mano_head.npose + 10 + 3) if self.mano_head.input_is_mean_shape else 1,
                dim=1024,
            )
            teacher_args = (teacher_args | dict(cfg.MODEL.MANO_HEAD.TRANSFORMER_DECODER))
            from .components.pose_transformer import TransformerDecoder
            from .heads.mano_head import MANOTransformerDecoderHead
            # Create teacher as a full bidirectional head (reusing the class)
            self.teacher_head = MANOTransformerDecoderHead.__new__(MANOTransformerDecoderHead)
            nn.Module.__init__(self.teacher_head)
            self.teacher_head.cfg = cfg
            self.teacher_head.causal = False
            self.teacher_head.joint_rep_type = self.mano_head.joint_rep_type
            self.teacher_head.joint_rep_dim = self.mano_head.joint_rep_dim
            self.teacher_head.npose = self.mano_head.npose
            self.teacher_head.input_is_mean_shape = self.mano_head.input_is_mean_shape
            self.teacher_head.transformer = TransformerDecoder(**teacher_args)
            dim = teacher_args['dim']
            self.teacher_head.decpose = nn.Linear(dim, self.mano_head.npose)
            self.teacher_head.decshape = nn.Linear(dim, 10)
            self.teacher_head.deccam = nn.Linear(dim, 3)
            mean_params = np.load(cfg.MANO.MEAN_PARAMS)
            init_hand_pose = torch.from_numpy(mean_params['pose'].astype(np.float32)).unsqueeze(0)
            init_betas = torch.from_numpy(mean_params['shape'].astype('float32')).unsqueeze(0)
            init_cam = torch.from_numpy(mean_params['cam'].astype(np.float32)).unsqueeze(0)
            self.teacher_head.register_buffer('init_hand_pose', init_hand_pose)
            self.teacher_head.register_buffer('init_betas', init_betas)
            self.teacher_head.register_buffer('init_cam', init_cam)
            # Load teacher weights from checkpoint
            ckpt = torch.load(teacher_ckpt_path, map_location='cpu')
            teacher_sd = {}
            for k, v in ckpt['state_dict'].items():
                if k.startswith('mano_head.'):
                    teacher_sd[k.replace('mano_head.', '')] = v
            missing, unexpected = self.teacher_head.load_state_dict(teacher_sd, strict=False)
            if missing:
                log.info(f'Teacher head missing keys: {missing[:5]}...')
            if unexpected:
                log.info(f'Teacher head unexpected keys: {unexpected[:5]}...')
            # Freeze teacher
            for param in self.teacher_head.parameters():
                param.requires_grad = False
            self.teacher_head.eval()
            log.info(f"Distillation teacher loaded and frozen (weight={self.distill_weight})")

        # Define loss functions
        self.keypoint_3d_loss = Keypoint3DLoss(loss_type='l1')
        self.keypoint_2d_loss = Keypoint2DLoss(loss_type='l1')
        self.mano_parameter_loss = ParameterLoss()

        # Instantiate MANO model
        mano_cfg = {k.lower(): v for k,v in dict(cfg.MANO).items()}
        self.mano = MANO(**mano_cfg)

        # Buffer that shows whetheer we need to initialize ActNorm layers
        self.register_buffer('initialized', torch.tensor(False))

        # Load full HaMeR pretrained checkpoint (backbone + head + discriminator)
        if cfg.MODEL.get('HAMER_CHECKPOINT', None):
            log.info(f'Loading full HaMeR checkpoint from {cfg.MODEL.HAMER_CHECKPOINT}')
            ckpt_sd = torch.load(cfg.MODEL.HAMER_CHECKPOINT, map_location='cpu', weights_only=False)['state_dict']
            # Remap fused to_qkv → separate to_q/to_k/to_v for causal attention
            if cfg.MODEL.MANO_HEAD.get('CAUSAL_ATTENTION', False):
                ckpt_sd = self._remap_qkv_weights(ckpt_sd)
            missing, unexpected = self.load_state_dict(ckpt_sd, strict=False)
            if missing:
                log.info(f'Missing keys ({len(missing)}): {missing[:5]}...')
            if unexpected:
                log.info(f'Unexpected keys ({len(unexpected)}): {unexpected[:5]}...')
            # If global-β head is enabled and decshape_global was NOT in the ckpt,
            # re-initialize it from the freshly-loaded per-frame decshape so
            # warm-start preserves β init behavior.
            if cfg.MODEL.MANO_HEAD.get('GLOBAL_BETA_HEAD', False) \
                    and hasattr(self.mano_head, 'decshape_global') \
                    and any('decshape_global' in k for k in missing):
                with torch.no_grad():
                    self.mano_head.decshape_global.weight.copy_(self.mano_head.decshape.weight)
                    self.mano_head.decshape_global.bias.copy_(self.mano_head.decshape.bias)
                log.info('decshape_global re-initialized from loaded decshape weights')
            log.info('Full HaMeR checkpoint loaded')
        # Setup renderer for visualization
        if init_renderer:
            self.renderer = SkeletonRenderer(self.cfg)
            self.mesh_renderer = MeshRenderer(self.cfg, faces=self.mano.faces)
        else:
            self.renderer = None
            self.mesh_renderer = None

        # Disable automatic optimization since we use adversarial training
        self.automatic_optimization = False

    def get_parameters(self):
        all_params = list(self.mano_head.parameters())
        all_params += list(self.backbone.parameters())
        return all_params

    @staticmethod
    def _remap_qkv_weights(state_dict):
        """Remap fused to_qkv weights to separate to_q/to_k/to_v for causal attention."""
        keys_to_delete = []
        keys_to_add = {}
        for key in list(state_dict.keys()):
            # Match decoder self-attention to_qkv: mano_head.transformer.transformer.layers.N.0.fn.to_qkv.weight
            if 'to_qkv.weight' in key and 'mano_head' in key:
                qkv_weight = state_dict[key]  # (3*inner_dim, dim)
                inner_dim = qkv_weight.shape[0] // 3
                q_w, k_w, v_w = qkv_weight.split(inner_dim, dim=0)
                prefix = key.replace('to_qkv.weight', '')
                keys_to_add[prefix + 'to_q.weight'] = q_w
                keys_to_add[prefix + 'to_k.weight'] = k_w
                keys_to_add[prefix + 'to_v.weight'] = v_w
                keys_to_delete.append(key)
        for k in keys_to_delete:
            del state_dict[k]
        state_dict.update(keys_to_add)
        if keys_to_delete:
            log.info(f'Remapped {len(keys_to_delete)} to_qkv weights to separate to_q/to_k/to_v')
        return state_dict

    def configure_optimizers(self) -> Tuple[torch.optim.Optimizer, torch.optim.Optimizer]:
        """
        Setup model and discriminator Optimizers
        """
        backbone_lr = getattr(self.cfg.TRAIN, 'BACKBONE_LR', None)
        if backbone_lr is not None and backbone_lr > 0:
            # Differential LR: backbone gets lower LR, everything else gets TRAIN.LR
            backbone_params = list(filter(lambda p: p.requires_grad, self.backbone.parameters()))
            other_params = list(filter(lambda p: p.requires_grad,
                [p for n, p in self.named_parameters() if not n.startswith('backbone.')]))
            param_groups = [
                {'params': backbone_params, 'lr': backbone_lr, 'name': 'backbone'},
                {'params': other_params, 'lr': self.cfg.TRAIN.LR, 'name': 'head'},
            ]
            log.info(f"Differential LR: backbone={backbone_lr}, head={self.cfg.TRAIN.LR}")
        else:
            param_groups = [{'params': filter(lambda p: p.requires_grad, self.get_parameters()), 'lr': self.cfg.TRAIN.LR}]

        optimizer = torch.optim.AdamW(params=param_groups,
                                        weight_decay=self.cfg.TRAIN.WEIGHT_DECAY)
        
        optimizers = [optimizer]
        schedulers = []

        # Optional cosine LR schedule
        lr_scheduler_type = getattr(self.cfg.TRAIN, 'LR_SCHEDULER', 'none')
        if lr_scheduler_type == 'cosine':
            max_steps = self.trainer.max_steps if self.trainer.max_steps > 0 else 50000
            warmup_steps = getattr(self.cfg.TRAIN, 'WARMUP_STEPS', 500)
            min_lr_ratio = getattr(self.cfg.TRAIN, 'MIN_LR_RATIO', 0.01)
            from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR
            warmup_sched = LinearLR(optimizer, start_factor=0.01, end_factor=1.0, total_iters=warmup_steps)
            cosine_sched = CosineAnnealingLR(optimizer, T_max=max_steps - warmup_steps, eta_min=self.cfg.TRAIN.LR * min_lr_ratio)
            scheduler = SequentialLR(optimizer, schedulers=[warmup_sched, cosine_sched], milestones=[warmup_steps])
            schedulers.append({'scheduler': scheduler, 'interval': 'step'})

        if self.cfg.LOSS_WEIGHTS.ADVERSARIAL > 0:
            optimizer_disc = torch.optim.AdamW(params=self.discriminator.parameters(),
                                                lr=self.cfg.TRAIN.LR,
                                                weight_decay=self.cfg.TRAIN.WEIGHT_DECAY)
            optimizers.append(optimizer_disc)

        if schedulers:
            return optimizers, schedulers
        if len(optimizers) == 1:
            return optimizers[0]
        return optimizers

    def forward_step(self, batch: Dict, train: bool = False) -> Dict:
        """
        Run a forward step of the network.
        Handles both single-image (B, C, H, W) and video (B, T, C, H, W) inputs.
        For video, flattens B*T for backbone, then passes num_frames to decoder.
        """

        x = batch['img']
        is_video = x.ndim == 5  # (B, T, C, H, W)
        num_frames = 1

        if is_video:
            B, T = x.shape[:2]
            num_frames = T
            x = x.reshape(B * T, *x.shape[2:])  # (B*T, C, H, W)
        batch_size = x.shape[0]

        # Compute conditioning features using the backbone
        # if using ViT backbone, we need to use a different aspect ratio
        if self.causal_encoder and num_frames > 1:
            conditioning_feats, _ = self.backbone(x[:,:,:,32:-32], num_frames=num_frames)
        else:
            backbone_out = self.backbone(x[:,:,:,32:-32])
            conditioning_feats = backbone_out[0] if isinstance(backbone_out, tuple) else backbone_out

        pred_mano_params, pred_cam, _ = self.mano_head(conditioning_feats, num_frames=num_frames)

        # Store useful regression outputs to the output dict
        output = {}
        output['pred_cam'] = pred_cam
        output['pred_mano_params'] = {k: v.clone() for k,v in pred_mano_params.items()}

        # Compute camera translation
        device = pred_mano_params['hand_pose'].device
        dtype = pred_mano_params['hand_pose'].dtype
        focal_length = self.cfg.EXTRA.FOCAL_LENGTH * torch.ones(batch_size, 2, device=device, dtype=dtype)
        pred_cam_t = torch.stack([pred_cam[:, 1],
                                  pred_cam[:, 2],
                                  2*focal_length[:, 0]/(self.cfg.MODEL.IMAGE_SIZE * pred_cam[:, 0] +1e-9)],dim=-1)
        output['pred_cam_t'] = pred_cam_t
        output['focal_length'] = focal_length

        # Compute model vertices, joints and the projected joints
        pred_mano_params['global_orient'] = pred_mano_params['global_orient'].reshape(batch_size, -1, 3, 3)
        pred_mano_params['hand_pose'] = pred_mano_params['hand_pose'].reshape(batch_size, -1, 3, 3)
        pred_mano_params['betas'] = pred_mano_params['betas'].reshape(batch_size, -1)
        mano_output = self.mano(**{k: v.float() for k,v in pred_mano_params.items()}, pose2rot=False)
        pred_keypoints_3d = mano_output.joints
        pred_vertices = mano_output.vertices
        output['pred_keypoints_3d'] = pred_keypoints_3d.reshape(batch_size, -1, 3)
        output['pred_vertices'] = pred_vertices.reshape(batch_size, -1, 3)
        pred_cam_t = pred_cam_t.reshape(-1, 3)
        focal_length = focal_length.reshape(-1, 2)
        pred_keypoints_2d = perspective_projection(pred_keypoints_3d,
                                                   translation=pred_cam_t,
                                                   focal_length=focal_length / self.cfg.MODEL.IMAGE_SIZE)

        output['pred_keypoints_2d'] = pred_keypoints_2d.reshape(batch_size, -1, 2)
        return output

    def _flatten_video_batch(self, batch: Dict) -> Dict:
        """Flatten video batch (B, T, ...) → (B*T, ...) for per-frame processing."""
        flat = {}
        for k, v in batch.items():
            if isinstance(v, torch.Tensor) and v.ndim >= 2:
                flat[k] = v.reshape(-1, *v.shape[2:])
            elif isinstance(v, dict):
                flat[k] = self._flatten_video_batch(v)
            else:
                flat[k] = v
        return flat

    def forward_step_chunk(
        self,
        batch: Dict,
        start_pos: int = 0,
        chunk_size: int = 16,
        decoder_past_kv=None,
        encoder_past_kv=None,
        global_beta_state=None,
        train: bool = True,
        pe_start_pos: int = None,
    ) -> Tuple[Dict, Any, Any]:
        """
        Forward on a temporal chunk [start_pos : start_pos+chunk_size].
        Expects batch['img'] shape (B, T, C, H, W) — NOT flattened.
        Returns (output_dict, new_decoder_past_kv, new_encoder_past_kv, new_global_beta_state).

        Args:
            pe_start_pos: If set, use this as the positional encoding offset
                          (for streaming where slice position != PE position).
                          Defaults to start_pos if not provided.
        """
        if pe_start_pos is None:
            pe_start_pos = start_pos
        x = batch['img'][:, start_pos:start_pos + chunk_size]  # (B, chunk, C, H, W)
        B, C_size = x.shape[0], x.shape[1]
        x = x.reshape(B * C_size, *x.shape[2:])  # (B*chunk, C, H, W)

        # Backbone (causal encoder gets num_frames + KV cache)
        if self.causal_encoder:
            conditioning_feats, new_encoder_kv = self.backbone(
                x[:, :, :, 32:-32], num_frames=C_size, past_kv=encoder_past_kv,
            )
        else:
            conditioning_feats = self.backbone(x[:, :, :, 32:-32])
            new_encoder_kv = None

        # Mano head with caching
        kv_drop_rate = self.cfg.TRAIN.get('KV_DROP_RATE', 0.0) if train else 0.0
        pred_mano_params, pred_cam, pred_list = self.mano_head(
            conditioning_feats,
            num_frames=C_size,
            start_pos=pe_start_pos,
            past_kv=decoder_past_kv,
            use_cache=True,
            kv_drop_rate=kv_drop_rate,
            global_beta_state=global_beta_state,
        )
        new_decoder_kv = pred_list.get('past_kv', None)
        new_global_beta_state = pred_list.get('global_beta_state', None)
        batch_size = B * C_size

        # Standard output construction (same as forward_step)
        output = {}
        output['pred_cam'] = pred_cam
        output['pred_mano_params'] = {k: v.clone() for k, v in pred_mano_params.items()}

        device = pred_mano_params['hand_pose'].device
        dtype = pred_mano_params['hand_pose'].dtype
        focal_length = self.cfg.EXTRA.FOCAL_LENGTH * torch.ones(batch_size, 2, device=device, dtype=dtype)
        pred_cam_t = torch.stack([
            pred_cam[:, 1],
            pred_cam[:, 2],
            2 * focal_length[:, 0] / (self.cfg.MODEL.IMAGE_SIZE * pred_cam[:, 0] + 1e-9)
        ], dim=-1)
        output['pred_cam_t'] = pred_cam_t
        output['focal_length'] = focal_length

        pred_mano_params['global_orient'] = pred_mano_params['global_orient'].reshape(batch_size, -1, 3, 3)
        pred_mano_params['hand_pose'] = pred_mano_params['hand_pose'].reshape(batch_size, -1, 3, 3)
        pred_mano_params['betas'] = pred_mano_params['betas'].reshape(batch_size, -1)
        mano_output = self.mano(**{k: v.float() for k, v in pred_mano_params.items()}, pose2rot=False)
        pred_keypoints_3d = mano_output.joints
        pred_vertices = mano_output.vertices
        output['pred_keypoints_3d'] = pred_keypoints_3d.reshape(batch_size, -1, 3)
        output['pred_vertices'] = pred_vertices.reshape(batch_size, -1, 3)
        pred_cam_t = pred_cam_t.reshape(-1, 3)
        focal_length = focal_length.reshape(-1, 2)
        pred_keypoints_2d = perspective_projection(
            pred_keypoints_3d,
            translation=pred_cam_t,
            focal_length=focal_length / self.cfg.MODEL.IMAGE_SIZE,
        )
        output['pred_keypoints_2d'] = pred_keypoints_2d.reshape(batch_size, -1, 2)
        return output, new_decoder_kv, new_encoder_kv, new_global_beta_state

    def _slice_batch_chunk(self, batch: Dict, start_pos: int, chunk_size: int) -> Dict:
        """
        Slice GT labels from a (B, T, ...) batch for a temporal chunk.
        Returns a flat (B*chunk, ...) batch suitable for compute_loss().
        """
        chunk = {}
        for k, v in batch.items():
            if k == 'img':
                # img not needed for loss; skip or pass through
                chunk[k] = v[:, start_pos:start_pos + chunk_size] if v.ndim == 5 else v
            elif isinstance(v, torch.Tensor) and v.ndim >= 2:
                # (B, T, ...) → slice → (B, chunk, ...) → flatten (B*chunk, ...)
                sliced = v[:, start_pos:start_pos + chunk_size]
                chunk[k] = sliced.reshape(-1, *sliced.shape[2:])
            elif isinstance(v, dict):
                chunk[k] = self._slice_batch_chunk(v, start_pos, chunk_size)
            else:
                chunk[k] = v
        return chunk

    def _tbptt_forward(self, batch: Dict, batch_idx: int) -> Dict:
        """
        Truncated Backpropagation Through Time: chunked forward/backward.
        Expects batch with img (B, T, C, H, W) and labels (B, T, ...).
        Does backward per chunk to bound memory usage.
        Manages separate KV caches for encoder and decoder.
        When adversarial weight > 0, applies discriminator loss per chunk.
        """
        T = batch['img'].shape[1]
        chunk_size = self.cfg.TRAIN.get('CHUNK_SIZE', T)  # default = full window (no chunking)
        num_chunks = (T + chunk_size - 1) // chunk_size
        accum_steps = self.cfg.TRAIN.get('GRAD_ACCUM_STEPS', 1)
        bw_scale = 1.0 / float(num_chunks * accum_steps)
        use_adv = self.cfg.LOSS_WEIGHTS.get('ADVERSARIAL', 0) > 0
        temporal_weight = self.cfg.LOSS_WEIGHTS.get('TEMPORAL_CONSISTENCY', 0.0)
        pose_smooth_weight = self.cfg.LOSS_WEIGHTS.get('POSE_SMOOTHNESS', 0.0)

        # Distillation: run teacher on full window to get target outputs
        teacher_kp3d = None
        teacher_vertices = None
        if self.distill_weight > 0:
            with torch.no_grad():
                x_full = batch['img']  # (B, T, C, H, W)
                B_t = x_full.shape[0]
                x_flat = x_full.reshape(B_t * T, *x_full.shape[2:])
                # Backbone forward (shared, already frozen)
                teacher_feats = self.backbone(x_flat[:, :, :, 32:-32])
                if isinstance(teacher_feats, tuple):
                    teacher_feats = teacher_feats[0]
                # Teacher head forward (bidirectional, full window)
                teacher_pred, teacher_cam, _ = self.teacher_head(
                    teacher_feats, num_frames=T,
                )
                # Get teacher 3D keypoints
                teacher_pred['global_orient'] = teacher_pred['global_orient'].reshape(B_t * T, -1, 3, 3)
                teacher_pred['hand_pose'] = teacher_pred['hand_pose'].reshape(B_t * T, -1, 3, 3)
                teacher_pred['betas'] = teacher_pred['betas'].reshape(B_t * T, -1)
                teacher_mano_out = self.mano(**{k: v.float() for k, v in teacher_pred.items()}, pose2rot=False)
                teacher_kp3d = teacher_mano_out.joints.reshape(B_t, T, -1, 3)  # (B, T, J, 3)
                teacher_vertices = teacher_mano_out.vertices.reshape(B_t, T, -1, 3)  # (B, T, 778, 3)

        decoder_past_kv = None
        encoder_past_kv = None
        global_beta_state = None
        total_loss_detached = torch.tensor(0.0, device=self.device)
        output_last = None
        prev_last_kp3d = None  # last frame's 3D keypoints from previous chunk
        prev_last_hand_pose = None  # (B, 1, 15, 3, 3) last frame's hand_pose rotmat for pose-smooth bridge

        for chunk_idx in range(num_chunks):
            start_idx = chunk_idx * chunk_size
            actual_chunk = min(chunk_size, T - start_idx)

            # Forward through backbone + decoder for this chunk
            output_chunk, decoder_past_kv, encoder_past_kv, global_beta_state = self.forward_step_chunk(
                batch, start_pos=start_idx, chunk_size=actual_chunk,
                decoder_past_kv=decoder_past_kv, encoder_past_kv=encoder_past_kv,
                global_beta_state=global_beta_state,
                train=True,
            )
            output_last = {k: v.detach() if isinstance(v, torch.Tensor) else v
                           for k, v in output_chunk.items()}
            # Slice GT labels and compute loss for this chunk
            chunk_batch = self._slice_batch_chunk(batch, start_idx, actual_chunk)
            loss_chunk = self.compute_loss(chunk_batch, output_chunk, train=True)
            output_last['losses'] = output_chunk['losses']

            # Distillation loss: MSE between student and teacher 3D keypoints + vertices
            if self.distill_weight > 0 and teacher_kp3d is not None:
                B = batch['img'].shape[0]
                student_kp3d = output_chunk['pred_keypoints_3d'].reshape(B, actual_chunk, -1, 3)
                teacher_kp3d_chunk = teacher_kp3d[:, start_idx:start_idx + actual_chunk]
                loss_distill_kp = F.mse_loss(student_kp3d, teacher_kp3d_chunk)

                student_vertices = output_chunk['pred_vertices'].reshape(B, actual_chunk, -1, 3)
                teacher_verts_chunk = teacher_vertices[:, start_idx:start_idx + actual_chunk]
                loss_distill_verts = F.mse_loss(student_vertices, teacher_verts_chunk)

                loss_distill = loss_distill_kp + loss_distill_verts
                loss_chunk = loss_chunk + self.distill_weight * loss_distill
                output_chunk['losses']['loss_distill'] = loss_distill.detach()
                output_chunk['losses']['loss_distill_kp'] = loss_distill_kp.detach()
                output_chunk['losses']['loss_distill_verts'] = loss_distill_verts.detach()
                output_last['losses'] = output_chunk['losses']

            # Temporal consistency loss: penalize frame-to-frame 3D keypoint velocity
            if temporal_weight > 0 and actual_chunk > 1:
                B = batch['img'].shape[0]
                kp3d = output_chunk['pred_keypoints_3d'].reshape(B, actual_chunk, -1, 3)
                # Prepend last frame from previous chunk for cross-chunk continuity
                if prev_last_kp3d is not None:
                    kp3d_with_prev = torch.cat([prev_last_kp3d, kp3d], dim=1)
                else:
                    kp3d_with_prev = kp3d
                velocity = kp3d_with_prev[:, 1:] - kp3d_with_prev[:, :-1]
                # Use L2 squared (no sqrt) to avoid NaN gradients at zero
                loss_temporal = velocity.pow(2).sum(dim=-1).mean()
                loss_chunk = loss_chunk + temporal_weight * loss_temporal
                output_chunk['losses']['loss_temporal'] = loss_temporal.detach()
                output_last['losses'] = output_chunk['losses']
            elif temporal_weight > 0:
                output_chunk['losses']['loss_temporal'] = torch.tensor(0.0, device=self.device)
                output_last['losses'] = output_chunk['losses']

            # Store last frame for next chunk's temporal continuity
            if temporal_weight > 0:
                B = batch['img'].shape[0]
                kp3d_chunk = output_chunk['pred_keypoints_3d'].reshape(B, actual_chunk, -1, 3)
                prev_last_kp3d = kp3d_chunk[:, -1:].detach()

            # Pose-smoothness loss: penalize hand_pose rotmat Frobenius velocity.
            # Bridges across chunks via prev_last_hand_pose (detached, like prev_last_kp3d).
            # Uses rotmat distance (no rotvec discontinuity) on hand_pose only (excludes
            # global_orient at index 0) so legitimate wrist/global motion is unaffected.
            if pose_smooth_weight > 0:
                B = batch['img'].shape[0]
                hp = output_chunk['pred_mano_params']['hand_pose']  # (B*chunk, 15, 3, 3)
                hp = hp.reshape(B, actual_chunk, 15, 3, 3)
                loss_pose_smooth, pose_smooth_rms = _pose_smoothness_loss(hp, prev_last_hand_pose)
                loss_chunk = loss_chunk + pose_smooth_weight * loss_pose_smooth
                output_chunk['losses']['loss_pose_smooth'] = loss_pose_smooth.detach()
                output_chunk['losses']['pose_smooth_rms'] = pose_smooth_rms.detach()
                output_last['losses'] = output_chunk['losses']
                # Detach the bridge state so gradient does not flow across chunk boundary
                prev_last_hand_pose = hp[:, -1:].detach()

            # Add adversarial generator loss for this chunk
            if use_adv:
                pred_mano = output_chunk['pred_mano_params']
                bs_disc = pred_mano['hand_pose'].shape[0]
                hp = pred_mano['hand_pose'].reshape(bs_disc, -1)
                bt = pred_mano['betas'].reshape(bs_disc, -1)
                disc_out = self.discriminator(hp, bt)
                loss_adv = ((disc_out - 1.0) ** 2).sum() / bs_disc
                loss_chunk = loss_chunk + self.cfg.LOSS_WEIGHTS.ADVERSARIAL * loss_adv

            total_loss_detached = total_loss_detached + loss_chunk.detach()

            # Scale by 1/(num_chunks * accum_steps) so total accumulated grad
            # matches a single fresh batch of effective size (prevents grad
            # magnitude scaling with chunks or accumulation).
            self.manual_backward(loss_chunk * bw_scale)

            # Detach caches to cut the graph between chunks
            decoder_past_kv = _detach_past_kv(decoder_past_kv)
            encoder_past_kv = _detach_encoder_past_kv(encoder_past_kv)
            global_beta_state = _detach_global_beta_state(global_beta_state)

        return {
            'total_loss_detached': total_loss_detached,
            'output_last': output_last,
            'num_chunks': num_chunks,
        }

    def compute_loss(self, batch: Dict, output: Dict, train: bool = True) -> torch.Tensor:
        """
        Compute losses given the input batch and the regression output
        Args:
            batch (Dict): Dictionary containing batch data
            output (Dict): Dictionary containing the regression output
            train (bool): Flag indicating whether it is training or validation mode
        Returns:
            torch.Tensor : Total loss for current batch
        """

        pred_mano_params = output['pred_mano_params']
        pred_keypoints_2d = output['pred_keypoints_2d']
        pred_keypoints_3d = output['pred_keypoints_3d']


        batch_size = pred_mano_params['hand_pose'].shape[0]
        device = pred_mano_params['hand_pose'].device
        dtype = pred_mano_params['hand_pose'].dtype

        # Get annotations
        gt_keypoints_2d = batch['keypoints_2d']
        gt_keypoints_3d = batch['keypoints_3d']
        gt_mano_params = batch['mano_params']
        has_mano_params = batch['has_mano_params']
        is_axis_angle = batch['mano_params_is_axis_angle']

        # Normalize is_axis_angle / has_mano_params: may be a dict of tensors
        # (train chunks with object arrays) or a plain (B, K) tensor (val chunks
        # with 2D arrays). Convert tensor → dict for uniform access.
        param_keys = ['global_orient', 'hand_pose', 'betas']
        if isinstance(is_axis_angle, torch.Tensor):
            is_axis_angle = {k: is_axis_angle[..., i] for i, k in enumerate(param_keys)}
        if isinstance(has_mano_params, torch.Tensor):
            has_mano_params = {k: has_mano_params[..., i] for i, k in enumerate(param_keys)}

        # Compute 3D keypoint loss
        loss_keypoints_2d = self.keypoint_2d_loss(pred_keypoints_2d, gt_keypoints_2d)
        loss_keypoints_3d = self.keypoint_3d_loss(pred_keypoints_3d, gt_keypoints_3d, pelvis_id=0)

        # Compute loss on MANO parameters
        loss_mano_params = {}
        for k, pred in pred_mano_params.items():
            gt = gt_mano_params[k].view(batch_size, -1)
            if is_axis_angle[k].all():
                gt = aa_to_rotmat(gt.reshape(-1, 3)).view(batch_size, -1, 3, 3)
            has_gt = has_mano_params[k]
            loss_mano_params[k] = self.mano_parameter_loss(pred.reshape(batch_size, -1), gt.reshape(batch_size, -1), has_gt)

        loss = self.cfg.LOSS_WEIGHTS['KEYPOINTS_3D'] * loss_keypoints_3d+\
               self.cfg.LOSS_WEIGHTS['KEYPOINTS_2D'] * loss_keypoints_2d+\
               sum([loss_mano_params[k] * self.cfg.LOSS_WEIGHTS[k.upper()] for k in loss_mano_params])

        losses = dict(loss=loss.detach(),
                      loss_keypoints_2d=loss_keypoints_2d.detach(),
                      loss_keypoints_3d=loss_keypoints_3d.detach())

        for k, v in loss_mano_params.items():
            losses['loss_' + k] = v.detach()

        output['losses'] = losses

        return loss

    # Tensoroboard logging should run from first rank only
    @pl.utilities.rank_zero.rank_zero_only
    def tensorboard_logging(self, batch: Dict, output: Dict, step_count: int, train: bool = True, write_to_summary_writer: bool = True) -> None:
        """
        Log results to Tensorboard
        Args:
            batch (Dict): Dictionary containing batch data
            output (Dict): Dictionary containing the regression output
            step_count (int): Global training step count
            train (bool): Flag indicating whether it is training or validation mode
        """

        mode = 'train' if train else 'val'
        batch_size = batch['keypoints_2d'].shape[0]
        images = batch['img']
        if images.ndim == 5:
            # Video: flatten (B, T, C, H, W) → (B*T, C, H, W) for logging
            images = images.reshape(-1, *images.shape[2:])
        images = images * torch.tensor([0.229, 0.224, 0.225], device=images.device).reshape(1,3,1,1)
        images = images + torch.tensor([0.485, 0.456, 0.406], device=images.device).reshape(1,3,1,1)
        #images = 255*images.permute(0, 2, 3, 1).cpu().numpy()

        pred_keypoints_3d = output['pred_keypoints_3d'].detach().reshape(batch_size, -1, 3)
        pred_vertices = output['pred_vertices'].detach().reshape(batch_size, -1, 3)
        focal_length = output['focal_length'].detach().reshape(batch_size, 2)
        gt_keypoints_3d = batch['keypoints_3d']
        gt_keypoints_2d = batch['keypoints_2d']
        losses = output['losses']
        pred_cam_t = output['pred_cam_t'].detach().reshape(batch_size, 3)
        pred_keypoints_2d = output['pred_keypoints_2d'].detach().reshape(batch_size, -1, 2)

        if write_to_summary_writer:
            summary_writer = self.logger.experiment
            for loss_name, val in losses.items():
                summary_writer.add_scalar(mode +'/' + loss_name, val.detach().item(), step_count)
        num_images = min(batch_size, self.cfg.EXTRA.NUM_LOG_IMAGES)

        gt_keypoints_3d = batch['keypoints_3d']
        pred_keypoints_3d = output['pred_keypoints_3d'].detach().reshape(batch_size, -1, 3)

        # We render the skeletons instead of the full mesh because rendering a lot of meshes will make the training slow.
        #predictions = self.renderer(pred_keypoints_3d[:num_images],
        #                            gt_keypoints_3d[:num_images],
        #                            2 * gt_keypoints_2d[:num_images],
        #                            images=images[:num_images],
        #                            camera_translation=pred_cam_t[:num_images])
        predictions = self.mesh_renderer.visualize_tensorboard(pred_vertices[:num_images].float().cpu().numpy(),
                                                               pred_cam_t[:num_images].float().cpu().numpy(),
                                                               images[:num_images].float().cpu().numpy(),
                                                               pred_keypoints_2d[:num_images].float().cpu().numpy(),
                                                               gt_keypoints_2d[:num_images].float().cpu().numpy(),
                                                               focal_length=focal_length[:num_images].float().cpu().numpy())
        if write_to_summary_writer:
            summary_writer.add_image('%s/predictions' % mode, predictions, step_count)

        return predictions

    def forward(self, batch: Dict, mode: str = 'val', **kwargs) -> Dict:
        """
        Run a forward step of the network.
        Args:
            batch (Dict): Dictionary containing batch data
            mode (str): 'val' for inference, 'tbptt_train' for TBPTT training loop
        Returns:
            Dict: Regression output (val) or TBPTT results dict (tbptt_train)
        """
        if mode == 'tbptt_train':
            return self._tbptt_forward(batch, kwargs.get('batch_idx', 0))
        return self.forward_step(batch, train=False)

    def training_step_discriminator(self, batch: Dict,
                                    hand_pose: torch.Tensor,
                                    betas: torch.Tensor,
                                    optimizer: torch.optim.Optimizer) -> torch.Tensor:
        """
        Run a discriminator training step
        Args:
            batch (Dict): Dictionary containing mocap batch data
            hand_pose (torch.Tensor): Regressed hand pose from current step
            betas (torch.Tensor): Regressed betas from current step
            optimizer (torch.optim.Optimizer): Discriminator optimizer
        Returns:
            torch.Tensor: Discriminator loss
        """
        gt_hand_pose = batch['hand_pose']
        gt_betas = batch['betas']
        batch_size_fake = hand_pose.shape[0]
        batch_size_real = gt_hand_pose.shape[0]
        gt_rotmat = aa_to_rotmat(gt_hand_pose.view(-1,3)).view(batch_size_real, -1, 3, 3)
        disc_fake_out = self.discriminator(hand_pose.detach(), betas.detach())
        loss_fake = ((disc_fake_out - 0.0) ** 2).sum() / batch_size_fake
        disc_real_out = self.discriminator(gt_rotmat, gt_betas)
        loss_real = ((disc_real_out - 1.0) ** 2).sum() / batch_size_real
        loss_disc = loss_fake + loss_real
        loss = self.cfg.LOSS_WEIGHTS.ADVERSARIAL * loss_disc
        optimizer.zero_grad()
        self.manual_backward(loss)
        optimizer.step()
        return loss_disc.detach()

    def training_step(self, joint_batch: Dict, batch_idx: int) -> Dict:
        """
        Run a full training step.
        Handles both:
          - Image mode: joint_batch = {'img': batch_dict, 'mocap': mocap_dict}
          - Video mode: joint_batch = batch_dict with 'img' key of shape (B, T, C, H, W)
        When TBPTT is enabled (causal + TRAIN.TBPTT), uses chunked forward/backward.
        """
        # Detect video vs image mode
        if 'img' in joint_batch and isinstance(joint_batch['img'], torch.Tensor):
            batch = joint_batch
            mocap_batch = None
            is_video = batch['img'].ndim == 5
        else:
            batch = joint_batch['img']
            mocap_batch = joint_batch.get('mocap', None)
            is_video = batch['img'].ndim == 5

        optimizer = self.optimizers(use_pl_optimizer=True)
        if self.cfg.LOSS_WEIGHTS.ADVERSARIAL > 0:
            optimizer, optimizer_disc = optimizer

        is_causal = self.cfg.MODEL.MANO_HEAD.get('CAUSAL_ATTENTION', False)
        use_tbptt = is_causal and is_video and self.cfg.TRAIN.get('TBPTT', False)

        # Gradient accumulation: optimizer.zero_grad/step are gated on
        # accumulation boundaries; intermediate accum steps run inside
        # model.no_sync() to skip DDP AllReduce (saves NCCL traffic).
        accum_steps = max(1, int(self.cfg.TRAIN.get('GRAD_ACCUM_STEPS', 1)))
        is_accum_first = (batch_idx % accum_steps == 0)
        is_accum_last  = ((batch_idx + 1) % accum_steps == 0)
        ddp_wrapped = self.trainer.world_size > 1 and hasattr(self.trainer.model, 'no_sync')
        sync_ctx = self.trainer.model.no_sync() if (ddp_wrapped and not is_accum_last) else nullcontext()

        if use_tbptt:
            # TBPTT path: keep batch un-flattened (B, T, ...)
            if is_accum_first:
                optimizer.zero_grad()

            with sync_ctx:
                # Run chunked forward/backward through DDP wrapper if needed
                if self.trainer.world_size > 1 and hasattr(self.trainer.model, 'module'):
                    result = self.trainer.model(batch, mode='tbptt_train', batch_idx=batch_idx)
                else:
                    result = self._tbptt_forward(batch, batch_idx)

            total_loss = result['total_loss_detached']
            output = result['output_last']

            if is_accum_last:
                if self.cfg.TRAIN.get('GRAD_CLIP_VAL', 0) > 0:
                    gn = torch.nn.utils.clip_grad_norm_(self.get_parameters(), self.cfg.TRAIN.GRAD_CLIP_VAL, error_if_nonfinite=False)
                    self.log('train/grad_norm', gn, on_step=True, on_epoch=True, prog_bar=True, logger=True)
                optimizer.step()

                # Discriminator update (uses last chunk's detached predictions)
                if self.cfg.LOSS_WEIGHTS.ADVERSARIAL > 0 and mocap_batch is not None:
                    pred_mano = output['pred_mano_params']
                    batch_size_disc = pred_mano['hand_pose'].shape[0]
                    hand_pose = pred_mano['hand_pose'].reshape(batch_size_disc, -1)
                    betas = pred_mano['betas'].reshape(batch_size_disc, -1)
                    loss_disc = self.training_step_discriminator(mocap_batch, hand_pose, betas, optimizer_disc)
                    output['losses']['loss_disc'] = loss_disc

            # Log using last chunk's output (only on actual optimizer-step boundaries)
            if is_accum_last and self.global_step > 0 and self.global_step % self.cfg.GENERAL.LOG_STEPS == 0:
                # For TBPTT logging, use last chunk's frames
                T = batch['img'].shape[1]
                chunk_size = self.cfg.TRAIN.get('CHUNK_SIZE', T)
                last_start = (T // chunk_size - 1) * chunk_size if T > chunk_size else 0
                log_batch = self._slice_batch_chunk(batch, last_start, min(chunk_size, T - last_start))
                self.tensorboard_logging(log_batch, output, self.global_step, train=True)

            self.log('train/loss', total_loss / result['num_chunks'], on_step=True, on_epoch=True, prog_bar=True, logger=False)
            return output

        # --- Non-TBPTT path (original) ---
        if is_video:
            if is_causal:
                flat_batch = self._flatten_video_batch(batch)
                flat_batch['img'] = batch['img']
                batch = flat_batch
            else:
                batch = self._flatten_video_batch(batch)

        batch_size = batch['img'].shape[0] if batch['img'].ndim == 4 else batch['img'].shape[0] * batch['img'].shape[1]
        output = self.forward_step(batch, train=True)
        pred_mano_params = output['pred_mano_params']
        if self.cfg.get('UPDATE_GT_SPIN', False):
            self.update_batch_gt_spin(batch, output)
        loss = self.compute_loss(batch, output, train=True)
        if self.cfg.LOSS_WEIGHTS.ADVERSARIAL > 0 and mocap_batch is not None:
            disc_out = self.discriminator(pred_mano_params['hand_pose'].reshape(batch_size, -1), pred_mano_params['betas'].reshape(batch_size, -1))
            loss_adv = ((disc_out - 1.0) ** 2).sum() / batch_size
            loss = loss + self.cfg.LOSS_WEIGHTS.ADVERSARIAL * loss_adv

        if torch.isnan(loss):
            raise ValueError('Loss is NaN')

        if is_accum_first:
            optimizer.zero_grad()
        with sync_ctx:
            self.manual_backward(loss / float(accum_steps))
        if is_accum_last:
            if self.cfg.TRAIN.get('GRAD_CLIP_VAL', 0) > 0:
                gn = torch.nn.utils.clip_grad_norm_(self.get_parameters(), self.cfg.TRAIN.GRAD_CLIP_VAL, error_if_nonfinite=True)
                self.log('train/grad_norm', gn, on_step=True, on_epoch=True, prog_bar=True, logger=True)
            optimizer.step()
            if self.cfg.LOSS_WEIGHTS.ADVERSARIAL > 0 and mocap_batch is not None:
                loss_disc = self.training_step_discriminator(mocap_batch, pred_mano_params['hand_pose'].reshape(batch_size, -1), pred_mano_params['betas'].reshape(batch_size, -1), optimizer_disc)
                output['losses']['loss_gen'] = loss_adv
                output['losses']['loss_disc'] = loss_disc

        if is_accum_last and self.global_step > 0 and self.global_step % self.cfg.GENERAL.LOG_STEPS == 0:
            self.tensorboard_logging(batch, output, self.global_step, train=True)

        self.log('train/loss', output['losses']['loss'], on_step=True, on_epoch=True, prog_bar=True, logger=False)

        return output

    def validation_step(self, batch: Dict, batch_idx: int, dataloader_idx=0) -> Dict:
        """
        Run a validation step and log to Tensorboard.
        Handles both single-image and video batches.
        When TBPTT is configured, uses chunked forward to avoid OOM on long sequences.
        """
        is_video = batch.get('img', torch.zeros(1)).ndim == 5
        is_causal = self.cfg.MODEL.MANO_HEAD.get('CAUSAL_ATTENTION', False)
        use_tbptt = is_causal and is_video and self.cfg.TRAIN.get('TBPTT', False)

        if use_tbptt:
            # Chunked validation: forward all chunks, compute loss on last chunk
            T = batch['img'].shape[1]
            chunk_size = self.cfg.TRAIN.get('CHUNK_SIZE', T)
            num_chunks = (T + chunk_size - 1) // chunk_size
            decoder_past_kv = None
            encoder_past_kv = None
            global_beta_state = None
            output = None

            with torch.no_grad():
                for chunk_idx in range(num_chunks):
                    start_idx = chunk_idx * chunk_size
                    actual_chunk = min(chunk_size, T - start_idx)
                    output, decoder_past_kv, encoder_past_kv, global_beta_state = self.forward_step_chunk(
                        batch, start_pos=start_idx, chunk_size=actual_chunk,
                        decoder_past_kv=decoder_past_kv, encoder_past_kv=encoder_past_kv,
                        global_beta_state=global_beta_state,
                        train=False,
                    )
                    decoder_past_kv = _detach_past_kv(decoder_past_kv)
                    encoder_past_kv = _detach_encoder_past_kv(encoder_past_kv)
                    global_beta_state = _detach_global_beta_state(global_beta_state)

            # Compute loss on last chunk for logging
            last_start = (num_chunks - 1) * chunk_size
            last_chunk = min(chunk_size, T - last_start)
            chunk_batch = self._slice_batch_chunk(batch, last_start, last_chunk)
            loss = self.compute_loss(chunk_batch, output, train=False)
            output['loss'] = loss
            self.tensorboard_logging(chunk_batch, output, self.global_step, train=False)
        else:
            if is_video:
                if is_causal:
                    flat_batch = self._flatten_video_batch(batch)
                    flat_batch['img'] = batch['img']
                    batch = flat_batch
                else:
                    batch = self._flatten_video_batch(batch)
            output = self.forward_step(batch, train=False)
            loss = self.compute_loss(batch, output, train=False)
            output['loss'] = loss
            self.tensorboard_logging(batch, output, self.global_step, train=False)

        # Make val loss reachable during training: log to progress bar + stdout
        # and flush TB writer so disk/blob has fresh val scalars without job exit.
        try:
            loss_val = loss.detach()
            self.log('val/loss', loss_val, on_epoch=True, prog_bar=True,
                     logger=False, sync_dist=True)
            log.info(f"[val] step={self.global_step} loss={loss_val.item():.6f}")
        except Exception as e:
            log.warning(f"val/loss stdout logging failed: {e}")
        try:
            if hasattr(self.logger, 'experiment') and hasattr(self.logger.experiment, 'flush'):
                self.logger.experiment.flush()
        except Exception as e:
            log.warning(f"TB flush failed: {e}")

        return output
