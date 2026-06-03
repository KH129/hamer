import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import einops
import logging

from ...utils.geometry import rot6d_to_rotmat, aa_to_rotmat
from ..components.pose_transformer import TransformerDecoder, CausalTransformerDecoder

logger = logging.getLogger(__name__)

def build_mano_head(cfg):
    mano_head_type = cfg.MODEL.MANO_HEAD.get('TYPE', 'hamer')
    if  mano_head_type == 'transformer_decoder':
        return MANOTransformerDecoderHead(cfg)
    else:
        raise ValueError('Unknown MANO head type: {}'.format(mano_head_type))

class MANOTransformerDecoderHead(nn.Module):
    """ Cross-attention based MANO Transformer decoder
    """

    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.causal = cfg.MODEL.MANO_HEAD.get('CAUSAL_ATTENTION', False)
        self.joint_rep_type = cfg.MODEL.MANO_HEAD.get('JOINT_REP', '6d')
        self.joint_rep_dim = {'6d': 6, 'aa': 3}[self.joint_rep_type]
        npose = self.joint_rep_dim * (cfg.MANO.NUM_HAND_JOINTS + 1)
        self.npose = npose
        self.input_is_mean_shape = cfg.MODEL.MANO_HEAD.get('TRANSFORMER_INPUT', 'zero') == 'mean_shape'
        transformer_args = dict(
            num_tokens=1,
            token_dim=(npose + 10 + 3) if self.input_is_mean_shape else 1,
            dim=1024,
        )
        transformer_args = (transformer_args | dict(cfg.MODEL.MANO_HEAD.TRANSFORMER_DECODER))

        if self.causal:
            causal_args = {k: v for k, v in transformer_args.items()}
            causal_args['max_cache_len'] = cfg.MODEL.MANO_HEAD.get('MAX_CACHE_LEN', 128)
            causal_args['per_frame_cross_attn'] = cfg.MODEL.MANO_HEAD.get('PER_FRAME_CROSS_ATTN', False)
            causal_args['pe_type'] = cfg.MODEL.MANO_HEAD.get('PE_TYPE', 'sinusoidal')
            causal_args['num_sink_tokens'] = cfg.MODEL.MANO_HEAD.get('NUM_SINK_TOKENS', 0)
            self.transformer = CausalTransformerDecoder(**causal_args)
            logger.info(
                f"Using CausalTransformerDecoder "
                f"(pe_type={causal_args['pe_type']}, "
                f"num_sink_tokens={causal_args['num_sink_tokens']})"
            )
        else:
            self.transformer = TransformerDecoder(**transformer_args)

        dim=transformer_args['dim']
        self.decpose = nn.Linear(dim, npose)
        self.decshape = nn.Linear(dim, 10)
        self.deccam = nn.Linear(dim, 3)

        # Global-β head: pools T-frame tokens to predict one shared β per video.
        # When enabled, replaces per-frame decshape's output (per-frame β residual
        # stream is bypassed). decshape is still kept around so existing checkpoints
        # load strict=True; its outputs are simply ignored in temporal mode.
        self.global_beta_head = cfg.MODEL.MANO_HEAD.get('GLOBAL_BETA_HEAD', False)
        if self.global_beta_head:
            self.decshape_global = nn.Linear(dim, 10)
            # Warm-start from per-frame decshape weights so behavior at init
            # matches an untrained global head averaged across T frames.
            with torch.no_grad():
                self.decshape_global.weight.copy_(self.decshape.weight)
                self.decshape_global.bias.copy_(self.decshape.bias)
            logger.info("Global-β head enabled (decshape_global initialized from decshape)")

        if cfg.MODEL.MANO_HEAD.get('INIT_DECODER_XAVIER', False):
            nn.init.xavier_uniform_(self.decpose.weight, gain=0.01)
            nn.init.xavier_uniform_(self.decshape.weight, gain=0.01)
            nn.init.xavier_uniform_(self.deccam.weight, gain=0.01)

        # H3 ablation: reinitialize SA layers in CausalTransformerDecoder to avoid
        # pretrained per-frame SA weights biasing cross-frame learning
        if cfg.MODEL.MANO_HEAD.get('REINIT_SA', False) and self.causal:
            logger.info("Reinitializing CausalSelfAttentionWithCache layers (REINIT_SA=True)")
            for layer_group in self.transformer.transformer.layers:
                sa_prenorm = layer_group[0]  # PreNorm wrapping CausalSelfAttentionWithCache
                sa_module = sa_prenorm.fn
                for param_name in ['to_q', 'to_k', 'to_v', 'to_out']:
                    module = getattr(sa_module, param_name)
                    if isinstance(module, nn.Linear):
                        nn.init.xavier_uniform_(module.weight)
                        if module.bias is not None:
                            nn.init.zeros_(module.bias)
                    elif isinstance(module, nn.Sequential):
                        for sub in module:
                            if isinstance(sub, nn.Linear):
                                nn.init.xavier_uniform_(sub.weight)
                                if sub.bias is not None:
                                    nn.init.zeros_(sub.bias)

        mean_params = np.load(cfg.MANO.MEAN_PARAMS)
        init_hand_pose = torch.from_numpy(mean_params['pose'].astype(np.float32)).unsqueeze(0)
        init_betas = torch.from_numpy(mean_params['shape'].astype('float32')).unsqueeze(0)
        init_cam = torch.from_numpy(mean_params['cam'].astype(np.float32)).unsqueeze(0)
        self.register_buffer('init_hand_pose', init_hand_pose)
        self.register_buffer('init_betas', init_betas)
        self.register_buffer('init_cam', init_cam)

    def forward(self, x, **kwargs):
        """
        Args:
            x: (B*T, C, H, W) backbone features (already flattened)
            **kwargs:
                num_frames: int, T for video (default 1 = single-image)
                start_pos, past_kv, use_cache: for causal caching (TBPTT)
        Returns:
            pred_mano_params, pred_cam, pred_mano_params_list
            All outputs are in (B*T, ...) format for compatibility with loss computation.
            If causal: also returns new_past_kv in pred_mano_params_list['past_kv']
        """
        num_frames = kwargs.get('num_frames', 1)
        T = num_frames
        BT = x.shape[0]
        B = BT // T

        # Build context for cross-attention
        if self.causal and T > 1:
            # Temporal mode: reshape to (B, T, C, H, W) for proper context formation
            per_frame_ca = self.cfg.MODEL.MANO_HEAD.get('PER_FRAME_CROSS_ATTN', False)
            x_5d = x.reshape(B, T, *x.shape[1:])
            if per_frame_ca:
                context = einops.rearrange(x_5d, 'b t c h w -> (b t) (h w) c')
            else:
                context = einops.rearrange(x_5d, 'b t c h w -> b (t h w) c')
        else:
            # Single-frame or non-causal: standard (BT, HW, C) context
            context = einops.rearrange(x, 'b c h w -> b (h w) c')

        init_hand_pose = self.init_hand_pose.expand(BT, -1)
        init_betas = self.init_betas.expand(BT, -1)
        init_cam = self.init_cam.expand(BT, -1)

        if self.joint_rep_type == 'aa':
            raise NotImplementedError

        pred_hand_pose = init_hand_pose
        pred_betas = init_betas
        pred_cam = init_cam
        pred_hand_pose_list = []
        pred_betas_list = []
        pred_cam_list = []

        # For causal mode, cache is managed OUTSIDE the IEF loop
        start_pos = kwargs.get('start_pos', 0)
        past_kv = kwargs.get('past_kv', None)
        use_cache = kwargs.get('use_cache', True) if self.causal else False
        kv_drop_rate = kwargs.get('kv_drop_rate', 0.0)
        new_past_kv = None

        # Global-β running-mean state: (sum: (B, D), count: int) carried across
        # TBPTT chunks. None on first call (or single-image).
        global_beta_state_in = kwargs.get('global_beta_state', None)
        new_global_beta_state = None

        # Reshape predictions to (B, T, dim) for temporal IEF when causal
        is_temporal = self.causal and T > 1
        if is_temporal:
            pred_hand_pose = pred_hand_pose.reshape(B, T, -1)
            pred_betas = pred_betas.reshape(B, T, -1)
            pred_cam = pred_cam.reshape(B, T, -1)

        for i in range(self.cfg.MODEL.MANO_HEAD.get('IEF_ITERS', 1)):
            if is_temporal:
                # Token: (B, T, token_dim)
                if self.input_is_mean_shape:
                    token = torch.cat([pred_hand_pose, pred_betas, pred_cam], dim=-1)
                else:
                    token = torch.zeros(B, T, 1, device=x.device, dtype=x.dtype)
            else:
                # Token: (BT, 1, token_dim)
                if self.input_is_mean_shape:
                    token = torch.cat([pred_hand_pose, pred_betas, pred_cam], dim=1)[:,None,:]
                else:
                    token = torch.zeros(BT, 1, 1).to(x.device)

            if self.causal:
                # Only update cache on the LAST IEF iteration
                iter_use_cache = use_cache and (i == self.cfg.MODEL.MANO_HEAD.get('IEF_ITERS', 1) - 1)
                token_out, iter_past_kv = self.transformer(
                    token, context=context,
                    start_pos=start_pos, past_kv=past_kv,
                    use_cache=iter_use_cache, kv_drop_rate=kv_drop_rate,
                )
                if iter_use_cache:
                    new_past_kv = iter_past_kv
            else:
                token_out = self.transformer(token, context=context)

            if is_temporal:
                # token_out: (B, T, D) → flatten for linear heads
                token_out_bt = token_out  # keep (B, T, D) for global pooling
                token_out_flat = token_out.reshape(BT, -1)
                pred_hand_pose = pred_hand_pose.reshape(BT, -1)
                pred_betas = pred_betas.reshape(BT, -1)
                pred_cam = pred_cam.reshape(BT, -1)

                pred_hand_pose = self.decpose(token_out_flat) + pred_hand_pose
                if self.global_beta_head:
                    # Running mean across TBPTT chunks: detached prev sum + current.
                    chunk_sum = token_out_bt.sum(dim=1)  # (B, D), grad-tracked
                    chunk_count = T
                    if global_beta_state_in is not None:
                        prev_sum, prev_count = global_beta_state_in
                        # prev_sum already detached by caller (TBPTT loop)
                        total_sum = prev_sum + chunk_sum
                        total_count = prev_count + chunk_count
                    else:
                        total_sum = chunk_sum
                        total_count = chunk_count
                    pooled = total_sum / float(total_count)  # (B, D)
                    beta_global = self.decshape_global(pooled)  # (B, 10)
                    pred_betas = beta_global.unsqueeze(1).expand(B, T, 10).reshape(BT, -1)
                    # Keep per-frame decshape call as a no-op consumer of grads only
                    # on last IEF iter we update returned state
                    if i == self.cfg.MODEL.MANO_HEAD.get('IEF_ITERS', 1) - 1:
                        new_global_beta_state = (total_sum, total_count)
                else:
                    pred_betas = self.decshape(token_out_flat) + pred_betas
                pred_cam = self.deccam(token_out_flat) + pred_cam
                pred_hand_pose_list.append(pred_hand_pose)
                pred_betas_list.append(pred_betas)
                pred_cam_list.append(pred_cam)

                # Reshape back to (B, T, dim) for next IEF iteration
                pred_hand_pose = pred_hand_pose.reshape(B, T, -1)
                pred_betas = pred_betas.reshape(B, T, -1)
                pred_cam = pred_cam.reshape(B, T, -1)
            else:
                token_out = token_out.squeeze(1)  # (BT, D)
                pred_hand_pose = self.decpose(token_out) + pred_hand_pose
                pred_betas = self.decshape(token_out) + pred_betas
                pred_cam = self.deccam(token_out) + pred_cam
                pred_hand_pose_list.append(pred_hand_pose)
                pred_betas_list.append(pred_betas)
                pred_cam_list.append(pred_cam)

        # Flatten predictions to (BT, ...) for output
        if is_temporal:
            pred_hand_pose = pred_hand_pose.reshape(BT, -1)
            pred_betas = pred_betas.reshape(BT, -1)
            pred_cam = pred_cam.reshape(BT, -1)

        joint_conversion_fn = {
            '6d': rot6d_to_rotmat,
            'aa': lambda x: aa_to_rotmat(x.view(-1, 3).contiguous())
        }[self.joint_rep_type]

        pred_mano_params_list = {}
        pred_mano_params_list['hand_pose'] = torch.cat([joint_conversion_fn(pbp.reshape(BT, -1)).reshape(BT, -1, 3, 3)[:, 1:, :, :] for pbp in pred_hand_pose_list], dim=0)
        pred_mano_params_list['betas'] = torch.cat([b.reshape(BT, -1) for b in pred_betas_list], dim=0)
        pred_mano_params_list['cam'] = torch.cat([c.reshape(BT, -1) for c in pred_cam_list], dim=0)
        if new_past_kv is not None:
            pred_mano_params_list['past_kv'] = new_past_kv
        if new_global_beta_state is not None:
            pred_mano_params_list['global_beta_state'] = new_global_beta_state

        pred_hand_pose = joint_conversion_fn(pred_hand_pose).reshape(BT, self.cfg.MANO.NUM_HAND_JOINTS+1, 3, 3)

        pred_mano_params = {'global_orient': pred_hand_pose[:, [0]],
                            'hand_pose': pred_hand_pose[:, 1:],
                            'betas': pred_betas}
        return pred_mano_params, pred_cam, pred_mano_params_list
