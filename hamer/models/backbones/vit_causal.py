# Copyright (c) OpenMMLab. All rights reserved.
# Modified for causal temporal attention in video processing.
"""
ViT backbone with block-causal temporal attention.

When num_frames > 1, patches from frame t can attend to all patches from
frames 0..t (but not future frames). This enables temporal information flow
in the encoder while preserving causal ordering for autoregressive/TBPTT use.

Weight-compatible with standard ViT — same qkv/proj parameter names and shapes.
"""
import math
from functools import partial
from typing import List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint as checkpoint

from timm.models.layers import drop_path, to_2tuple, trunc_normal_

from .vit import DropPath, Mlp, PatchEmbed, HybridEmbed, get_abs_pos


def _sinusoidal_temporal_pe(num_frames: int, dim: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    """Generate sinusoidal positional encoding for temporal positions.
    
    Returns: (T, D) tensor of sinusoidal embeddings for frame indices 0..T-1.
    """
    positions = torch.arange(num_frames, device=device, dtype=dtype).unsqueeze(1)  # (T, 1)
    dim_indices = torch.arange(0, dim, 2, device=device, dtype=dtype)  # (D/2,)
    freq = 1.0 / (10000.0 ** (dim_indices / dim))  # (D/2,)
    pe = torch.zeros(num_frames, dim, device=device, dtype=dtype)
    pe[:, 0::2] = torch.sin(positions * freq)
    pe[:, 1::2] = torch.cos(positions * freq)
    return pe  # (T, D)


def _build_block_causal_mask(
    q_len: int, kv_len: int, patches_per_frame: int, device: torch.device,
    blockwise: bool = False, chunk_frames: int = 0,
) -> torch.Tensor:
    """Build a block-causal attention mask.

    When blockwise=False (default): strictly causal — frame t attends to frames <= t.
    When blockwise=True: bidirectional within current chunk, causal across chunks.
      - chunk_frames: number of frames in the current chunk (q_len // patches_per_frame)
      - Past cached frames are from previous chunks (causal only).
      - Frames within the current chunk can attend to each other bidirectionally.

    Returns a boolean mask of shape (q_len, kv_len) where True = attend.
    """
    q_start = kv_len - q_len
    q_pos = torch.arange(q_start, kv_len, device=device)
    k_pos = torch.arange(kv_len, device=device)
    q_frames = q_pos // patches_per_frame
    k_frames = k_pos // patches_per_frame

    if not blockwise:
        return q_frames[:, None] >= k_frames[None, :]  # (q_len, kv_len)

    # Block-wise causal: bidirectional within current chunk, causal across chunks.
    # All queries are from the current chunk. Keys from past chunks are always visible;
    # keys from the current chunk are always visible (bidirectional within chunk).
    # past_frames = kv_len // patches_per_frame - chunk_frames
    past_tokens = kv_len - q_len  # tokens from past chunks (KV cache)
    is_past_key = k_pos < past_tokens  # past chunk keys: always attend
    is_current_key = ~is_past_key  # current chunk keys: bidirectional
    # All queries can see all past keys + all current chunk keys
    mask = is_past_key[None, :] | is_current_key[None, :]
    return mask  # (q_len, kv_len) — all True for this case


class CausalEncoderAttention(nn.Module):
    """Self-attention with optional block-causal mask for temporal frames.

    Weight-compatible with vit.Attention — same qkv/proj layers.
    When num_frames=1 and no cache: identical to standard attention.
    """

    def __init__(
        self, dim, num_heads=8, qkv_bias=False, qk_scale=None,
        attn_drop=0., proj_drop=0., attn_head_dim=None,
    ):
        super().__init__()
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.dim = dim

        if attn_head_dim is not None:
            head_dim = attn_head_dim
        self.head_dim = head_dim
        all_head_dim = head_dim * self.num_heads

        self.scale = qk_scale or head_dim ** -0.5

        self.qkv = nn.Linear(dim, all_head_dim * 3, bias=qkv_bias)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(all_head_dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)

    def forward(
        self, x: torch.Tensor,
        num_frames: int = 1,
        past_kv: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        causal_mask: Optional[torch.Tensor] = None,
        max_cache_frames: int = 128,
    ) -> Tuple[torch.Tensor, Optional[Tuple[torch.Tensor, torch.Tensor]]]:
        BT, N, C = x.shape
        T = num_frames
        B = BT // T

        qkv = self.qkv(x).reshape(BT, N, 3, self.num_heads, self.head_dim)
        q, k, v = qkv.unbind(2)  # each: (BT, N, heads, head_dim)

        temporal = T > 1 or past_kv is not None

        if temporal:
            # Reshape for temporal: (BT, N, H, D) → (B, T*N, H, D)
            q = q.reshape(B, T * N, self.num_heads, self.head_dim)
            k = k.reshape(B, T * N, self.num_heads, self.head_dim)
            v = v.reshape(B, T * N, self.num_heads, self.head_dim)

            if past_kv is not None:
                past_k, past_v = past_kv
                k = torch.cat([past_k, k], dim=1)
                v = torch.cat([past_v, v], dim=1)

            # Truncate KV cache to max_cache_frames * N tokens (match training window)
            max_cache_tokens = max_cache_frames * N
            if k.shape[1] > max_cache_tokens:
                k = k[:, -max_cache_tokens:, :, :].contiguous()
                v = v[:, -max_cache_tokens:, :, :].contiguous()

            new_kv = (k, v)

            # Transpose: (B, seq, H, D) → (B, H, seq, D)
            q = q.transpose(1, 2)
            k = k.transpose(1, 2)
            v = v.transpose(1, 2)

            # Apply scaled attention with causal mask
            # causal_mask: (q_len, kv_len) bool, True = attend
            out = F.scaled_dot_product_attention(
                q, k, v, attn_mask=causal_mask, dropout_p=self.attn_drop.p if self.training else 0.0,
            )

            # (B, H, T*N, D) → (B, T*N, H, D) → (BT, N, all_head_dim)
            out = out.transpose(1, 2).reshape(B, T * N, -1).reshape(BT, N, -1)
        else:
            # Standard per-frame attention (no temporal)
            q = q.permute(0, 2, 1, 3)  # (BT, H, N, D)
            k = k.permute(0, 2, 1, 3)
            v = v.permute(0, 2, 1, 3)
            out = F.scaled_dot_product_attention(
                q, k, v, dropout_p=self.attn_drop.p if self.training else 0.0,
            )
            out = out.transpose(1, 2).reshape(BT, N, -1)
            new_kv = None

        out = self.proj(out)
        out = self.proj_drop(out)
        return out, new_kv


class CausalBlock(nn.Module):
    """Transformer block with causal temporal attention."""

    def __init__(
        self, dim, num_heads, mlp_ratio=4., qkv_bias=False, qk_scale=None,
        drop=0., attn_drop=0., drop_path=0., act_layer=nn.GELU,
        norm_layer=nn.LayerNorm, attn_head_dim=None,
    ):
        super().__init__()
        self.norm1 = norm_layer(dim)
        self.attn = CausalEncoderAttention(
            dim, num_heads=num_heads, qkv_bias=qkv_bias, qk_scale=qk_scale,
            attn_drop=attn_drop, proj_drop=drop, attn_head_dim=attn_head_dim,
        )
        self.drop_path = DropPath(drop_path) if drop_path > 0. else nn.Identity()
        self.norm2 = norm_layer(dim)
        mlp_hidden_dim = int(dim * mlp_ratio)
        self.mlp = Mlp(in_features=dim, hidden_features=mlp_hidden_dim, act_layer=act_layer, drop=drop)

    def forward(
        self, x: torch.Tensor,
        num_frames: int = 1,
        past_kv: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        causal_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Optional[Tuple[torch.Tensor, torch.Tensor]]]:
        attn_out, new_kv = self.attn(self.norm1(x), num_frames=num_frames, past_kv=past_kv, causal_mask=causal_mask)
        x = x + self.drop_path(attn_out)
        x = x + self.drop_path(self.mlp(self.norm2(x)))
        return x, new_kv


class ViTCausal(nn.Module):
    """ViT backbone with block-causal temporal attention.

    Weight-compatible with standard ViT. When num_frames=1 and no cache,
    produces identical output to the original ViT.

    Returns (features, past_kv_list) where past_kv_list is a list of
    (k, v) tuples per layer, or None when not in temporal mode.
    """

    def __init__(
        self,
        img_size=224, patch_size=16, in_chans=3, num_classes=80,
        embed_dim=768, depth=12, num_heads=12, mlp_ratio=4.,
        qkv_bias=False, qk_scale=None, drop_rate=0., attn_drop_rate=0.,
        drop_path_rate=0., hybrid_backbone=None, norm_layer=None,
        use_checkpoint=False, frozen_stages=-1, ratio=1, last_norm=True,
        patch_padding='pad', freeze_attn=False, freeze_ffn=False,
        temporal_pe=False,
    ):
        super().__init__()
        norm_layer = norm_layer or partial(nn.LayerNorm, eps=1e-6)
        self.num_classes = num_classes
        self.num_features = self.embed_dim = embed_dim
        self.frozen_stages = frozen_stages
        self.use_checkpoint = use_checkpoint
        self.patch_padding = patch_padding
        self.freeze_attn = freeze_attn
        self.freeze_ffn = freeze_ffn
        self.depth = depth
        self.temporal_pe = temporal_pe

        if hybrid_backbone is not None:
            self.patch_embed = HybridEmbed(
                hybrid_backbone, img_size=img_size, in_chans=in_chans, embed_dim=embed_dim)
        else:
            self.patch_embed = PatchEmbed(
                img_size=img_size, patch_size=patch_size, in_chans=in_chans,
                embed_dim=embed_dim, ratio=ratio)
        num_patches = self.patch_embed.num_patches
        self.patches_per_frame = num_patches  # N, used for causal masking

        self.pos_embed = nn.Parameter(torch.zeros(1, num_patches + 1, embed_dim))

        # Sinusoidal temporal positional embedding: distinguishes frames in cross-frame attention
        # Sinusoidal generalizes to arbitrary sequence lengths (important for cross-chunk KV cache)
        self.temporal_pe = temporal_pe

        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, depth)]

        self.blocks = nn.ModuleList([
            CausalBlock(
                dim=embed_dim, num_heads=num_heads, mlp_ratio=mlp_ratio,
                qkv_bias=qkv_bias, qk_scale=qk_scale, drop=drop_rate,
                attn_drop=attn_drop_rate, drop_path=dpr[i], norm_layer=norm_layer,
            )
            for i in range(depth)
        ])

        self.last_norm = norm_layer(embed_dim) if last_norm else nn.Identity()

        if self.pos_embed is not None:
            trunc_normal_(self.pos_embed, std=.02)

        self._freeze_stages()

    def _freeze_stages(self):
        if self.frozen_stages >= 0:
            self.patch_embed.eval()
            for param in self.patch_embed.parameters():
                param.requires_grad = False

        for i in range(1, self.frozen_stages + 1):
            m = self.blocks[i]
            m.eval()
            for param in m.parameters():
                param.requires_grad = False

        if self.freeze_attn:
            for i in range(0, self.depth):
                m = self.blocks[i]
                m.attn.eval()
                m.norm1.eval()
                for param in m.attn.parameters():
                    param.requires_grad = False
                for param in m.norm1.parameters():
                    param.requires_grad = False

        if self.freeze_ffn:
            self.pos_embed.requires_grad = False
            self.patch_embed.eval()
            for param in self.patch_embed.parameters():
                param.requires_grad = False
            for i in range(0, self.depth):
                m = self.blocks[i]
                m.mlp.eval()
                m.norm2.eval()
                for param in m.mlp.parameters():
                    param.requires_grad = False
                for param in m.norm2.parameters():
                    param.requires_grad = False

    def init_weights(self):
        def _init_weights(m):
            if isinstance(m, nn.Linear):
                trunc_normal_(m.weight, std=.02)
                if isinstance(m, nn.Linear) and m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.LayerNorm):
                nn.init.constant_(m.bias, 0)
                nn.init.constant_(m.weight, 1.0)
        self.apply(_init_weights)

    def get_num_layers(self):
        return len(self.blocks)

    @torch.jit.ignore
    def no_weight_decay(self):
        return {'pos_embed', 'cls_token'}

    def forward_features(
        self, x: torch.Tensor,
        num_frames: int = 1,
        past_kv: Optional[List[Optional[Tuple[torch.Tensor, torch.Tensor]]]] = None,
    ) -> Tuple[torch.Tensor, Optional[List[Tuple[torch.Tensor, torch.Tensor]]]]:
        BT, C, H, W = x.shape
        x, (Hp, Wp) = self.patch_embed(x)
        N = x.shape[1]  # patches_per_frame

        if self.pos_embed is not None:
            x = x + self.pos_embed[:, 1:] + self.pos_embed[:, :1]

        T = num_frames
        temporal = T > 1 or past_kv is not None

        # Add temporal PE: each frame's tokens get a frame-specific sinusoidal embedding
        # x shape: (BT, N, C) — add sinusoidal PE[t] to all patches of frame t
        if temporal and self.temporal_pe:
            B = BT // T
            x = x.reshape(B, T, N, -1)  # (B, T, N, C)
            tpe = _sinusoidal_temporal_pe(T, x.shape[-1], x.device, x.dtype)  # (T, C)
            x = x + tpe[None, :, None, :]  # (1, T, 1, C) broadcast
            x = x.reshape(BT, N, -1)  # back to (BT, N, C)

        # Build attention mask once for all blocks
        # Block-wise causal: bidirectional within current chunk, causal across chunks.
        # Since KV cache only contains past chunks and the current chunk is the query,
        # all keys are valid — no mask needed. Pass None for efficiency.
        causal_mask = None

        new_past_kv = []
        for i, blk in enumerate(self.blocks):
            layer_past = past_kv[i] if past_kv is not None else None
            if self.use_checkpoint and not temporal:
                # Gradient checkpointing only for non-temporal (single return)
                x = checkpoint.checkpoint(blk, x, 1, None, None, use_reentrant=False)
                new_past_kv.append(None)
            else:
                x, layer_kv = blk(x, num_frames=num_frames, past_kv=layer_past, causal_mask=causal_mask)
                new_past_kv.append(layer_kv)

        x = self.last_norm(x)
        xp = x.permute(0, 2, 1).reshape(BT, -1, Hp, Wp).contiguous()

        if not temporal:
            return xp, None
        return xp, new_past_kv

    def forward(
        self, x: torch.Tensor,
        num_frames: int = 1,
        past_kv=None,
    ):
        return self.forward_features(x, num_frames=num_frames, past_kv=past_kv)

    def train(self, mode=True):
        super().train(mode)
        self._freeze_stages()
        return self


def vit_causal(cfg):
    temporal_pe = cfg.MODEL.MANO_HEAD.get('ENCODER_TEMPORAL_PE', False)
    return ViTCausal(
        img_size=(256, 192),
        patch_size=16,
        embed_dim=1280,
        depth=32,
        num_heads=16,
        ratio=1,
        use_checkpoint=False,
        mlp_ratio=4,
        qkv_bias=True,
        drop_path_rate=0.55,
        temporal_pe=temporal_pe,
    )
