from inspect import isfunction
from typing import Callable, Optional, List, Tuple
import math

import torch
from einops import rearrange
from einops.layers.torch import Rearrange
from torch import nn

from .t_cond_mlp import (
    AdaptiveLayerNorm1D,
    FrequencyEmbedder,
    normalization_layer,
)
# from .vit import Attention, FeedForward


def exists(val):
    return val is not None


def default(val, d):
    if exists(val):
        return val
    return d() if isfunction(d) else d


class PreNorm(nn.Module):
    def __init__(self, dim: int, fn: Callable, norm: str = "layer", norm_cond_dim: int = -1):
        super().__init__()
        self.norm = normalization_layer(norm, dim, norm_cond_dim)
        self.fn = fn

    def forward(self, x: torch.Tensor, *args, **kwargs):
        if isinstance(self.norm, AdaptiveLayerNorm1D):
            return self.fn(self.norm(x, *args), **kwargs)
        else:
            return self.fn(self.norm(x), **kwargs)


class FeedForward(nn.Module):
    def __init__(self, dim, hidden_dim, dropout=0.0):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, dim),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        return self.net(x)


class Attention(nn.Module):
    def __init__(self, dim, heads=8, dim_head=64, dropout=0.0):
        super().__init__()
        inner_dim = dim_head * heads
        project_out = not (heads == 1 and dim_head == dim)

        self.heads = heads
        self.scale = dim_head**-0.5

        self.attend = nn.Softmax(dim=-1)
        self.dropout = nn.Dropout(dropout)

        self.to_qkv = nn.Linear(dim, inner_dim * 3, bias=False)

        self.to_out = (
            nn.Sequential(nn.Linear(inner_dim, dim), nn.Dropout(dropout))
            if project_out
            else nn.Identity()
        )

    def forward(self, x):
        qkv = self.to_qkv(x).chunk(3, dim=-1)
        q, k, v = map(lambda t: rearrange(t, "b n (h d) -> b h n d", h=self.heads), qkv)

        dots = torch.matmul(q, k.transpose(-1, -2)) * self.scale

        attn = self.attend(dots)
        attn = self.dropout(attn)

        out = torch.matmul(attn, v)
        out = rearrange(out, "b h n d -> b n (h d)")
        return self.to_out(out)


def sinusoidal_positional_embedding(
    positions: torch.Tensor,
    dim: int,
    device=None,
    dtype=None,
) -> torch.Tensor:
    """Standard sinusoidal PE (Vaswani et al.). Returns (T, dim)."""
    if device is None:
        device = positions.device
    if dtype is None:
        dtype = torch.float32
    positions = positions.to(device=device)
    half_dim = dim // 2
    div_term = torch.exp(
        torch.arange(half_dim, device=device, dtype=dtype) * (-math.log(10000.0) / half_dim)
    )
    angle = positions.to(dtype=dtype).unsqueeze(1) * div_term.unsqueeze(0)
    pe = torch.zeros((positions.shape[0], dim), device=device, dtype=dtype)
    pe[:, 0:half_dim] = torch.sin(angle)
    pe[:, half_dim:2 * half_dim] = torch.cos(angle)
    return pe


class CausalSelfAttentionWithCache(nn.Module):
    """Causal self-attention with KV caching for temporal streaming.

    Optional attention sink (StreamingLLM-style): if ``num_sink_tokens > 0`` the
    layer holds learnable K/V parameters of shape ``(1, heads, S, dim_head)``
    that are prepended to the K/V sequence inside *every* forward call. They
    are never evicted by ``max_cache_len`` truncation and never dropped by
    ``kv_drop_rate``. They have no positional encoding (queries do not get a
    matching PE either, since PE is added at the embedding level upstream and
    sinks live "outside time"). The cache returned to the caller contains
    **only the non-sink portion**, so sinks are never duplicated across calls.
    """

    def __init__(self, dim, heads=8, dim_head=64, dropout=0.0,
                 num_sink_tokens: int = 0):
        super().__init__()
        inner_dim = heads * dim_head
        self.heads = heads
        self.dim_head = dim_head
        self.scale = dim_head ** -0.5
        self.num_sink_tokens = int(num_sink_tokens)
        project_out = not (heads == 1 and dim_head == dim)

        self.to_q = nn.Linear(dim, inner_dim, bias=False)
        self.to_k = nn.Linear(dim, inner_dim, bias=False)
        self.to_v = nn.Linear(dim, inner_dim, bias=False)

        self.attend = nn.Softmax(dim=-1)
        self.dropout = nn.Dropout(dropout)

        self.to_out = (
            nn.Sequential(nn.Linear(inner_dim, dim), nn.Dropout(dropout))
            if project_out
            else nn.Identity()
        )

        if self.num_sink_tokens > 0:
            # Small init matches typical learnable PE scale (≈ N(0, 0.02))
            self.sink_k = nn.Parameter(
                torch.randn(1, heads, self.num_sink_tokens, dim_head) * 0.02
            )
            self.sink_v = nn.Parameter(
                torch.randn(1, heads, self.num_sink_tokens, dim_head) * 0.02
            )

    def forward(
        self,
        x: torch.Tensor,
        past_kv: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        use_cache: bool = True,
        max_cache_len: int = 128,
        kv_drop_rate: float = 0.0,
    ):
        B, T, D = x.shape

        q = rearrange(self.to_q(x), "b t (h d) -> b h t d", h=self.heads)
        k = rearrange(self.to_k(x), "b t (h d) -> b h t d", h=self.heads)
        v = rearrange(self.to_v(x), "b t (h d) -> b h t d", h=self.heads)

        if past_kv is not None:
            past_k, past_v = past_kv
            # Random temporal masking: drop past KV entries during training.
            # Sinks are NOT in past_kv (we strip them before returning), so they
            # are never affected by kv_drop_rate.
            if self.training and kv_drop_rate > 0 and past_k.shape[2] > 0:
                S_past_orig = past_k.shape[2]
                keep_mask = torch.rand(S_past_orig, device=x.device) > kv_drop_rate
                # Always keep at least 1 entry
                if not keep_mask.any():
                    keep_mask[0] = True
                past_k = past_k[:, :, keep_mask, :]
                past_v = past_v[:, :, keep_mask, :]
            k_all = torch.cat([past_k, k], dim=2)
            v_all = torch.cat([past_v, v], dim=2)
        else:
            k_all, v_all = k, v

        # Prepend learnable sink K/V (never evicted, never PE-d, never dropped).
        if self.num_sink_tokens > 0:
            sink_k = self.sink_k.to(dtype=k_all.dtype).expand(B, -1, -1, -1)
            sink_v = self.sink_v.to(dtype=v_all.dtype).expand(B, -1, -1, -1)
            k_all = torch.cat([sink_k, k_all], dim=2)
            v_all = torch.cat([sink_v, v_all], dim=2)

        S_total = k_all.shape[2]
        S_past = S_total - T

        # Block-wise causal: bidirectional within current chunk, causal across chunks.
        # All T query positions can attend to all S_past (past chunks) + all T (current chunk).
        # This is equivalent to no masking at all — past is via KV cache (always visible),
        # current chunk is bidirectional. Future chunks are never in the KV cache.
        # So we only need masking when there's no past and T > 1 with strict causal.
        # With block-wise causal: no mask needed — all keys are valid for all queries.
        dots = torch.matmul(q, k_all.transpose(-1, -2)) * self.scale
        # No masking needed: past keys (from KV cache) are always from earlier chunks,
        # current chunk keys are bidirectional. Future chunks are never present.

        attn = self.attend(dots)
        attn = self.dropout(attn)

        out = torch.matmul(attn, v_all)
        out = rearrange(out, "b h t d -> b t (h d)")
        out = self.to_out(out)

        new_past = None
        if use_cache:
            # Strip sinks from k_all/v_all before caching — they are re-prepended
            # fresh on the next call from self.sink_k/sink_v.
            S = self.num_sink_tokens
            if S > 0:
                k_nosink = k_all[:, :, S:, :]
                v_nosink = v_all[:, :, S:, :]
            else:
                k_nosink, v_nosink = k_all, v_all

            S_nosink = k_nosink.shape[2]
            # max_cache_len budgets the *non-sink* past plus current chunk
            # (matching the original semantics when num_sink_tokens == 0).
            if S_nosink > max_cache_len:
                k_keep = k_nosink[:, :, -max_cache_len:, :].contiguous()
                v_keep = v_nosink[:, :, -max_cache_len:, :].contiguous()
            else:
                k_keep, v_keep = k_nosink.contiguous(), v_nosink.contiguous()
            new_past = (k_keep, v_keep)

        return out, new_past


class CrossAttention(nn.Module):
    def __init__(self, dim, context_dim=None, heads=8, dim_head=64, dropout=0.0):
        super().__init__()
        inner_dim = dim_head * heads
        project_out = not (heads == 1 and dim_head == dim)

        self.heads = heads
        self.scale = dim_head**-0.5

        self.attend = nn.Softmax(dim=-1)
        self.dropout = nn.Dropout(dropout)

        context_dim = default(context_dim, dim)
        self.to_kv = nn.Linear(context_dim, inner_dim * 2, bias=False)
        self.to_q = nn.Linear(dim, inner_dim, bias=False)

        self.to_out = (
            nn.Sequential(nn.Linear(inner_dim, dim), nn.Dropout(dropout))
            if project_out
            else nn.Identity()
        )

    def forward(self, x, context=None):
        context = default(context, x)
        k, v = self.to_kv(context).chunk(2, dim=-1)
        q = self.to_q(x)
        q, k, v = map(lambda t: rearrange(t, "b n (h d) -> b h n d", h=self.heads), [q, k, v])

        dots = torch.matmul(q, k.transpose(-1, -2)) * self.scale

        attn = self.attend(dots)
        attn = self.dropout(attn)

        out = torch.matmul(attn, v)
        out = rearrange(out, "b h n d -> b n (h d)")
        return self.to_out(out)


class Transformer(nn.Module):
    def __init__(
        self,
        dim: int,
        depth: int,
        heads: int,
        dim_head: int,
        mlp_dim: int,
        dropout: float = 0.0,
        norm: str = "layer",
        norm_cond_dim: int = -1,
    ):
        super().__init__()
        self.layers = nn.ModuleList([])
        for _ in range(depth):
            sa = Attention(dim, heads=heads, dim_head=dim_head, dropout=dropout)
            ff = FeedForward(dim, mlp_dim, dropout=dropout)
            self.layers.append(
                nn.ModuleList(
                    [
                        PreNorm(dim, sa, norm=norm, norm_cond_dim=norm_cond_dim),
                        PreNorm(dim, ff, norm=norm, norm_cond_dim=norm_cond_dim),
                    ]
                )
            )

    def forward(self, x: torch.Tensor, *args):
        for attn, ff in self.layers:
            x = attn(x, *args) + x
            x = ff(x, *args) + x
        return x


class TransformerCrossAttn(nn.Module):
    def __init__(
        self,
        dim: int,
        depth: int,
        heads: int,
        dim_head: int,
        mlp_dim: int,
        dropout: float = 0.0,
        norm: str = "layer",
        norm_cond_dim: int = -1,
        context_dim: Optional[int] = None,
    ):
        super().__init__()
        self.layers = nn.ModuleList([])
        for _ in range(depth):
            sa = Attention(dim, heads=heads, dim_head=dim_head, dropout=dropout)
            ca = CrossAttention(
                dim, context_dim=context_dim, heads=heads, dim_head=dim_head, dropout=dropout
            )
            ff = FeedForward(dim, mlp_dim, dropout=dropout)
            self.layers.append(
                nn.ModuleList(
                    [
                        PreNorm(dim, sa, norm=norm, norm_cond_dim=norm_cond_dim),
                        PreNorm(dim, ca, norm=norm, norm_cond_dim=norm_cond_dim),
                        PreNorm(dim, ff, norm=norm, norm_cond_dim=norm_cond_dim),
                    ]
                )
            )

    def forward(self, x: torch.Tensor, *args, context=None, context_list=None):
        if context_list is None:
            context_list = [context] * len(self.layers)
        if len(context_list) != len(self.layers):
            raise ValueError(f"len(context_list) != len(self.layers) ({len(context_list)} != {len(self.layers)})")

        for i, (self_attn, cross_attn, ff) in enumerate(self.layers):
            x = self_attn(x, *args) + x
            x = cross_attn(x, *args, context=context_list[i]) + x
            x = ff(x, *args) + x
        return x


class CausalTransformerCrossAttn(nn.Module):
    """Decoder with causal self-attention (with KV cache) + cross-attention."""

    def __init__(
        self,
        dim: int,
        depth: int,
        heads: int,
        dim_head: int,
        mlp_dim: int,
        dropout: float = 0.0,
        norm: str = "layer",
        norm_cond_dim: int = -1,
        context_dim: Optional[int] = None,
        max_cache_len: int = 128,
        per_frame_cross_attn: bool = False,
        num_sink_tokens: int = 0,
    ):
        super().__init__()
        self.max_cache_len = max_cache_len
        self.per_frame_cross_attn = per_frame_cross_attn
        self.num_sink_tokens = int(num_sink_tokens)

        self.layers = nn.ModuleList([])
        for _ in range(depth):
            sa = CausalSelfAttentionWithCache(
                dim, heads=heads, dim_head=dim_head, dropout=dropout,
                num_sink_tokens=self.num_sink_tokens,
            )
            ca = CrossAttention(
                dim, context_dim=context_dim, heads=heads, dim_head=dim_head, dropout=dropout
            )
            ff = FeedForward(dim, mlp_dim, dropout=dropout)
            self.layers.append(
                nn.ModuleList(
                    [
                        PreNorm(dim, sa, norm=norm, norm_cond_dim=norm_cond_dim),
                        PreNorm(dim, ca, norm=norm, norm_cond_dim=norm_cond_dim),
                        PreNorm(dim, ff, norm=norm, norm_cond_dim=norm_cond_dim),
                    ]
                )
            )

    def forward(
        self,
        x: torch.Tensor,
        *args,
        context=None,
        context_list=None,
        past_kv: Optional[List[Tuple[torch.Tensor, torch.Tensor]]] = None,
        use_cache: bool = True,
        kv_drop_rate: float = 0.0,
    ):
        if context_list is None:
            context_list = [context] * len(self.layers)

        if past_kv is None:
            past_kv = [None] * len(self.layers)

        new_past_kv = []
        for i, (self_attn_prenorm, cross_attn, ff) in enumerate(self.layers):
            # Causal self-attention: PreNorm normalizes x, then fn returns (out, cache)
            normed_x = self_attn_prenorm.norm(x)
            sa_out, layer_cache = self_attn_prenorm.fn(
                normed_x, past_kv=past_kv[i], use_cache=use_cache,
                max_cache_len=self.max_cache_len, kv_drop_rate=kv_drop_rate,
            )
            x = sa_out + x
            new_past_kv.append(layer_cache)

            # Cross-attention (no cache needed)
            if self.per_frame_cross_attn:
                B, T, D = x.shape
                x_flat = x.reshape(B * T, 1, D)
                ca_out = cross_attn(x_flat, *args, context=context_list[i])
                x = ca_out.reshape(B, T, D) + x
            else:
                x = cross_attn(x, *args, context=context_list[i]) + x

            x = ff(x, *args) + x

        return x, new_past_kv


class DropTokenDropout(nn.Module):
    def __init__(self, p: float = 0.1):
        super().__init__()
        if p < 0 or p > 1:
            raise ValueError(
                "dropout probability has to be between 0 and 1, " "but got {}".format(p)
            )
        self.p = p

    def forward(self, x: torch.Tensor):
        # x: (batch_size, seq_len, dim)
        if self.training and self.p > 0:
            zero_mask = torch.full_like(x[0, :, 0], self.p).bernoulli().bool()
            # TODO: permutation idx for each batch using torch.argsort
            if zero_mask.any():
                x = x[:, ~zero_mask, :]
        return x


class ZeroTokenDropout(nn.Module):
    def __init__(self, p: float = 0.1):
        super().__init__()
        if p < 0 or p > 1:
            raise ValueError(
                "dropout probability has to be between 0 and 1, " "but got {}".format(p)
            )
        self.p = p

    def forward(self, x: torch.Tensor):
        # x: (batch_size, seq_len, dim)
        if self.training and self.p > 0:
            zero_mask = torch.full_like(x[:, :, 0], self.p).bernoulli().bool()
            # Zero-out the masked tokens
            x[zero_mask, :] = 0
        return x


class TransformerEncoder(nn.Module):
    def __init__(
        self,
        num_tokens: int,
        token_dim: int,
        dim: int,
        depth: int,
        heads: int,
        mlp_dim: int,
        dim_head: int = 64,
        dropout: float = 0.0,
        emb_dropout: float = 0.0,
        emb_dropout_type: str = "drop",
        emb_dropout_loc: str = "token",
        norm: str = "layer",
        norm_cond_dim: int = -1,
        token_pe_numfreq: int = -1,
    ):
        super().__init__()
        if token_pe_numfreq > 0:
            token_dim_new = token_dim * (2 * token_pe_numfreq + 1)
            self.to_token_embedding = nn.Sequential(
                Rearrange("b n d -> (b n) d", n=num_tokens, d=token_dim),
                FrequencyEmbedder(token_pe_numfreq, token_pe_numfreq - 1),
                Rearrange("(b n) d -> b n d", n=num_tokens, d=token_dim_new),
                nn.Linear(token_dim_new, dim),
            )
        else:
            self.to_token_embedding = nn.Linear(token_dim, dim)
        self.pos_embedding = nn.Parameter(torch.randn(1, num_tokens, dim))
        if emb_dropout_type == "drop":
            self.dropout = DropTokenDropout(emb_dropout)
        elif emb_dropout_type == "zero":
            self.dropout = ZeroTokenDropout(emb_dropout)
        else:
            raise ValueError(f"Unknown emb_dropout_type: {emb_dropout_type}")
        self.emb_dropout_loc = emb_dropout_loc

        self.transformer = Transformer(
            dim, depth, heads, dim_head, mlp_dim, dropout, norm=norm, norm_cond_dim=norm_cond_dim
        )

    def forward(self, inp: torch.Tensor, *args, **kwargs):
        x = inp

        if self.emb_dropout_loc == "input":
            x = self.dropout(x)
        x = self.to_token_embedding(x)

        if self.emb_dropout_loc == "token":
            x = self.dropout(x)
        b, n, _ = x.shape
        x += self.pos_embedding[:, :n]

        if self.emb_dropout_loc == "token_afterpos":
            x = self.dropout(x)
        x = self.transformer(x, *args)
        return x


class TransformerDecoder(nn.Module):
    def __init__(
        self,
        num_tokens: int,
        token_dim: int,
        dim: int,
        depth: int,
        heads: int,
        mlp_dim: int,
        dim_head: int = 64,
        dropout: float = 0.0,
        emb_dropout: float = 0.0,
        emb_dropout_type: str = 'drop',
        norm: str = "layer",
        norm_cond_dim: int = -1,
        context_dim: Optional[int] = None,
        skip_token_embedding: bool = False,
    ):
        super().__init__()
        if not skip_token_embedding:
            self.to_token_embedding = nn.Linear(token_dim, dim)
        else:
            self.to_token_embedding = nn.Identity()
            if token_dim != dim:
                raise ValueError(
                    f"token_dim ({token_dim}) != dim ({dim}) when skip_token_embedding is True"
                )

        self.pos_embedding = nn.Parameter(torch.randn(1, num_tokens, dim))
        if emb_dropout_type == "drop":
            self.dropout = DropTokenDropout(emb_dropout)
        elif emb_dropout_type == "zero":
            self.dropout = ZeroTokenDropout(emb_dropout)
        elif emb_dropout_type == "normal":
            self.dropout = nn.Dropout(emb_dropout)

        self.transformer = TransformerCrossAttn(
            dim,
            depth,
            heads,
            dim_head,
            mlp_dim,
            dropout,
            norm=norm,
            norm_cond_dim=norm_cond_dim,
            context_dim=context_dim,
        )

    def forward(self, inp: torch.Tensor, *args, context=None, context_list=None):
        x = self.to_token_embedding(inp)
        b, n, _ = x.shape

        x = self.dropout(x)
        x += self.pos_embedding[:, :n]

        x = self.transformer(x, *args, context=context, context_list=context_list)
        return x


class CausalTransformerDecoder(nn.Module):
    """Decoder with causal self-attention, KV caching, and configurable PE."""

    def __init__(
        self,
        num_tokens: int,
        token_dim: int,
        dim: int,
        depth: int,
        heads: int,
        mlp_dim: int,
        dim_head: int = 64,
        dropout: float = 0.0,
        emb_dropout: float = 0.0,
        emb_dropout_type: str = 'normal',
        norm: str = "layer",
        norm_cond_dim: int = -1,
        context_dim: Optional[int] = None,
        skip_token_embedding: bool = False,
        max_cache_len: int = 128,
        per_frame_cross_attn: bool = False,
        pe_type: str = 'sinusoidal',
        num_sink_tokens: int = 0,
    ):
        super().__init__()
        self.dim = dim
        self.max_cache_len = max_cache_len
        self.pe_type = pe_type
        self.num_sink_tokens = int(num_sink_tokens)

        if not skip_token_embedding:
            self.to_token_embedding = nn.Linear(token_dim, dim)
        else:
            self.to_token_embedding = nn.Identity()
            if token_dim != dim:
                raise ValueError(
                    f"token_dim ({token_dim}) != dim ({dim}) when skip_token_embedding is True"
                )

        if emb_dropout_type == "zero":
            self.dropout = ZeroTokenDropout(emb_dropout)
        elif emb_dropout_type == "normal":
            self.dropout = nn.Dropout(emb_dropout)
        else:
            self.dropout = DropTokenDropout(emb_dropout)

        self.transformer = CausalTransformerCrossAttn(
            dim,
            depth,
            heads,
            dim_head,
            mlp_dim,
            dropout,
            norm=norm,
            norm_cond_dim=norm_cond_dim,
            context_dim=context_dim,
            max_cache_len=max_cache_len,
            per_frame_cross_attn=per_frame_cross_attn,
            num_sink_tokens=self.num_sink_tokens,
        )

        # PE setup based on pe_type
        if pe_type == 'learned':
            self.learned_pe = nn.Parameter(torch.randn(1, max_cache_len, dim) * 0.02)
        elif pe_type == 'none':
            pass  # no PE at all
        # 'sinusoidal' is computed on-the-fly in forward()

    def forward(
        self,
        inp: torch.Tensor,
        *args,
        context=None,
        context_list=None,
        start_pos: int = 0,
        past_kv: Optional[List[Tuple[torch.Tensor, torch.Tensor]]] = None,
        use_cache: bool = True,
        kv_drop_rate: float = 0.0,
    ):
        x = self.to_token_embedding(inp)
        x = self.dropout(x)

        # Positional embedding based on pe_type
        T = x.shape[1]
        if self.pe_type == 'sinusoidal':
            pos = torch.arange(start_pos, start_pos + T, device=x.device, dtype=torch.long)
            pe = sinusoidal_positional_embedding(pos, self.dim, device=x.device, dtype=x.dtype)
            x = x + pe.unsqueeze(0)
        elif self.pe_type == 'learned':
            # Index into learned PE table (wrap around if pos exceeds max_cache_len)
            pos_indices = torch.arange(start_pos, start_pos + T, device=x.device) % self.max_cache_len
            x = x + self.learned_pe[:, pos_indices.long(), :]
        # pe_type == 'none': no PE added

        x, new_past_kv = self.transformer(
            x, *args, context=context, context_list=context_list,
            past_kv=past_kv, use_cache=use_cache, kv_drop_rate=kv_drop_rate,
        )
        return x, new_past_kv

