"""Unit tests for attention-sink (StreamingLLM-style) in CausalSelfAttentionWithCache.

Run with:
    python test_attention_sink.py
"""
import sys
import torch

sys.path.insert(0, '.')
from hamer.models.components.pose_transformer import (
    CausalSelfAttentionWithCache,
    CausalTransformerDecoder,
)


def test_no_sink_unchanged():
    """num_sink_tokens=0 → behavior identical to the original implementation."""
    torch.manual_seed(0)
    attn = CausalSelfAttentionWithCache(64, heads=4, dim_head=16, num_sink_tokens=0)
    x = torch.randn(2, 4, 64)
    out, cache = attn(x, past_kv=None, use_cache=True, max_cache_len=10)
    assert out.shape == (2, 4, 64)
    assert cache[0].shape == (2, 4, 4, 16)


def test_sink_cache_excludes_sink():
    """Cache returned to caller must NOT include sink (sinks are re-prepended)."""
    torch.manual_seed(0)
    attn = CausalSelfAttentionWithCache(64, heads=4, dim_head=16, num_sink_tokens=3)
    x = torch.randn(2, 4, 64)
    _, cache = attn(x, past_kv=None, use_cache=True, max_cache_len=10)
    assert cache[0].shape == (2, 4, 4, 16), \
        f"cache must exclude sink, got {cache[0].shape}"


def test_sink_truncation_only_on_nonsink():
    """max_cache_len budgets non-sink past + current; sinks always retained."""
    torch.manual_seed(0)
    attn = CausalSelfAttentionWithCache(64, heads=4, dim_head=16, num_sink_tokens=3)
    x = torch.randn(2, 4, 64)
    past_k = torch.randn(2, 4, 20, 16)
    past_v = torch.randn(2, 4, 20, 16)
    _, cache = attn(x, past_kv=(past_k, past_v), use_cache=True, max_cache_len=10)
    assert cache[0].shape == (2, 4, 10, 16)


def test_sink_grads_flow():
    """Backward through attention populates sink_k.grad and sink_v.grad."""
    torch.manual_seed(0)
    attn = CausalSelfAttentionWithCache(64, heads=4, dim_head=16, num_sink_tokens=3)
    attn.train()
    x = torch.randn(2, 4, 64)
    out, _ = attn(x, past_kv=None, use_cache=True)
    out.sum().backward()
    assert attn.sink_k.grad is not None and attn.sink_k.grad.abs().sum() > 0
    assert attn.sink_v.grad is not None and attn.sink_v.grad.abs().sum() > 0


def test_streaming_two_calls():
    """Two sequential calls with cache should accumulate non-sink entries correctly."""
    torch.manual_seed(0)
    attn = CausalSelfAttentionWithCache(64, heads=4, dim_head=16, num_sink_tokens=3)
    attn.eval()
    x1 = torch.randn(2, 4, 64)
    x2 = torch.randn(2, 4, 64)
    _, c1 = attn(x1, past_kv=None, use_cache=True, max_cache_len=100)
    _, c2 = attn(x2, past_kv=c1, use_cache=True, max_cache_len=100)
    assert c2[0].shape == (2, 4, 8, 16)


def test_decoder_level_e2e():
    """End-to-end CausalTransformerDecoder with sinks: forward, stream, backward."""
    torch.manual_seed(0)
    dec = CausalTransformerDecoder(
        num_tokens=1, token_dim=1, dim=64, depth=2, heads=4, mlp_dim=128,
        dim_head=16, max_cache_len=8, num_sink_tokens=3,
    )
    B, T = 2, 4
    tok = torch.zeros(B, T, 1)
    ctx = torch.randn(B, T * 49, 64)
    out, past_kv = dec(tok, context=ctx, start_pos=0, past_kv=None, use_cache=True)
    assert out.shape == (B, T, 64)
    for lkv in past_kv:
        assert lkv[0].shape == (B, 4, T, 16)

    out2, past_kv2 = dec(tok, context=ctx, start_pos=T, past_kv=past_kv, use_cache=True)
    for lkv in past_kv2:
        assert lkv[0].shape == (B, 4, 2 * T, 16)
    out2.sum().backward()
    sink_grads = sum(1 for n, p in dec.named_parameters()
                     if 'sink_' in n and p.grad is not None and p.grad.abs().sum() > 0)
    assert sink_grads == 4  # 2 layers × {sink_k, sink_v}


def test_ckpt_backward_compat():
    """Existing checkpoints (no sink params) load cleanly:
       - strict=True into NUM_SINK_TOKENS=0 model.
       - strict=False into NUM_SINK_TOKENS>0 model; only sink keys missing."""
    kwargs = dict(num_tokens=1, token_dim=1, dim=64, depth=2, heads=4,
                  mlp_dim=128, dim_head=16, max_cache_len=8)
    dec_no_sink = CausalTransformerDecoder(**kwargs, num_sink_tokens=0)
    old_sd = dec_no_sink.state_dict()
    assert all('sink_' not in k for k in old_sd)

    dec_a = CausalTransformerDecoder(**kwargs, num_sink_tokens=0)
    dec_a.load_state_dict(old_sd, strict=True)

    dec_b = CausalTransformerDecoder(**kwargs, num_sink_tokens=4)
    missing, unexpected = dec_b.load_state_dict(old_sd, strict=False)
    assert len(unexpected) == 0
    assert all('sink_' in m for m in missing)
    assert len(missing) == 4  # sink_k + sink_v per layer × 2 layers


def main():
    tests = [
        test_no_sink_unchanged,
        test_sink_cache_excludes_sink,
        test_sink_truncation_only_on_nonsink,
        test_sink_grads_flow,
        test_streaming_two_calls,
        test_decoder_level_e2e,
        test_ckpt_backward_compat,
    ]
    for t in tests:
        t()
        print(f'PASS  {t.__name__}')
    print(f'\nAll {len(tests)} attention-sink tests passed.')


if __name__ == '__main__':
    main()
