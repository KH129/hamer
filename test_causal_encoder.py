"""Tests for Stage 6: Causal encoder (ViTCausal)."""
import sys
import os
sys.path.insert(0, os.path.dirname(__file__))

import torch
import torch.nn as nn
import numpy as np


def test_parity_single_frame():
    """ViT and ViTCausal produce identical output for num_frames=1."""
    from hamer.models.backbones.vit import ViT
    from hamer.models.backbones.vit_causal import ViTCausal

    torch.manual_seed(42)
    vit = ViT(
        img_size=(256, 192), patch_size=16, embed_dim=128, depth=2,
        num_heads=4, ratio=1, use_checkpoint=False, mlp_ratio=4,
        qkv_bias=True, drop_path_rate=0.0,
    ).cuda()
    vit.eval()

    # Create ViTCausal with same architecture
    vit_c = ViTCausal(
        img_size=(256, 192), patch_size=16, embed_dim=128, depth=2,
        num_heads=4, ratio=1, use_checkpoint=False, mlp_ratio=4,
        qkv_bias=True, drop_path_rate=0.0,
    ).cuda()
    vit_c.eval()

    # Copy weights from ViT to ViTCausal
    vit_c.load_state_dict(vit.state_dict())

    x = torch.randn(2, 3, 256, 192, device='cuda')  # B=2, single images

    with torch.no_grad():
        out_vit = vit(x)
        out_causal, kv = vit_c(x, num_frames=1)

    diff = (out_vit - out_causal).abs().max().item()
    print(f"  ViT vs ViTCausal (num_frames=1) max diff: {diff:.2e}")
    assert diff < 1e-5, f"Parity test failed: diff={diff}"
    assert kv is None, "KV cache should be None for num_frames=1"
    print("✓ test_parity_single_frame passed")


def test_causal_masking():
    """Verify that frame t's output doesn't depend on frames > t."""
    from hamer.models.backbones.vit_causal import ViTCausal

    torch.manual_seed(42)
    model = ViTCausal(
        img_size=(256, 192), patch_size=16, embed_dim=128, depth=2,
        num_heads=4, ratio=1, use_checkpoint=False, mlp_ratio=4,
        qkv_bias=True, drop_path_rate=0.0,
    ).cuda()
    model.eval()

    T = 4
    B = 1
    x_full = torch.randn(B * T, 3, 256, 192, device='cuda')

    with torch.no_grad():
        # Full forward with T=4
        out_full, _ = model(x_full, num_frames=T)  # (4, C, H, W)

        # Forward with only first 2 frames
        out_2, _ = model(x_full[:2], num_frames=2)  # (2, C, H, W)

    # Frame 0 and 1 outputs should be identical whether we process 2 or 4 frames
    diff_f0 = (out_full[0] - out_2[0]).abs().max().item()
    diff_f1 = (out_full[1] - out_2[1]).abs().max().item()
    print(f"  Frame 0 diff (2 vs 4 frames): {diff_f0:.2e}")
    print(f"  Frame 1 diff (2 vs 4 frames): {diff_f1:.2e}")
    assert diff_f0 < 1e-5, f"Frame 0 causality violated: diff={diff_f0}"
    assert diff_f1 < 1e-5, f"Frame 1 causality violated: diff={diff_f1}"
    print("✓ test_causal_masking passed")


def test_kv_cache_chunking():
    """Chunked forward with KV cache matches full causal forward."""
    from hamer.models.backbones.vit_causal import ViTCausal

    torch.manual_seed(42)
    model = ViTCausal(
        img_size=(256, 192), patch_size=16, embed_dim=128, depth=2,
        num_heads=4, ratio=1, use_checkpoint=False, mlp_ratio=4,
        qkv_bias=True, drop_path_rate=0.0,
    ).cuda()
    model.eval()

    T = 4
    B = 1
    x_full = torch.randn(B * T, 3, 256, 192, device='cuda')

    with torch.no_grad():
        # Full forward
        out_full, _ = model(x_full, num_frames=T)

        # Chunked: first 2 frames, then next 2 with cache
        out_chunk1, kv1 = model(x_full[:2], num_frames=2)
        out_chunk2, kv2 = model(x_full[2:4], num_frames=2, past_kv=kv1)

    out_chunked = torch.cat([out_chunk1, out_chunk2], dim=0)
    diff = (out_full - out_chunked).abs().max().item()
    print(f"  Full vs chunked max diff: {diff:.2e}")
    assert diff < 1e-4, f"Chunked cache mismatch: diff={diff}"
    print("✓ test_kv_cache_chunking passed")


def test_cache_alignment():
    """Verify cache lengths are always multiples of patches_per_frame."""
    from hamer.models.backbones.vit_causal import ViTCausal

    torch.manual_seed(42)
    model = ViTCausal(
        img_size=(256, 192), patch_size=16, embed_dim=128, depth=2,
        num_heads=4, ratio=1, use_checkpoint=False, mlp_ratio=4,
        qkv_bias=True, drop_path_rate=0.0,
    ).cuda()
    model.eval()

    N = model.patches_per_frame
    x = torch.randn(2, 3, 256, 192, device='cuda')  # 2 frames

    with torch.no_grad():
        _, kv_list = model(x, num_frames=2)

    assert kv_list is not None
    for i, (k, v) in enumerate(kv_list):
        if k is not None:
            assert k.shape[1] % N == 0, f"Layer {i}: cache len {k.shape[1]} not aligned to N={N}"
            assert k.shape[1] == 2 * N, f"Layer {i}: expected {2*N}, got {k.shape[1]}"
    print(f"✓ test_cache_alignment passed (N={N}, cache_len={2*N})")


def test_weight_loading():
    """Pretrained ViT weights load into ViTCausal without errors."""
    from hamer.models.backbones.vit import ViT
    from hamer.models.backbones.vit_causal import ViTCausal

    vit = ViT(
        img_size=(256, 192), patch_size=16, embed_dim=128, depth=2,
        num_heads=4, ratio=1, use_checkpoint=False, mlp_ratio=4,
        qkv_bias=True, drop_path_rate=0.0,
    )
    vit_c = ViTCausal(
        img_size=(256, 192), patch_size=16, embed_dim=128, depth=2,
        num_heads=4, ratio=1, use_checkpoint=False, mlp_ratio=4,
        qkv_bias=True, drop_path_rate=0.0,
    )

    # Should load without missing/unexpected keys
    result = vit_c.load_state_dict(vit.state_dict(), strict=True)
    assert len(result.missing_keys) == 0, f"Missing keys: {result.missing_keys}"
    assert len(result.unexpected_keys) == 0, f"Unexpected keys: {result.unexpected_keys}"
    print("✓ test_weight_loading passed")


def test_block_causal_mask():
    """Test the block-causal mask construction."""
    from hamer.models.backbones.vit_causal import _build_block_causal_mask

    N = 3  # patches per frame
    T = 2  # frames
    mask = _build_block_causal_mask(T * N, T * N, N, torch.device('cpu'))

    # Frame 0 (positions 0,1,2) should attend to frame 0 only
    assert mask[0, 0] == True   # f0 → f0
    assert mask[0, 3] == False  # f0 → f1 (blocked)
    assert mask[2, 2] == True   # f0 → f0
    assert mask[2, 3] == False  # f0 → f1 (blocked)

    # Frame 1 (positions 3,4,5) should attend to both frames
    assert mask[3, 0] == True   # f1 → f0
    assert mask[3, 3] == True   # f1 → f1
    assert mask[5, 5] == True   # f1 → f1

    # With cache: 1 cached frame, 1 new frame
    mask_cached = _build_block_causal_mask(N, 2 * N, N, torch.device('cpu'))
    # New frame (q positions) should attend to all (cached frame 0 + new frame 1)
    assert mask_cached.shape == (N, 2 * N)
    assert mask_cached[0, 0] == True  # new → cached
    assert mask_cached[0, 3] == True  # new → new

    print("✓ test_block_causal_mask passed")


def test_temporal_changes_output():
    """Verify temporal attention actually changes later frames' output."""
    from hamer.models.backbones.vit_causal import ViTCausal

    torch.manual_seed(42)
    model = ViTCausal(
        img_size=(256, 192), patch_size=16, embed_dim=128, depth=2,
        num_heads=4, ratio=1, use_checkpoint=False, mlp_ratio=4,
        qkv_bias=True, drop_path_rate=0.0,
    ).cuda()
    model.eval()

    x = torch.randn(4, 3, 256, 192, device='cuda')

    with torch.no_grad():
        # Process independently (num_frames=1, B=4)
        out_indep = model(x, num_frames=1)[0]
        # Process temporally (num_frames=4, B=1)
        out_temporal = model(x, num_frames=4)[0]

    # Frame 0 should be the same (no past frames to attend to)
    diff_f0 = (out_indep[0] - out_temporal[0]).abs().max().item()
    # Later frames should differ (they can attend to earlier frames)
    diff_f3 = (out_indep[3] - out_temporal[3]).abs().max().item()

    print(f"  Frame 0 diff (indep vs temporal): {diff_f0:.2e}")
    print(f"  Frame 3 diff (indep vs temporal): {diff_f3:.2e}")
    assert diff_f0 < 1e-5, f"Frame 0 should be identical: diff={diff_f0}"
    assert diff_f3 > 1e-3, f"Frame 3 should differ with temporal attention: diff={diff_f3}"
    print("✓ test_temporal_changes_output passed")


if __name__ == '__main__':
    os.chdir(os.path.dirname(__file__))
    test_block_causal_mask()
    test_weight_loading()
    test_parity_single_frame()
    test_causal_masking()
    test_kv_cache_chunking()
    test_cache_alignment()
    test_temporal_changes_output()
    print("\n✅ All causal encoder tests passed!")
