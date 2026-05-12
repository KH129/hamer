"""Tests for Stage 5: TBPTT (Truncated Backpropagation Through Time)."""
import sys
import os
sys.path.insert(0, os.path.dirname(__file__))

import torch
import torch.nn as nn
import numpy as np

def make_cfg():
    """Create a minimal YACS config for testing."""
    from yacs.config import CfgNode as CN
    cfg = CN()
    cfg.MODEL = CN()
    cfg.MODEL.IMAGE_SIZE = 256
    cfg.MODEL.BACKBONE = CN()
    cfg.MODEL.BACKBONE.TYPE = 'vit'
    cfg.MODEL.BACKBONE.PRETRAINED_WEIGHTS = None
    cfg.MODEL.MANO_HEAD = CN()
    cfg.MODEL.MANO_HEAD.TYPE = 'transformer_decoder'
    cfg.MODEL.MANO_HEAD.IN_CHANNELS = 1280
    cfg.MODEL.MANO_HEAD.TRANSFORMER_INPUT = 'zero'
    cfg.MODEL.MANO_HEAD.TRANSFORMER_DECODER = CN()
    cfg.MODEL.MANO_HEAD.TRANSFORMER_DECODER.depth = 4
    cfg.MODEL.MANO_HEAD.TRANSFORMER_DECODER.heads = 8
    cfg.MODEL.MANO_HEAD.TRANSFORMER_DECODER.mlp_dim = 512
    cfg.MODEL.MANO_HEAD.TRANSFORMER_DECODER.dim_head = 32
    cfg.MODEL.MANO_HEAD.TRANSFORMER_DECODER.dropout = 0.0
    cfg.MODEL.MANO_HEAD.TRANSFORMER_DECODER.emb_dropout = 0.0
    cfg.MODEL.MANO_HEAD.TRANSFORMER_DECODER.norm = 'layer'
    cfg.MODEL.MANO_HEAD.TRANSFORMER_DECODER.context_dim = 1280
    cfg.MODEL.MANO_HEAD.IEF_ITERS = 1
    cfg.MODEL.MANO_HEAD.JOINT_REP = '6d'
    cfg.MODEL.MANO_HEAD.CAUSAL_ATTENTION = True
    cfg.MODEL.MANO_HEAD.PER_FRAME_CROSS_ATTN = True
    cfg.MODEL.MANO_HEAD.MAX_CACHE_LEN = 128
    cfg.MANO = CN()
    cfg.MANO.NUM_HAND_JOINTS = 15
    cfg.MANO.MEAN_PARAMS = '_DATA/data/mano_mean_params.npz'
    cfg.MANO.MODEL_PATH = '_DATA/data/mano'
    cfg.MANO.DATA_DIR = '_DATA/data/'
    cfg.EXTRA = CN()
    cfg.EXTRA.FOCAL_LENGTH = 5000.0
    cfg.EXTRA.NUM_LOG_IMAGES = 4
    cfg.LOSS_WEIGHTS = CN()
    cfg.LOSS_WEIGHTS.ADVERSARIAL = 0.0
    cfg.LOSS_WEIGHTS.KEYPOINTS_3D = 5.0
    cfg.LOSS_WEIGHTS.KEYPOINTS_2D = 5.0
    cfg.LOSS_WEIGHTS.GLOBAL_ORIENT = 1.0
    cfg.LOSS_WEIGHTS.HAND_POSE = 1.0
    cfg.LOSS_WEIGHTS.BETAS = 0.001
    cfg.TRAIN = CN()
    cfg.TRAIN.LR = 1e-4
    cfg.TRAIN.WEIGHT_DECAY = 0.0
    cfg.TRAIN.GRAD_CLIP_VAL = 0
    cfg.TRAIN.TBPTT = True
    cfg.TRAIN.CHUNK_SIZE = 4
    cfg.GENERAL = CN()
    cfg.GENERAL.LOG_STEPS = 100
    return cfg


def make_fake_batch(B=1, T=8, device='cuda'):
    """Create a fake video batch with shape (B, T, ...)."""
    batch = {
        'img': torch.randn(B, T, 3, 256, 256, device=device),
        'keypoints_2d': torch.randn(B, T, 21, 3, device=device),
        'keypoints_3d': torch.randn(B, T, 21, 4, device=device),
        'mano_params': {
            'global_orient': torch.randn(B, T, 3, device=device),
            'hand_pose': torch.randn(B, T, 45, device=device),
            'betas': torch.randn(B, T, 10, device=device),
        },
        'has_mano_params': {
            'global_orient': torch.ones(B, T, device=device),
            'hand_pose': torch.ones(B, T, device=device),
            'betas': torch.ones(B, T, device=device),
        },
        'mano_params_is_axis_angle': {
            'global_orient': torch.ones(B, T, device=device),
            'hand_pose': torch.ones(B, T, device=device),
            'betas': torch.zeros(B, T, device=device),
        },
    }
    return batch


def test_detach_past_kv():
    """Test _detach_past_kv properly detaches all cache tensors."""
    from hamer.models.hamer import _detach_past_kv

    assert _detach_past_kv(None) is None

    # Create cache with grad tracking
    kv = [(torch.randn(1, 4, 3, requires_grad=True), torch.randn(1, 4, 3, requires_grad=True))
          for _ in range(4)]
    detached = _detach_past_kv(kv)
    assert len(detached) == 4
    for k, v in detached:
        assert not k.requires_grad
        assert not v.requires_grad
    print("✓ test_detach_past_kv passed")


def test_slice_batch_chunk():
    """Test _slice_batch_chunk correctly slices and flattens."""
    from hamer.models.hamer import HAMER
    cfg = make_cfg()
    # We can't easily instantiate HAMER without MANO files, so test the static logic
    # by calling the method on a dummy object
    class FakeHamer:
        _flatten_video_batch = HAMER._flatten_video_batch
        _slice_batch_chunk = HAMER._slice_batch_chunk

    h = FakeHamer()
    batch = make_fake_batch(B=2, T=8, device='cpu')

    # Slice chunk [4:8]
    chunk = h._slice_batch_chunk(batch, start_pos=4, chunk_size=4)

    # keypoints_2d: (2, 8, 21, 3) → slice (2, 4, 21, 3) → flatten (8, 21, 3)
    assert chunk['keypoints_2d'].shape == (8, 21, 3), f"Got {chunk['keypoints_2d'].shape}"
    assert chunk['keypoints_3d'].shape == (8, 21, 4)
    assert chunk['mano_params']['hand_pose'].shape == (8, 45)
    assert chunk['has_mano_params']['hand_pose'].shape == (8,)

    # Verify values match original
    expected = batch['keypoints_2d'][:, 4:8].reshape(8, 21, 3)
    assert torch.allclose(chunk['keypoints_2d'], expected)
    print("✓ test_slice_batch_chunk passed")


def test_tbptt_forward_runs():
    """Test that _tbptt_forward runs without error and produces correct outputs."""
    from hamer.models.hamer import HAMER
    cfg = make_cfg()
    cfg.TRAIN.CHUNK_SIZE = 4  # 2 chunks for T=8

    model = HAMER(cfg, init_renderer=False).cuda()
    model.automatic_optimization = False  # manual optimization

    batch = make_fake_batch(B=1, T=8, device='cuda')

    # Mock manual_backward for testing (just call backward)
    model.manual_backward = lambda loss: loss.backward()

    result = model._tbptt_forward(batch, batch_idx=0)
    assert 'total_loss_detached' in result
    assert 'output_last' in result
    assert 'num_chunks' in result
    assert result['num_chunks'] == 2
    assert result['total_loss_detached'].item() > 0
    assert 'losses' in result['output_last']

    # Verify output shapes from last chunk (chunk_size=4)
    out = result['output_last']
    assert out['pred_keypoints_2d'].shape == (4, 21, 2), f"Got {out['pred_keypoints_2d'].shape}"
    assert out['pred_keypoints_3d'].shape == (4, 21, 3)

    print(f"✓ test_tbptt_forward_runs passed (loss={result['total_loss_detached'].item():.4f})")


def test_tbptt_gradients_exist():
    """Test that TBPTT produces gradients for model parameters."""
    from hamer.models.hamer import HAMER
    cfg = make_cfg()
    cfg.TRAIN.CHUNK_SIZE = 4

    model = HAMER(cfg, init_renderer=False).cuda()
    model.automatic_optimization = False
    model.manual_backward = lambda loss: loss.backward()

    batch = make_fake_batch(B=1, T=8, device='cuda')

    # Zero grads
    for p in model.parameters():
        if p.grad is not None:
            p.grad.zero_()

    result = model._tbptt_forward(batch, batch_idx=0)

    # Check that backbone and head have gradients
    has_grad = False
    for name, p in model.named_parameters():
        if p.grad is not None and p.grad.abs().sum() > 0:
            has_grad = True
            break
    assert has_grad, "No gradients found after TBPTT forward!"
    print("✓ test_tbptt_gradients_exist passed")


def test_single_chunk_matches_full():
    """When chunk_size >= T, TBPTT should produce same loss as full forward."""
    from hamer.models.hamer import HAMER
    cfg = make_cfg()
    T = 8

    torch.manual_seed(42)
    batch = make_fake_batch(B=1, T=T, device='cuda')

    # Full forward (non-TBPTT, causal mode)
    cfg_full = cfg.clone()
    cfg_full.TRAIN.TBPTT = False
    model = HAMER(cfg_full, init_renderer=False).cuda()
    model.automatic_optimization = False
    model.eval()

    with torch.no_grad():
        # Use forward_step with 5D img
        output_full = model.forward_step(batch, train=False)
        flat_batch = model._flatten_video_batch(batch)
        flat_batch['img'] = batch['img']
        loss_full = model.compute_loss(
            model._flatten_video_batch(batch),
            output_full, train=False
        )

    # Single-chunk TBPTT (chunk_size=T, so 1 chunk)
    cfg_tbptt = cfg.clone()
    cfg_tbptt.TRAIN.TBPTT = True
    cfg_tbptt.TRAIN.CHUNK_SIZE = T  # single chunk = full window
    # Reuse same model weights
    model2 = model  # same weights
    model2.manual_backward = lambda loss: None  # don't actually backward

    with torch.no_grad():
        result = model2._tbptt_forward(batch, batch_idx=0)
    loss_tbptt = result['total_loss_detached']

    diff = (loss_full - loss_tbptt).abs().item()
    print(f"  Full loss: {loss_full.item():.6f}, TBPTT single-chunk loss: {loss_tbptt.item():.6f}, diff: {diff:.2e}")
    assert diff < 1e-3, f"Loss mismatch: {diff}"
    print("✓ test_single_chunk_matches_full passed")


def test_forward_step_chunk():
    """Test forward_step_chunk independently."""
    from hamer.models.hamer import HAMER
    cfg = make_cfg()
    model = HAMER(cfg, init_renderer=False).cuda()
    model.eval()

    batch = make_fake_batch(B=1, T=8, device='cuda')

    with torch.no_grad():
        # First chunk
        out1, kv1 = model.forward_step_chunk(batch, start_pos=0, chunk_size=4, past_kv=None)
        assert out1['pred_keypoints_2d'].shape == (4, 21, 2)
        assert kv1 is not None

        # Second chunk using cache
        out2, kv2 = model.forward_step_chunk(batch, start_pos=4, chunk_size=4, past_kv=kv1)
        assert out2['pred_keypoints_2d'].shape == (4, 21, 2)

    print("✓ test_forward_step_chunk passed")


if __name__ == '__main__':
    os.chdir(os.path.dirname(__file__))
    test_detach_past_kv()
    test_slice_batch_chunk()
    test_forward_step_chunk()
    test_tbptt_forward_runs()
    test_tbptt_gradients_exist()
    test_single_chunk_matches_full()
    print("\n✅ All TBPTT tests passed!")
