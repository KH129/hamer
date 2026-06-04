"""Unit tests for option-3 global-β head."""
import os
import sys
import numpy as np
import tempfile
import torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from omegaconf import OmegaConf
from hamer.models.heads.mano_head import MANOTransformerDecoderHead


def _make_fake_mean_params():
    tmp = tempfile.NamedTemporaryFile(suffix='.npz', delete=False)
    np.savez(tmp.name,
             pose=np.zeros(96, dtype=np.float32),
             shape=np.zeros(10, dtype=np.float32),
             cam=np.zeros(3, dtype=np.float32))
    return tmp.name


def make_cfg(global_beta=False):
    mean_path = _make_fake_mean_params()
    return OmegaConf.create({
        'MODEL': {
            'IMAGE_SIZE': 256,
            'MANO_HEAD': {
                'TYPE': 'transformer_decoder',
                'CAUSAL_ATTENTION': True,
                'JOINT_REP': '6d',
                'TRANSFORMER_INPUT': 'zero',
                'IEF_ITERS': 1,
                'MAX_CACHE_LEN': 128,
                'PER_FRAME_CROSS_ATTN': False,
                'PE_TYPE': 'sinusoidal',
                'NUM_SINK_TOKENS': 0,
                'GLOBAL_BETA_HEAD': global_beta,
                'INIT_DECODER_XAVIER': False,
                'REINIT_SA': False,
                'TRANSFORMER_DECODER': {
                    'depth': 2, 'heads': 4, 'mlp_dim': 256, 'dim_head': 64,
                    'dropout': 0.0, 'emb_dropout': 0.0, 'norm': 'layer',
                    'context_dim': 1280,
                },
            },
        },
        'MANO': {
            'NUM_HAND_JOINTS': 15,
            'MEAN_PARAMS': mean_path,
        },
    })


def test_construction_and_warmstart():
    cfg = make_cfg(global_beta=True)
    head = MANOTransformerDecoderHead(cfg)
    assert hasattr(head, 'decshape_global')
    assert torch.allclose(head.decshape_global.weight, head.decshape.weight)
    assert torch.allclose(head.decshape_global.bias, head.decshape.bias)
    print("✓ test_construction_and_warmstart")


def test_beta_constant_across_T_within_chunk():
    cfg = make_cfg(global_beta=True)
    head = MANOTransformerDecoderHead(cfg).eval()
    B, T = 1, 8
    x = torch.randn(B * T, 1280, 16, 12)
    with torch.no_grad():
        _, _, plist = head(x, num_frames=T, start_pos=0, past_kv=None,
                            use_cache=True, global_beta_state=None)
    betas = plist['betas']
    b0 = betas[0]
    for t in range(1, T):
        assert torch.allclose(betas[t], b0, atol=1e-5), f"β differs at t={t}"
    sum_, count = plist['global_beta_state']
    assert count == T and sum_.shape == (B, 1024)
    print("✓ test_beta_constant_across_T_within_chunk")


def test_running_mean_across_chunks():
    """In TBPTT mode, β-running-mean over chunks must equal mean of all
    chunked token outputs (not equal to a full bidirectional forward,
    which differs in cross-attention context)."""
    cfg = make_cfg(global_beta=True)
    head = MANOTransformerDecoderHead(cfg).eval()
    B, T = 1, 8
    torch.manual_seed(0)
    x_full = torch.randn(B * (T * 2), 1280, 16, 12)
    with torch.no_grad():
        x1, x2 = x_full[: B * T], x_full[B * T:]
        # Run as 2 chunks with running global-β state
        _, _, p1 = head(x1, num_frames=T, start_pos=0, past_kv=None,
                        use_cache=True, global_beta_state=None)
        state1 = (p1['global_beta_state'][0].detach(), p1['global_beta_state'][1])
        _, _, p2 = head(x2, num_frames=T, start_pos=T, past_kv=p1['past_kv'],
                        use_cache=True, global_beta_state=state1)
        # Chunk-2 β computed with running mean
        beta_chunk2 = p2['betas'][0]
        # Manually compute: mean of chunk-1 sum + chunk-2 sum / 2T, then linear
        total_sum = p1['global_beta_state'][0] + p2['global_beta_state'][0] - p1['global_beta_state'][0]
        # Actually p2's state already contains chunk1+chunk2:
        total_sum2, total_count2 = p2['global_beta_state']
        assert total_count2 == 2 * T
        pooled = total_sum2 / float(total_count2)
        beta_expected = head.decshape_global(pooled)[0]
    diff = (beta_chunk2 - beta_expected).abs().max().item()
    assert diff < 1e-5, f"chunked β doesn't match its own state pool: {diff}"
    print(f"✓ test_running_mean_across_chunks (max diff {diff:.2e})")


def test_backward_compat_flag_off():
    cfg = make_cfg(global_beta=False)
    head = MANOTransformerDecoderHead(cfg).eval()
    assert not hasattr(head, 'decshape_global')
    B, T = 1, 4
    x = torch.randn(B * T, 1280, 16, 12)
    with torch.no_grad():
        _, _, plist = head(x, num_frames=T, start_pos=0, past_kv=None,
                            use_cache=True)
    assert 'global_beta_state' not in plist
    betas = plist['betas']
    assert not torch.allclose(betas[0], betas[1], atol=1e-6)
    print("✓ test_backward_compat_flag_off")


def test_backward_through_running_mean():
    cfg = make_cfg(global_beta=True)
    head = MANOTransformerDecoderHead(cfg).train()
    B, T = 1, 4
    x1 = torch.randn(B * T, 1280, 16, 12)
    x2 = torch.randn(B * T, 1280, 16, 12)
    _, _, p1 = head(x1, num_frames=T, start_pos=0, past_kv=None,
                    use_cache=True, global_beta_state=None)
    state = (p1['global_beta_state'][0].detach(), p1['global_beta_state'][1])
    past_kv_d = [(k.detach(), v.detach()) for k, v in p1['past_kv']]
    _, _, p2 = head(x2, num_frames=T, start_pos=T, past_kv=past_kv_d,
                    use_cache=True, global_beta_state=state)
    p2['betas'].pow(2).sum().backward()
    assert head.decshape_global.weight.grad is not None
    assert head.decshape_global.weight.grad.abs().sum() > 0
    print("✓ test_backward_through_running_mean")


if __name__ == '__main__':
    test_construction_and_warmstart()
    test_backward_compat_flag_off()
    test_beta_constant_across_T_within_chunk()
    test_running_mean_across_chunks()
    test_backward_through_running_mean()
    print("\nAll tests passed.")
