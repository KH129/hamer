"""Unit tests for the pose-smoothness regularizer.

Tests the standalone helper _pose_smoothness_loss + the wider TBPTT bookkeeping
property (two half-chunks with a bridge == one full chunk, no bridge).

Run: `python test_pose_smooth.py`  (no pytest needed)
"""
import os
import sys
import math

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from hamer.models.hamer import _pose_smoothness_loss


torch.manual_seed(0)


def assert_close(a, b, tol=1e-6, msg=""):
    a = a.detach() if torch.is_tensor(a) else torch.tensor(float(a))
    b = b.detach() if torch.is_tensor(b) else torch.tensor(float(b))
    diff = (a - b).abs().max().item()
    assert diff <= tol, f"{msg}  |a-b|={diff} > {tol}  (a={a.item():.8f}, b={b.item():.8f})"


def _rand_rotmats(B, T, J=15, requires_grad=False):
    """Random matrices in (B, T, J, 3, 3). NOT proper rotmats — fine, the loss is
    pure Frobenius math and doesn't require orthonormality."""
    x = torch.randn(B, T, J, 3, 3, requires_grad=requires_grad)
    return x


# -------------------------------------------------------------- 1
def test_zero_when_constant():
    # Identical frames -> zero loss.
    R0 = torch.randn(2, 1, 15, 3, 3)
    R = R0.expand(-1, 8, -1, -1, -1).contiguous()
    loss, rms = _pose_smoothness_loss(R)
    assert_close(loss, 0.0, msg="constant-sequence loss should be 0")
    assert_close(rms, 0.0, msg="constant-sequence rms should be 0")
    print("test_zero_when_constant ✓")


# -------------------------------------------------------------- 2
def test_single_frame_no_bridge_returns_zero():
    R = _rand_rotmats(B=2, T=1)
    loss, rms = _pose_smoothness_loss(R)
    assert_close(loss, 0.0, msg="single frame without bridge should give 0 loss")
    assert_close(rms, 0.0, msg="single frame without bridge should give 0 rms")
    print("test_single_frame_no_bridge_returns_zero ✓")


# -------------------------------------------------------------- 3
def test_loss_value_matches_explicit_formula():
    R = _rand_rotmats(B=3, T=5)
    loss, _ = _pose_smoothness_loss(R)
    expected = (R[:, 1:] - R[:, :-1]).pow(2).mean()
    assert_close(loss, expected, msg="loss should equal mean((R[t]-R[t-1])^2)")
    print("test_loss_value_matches_explicit_formula ✓")


# -------------------------------------------------------------- 4
def test_bridge_equivalence_two_half_chunks_vs_one_full():
    """The whole point of the bridge: a sequence of length T processed as
    (T/2, T/2) with the bridge state should give the same TOTAL loss-sum as
    processing it in one chunk of length T.

    Total = sum over all consecutive-frame pair losses (squared-Frobenius
    means, weighted by their pair count).
    """
    B, T, J = 2, 6, 15
    R_full = _rand_rotmats(B, T, J)
    # Full chunk (no bridge)
    loss_full, _ = _pose_smoothness_loss(R_full)
    pairs_full = T - 1
    # Split: chunk1 = R[:, :3]  no bridge -> 2 pairs
    #        chunk2 = R[:, 3:]  bridge = R[:, 2:3] detached -> 3 pairs (incl bridge)
    R_c1 = R_full[:, :3]
    R_c2 = R_full[:, 3:]
    loss_c1, _ = _pose_smoothness_loss(R_c1)
    loss_c2, _ = _pose_smoothness_loss(R_c2, prev_last_hand_pose=R_c1[:, -1:].detach())
    pairs_c1 = 2
    pairs_c2 = 3  # 2 internal + 1 across the bridge
    # mean-based losses; total squared-sum reconstruction:
    total_full = loss_full * pairs_full
    total_split = loss_c1 * pairs_c1 + loss_c2 * pairs_c2
    assert_close(total_full, total_split, tol=1e-5,
                 msg="two half-chunks (with bridge) should match one full chunk in total sq-Frobenius mass")
    print("test_bridge_equivalence_two_half_chunks_vs_one_full ✓")


# -------------------------------------------------------------- 5
def test_bridge_state_is_detached():
    """Gradient must NOT flow from chunk 2's bridge term into chunk 1's tensors.
    We construct chunk1 with grad-enabled, chunk2 with grad-enabled, and verify
    that backward through chunk2 (using a *detached* bridge from chunk1) leaves
    chunk1's grad untouched."""
    B, J = 1, 15
    R_c1 = _rand_rotmats(B, T=3, J=J, requires_grad=True)
    R_c2 = _rand_rotmats(B, T=3, J=J, requires_grad=True)
    bridge = R_c1[:, -1:].detach()  # mimics what _tbptt_forward does
    loss_c2, _ = _pose_smoothness_loss(R_c2, prev_last_hand_pose=bridge)
    loss_c2.backward()
    assert R_c1.grad is None, "Detached bridge must not propagate grad to previous chunk"
    assert R_c2.grad is not None, "Current chunk should receive grad"
    print("test_bridge_state_is_detached ✓")


# -------------------------------------------------------------- 6
def test_gradient_flows_to_current_chunk():
    R = _rand_rotmats(B=2, T=4, requires_grad=True)
    loss, _ = _pose_smoothness_loss(R)
    loss.backward()
    assert R.grad is not None
    assert R.grad.abs().sum() > 0, "Expected non-zero gradient on current chunk"
    # Middle frames should appear in two consecutive-frame diffs -> nonzero grad
    assert R.grad[:, 1].abs().sum() > 0
    print("test_gradient_flows_to_current_chunk ✓")


# -------------------------------------------------------------- 7
def test_rms_matches_plot_definition():
    """The diagnostic `rms` should equal the formula used by
    plot_perframe_flicker.hand_pose_dR(...).mean(), so that watching the
    training log is directly comparable to our eval plot.

    plot defn: per-frame sqrt( sum_{j,a,b}(dR^2) / J ),  then mean over t.
    Our defn:  per-frame sqrt( mean_{j,a,b}(dR^2) ),     then mean over t.
    Both reduce to the same value because mean = sum/(J*3*3) and the plot's
    sqrt(sum/J) = sqrt(mean * 9). Off by a factor of 3. Check that factor.
    """
    R = _rand_rotmats(B=2, T=4)
    _, rms = _pose_smoothness_loss(R)
    dR = R[:, 1:] - R[:, :-1]                  # (B, T-1, J, 3, 3)
    # Plot's "rms-per-joint" definition: sqrt(sum_{j,a,b}/J) -> per-frame scalar
    plot_per_frame = (dR.pow(2).sum(dim=(2, 3, 4)) / dR.shape[2]).sqrt()   # (B, T-1)
    plot_value = plot_per_frame.mean()
    # Our rms is mean over (j,3,3) -> sqrt -> mean over B,T
    # plot_value = sqrt(9) * our_rms = 3 * our_rms
    assert_close(plot_value, 3.0 * rms, tol=1e-5,
                 msg="rms diagnostic should differ from plot's definition by exactly factor 3")
    print("test_rms_matches_plot_definition ✓")


# -------------------------------------------------------------- 8
def test_does_not_penalize_global_orient():
    """The caller (in _tbptt_forward) is responsible for passing hand_pose only
    (J=15) and excluding global_orient. The helper itself doesn't enforce this,
    but this test documents that contract by showing that with J=15 input, the
    loss can never include global_orient flicker even if the FULL theta_rotmat
    is shape (B,T,16,3,3) — caller must slice [:, :, 1:].
    """
    full = _rand_rotmats(B=1, T=4, J=16)
    # Mimic correct caller behavior: slice off global_orient at index 0
    hp_only = full[:, :, 1:]                  # (1, 4, 15, 3, 3)
    loss_hp, _ = _pose_smoothness_loss(hp_only)
    # Manually compare against full-tensor loss (which would WRONGLY include go)
    loss_full, _ = _pose_smoothness_loss(full)
    assert loss_hp.item() != loss_full.item(), \
        "hp-only and full-theta losses should differ; caller must slice off global_orient"
    print("test_does_not_penalize_global_orient ✓")


# -------------------------------------------------------------- 9
def test_weight_zero_passthrough_safe():
    """When pose_smooth_weight=0, _tbptt_forward skips this block entirely, so
    the helper itself is never called. But if it were called and multiplied by
    0, the resulting term should be zero (safety of the math)."""
    R = _rand_rotmats(B=2, T=3)
    loss, _ = _pose_smoothness_loss(R)
    contrib = 0.0 * loss
    assert_close(contrib, 0.0)
    print("test_weight_zero_passthrough_safe ✓")


# -------------------------------------------------------------- 10
def test_three_chunk_bridge_chain():
    """Generalization of test_bridge_equivalence to 3 chunks of length 2."""
    B, T, J = 2, 6, 15
    R_full = _rand_rotmats(B, T, J)
    loss_full, _ = _pose_smoothness_loss(R_full)
    # Split into [0:2], [2:4], [4:6] with bridging
    chunks = [R_full[:, 0:2], R_full[:, 2:4], R_full[:, 4:6]]
    bridge = None
    total_split = 0.0
    pairs_split = 0
    for c in chunks:
        l, _ = _pose_smoothness_loss(c, prev_last_hand_pose=bridge)
        seq_len = c.shape[1] + (1 if bridge is not None else 0)
        pair_count = max(seq_len - 1, 0)
        total_split = total_split + l * pair_count
        pairs_split += pair_count
        bridge = c[:, -1:].detach()
    total_full = loss_full * (T - 1)
    assert pairs_split == T - 1
    assert_close(total_full, total_split, tol=1e-5,
                 msg="three-chunk bridge chain total should equal full-chunk total")
    print("test_three_chunk_bridge_chain ✓")


if __name__ == '__main__':
    test_zero_when_constant()
    test_single_frame_no_bridge_returns_zero()
    test_loss_value_matches_explicit_formula()
    test_bridge_equivalence_two_half_chunks_vs_one_full()
    test_bridge_state_is_detached()
    test_gradient_flows_to_current_chunk()
    test_rms_matches_plot_definition()
    test_does_not_penalize_global_orient()
    test_weight_zero_passthrough_safe()
    test_three_chunk_bridge_chain()
    print("\nAll 10 tests passed ✓")
