# Video HaMeR Experiment Log

**Goal**: Close the gap between temporal Video HaMeR and original HaMeR baseline (0.846 KP AUC / 0.841 Mesh AUC) on HO3D-SEQ-VAL (CodaLab).

**Key Finding**: Freezing all pretrained weights and only training temporal attention layers (`CausalSelfAttentionWithCache`) with temporal consistency loss eliminates catastrophic forgetting, matches/surpasses the HaMeR baseline, and continues improving with more training.

---

## CodaLab Leaderboard (HO3D-SEQ-VAL)

| Checkpoint | KP AUC | Mesh AUC | Notes |
|---|---|---|---|
| **frozen+TC step 30K** | **0.8460** | **0.8417** | **🏆 BEST! Matches KP, surpasses Mesh** |
| frozen+TC step 22K | 0.8449 | 0.8410 | |
| **Original HaMeR** | **0.846** | **0.841** | Baseline target |
| frozen+TC step 10K | 0.8445 | 0.8401 | |
| frozen+TC step 25K | 0.8444 | 0.8403 | |
| frozen+TC step 20K | 0.8437 | 0.8403 | |
| frozen+TC step 15K | 0.8436 | 0.8395 | |
| frozen+TC step 8K | 0.8434 | 0.8397 | |
| frozen+TC step 5K | 0.8432 | 0.8390 | |
| TC HO3D step 8K (unfrozen) | 0.843 | 0.839 | Previous best (overfits after) |
| deconly_ho3d step 1K | 0.842 | 0.836 | |
| frozen step 5K | 0.841 | 0.837 | Plateaus here |
| frozen step 10K | 0.841 | 0.837 | Confirmed plateau |
| TC HO3D step 6K | 0.841 | 0.836 | With temporal consistency loss |
| deconly_ho3d step 2K | 0.841 | 0.836 | |
| no_temporal step 1K | 0.840 | 0.835 | Ablation: temporal OFF |
| frozen step 3K | 0.839 | 0.835 | |
| TC 3ds step 4K | 0.838 | 0.836 | |
| frozen step 2K | 0.837 | 0.833 | |
| deconly_3ds step 4K | 0.836 | 0.836 | |
| frozen step 1.5K | 0.835 | 0.831 | |
| tc_3ds_v4 step 16K | 0.835 | 0.833 | |
| deconly_3ds step 2K | 0.834 | 0.831 | |
| frozen step 30K (old) | 0.832 | 0.830 | Old encoder+decoder temporal |
| frozen step 1K | 0.830 | 0.826 | |
| deconly_3ds step 10K | 0.829 | 0.827 | Overfitting |
| frozen step 44K (old) | 0.830 | 0.829 | Old encoder+decoder temporal |
| frozen step 500 | 0.821 | 0.818 | |
| 3ds_v2 step 28K | 0.821 | 0.818 | Severe overfitting |
| noantiovf step 12K | 0.823 | 0.822 | |
| lr1e6 step 8K | 0.820 | 0.819 | |

---

## Experiment Timeline

### Phase 1: Encoder+Decoder Temporal (old approach)
- Encoder causal attention learns uniform/useless patterns (self-ratio = 1/T ≈ 0.21 across all 32 layers)
- Best result: frozen step 30K at 0.832/0.830 — far below HaMeR

### Phase 2: Decoder-Only Temporal
- **Key insight**: disable encoder causal attention, keep only decoder temporal
- `CAUSAL_ENCODER=false` flag added to decouple encoder/decoder
- deconly_ho3d step 1K: 0.842/0.836 — closes 70% of gap
- Ablation confirmed temporal attention reduces jitter by ~14%
- All variants overfit quickly (1K-4K steps)

### Phase 3: Temporal Consistency (TC) Loss
- Penalizes frame-to-frame velocity: `velocity.pow(2).sum(dim=-1).mean()` (L2 squared)
- Must use L2 squared — `sqrt()` causes NaN at zero
- TC HO3D step 6K: 0.841/0.836 — marginal improvement
- Cross-chunk continuity via `prev_last_kp3d`

### Phase 4: Freeze Pretrained (current — most promising)
- **Freeze everything except `CausalSelfAttentionWithCache` layers**
- Eliminates catastrophic forgetting completely
- Steady improvement curve (no degradation even at 10 epochs!):

```
Step  | KP AUC | Mesh AUC | Epochs
  500 | 0.821  | 0.818    | 0.5
 1000 | 0.830  | 0.826    | 1
 1500 | 0.835  | 0.831    | 1.5
 2000 | 0.837  | 0.833    | 2
 3000 | 0.839  | 0.835    | 3
 5000 | 0.841  | 0.837    | 5
10000 | 0.841  | 0.837    | 10   ← Plateau without TC loss
```

- Resume job submitted: 10K → 30K (`hamer_deconly_frozen_ho3d_resume`)

### Phase 4b: Frozen Pretrained + TC Loss (May 13 — BEST CONFIG)
- Combines `FREEZE_PRETRAINED=true` with `TEMPORAL_CONSISTENCY=0.0001`
- **No plateau, no overfitting** — val loss still declining at 30K (0.696→0.310)
- **Matches/surpasses HaMeR baseline!**

CodaLab training curve (frozen+TC):
```
Step  | KP AUC  | Mesh AUC | F@5mm  | F@15mm
  5K  | 0.8432  | 0.8390   | 0.6211 | 0.9797
  8K  | 0.8434  | 0.8397   | 0.6234 | 0.9797
 10K  | 0.8445  | 0.8401   | 0.6282 | 0.9799
 15K  | 0.8436  | 0.8395   | 0.6238 | 0.9798
 20K  | 0.8437  | 0.8403   | 0.6277 | 0.9797
 22K  | 0.8449  | 0.8410   | 0.6303 | 0.9801
 25K  | 0.8444  | 0.8403   | 0.6291 | 0.9796
 30K  | 0.8460  | 0.8417   | 0.6292 | 0.9806  ← BEST
```

Val loss (TensorBoard, avg over batches):
```
Step   500 → 0.696    Step 20K → 0.317
Step  5K  → 0.547    Step 25K → 0.346
Step 10K  → 0.407    Step 30K → 0.310  ← still declining
Step 15K  → 0.382
```

- Resume job submitted: 30K → 100K (`hamer_deconly_frozen_tc_ho3d_resume2`)

### Phase 4b continued: Extended Training (May 13 – May 14, ongoing)

Resume2 job continues frozen+TC from 30K → 100K. Currently at ~65K steps (epoch 69).

**Train loss trend (epoch-level):**
```
Epoch  0 → 0.723    Epoch 20 → 0.293    Epoch 40 → 0.212
Epoch  5 → 0.396    Epoch 25 → 0.279    Epoch 50 → 0.202
Epoch 10 → 0.346    Epoch 30 → 0.249    Epoch 60 → 0.195
Epoch 15 → 0.319    Epoch 35 → 0.223    Epoch 69 → 0.191
```

**Full val loss trend (TensorBoard, original + resume2):**
```
Step   500 → 0.696    Step 20K → 0.317    Step 40K → 0.216
Step  5K   → 0.547    Step 25K → 0.346    Step 50K → 0.232
Step 10K   → 0.407    Step 30K → 0.310    Step 58K → 0.194 ← best
Step 15K   → 0.382    Step 35K → 0.262    Step 60K → 0.257 (bumpy)
```

**Key observations (May 14):**
- Val loss still declining overall but **oscillating** after 50K (0.232 → 0.194 → 0.257 → 0.220)
- **TC (temporal consistency) loss has plateaued** in the 0.0006–0.003 range since early training
- Sub-losses (keypoints_2d, keypoints_3d, hand_pose, betas) are still improving
- TC plateau is expected: frozen backbone produces frame-independent features, so the decoder temporal layers have limited capacity to further reduce temporal jitter
- The encoder was shown in Phase 1 to not learn useful temporal patterns with causal attention, which means unfreezing the encoder is not a viable path to break the TC plateau

**Checkpoints available locally (for benchmarking):**
- Steps: 35K, 40K, 50K, 60K, 64K at `/datadisk/t-zeyihuang/wds_deconly_frozen_tc_ho3d_ckpt/`
- Step 58K (best val loss) was NOT pulled before blob rotation — lost

---

## Overfitting Analysis (May 12)

Confirmed classical overfitting via train/val loss divergence (TC HO3D, unfrozen):

```
Step  | Train Loss | Val Loss  | Gap
 1000 | 0.4861     | 0.4940    | 0.008  ← healthy
 2000 | 0.4423     | 0.4448    | 0.003  ← best
 4000 | 0.3622     | 0.4566    | 0.094  ← gap opens
 6000 | 0.3500     | 0.4947    | 0.145  ← growing
 8000 | 0.3387     | 0.5674    | 0.229  ← severe
```

3-dataset mix delays but doesn't prevent overfitting:
- 3ds_v2: peaks at 4K (0.836), degrades to 0.821 at 28K
- tc_3ds_v4: peaks at 4K (0.838), degrades to 0.835 at 16K

**Frozen+TC eliminates this entirely** — train/val gap stays small (0.051 at 30K vs 0.400 at 10K unfrozen).

---

## Active Jobs (as of May 14, 02:00 UTC)

| Experiment | Status | Notes |
|---|---|---|
| hamer_deconly_frozen_tc_ho3d_resume2 | 🟢 Running | 30K→100K, epoch 69 (~65K steps), loss_epoch=0.191 |
| hamer_deconly_frozen_ho3d_resume2 | 🟡 Prep | 10K→30K (frozen without TC) |
| hamer_deconly_frozen_tc_ho3d_resume | ❌ Killed | Failed to resume properly (stuck at epoch 4, high loss) |
| hamer_deconly_frozen_ho3d_resume | ❌ Killed | Previously killed |

---

## Smoothness Analysis (May 13)

```
Model                          │ Jitter  │ vs HaMeR │ CodaLab
───────────────────────────────┼─────────┼──────────┼──────────
HaMeR baseline                │ 0.00256 │  —       │ 0.846/0.841
Frozen 5K (temporal ON)       │ 0.00295 │ +15.6%   │ 0.841/0.837
Deconly 1K (temporal ON)      │ 0.00325 │ +27.2%   │ 0.842/0.836
Deconly 1K (temporal OFF)     │ 0.00367 │ +43.8%   │ 0.840/0.835
Frozen 5K (temporal OFF)      │ 0.00375 │ +46.7%   │ pending
```

Key findings:
- HaMeR single-frame inference is inherently smooth (0.00256)
- Windowed inference introduces jitter even with temporal OFF (0.00375)
- Temporal attention reduces jitter by ~20% (frozen) and ~11.5% (deconly)
- Frozen pretrained is smoother than unfrozen (0.00295 vs 0.00325)
- Remaining gap vs HaMeR: +15.6% jitter — TC loss should help close this

## Temporal Attention Ablation (May 13)

```
Frozen backbone @ 5K steps:
  with temporal:  0.841 / 0.837
  no temporal:    0.833 / 0.830
  Δ temporal:    +0.008 / +0.007

Unfrozen decoder-only @ 1K steps:
  with temporal:  0.842 / 0.836
  no temporal:    0.840 / 0.835
  Δ temporal:    +0.002 / +0.001
```

Key insight: Temporal attention contributes **4x more** in frozen setting (+0.008 vs +0.002).
When the backbone is frozen, the model MUST rely on cross-frame temporal attention to improve.
In unfrozen setting, the backbone can partially compensate by adapting its own weights.

Also notable: frozen no-temporal (0.833) is far below HaMeR (0.846) despite identical weights.
This means **windowed inference itself costs ~0.013 KP AUC** vs HaMeR's native single-frame pipeline.

## Architecture Notes

- **Encoder temporal**: Block-causal mask in ViT backbone (`vit_causal.py`). Pretrained bidirectional weights cannot adapt → uniform attention.
- **Decoder temporal**: `CausalSelfAttentionWithCache` in `pose_transformer.py`. KV cache for streaming. This is where temporal learning happens.
- **FREEZE_PRETRAINED**: Freezes backbone + mano_head, then selectively unfreezes `CausalSelfAttentionWithCache` modules only.
- HO3D WDS: ~1000 steps/epoch with batch=16 (4×4 GPUs)

## Key Config Flags

```
MODEL.MANO_HEAD.CAUSAL_ATTENTION=true    # Enable temporal in decoder
MODEL.MANO_HEAD.CAUSAL_ENCODER=false     # Disable temporal in encoder
MODEL.FREEZE_PRETRAINED=true             # Only train temporal layers
LOSS_WEIGHTS.ADVERSARIAL=0.0             # Disable adversarial (frozen decoder)
GENERAL.CHECKPOINT_STEPS=500             # Fine-grained checkpointing
```

## Remaining Gap

- Current best: **0.8460/0.8417** (frozen+TC step 30K) — **surpassed HaMeR baseline on Mesh AUC**
- Target: 0.846/0.841 (HaMeR)
- Gap: **matched KP, +0.0007 Mesh** — essentially closed
- Resume2 training to 100K in progress (~65K steps, ETA ~10h)

## Ideas to Try

1. ~~**Frozen + TC** (submitted!) — combines best of both approaches~~ ✅ Done, best result
2. **Benchmark extended training** — evaluate 35K/40K/50K/60K/64K on CodaLab to find true peak
3. **Higher TC weight** (e.g., 0.001) — push smoothness harder, TC loss has plateaued at 0.0001
4. **Partially unfreeze backbone** — e.g., last few encoder layers or layer norms only, to allow mild temporal awareness without catastrophic forgetting
5. **Post-hoc temporal smoothing** — apply filtering on output predictions instead of learning it
6. **Weight averaging** — average checkpoints across steps
7. **Lower LR for temporal layers** — current 1e-4 may be too high, could explain val loss oscillation
8. **Larger temporal window** — currently 128 frames, try 256
