# HaMeR Migration Handoff — 2026-06-04

> Source sandbox: `/datadisk/t-zeyihuang` (continues from `handoff/2026-06-03/hamer_migration.md`).
> Read that doc first for blob/blobfuse setup, conda env restoration, and the prior-week
> training-run inventory (H1–H10). This handoff only covers what changed since 2026-06-03.
> All paths under `igshare/t-zeyihuang/handoff/2026-06-04/` on Azure Blob.

---

## TL;DR

- **Code (since `4293a59`):**
  - `hamer/models/hamer.py`: added `_pose_smoothness_loss` helper + `_tbptt_forward`
    wiring for new `LOSS_WEIGHTS.POSE_SMOOTHNESS` knob (rotmat Frobenius velocity
    on hand_pose, cross-chunk bridge, detached). +53 lines.
  - `hamer/configs/datasets_eval.yaml`: trivial path tweak.
  - New files: `test_pose_smooth.py` (10 unit tests, all pass), `eval_shape_consistency.py`,
    `viz_out/plot_perframe_flicker.py`, `exp_h11a_w128_c16_global_beta_tc.yaml`,
    `exp_h11b_w128_c16_global_beta_psmooth.yaml`.
- **Jobs in flight on amlt:**
  - `exp_h11a_w128_c16_global_beta_tc` — H10 warm-start + TEMPORAL_CONSISTENCY=1e-4. **PASSED**, 30k done.
  - `exp_h11b_w128_c16_global_beta_psmooth` — H10 warm-start + POSE_SMOOTHNESS=100. **PASSED**, 30k done.
  - Both: 30k steps, NC_A100_v4:80G4 on Singularity `msrresrchbasicvc`. Ready to bench.
- **Analyses completed:**
  - 3-arm bench (chunkold/chunknew/stream) on H8/H9/H10 — all 9 jobs ✅. Sink verdict:
    +0.008 AUC on streaming/cache arms, no effect on shape/pose.
  - Shape-consistency on SM1 across H7/H8/H10/HaPTIC. **H10 dominates** (Δβ σ
    5.6× lower than H7, canonical bone CV 1.95× lower).
  - H10 vs released HaPTIC AUC comparison done (parity, ~0.845). Per-frame jitter
    comparison only loosely defensible — different bench scripts use different
    metric definitions. See `MIGRATION_HANDOFF_2026-06-04.md §5`.

---

## 1. What changed in the code (vs commit `4293a59`)

### Tracked file diffs

| File | Change |
|---|---|
| `hamer/models/hamer.py` | (a) Added `_pose_smoothness_loss(R, prev_last_hand_pose=None)` helper after `_detach_encoder_past_kv` — computes `mean((R_t - R_{t-1})²)` over `(B, T-1, 15, 3, 3)`, with optional detached bridge from previous TBPTT chunk's last frame. Returns `(loss, rms_diag)`. (b) `_tbptt_forward` reads `LOSS_WEIGHTS.POSE_SMOOTHNESS` (default 0 → no-op), maintains `prev_last_hand_pose` bridge alongside the existing `prev_last_kp3d` TC bridge, aggregates into `loss_chunk`, logs `loss_pose_smooth` + `pose_smooth_rms`. Hand_pose only (15 joints), NOT global_orient. |
| `hamer/configs/datasets_eval.yaml` | Trivial: 4-line path tweak. |
| `.gitignore` | Added skip-patterns for `/ho3d_gt/`, `/local_bench_results/`, `viz_out/*.mp4`, `viz_out/*.npz`, `viz_out/frame*.png`, `*.mp4`. Keeps repo lean. |
| `.vscode/*.json` | IDE schema bumps. Cosmetic. |

### New tracked files

| File | Purpose |
|---|---|
| `test_pose_smooth.py` | 10 unit tests for the pose-smoothness regularizer. Covers: constant-θ→0, single-frame no-bridge→0, explicit formula match, **bridge equivalence** (two half-chunks with bridge ≡ one full chunk in total squared-Frobenius mass), **bridge is detached** (no grad flow into previous chunk), gradient flow, rms-diag vs plot factor-of-3 relationship, weight=0 safety, 3-chunk bridge chain, global_orient-slicing contract. All pass with `python test_pose_smooth.py`. |
| `eval_shape_consistency.py` | Loads `viz_out/{h7,h8,h10,haptic}_sm1_*.npz`, computes β σ/dim, Δβ σ/dim, canonical & posed bone-length CV, writes JSON + matplotlib summary. |
| `viz_out/plot_perframe_flicker.py` | Plots per-frame ‖ΔR‖_F, Δβ, ΔKP3D timeline for the four methods on SM1. Output: `viz_out/perframe_flicker_SM1.png`. |
| `exp_h11a_w128_c16_global_beta_tc.yaml` | amlt config — H10 step50k warm-start + `LOSS_WEIGHTS.TEMPORAL_CONSISTENCY=1e-4`. 30k steps. Submitted. |
| `exp_h11b_w128_c16_global_beta_psmooth.yaml` | amlt config — H10 step50k warm-start + `LOSS_WEIGHTS.POSE_SMOOTHNESS=100.0`. 30k steps. Submitted. |

### Untracked (~50 yaml + 22 py + scripts) inherited from prior week

The prior handoff committed `4293a59` already contains most temporal-MANO code.
The accumulated `exp_*.yaml` and `auto_*.sh` files in the working tree are
older drafts kept around for reference and are added to this commit in bulk
under `chore: snapshot pre-existing untracked experiment files (no behavior change)`.
You can review the full list with `git diff --stat 4293a59..HEAD`.

---

## 2. How to apply on a new sandbox

```bash
# 1. Clone the fork directly (commit 4293a59 + handoff commits on top)
git clone https://github.com/KH129/hamer.git hamer_clean
cd hamer_clean
git log --oneline -5            # top should be "Sandbox handoff 2026-06-04"

# 2. Conda env (identical to 2026-06-03 handoff)
conda env create -f environment.yml -n hamer            # or reuse prior env
conda activate hamer
pip install -e .[all]

# 3. Mount blob (blobfuse2). See handoff/2026-06-01/MIGRATION.md §2 for details:
#    container = "t-zeyihuang", storage account = "igshare", mount = /datadisk/$USER/mercury-t-zeyihuang2

# 4. Drop in HO3D GT and viz artifacts that aren't in git
rsync -a /datadisk/$USER/mercury-t-zeyihuang2/handoff/2026-06-04/ho3d_gt/     ./ho3d_gt/
rsync -a /datadisk/$USER/mercury-t-zeyihuang2/handoff/2026-06-04/viz_out/     ./viz_out/
rsync -a /datadisk/$USER/mercury-t-zeyihuang2/handoff/2026-06-04/local_bench_results/ ./local_bench_results/

# 5. amlt setup (refresh target cache if `amlt run` fails)
amlt project checkout hamer_clean
amlt target list sing
amlt status exp_h11a_w128_c16_global_beta_tc      # confirm RUNNING
amlt status exp_h11b_w128_c16_global_beta_psmooth # confirm QUEUED or RUNNING

# 6. Sanity check the pose-smoothness implementation
python test_pose_smooth.py    # expect "All 10 tests passed ✓"

# 7. Re-run today's quick aggregations (optional)
python eval_shape_consistency.py           # writes viz_out/shape_consistency_SM1.{png,json}
python viz_out/plot_perframe_flicker.py    # writes viz_out/perframe_flicker_SM1.png
```

---

## 3. Active amlt jobs to monitor

| Experiment | Job | Status (as of 2026-06-04 06:55 UTC) | Checkpoints |
|---|---|---|---|
| `exp_h11a_w128_c16_global_beta_tc` | `:prod` | **pass** (9h runtime, full 30k done) | step 10k, 20k, 30k on blob |
| `exp_h11b_w128_c16_global_beta_psmooth` | `:prod` | **pass** (8h runtime, full 30k done) | step 10k, 20k, 30k on blob |

Both runs completed overnight. Checkpoints at:
- `/mnt/output/exp_h11a_w128_c16_global_beta_tc/checkpoints/epoch=1-step=30000.ckpt`
- `/mnt/output/exp_h11b_w128_c16_global_beta_psmooth/checkpoints/epoch=1-step=30000.ckpt`

After each step-10k ckpt lands, the natural follow-ups are:
1. 3-arm bench (chunkold / chunknew / stream) — template `bench/bench_h8h9h10_3arm_20260602.yaml`,
   only the ckpt path needs swapping.
2. Re-run `eval_shape_consistency.py` on H11{a,b} SM1 predictions (need to first
   regenerate npz via `infer_h7_sm1_chunked.py`-style script — see §4 below).
3. Watch for over-smoothing: if AUC drops > 0.005 vs H10 chunkold (0.8445),
   λ is too high — back off `POSE_SMOOTHNESS` (try 30, 10) and resubmit.

---

## 4. Key analysis findings (this week's storyline)

Detailed weekly storyline lives in `viz_out/weekly_slides.html` (3 new slides
appended this week). Bullet form:

1. **3-arm bench of H8/H9/H10** (`bench/bench_h8h9h10_3arm_20260602.yaml`) — 9 jobs ✅
   - chunkold AUC saturates at 0.843–0.845 across all three.
   - Sink (H8): +0.008 AUC on stream and cache-carry arms vs no-sink; zero effect
     on shape jitter or pose flicker (H8 ‖ΔR‖_F = 0.029 ≈ H7's 0.029).
   - W=256+carry_cache (H9): catastrophic AUC collapse to 0.707, 3× jitter.
     Bug specific to that mode; streaming arm of H9 is fine. **Blocker for any
     future W>128 experiment.**
   - Global-β (H10): clear winner — lowest jitter on all 3 arms, Δβ σ/dim 5.6×
     lower than H7, canonical bone CV 1.95× lower, posed CV 1.4× lower.

2. **Shape-consistency diagnosis on SM1** (`eval_shape_consistency.py`):
   | method | βσ | Δβσ | canonical CV | posed CV |
   |---|---|---|---|---|
   | H7 (baseline) | 0.0600 | 0.0269 | 0.217 % | 0.312 % |
   | H8 (sink-4) | 0.0621 | 0.0264 | 0.256 % | 0.332 % |
   | **H10 (global-β)** | **0.0252** | **0.0048** | **0.111 %** | **0.222 %** |
   | HaPTIC pretrained | 0.1196 | 0.0565 | 0.920 % | 1.006 % |

   H10's `posed_CV (0.222 %) ≈ 2× canonical_CV (0.111 %)` → residual flicker is
   **θ, not β**. That's the bottleneck H11a/b attack.

3. **H10 vs released HaPTIC** (HO3D-SEQ-VAL, 11524 frames, same bench dataset):
   | mode | HaPTIC | H10 |
   |---|---|---|
   | non-streaming AUC_KP | 0.846 | 0.844 |
   | streaming basic | 0.824 | 0.828 |
   | streaming sinusoidal-PE fix | 0.846 | — |

   AUC parity. Direct jitter comparison **not** defensible — HaPTIC bench emits
   `vel_std` (m/f, std of velocity), our bench emits `‖accel‖` (m/f²). Different
   quantities. To unify: re-run HaPTIC ckpt through our bench script (or H10
   through HaPTIC's) — queued for follow-up but **not done this week**.

4. **Pose-smoothness loss design** (rubber-duck-validated):
   - Use rotmat Frobenius `mean((R_t - R_{t-1})²)`, NOT rotvec L2 (π discontinuity).
   - Hand_pose only (15 joints) — global_orient is camera-tied and legitimately moves.
   - Cross-chunk bridge state local to `_tbptt_forward` (like the existing
     `prev_last_kp3d` TC bridge); detached.
   - Log unweighted `loss_pose_smooth` + `pose_smooth_rms` (= sqrt(mean(dR²)))
     for direct comparison with `plot_perframe_flicker.png` (factor 3, since plot
     normalizes by J=15 vs J·3·3=135).
   - λ=100 picked from baseline magnitude analysis: H10's `loss_pose_smooth` on
     SM1 = 6.5e-5; H10's final train total loss = 0.165. λ=100 → weighted term
     ≈ 6.5e-3 ≈ 4 % of total. Within rubber-duck-recommended 1–5 % band.

---

## 5. Open questions / known issues carried forward

- **H9 W=256+carry_cache collapse** (still un-debugged). Blocker for any future W>128 work.
  Streaming arm OK; failure is specific to the cache-carry mode at W=256. Hypothesis:
  PE wrap-around past the model's trained 0..240 horizon. HaPTIC patched a similar
  issue with sinusoidal-PE recalibration (`p2b_streaming_sinusoidal` arm), worth porting.
- **HaPTIC bench script vs our bench script** emit different temporal-stability metrics
  (`vel_std` vs `‖accel‖`). Cross-method jitter claims are not bench-validated until
  one of: (a) run HaPTIC through our bench, (b) run H10 through HaPTIC's, (c) re-run
  `eval_shape_consistency.py` on ≥2 more SM sequences for replication.
- **SM1 = single sequence (120 frames).** The 5–10× shape-stability gap H10-over-others
  is striking but needs replication on ≥2 more sequences before being headlined.

---

## 6. Blob handoff folder layout

`/datadisk/$USER/mercury-t-zeyihuang2/handoff/2026-06-04/`:

```
hamer_clean.bundle                         # full git history bundle (redundant backup of KH129/hamer)
hamer_clean_local_changes/
  tracked.diff                             # git diff 4293a59..HEAD (excluding untracked)
  untracked_files/                         # all untracked .yaml/.py/.sh/.md/.html
ho3d_gt/                                   # evaluation_xyz.json + evaluation_verts.json (611 MB)
viz_out/                                   # all SM1 plots, npzs, weekly_slides.html
local_bench_results/                       # per-arm pred_meta / scores for H7/H8/H10 local sanity
session_state/                             # plan.md + checkpoints/
MIGRATION_HANDOFF_2026-06-04.md            # this file
```

---

## 7. Quick-start verification on new sandbox

After §2 setup:
```bash
cd hamer_clean
python -c "from hamer.models.hamer import _pose_smoothness_loss; print('helper import OK')"
python test_pose_smooth.py                            # 10/10 pass
ls /datadisk/$USER/mercury-t-zeyihuang2/exp_h11a_w128_c16_global_beta_tc/checkpoints/  # ckpt cadence
amlt status exp_h11b_w128_c16_global_beta_psmooth     # job is still alive
```
If all four succeed, you are caught up.

Co-authored-by: Copilot &lt;223556219+Copilot@users.noreply.github.com&gt;
