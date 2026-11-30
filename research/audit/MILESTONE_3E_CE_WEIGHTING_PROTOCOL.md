# Milestone 3E Protocol Comparison: Single-Variable Exploratory CE Class Weighting vs. M3D

**Motivation:** Grounded directly in the Fold 0 training-only NETC audit ([MILESTONE_3D_RESULTS_REVIEW_AND_NETC_AUDIT.md](file:///D:/2_ML%20PROJECTS/30.%20Brainstorm/CranioVision/research/audit/MILESTONE_3D_RESULTS_REVIEW_AND_NETC_AUDIT.md)): `38.72%` (`1,188/3,068`) of actual M3D training patches already retained NETC after cropping and augmentation (`100%` survival on `234/234` targeted NETC crops), yet unweighted voxel-averaged CE produced a net suppressive gradient on `bias[1]` across every tested training patch at epochs 0 and 15 (even on the largest `36,917`-voxel training NETC patch), while `NETC` remained at `0` TP overlap voxels across all `17` NETC-present Fold 0 validation scans.

> **Exploratory Caveat:** `ce_class_weights = (1.0, 5.0, 1.0, 1.0, 1.0)` is a conservatively bounded **exploratory starting weight**, NOT a tuned optimum, and **does NOT guarantee improvement** in NETC or Macro-4 Dice.

---

## 1. Concise Protocol Comparison (M3D Comparator vs. M3E Candidate)

| Setting | Milestone 3D (Fixed Comparator) | Milestone 3E (Candidate) | Changed? |
| :--- | :--- | :--- | :---: |
| **Run ID & Directory** | `m3d_fold0_instancenorm_50ep` | `m3e_fold0_instancenorm_cew5_50ep` | Separate dir |
| **CE Class Weights (`BG, NETC, SNFH, ET, RC`)** | `None` (all `1.0`) | **`(1.0, 5.0, 1.0, 1.0, 1.0)`** | **YES (only change)** |
| **CE Reduction** | Voxel-mean: `F.cross_entropy(..., reduction='none').mean()` | Identical voxel-mean reduction | No |
| **Soft-Dice Loss** | Unweighted 4-class FG (`dice_class_weights=None`, `dice_weight=1.0`, `ce_weight=1.0`, `per_sample`) | Identical (strictly unweighted) | No |
| **Architecture & Normalization** | `baseline_full_instancenorm` (`InstanceNorm3d(affine=True, track_running_stats=False)`, `dropout=0.1`) | Identical | No |
| **Initialization & Seed** | Fresh weights, `seed = 20260401` | Identical (bit-matched initial weights) | No |
| **Splits & Outer-Test Lock** | Fold 0 (`23/118` train, `8/41` val, outer test locked) | Identical | No |
| **Sampling & Augmentation** | Patient-balanced (`26/26` SHA-256 matched), `128³` patches, conservative 3D aug | Identical | No |
| **Optimizer, Schedule & Batch** | `batch_size=1`, `AMP`, `AdamW(lr=1e-4, wd=1e-4)`, `CosineAnnealingLR(T_max=50, eta_min=1e-6)` | Identical | No |
| **Early Stopping** | `max_epochs=50`, `patience=10`, `min_delta=0.002` on Macro-4 All-State (decoupled `best.pt`) | Identical | No |
| **Inference & Guardrails** | `128³` SW (`overlap=0.5`, Gaussian), zero masking, zero threshold tuning | Identical | No |
| **Resume Safety** | Rejects incompatible `loss_config` | Rejects cross-resume M3D ↔ M3E | Enforced |

---

## 2. Verified Weighted-CE Arithmetic (Voxel-Mean Reduction Preserved)

`SoftmaxDiceCELossV2` computes `F.cross_entropy(logits, target, weight=ce_w, reduction="none").mean()` (dividing by total voxel count $N$, **not** by $\sum_i w_{y_i}$ as in PyTorch `reduction="mean"`):
- **NETC-absent patch ($y_i \in \{0,2,3,4\}$):** Every voxel carries weight $1.0$, so weighted CE loss and gradients are **bit-identical** to M3D.
- **NETC-present patch:** True NETC voxels ($y_i = 1$) receive exact $5.0\times$ per-voxel CE loss and gradient $\frac{\partial L_{\text{CE}}}{\partial z_{1,i}} = \frac{5(p_{1,i}-1)}{N}$, while non-NETC voxels remain $\frac{p_{1,i}}{N}$, and soft-Dice loss/gradients remain $100\%$ unweighted and identical to M3D. Verified by `tests/test_m3e_ce_weighting_v2.py`.

---

## 3. Compute Estimate, Evaluation Criteria & Unresolved Issues

- **Compute estimate (Kaggle Tesla T4, from M3D empirical `13,571 s` @ 26 epochs / `~491 s` warm epoch):** `~3.6–4.3 h` if early-stopped around epochs 25–30 (`~7.0–7.75 h` full 50-epoch + `2x` post-eval ceiling; fits within a single 12 h Kaggle Commit session, with validated fresh-session resume via `RESUME_FROM_RUN_DIR`).
- **Predeclared continuous evaluation criteria (Fold 0 Inner Val, `best.pt` and `last.pt` separately):**
  1. **NETC recovery (present-reference only; never all-state empty-case Dice):** Present-ref NETC Dice, total spatial overlap TP voxels, and `TP > 0` scan count across the `17` NETC-present scans (M3D `best`: `0.0000`, `0` TP, `0/17`).
  2. **False-positive & background guardrails:** Empty-ref FP voxels & specificity for `NETC` (M3D `best`: `0`, `24/24`), `ET` (`4,024`, `3/9`), and `RC` (`17,787`, `0/5`), operational all-four-zero MRI FG (`11,100`), and Macro-4 Present-Ref (`0.6764`).
- **Unresolved issues carried into M3E:**
  1. Late-epoch `ET` empty-reference FP rebound observed in M3D (`4,024` at ep 15 → `24,694` at ep 25) is not directly addressed by `ce_class_weights[1]=5.0` and must be monitored.
  2. Whether `w_NETC = 5.0` is too weak to overcome `NETC → RC/ET` absorption on tiny lesions (`<= 500` voxels) or strong enough to trigger empty-ref NETC FPs cannot be known prior to running the experiment.
  3. Post-treatment MRI contrast overlap between necrotic core (`NETC`) and resection cavity (`RC`) may still limit 5-class softmax separability; region-based targets (`WT/TC/ET/RC` sigmoid) remain a separate later experiment if single-variable CE weighting proves insufficient.
