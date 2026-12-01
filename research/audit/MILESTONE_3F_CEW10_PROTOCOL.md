# Milestone 3F Protocol: Bounded NETC CE-Weight Sensitivity (`(1, 10, 1, 1, 1)` vs. M3E `(1, 5, 1, 1, 1)`)

**Scope:** Single-variable bounded sensitivity check comparing **M3F (`m3f_fold0_instancenorm_cew10_50ep`, `ce_class_weights = (1, 10, 1, 1, 1)`)** directly against recovered **M3E (`m3e_fold0_instancenorm_cew5_50ep`, `ce_class_weights = (1, 5, 1, 1, 1)`)** on Fold 0 inner validation (`8` patients / `41` scans; **outer test locked**).

> **Exploratory Caveat:** Weight `10.0` on class `1:NETC` is exploratory and **may worsen results** (e.g., increasing empty-reference NETC/ET/RC false positives, degrading `ET`/`TC`/`WT`/`RC` performance, or causing patient-level regressions).

## 1. Controlled Comparison Table (M3E Comparator vs. M3F Candidate)

| Setting | Milestone 3E (Fixed Comparator) | Milestone 3F (Candidate) | Changed? |
| :--- | :--- | :--- | :---: |
| **Run ID & Directory** | `m3e_fold0_instancenorm_cew5_50ep` | `m3f_fold0_instancenorm_cew10_50ep` | Separate dir |
| **CE Class Weights (`BG, NETC, SNFH, ET, RC`)** | `(1.0, 5.0, 1.0, 1.0, 1.0)` | **`(1.0, 10.0, 1.0, 1.0, 1.0)`** | **YES (only change)** |
| **CE Reduction** | Voxel-mean: `F.cross_entropy(..., reduction='none').mean()` | Identical voxel-mean reduction | No |
| **Soft-Dice Loss** | Unweighted 4-class FG (`dice_class_weights=None`, `dice_weight=1.0`, `ce_weight=1.0`, `per_sample`) | Identical (strictly unweighted) | No |
| **Architecture, Init & Seed** | `baseline_full_instancenorm`, fresh init, `seed = 20260401` | Identical (bit-matched initial weights) | No |
| **Splits, Sampling & Augmentation** | Fold 0 (`23/118` train, `8/41` val, outer test locked), `27/27` matched sampling plans, `128³` patches, conservative 3D aug | Identical | No |
| **Optimizer, Schedule & Early Stopping** | `batch_size=1`, `AMP`, `AdamW(lr=1e-4, wd=1e-4)`, `CosineAnnealingLR(T_max=50, eta_min=1e-6)`, `patience=10, min_delta=0.002` | Identical | No |
| **Checkpoint Selection & Resume** | `primary_macro_4.dice_all.patient_averaged.mean` (decoupled `best.pt`); rejects incompatible `loss_config` | Identical (rejects M3D/M3E ↔ M3F cross-resume) | No |

## 2. Predeclared Evaluation Criteria (Fold 0 Inner Validation; `best.pt` and `last.pt` Separately)
1. **NETC recovery (present-reference only):** Present-ref NETC Dice, actual spatial overlap TP voxels, nonzero-overlap scan count, disjoint both-present scans, and missed-empty scans across the `17` NETC-present scans (M3E `best`: `0.0887`, `368` TP, `7/17` nonzero overlap, `2` disjoint, `8` missed empty). Never treat all-state empty-case Dice or disjoint `both_present` as NETC segmentation.
2. **False-positive & background guardrails:** Empty-ref FP voxels & specificity for `NETC` (M3E `best`: `546`, `3/24`), `ET` (`2,828`, `5/9`), and `RC` (`13,254`, `5/5`), plus operational all-four-zero MRI FG (`8,411`).
3. **Other-region performance & patient regressions:** Present-ref Dice for `WT` (`0.7984`), `SNFH` (`0.7835`), `RC` (`0.7243`), `ET` (`0.3976`), `TC` (`0.3975`), tiny-ET empty predictions (`3/32`), and per-patient Macro-4 deltas across all `8` patients.
4. **Training-loss comparability:** Absolute training total/CE losses optimize different objectives (`5x` vs `10x` NETC CE) and are **not** directly comparable across M3E and M3F.
5. **Compute estimate (Kaggle Tesla T4, from M3E `14,418 s` ≈ `4.00 h` @ 27 epochs):** `~3.8–4.5 h` if early-stopped around ep 25–30 (`~7.0–7.75 h` 50-epoch ceiling).
