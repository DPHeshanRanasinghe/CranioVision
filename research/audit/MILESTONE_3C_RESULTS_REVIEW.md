# Milestone 3C — Results Review & Matched MRI Comparison (`BatchNorm3d` vs. `InstanceNorm3d`, Fold 0)

**Status:** Review-only analysis completed (NO training, NO threshold tuning, NO prediction masking, outer-test patients strictly locked).  
**Scope Framing:** Single-seed exploratory Fold 0 inner-validation comparison (8 patients / 41 scans) under an identical 10-epoch (`1,180`-update) recipe. Dice measures voxel overlap, not clinical diagnostic accuracy. Pure-zero probe outputs are numerical diagnostics, not clinical metrics. Results do **not** prove universal superiority of one normalization scheme.

---

## 1. Artifact Integrity & Checkpoint Identity Verification

All original artifacts were verified read-only before and after review against their recorded `download_verification.json` SHA-256 digests and byte sizes, with **0 mismatches**:

| Artifact Set | Source Commit | Verified Files | Manifest Locked (`ce8c59dc...`) | Outer Test Locked |
|---|---|---:|---|---|
| Milestone 3A (`BatchNorm3d`, Kaggle) | `0c01939f455c95ba7e19b42e66233a332769caa5` | `8 / 8` | Verified | `True` |
| Milestone 3C (`InstanceNorm3d`, Kaggle) | `27bff8e2e5dee2482ff9729149254847cdcee8c7` | `51 / 51` | Verified | `True` |

**Verified Checkpoint & Training Identity:**
- **Within each run:** Both M3A and M3C reached their best inner-validation checkpoint at the final epoch (**epoch index 9 / 10th epoch, step 1,180**). Within M3A, `best.pt` and `last.pt` have `196 / 196` bit-identical tensors (`max_abs_diff = 0.0`); within M3C, `best.pt` and `last.pt` have `118 / 118` bit-identical tensors (`max_abs_diff = 0.0`).
- **Across runs (M3A vs. M3C):** All **118 / 118 shared learned checkpoint tensors** (every `Conv3d`, `ConvTranspose3d`, and normalization affine `weight`/`bias`) are **bit-for-bit identical** (`max_abs_diff = 0.0`) at both `best.pt` and `last.pt`. Only the **78 `BatchNorm3d` running-statistic buffers** (`running_mean`, `running_var`, `num_batches_tracked` across 26 replaced layers) are absent from `InstanceNorm3d` (`0` InstanceNorm-only keys).
- **Training trajectory identity vs. validation divergence:** Across all 10 epochs, M3A and M3C produced bit-for-bit identical `train_loss`, `train_dice_loss`, `train_ce_loss` (`max_abs_diff = 0.0`), and `10 / 10` matching `sampling_plan_sha256` hashes, while inner-validation Macro-4 Dice diverged on every single epoch (`IN - BN` by epoch 1–10: `-0.0262, +0.0380, +0.0355, +0.0258, +0.0206, +0.0461, +0.0150, +0.0168, +0.0375, +0.0166`).

---

## 2. Mechanistic Explanation: Identical Training Weights, Diverging Evaluation

> **Critical Conclusion:** Milestone 3C does **not** represent improved learned weights. Every metric and segmentation difference between M3A and M3C comes strictly from **evaluation-time normalization statistics**.

1. **Why training is bit-for-bit identical at `batch_size = 1`:**  
   For a 5D activation tensor `x` of shape `(N=1, C, D, H, W)`:
   - During `model.train()`, `BatchNorm3d(C, eps=1e-5, affine=True)` computes per-channel mean and biased variance across `(N, D, H, W) = (1, D, H, W)` and applies $\gamma_c \frac{x - \mu_c}{\sqrt{\sigma_c^2 + 10^{-5}}} + \beta_c$.
   - `InstanceNorm3d(C, eps=1e-5, affine=True, track_running_stats=False)` computes per-instance, per-channel mean and biased variance across `(D, H, W)` using the exact same formula, `eps = 1e-5`, and identical initial affine parameters ($\gamma_c = 1, \beta_c = 0$).
   - Under identical initial weights (`max_abs_diff = 0.0`), identical seed (`20260401`), identical 10-epoch patch sampling plans, and identical `AdamW` hyperparameters, every forward activation, backward gradient, and parameter update across all `1,180` training steps is mathematically identical.
2. **Why evaluation diverges:**  
   - During `model.eval()`, `BatchNorm3d` stops normalizing by the incoming window's own statistics and instead applies its accumulated training `running_mean` and `running_var` (estimated over `1,180` foreground-biased `128³` training crops, 67% centered on lesion voxels). When sliding-window inference evaluates sparse peripheral/background windows, the distribution mismatch against those training running statistics drives large logit shifts (e.g., massive SNFH/RC false positives in all-four-zero MRI corners).
   - `InstanceNorm3d(track_running_stats=False)` continues normalizing each `128³` sliding window by that window's own spatial mean and variance during `model.eval()`, eliminating the train-vs-eval running-statistic mismatch while changing feature scaling on every window (both helping and hurting specific regions/scans).
3. **Standalone PyTorch Verification (`demonstrate_batch_size_1_norm_equivalence_v2`):**  
   Verified directly on a two-layer `Conv3d -> Norm -> ReLU -> Conv3d -> Norm` block at `batch_size = 1, eps = 1e-5`: `train_forward_max_abs_diff = 0.0`, `train_grad_max_abs_diff = 0.0`, `post_step_weight_max_abs_diff = 0.0`, while `eval()` diverges immediately (`eval_shifted_input_max_abs_diff = 4.9849`, `eval_zero_input_max_abs_diff = 0.1410`).

---

## 3. Measured Findings (Best & Final Checkpoints Reported Separately)

### 3.1 Provenance & Local-Reproduction Limitation (Explicitly Preserved)
Original Kaggle M3A did **not** save native prediction NIfTI volumes; therefore:
- **Primary aggregate validation tables** below compare **Kaggle M3A** (`best_val_summary.json`) directly against **Kaggle M3C** (`best_val_summary.json` / `final_val_summary.json`).
- **M3A matched MRI overlays, voxelwise all-four-zero MRI counts, pure-zero probe, and scan-level voxel breakdowns** come from the verified **Milestone 3B local reproduction** (`outputs/m3b_fold0_review/predictions/`), whereas **all M3C prediction NIfTIs and voxel counts came directly from Kaggle** (`outputs/m3c_kaggle_recovered/m3c_fold0_instancenorm_ablation/post_eval/best_checkpoint/predictions/`).
- **Quantified M3B local vs. M3A Kaggle differences:** `selection_score` diff `+4.31e-6` (`0.488286` vs. `0.488282`), max case `|diff| = 1.17e-4` (`BraTS-GLI-02608-103`), mean case `|diff| = 1.68e-5`, zero state-count mismatches, and empty-reference FP voxel diffs of `ET: +1` (`11,705` vs. `11,704`), `TC: +1` (`13,221` vs. `13,220`), `RC: -3` (`31,995` vs. `31,998`), `NETC: 0` (`1,529` vs. `1,529`).

### 3.2 Best Checkpoint (Epoch Index 9) & Final Checkpoint (Epoch Index 9) Comparison

Because `best_epoch == final_epoch == 9` (`max_abs_weight_diff = 0.0`) in both M3A and M3C (and `m3c_best_vs_final_selection_score_abs_diff = 0.0`), the **Best Checkpoint** and **Final Checkpoint** metric blocks are numerically identical in this 10-epoch experiment; both are verified and recorded separately in `outputs/m3c_results_review/saved_norm_comparison_summary.json`.

| Metric (Fold 0 Inner Validation: 8 Patients / 41 Scans) | BatchNorm3d (M3A, Epoch 9) | InstanceNorm3d (M3C, Epoch 9) | Delta (`IN - BN`) |
|---|---:|---:|---:|
| **Primary Macro-4 Dice (Patient-Avg, All)** | `0.4883` | **`0.5049`** | **`+0.0166`** |
| **Primary Macro-4 Dice (Patient-Avg, Present Ref)** | `0.5740` | **`0.6018`** | **`+0.0278`** |
| Primary Macro-4 Dice (Scan-Level, All) | `0.5080` | `0.5221` | `+0.0141` |
| Primary Macro-4 HD95 Defined (Patient-Avg, mm) | `40.29` | `38.00` | `-2.29` |
| `WT` Patient-Avg Dice (All / Present Ref) | `0.6796 / 0.6796` | `0.7021 / 0.7021` | `+0.0226 / +0.0226` |
| `SNFH` (Aux) Patient-Avg Dice (All / Present Ref) | `0.6614 / 0.6614` | `0.6836 / 0.6836` | `+0.0222 / +0.0222` |
| `RC` Patient-Avg Dice (All / Present Ref) | `0.5055 / 0.5779` | `0.5465 / 0.6247` | `+0.0410 / +0.0468` |
| `TC` Patient-Avg Dice (All / Present Ref) | `0.3851 / 0.3595` | `0.3865 / 0.3609` | `+0.0014 / +0.0014` |
| `ET` Patient-Avg Dice (All / Present Ref) | `0.3829 / 0.3573` | `0.3843 / 0.3586` | `+0.0014 / +0.0013` |
| **`NETC` (Aux) Patient-Avg Dice (All / Present Ref)** | `0.5161 / 0.0000` | `0.4848 / 0.0000` | `-0.0313 / 0.0000` |
| `ET` Empty-Ref FP Scans (`9` absent-ET scans) | `8 / 9` | `8 / 9` | `0` |
| **`ET` Empty-Ref Total FP Voxels** | `11,704` (`11,705` local) | **`20,660`** | **`+8,956` (`+76.5%`)** |
| `RC` Empty-Ref FP Scans (`5` absent-RC scans) | `5 / 5` | `5 / 5` | `0` |
| **`RC` Empty-Ref Total FP Voxels** | `31,998` (`31,995` local) | **`21,074`** | **`-10,924` (`-34.1%`)** |
| **Operational All-Four-Zero MRI\* Affected Scans** | `35 / 41` (`6` unaffected) | **`36 / 41`** (`5` unaffected) | **`+1` scan** |
| **Operational All-Four-Zero MRI\* Total FG Voxels** | `990,320` (M3B local) | **`29,483`** (M3C Kaggle) | **`-960,837` (`-97.02%`)** |
| Operational All-Four-Zero MRI\* Worst-Scan Voxels | `512,566` (`02199-101`) | `7,530` (`02199-102`) | `-505,036` |
| Pure-Zero `128³` Diagnostic Probe FG Voxels† (AMP) | `661,052` (`31.5%`) | `177,516` (`8.46%`) | `-483,536` |

*\*Operational all-four-zero MRI mask `(t1n==0)&(t1c==0)&(t2w==0)&(t2f==0)` in native NIfTI space; this is an operational input mask, NOT a clinically verified brain mask.*  
*†Synthetic pure-zero `128³` diagnostic probe ONLY — NOT a clinical performance metric.*

### 3.3 Patient-Level Changes (`5 Improved, 3 Worsened`)

| Patient ID | Visits | BN Kaggle Macro-4 (All) | IN Kaggle Macro-4 (All) | Delta (`IN - BN`) | BN Local Macro-4 (Pres Ref) | IN Kaggle Macro-4 (Pres Ref) | Delta (Pres Ref) | Direction |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `BraTS-GLI-02199` | 4 | `0.1587` | `0.2386` | **`+0.0799`** | `0.2469` | `0.3959` | `+0.1490` | Improved |
| `BraTS-GLI-02247` | 4 | `0.4594` | `0.4865` | `+0.0271` | `0.5088` | `0.5499` | `+0.0411` | Improved |
| `BraTS-GLI-02092` | 5 | `0.3627` | `0.3890` | `+0.0263` | `0.5970` | `0.6329` | `+0.0358` | Improved |
| `BraTS-GLI-02608` | 5 | `0.7364` | `0.7452` | `+0.0088` | `0.7364` | `0.7452` | `+0.0087` | Improved |
| `BraTS-GLI-02194` | 8 | `0.7147` | `0.7234` | `+0.0087` | `0.7147` | `0.7234` | `+0.0087` | Improved |
| `BraTS-GLI-02609` | 4 | `0.5712` | `0.5659` | `-0.0053` | `0.7616` | `0.7546` | `-0.0070` | **Worsened** |
| `BraTS-GLI-02244` | 4 | `0.4881` | `0.4826` | `-0.0055` | `0.5952` | `0.5895` | `-0.0057` | **Worsened** |
| `BraTS-GLI-02103` | 7 | `0.4151` | `0.4077` | **`-0.0074`** | `0.4312` | `0.4229` | `-0.0083` | **Worsened** |

### 3.4 Dissection of Mixed & Negative Findings
1. **All-four-zero volume dropped `-97.02%`, but affected scan count rose (`35/41 → 36/41`):**  
   `InstanceNorm3d` suppressed catastrophic background blocks on `BraTS-GLI-02199-101` (`512,566 → 6,064`), `02199-102` (`405,947 → 7,530`), and `02199-103` (`43,643 → 1,735`). However, **`BraTS-GLI-02609-102` flipped from unaffected (`0`) to affected (`281` voxels)**, so affected scan prevalence increased from `35/41` to `36/41`.
2. **`ET` empty-reference false positives spiked `+76.5%` (`11,704 → 20,660`):**  
   Five of 9 absent-ET scans actually decreased in ET FP voxels (`02092-103/104/105`, `02199-103`, `02244-102`), and `02247-104` stayed at `0`. Nearly the entire cohort-wide jump came from **`BraTS-GLI-02199-101` (`4,969 → 10,507`, `+5,538`)** and **`BraTS-GLI-02199-102` (`3,764 → 8,325`, `+4,561`)** — on these two scans, M3C showed much lower all-four-zero background volume alongside higher `ET` empty-reference false-positive volume and visible posterior cortical/cerebellar `SNFH`/`ET` false positives (a measured co-occurrence; direct causal displacement was not demonstrated).
3. **`RC` empty-reference false positives decreased `-34.1%`, but remained pervasive (`5/5` scans):**  
   Four `BraTS-GLI-02609` scans improved (`-2,188` to `-4,499` voxels each) while `BraTS-GLI-02103-105` worsened (`2,420 → 3,206`, `+786`), leaving `21,074` false-positive `RC` voxels across all 5 absent-RC scans.
4. **`NETC` present-reference collapse remained total (`0.0000`, zero spatial overlap in both runs):**  
   `NETC` present-reference Dice remained `0.0000` with **`0` spatial overlap (TP) voxels** and **`0 / 17` scans with nonzero spatial overlap** in both M3A (local reproduction) and M3C (Kaggle). In M3A, the `3` `both_present` scans were completely spatially disjoint (`0` TP overlap voxels; `14` missed empty-pred scans), while in M3C all `17` present-reference scans had empty `NETC` predictions (`0` disjoint both-present, `17` missed empty-pred). Nonempty prediction presence is not lesion detection. Empty-ref `NETC` false positives increased (`4 → 5` scans, `1,529 → 2,488` voxels).
5. **Deterministically selected worst-regressed scan — `BraTS-GLI-02103-102` (`0.4318 → 0.3392`, `-0.0926`):**  
   Selected by `argmin (IN - BN)` on `primary_macro_4_dice_all` (tie-breaking lexicographically by `case_id`). Regression was driven by small-lesion `ET/TC` over-prediction (`ref = 192` voxels; `BN = 357`, Dice `0.5246` → `IN = 808`, Dice `0.3380`), while `WT` remained nearly unchanged (`0.6564 → 0.6614`) and `RC` remained near zero (`0.0216 → 0.0195`).

---

## 4. Visual Summary of Matched 3-Row Triplanar Overlays

All 8 figures were generated by a fresh-kernel execution of [milestone3c_fold0_norm_comparison_review.ipynb](file:///D:/2_ML%20PROJECTS/30.%20Brainstorm/CranioVision/research/training/milestone3c_fold0_norm_comparison_review.ipynb) and visually inspected in full (stored privately under git-ignored `outputs/m3c_results_review/figures/`):
- **Summary charts:** `m3c_review_learning_curves.png` and `m3c_review_patient_and_fp_deltas.png`.
- **`BraTS-GLI-02199-101` & `BraTS-GLI-02199-102`** (`matched_overlay_BraTS-GLI-02199-101.png`, `matched_overlay_BraTS-GLI-02199-102.png`): Row 3 (`InstanceNorm3d`) visibly eliminates Row 2's large rectangular outside-brain yellow/purple background blocks in sagittal/axial planes, lifting `RC` Dice (`0.186 → 0.501` and `0.249 → 0.535`), **yet** introduces extensive false-positive `SNFH` and `ET` patches along the posterior occipital/cerebellar margin where reference has zero tumor.
- **`BraTS-GLI-02609-102`** (`matched_overlay_BraTS-GLI-02609-102.png`): Row 3 shrinks the ventricular false-positive `RC` (`5,377 → 3,111`) and tracks `ET` closely, while adding small posterior `SNFH` islands and `281` operational all-four-zero voxels.
- **`BraTS-GLI-02609-104`** (`matched_overlay_BraTS-GLI-02609-104.png`): Reference contains a clear `NETC` core (`1,119` voxels) inside the enhancing ring and zero `RC`; both BN and IN miss `NETC` completely (`0` voxels) and misclassify the necrotic core and adjacent ventricle as `RC` (`9,879 → 5,380` voxels).
- **`BraTS-GLI-02608-102`** (`matched_overlay_BraTS-GLI-02608-102.png`): Strong overall agreement (`Macro-4 0.803 → 0.790`), with both variants missing the thin cyan `NETC` rim (`372` ref voxels) and predicting a central `RC` core.
- **`BraTS-GLI-02103-102`** (`matched_overlay_BraTS-GLI-02103-102.png`): Worst-regressed scan (`-0.0926`); coronal/sagittal panels show Row 3 expanding the small inferior temporal `ET` focus (`ref = 192` → `BN = 357` → `IN = 808` voxels).

---

## 5. Separation of Measured Findings, Mechanistic Explanation, and Unresolved Hypotheses

| Category | Statements Supported by Evidence |
|---|---|
| **Measured Findings** | `118/118` shared weights bit-identical (`max_abs_diff = 0.0`); `10/10` training losses and sampling plans identical; Macro-4 All `0.4883 → 0.5049` (`+0.0166`); Present-Ref `0.5740 → 0.6018` (`+0.0278`); `5/8` patients improved, `3/8` worsened; operational all-four-zero FG volume `-97.02%` (`990,320 → 29,483`) while affected scans rose `35/41 → 36/41`; `NETC` present-ref Dice `0.0000 → 0.0000`; `ET` empty-ref FP voxels `+8,956` (`11,704 → 20,660`); `RC` empty-ref FP voxels `-10,924` (`31,998 → 21,074`); worst regressed scan `BraTS-GLI-02103-102` (`-0.0926`). |
| **Mechanistic Explanation** | At `batch_size = 1`, `BatchNorm3d.train()` and `InstanceNorm3d(affine=True, track_running_stats=False)` execute the exact same per-channel spatial reduction with `eps = 1e-5` and matching affine initialization, causing bit-identical training updates. Validation differs exclusively because `BatchNorm3d.eval()` uses foreground-biased training running statistics whereas `InstanceNorm3d` normalizes each `128³` sliding window by its own spatial statistics. |
| **Unresolved Hypotheses (Untested)** | (H1) Whether extending training beyond 10 epochs (`1,180` updates, where loss and Macro-4 are still climbing) recovers non-zero `NETC` present-ref Dice and suppresses `ET`/`RC` empty-ref FPs. (H2) Whether `NETC` collapse and `NETC`-to-`RC` confusion are driven primarily by under-training vs. severe class rarity/loss weighting. (H3) Whether `batch_size >= 2` or `GroupNorm` would materially change training-time representations relative to `batch_size = 1` `InstanceNorm3d`. |

---

## 6. Proposed Next Controlled Experiment — Milestone 3D (Prepared, NOT Launched)

- **Experiment:** **Fold 0 50-Epoch Training-Budget & Cosine-Horizon Experiment with `InstanceNorm3d`** (`baseline_full_instancenorm`, `affine=True, track_running_stats=False`, fresh weights, separate run directory `m3d_fold0_instancenorm_50ep`, outer test strictly locked).
- **Coupled Scope Framing (Not a Pure Duration-Only Comparison):** Increasing `max_epochs` from `10` (`1,180` updates) to `50` (`5,900` updates) with `CosineAnnealingLR(T_max=50, eta_min=1e-6)` also changes the learning-rate decay trajectory (slower decay during epochs 1–10 than M3C's `T_max=10`). All other settings (architecture, `seed = 20260401`, manifest, `128³` patches, `batch_size = 1`, `AdamW(lr=1e-4, wd=1e-4)`, Dice+CE loss, patient-balanced sampling, augmentation, and sliding-window inference) are preserved identically to M3C.
- **Specific Question:** Under this tested 50-epoch training budget and longer cosine-decay horizon, what continuous performance gains and trade-offs emerge relative to M3C across patient-averaged Macro-4 Dice, `NETC` spatial overlap, `ET`/`RC` empty-reference false positives, patient-level consistency, and operational all-four-zero MRI predictions?
- **Predeclared Continuous Comparisons & Exploratory Goals (Fold 0 Inner Validation; Best & Final Reported Separately; Zero Threshold Tuning or Masking):**
  1. **Primary Macro-4 Dice (Patient-Avg, All & Present-Ref):** continuous delta (`M3D - M3C`, M3C reference `0.5049` All / `0.6018` Present-Ref); exploratory goal `>= 0.58` All (not a validated clinical standard).
  2. **`NETC` Spatial-Overlap Audit (replacing `both_present` count):** report `NETC` present-reference Dice (exploratory goal `>= 0.10`, not a validated standard), total `NETC` spatial overlap (TP) voxels, scans with nonzero spatial overlap (`ref > 0` and `TP > 0`), missed empty-prediction scans (`ref > 0` and `pred == 0`), and spatially disjoint both-present scans (`ref > 0`, `pred > 0`, `TP == 0`). Nonempty prediction presence is not called lesion detection.
  3. **Empty-Reference FP Trade-Offs:** continuous deltas for `ET` (`M3C = 20,660` vox, `8/9` scans) and `RC` (`M3C = 21,074` vox, `5/5` scans) empty-ref FP voxels and empty-ref specificity.
  4. **Patient-Level & Operational All-Four-Zero Diagnostics:** per-patient Macro-4 deltas across all 8 Fold 0 patients, plus operational all-four-zero MRI voxel volume (`M3C = 29,483`) and affected scan count (`M3C = 36/41`).
  5. **Scoped Interpretation Rule:** If `NETC` spatial overlap remains poor after 50 epochs, conclude **only** that this tested 50-epoch budget and recipe did not resolve `NETC` — do **not** claim that under-training has been ruled out. See [MILESTONE_3D_TRAINING_BUDGET_50EP.md](file:///D:/2_ML%20PROJECTS/30.%20Brainstorm/CranioVision/research/audit/MILESTONE_3D_TRAINING_BUDGET_50EP.md) for the full pre-training protocol.
