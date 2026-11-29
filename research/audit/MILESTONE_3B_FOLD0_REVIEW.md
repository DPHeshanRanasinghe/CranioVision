# Milestone 3B — Review-Only Analysis of Fold 0 Attention U-Net Pilot

**Status:** Complete, read-only scientific and engineering review of the completed Milestone 3A Fold 0 Attention U-Net development pilot (`baseline_full`, 10 epochs / 1,180 updates, trained on Kaggle from commit `0c01939f455c95ba7e19b42e66233a332769caa5`). **No new training, fine-tuning, threshold adjustment, or postprocessing was performed. Outer-test predictions (`8` patients / `41` scans) remain strictly locked.**

**Scientific Framing:**
- **Dice measures spatial voxel overlap (`0` to `1`), not clinical diagnostic accuracy.**
- **Inner-validation results (`8` patients / `41` scans) reflect checkpoint-selection holdout behavior for an under-trained 10-epoch development pilot — NOT unbiased outer-test performance.**

---

## 1. Read-Only Artifact & Checkpoint Verification

Verified via `verify_recovered_pilot_artifacts_v2()` against `outputs/m3a_kaggle_recovered/download_verification.json` (`dpheshanranasinghe/milestone3a-fold0-pilot-colab-kaggle/2`), `run_metadata.json`, `best_val_summary.json`, `epoch_history.json`, and the approved manifest (`data/splits/brats_gli_2024_5fold_patient_grouped_v1.json`):

- **Download integrity:** All **8 / 8** recovered files matched exact byte sizes and SHA-256 digests.
- **Provenance & architecture:** Both `best.pt` and `last.pt` matched `checkpoint_schema_version = cranovision_ckpt_v2.0.0`, `git_commit = 0c01939f455c95ba7e19b42e66233a332769caa5` (`git_is_dirty = False`), `combined_source_sha256 = 925bc4ed...`, `manifest_id = brats_gli_2024_5fold_patient_grouped_v1`, `manifest_structure_sha256 = ce8c59dc...`, `in_channels = 4`, `out_channels = 5`, `label_schema_version = brats_gli_2024_5class_v1`, `baseline_full` (`23,628,677` parameters; strict `load_state_dict` passed), `config == run_metadata.config`, `outer_test_locked = True`, and all 196 state-dict tensors finite.
- **`best.pt` vs `last.pt`:** Both were saved at epoch index `9` (`global_step = 1180`, `best_selection_score = 0.4882817125`) with **`max_abs_weight_diff = 0.0`** (their SHA-256 hashes differ solely because `saved_at_utc` differs by `0.365 s`).
- **Immutability confirmed:** `verify_original_artifacts_unmodified_v2()` confirmed all **8 / 8** original recovered files remained byte-for-byte identical after review (`all_unmodified = True`).

---

## 2. Inference-Only Reproduction vs. Saved Kaggle Report

`best.pt` was loaded strictly in `eval()` + `torch.no_grad()` (`requires_grad = False`) on the local `ml_env_fixed` environment (`torch 2.5.1+cu118`, GTX 1650 Max-Q `4.0 GB`, AMP enabled) using an **image-only** validation loader (`build_eval_loader_v2(fold=0, partition="val", include_label=False)`), restoring predictions and softmax probabilities to native `182×218×182 LAS` (`1.0 mm` isotropic) NIfTI space before post-hoc scoring against `*-seg.nii` (`eval_seconds = 1445.0 s`).

### Numerical Comparison (`reproduction_comparison.json`)
- **Zero material discrepancies (`has_material_discrepancy = False`, `material_discrepancy_flags = []`).**
- **Selection score (`primary_macro_4.dice_all.patient_averaged.mean`):**
  - Saved (Kaggle T4, `torch 2.11.0+cu130`, AMP): **`0.4882817125`**
  - Reproduced (Local GTX 1650, `torch 2.5.1+cu118`, AMP): **`0.4882860238`**
  - Signed diff: **`+4.31 × 10⁻⁶`**
- **Per-patient summary rows (all 8 patients):** Exact match to 4 decimal places (`abs_diff = 0.0` for all 8 patients).
- **4-state scan counts (`both_present`, `both_empty`, `false_positive_empty_ref`, `false_negative_empty_pred`):** **100% identical (`diff = 0`) across all 6 regions**.
- **Case-level diffs (41 scans):** Max `|diff| = 1.17 × 10⁻⁴` (`BraTS-GLI-02608-103`), mean `|diff| = 1.68 × 10⁻⁵`; only 1–3 boundary voxels differed across ~295M native voxels (`ET empty-ref FP: 11,705 vs 11,704`; `TC: 13,221 vs 13,220`; `RC: 31,995 vs 31,998`; `NETC: exact 0.0 diff across every field`), attributable to cross-GPU/CUDA/PyTorch FP16 AMP rounding near argmax boundaries.

### Reproduced Inner-Validation Metrics (`n = 8` Patients / `41` Scans)

| Region | Group | Pt-Avg Dice (All) | Scan Dice (All) | Pt-Avg Dice (Present Ref) | Pt-Avg HD95 Defined (mm) | Both Present | Both Empty | FP Empty Ref | FN Present Ref | Empty-Ref Spec |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Primary Macro-4** | primary | **0.4883** | 0.5080 | **0.5740** | 40.29 | — | — | — | — | — |
| **ET** `{3}` | primary | 0.3829 | 0.4162 | 0.3573 | 52.31 | 32 | 1 | **8** | 0 | 0.111 |
| **TC** `{1,3}` | primary | 0.3851 | 0.4183 | 0.3595 | 52.35 | 32 | 1 | **8** | 0 | 0.111 |
| **WT** `{1,2,3}` | primary | 0.6796 | 0.7051 | 0.6796 | 36.77 | 41 | 0 | 0 | 0 | N/A |
| **RC** `{4}` | primary | 0.5055 | 0.4925 | 0.5779 | 42.19 | 36 | 0 | **5** | 0 | 0.000 |
| **NETC** `{1}` | auxiliary | 0.5161 | 0.4878 | **0.0000** | 35.71 | **3** | 20 | 4 | **14** | 0.833 |
| **SNFH** `{2}` | auxiliary | 0.6614 | 0.6883 | 0.6614 | 35.92 | 41 | 0 | 0 | 0 | N/A |

**Per-patient primary Macro-4 Dice (all scans, sorted ascending):**
`BraTS-GLI-02199` (`0.1587`, n=4) < `02092` (`0.3627`, n=5) < `02103` (`0.4151`, n=7) < `02247` (`0.4594`, n=4) < `02244` (`0.4881`, n=4) < `02609` (`0.5712`, n=4) < `02194` (`0.7147`, n=8) < `02608` (`0.7364`, n=5).

---

## 3. Measured Findings vs. Hypotheses

### 3.1 Measured Findings (Directly Observed in Reproduced Predictions & Overlays)
1. **Training had not converged at epoch 10:** Training CE loss fell steadily from `1.295` (epoch 1) to `0.645` (epoch 10), while training soft-Dice loss barely moved (`0.965 → 0.918`). Inner-validation Macro-4 Dice rose monotonically near the end (`0.4457 → 0.4625 → 0.4883` in epochs 8–10) just as `CosineAnnealingLR` decayed LR to `3.42 × 10⁻⁶`.
2. **All-state vs. present-reference divergence on `NETC`:** `NETC` all-state Dice reached `0.5161` solely because `20 / 24` NETC-absent scans were `both_empty` (`Dice = 1.0`). Across all **17 NETC-present scans** (`5,891` total reference voxels; median `255` voxels = `0.255 cm³`), overlap is literally **`0` voxels (`present-ref Dice = 0.0000`)**:
   - `14 / 17` scans predicted `0` NETC voxels (`FN`).
   - `3 / 17` scans (`BraTS-GLI-02194-103`, `02194-102`, `02608-103`) predicted `1` isolated NETC voxel each, `25.4 – 57.1 mm` away from the true NETC (`both_present`, `0` overlap, `Dice = 0.0`).
   - Reference `NETC` voxels were absorbed by **`ET` (`49.6%`, `2,920` vox)**, **`SNFH` (`27.3%`, `1,606` vox)**, **`RC` (`14.8%`, `869` vox)**, and **`BG` (`8.4%`, `496` vox)**.
   - Softmax `P(NETC)` inside reference NETC never reached argmax on a single voxel (mean per-scan `max P(NETC) = 0.072`; highest across all 17 scans was `0.193`).
   - All `1,532` predicted `NETC` voxels across the entire 41-scan set fell **100.0% on reference `BG`**, with `1,524 / 1,532` (`99.5%`) in patient `BraTS-GLI-02199` (`101/102/104`).
3. **Extracranial zero-air prediction halo (discovered visually in overlays):** Across **`35 / 41`** inner-validation scans, `best.pt` predicted nonzero foreground labels completely **outside the nonzero MRI brain mask** (`all 4 modalities == 0`, inside the rectangular foreground crop box). This collapsed patient `BraTS-GLI-02199`:
   - `BraTS-GLI-02199-101` (worst case, `Macro-4 = 0.062`): **`512,566` outside-brain voxels** (`337,963 SNFH`, `174,186 RC`, `372 ET`, `45 NETC`), inflating predicted `SNFH` from `13.93 → 424.42 cm³` and `RC` from `23.05 → 210.11 cm³`.
   - `BraTS-GLI-02199-102`: **`405,947` outside-brain voxels** (`282,597 SNFH`, `123,307 RC`).
   - `BraTS-GLI-02199-103`: **`43,643` outside-brain voxels**.
4. **ET-absent false positives (`8 / 9` scans; `11,705` total FP voxels; `98.3%` on `BG`, `1.6%` on `SNFH`, `0.15%` on `RC`):** Two distinct visual patterns:
   - Extracranial/cortical noise on `BraTS-GLI-02199-101/102/103` (`9,917 / 11,705 = 84.7%` of all ET-absent FP voxels; `16 – 174` components).
   - Focal cortical/meningeal/surgical-margin hyperintense spots on otherwise well-segmented scans (`BraTS-GLI-02092-103/104/105`, `02244-102`, `02247-102`: `165 – 723` voxels = `0.17 – 0.72 cm³`, `1 – 7` components, `max P(ET) = 0.65 – 0.99`).
5. **RC-absent false positives (`5 / 5` scans; `31,995` total FP voxels; `97.4%` on `BG`, `1.1%` on `NETC`, `0.9%` on `ET`, `0.6%` on `SNFH`):**
   - `4 / 5` RC-absent scans are all 4 visits of **`BraTS-GLI-02609` (`101–104`)** (`4.85 – 9.88 cm³` FP-RC each; dominant single component `3,600 – 9,498` voxels; `max P(RC) = 0.94 – 0.99`). Overlays show the model confidently segmenting the **CSF-filled posterior/temporal horn of the lateral ventricle** adjacent to the enhancing tumor as a resection cavity.
   - The 5th scan (`BraTS-GLI-02103-105`) had `2,420` FP-RC voxels (`2.42 cm³`, largest component `1,369` vox).
6. **Global over-prediction bias on larger compartments:** Across all 41 scans, predicted-to-reference total volume ratios are `SNFH = 1.69×`, `RC = 1.82×`, `ET = 1.27×`, vs `NETC = 0.26×` (entirely disjoint).

### 3.2 Hypotheses (Distinguished from Measured Facts — Untested Until Next Experiments)
- **H1 (Under-training & LR budget):** 1,180 updates (`10` epochs) with `AdamW lr = 1e-4` and cosine decay to `1e-6` is far too short for a `23.6M`-parameter 3D Attention U-Net; training soft-Dice remained `~0.92` and val Dice was still climbing sharply at epoch 10.
- **H2 (`BatchNorm3d` + `batch_size = 1` instability in zero-air corners):** MONAI `AttentionUnet` uses `BatchNorm` by default. At `batch_size = 1` with foreground-biased training patches, `eval()` BatchNorm running statistics may diverge sharply when sliding-window inference evaluates air-dominated corner patches inside the foreground crop box — potentially explaining the rectangular zero-air halo on `BraTS-GLI-02199` and `35/41` scans.
- **H3 (Extreme `NETC` class rarity + per-sample Dice gradient collapse):** `NETC` is tiny (`0.002 – 1.12 cm³`, only `0.19%` of total foreground volume across inner-val scans) and sits inside `ET`/`RC` boundaries; equal-weighted per-sample soft-Dice + unweighted CE at low step count lets `ET`/`SNFH`/`RC` dominate early gradients before `NETC` separates.
- **H4 (Anatomical CSF ambiguity for `RC`):** Without broader multi-epoch training context (or larger receptive field / full-brain context), CSF-filled ventricles adjacent to enhancing lesions resemble fluid-filled resection cavities (`RC`) on post-treatment MRI.

---

## 4. Unresolved Questions & Proposed Next Experiments (For Review Before Any New Training)

### Unresolved Questions
1. Why did the extracranial zero-air halo blow up specifically on `BraTS-GLI-02199-101/102` (`>400k` voxels) compared to `<7k` voxels on other scans — is it driven by `BatchNorm3d` running stats at `batch_size=1`, by `02199`'s crop-box air fraction, or by an intensity/histogram outlier in `t1n/t2w`?
2. Does longer training alone (`50–100` epochs, e.g., `lr=3e-4` or `1e-3` with warmup + cosine) recover `NETC` and suppress ventricular `RC` / focal `ET` false positives, or is class-aware loss / region-based supervision required?
3. Should non-brain zero-MRI voxels (`all 4 modalities == 0`) remain supervised only by the network, or be investigated as an explicit architectural/normalization fix (`InstanceNorm3d` / `GroupNorm`) rather than ad-hoc postprocessing?

### Proposed Next Experiments (Strictly Ordered, One Variable Group at a Time, Outer Test Still Locked)
1. **Experiment A — Normalization & Air-Halo Ablation (`InstanceNorm3d` vs `BatchNorm3d` at `batch_size=1`):** Controlled Fold 0 run testing `InstanceNorm3d` (standard nnU-Net practice for 3D `batch_size=1`–`2`) with identical 10-epoch pilot budget first, measuring whether the `BraTS-GLI-02199` zero-air halo and `35/41` outside-brain FPs disappear cleanly.
2. **Experiment B — Convergence Budget Run (Fold 0, `50–100` epochs, higher initial LR e.g. `3e-4` with cosine schedule, separate `run_dir`):** Measure whether soft-Dice loss drops substantially below `0.92`, whether `NETC` present-ref Dice becomes non-zero, and whether ventricular `RC` FPs on `BraTS-GLI-02609` and cortical `ET` FPs shrink naturally with convergence.
3. **Experiment C — Region/Class-Aware Loss & Sampling Refinement (only if `NETC` still lags after Experiment B):** Test BraTS composite-region supervision (`ET, TC, WT, RC` + `NETC` auxiliary) or batch-level Dice (`dice_mode="batch"` / `grad_accum_steps=2`–`4`) to stabilize rare-class `NETC` gradients and reduce empty-class false positives.

---

## 5. Verification, Code & Private Evidence Locations

- **Reusable code:** `src/cranovision/training/pilot_review_v2.py`
- **Clean review notebook:** `research/training/milestone3b_fold0_pilot_review.ipynb`
- **Preserved M3A Cell 8 fix:** `research/training/milestone3a_fold0_pilot_colab_kaggle.ipynb` (`import numpy as np` added in Cell 8 `m3a-16`)
- **Regression tests:** `tests/test_pilot_review_v2.py` (**4 / 4 PASSED**), including direct execution of Milestone 3A's Cell 8 visualization branch in a clean namespace without pre-imported `np` on a small synthetic fixture.
- **Fresh-kernel execution:** `milestone3b_fold0_pilot_review.ipynb` executed cleanly end-to-end in `ml_env_fixed` (`1475.9 s`), visually inspected across all 4 summary/diagnostic plots and all 9 triplanar overlays.
- **Private review outputs (ignored by Git):** `outputs/m3b_fold0_review/`
  - Executed notebook: `outputs/m3b_fold0_review/milestone3b_executed_fresh_kernel.ipynb`
  - Reports: `artifact_verification.json`, `reproduced_val_review.json`, `reproduction_comparison.json`, `weakness_analysis.json`, `overlay_manifest.json`, `post_review_integrity.json`
  - Predictions: `outputs/m3b_fold0_review/predictions/<case_id>_pred_native.nii.gz` (41 Fold 0 inner-val scans)
  - Summary figures: `outputs/m3b_fold0_review/figures/m3b_learning_curves.png`, `m3b_all_vs_present_dice.png`, `m3b_patient_breakdown.png`, `m3b_failure_diagnostics.png`
  - Triplanar overlays (9 deterministic cases): `outputs/m3b_fold0_review/figures/overlays/01_*.png` through `09_*.png`
