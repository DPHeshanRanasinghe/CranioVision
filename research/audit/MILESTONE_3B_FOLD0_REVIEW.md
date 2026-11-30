# Milestone 3B — Review-Only Analysis of Fold 0 Attention U-Net Pilot

**Status:** Complete, read-only scientific and engineering review (including the inference-only zero-background diagnostic extension) of the completed Milestone 3A Fold 0 Attention U-Net development pilot (`baseline_full`, 10 epochs / 1,180 updates, trained on Kaggle from commit `0c01939f455c95ba7e19b42e66233a332769caa5`). **No new training, fine-tuning, threshold adjustment, prediction masking, or postprocessing was performed. Outer-test predictions (`8` patients / `41` scans) remain strictly locked.**

**Scientific Framing:**
- **Dice measures spatial voxel overlap (`0` to `1`), not clinical diagnostic accuracy.**
- **Inner-validation results (`8` patients / `41` scans) reflect checkpoint-selection holdout behavior for a 10-epoch development pilot — NOT unbiased outer-test performance.**
- **Operational zero-signal mask definition:** Throughout this review, the **all-four-modality-zero MRI mask** is defined operationally as `(t1n == 0) & (t1c == 0) & (t2w == 0) & (t2f == 0)` in native NIfTI space. It is **not** a clinically verified brain mask (skull-stripped zero-signal regions can include extracranial background as well as any zero-valued internal or artifact voxels).
- **Anatomical qualification:** Visual comments derived from T1c overlays (e.g., similarity to ventricular CSF or cortical/surgical-margin hyperintensity) are observational visual impressions, not neuroradiologist-adjudicated clinical diagnoses.

---

## 1. Read-Only Artifact & Checkpoint Verification

Verified via `verify_recovered_pilot_artifacts_v2()` against `outputs/m3a_kaggle_recovered/download_verification.json` (`dpheshanranasinghe/milestone3a-fold0-pilot-colab-kaggle/2`), `run_metadata.json`, `best_val_summary.json`, `epoch_history.json`, and the approved manifest (`data/splits/brats_gli_2024_5fold_patient_grouped_v1.json`):

- **Download integrity:** All **8 / 8** recovered files matched exact byte sizes and SHA-256 digests.
- **Provenance & architecture:** Both `best.pt` and `last.pt` matched `checkpoint_schema_version = cranovision_ckpt_v2.0.0`, `git_commit = 0c01939f455c95ba7e19b42e66233a332769caa5` (`git_is_dirty = False`), `combined_source_sha256 = 925bc4ed...`, `manifest_id = brats_gli_2024_5fold_patient_grouped_v1`, `manifest_structure_sha256 = ce8c59dc...`, `in_channels = 4`, `out_channels = 5`, `label_schema_version = brats_gli_2024_5class_v1`, `baseline_full` (`23,628,677` parameters; strict `load_state_dict` passed), `config == run_metadata.config`, `outer_test_locked = True`, and all 196 state-dict tensors finite.
- **`best.pt` vs `last.pt`:** Both were saved at epoch index `9` (`global_step = 1180`, `best_selection_score = 0.4882817125`) with **`max_abs_weight_diff = 0.0`** (their SHA-256 digests differ solely because `saved_at_utc` differs by `0.365 s`).
- **Immutability confirmed:** `verify_original_artifacts_unmodified_v2()` confirmed all **8 / 8** original recovered files remained byte-for-byte identical after both the main review and the diagnostic extension (`all_unmodified = True`).

---

## 2. Inference-Only Reproduction vs. Saved Kaggle Report

`best.pt` was loaded strictly in `eval()` + `torch.no_grad()` (`requires_grad = False`, all `18` dropout layers disabled) on the local `ml_env_fixed` environment (`torch 2.5.1+cu118`, GTX 1650 Max-Q `4.0 GB`, AMP enabled) using an **image-only** validation loader (`build_eval_loader_v2(fold=0, partition="val", include_label=False)`), restoring predictions and softmax probabilities to native `182×218×182 LAS` (`1.0 mm` isotropic) NIfTI space before post-hoc scoring against `*-seg.nii` (`eval_seconds = 1445.0 s`).

### Numerical Comparison (`reproduction_comparison.json`)
- **Zero material discrepancies (`has_material_discrepancy = False`, `material_discrepancy_flags = []`).**
- **Selection score (`primary_macro_4.dice_all.patient_averaged.mean`):**
  - Saved (Kaggle T4, `torch 2.11.0+cu130`, AMP): **`0.4882817125`**
  - Reproduced (Local GTX 1650, `torch 2.5.1+cu118`, AMP): **`0.4882860238`**
  - Signed diff: **`+4.31 × 10⁻⁶`**
- **Per-patient summary rows (all 8 patients):** Exact match to 4 decimal places (`abs_diff = 0.0` for all 8 patients).
- **4-state scan counts (`both_present`, `both_empty`, `false_positive_empty_ref`, `false_negative_empty_pred`):** **100% identical (`diff = 0`) across all 6 regions**.
- **Measured metric and empty-reference count differences:**
  - Case-level `primary_macro_4_dice_all` across all 41 scans: max `|diff| = 1.17 × 10⁻⁴` (`BraTS-GLI-02608-103`), mean `|diff| = 1.68 × 10⁻⁵`.
  - Per-region `patient_avg_dice_all` `|diff|`: `ET = 3.64e-6`, `TC = 3.38e-6`, `WT = 1.98e-6`, `RC = 1.22e-5`, `NETC = 0.0`, `SNFH = 1.01e-6`.
  - Empty-reference total FP voxel count diffs (only empty-reference totals are recorded in `best_val_summary.json`): `ET: 11,705 vs 11,704 (+1)`, `TC: 13,221 vs 13,220 (+1)`, `RC: 31,995 vs 31,998 (-3)`, `NETC: 1,529 vs 1,529 (0)`.
  - **Direct voxelwise comparison scope note:** Original Kaggle prediction NIfTI volumes were not saved and are unavailable, so a direct voxelwise difference across all 41 full volumes cannot be measured. The measured small metric/count differences are consistent with cross-GPU/CUDA/PyTorch AMP rounding (`Tesla T4 torch 2.11+cu130` vs `GTX 1650 torch 2.5.1+cu118`).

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

### 3.1 Measured Core Pilot Findings (`weakness_analysis.json`)
1. **10-epoch training trajectory:** Training CE loss fell from `1.295` (epoch 1) to `0.645` (epoch 10), while training soft-Dice loss moved from `0.965` to `0.918`. Inner-validation Macro-4 Dice increased across the final three epochs (`0.4457 → 0.4625 → 0.4883`) while `CosineAnnealingLR` decayed LR to `3.42 × 10⁻⁶`.
2. **All-state vs. present-reference divergence on `NETC`:** `NETC` all-state Dice reached `0.5161` solely because `20 / 24` NETC-absent scans were `both_empty` (`Dice = 1.0`). Across all **17 NETC-present scans** (`5,891` total reference voxels; median `255` voxels = `0.255 cm³`), overlap is **`0` voxels (`present-ref Dice = 0.0000`)**:
   - `14 / 17` scans predicted `0` NETC voxels (`FN`).
   - `3 / 17` scans (`BraTS-GLI-02194-103`, `02194-102`, `02608-103`) predicted `1` isolated NETC voxel each, `25.4 – 57.1 mm` from the reference NETC (`both_present`, `0` overlap, `Dice = 0.0`).
   - Reference `NETC` voxels were predicted as **`ET` (`49.6%`, `2,920` vox)**, **`SNFH` (`27.3%`, `1,606` vox)**, **`RC` (`14.8%`, `869` vox)**, and **`BG` (`8.4%`, `496` vox)**.
   - Mean per-scan `max P(NETC)` inside reference NETC was **`0.072`** (highest across all 17 scans: `0.193`).
   - All `1,532` predicted `NETC` voxels across the 41 scans fell **100.0% on reference `BG`**, with `1,524 / 1,532` (`99.5%`) in patient `BraTS-GLI-02199` (`101/102/104`).
3. **ET-absent false positives (`8 / 9` scans; `11,705` total FP voxels; `98.3%` on `BG`, `1.6%` on `SNFH`, `0.15%` on `RC`):**
   - `BraTS-GLI-02199-101/102/103` account for `9,917 / 11,705` (`84.7%`) of all ET-absent FP voxels (`16 – 174` components).
   - The remaining 5 ET-absent FP scans (`BraTS-GLI-02092-103/104/105`, `02244-102`, `02247-102`) contain smaller focal predictions (`165 – 723` voxels = `0.17 – 0.72 cm³`, `1 – 7` components, `max P(ET) = 0.65 – 0.99`), visually consistent on T1c overlays with focal cortical, meningeal, or surgical-margin hyperintensity.
4. **RC-absent false positives (`5 / 5` scans; `31,995` total FP voxels; `97.4%` on `BG`, `1.1%` on `NETC`, `0.9%` on `ET`, `0.6%` on `SNFH`):**
   - `4 / 5` RC-absent scans are all 4 visits of `BraTS-GLI-02609` (`101–104`; `4.85 – 9.88 cm³` FP-RC each; dominant single component `3,600 – 9,498` voxels; `max P(RC) = 0.94 – 0.99`), where T1c overlays are visually consistent with predicting `RC` over the CSF-filled posterior/temporal horn of the lateral ventricle adjacent to the enhancing lesion.
   - The 5th scan (`BraTS-GLI-02103-105`) had `2,420` FP-RC voxels (`2.42 cm³`, largest component `1,369` vox).
5. **Global predicted-to-reference volume ratios across 41 scans:** `SNFH = 1.69×`, `RC = 1.82×`, `ET = 1.27×`, `NETC = 0.26×` (0 overlap).

### 3.2 Measured Zero-Background Diagnostic Extension Findings (`zero_background_audit.json`, `batchnorm_and_zero_probe.json`, `zero_background_trace.json`)
1. **All-41 inner-validation scan audit (all-four-modality-zero MRI region):**
   - **`35 / 41`** scans have `> 0` foreground voxels predicted inside all-four-zero MRI voxels; **`6 / 41`** are completely unaffected (`0` voxels: `02103-103/104/105/106`, `02609-102/104`); **`0 / 41`** have any predicted foreground outside the foreground crop bounding box.
   - Severe concentration in patient `BraTS-GLI-02199`: `02199-101` (`512,566` vox = `80.0%` of all predicted foreground), `02199-102` (`405,947` vox = `74.7%`), `02199-103` (`43,643` vox = `26.0%`), compared to `≤ 6,876` voxels on every other scan.
2. **End-to-end pipeline trace (`02199-101`, `02199-102` vs. unaffected `02103-103`, `02609-104`):**
   - **Preprocessing (orientation, crop, foreground z-score, padding):** Clean on all traced cases (`fg_mean = 0.0`, `fg_std = 1.0`, `all_four_zero_max_abs = 0.0`, no negative raw MRI values, comparable `p01/p50/p99` and `crop_all_four_zero_frac` across affected `0.588–0.590` and unaffected `0.547–0.585` scans).
   - **Origin is strictly inside individual `128³` network windows BEFORE blending:**
     - On `BraTS-GLI-02199-101`: **`512,566 / 512,566` (`100.0%`)** of post-blend all-four-zero foreground predictions already existed in `≥ 1` raw network window; **`0`** were introduced only by Gaussian overlap blending.
     - On `BraTS-GLI-02199-102`: **`405,947 / 405,947` (`100.0%`)** already existed in `≥ 1` raw network window; **`0`** were introduced only by blending.
     - **Posterior vs. anterior window split (measured):** On `02199-101`, the 4 posterior windows (`sy = 0`: `win[0,1,4,5]`, containing **`0`** post-hoc reference lesion voxels) each predicted **`247,548 – 286,222`** in-crop all-four-zero foreground voxels (`412,604 – 423,528` including padding), whereas the 4 anterior windows (`sy = 64`: `win[2,3,6,7]`, containing `36,730 – 36,984` ref lesion voxels) predicted only `582 – 647` (`RC` only). On `02199-102`, the 4 posterior windows (`1,281` ref lesion voxels) predicted **`185,238 – 260,052`** in-crop all-four-zero voxels vs. `1,524 – 1,722` in the 4 anterior windows (`41,951 – 42,531` ref voxels). By contrast, every window of unaffected `02103-103` (`96k–105k` ref voxels/window) and `02609-104` (`35.5k–36.7k` ref voxels/window) predicted **`0`** all-four-zero voxels.
     - **Single-voxel coordinate trace (`BraTS-GLI-02199-101`, `native_xyz = [86, 76, 9]` → `pp_xyz = [83, 66, 12]`, raw & preprocessed `[0, 0, 0, 0]`):** Posterior windows `win[0]` & `win[4]` output `BG = -4.55 / -4.26, SNFH = +5.28 / +5.00` (`→ SNFH`), whereas anterior windows `win[2]` & `win[6]` at the **exact same voxel** output `BG = +1.08 / +1.05, SNFH = +0.14 / +0.17` (`→ BG`). Gaussian blending weights the centered posterior windows higher (`post_blend P(SNFH) = 0.988`), and `restore_label_to_native_nifti` preserves exact foreground counts (`640,433 == 640,433` on `02199-101`; `exact_count_preserved = True` on all traced cases).
3. **`BatchNorm3d` inspection, pure-zero `128³` probe, and exploratory BN batch-stat diagnostic (read-only, all 18 Dropout layers disabled):**
   - All parameters and buffers are finite (`all_parameters_finite = True`, `all_buffers_finite = True`). Across all `26` `BatchNorm3d` layers (`num_batches_tracked = 1180`), `running_var` lies in `[1.40 × 10⁻², 28.61]` (`0` near-zero variances `< 10⁻⁴`) and `max |running_mean| = 2.29`.
   - **Pure all-zeros `128³` input probe in standard `eval()` mode:** Even with `0.0` at every voxel of all 4 channels, `best.pt` outputs finite logits predicting **`661,052` foreground voxels (`31.5%` of the cube)** in AMP (`478,434 SNFH`, `138,394 RC`, `31,752 NETC`, `12,472 ET`; mean logits `[BG=+0.259, NETC=-0.232, SNFH=+0.004, ET=-0.724, RC=-0.096]`), and **`664,393` (`31.7%`)** in FP32 — proving this is not an AMP-only artifact.
   - **Exploratory inference-time BN batch-stat diagnostic (`Dropout` strictly OFF, `momentum = 0.0`, original model weights & buffers verified bit-identical; NOT a valid trained normalization ablation):** Evaluating `BatchNorm3d` with per-window batch statistics reduced all-four-zero in-crop predictions on `02199-101` (`512,566 → 6,068`) and `02199-102` (`405,947 → 7,532`), kept `02103-103` (`0 → 0`) and `02609-104` (`0 → 0`) at zero, and slightly increased `02609-102` (`0 → 281` in initial exploration) — indicating sensitivity to `BatchNorm3d` running-vs-window activation statistics, not a deployable inference patch.

### 3.3 Hypotheses (Explicitly Distinguished from Measured Facts — Untested Until Controlled Training)
- **H1 (Normalization & `batch_size = 1` / foreground-sampling distribution shift):** MONAI `AttentionUnet`'s default `BatchNorm3d` trained at `batch_size = 1` with `67%` foreground-centered patches may accumulate running statistics poorly matched to lesion-free or all-zero-dominated sliding windows during `eval()` inference, driving spurious foreground activations on zero-valued regions (consistent with, but not yet proven as the sole cause by, the pure-zero probe and exploratory BN diagnostic).
- **H2 (Optimization budget & schedule):** Continuing training beyond 10 epochs / 1,180 updates (with a higher initial learning rate or longer cosine horizon) is hypothesized to reduce training soft-Dice loss below `0.918`, improve boundary calibration, and potentially recover `NETC` or suppress false positives — this remains untested.
- **H3 (Rare-class `NETC` loss dynamics):** `NETC` comprises only `0.19%` of inner-validation foreground voxels (`5,891` vox across 17 scans); per-sample uniform soft-Dice + unweighted CE may under-drive `NETC` separation relative to larger compartments (`SNFH`, `RC`, `ET`).
- **H4 (Anatomical CSF ambiguity for `RC`):** Distinguishing fluid-filled resection cavities (`RC`) from adjacent CSF-filled lateral ventricles on post-treatment scans may require fuller convergence and/or wider spatial context.

---

## 4. Proposed Controlled Next Experiment (For Review — No Training Launched)

**Primary Proposed Experiment — Controlled Fold 0 Normalization Ablation (10 Epochs, Identical Budget, Separate `run_dir`, Outer Test Locked):**
- **Single controlled change:** Replace `BatchNorm3d` with `InstanceNorm3d` (affine=True) in `baseline_full` Attention U-Net (matching standard nnU-Net practice for 3D `batch_size = 1` segmentation), holding **everything else identical** to Milestone 3A (`10` epochs, `128³` patches, `batch_size = 1`, `AdamW lr = 1e-4`, `CosineAnnealingLR`, identical seed, manifest, preprocessing, sampling, augmentation, and Dice+CE loss).
- **Primary diagnostic readouts on Fold 0 inner validation (`8` patients / `41` scans):**
  1. All-four-zero MRI false-positive voxel count across all 41 scans (especially `BraTS-GLI-02199-101/102`) and pure-zero `128³` probe foreground fraction.
  2. Patient-averaged `primary_macro_4.dice_all` and `dice_present_ref` compared directly against the Milestone 3A `BatchNorm3d` baseline (`0.4883` / `0.5740`).
- **Follow-up staged experiments (only after reviewing Normalization Ablation results):**
  - **Stage 2 (Convergence budget):** Longer Fold 0 run (`50–100` epochs, higher initial LR e.g. `3e-4` with warmup + cosine) using the winning normalization layer in a separate `run_dir`.
  - **Stage 3 (Loss formulation, only if `NETC` present-ref Dice still lags after Stage 2):** Clearly distinguish two separate mechanisms before testing:
    - *Gradient accumulation* (`grad_accum_steps = K` with `batch_size = 1`) averages **per-sample** soft-Dice gradients across `K` micro-batches (smoother optimizer steps, unchanged per-sample Dice denominator).
    - *Multi-sample joint / batch-level Dice* (`dice_mode = "batch"` with `batch_size ≥ 2` in a single forward pass) pools intersection and union voxels across multiple scans before dividing (directly altering the Dice denominator on absent-class patches, which requires VRAM feasibility or composite-region supervision).

---

## 5. Verification, Code & Private Evidence Locations

- **Reusable code:** `src/cranovision/training/pilot_review_v2.py`
- **Clean review notebook:** `research/training/milestone3b_fold0_pilot_review.ipynb` (`17` cells, output-free, including Section 7 diagnostic extension)
- **Preserved M3A Cell 8 fix:** `research/training/milestone3a_fold0_pilot_colab_kaggle.ipynb` (`import numpy as np` in Cell 8 `m3a-16`)
- **Regression tests:** `tests/test_pilot_review_v2.py` (**5 / 5 PASSED**), covering recovered-artifact verification, outer-test lock, full synthetic review + plots, direct execution of Milestone 3A Cell 8, and the zero-background / BatchNorm / buffer-immutability / dropout-off diagnostic extension.
- **Private evidence (ignored by Git):** `outputs/m3b_fold0_review/`
  - Executed notebook: `outputs/m3b_fold0_review/milestone3b_executed_fresh_kernel.ipynb`
  - JSON reports: `artifact_verification.json`, `reproduced_val_review.json`, `reproduction_comparison.json`, `weakness_analysis.json`, `overlay_manifest.json`, `zero_background_audit.json`, `batchnorm_and_zero_probe.json`, `zero_background_trace.json`, `post_review_integrity.json`
  - Predictions: `outputs/m3b_fold0_review/predictions/<case_id>_pred_native.nii.gz` (41 inner-val scans)
  - Figures: `m3b_learning_curves.png`, `m3b_all_vs_present_dice.png`, `m3b_patient_breakdown.png`, `m3b_failure_diagnostics.png`, `m3b_zero_background_diagnostic.png`, and `figures/overlays/01_*.png`–`09_*.png`
