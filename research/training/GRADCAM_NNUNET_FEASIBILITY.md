# Corrected 5-Class Grad-CAM Feasibility Study — Frozen nnU-Net v2 (50-Epoch Fold 0 Pilot, `3d_fullres`)

> **Scope & Epistemic Boundary**  
> This report evaluates **technical sanity and sensitivity checks ONLY** (`C1–C8`, predeclared in `research/training/GRADCAM_MULTIMODEL_ACCEPTANCE_CRITERIA.md`) for corrected 5-class 3D Grad-CAM applied strictly to the frozen 50-epoch Fold 0 nnU-Net v2 pilot (`nnUNetTrainer_50epochs_SaveEveryEpoch__nnUNetPlans__3d_fullres`, `fold_0/checkpoint_best.pth`, `nnunetv2==2.6.4`). All experiments use the **5 predeclared Fold 0 inner-validation scans only** (`data/splits/brats_gli_2024_5fold_patient_grouped_v1.json`); the **41-scan / 8-patient outer-test partition remains strictly locked and untouched**. Passing `C1–C8` supports ONLY an **opt-in, asynchronous, explicitly experimental nnU-Net v2-only viewer overlay**; clinical validity, diagnostic faithfulness, radiologist utility, and external generalization remain open.

---

## 1. Executive Summary & Per-Model Verdict

### Per-Model Verdict: **`CONDITIONAL GO`** *(Experimental, Opt-In, Asynchronous, Cached-Prediction nnU-Net v2-Only Viewer Control — `8/8` Predeclared Criteria `C1–C8` Passed; **NO-GO** for Synchronous Blocking CPU UX or Default-On Display)*

| # | Predeclared Criterion | Measured nnU-Net v2 Result (`decoder.stages.4`) | Threshold | Gate |
| :---: | :--- | :--- | :--- | :---: |
| **C1** | **Decoder Layer Dry-Run Verification** | 6 candidate layers (`decoder.stages.{4,3,2}` post-IN vs. pre-IN `.convs.1.conv`) + 4-class focal check verified on real `[160, 160, 128]` patch (`BraTS-GLI-02194-103`). Pre-IN `.convs.1.conv` collapses (`gap/g = 7.37e-7` to `1.11e-3`). Selected **`decoder.stages.4`** `(1, 32, 160, 160, 128)` is finite, non-collapsed (`gap/g = 2.75–6.06`), `raw_max >= 1.54e-3`, `SBR >= 3.00` across all 4 foreground classes. | Finite `(1, C, d, h, w)`, no IN-GAP collapse, `raw_max > 1e-8` across foreground classes | **PASS** |
| **C2** | **Native-Space Geometry & Finiteness** | `15/15` outputs finite, strictly in `[0, 1]`, native shape `(182, 218, 182)`, `affine_max_diff = 0.0` (`reorient_roundtrip_affine_diff = 0.0`), `axcodes = LAS`, `outside_brain_mass = 0.0`. `12/12` present targets `status = "ok"` (`raw_max >= 1.525e-3`). | `15/15` finite `[0, 1]`, `(182, 218, 182)`, `LAS`, `affine <= 1e-5`, `0.0` outside brain; `12/12` nontrivial | **PASS** |
| **C3** | **Strict Absent-Target & Uninformative Guards** | `3/3` predicted-absent targets (`02092-103 ET`, `02092-103 NETC`, `02247-104 ET`) return `status = "target_absent"`, all-zero native heatmaps (`0.011–0.017 s`), and explicit reason without fabricating attribution. `0` uninformative failures on present targets; `uninformative` guard verified in unit tests. | `3/3` absent clean zero; uninformative guard active | **PASS** |
| **C4** | **Repeatability & Weight Immutability** | `12/12` present CPU evaluations bit-for-bit identical across Run 1 vs. Run 2 (`max_abs_diff = 0.0`, `min Pearson r = 1.0000`). Parameter SHA-256 (`7cee1147...49489c3`) bit-identical before vs. after; `0` leftover hooks; `eval()` mode restored. | `12/12` `max_abs_diff <= 1e-5`, `r >= 0.9999`; `0` weight drift; hooks & `eval()` clean | **PASS** |
| **C5** | **Target-Class Sensitivity** | Across all `11` within-scan pairs: mean `Pearson r = +0.0150` (`Spearman ρ = +0.0724`), mean peak displacement **`30.85 mm`**. All `5/5` anatomically separated pairs (`ET vs RC`, `SNFH vs RC`) have `r` in `-0.2372 to +0.2855` (`< 0.50`) and peak displacement `21.47–64.85 mm` (`> 5.0 mm`). | `11` pairs mean `r < 0.70`; separated pairs `r < 0.50` & disp `> 5.0 mm` | **PASS** |
| **C6** | **Parameter Randomization (Adebayo, Fixed $\Omega_c$)** | Seed `20260511`, holding original saved nnU-Net support $\Omega_c$ fixed: full-model cascading randomization (`54` modules) yields mean **`Pearson r = 0.0923`** (range `-0.0405` to `+0.3228`, max `< 0.65`); top-decoder cascade (`5` modules) yields mean `r = 0.0452`. | Full-model cascade mean `r < 0.50`, every case `r < 0.65` | **PASS** |
| **C7** | **Perturbation Deletion vs. 3-Seed Random (Fixed $\Omega_c$)** | Budget `(5%, 10%, 20%, 30%, 50%)`, 4-channel zeroing inside active-patch brain foreground, seeds `[20260501, 20260502, 20260503]`: Grad-CAM beats random on **`12/12`** present evaluations in **both** `AOPC_prob` (`0.8709` vs. `0.0488`, mean **`ΔAOPC_prob = +0.8221`**) and `AOPC_logit` (`18.163` vs. `0.488`, mean **`ΔAOPC_logit = +17.676`**). | `>= 11/12` beat random in both `AOPC_prob` & `AOPC_logit`; mean `ΔAOPC_prob >= +0.10` | **PASS** |
| **C8** | **Asynchronous Workstation Practicality (CPU)** | Reusing saved native prediction on local CPU (`4` PyTorch threads, zero OOM): warm Grad-CAM-only **median `69.05 s`** (Run 2: `68.38 s`), **max `86.17 s`** (Run 2: `85.20 s`), mean `67.58 s`, range `34.59–86.17 s` (`12/12 <= 120 s` and `12/12 <= 180 s`; preprocessing adds `1.76–2.57 s`). | Warm CPU median `<= 120 s` and max `<= 180 s`, no OOM | **PASS** |

- **Mandatory UI Integration Conditions (per Section 4 of `GRADCAM_MULTIMODEL_ACCEPTANCE_CRITERIA.md`)**:
  1. **Opt-in, asynchronous, cached-prediction execution only** (background worker with progress/status; never block synchronous HTTP or display by default).
  2. **Strict cross-model isolation**: Switching models MUST immediately clear previous Grad-CAM overlay/state so nnU-Net v2's heatmap is never shown on another model's mask (and vice versa).
  3. **Transparent provenance banner**: Display **Model (`nnU-Net v2 · 50-epoch Fold 0 pilot`)**, **Target class**, **Target layer (`decoder.stages.4`)**, **Single-view unflipped note**, and **Experimental / non-clinical status**, and suppress the overlay cleanly on `target_absent` or `uninformative`.

---

## 2. Frozen Model Provenance, Pipeline Preservation & Mirror-TTA Disclosure

### 2.1 Verified Frozen Artifacts
| Item | Verified Value |
|---|---|
| Package pin | `nnunetv2==2.6.4` (verified programmatically at load time) |
| Model folder | `nnUNetTrainer_50epochs_SaveEveryEpoch__nnUNetPlans__3d_fullres` (Fold 0, `checkpoint_best.pth`; `best == final` bit-identical) |
| `fold_0/checkpoint_best.pth` SHA-256 | `db920fce0a5570266c49a2a0d3a58f59c84447c421347bffd95477ff476d3b80` (verified) |
| `dataset.json` SHA-256 | `21d2fd8aae899b43342c7f9b3573b35ec368564f1ddbc897805904c635186c98` (verified) |
| `plans.json` SHA-256 | `0f82bdaf2fe7128c042cdcdf0dd07a8347e2014193583e6d02ea22b974a6c7f4` (verified) |
| Architecture | `dynamic_network_architectures.architectures.unet.PlainConvUNet` (6 stages, features `[32, 64, 128, 256, 320, 320]`, `Conv3d -> InstanceNorm3d(affine=True) -> LeakyReLU(inplace=True)`, `deep_supervision=False`, `eval()` mode) |
| Saved prediction support source | `fold_0/validation/<case_id>.nii` (nnU-Net v2's own saved predictions; ground-truth labels NEVER loaded) |
| Split manifest & partition | `brats_gli_2024_5fold_patient_grouped_v1` — **Fold 0 inner validation ONLY** (5 scans / 5 distinct patients; 0 outer-test scans touched) |
| Hardware & precision | Official Grad-CAM timing & repeatability strictly on **local CPU FP32 (`torch.set_num_threads(4)`)**; auxiliary Adebayo & perturbation deletion forward passes on NVIDIA GTX 1650 (`4 GB` VRAM, CUDA FP16 autocast matching nnU-Net's official CUDA inference precision, peak `1.75 GB` VRAM, CPU accumulation, automatic CPU FP32 fallback on OOM; `0` OOM fallbacks occurred) |

### 2.2 Exact nnU-Net v2 Pipeline Preservation & Single-View vs. Mirror-TTA Disclosure
1. **Exact image-only preprocessing**: Reads the 4 BraTS-GLI modalities `(t1n, t1c, t2w, t2f)` via `NibabelIOWithReorient` (reorienting to canonical RAS and transposing `(2, 1, 0)`), then executes `DefaultPreprocessor(verbose=False).run_case_npy(data, None, ...)` using the frozen `plans_manager` and `configuration_manager` (`transpose_forward=[0,1,2]`, nonzero bounding-box crop `bbox_used_for_cropping`, per-channel foreground z-score normalization, target spacing `[1.0, 1.0, 1.0]`).
2. **Saved prediction alignment**: Verifies native shape `(182, 218, 182)`, affine (`atol=1e-5, rtol=0`), and raw label validity `{0..4}` against the raw MRI, reads nnU-Net's own saved prediction via `NibabelIOWithReorient.read_seg`, and maps it onto the exact preprocessed grid using `transpose_forward` + `bbox_used_for_cropping` (+ `resampling_fn_seg` if spacing differs). Across all 5 BraTS cases, aligned foreground counts match native counts identically (`0` voxel loss).
3. **Sliding-window Grad-CAM & native restoration**:
   - Uses nnU-Net's exact `pad_nd_image` (`patch_size=(160, 160, 128)`), `compute_steps_for_sliding_window(..., tile_step_size=0.5)`, and `compute_gaussian(..., sigma_scale=0.125)`. Because cropped BraTS brains are `~135–155 × 160–176 × 129–140`, each scan decomposes into only **`2` or `4` sliding windows** (vs. `8` windows for `128^3` models).
   - Computes $S_c^{(m)} = \sum_{x \in \Omega_c \cap P_m} \text{logit}_c(x)$ over active windows via downstream-only `torch.autograd.grad` (verified bit-for-bit equivalent to full `score.backward()` in unit tests), ReLU-rectifies, Gaussian-blends, unpads, masks to `foreground_mask_pp`, checks finiteness & `raw_max > 1e-8`, and normalizes to `[0, 1]`.
   - Restores continuous `float32` maps to the exact native MRI grid via optional trilinear un-resample $\to$ uncrop via `bbox_used_for_cropping` $\to$ `transpose_backward` $\to$ revert `NibabelIOWithReorient` `(2, 1, 0)` + inverse RAS reorientation $\to$ clip `[0, 1]` $\to$ zero outside native brain foreground $\to$ verify shape, affine, axcodes, and `outside_brain_mass == 0.0`.
4. **Explicit Single-View vs. Mirror-TTA Disclosure**:  
   Official nnU-Net v2 inference averages 8 mirrored views (`mirror_axes=(0, 1, 2)`) to produce the saved Fold 0 predictions. Grad-CAM evaluates the **single unflipped canonical preprocessed view** (`use_mirroring=False`) while holding nnU-Net's saved prediction mask aligned onto the preprocessed grid as the fixed support $\Omega_c$. Avoiding 8-view mirror TTA keeps warm CPU runtime practical (`35–86 s` instead of `~5–11 min`) and prevents gradient cancellation across flipped feature spaces, at the explicit cost that Grad-CAM reflects the unflipped canonical forward pass rather than the 8-view TTA average (all C7 perturbation scores are likewise measured consistently on the unflipped view holding the saved $\Omega_c$ fixed).

---

## 3. Task 1 (C1) Decoder Layer Dry-Run Verification & Layer Selection

### 3.1 Candidate Layer Audit on Real `[160, 160, 128]` Patch (`BraTS-GLI-02194-103`, Slicer #2, `SNFH` = `211,257` vox, CPU)
Recorded in `outputs/gradcam_nnunet_feasibility/dry_run_report.json`:

| Candidate Named Module | Module Type | Activation & Gradient Shape `(B, C, d, h, w)` | Finite | `|grad|_mean` | `|GAP(grad)|_max` | `|GAP| / |grad|` | Raw CAM Max | IN-GAP Collapsed? | Patch SBR | Single-Patch CPU (s) |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`decoder.stages.4`** *(selected)* | `StackedConvBlocks` (post-IN+LReLU) | `(1, 32, 160, 160, 128)` | Yes | `2.23e-2` | `1.35e-1` | **`6.06`** | **`1.28`** | **No** | **`4.01`** | **`10.89`** |
| `decoder.stages.4.convs.1.conv` | `Conv3d` (pre-IN) | `(1, 32, 160, 160, 128)` | Yes | `4.46e-3` | `4.94e-6` | `1.11e-3` | `1.97e-4` | **Yes** | `19.22` | `12.17` |
| `decoder.stages.3` | `StackedConvBlocks` (post-IN+LReLU) | `(1, 64, 80, 80, 64)` | Yes | `1.32e-1` | `3.97e-2` | `3.01e-1` | `6.87e-1` | No | `0.05` *(inverted)* | `15.26` |
| `decoder.stages.3.convs.1.conv` | `Conv3d` (pre-IN) | `(1, 64, 80, 80, 64)` | Yes | `2.10e-2` | `4.36e-8` | `2.08e-6` | `1.66e-6` | **Yes** | `5.89` | `14.41` |
| `decoder.stages.2` | `StackedConvBlocks` (post-IN+LReLU) | `(1, 128, 40, 40, 32)` | Yes | `4.80e-1` | `4.38e-2` | `9.12e-2` | `7.74e-1` | No | `1.60` | `17.08` |
| `decoder.stages.2.convs.1.conv` | `Conv3d` (pre-IN) | `(1, 128, 40, 40, 32)` | Yes | `9.54e-2` | `7.03e-8` | `7.37e-7` | `6.57e-7` | **Yes** | `6.84` | `16.08` |

### 3.2 Multi-Class Focal Check Across Post-IN Decoder Stages (`BraTS-GLI-02194-103`, Slicer #2)

| Candidate Layer | `ET` (`32,427` vox) SBR / Conc / `raw_max` | `NETC` (`262` vox) SBR / Conc / `raw_max` | `SNFH` (`211,257` vox) SBR / Conc / `raw_max` | `RC` (`10,254` vox) SBR / Conc / `raw_max` |
|---|---|---|---|---|
| **`decoder.stages.4`** *(selected)* | **`503.30` / `0.9234` / `4.60e-1`** | **`3521.99` / `0.3997` / `1.54e-3`** | **`4.01` / `0.4187` / `1.28`** | **`3.00` / `0.0218` / `7.09e-2`** |
| `decoder.stages.3` (`80×80×64`) | `9.55` / `0.1862` / `4.43e-2` | `0.33` / `0.0001` / `2.78e-4` *(collapsed)* | `0.05` / `0.0090` / `6.87e-1` *(inverted)* | `0.83` / `0.0061` / `1.55e-2` *(inverted)* |
| `decoder.stages.2` (`40×40×32`) | `69.98` / `0.6263` / `1.93e-1` | `3.65` / `0.0007` / `1.66e-3` *(diffuse)* | `1.60` / `0.2231` / `7.74e-1` | `0.65` / `0.0048` / `2.31e-1` *(inverted)* |

### 3.3 Mathematical Rationale for Selecting `decoder.stages.4`
1. **Exact `InstanceNorm3d` GAP gradient collapse on all pre-IN `.convs.1.conv` layers**: Every nnU-Net `ConvDropoutNormReLU` block applies `Conv3d -> InstanceNorm3d(affine=True) -> LeakyReLU(inplace=True)`. Because `InstanceNorm3d` subtracts each channel's spatial mean, its output is strictly invariant to additive channel constants, forcing $\sum_{x,y,z} \frac{\partial S_c}{\partial A_k^{\text{pre-IN}}(x,y,z)} \equiv 0$. Global Average Pooled Grad-CAM weights $\alpha_k^c$ on `.convs.1.conv` therefore collapse to float32 numerical rounding residue (`|GAP| / |grad| = 7.37e-7` to `1.11e-3`).
2. **Multi-class localization failure on coarser post-IN stages**: `decoder.stages.3` produces anti-localized (`SBR < 1.0`) maps on 3 of 4 classes (`SNFH`, `NETC`, `RC`), and `decoder.stages.2` produces `SBR = 0.65` on `RC` and near-zero concentration (`0.0007`) on `NETC` due to sign cancellations across downstream transposed convolutions and `InstanceNorm3d`.
3. **Exact mathematical characterization of `decoder.stages.4`**: Because `decoder.stages.4` (`[1, 32, 160, 160, 128]`) feeds directly into the `1×1×1` linear head `decoder.seg_layers.4` ($32 \to 5$) when `deep_supervision=False`, its GAP weights equal $\alpha_k^c = \frac{|\Omega_c \cap P_m|}{N_{\text{patch}}} W^{\text{seg4}}_{c, k}$ and ReLU-rectified Grad-CAM equals $\frac{|\Omega_c \cap P_m|}{N_{\text{patch}}} \cdot \text{ReLU}(\text{logit}_c(x) - b^{\text{seg4}}_c)$. It is non-collapsed across all 4 foreground compartments, low-RAM, and fastest on CPU (`10.9–12.1 s` per patch in dry run).

---

## 4. Bounded Fold 0 Inner-Validation Feasibility Results (5 Patients, 15 Case-Class Evaluations)

### 4.1 Per-Case / Per-Class Sanity, Localization, Randomization, Deletion & CPU Runtime Table

*(All 15 evaluations passed `native_shape == (182, 218, 182)`, `affine_max_diff == 0.0`, `axcodes == LAS`, `outside_brain_mass == 0.0`, and `all_finite == True`. All 12 present evaluations passed exact CPU repeatability with `max_abs_diff == 0.0` and `Pearson r == 1.0000`. Deletion budget: `(5%, 10%, 20%, 30%, 50%)`, 4-channel zeroing inside active-patch brain foreground, 3 random seeds `[20260501, 20260502, 20260503]`; Adebayo seed `20260511`; original saved nnU-Net support $\Omega_c$ held strictly fixed.)*

| Case ID (Patient) | Class | Status | Support (vox) | Active Win | CPU GC (s) [Run 2] | Preproc (s) | SBR | Conc | Adebayo Top `r` / `ρ` | Adebayo Full `r` / `ρ` | Grad-CAM `AOPC_prob` | Random 3-Seed `AOPC_prob` (mean±sd) | `ΔAOPC_prob` | Grad-CAM `AOPC_logit` vs Rnd (`Δ`) |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `02194-103` (`02194`) | `3` ET | `ok` | 32,427 | 4/4 | 53.85 [48.34] | 1.90 | 507.73 | 0.9231 | +0.0309 / +0.0066 | -0.0301 / -0.0640 | 1.0000 | 0.0258 ± 0.0019 | **+0.9742** | 34.978 vs 0.829 (**+34.149**) |
| `02194-103` (`02194`) | `4` RC | `ok` | 10,254 | 4/4 | 67.42 [68.11] | 1.90 | 3.07 | 0.0221 | +0.0577 / +0.0118 | +0.1593 / +0.1141 | 0.9941 | -0.0070 ± 0.0004 | **+1.0011** | 8.879 vs -1.364 (**+10.242**) |
| `02194-103` (`02194`) | `2` SNFH | `ok` | 211,257 | 4/4 | 69.06 [78.97] | 1.90 | 4.03 | 0.4163 | -0.0673 / -0.0637 | -0.0060 / +0.0288 | 0.8113 | 0.0305 ± 0.0009 | **+0.7808** | 4.684 vs -0.264 (**+4.947**) |
| `02194-103` (`02194`) | `1` NETC | `ok` | 262 | 4/4 | 81.88 [65.26] | 1.90 | 4112.09 | 0.4343 | -0.0032 / -0.0029 | -0.0001 / -0.0089 | 0.4630 | 0.1672 ± 0.0169 | **+0.2958** | 12.242 vs 1.518 (**+10.725**) |
| `02608-105` (`02608`) | `3` ET | `ok` | 12,476 | 4/4 | 86.17 [79.94] | 2.57 | 836.19 | 0.8908 | +0.0415 / +0.0289 | -0.0405 / -0.0816 | 1.0000 | 0.0413 ± 0.0023 | **+0.9587** | 36.462 vs 1.005 (**+35.457**) |
| `02608-105` (`02608`) | `4` RC | `ok` | 13,919 | 4/4 | 69.03 [62.52] | 2.57 | 5.22 | 0.0538 | +0.1590 / +0.0480 | +0.2285 / +0.1408 | 0.9678 | 0.0028 ± 0.0002 | **+0.9651** | 21.947 vs -0.331 (**+22.278**) |
| `02608-105` (`02608`) | `2` SNFH | `ok` | 33,956 | 4/4 | 81.44 [81.08] | 2.57 | 3.81 | 0.0933 | -0.0436 / -0.0818 | +0.0884 / +0.0908 | 0.9454 | 0.0641 ± 0.0012 | **+0.8813** | 7.883 vs -0.149 (**+8.032**) |
| `02609-101` (`02609`) | `3` ET | `ok` | 9,343 | 2/2 | 34.59 [31.79] | 1.76 | 1457.59 | 0.9118 | +0.0296 / +0.0072 | -0.0358 / -0.0589 | 1.0000 | 0.0562 ± 0.0121 | **+0.9438** | 39.694 vs 1.974 (**+37.721**) |
| `02609-101` (`02609`) | `1` NETC | `ok` | 623 | 2/2 | 44.13 [42.84] | 1.76 | 12337.40 | 0.8529 | +0.0114 / -0.0133 | -0.0040 / -0.0153 | 0.2709 | 0.1524 ± 0.0138 | **+0.1184** | 11.266 vs 2.998 (**+8.268**) |
| `02092-103` (`02092`) | `3` ET | **`target_absent`** | 0 | 0/0 | **0.015** | 2.57 | — | — | — | — | — | — | — | — (clean zero map) |
| `02092-103` (`02092`) | `1` NETC | **`target_absent`** | 0 | 0/0 | **0.017** | 2.57 | — | — | — | — | — | — | — | — (clean zero map) |
| `02092-103` (`02092`) | `4` RC | `ok` | 11,551 | 4/4 | 84.97 [68.65] | 2.57 | 5.76 | 0.0432 | +0.1772 / +0.0832 | +0.3122 / +0.1152 | 1.0000 | 0.0085 ± 0.0016 | **+0.9915** | 13.657 vs -0.189 (**+13.846**) |
| `02092-103` (`02092`) | `2` SNFH | `ok` | 59,074 | 4/4 | 66.10 [69.94] | 2.57 | 4.54 | 0.1583 | -0.0048 / -0.0392 | +0.1125 / +0.0913 | 0.9990 | 0.0378 ± 0.0015 | **+0.9612** | 8.703 vs -0.050 (**+8.753**) |
| `02247-104` (`02247`) | `3` ET | **`target_absent`** | 0 | 0/0 | **0.011** | 1.82 | — | — | — | — | — | — | — | — (clean zero map) |
| `02247-104` (`02247`) | `4` RC | `ok` | 13,758 | 4/4 | 72.33 [85.20] | 1.82 | 5.46 | 0.0482 | +0.1546 / +0.0864 | +0.3228 / +0.1121 | 1.0000 | 0.0064 ± 0.0011 | **+0.9936** | 17.564 vs -0.125 (**+17.689**) |
| **Present Summary (`n=12`)** | — | **`12/12 ok`** | — | — | **Med `69.05 s`, Max `86.17 s`** (Mean `67.58 s`) | `1.76–2.57` | — | — | **Mean `0.0452`** | **Mean `0.0923`** (Max `0.3228`) | **Mean `0.8709`** | **Mean `0.0488`** | **Mean `+0.8221` (`12/12`)** | **Mean `18.163` vs `0.488` (`+17.676`, `12/12`)** |

### 4.2 Target-Class Sensitivity (All `11` Within-Scan Pairs — C5)

| Case ID | Class Pair | Anatomically Separated Gate? | Pearson `r` (brain FG) | Spearman `ρ` (brain FG) | Peak Displacement (mm) |
|---|---|---:|---:|---:|---:|
| `BraTS-GLI-02194-103` | `NETC vs SNFH` | — | `-0.0230` | `-0.0336` | `43.78` |
| `BraTS-GLI-02194-103` | `NETC vs ET` | — | `+0.0167` | `+0.0844` | `10.49` |
| `BraTS-GLI-02194-103` | `NETC vs RC` | — | `-0.0243` | `-0.0090` | `30.38` |
| `BraTS-GLI-02194-103` | `SNFH vs ET` | — | `-0.0266` | `+0.0456` | `38.41` |
| `BraTS-GLI-02194-103` | **`SNFH vs RC`** | **Yes (`r < 0.50`, `> 5 mm`)** | **`+0.2390`** | `+0.3533` | **`64.85`** |
| `BraTS-GLI-02194-103` | **`ET vs RC`** | **Yes (`r < 0.50`, `> 5 mm`)** | **`-0.2372`** | `-0.2385` | **`30.61`** |
| `BraTS-GLI-02608-105` | `SNFH vs ET` | — | `+0.0213` | `+0.0823` | `13.38` |
| `BraTS-GLI-02608-105` | **`SNFH vs RC`** | **Yes (`r < 0.50`, `> 5 mm`)** | **`+0.0095`** | `+0.0255` | **`21.47`** |
| `BraTS-GLI-02608-105` | **`ET vs RC`** | **Yes (`r < 0.50`, `> 5 mm`)** | **`-0.1179`** | `-0.1481` | **`25.02`** |
| `BraTS-GLI-02609-101` | `NETC vs ET` | — | `+0.0218` | `+0.1803` | `17.55` |
| `BraTS-GLI-02092-103` | **`SNFH vs RC`** | **Yes (`r < 0.50`, `> 5 mm`)** | **`+0.2855`** | `+0.4543` | **`43.43`** |
| **Mean (`n=11` pairs)** | — | **`5/5` separated PASS** | **`+0.0150`** (`< 0.70`) | **`+0.0724`** | **`30.85 mm`** |

---

## 5. Key Findings, Compartment Nuances & Explicit Limitations

1. **Technical sanity/sensitivity checks are NOT clinical validation**: Passing `C1–C8` establishes mathematical non-degeneracy, native geometry fidelity, absent-target safety, deterministic repeatability, class separability, parameter dependence, perturbation sensitivity, and workstation CPU practicality on 5 Fold 0 inner-validation patients. Clinical validity, radiologist interpretability, and external generalization (including the locked 41-scan outer-test cohort) remain **untested and open**.
2. **Penultimate-layer semantics (`decoder.stages.4`)**: Because `decoder.stages.4` feeds directly into the `1×1×1` classification head `decoder.seg_layers.4`, ReLU-rectified Grad-CAM maps positive penultimate class evidence ($\propto \text{ReLU}(\text{logit}_c - b_c)$) rather than coarse receptive-field context.
3. **Resection cavity (`RC`) diffuse background tail vs. strong peak localization**: Across all 4 `RC` evaluations, `RC` shows modest concentration (`Conc = 0.0221–0.0538`, `SBR = 3.07–5.76`) because nnU-Net's penultimate `RC` channel retains small positive pre-bias responses across broader CSF/fluid regions (where background wins softmax), yet peak attribution concentrates sharply on the resection cavity (`AOPC_prob = 0.9678–1.0000`, `ΔAOPC_prob = +0.9651` to `+1.0011`, and `ET vs RC` Pearson `r = -0.2372` / `-0.1179`).
4. **Necrotic core (`NETC`) ultra-focused maps vs. delayed zeroing drop**: On tiny `262–623` voxel `NETC` cores, `decoder.stages.4` maps are extraordinarily sharp (`SBR = 4,112–12,337`, `Conc = 0.4343–0.8529`). Under 4-channel z-score zeroing, zeroing only the top `5%–10%` replaces the core with neutral mean intensity (which can remain partially hypointense relative to surrounding enhancing tissue), so probability drops ramp up across `20%–50%` deletion (`0.026 -> 0.019 -> 0.377 -> 0.894 -> 1.000` on `02194-103` and `0.020 -> 0.022 -> 0.052 -> 0.357 -> 0.903` on `02609-101`). Even so, Grad-CAM still beats the 3-seed random baseline on both `NETC` cases in both probability (`+0.2958`, `+0.1184`) and logit AOPC (`+10.725`, `+8.268`).
5. **Single unflipped view vs. mirror-TTA**: As disclosed in Section 2.2, Grad-CAM uses the single unflipped canonical view rather than nnU-Net's 8-view mirror-TTA inference.
6. **CPU runtime practicality (async-only)**: Warm CPU Grad-CAM-only execution takes `34.6–86.2 s` (`4` threads; median `69.05 s`, max `86.17 s`), passing `C8` comfortably for **opt-in asynchronous background execution**, while remaining unsuitable for synchronous blocking HTTP responses or default-on display.

---

## 6. Owned Code, Unit Tests & Ignored Local Artifacts

- **Tracked files owned by `gradcam-nnunet`**:
  - `src/cranovision/inference/gradcam_nnunet_v2.py` — frozen nnU-Net v2 SHA-256 + package-pin loader, exact `NibabelIOWithReorient` + `DefaultPreprocessor` preprocessing, saved-prediction grid alignment, single-view sliding-window Grad-CAM with `target_absent`/`uninformative` guards, exact native float32 restoration, and C1 dry-run inspector.
  - `src/cranovision/analysis/gradcam_nnunet_feasibility_v2.py` — bounded 5-case / 15-eval Fold 0 inner-val feasibility runner (resumable per-class checkpointing, C1–C8 automated gate evaluator, Adebayo cascading randomization, 3-seed deletion AOPC, native overlays).
  - `tests/test_gradcam_nnunet_v2.py` — fast synthetic unit tests on compact `PlainConvUNet` (`7 passed`).
  - `research/training/GRADCAM_NNUNET_FEASIBILITY.md` — this report.
- **Ignored local artifacts (`outputs/gradcam_nnunet_feasibility/`)**:
  - `outputs/gradcam_nnunet_feasibility/dry_run_report.json`
  - `outputs/gradcam_nnunet_feasibility/gradcam_nnunet_feasibility_results.json`
  - `outputs/gradcam_nnunet_feasibility/heatmaps/*.nii.gz` (`15` native-space `float32` NIfTIs, including `3` clean zero absent-target NIfTIs)
  - `outputs/gradcam_nnunet_feasibility/overlays/*.png` (`15` tri-planar native overlay PNGs + `summary_deletion_curves.png`)
  - `outputs/gradcam_nnunet_feasibility/cases/*.json` (`5`) & `class_ckpts/*.json` (`15`)
