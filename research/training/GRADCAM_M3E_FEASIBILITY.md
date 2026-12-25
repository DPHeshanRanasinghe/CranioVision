# Corrected 5-Class Grad-CAM Feasibility Study — Frozen Attention U-Net M3E (`baseline_full_instancenorm`)

> **Scope & Epistemic Boundary**  
> This report evaluates **technical sanity and sensitivity checks ONLY** for corrected 5-class 3D Grad-CAM applied strictly to the frozen Attention U-Net M3E checkpoint (`baseline_full_instancenorm`, Fold 0, epoch 16 `best.pt`). All experiments use **Fold 0 inner-validation scans only** (`data/splits/brats_gli_2024_5fold_patient_grouped_v1.json`); the **41-scan / 8-patient outer-test partition remains strictly locked and untouched**. Passing technical sanity and sensitivity checks does **not** establish clinical validity, radiologist trust/utility, diagnostic faithfulness, or cross-site generalization.

---

## 1. Executive Summary & Go / No-Go Recommendation

### Recommendation: **CONDITIONAL GO (Experimental Opt-In M3E-Only Viewer Control — Asynchronous/Cached-Prediction Only); NO-GO for Synchronous Blocking CPU UX or Default-On Display**

- **Technical Sanity & Sensitivity Gate: PASS (on post-ADN `model.1.merge`)**
  - **Dry-run discovery**: Hooking pre-InstanceNorm `*.merge.conv` layers (or the legacy DFS bottleneck `...conv.1.conv`) fails mathematically on MONAI's `InstanceNorm3d` decoder blocks because channel-wise shift invariance forces $\sum_{x,y,z} \frac{\partial S_c}{\partial A_k} \equiv 0$, collapsing Global Average Pooled (GAP) Grad-CAM weights to float32 rounding noise (`gap/g = 1.44e-7` to `6.92e-4`). Deeper post-ADN `model.1.submodule.1.merge` (`64^3`) collapses on focal `ET` and `NETC` (`SBR = 0.00`). Selecting post-ADN **`model.1.merge`** (`128^3`, `32` channels) resolves both failures cleanly across all four BraTS-GLI 2024 foreground classes (`NETC`, `SNFH`, `ET`, `RC`).
  - **Validity, Geometry & Absent Targets**: `12/12` present-target evaluations produce finite `[0, 1]` maps (`0` uninformative maps); `3/3` predicted-absent targets (`ET`/`NETC` on `BraTS-GLI-02092-103`, `ET` on `BraTS-GLI-02247-104`) cleanly return `status="target_absent"` with zero native heatmaps (`0.049–0.093 s`); `15/15` native NIfTIs match native MRI shape `(182, 218, 182)`, axcodes (`LAS`), and affine (`max_diff = 0.0`) with `0.0` outside-brain mass.
  - **Repeatability & Weight Immutability**: `12/12` exact bit-for-bit repeatability across two independent CPU runs (`max_abs_diff = 0.0`, `Pearson r = 1.0000`); model parameter SHA-256 (`7626158a119957f54e1f66810226c39d70c5cc0d530fa22e7b01e89a19bccfda`) strictly unchanged.
  - **Class Sensitivity**: Distinct predicted compartments yield distinct maps across `11` within-scan pairs (mean `Pearson r = 0.1971`, mean peak displacement `24.65 mm`; e.g., `ET vs RC` `r = -0.0114` to `+0.0052`, peak displacement `20.1–33.0 mm`).
  - **Adebayo Cascading Parameter Randomization** (`seed = 20260511`, holding original predicted support $\Omega_c$ fixed): Full-model cascading randomization (`61` modules) reduces correlation to mean `Pearson r = 0.1693` (range `0.0609–0.3136`), and top-decoder cascading randomization (`3` modules) reduces mean `r` to `0.3256`.
  - **Perturbation Deletion Sensitivity vs. 3-Seed Random Baseline** (seeds `[20260501, 20260502, 20260503]`, budget `(5%, 10%, 20%, 30%, 50%)`, 4-channel zeroing inside active-patch brain foreground, fixed original $\Omega_c$): Grad-CAM beats the 3-seed random baseline on **`12/12`** present evaluations in both probability AOPC (`0.9421` vs. `0.1305`, mean `ΔAOPC_prob = +0.8116`) and exact-objective logit AOPC (`5.650` vs. `0.297`, mean `ΔAOPC_logit = +5.353`).
- **Interactive CPU Runtime Gate (`60 s` limit): BORDERLINE / CONDITIONAL**
  - **Warm Grad-CAM-only (cached prediction) on local CPU**: mean **`54.43 s`**, range `25.70–67.71 s` (Run 2: `24.79–62.35 s`); **`9/12` (75%)** finished within `60 s`, while **`3/12`** full 8-window runs slightly exceeded `60 s` (`61.72 s`, `62.71 s`, `67.71 s`).
  - **Cold CPU latency (prediction + Grad-CAM)**: mean **`107.02 s`** (`48.40–54.32 s` prediction + `25.70–67.71 s` Grad-CAM; **`0/12 <= 60 s`**).
- **Mandatory Conditions for Any Future Opt-In UI Control**:
  1. **Opt-in, asynchronous/non-blocking, cached-prediction execution** (progress bar + cancel; never block a synchronous HTTP/UI thread on CPU; optionally accelerate on GPU where FP32 forward passes are ~12× faster).
  2. **Attention U-Net M3E-only scope & explicit disclaimer**: Must clearly state that the heatmap is an *experimental penultimate-layer positive class-evidence Grad-CAM (`model.1.merge`)* explaining **only Attention U-Net M3E's own prediction** (not nnU-Net, not SwinUNETR, not an ensemble), and is **not clinically validated**.
  3. **Strict absent/uninformative suppression**: Display an explicit empty-state message when `status` is `"target_absent"` or `"uninformative"`.

---

## 2. Provenance & Methodology

### 2.1 Frozen Model & Split Provenance
| Item | Verified Value |
|---|---|
| Target architecture | `build_attention_unet_v2(ATTENTION_UNET_PRESETS_V2["baseline_full_instancenorm"])` (4 in, 5 out, `InstanceNorm3d(affine=True, track_running_stats=False)`, dropout `0.1`) |
| Checkpoint | `m3e_fold0_instancenorm_cew5_50ep/checkpoints/best.pt` (epoch `16`, step `2006`) |
| Checkpoint SHA-256 | `469023f6bdd36877f8ecde3dbff91280a5c7c05e61da3efb9a5696f5f458d600` (verified) |
| Split manifest | `brats_gli_2024_5fold_patient_grouped_v1` (`ce8c59dc4cd02e7c98eab9651c532a97939cbfb8ee3746f4afdc297ef926283f`, verified) |
| Partition used | **Fold 0 inner validation (`val`) ONLY** — 5 scans from 5 distinct patients (`02194`, `02608`, `02609`, `02092`, `02247`); 0 outer-test scans touched |
| Preprocessing | Image-only `preprocessing_v2.preprocess_loaded_case(..., include_label=False)` (`(t1n, t1c, t2w, t2f)`, RAS, foreground crop, per-channel z-score, symmetric pad to `>= 128` divisible by `32`) |
| Sliding window | `roi_size=(128, 128, 128)`, `overlap=0.5`, Gaussian blend (`sigma_scale=0.125`), FP32 (`use_amp=False`) |
| Hardware | Local CPU (`6` PyTorch threads) for all Grad-CAM timing & repeatability runs; NVIDIA GTX 1650 Max-Q (`4.00 GB` VRAM, FP32 `max_diff_vs_cpu = 2.23e-5`) for perturbation deletion & Adebayo auxiliary forward evaluations |

### 2.2 Target Layer, Scalar Objective, Patch Aggregation & Native Restoration
- **Target class**: Explicit BraTS-GLI 2024 foreground class $c \in \{1\text{ (NETC)}, 2\text{ (SNFH)}, 3\text{ (ET)}, 4\text{ (RC)}\}$.
- **Fixed predicted support**: $\Omega_c = \{x : \hat{y}(x) = c\}$ from image-only `sliding_window_infer_v2` (or externally supplied `fixed_target_support_pp` for randomization/perturbation sanity checks).
- **Absent-target policy**: If $|\Omega_c| = 0$, return `status="target_absent"`, an all-zero heatmap restored to exact native geometry, and an explicit explanation — never fabricate attribution or fall back to whole-tumor logits.
- **Active-patch scalar objective & Grad-CAM**:
  - Iterate over all sliding-window patches $P_m$ ($128^3$, `overlap=0.5`) containing $\ge 1$ voxel of $\Omega_c$.
  - Within each active patch $P_m$, compute scalar objective $S_c^{(m)} = \sum_{x \in \Omega_c \cap P_m} \text{logit}_c(x)$, capture target-layer activations $A^{(m)} \in \mathbb{R}^{1 \times K \times d \times h \times w}$ and exact gradients $G^{(m)} = \partial S_c^{(m)} / \partial A^{(m)}$ via downstream-only `torch.autograd.grad` (verified bit-for-bit identical, `max_abs_diff = 0.0`, against full `score.backward()` while avoiding full-encoder autograd RAM and allocating zero parameter `.grad` buffers).
  - Compute channel weights $\alpha_k^{(m)} = \frac{1}{dhw}\sum_{p} G_k^{(m)}(p)$, ReLU-rectified map $\text{CAM}^{(m)} = \text{ReLU}\!\left(\sum_k \alpha_k^{(m)} A_k^{(m)}\right)$, trilinearly upsample to `128^3` when $(d,h,w) \ne (128,128,128)$, and Gaussian-blend across active patches.
- **Foreground masking & uninformative-map guard**:
  - Unpad to the preprocessed grid and mask strictly to `foreground_mask_pp` (image-derived brain foreground).
  - If any value is non-finite or `raw_max <= 1e-8`, return `status="uninformative"` with an all-zero heatmap and explicit explanation instead of amplifying numerical noise.
  - Otherwise normalize strictly to `[0, 1]` by dividing by `raw_max`.
- **Native-space restoration (`restore_float_volume_to_native_v2`)**:
  - Reuses `preprocessing_v2.restore_to_native(..., is_label=False)` (`unpad -> uncrop -> optional linear (order=1) un-resample -> inverse orientation`), clips to `[0, 1]`, enforces zero outside native brain foreground, writes `float32` NIfTI with original affine/header, and verifies exact native shape, affine (`max_diff <= 1e-5`), axcodes, and `outside_brain_mass == 0.0`.

---

## 3. Task 1 Dry-Run Verification & Target-Layer Selection

### 3.1 Dry-Run Activation & Gradient Audit (`BraTS-GLI-02194-103`, `128^3` patch, `SNFH` support = `140,439` vox, CPU)
Recorded in `outputs/gradcam_m3e_feasibility/dry_run_report.json`:

| Candidate Named Module | Module Type | Activation & Gradient Shape `(B, C, d, h, w)` | Finite | `|grad|_mean` | `|GAP(grad)|_max` | `|GAP| / |grad|` | Raw CAM Max | IN-GAP Collapsed? | Single-Patch CPU (s) |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| **`model.1.merge`** *(selected)* | `Convolution` (post-ADN) | `(1, 32, 128, 128, 128)` | Yes | `8.03e-3` | `2.33e-2` | **`2.91`** | **`5.05e-1`** | **No** | `6.93` |
| `model.1.merge.conv` | `Conv3d` (pre-IN) | `(1, 32, 128, 128, 128)` | Yes | `2.85e-3` | `1.97e-6` | `6.92e-4` | `3.06e-5` | **Yes** | `6.61` |
| `model.1.submodule.1.merge` | `Convolution` (post-ADN) | `(1, 64, 64, 64, 64)` | Yes | `1.66e-2` | `1.06e-2` | `6.35e-1` | `3.14e-1` | No | `8.42` |
| `model.1.submodule.1.merge.conv` | `Conv3d` (pre-IN) | `(1, 64, 64, 64, 64)` | Yes | `1.38e-2` | `2.01e-8` | `1.45e-6` | `1.28e-7` | **Yes** | `7.90` |
| `...submodule.conv.1` (bottleneck post-ADN) | `Convolution` (post-ADN) | `(1, 512, 8, 8, 8)` | Yes | `2.66e-2` | `8.65e-3` | `3.26e-1` | `7.75` | No | `11.22` |
| `...submodule.conv.1.conv` *(legacy DFS)* | `Conv3d` (pre-IN) | `(1, 512, 8, 8, 8)` | Yes | `2.83e-3` | `4.07e-10` | `1.44e-7` | `1.04e-7` | **Yes** | `12.41` |

### 3.2 Critical Architectural Finding: Why Pre-InstanceNorm `*.conv` Fails & Why `model.1.merge` Was Selected
1. **Exact mathematical `InstanceNorm3d` zero-mean gradient collapse on all pre-ADN `.conv` modules**:  
   Every MONAI decoder merge block (`*.merge`) has structure `Conv3d -> ADN(InstanceNorm3d(affine=False) -> Dropout(0.1) -> PReLU)`. Because `InstanceNorm3d` subtracts each channel's spatial mean $\mu_k$, its output is strictly invariant to adding any spatial constant to $A_k^{\text{pre-IN}}$. By the chain rule, $\sum_{x,y,z} \frac{\partial S_c}{\partial A_k^{\text{pre-IN}}(x,y,z)} \equiv 0$ identically. Consequently, the Global Average Pooled Grad-CAM weight $\alpha_k^c$ on `model.1.merge.conv`, `model.1.submodule.1.merge.conv`, and the legacy bottleneck `...conv.1.conv` collapses to **pure float32 rounding noise** (`|GAP| / |grad| = 1.44e-7` to `6.92e-4`, yielding meaningless maps with `SBR = 0.00–0.96`).
2. **Focal-class collapse on deeper post-ADN `model.1.submodule.1.merge` (`64^3`)**:  
   On multi-class patch probes (`BraTS-GLI-02194-103`), post-ADN `model.1.submodule.1.merge` localized `SNFH` (`SBR = 18.90`) and `RC` (`SBR = 31.06`), but completely collapsed on focal `ET` (`SBR = 0.00`, `Conc = 0.0001`) and `NETC` (`SBR = 0.00`, `Conc = 0.0000`) due to sign cancellation across downstream `InstanceNorm3d + PReLU`, and required ~3× more backward RAM (risking OOM on 16 GB Windows hosts without pagefile).
3. **Exact mathematical characterization of selected `model.1.merge` (`128^3`, post-ADN, 32 channels)**:  
   `model.1.merge` feeds directly into the `1×1×1` linear classification head `model.2.conv` ($32 \to 5$). Therefore, for $S_c = \sum_{x \in \Omega_c} \text{logit}_c(x)$, its channel weights are $\alpha_k^c = \frac{|\Omega_c|}{N} W_{c,k}$, and ReLU-rectified Grad-CAM at `model.1.merge` equals $\frac{|\Omega_c|}{N} \cdot \text{ReLU}(\text{logit}_c(x) - b_c)$ inside each active patch. This is the exact 3D segmentation analogue of penultimate-layer Class Activation Mapping (CAM / Grad-CAM): it is finite, non-degenerate, class-distinct across all 4 foreground compartments, low-RAM (`~0.8 GB` peak), and fastest on CPU. At the same time, **transparently**, it visualizes penultimate-layer positive class evidence rather than intermediate multi-scale receptive-field reasoning.

---

## 4. Bounded Fold 0 Inner-Validation Feasibility Results (5 Patients, 15 Case-Class Evaluations)

All 5 cases are strictly from Fold 0 inner validation (`val_cases`), spanning 5 distinct patients (`02194`, `02608`, `02609`, `02092`, `02247`). Live FP32 CPU predictions differed from Kaggle T4 AMP saved predictions by only `3–21` boundary voxels out of `7,221,032` native voxels (`<= 0.0003%`), preserving every class presence/absence status identically.

### 4.1 Per-Case / Per-Class Sanity, Localization, Randomization, Deletion & CPU Runtime Table

*(All 15 evaluations passed `native_shape == (182, 218, 182)`, `affine_max_diff == 0.0`, `axcodes == LAS`, `outside_brain_mass == 0.0`, and `all_finite == True`. All 12 present evaluations passed exact CPU repeatability with `max_abs_diff == 0.0` and `Pearson r == 1.0000`. Deletion budget: `(5%, 10%, 20%, 30%, 50%)` zeroing all 4 z-scored channels in active-patch brain foreground; random baseline averaged over 3 fixed seeds `[20260501, 20260502, 20260503]`; Adebayo seed `20260511`; original support $\Omega_c$ held strictly fixed.)*

| Case ID (Patient) | Class | Status | Support (vox) | Active Win | CPU GC (s) [Run 2] | CPU Cold (s) | SBR | Conc | Adebayo Top `r` / `ρ` | Adebayo Full `r` / `ρ` | Grad-CAM `AOPC_prob` | Random 3-Seed `AOPC_prob` (mean±sd) | `ΔAOPC_prob` | Grad-CAM `AOPC_logit` vs Rnd (`Δ`) |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `02194-103` (`02194`) | `3` ET | `ok` | 27,733 | 8/8 | 67.71 [54.97] | 122.03 | 1090.91 | 0.9565 | 0.2258 / 0.1430 | 0.1862 / 0.0759 | 0.9816 | 0.1307 ± 0.0041 | **+0.8509** | 6.509 vs 0.814 (**+5.695**) |
| `02194-103` (`02194`) | `4` RC | `ok` | 10,649 | 8/8 | 62.71 [53.10] | 117.03 | 226.91 | 0.6343 | 0.2091 / 0.0160 | 0.0856 / 0.1439 | 0.9490 | 0.3351 ± 0.0082 | **+0.6139** | 3.606 vs 1.325 (**+2.281**) |
| `02194-103` (`02194`) | `2` SNFH | `ok` | 198,079 | 8/8 | 56.16 [51.68] | 110.47 | 112.40 | 0.9486 | 0.5615 / 0.3173 | 0.1569 / 0.0864 | 0.8196 | 0.1803 ± 0.0015 | **+0.6394** | 3.579 vs 0.607 (**+2.972**) |
| `02194-103` (`02194`) | `1` NETC | `ok` | 861 | 8/8 | 55.01 [51.57] | 109.33 | 31.14 | 0.0188 | -0.0671 / -0.3084 | 0.2486 / 0.1892 | 0.9251 | -0.0721 ± 0.0215 | **+0.9972** | 2.810 vs -0.382 (**+3.192**) |
| `02608-105` (`02608`) | `3` ET | `ok` | 11,744 | 8/8 | 52.37 [53.78] | 104.39 | 524.12 | 0.8278 | 0.2983 / 0.1753 | 0.1968 / 0.0707 | 0.9817 | 0.1374 ± 0.0022 | **+0.8443** | 6.969 vs 0.398 (**+6.571**) |
| `02608-105` (`02608`) | `4` RC | `ok` | 8,539 | 8/8 | 61.72 [50.20] | 113.74 | 451.71 | 0.7503 | 0.2647 / 0.0961 | 0.1901 / 0.1136 | 0.9004 | -0.1634 ± 0.0021 | **+1.0638** | 4.882 vs -0.981 (**+5.863**) |
| `02608-105` (`02608`) | `2` SNFH | `ok` | 41,725 | 8/8 | 59.82 [62.35] | 111.84 | 179.13 | 0.8567 | 0.7225 / 0.1749 | 0.2000 / 0.1300 | 0.9682 | 0.1462 ± 0.0018 | **+0.8220** | 7.212 vs 0.770 (**+6.442**) |
| `02609-101` (`02609`) | `3` ET | `ok` | 9,384 | 8/8 | 53.99 [53.71] | 107.88 | 1358.41 | 0.9063 | 0.4462 / 0.1238 | 0.3136 / 0.0748 | 0.9804 | 0.1349 ± 0.0004 | **+0.8456** | 9.511 vs 0.709 (**+8.802**) |
| `02609-101` (`02609`) | `1` NETC | `ok` | 207 | 8/8 | 55.17 [55.43] | 109.06 | 149.87 | 0.0229 | -0.0277 / -0.0913 | 0.0831 / -0.0082 | 0.9378 | 0.5042 ± 0.0143 | **+0.4336** | 5.430 vs -0.352 (**+5.782**) |
| `02092-103` (`02092`) | `3` ET | **`target_absent`** | 0 | 0/0 | **0.093** | 50.89 | — | — | — | — | — | — | — | — (clean zero map) |
| `02092-103` (`02092`) | `1` NETC | **`target_absent`** | 0 | 0/0 | **0.049** | 50.85 | — | — | — | — | — | — | — | — (clean zero map) |
| `02092-103` (`02092`) | `4` RC | `ok` | 14,251 | 4/8 | **25.70** [24.79] | 76.50 | 1215.79 | 0.9218 | 0.2313 / 0.1274 | 0.0609 / 0.1011 | 0.9596 | 0.0816 ± 0.0041 | **+0.8780** | 4.397 vs 0.213 (**+4.183**) |
| `02092-103` (`02092`) | `2` SNFH | `ok` | 60,816 | 8/8 | 53.07 [50.44] | 103.87 | 995.69 | 0.9770 | 0.7243 / 0.2040 | 0.2223 / 0.1558 | 0.9423 | 0.0886 ± 0.0023 | **+0.8537** | 6.467 vs 0.444 (**+6.023**) |
| `02247-104` (`02247`) | `3` ET | **`target_absent`** | 0 | 0/0 | **0.074** | 48.47 | — | — | — | — | — | — | — | — (clean zero map) |
| `02247-104` (`02247`) | `4` RC | `ok` | 14,086 | 8/8 | 49.70 [49.37] | 98.10 | 3998.83 | 0.9743 | 0.3179 / 0.0894 | 0.0875 / 0.0835 | 0.9594 | 0.0625 ± 0.0039 | **+0.8969** | 6.429 vs -0.005 (**+6.434**) |
| **Present Mean (n=12)** | — | **12/12 `ok`** | — | — | **54.43 s** (`9/12 <= 60s`) | **107.02 s** (`0/12 <= 60s`) | — | — | **0.3256** | **0.1693** | **0.9421** | **0.1305** | **+0.8116** (`12/12`) | **5.650 vs 0.297 (`+5.353`, `12/12`)** |

### 4.2 Target-Class Sensitivity (Pairwise Within-Scan Comparison)

| Case ID | Class Pair | Pearson `r` (brain FG) | Spearman `ρ` (brain FG) | Peak Displacement (mm) |
|---|---|---:|---:|---:|
| `BraTS-GLI-02194-103` | `ET vs RC` | `-0.0114` | `+0.0582` | `33.00` |
| `BraTS-GLI-02194-103` | `SNFH vs ET` | `+0.0588` | `+0.3195` | `12.88` |
| `BraTS-GLI-02194-103` | `SNFH vs RC` | `+0.0775` | `+0.4681` | `34.13` |
| `BraTS-GLI-02194-103` | `NETC vs RC` | `+0.0669` | `+0.5270` | `41.00` |
| `BraTS-GLI-02194-103` | `NETC vs ET` | `+0.3290` | `+0.4058` | `8.72` |
| `BraTS-GLI-02194-103` | `NETC vs SNFH` | `+0.6200` | `+0.8399` | `19.03` |
| `BraTS-GLI-02608-105` | `ET vs RC` | `+0.0052` | `+0.2191` | `20.10` |
| `BraTS-GLI-02608-105` | `SNFH vs ET` | `+0.1738` | `+0.5688` | `22.36` |
| `BraTS-GLI-02608-105` | `SNFH vs RC` | `+0.1974` | `+0.4719` | `30.72` |
| `BraTS-GLI-02609-101` | `NETC vs ET` | `+0.6372` | `+0.7470` | `17.15` |
| `BraTS-GLI-02092-103` | `SNFH vs RC` | `+0.0141` | `+0.2245` | `32.03` |
| **Mean (n=11 pairs)** | — | **`+0.1971`** | **`+0.4409`** | **`24.65 mm`** |

---

## 5. Key Findings, Nuances & Open Limitations

1. **Sanity & sensitivity checks are NOT clinical validation**:  
   All checks above confirm technical correctness, non-degeneracy, parameter dependence, class sensitivity, and input-perturbation sensitivity relative to random deletion on 5 Fold 0 inner-validation patients. Clinical validity, diagnostic utility, radiologist agreement, calibration, and external generalization (including the locked 41-scan outer-test cohort and external multi-site data) remain **open and untested**.
2. **Interpretation of penultimate-layer Grad-CAM (`model.1.merge`) and sharp 5% deletion drops**:  
   Because `model.1.merge` directly precedes the `1×1×1` classification head, Grad-CAM ranks voxels by positive pre-bias class evidence ($\propto \text{ReLU}(\text{logit}_c - b_c)$). For compact lesions (`ET`, `RC`, `NETC`), top-5% active-brain voxels (~`70,000` voxels) encompass the entire predicted target support $\Omega_c$ (`207–27,733` voxels), so zeroing the top 5% immediately removes the lesion's MRI signal and produces an immediate ~90–98% probability drop (whereas random 5% deletion removes only ~5% of lesion voxels). On `SNFH` in `BraTS-GLI-02194-103` (`198,079` voxels ≈ `14.1%` of brain foreground), the curve drops smoothly across `5% -> 10% -> 20%` (`0.422 -> 0.808 -> 0.955`), confirming well-ordered importance ranking even when the lesion exceeds the 5% step.
3. **`NETC` diffuseness (`Conc = 0.0188–0.0229`)**:  
   Although `NETC` achieves `SBR = 31.1–149.9` and `ΔAOPC_prob = +0.434 to +0.997`, over 97% of positive pre-bias `NETC` mass falls outside the tiny `207–861` voxel argmax-`NETC` region (spilling into adjacent `ET`/`SNFH`), consistent with M3E's `cew5` NETC class weighting (`r(NETC, SNFH) = 0.62`, `r(NETC, ET) = 0.33–0.64`). Any UI control should warn users that `NETC` maps are diffuse on small cores.
4. **Local CPU interactive latency vs. `60 s` limit**:  
   Downstream-only autograd cut `model.1.merge` single-patch CPU cost from `~31.9 s` (full backprop) to `~6.5 s`, bringing warm Grad-CAM-only CPU runtime to `54.4 s` mean (`25.7 s` on 4-window lesions, `49.7–67.7 s` on 8-window lesions; `9/12 <= 60 s`). However, `3/12` 8-window CPU runs exceeded `60 s` (`61.7–67.7 s`), and cold CPU execution (prediction + Grad-CAM) took `76.5–122.0 s` (`0/12 <= 60 s`). Therefore, synchronous/blocking CPU UX is **No-Go**; any future experimental UI toggle must run asynchronously against a cached M3E prediction (or on GPU).
5. **Model-scoping constraint**:  
   On Fold 0 inner validation, Attention U-Net M3E (`Macro-4 All-State Dice = 0.6065`) trails standalone nnU-Net (`0.7461`) and SwinUNETR (`0.6581`). Grad-CAM on M3E explains **M3E's predictions only** and must never be attached to nnU-Net or SwinUNETR outputs.

---

## 6. Implementation Files & Ignored Local Artifacts

- **Tracked implementation files**:
  - `src/cranovision/inference/gradcam_v2.py` — corrected 5-class Attention U-Net Grad-CAM engine, dry-run inspector, absent/uninformative guards, native float restoration.
  - `src/cranovision/analysis/gradcam_feasibility_v2.py` — Fold 0 inner-val feasibility runner (repeatability, class sensitivity, Adebayo cascading randomization, 3-seed random-baseline deletion AOPC, native overlays).
  - `tests/test_gradcam_v2.py` — fast synthetic unit tests using `smoke_reduced_instancenorm` (`7 passed`).
  - `research/training/GRADCAM_M3E_FEASIBILITY.md` — this report.
- **Ignored local artifacts (`outputs/gradcam_m3e_feasibility/`)**:
  - `outputs/gradcam_m3e_feasibility/dry_run_report.json`
  - `outputs/gradcam_m3e_feasibility/gradcam_feasibility_results.json`
  - `outputs/gradcam_m3e_feasibility/heatmaps/*.nii.gz` (`15` native-space `float32` NIfTIs, including 3 clean zero absent-target NIfTIs)
  - `outputs/gradcam_m3e_feasibility/overlays/*.png` (`15` tri-planar native overlay PNGs + `summary_deletion_curves.png`)
