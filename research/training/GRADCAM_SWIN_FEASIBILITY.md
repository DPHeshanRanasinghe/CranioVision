# Corrected 5-Class Grad-CAM Feasibility Study — Frozen Scratch SwinUNETR (`swin_unetr_f48`)

> **Scope & Epistemic Boundary**  
> This report evaluates **predeclared technical sanity, sensitivity, and workstation practicality criteria (C1–C8)** (`research/training/GRADCAM_MULTIMODEL_ACCEPTANCE_CRITERIA.md`) strictly for the frozen 5-class scratch SwinUNETR Fold 0 development baseline (`swin_unetr_f48`, `monai==1.5.2`, `62,192,039` parameters, epoch 27 `best.pt`). All evaluations use **Fold 0 inner-validation scans only** (`data/splits/brats_gli_2024_5fold_patient_grouped_v1.json`); the **41-scan / 8-patient outer-test partition remains strictly locked and untouched**. Technical sanity and sensitivity checks do **not** establish clinical validity, radiologist agreement, diagnostic faithfulness, or external generalization.

---

## 1. Executive Summary & Predeclared C1–C8 Verdict

### Verdict: **`NO-GO (withhold from UI)`** — Passes `7/8` Technical Sanity & Sensitivity Criteria (`C1–C7 PASS`), Strictly Fails `C8` (Asynchronous CPU Workstation Practicality)

Applying the predeclared acceptance criteria strictly without post-hoc threshold softening:

| Criterion | Requirement | Measured SwinUNETR Result | Status |
| :---: | :--- | :--- | :---: |
| **C1** | Decoder dry run: verified `(1,C,d,h,w)`, finite, `instancenorm_gap_collapsed == False`, `raw_max > 1e-8` across foreground classes | Selected **`decoder1`** (`(1, 48, 128, 128, 128)`, identical output to `decoder1.conv_block`): finite, non-collapsed (`|GAP|/|grad| = 1.99–2.28`), `raw_max = 5.72e-3–5.83e-1`, focal `SBR = 126.3–1346.4` across all 4 classes | **PASS** |
| **C2** | `15/15` finite `[0,1]`, `(182,218,182)`, `LAS`, `affine_diff <= 1e-5`, `outside_brain_mass == 0.0`; `12/12` present `ok` (`raw_max > 1e-8`) | `15/15` finite `[0, 1]`, `(182, 218, 182)`, `LAS`, `affine_max_diff = 0.0`, `outside_brain_mass = 0.0`; `12/12` present `ok` (`raw_max >= 1.68e-3`) | **PASS** |
| **C3** | `3/3` predicted-absent (`|\Omega_c|==0`) return `target_absent` zero map + reason; uninformative guard verified | `3/3` predicted-absent (`02092-103` ET & NETC, `02247-104` ET) returned `target_absent`, all-zero native maps (`0.060–0.071 s`); `0` uninformative failures; guard unit-tested | **PASS** |
| **C4** | `12/12` CPU repeatability (`max_abs_diff <= 1e-5`, `r >= 0.9999`); param SHA-256 bit-identical; hooks clean; `eval()` restored | `12/12` bit-identical (`max_abs_diff = 0.0`, `Pearson r = 1.0000`); param SHA-256 `fe818d1b...d4fbd594` unchanged; `0` leftover hooks; `eval()` restored | **PASS** |
| **C5** | `11` within-scan pairs mean `r < 0.70`; separated pairs (`ET vs RC`, `SNFH vs RC`) `r < 0.50` & displacement `> 5.0 mm` | `11` pairs mean **`r = +0.0003`** (mean peak disp `31.16 mm`); `5/5` separated pairs `r in [-0.0306, -0.0010]` (`< 0.50`) & displacement `12.57–79.31 mm` (`> 5.0 mm`) | **PASS** |
| **C6** | Adebayo full cascade (`seed=20260511`, fixed $\Omega_c$): mean `r < 0.50` and max `< 0.65` | Full cascade (`97` modules, `100.00%` of `62.19M` params): mean **`r = 0.1367`** (`< 0.50`), max **`0.2817`** (`< 0.65`); top decoder cascade (`5` modules) mean `r = 0.0732` | **PASS** |
| **C7** | Deletion `(5%..50%)` vs 3-seed random (`fixed \Omega_c`): beat random `>= 11/12` in BOTH `AOPC_prob` & `AOPC_logit`; mean `ΔAOPC_prob >= +0.10` | **`12/12`** beat random in BOTH `AOPC_prob` (`0.9275` vs `0.2262`, mean **`Δ = +0.7013`**) and `AOPC_logit` (`9.158` vs `1.750`, mean **`Δ = +7.408`**) | **PASS** |
| **C8** | Warm CPU Grad-CAM reusing saved prediction (`4–6` threads, no OOM): median `<= 120.0 s` AND max `<= 180.0 s` | Run 1 **median `142.76 s`** (`> 120 s`), **max `221.27 s`** (`> 180 s`), mean `153.44 s` (`1/12 <= 120 s`); Run 2 **median `133.62 s`**, **max `212.28 s`**. Even on 100% uncontested CPU (Cases 2–5), `7/7` 8-window evals took `130.90–145.89 s` (R2 `125.98–134.54 s`) | **FAIL** |

- **UI Gating Decision**: Under the predeclared rule (*all 8 criteria must pass for `CONDITIONAL GO`*), **scratch SwinUNETR Grad-CAM is `NO-GO (withhold from UI)`**. Findings remain strictly in research documentation, and the workstation viewer must **not** expose a SwinUNETR Grad-CAM toggle on CPU-class hosts.
- **Technical Scientific Takeaway**: Mathematically and qualitatively, corrected SwinUNETR Grad-CAM on `decoder1` is actually **as strong as or sharper than** Attention U-Net M3E and nnU-Net v2 across C1–C7 (near-zero cross-class correlation `r = +0.0003`, tight `NETC` concentration `0.6231–0.8607`, `12/12` deletion wins). Its sole disqualifier is compute cost (`62.19M` parameters + 3D shifted-window attention on 8 overlapping `128^3` windows), which exceeds the `120 s` median / `180 s` max local CPU budget and OOMs standard FP32 autograd Grad-CAM on a 4 GB GTX 1650 Max-Q GPU.

---

## 2. Frozen Provenance & Pipeline Preservation Contract

| Item | Verified Value |
|---|---|
| Target architecture | `build_swin_unetr_v2(SWIN_UNETR_PRESETS_V2["swin_unetr_f48"], strict_monai_pin=True)` (`monai==1.5.2`, `use_v2=False`, `feature_size=48`, `62,192,039` parameters, `26` non-affine `InstanceNorm3d` + `20` `LayerNorm`) |
| Frozen checkpoint | `swin_unetr_fold0_baseline/checkpoints/best.pt` (epoch `27`, step `3304`) |
| Checkpoint SHA-256 | `f9f694f131babd529e9e8d2feec1c73ace9a7b31797fb4fa2440de16fac72692` (verified) |
| Parameter SHA-256 | `fe818d1bba517fb41bd42dac99b2abe06df0f05432171700759fb283d4fbd594` (identical before & after full study) |
| Split manifest | `brats_gli_2024_5fold_patient_grouped_v1` (`ce8c59dc4cd02e7c98eab9651c532a97939cbfb8ee3746f4afdc297ef926283f`, verified) |
| Partition used | **Fold 0 inner validation (`val_cases`) ONLY** — 5 scans from 5 distinct patients (`02194`, `02608`, `02609`, `02092`, `02247`); `0` outer-test scans touched |
| Preprocessing | Strictly image-only `preprocessing_v2.preprocess_loaded_case(..., include_label=False)` (`(t1n, t1c, t2w, t2f)`, RAS, foreground crop, per-channel z-score, symmetric pad `>= 128` divisible by `32`; reference `seg` never loaded) |
| Saved prediction support | SwinUNETR's own saved Fold 0 inner-val native predictions (`swin_unetr_fold0_baseline/native_preds_best/{case_id}_pred.nii.gz`) aligned onto the `preprocessing_v2` grid via `align_native_prediction_to_preprocessed_v2` (`roundtrip_diff_voxels == 0` on all `5/5` scans) |
| Sliding window | `roi_size=(128, 128, 128)`, `overlap=0.5`, Gaussian blend (`sigma_scale=0.125`), FP32 (`use_amp=False`) |
| Hardware & execution | Local CPU (`torch.set_num_threads(4)`) for ALL official C1 dry-run, C4 repeatability, and C8 warm Grad-CAM timing runs. Auxiliary C6 Adebayo & C7 perturbation forward passes used an uncontested-VRAM-guarded CUDA FP32 path with CPU output accumulation on NVIDIA GTX 1650 Max-Q (`4.00 GB` VRAM, verified FP32 `max_logit_diff_vs_cpu = 1.14e-5`), automatically falling back to CPU during GPU contention |

---

## 3. Task 1 (C1) Decoder Layer Dry-Run Verification & Target-Layer Selection

### 3.1 Candidate Decoder Module Sweep (`BraTS-GLI-02194-103`, `128^3` window `(0, 64, 32)`, `SNFH` support = `192,927` vox, CPU 4 threads)

Recorded in `outputs/gradcam_swin_feasibility/dry_run_report.json`:

| Candidate Named Module | Module Type | Activation & Gradient Shape `(B, C, d, h, w)` | Finite | `|grad|_mean` | `|GAP(grad)|_max` | `|GAP| / |grad|` | Raw CAM Max | IN-GAP Collapsed? | Single-Patch CPU (s) |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| **`decoder1`** *(selected)* | `UnetrUpBlock` (post-IN+res+LReLU) | `(1, 48, 128, 128, 128)` | Yes | `1.13e-2` | `2.25e-2` | **`1.99`** | **`5.83e-1`** | **No** | `24.82` |
| `decoder1.conv_block` | `UnetResBlock` (post-IN+res+LReLU) | `(1, 48, 128, 128, 128)` | Yes | `1.13e-2` | `2.25e-2` | `1.99` | `5.83e-1` | No | `22.61` |
| `decoder1.conv_block.conv2` | `Convolution` (pre-`norm2` IN) | `(1, 48, 128, 128, 128)` | Yes | `8.07e-3` | `9.41e-6` | `1.17e-3` | `6.48e-5` | **Yes** | `26.91` |
| `decoder2` | `UnetrUpBlock` (post-IN+res+LReLU) | `(1, 48, 64, 64, 64)` | Yes | `4.54e-2` | `1.12e-3` | `2.46e-2` | `5.82e-3` | No | `40.70` |
| `decoder2.conv_block` | `UnetResBlock` (post-IN+res+LReLU) | `(1, 48, 64, 64, 64)` | Yes | `4.54e-2` | `1.12e-3` | `2.46e-2` | `5.82e-3` | No | `38.10` |
| `decoder2.conv_block.conv2` | `Convolution` (pre-`norm2` IN) | `(1, 48, 64, 64, 64)` | Yes | `2.62e-2` | `2.94e-7` | `1.12e-5` | `1.60e-6` | **Yes** | `39.34` |
| `decoder3` | `UnetrUpBlock` (post-IN+res+LReLU) | `(1, 96, 32, 32, 32)` | Yes | `1.25e-1` | `5.37e-3` | `4.28e-2` | `5.76e-2` | No | `40.59` |
| `decoder3.conv_block` | `UnetResBlock` (post-IN+res+LReLU) | `(1, 96, 32, 32, 32)` | Yes | `1.25e-1` | `5.37e-3` | `4.28e-2` | `5.76e-2` | No | `48.75` |

*(Note: MONAI's `SwinUNETR` with `feature_size=48` outputs `48` channels at `decoder1` (`128^3`), `48` channels at `decoder2` (`64^3`), and `96` channels at `decoder3` (`32^3`); `decoder*.conv_block` returns the exact output tensor of `decoder*`.)*

### 3.2 Multi-Class Focal Localization Probe (`BraTS-GLI-02194-103`, `128^3` window `(0, 64, 32)`)

| Post-IN Decoder Stage | Target Class | Support (vox) | `|GAP| / |grad|` | Patch Raw Max | Patch SBR | Patch Conc | Outcome |
|---|---|---:|---:|---:|---:|---:|---|
| **`decoder1`** *(selected)* | `3` ET | 29,889 | `2.28` | `1.76e-1` | **`1346.44`** | **`0.9781`** | Clean, focal |
| **`decoder1`** *(selected)* | `1` NETC | 2,747 | `2.24` | `5.72e-3` | **`626.28`** | **`0.6502`** | Clean, focal |
| **`decoder1`** *(selected)* | `4` RC | 11,054 | `2.24` | `3.43e-2` | **`418.35`** | **`0.8345`** | Clean, focal |
| **`decoder1`** *(selected)* | `2` SNFH | 192,927 | `1.99` | `5.83e-1` | **`126.28`** | **`0.9707`** | Clean, focal |
| `decoder2` (`64^3`) | `3` ET | 29,889 | `2.72e-2` | `1.06e-3` | `0.39` | `0.0128` | **Anti-localized** |
| `decoder2` (`64^3`) | `1` NETC | 2,747 | `3.19e-2` | `4.06e-4` | `20.41` | `0.0571` | Diffuse |
| `decoder2` (`64^3`) | `4` RC | 11,054 | `3.04e-2` | `1.87e-3` | `1.12` | `0.0134` | **Unlocalized** |
| `decoder2` (`64^3`) | `2` SNFH | 192,927 | `2.46e-2` | `5.75e-3` | `0.91` | `0.1922` | **Anti-localized** |
| `decoder3` (`32^3`) | `3` ET | 29,889 | `3.02e-2` | `3.02e-3` | **`0.00`** | **`0.0000`** | **Total collapse** |
| `decoder3` (`32^3`) | `1` NETC | 2,747 | `4.77e-2` | `1.11e-2` | `0.12` | `0.0004` | **Total collapse** |
| `decoder3` (`32^3`) | `4` RC | 11,054 | `4.84e-2` | `9.26e-3` | **`0.00`** | **`0.0000`** | **Total collapse** |
| `decoder3` (`32^3`) | `2` SNFH | 192,927 | `4.28e-2` | `5.76e-2` | `0.0035` | `0.0009` | **Total collapse** |

### 3.3 Mathematical Rationale for Selecting `decoder1`
1. **Exact `InstanceNorm3d` GAP gradient collapse on pre-norm `*.conv2`**: Inside MONAI's `UnetResBlock`, `conv2` immediately precedes `norm2` (`InstanceNorm3d(affine=False, track_running_stats=False)`). Because `InstanceNorm3d` subtracts each channel's spatial mean, $\sum_{x,y,z} \frac{\partial S_c}{\partial A_k^{\text{conv2}}(x,y,z)} \equiv 0$, collapsing GAP channel weights $\alpha_k^c$ to float32 rounding noise (`|GAP|/|grad| = 1.12e-5` on `decoder2.conv_block.conv2`, `1.17e-3` on `decoder1.conv_block.conv2`).
2. **Downstream `InstanceNorm3d` attenuation & spatial collapse on `decoder2`/`decoder3`**: Coarser post-IN stages pass through subsequent `InstanceNorm3d + residual + LeakyReLU` stages before the head, reducing `|GAP|/|grad|` by `~80×` (`0.025–0.048`) and causing complete localization failure on focal compartments (`decoder2` ET `SBR = 0.39`, SNFH `SBR = 0.91`; `decoder3` ET/RC `SBR = 0.00`).
3. **Exact penultimate-layer characterization of `decoder1` (`128^3`, `48` channels)**: `decoder1` (output identical to `decoder1.conv_block`) feeds directly into `out.conv.conv` (`1×1×1` `Conv3d`, $48 \to 5$). For $S_c = \sum_{x \in \Omega_c} \text{logit}_c(x)$, its channel weights are $\alpha_k^c = \frac{|\Omega_c|}{N} W_{c,k}$, so ReLU-rectified Grad-CAM equals $\frac{|\Omega_c|}{N} \cdot \text{ReLU}(\text{logit}_c(x) - b_c)$ inside each active patch. This yields finite, non-collapsed, strongly class-specific maps across all four foreground compartments, while transparently representing penultimate-layer positive class evidence rather than intermediate transformer attention reasoning.

---

## 4. Bounded Fold 0 Inner-Validation Feasibility Results (5 Patients, 15 Evaluations)

All 5 scans are strictly from Fold 0 inner validation (`val_cases`) across 5 distinct patients (`02194`, `02608`, `02609`, `02092`, `02247`). Saved SwinUNETR native predictions aligned onto `preprocessing_v2` with **`0` round-trip voxel differences** on all `5/5` scans.

### 4.1 Per-Case / Per-Class Sanity, Localization, Randomization, Deletion & Warm CPU Runtime Table

*(All 15 evaluations passed `native_shape == (182, 218, 182)`, `affine_max_diff == 0.0`, `axcodes == LAS`, `outside_brain_mass == 0.0`, and `all_finite == True`. All 12 present evaluations passed bit-identical CPU repeatability with `max_abs_diff == 0.0` and `Pearson r == 1.0000`. Deletion budget: `(5%, 10%, 20%, 30%, 50%)` zeroing all 4 z-scored channels in active-patch brain foreground vs. 3-seed random baseline `[20260501, 20260502, 20260503]`; Adebayo seed `20260511`; original support $\Omega_c$ held strictly fixed. Note: Case `02194-103` ran during parallel host CPU load; Cases `02608-105` through `02247-104` ran on 100% uncontested 4-thread CPU.)*

| Case ID (Patient) | Class | Status | Support (vox) | Active Win | Warm CPU R1 [R2] (s) | SBR | Conc | Adebayo Top `r` / `ρ` | Adebayo Full `r` / `ρ` | Grad-CAM `AOPC_prob` | Random 3-Seed `AOPC_prob` (mean±sd) | `ΔAOPC_prob` | Grad-CAM `AOPC_logit` vs Rnd (`Δ`) |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `02194-103` (`02194`)* | `3` ET | `ok` | 29,914 | 8/8 | 186.71 [194.67] | 2151.45 | 0.9791 | +0.0200 / -0.0446 | 0.1028 / 0.0350 | 0.9999 | 0.1450 ± 0.0068 | **+0.8549** | 9.207 vs 1.022 (**+8.184**) |
| `02194-103` (`02194`)* | `4` RC | `ok` | 11,054 | 8/8 | 221.27 [156.37] | 1330.84 | 0.9135 | +0.0219 / +0.0153 | 0.1922 / 0.1384 | 0.9961 | 0.1728 ± 0.0103 | **+0.8232** | 7.756 vs 0.777 (**+6.978**) |
| `02194-103` (`02194`)* | `2` SNFH | `ok` | 202,168 | 8/8 | 176.87 [212.28] | 164.78 | 0.9652 | +0.0221 / +0.0185 | 0.1204 / 0.2019 | 0.8546 | 0.2281 ± 0.0023 | **+0.6265** | 6.791 vs 1.390 (**+5.401**) |
| `02194-103` (`02194`)* | `1` NETC | `ok` | 2,747 | 8/8 | 202.00 [187.54] | 842.97 | 0.6231 | +0.1117 / +0.0716 | 0.0185 / 0.0279 | 0.7952 | 0.3409 ± 0.0059 | **+0.4543** | 4.084 vs 1.318 (**+2.766**) |
| `02608-105` (`02608`) | `3` ET | `ok` | 10,364 | 8/8 | 130.90 [125.98] | 3462.40 | 0.9655 | -0.0155 / -0.0343 | 0.0867 / -0.0097 | 0.9999 | 0.3895 ± 0.0023 | **+0.6104** | 11.223 vs 3.633 (**+7.590**) |
| `02608-105` (`02608`) | `4` RC | `ok` | 13,384 | 8/8 | 137.75 [133.00] | 10712.00 | 0.9912 | +0.1647 / +0.0526 | 0.0845 / 0.1149 | 0.9985 | 0.0279 ± 0.0014 | **+0.9706** | 10.389 vs 0.001 (**+10.388**) |
| `02608-105` (`02608`) | `2` SNFH | `ok` | 30,859 | 8/8 | 138.07 [131.05] | 418.55 | 0.9111 | +0.1105 / +0.0711 | 0.1325 / 0.1493 | 0.9986 | 0.3500 ± 0.0026 | **+0.6487** | 9.684 vs 2.593 (**+7.091**) |
| `02609-101` (`02609`) | `3` ET | `ok` | 10,745 | 8/8 | 145.89 [133.99] | 5058.55 | 0.9764 | -0.0448 / -0.0641 | 0.1482 / 0.0450 | 0.9999 | 0.2035 ± 0.0023 | **+0.7965** | 12.413 vs 2.783 (**+9.630**) |
| `02609-101` (`02609`) | `1` NETC | `ok` | 502 | 8/8 | 140.40 [133.21] | 16321.81 | 0.8607 | +0.0361 / +0.0249 | 0.0086 / 0.0105 | 0.4871 | 0.2502 ± 0.0070 | **+0.2368** | 3.192 vs 1.167 (**+2.026**) |
| `02092-103` (`02092`) | `3` ET | **`target_absent`** | 0 | 0/0 | **0.071** | — | — | — | — | — | — | — | — (clean zero map) |
| `02092-103` (`02092`) | `1` NETC | **`target_absent`** | 0 | 0/0 | **0.060** | — | — | — | — | — | — | — | — (clean zero map) |
| `02092-103` (`02092`) | `4` RC | `ok` | 12,071 | 4/8 | **77.45 [72.88]** | 3461.48 | 0.9660 | +0.0725 / +0.0331 | 0.1873 / 0.1578 | 0.9999 | 0.1422 ± 0.0008 | **+0.8577** | 12.262 vs 1.536 (**+10.726**) |
| `02092-103` (`02092`) | `2` SNFH | `ok` | 53,699 | 8/8 | 138.90 [133.25] | 744.48 | 0.9655 | +0.3290 / +0.1636 | 0.2773 / 0.1878 | 0.9998 | 0.2788 ± 0.0025 | **+0.7211** | 11.067 vs 2.907 (**+8.160**) |
| `02247-104` (`02247`) | `3` ET | **`target_absent`** | 0 | 0/0 | **0.070** | — | — | — | — | — | — | — | — (clean zero map) |
| `02247-104` (`02247`) | `4` RC | `ok` | 14,181 | 8/8 | 145.12 [134.54] | 3090.56 | 0.9672 | +0.0507 / -0.0123 | 0.2817 / 0.1741 | 0.9999 | 0.1853 ± 0.0025 | **+0.8146** | 11.828 vs 1.873 (**+9.954**) |
| **Present Summary (n=12)** | — | **12/12 `ok`** | — | — | **Median `142.76 s` [R2 `133.62 s`], Max `221.27 s` [R2 `212.28 s`]** | — | — | **Mean `0.0732`** | **Mean `0.1367` (max `0.2817`)** | **0.9275** | **0.2262** | **+0.7013 (`12/12`)** | **9.158 vs 1.750 (`+7.408`, `12/12`)** |

*\*Case `02194-103` ran under parallel CPU load during concurrent benchmarking; Cases `02608-105`, `02609-101`, `02092-103`, and `02247-104` ran on an idle CPU (`130.90–145.89 s` Run 1 / `125.98–134.54 s` Run 2 for all `7/7` uncontested 8-window runs).*

### 4.2 Target-Class Sensitivity (Pairwise Within-Scan Comparison, C5)

| Case ID | Class Pair | Anatomically Separated? | Pearson `r` (brain FG) | Spearman `ρ` (brain FG) | Peak Displacement (mm) |
|---|---|---:|---:|---:|---:|
| `BraTS-GLI-02194-103` | `NETC vs SNFH` | No | `-0.0198` | `+0.0277` | `63.17` |
| `BraTS-GLI-02194-103` | `NETC vs ET` | No | `+0.0279` | `+0.1493` | `13.42` |
| `BraTS-GLI-02194-103` | `NETC vs RC` | No | `+0.0995` | `+0.2640` | `16.31` |
| `BraTS-GLI-02194-103` | `SNFH vs ET` | No | `-0.0560` | `-0.0346` | `61.43` |
| `BraTS-GLI-02194-103` | `SNFH vs RC` | **Yes** | **`-0.0306`** | `+0.0787` | **`79.31`** |
| `BraTS-GLI-02194-103` | `ET vs RC` | **Yes** | **`-0.0111`** | `+0.0229` | **`24.78`** |
| `BraTS-GLI-02608-105` | `SNFH vs ET` | No | `+0.0026` | `+0.1766` | `9.49` |
| `BraTS-GLI-02608-105` | `SNFH vs RC` | **Yes** | **`-0.0010`** | `+0.1434` | **`21.12`** |
| `BraTS-GLI-02608-105` | `ET vs RC` | **Yes** | **`-0.0066`** | `+0.0410` | **`12.57`** |
| `BraTS-GLI-02609-101` | `NETC vs ET` | No | `+0.0101` | `+0.1413` | `27.28` |
| `BraTS-GLI-02092-103` | `SNFH vs RC` | **Yes** | **`-0.0120`** | `+0.0230` | **`13.93`** |
| **Mean (n=11 pairs)** | — | **5/5 separated pass** | **`+0.0003`** | **`+0.0939`** | **`31.16 mm`** |

---

## 5. Key Findings, Nuances & Open Limitations

1. **Why Scratch SwinUNETR Fails C8 Strictly (`NO-GO` for CPU Workstation UI)**:
   - Even when reusing SwinUNETR's saved native prediction and using downstream-only autograd (`decoder1 -> out` adds `< 0.1 s` backward overhead), each `128^3` FP32 forward pass through the 62.19M-parameter hierarchical 3D shifted-window transformer requires **`~16.5–18.2 s`** on an uncontested 4-thread CPU (`~22–28 s` under concurrent host load).
   - Because `11/12` present evaluations span all `8` overlapping `128^3` sliding windows, warm CPU runtime is **`130.90–145.89 s`** uncontested (`176.87–221.27 s` under load) — failing C8's predeclared `<= 120.0 s` median threshold in **both** the measured 12-eval cohort (`142.76 s` R1 / `133.62 s` R2) and the uncontested 8-window subset (`~138 s` R1 / `~133 s` R2).
   - Furthermore, standard FP32 autograd Grad-CAM on `decoder1` **OOMs on the local 4 GB GTX 1650 Max-Q GPU** (`CUDA error: out of memory`), and even FP32 `no_grad()` forward passes peak at `4,036.2 MB` (relying on Windows WDDM shared-memory paging). Consequently, SwinUNETR Grad-CAM is **not practical for local workstation UI exposure** without either a dedicated `>= 8 GB` GPU tier or a smaller architecture (`feature_size=24`).
2. **Exceptional C1–C7 Technical Sanity & Compartment Sharpness**:
   - Unlike Attention U-Net M3E (where `cew5` caused diffuse `NETC` maps with `Conc = 0.0188–0.0229`), unweighted scratch SwinUNETR yields tightly concentrated maps across **all 4 foreground classes**, including `NETC` (`Conc = 0.6231–0.8607`, `SBR = 842.97–16321.81`) and `RC` (`Conc = 0.9135–0.9912`, `SBR = 1330.84–10712.00`), with virtually zero cross-class leakage (mean pairwise `r = +0.0003`).
   - Full-model Adebayo cascading randomization covers `100.00%` of SwinUNETR's `62,192,039` parameters (`97` modules across CNN decoder/encoder `Conv3d`/`ConvTranspose3d` and SwinViT `Linear`/`LayerNorm`/`relative_position_bias_table`) and collapses similarity to mean `r = 0.1367` (max `0.2817`).
3. **Tiny `NETC` Perturbation Deletion Curve (`BraTS-GLI-02609-101`, `502` vox)**:
   - On `02609-101` `NETC` (`502` voxels), Grad-CAM deletion drops probability progressively `[0.238, 0.235, 0.323, 0.639, 1.000]` (`AOPC_prob = 0.4871` vs. random `0.2502`, `Δ = +0.2368`; `AOPC_logit = 3.192` vs. `1.167`, `Δ = +2.026`). This reflects SwinUNETR's large non-local transformer receptive field still inferring the tiny necrotic core from surrounding enhancing/edema context until `30–50%` of high-attribution context is zeroed — yet Grad-CAM still clearly outperforms random deletion on every step.
4. **Penultimate-Layer Scope & Clinical Boundary**:
   - As with Attention U-Net (`model.1.merge`) and nnU-Net (`decoder.stages.4`), `decoder1` Grad-CAM visualizes penultimate-layer positive class evidence ($\propto \text{ReLU}(\text{logit}_c - b_c)$) rather than internal SwinViT self-attention pathways. Technical sanity/sensitivity checks on 5 Fold 0 inner-val patients do **not** constitute clinical validation or outer-test evidence.

---

## 6. Owned Code, Tests & Ignored Local Artifacts

- **Tracked files owned by Scratch SwinUNETR Grad-CAM Feasibility**:
  - `src/cranovision/inference/gradcam_swin_v2.py` — frozen scratch SwinUNETR loader (SHA-256 + manifest SHA-256 + `monai==1.5.2` pin), saved-prediction alignment onto `preprocessing_v2` grid, dry-run wrapper, and image-only saved-prediction Grad-CAM reusing `gradcam_v2.py`.
  - `src/cranovision/analysis/gradcam_swin_feasibility_v2.py` — bounded Fold 0 inner-val feasibility runner (C1–C8 gate evaluation, 100%-parameter SwinUNETR Adebayo cascading randomization, VRAM-safe shared random deletion baseline, per-class `--resume` checkpointing, native overlays).
  - `tests/test_gradcam_swin_v2.py` — fast synthetic unit tests (`feature_size=12` SwinUNETR, `64^3` volumes; `6 passed`).
  - `research/training/GRADCAM_SWIN_FEASIBILITY.md` — this report.
- **Ignored local artifacts (`outputs/gradcam_swin_feasibility/`)**:
  - `outputs/gradcam_swin_feasibility/dry_run_report.json`
  - `outputs/gradcam_swin_feasibility/gradcam_swin_feasibility_results.json`
  - `outputs/gradcam_swin_feasibility/heatmaps/*.nii.gz` (`15` native-space `float32` NIfTIs, including 3 clean zero absent-target NIfTIs)
  - `outputs/gradcam_swin_feasibility/overlays/*.png` (`15` tri-planar native overlay PNGs + `summary_deletion_curves.png`)
  - `outputs/gradcam_swin_feasibility/cases/*.json` (`5` case reports + `5` shared random baseline caches) & `class_ckpts/*.json` (`15` per-class checkpoints)
