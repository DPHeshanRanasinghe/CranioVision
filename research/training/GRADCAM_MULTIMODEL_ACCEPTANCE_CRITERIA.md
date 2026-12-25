# Predeclared Acceptance Criteria — Multi-Model Corrected 5-Class Grad-CAM Feasibility (`nnU-Net v2` & `SwinUNETR`)

> **Recorded prior to running any nnU-Net v2 or scratch SwinUNETR Grad-CAM evaluation.**  
> Branch: `feature/ensemble-and-gradcam-v2` (continuing from `14094cb4`, which already validated and gated Attention U-Net M3E Grad-CAM on `model.1.merge`).  
> Partition: **Fold 0 inner validation (`val_cases`) ONLY** (`data/splits/brats_gli_2024_5fold_patient_grouped_v1.json`). The **41-scan / 8-patient outer-test partition remains strictly locked and untouched**.  
> Epistemic boundary: All criteria below are **technical sanity and sensitivity checks**. Passing supports only an **opt-in, asynchronous, explicitly experimental model-specific viewer overlay**; clinical validity, diagnostic utility, and external generalization remain open.

---

## 1. Frozen Checkpoints & Pipeline Preservation Contract

Each model is evaluated independently under its **own** original frozen preprocessing, patch dimensions, native-space restoration, and **own** saved Fold 0 inner-validation prediction as target support $\Omega_c = \{x : \hat{y}_{\text{model}}(x) = c\}$:

| Model | Frozen Checkpoint (SHA-256) | Preprocessing & Patch Geometry | Saved Prediction Support Source (Read-Only) |
| :--- | :--- | :--- | :--- |
| **nnU-Net v2 (50-ep pilot)** | `fold_0/checkpoint_best.pth` (`db920fce0a5570266c49a2a0d3a58f59c84447c421347bffd95477ff476d3b80`), `dataset.json` (`21d2fd8a...`), `plans.json` (`0f82bdaf...`), `nnunetv2==2.6.4` | Frozen `nnUNetPlans.json` (`3d_fullres`, `DefaultPreprocessor`, `transpose_forward`, nonzero bbox crop, per-channel z-score, patch `[160, 160, 128]`, `tile_step_size=0.5`, Gaussian blend, `deep_supervision=False`, inverse uncrop + `transpose_backward` to native grid) | `nnunet_fold0_kaggle_recovered/.../fold_0/validation` (`checkpoint_best == checkpoint_final`) |
| **SwinUNETR (scratch baseline)** | `swin_unetr_fold0_baseline/checkpoints/best.pt` (`f9f694f131babd529e9e8d2feec1c73ace9a7b31797fb4fa2440de16fac72692`), `swin_unetr_f48`, `monai==1.5.2` | Image-only `preprocessing_v2.preprocess_loaded_case(..., include_label=False)` (`RAS`, foreground crop, per-channel z-score, symmetric pad, `roi_size=(128, 128, 128)`, `overlap=0.5`, Gaussian blend, `restore_to_native`) | `swin_unetr_latest_review/outputs/swin_unetr_fold0_baseline/native_preds_best` |

---

## 2. Bounded Fold 0 Inner-Validation Evaluation Panel (Identical Across All 3 Models)

Five scans from five distinct Fold 0 inner-validation patients (`12` predicted-present + `3` predicted-absent = `15` case-class evaluations per model; `0` outer-test scans):

| Case ID | Patient Group | Evaluated Target Classes | Present / Absent Roles (Verified on Saved Predictions of Both Models) |
| :--- | :--- | :--- | :--- |
| `BraTS-GLI-02194-103` | `BraTS-GLI-02194` | `3` (ET), `4` (RC), `2` (SNFH), `1` (NETC) | All 4 foreground classes present in both nnU-Net and SwinUNETR (6 within-scan class pairs) |
| `BraTS-GLI-02608-105` | `BraTS-GLI-02608` | `3` (ET), `4` (RC), `2` (SNFH) | 3 present classes (3 within-scan class pairs) |
| `BraTS-GLI-02609-101` | `BraTS-GLI-02609` | `3` (ET), `1` (NETC) | Small/moderate focal ET + NETC pair |
| `BraTS-GLI-02092-103` | `BraTS-GLI-02092` | `3` (ET), `1` (NETC), `4` (RC), `2` (SNFH) | **Predicted-absent ET & NETC** (`target_absent`) + present RC & SNFH |
| `BraTS-GLI-02247-104` | `BraTS-GLI-02247` | `3` (ET), `4` (RC) | **Predicted-absent ET** (`target_absent`) + present RC |

---

## 3. Predeclared Pass / Fail Acceptance Criteria (Applied Independently Per Model)

A model is eligible for an **opt-in, asynchronous, experimental model-specific UI control** (`CONDITIONAL GO`) **only if ALL 8 criteria below pass**; otherwise its verdict is **`NO-GO (withhold from UI)`** and its findings stay strictly in research documentation.

| # | Criterion | Predeclared Threshold / Requirement |
| :---: | :--- | :--- |
| **C1** | **Decoder Layer Dry-Run Verification** | Inspect candidate decoder modules (explicitly comparing pre-InstanceNorm `.conv` vs. post-InstanceNorm/nonlinearity decoder blocks across full-res and coarser decoder stages) with real forward activations and backward gradients on a Fold 0 inner-val patch. Selected layer must have verified tensor shapes `(1, C, d, h, w)`, finite values, no InstanceNorm GAP gradient collapse (`instancenorm_gap_collapsed == False`), and `patch_raw_max > 1e-8` across foreground classes. |
| **C2** | **Native-Space Geometry & Finiteness** | `15/15` outputs are finite, strictly in `[0, 1]`, match native MRI shape `(182, 218, 182)`, native affine (`max_abs_diff <= 1e-5`), axcodes (`LAS`), and have `0.0` mass outside native brain foreground. `12/12` present targets are nontrivial (`status == "ok"`, `raw_max > 1e-8`). |
| **C3** | **Strict Absent-Target & Uninformative Guards** | `3/3` predicted-absent targets (`|\Omega_c| == 0`) return `status == "target_absent"`, an all-zero native heatmap, and an explicit reason without fabricating attribution. Non-finite or `raw_max <= 1e-8` maps trigger `status == "uninformative"` with a zero map. |
| **C4** | **Repeatability & Weight Immutability** | `12/12` present evaluations match across two independent runs under identical settings (`max_abs_diff <= 1e-5`, `Pearson r >= 0.9999`). Model parameter SHA-256 before vs. after evaluation is bit-identical (`0` weight drift); hooks cleaned up; `eval()` mode restored. |
| **C5** | **Target-Class Sensitivity** | Across the `11` within-scan pairs, distinct predicted classes produce distinct heatmaps: mean within-scan pairwise `Pearson r < 0.70`, and anatomically separated pairs (`ET vs RC`, `SNFH vs RC`) show `Pearson r < 0.50` and peak displacement `> 5.0 mm`. |
| **C6** | **Parameter Randomization Sanity Check (Adebayo, Fixed $\Omega_c$)** | Holding the original model's predicted support $\Omega_c$ and scalar objective $S_c = \sum_{x \in \Omega_c} \text{logit}_c(x)$ strictly fixed (seed `20260511`), full-model cascading randomization reduces attribution similarity to mean `Pearson r < 0.50` (and `< 0.65` on every individual present evaluation). |
| **C7** | **Perturbation Deletion Sensitivity vs. 3-Seed Random Baseline (Fixed $\Omega_c$)** | Holding original $\Omega_c$ and objective fixed, deletion budget `(0.05, 0.10, 0.20, 0.30, 0.50)` zeroing all 4 z-scored MRI channels inside active-patch brain foreground vs. 3-seed random deletion (`seeds = [20260501, 20260502, 20260503]`): Grad-CAM beats the random baseline on `>= 11/12` (`>= 90%`) present evaluations in **both** `AOPC_prob` (`ΔAOPC_prob > 0`) and `AOPC_logit` (`ΔAOPC_logit > 0`), with mean `ΔAOPC_prob >= +0.10`. |
| **C8** | **Asynchronous Workstation Practicality (CPU)** | Reusing the model's saved native prediction on local CPU (`4–6` threads) without OOM: warm Grad-CAM median runtime `<= 120 s` and max runtime `<= 180 s` (eligible ONLY for **opt-in asynchronous background execution** with clear model/class/layer/experimental labels, never blocking synchronous HTTP or default-on display). |

---

## 4. UI Safety Invariants (If Either Model Passes C1–C8)

1. **Per-model gating:** Expose Grad-CAM ONLY for models with a verified `PASS / CONDITIONAL GO` verdict (currently `attention_unet`; `nnunet` and `swin_unetr` added independently ONLY if each passes C1–C8).
2. **Strict cross-model isolation:** Switching the selected model MUST immediately clear the previous model's attribution state/overlay so no model's heatmap is ever shown on another model's prediction.
3. **Transparent provenance banner:** Any active Grad-CAM view must explicitly display **Model name**, **Target class**, **Exact target layer name**, and **Experimental / non-clinical status** (and suppress the overlay cleanly on `target_absent` / `uninformative`).
