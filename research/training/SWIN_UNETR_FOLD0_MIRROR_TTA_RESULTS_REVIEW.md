# CranioVision — Controlled SwinUNETR Fold 0 Mirror TTA Results Review (Read-Only)

**Date:** December 2026  
**Scope:** Strictly read-only review of the completed controlled 8-view spatial-flip mirror test-time augmentation (TTA) experiment on the frozen SwinUNETR Fold 0 `best.pt` checkpoint (**zero training, zero optimizer updates, zero inference reruns, zero postprocessing/threshold tuning/checkpoint reselection, outer test strictly locked**).  
**Primary Decision:** **Preserve ordinary 1-view inference (`Macro-4 All-State Dice = 0.6581058633`) as the current SwinUNETR Fold 0 reference.** Eight-view mirror TTA produced **mixed results with no overall improvement** (`0.6450937996`, delta `-0.013012`) at `~3.77×` inference runtime (`41.61 min`).

---

## 1. Run Provenance & Independent Artifact Verification

| Field | Verified Value |
|---|---|
| **Kaggle Source** | `dpheshanranasinghe/craniovision-controlled-swinunetr-fold-0-mirror` (**ID `150406020`**, **Version `2`**, `COMPLETE`, `NvidiaTeslaT4`) |
| **Source Code Commit** | `ba6ad1c37a649dbea32b2769a405c52ee26687b6` (`monai==1.5.2`) |
| **Execution Flags** | `RUN_PREFLIGHT_2SCAN = False`, `RUN_FULL_TTA_EVAL = True` (full 41-scan inner validation; outer test `8` groups / `41` scans **LOCKED**) |
| **Frozen Reference Checkpoint** | SwinUNETR `best.pt` — 0-based epoch `27` / displayed epoch `28`, `3,304` optimizer updates |
| **Checkpoint File SHA-256** | `f9f694f131babd529e9e8d2feec1c73ace9a7b31797fb4fa2440de16fac72692` (exact match to frozen baseline) |
| **Checkpoint Weights SHA-256** | `c145aca0c3daac80aa7fc747cf5cadd5ac28fb87af4c519bc56ae44130feeade` (`weights_unchanged_verified = True`) |
| **Recovered Reports Verified** | `3/3` JSON reports (`baseline_vs_tta8_comparison.json`, `native_val_eval_best_mirror_tta8.json`, `tta_protocol_config.json`) match `report_hashes.json` SHA-256 bit-for-bit |
| **Recovered Predictions Verified** | `41/41` `native_preds_tta8/*.nii.gz` recovered and verified: SHA-256 hashed (`prediction_hashes.json`), exact native MRI shape & affine match (`atol=1e-4`), integer labels strictly in `{0, 1, 2, 3, 4}`, independently recomputed per-case Macro-4 Dice matches `native_val_eval_best_mirror_tta8.json` (`max abs diff = 0.00e+00`) |
| **Identity-Only Parity Check Scope** | Verified on **ONLY `2/41` scans** (`BraTS-GLI-02092-101`, `BraTS-GLI-02092-102`; `exact_voxel_match = True`, `max abs Macro-4 Dice diff = 0.00e+00`). **Do not interpret or imply that all 41 scans were identity-checked.** |
| **Inference Runtime & Peak VRAM** | Baseline 1-view: `662.74 s` (`11.05 min`) vs. Mirror TTA 8-view: **`2,496.39 s` (`41.61 min`, `3.77×`)**; Peak GPU VRAM allocated **`4,076.37 → 4,045.34 MB`** (`5,926.0 MB` reserved; streaming CPU accumulation held VRAM flat) |

---

## 2. Headline & Per-Region Comparison (Fold 0 Inner Val: 8 Patient Groups / 41 Scans)

### 2.1 Headline Macro-4 Metrics (Patient-Averaged)

| Metric | Baseline 1-View (Ep 28 Frozen) | Mirror TTA 8-View (Ep 28 Frozen) | Delta (TTA − Base) | Interpretation |
|---|---:|---:|---:|---|
| **Macro-4 All-State Dice (Primary)** | **`0.6581058633`** | `0.6450937996` | **`-0.013012`** | Regressed (`96.1%` driven by 2 ET voxels on `02092-105`) |
| **Macro-4 Present-Ref Dice** | `0.756493` | `0.756286` | `-0.000207` | Essentially flat |
| **Macro-4 Defined-Only HD95** | `7.966 mm` | `8.259 mm` | `+0.294 mm` | Slightly worse |
| **Macro-4 Penalized HD95 (`337 mm`)** | `56.322 mm` | **`60.820 mm`** | **`+4.498 mm`** | Worse (`93.7%` driven by `02092-105`) |

### 2.2 Per-Region Dice and Separated HD95 (Defined-Only with Contributing Counts vs. Penalized)

| Region | All-State Dice (Base → TTA, Δ) | Present-Ref Dice (Base → TTA, Δ) | Defined-Only HD95 (Base → TTA) `[Contributing Scans/Pts; Excl. FN, FP]` | Penalized HD95 `337 mm` (Base → TTA, Δ) |
|---|---|---|---|---|
| **ET** | `0.5088 → 0.4785` (`-0.0303`) | `0.4389 → 0.4327` (`-0.0062`) | `21.86 → 22.53 mm` `[30 sc / 8 pts; FN=2, FP: 5→6]` | `83.26 → 92.48 mm` (`+9.22 mm`) |
| **TC** | `0.5066 → 0.4763` (`-0.0302`) | `0.4366 → 0.4306` (`-0.0061`) | `22.03 → 22.69 mm` `[30 sc / 8 pts; FN=2, FP: 5→6]` | `83.44 → 92.64 mm` (`+9.20 mm`) |
| **WT** | `0.8902 → 0.8922` (`+0.0021`) | `0.8902 → 0.8922` (`+0.0021`) | `5.29 → 5.38 mm` `[41 sc / 8 pts; FN=0, FP=0]` | `5.29 → 5.38 mm` (`+0.09 mm`) |
| **RC** | `0.7269 → 0.7333` (`+0.0064`) | **`0.8374 → 0.8455` (`+0.0080`)** | `6.49 → 5.85 mm` `[36 sc / 7 pts; FN=0, FP=5→5]` | `53.30 → 52.78 mm` (`-0.52 mm`) |
| **NETC** | `0.6795 → 0.6928` (`+0.0132`) | `0.3090 → 0.2989` (`-0.0101`) | `9.87 → 9.86 mm` `[13 sc / 4 pts; FN=4, FP: 3→2]` | `46.12 → 40.90 mm` (`-5.22 mm`) |
| **SNFH** | `0.8790 → 0.8819` (`+0.0028`) | `0.8790 → 0.8819` (`+0.0028`) | `5.00 → 5.10 mm` `[41 sc / 8 pts; FN=0, FP=0]` | `5.00 → 5.10 mm` (`+0.10 mm`) |

*Full-precision RC Present-Ref Dice:* `0.837446 → 0.845463` (`+0.008017`).

### 2.3 ET & NETC Spatial Overlap, Disjoint Predictions, and Empty-Prediction Misses

Mirror TTA left **all** present-reference detection/miss counts completely unchanged:
- **ET (`32` present scans):** Spatial overlap / disjoint / empty-prediction FN = **`26 / 4 / 2 → 26 / 4 / 2`** (unchanged).
- **NETC (`17` present scans):** Spatial overlap / disjoint / empty-prediction FN = **`13 / 0 / 4 → 13 / 0 / 4`** (unchanged).

### 2.4 Patient-Level Distribution (`4` Improved vs. `4` Regressed; `0` Unchanged)

| Patient ID | Scans | Macro-4 All (Base → TTA, Δ) | Macro-4 Pres-Ref (Base → TTA, Δ) | Direction |
|---|---:|---:|---:|---|
| `BraTS-GLI-02092` | 5 | `0.8747 → 0.7738` (**`-0.1009`**) | `0.8648 → 0.8639` (`-0.0008`) | Regressed (empty-ET 2v flip on `-105`) |
| `BraTS-GLI-02103` | 7 | `0.5546 → 0.5429` (`-0.0117`) | `0.5760 → 0.5638` (`-0.0122`) | Regressed (`-102` ET shrinkage) |
| `BraTS-GLI-02194` | 8 | `0.7825 → 0.7858` (`+0.0033`) | `0.7825 → 0.7858` (`+0.0033`) | Improved |
| `BraTS-GLI-02199` | 4 | `0.4399 → 0.4427` (`+0.0028`) | `0.7752 → 0.7801` (`+0.0048`) | Improved |
| `BraTS-GLI-02244` | 4 | `0.4603 → 0.4635` (`+0.0032`) | `0.5748 → 0.5786` (`+0.0038`) | Improved |
| `BraTS-GLI-02247` | 4 | `0.5815 → 0.5799` (`-0.0016`) | `0.6812 → 0.6793` (`-0.0019`) | Regressed |
| `BraTS-GLI-02608` | 5 | `0.8935 → 0.8925` (`-0.0010`) | `0.8935 → 0.8925` (`-0.0010`) | Regressed |
| `BraTS-GLI-02609` | 4 | `0.6780 → 0.6797` (`+0.0017`) | `0.9040 → 0.9063` (`+0.0023`) | Improved |

At the scan level (`41` scans): `23` improved, `18` regressed, `0` unchanged. Top-5 scan regressions: `02092-105` (`-0.5001`), `02103-102` (`-0.0944`), `02103-103` (`-0.0158`), `02103-105` (`-0.0106`), `02194-102` (`-0.0081`). Top-5 scan improvements: `02103-100` (`+0.0283`), `02194-104` (`+0.0150`), `02103-101` (`+0.0130`), `02194-106` (`+0.0093`), `02194-107` (`+0.0083`).

---

## 3. Deep-Dive: `BraTS-GLI-02092-105` & FP Voxel Burden vs. Scan-Level Specificity

### 3.1 Exact Voxel-Level Cause and Mathematical Decomposition of `BraTS-GLI-02092-105`

On `BraTS-GLI-02092-105` (an ET-empty and NETC-empty reference scan; baseline predicted `0` ET voxels, `WT = 0.9565`, `RC = 0.9696`), 8-view mirror TTA introduced **exactly 2 contiguous ET voxels** (`2 mm³`) on native axial slice `z = 114`:

| Voxel | Native `(x, y, z)` | Reference GT | Baseline 1-View | Mirror TTA 8-View | Native `T1c` / `T2-FLAIR` | All-4-Zero MRI? |
|---:|---|---|---|---|---:|---|
| 1 | `(109, 155, 114)` | `SNFH` (`2`) | `SNFH` (`2`) | `ET` (`3`) | `3472.57` / `1682.65` | `False` |
| 2 | `(109, 156, 114)` | `SNFH` (`2`) | `SNFH` (`2`) | `ET` (`3`) | `3472.96` / `1768.88` | `False` |

Because `TC = NETC ∪ ET` and `NETC` is also absent on this scan, those 2 voxels simultaneously flipped **both** `ET` (`1.0 → 0.0`, `both_empty → false_positive`) and `TC` (`1.0 → 0.0`, `both_empty → false_positive`):
- **Case Macro-4 All-State Dice:** `0.981512 → 0.481408` (**`-0.500104`**; pure ET+TC binary flip = `-0.500000`).
- **Patient `BraTS-GLI-02092` (5 scans):** `-0.500104 / 5 = -0.100021` (out of patient delta `-0.100877`).
- **Cohort Macro-4 All-State Dice (8 patients):** `-0.500104 / 40 = -0.012503` (pure ET+TC flip = **`-0.012500`**), accounting for **`96.1%`** of the entire `-0.013012` cohort Macro-4 drop. The remaining 40 scans netted `-0.000509` (effectively zero).
- **Cohort Penalized Macro-4 HD95 (`337 mm`):** Adding `337 mm` penalty to both ET and TC (`+168.5 mm` on the scan's 4-region average) contributed **`+4.2125 mm`** (`+4.213 mm` total case shift), accounting for **`93.7%`** of the `+4.498 mm` cohort Penalized HD95 increase.

### 3.2 Critical Distinction: Empty-Reference FP Voxel Burden vs. Scan-Level Specificity

Mirror TTA demonstrates why **total empty-reference FP voxel burden** and **scan-level empty-reference specificity** must be evaluated separately under BraTS All-State metrics:

| Region (`n` Empty-Ref Scans) | FP Voxel Burden (Base → TTA, Δ) | FP Scans (Base → TTA) | Scan-Level Specificity (Base → TTA) | Takeaway |
|---|---:|---:|---:|---|
| **ET (`9`)** | `705 → 615` (**`-90v / -12.8%`**) | `5 → 6` | `0.4444 → 0.3333` (**worsened**) | Lower voxel burden, worse specificity due to `2v` on `02092-105` |
| **RC (`5`)** | `44,495 → 38,154` (**`-6,341v / -14.3%`**) | `5 → 5` | `0.0000 → 0.0000` (unchanged) | Meaningful voxel drop, yet all 5 empty-RC scans still positive |
| **NETC (`24`)** | `59 → 86` (**`+27v / +45.8%`**) | `3 → 2` | `0.8750 → 0.9167` (**improved**) | Higher voxel burden, better specificity (+0.0132 NETC All-State) |
| **All-4-Zero-MRI FG** | `112 → 85` (**`-27v / -24.1%`**) | — | — | Fewer background-void foreground predictions |

---

## 4. Matched Native-Space Overlay Findings (Saved Predictions Only)

Four matched native overlays (generated under ignored `outputs/swin_unetr_tta_results_review/figures/` and visually verified) illustrate both regressions and improvements without clinical causal inference:
1. **`BraTS-GLI-02092-105` (largest regression, `-0.5001`, slice `z=114`, T1c + 45×45 zoom):** The 2 new ET voxels sit inside reference `SNFH` near the posterior margin of the resection cavity; WT (`0.9541`) and RC (`0.9715`) remain visually well-aligned, highlighting extreme binary metric sensitivity to a 2-voxel boundary flip.
2. **`BraTS-GLI-02103-102` (largest present-reference regression, `-0.0944`, slice `z=62`, T1c):** Mirror TTA shrank a small enhancing focus (`slice ET: 16v → 2v` vs. `36v` GT; `ET` & `TC` `0.2731 → 0.0372`), even while improving `RC` (`0.5653 → 0.6603`) on the same scan.
3. **`BraTS-GLI-02103-100` (largest scan-level improvement, `+0.0283`, slice `z=54`, T2-FLAIR):** Mirror TTA improved `RC` (`0.4766 → 0.5554`, `+0.0788`) and `WT` (`0.8703 → 0.8967`, `+0.0264`) alongside small `ET`/`TC` gains (`+0.0038`/`+0.0042`).
4. **`BraTS-GLI-02609-104` (largest RC empty-ref FP reduction, slice `z=94`, T2-FLAIR):** Mirror TTA trimmed the false-positive RC region overlapping dark ventricular space (`12,080 → 9,556` total scan voxels, `-2,524v`; `slice RC: 518v → 401v`), yet `9,556` FP voxels remain, keeping scan-level RC specificity at `0/5`.

---

## 5. Limitations, Qualifications & Next-Experiment Recommendation

### Scientific Qualifications
- **Single-seed Fold 0 inner-validation scope:** Results reflect one random seed (`20260501`) on one split (`8` groups / `41` scans; outer test locked). Generalization to other seeds, folds, or architectures is not established.
- **No postprocessing or reselection applied:** Removing 2-voxel ET components post hoc was intentionally avoided to preserve the strict single-variable TTA test; we do not cherry-pick Present-Ref metrics or reselect checkpoints.
- **Dataset provenance boundary:** `200/200` case IDs match official BraTS-GLI 2024 training metadata (`syn64735496`), but voxel-level equivalence of the local 200-case archive to the corrected official `v2` release remains unverified.

### Bounded Next-Experiment Recommendation (Do Not Implement or Launch Yet)
Because 8-view mirror TTA did not improve present-reference ET/NETC detection (`26/4/2` and `13/0/4` unchanged), left RC empty-reference specificity at `0/5`, and incurred `3.77×` inference cost (`41.61 min`), further inference-only TTA or ad-hoc postprocessing on the from-scratch `3,304`-update SwinUNETR checkpoint is low-yield.  
**Recommended next bounded experiment:** A **controlled single-variable SwinUNETR Fold 0 training ablation using provenance-verified self-supervised pretrained SwinUNETR encoder weights** under the exact same patient-grouped Fold 0 split, preprocessing, 5-class loss, ordinary 1-view inference (`0.6581058633` reference), shared native-space metrics, and locked outer test — testing whether initializing the `62.2M`-parameter ViT backbone from pretrained medical 3D weights directly resolves the small-ET localization and `RC` empty-reference specificity limitations that mirror TTA could not fix. *(Stopped here pending user approval.)*
