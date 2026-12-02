# nnU-Net v2 Fold 0 Pilot (50-Epoch Reduced Budget) — Recovery & Results Review

**Source run:** Kaggle kernel `dpheshanranasinghe/notebook3348ff2a06`, recovered locally under git-ignored `outputs/nnunet_fold0_kaggle_recovered/`.  
**Review mode:** **Evaluation-only recovery** using saved artifacts (**zero optimizer updates, zero training reruns, zero additional inference, outer test strictly locked**).  
**Comparison framing:** Reduced-budget development pilot (`50` epochs × `250` iter/ep = `12,500` updates; standard nnU-Net uses `1,000` epochs) vs. the current Attention U-Net development reference (**M3E best**, NETC CE weight `x5`, best checkpoint at **epoch 17 / `2,006` updates** = `17 × 118`; M3E's completed 27-epoch early-stopped run reached `3,186` updates = `27 × 118`). This is a **full pipeline comparison** — architecture, optimizer, LR schedule, loss, deep supervision, augmentation, updates, and checkpoint selection all differ — scored identically in native BraTS space via shared `metrics_v2` on Fold 0 inner validation (`8` patients / `41` scans; `8`-patient / `41`-scan outer test locked).

---

## 1. Root Cause of Kaggle Post-Training Failure & Fix

- **What happened on Kaggle:** Training completed all `50` epochs (`12,500` updates; `4.73 h` wall time, median `340.0 s/epoch` on Tesla T4; preflight measured model-step mean `0.9377 s/step`, peak VRAM `7.42 GB`), and nnU-Net's `perform_actual_validation` exported all `41` inner-validation native `.nii` predictions into `fold_0/validation/`. Post-training internal scoring (`compute_metrics_on_folder`) then failed because Phase B (`nnUNetv2_preprocess`) only populated `gt_segmentations/` with the `118` training masks, while Phase C (`preprocess_val_cases_with_frozen_plans_v2`) preprocessed the `41` inner-validation cases without copying their `41` native reference masks into `nnUNet_preprocessed/Dataset501_CranioVisionBraTSF0/gt_segmentations/`.
- **Fix & regression coverage:** Added `stage_val_gt_segmentations_v2(...)` and wired it directly into `preprocess_val_cases_with_frozen_plans_v2(...)` in `src/cranovision/training/nnunet_v2_fold0_pilot.py`, asserting all inner-val masks exist in `gt_segmentations/`, zero outer-test masks are present, and frozen `dataset_fingerprint.json` / `nnUNetPlans.json` SHA-256 digests remain unchanged. Covered by both synthetic unit tests and the real `nnunetv2==2.6.4` Tier 2 integration test (which reproduces the missing-val-mask state after Phase B and verifies nnU-Net's actual `compute_metrics_on_folder` call succeeds after Phase C).

---

## 2. Recovered Artifact Integrity & Checkpoint Weight Identity

- **SHA-256 & partition verification (`verify_nnunet_recovered_artifacts_v2`):** All **`58/58`** recovered files match `recovery_verification.json` SHA-256 hashes before and after read-only evaluation; frozen train-only `dataset_fingerprint.json` (`118` training shapes) and `nnUNetPlans.json` hashes are unchanged; `splits_final.json` exactly matches Fold 0 (`23/118` train, `8/41` inner val, `0` outer test); all `41/41` saved native `.nii` predictions pass strict pre-cast integer (`{0..4}`), `LAS`, and `rtol=0.0, atol=1e-4` native affine verification.
- **Best vs. Final weight identity (`verify_nnunet_best_vs_final_weights_v2`):**
  - Both `checkpoint_best.pth` and `checkpoint_final.pth` come from epoch `50` (`_best_ema = 0.7369`; online EMA pseudo-Dice climbed monotonically through epoch 50).
  - Tensor-by-tensor check across all **`292`** `network_weights` tensors: **`0` differing tensors**, **`max_abs_weight_diff = 0.0`**, all weights finite.
  - **Decision:** Saved `fold_0/validation/` predictions represent **both** `best` and `final`; **zero additional inference was needed or run**.

---

## 3. Shared `metrics_v2` Results (Fold 0 Inner Validation: 8 Patients / 41 Scans)

### Headline Patient-Averaged Macro-4

| Metric (Patient-Averaged, Shared `metrics_v2`) | M3E Best (ep 17 / `2,006` upd; full 27-ep run = `3,186` upd) | nnU-Net v2 50ep (`best == final`, `12,500` upd) | Delta | nnU-Net 95% Bootstrap CI |
| :--- | :---: | :---: | :---: | :---: |
| **Macro-4 All-State Dice** | `0.6065` | **`0.7461`** | **`+0.1396`** | `0.6533 – 0.8295` |
| **Macro-4 Present-Ref Dice** | `0.6847` | **`0.7620`** | **`+0.0773`** | `0.6686 – 0.8529` |
| **Macro-4 Defined-Only HD95 (mm)** *(excludes empty-case failures)* | `22.12` | `3.56` | `-18.56` | — |
| **Macro-4 Penalized HD95 (mm)** *(penalizes empty-case failures)* | `70.09` | **`58.31`** | **`-11.78`** | — |
| **Patients Improved (Macro-4 All / Present-Ref)** | — | **`8/8` All / `7/8` Present-Ref** | — | — |

### Per-Region Dice Breakdown (Patient-Averaged)

| Region | Group | M3E Pres Dice | nnU-Net Pres Dice | Delta Pres | M3E All Dice | nnU-Net All Dice | Delta All |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **ET** | Primary | `0.3976` | `0.4074` | `+0.0098` | `0.4970` | **`0.6699`** | **`+0.1729`** |
| **TC** | Primary | `0.3975` | `0.4052` | `+0.0077` | `0.4969` | **`0.6677`** | **`+0.1707`** |
| **WT** | Primary | `0.7984` | **`0.9124`** | **`+0.1140`** | `0.7984` | **`0.9124`** | **`+0.1140`** |
| **RC** | Primary | `0.7243` | **`0.8038`** | **`+0.0795`** | `0.6338` | **`0.7346`** | **`+0.1008`** |
| **NETC** | Auxiliary | `0.0887` | **`0.3111`** | **`+0.2224`** | `0.5863` | **`0.7521`** | **`+0.1658`** |
| **SNFH** | Auxiliary | `0.7835` | **`0.9032`** | **`+0.1196`** | `0.7835` | **`0.9032`** | **`+0.1196`** |

### Defined-Only HD95 (with Contributing Counts) vs. Penalized HD95 (mm)

> **Important interpretation note:** **Defined-only HD95** averages only over `both_present` scans where both reference and prediction are non-empty, so it **excludes empty-prediction false negatives (FN) and empty-reference false positives (FP)**. In particular, nnU-Net's **ET defined-only HD95 (`4.23 mm`)** and **TC defined-only HD95 (`4.40 mm`)** each cover **only `23` scans / `4` patients** and exclude **`9` empty-prediction false negatives** (versus M3E's `29` scans / `8` patients with `3` FN and `5` FP). **Penalized HD95** assigns the cohort penalty (`373.13 mm`) to empty-case failures (`FN` and `FP`) and `0 mm` to `both_empty`.

| Region | M3E Defined-Only HD95 (mm) | M3E Contributing (`scans / pts`; `FN, FP`) | M3E Penalized HD95 (mm) | nnU-Net Defined-Only HD95 (mm) | nnU-Net Contributing (`scans / pts`; `FN, FP`) | nnU-Net Penalized HD95 (mm) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **ET** | `23.84` | `29 / 8` (`FN=3, FP=5`) | `91.95` | `4.23` | **`23 / 4`** (`FN=9, FP=0`) | `87.98` |
| **TC** | `23.92` | `29 / 8` (`FN=3, FP=5`) | `92.03` | `4.40` | **`23 / 4`** (`FN=9, FP=0`) | `88.07` |
| **WT** | `25.40` | `41 / 8` (`FN=0, FP=0`) | `25.40` | **`3.72`** | `41 / 8` (`FN=0, FP=0`) | **`3.72`** |
| **RC** | `21.19` | `35 / 7` (`FN=1, FP=5`) | `70.99` | **`6.38`** | `34 / 7` (`FN=2, FP=4`) | **`53.48`** |
| **NETC** | `17.00` | `9 / 4` (`FN=8, FP=3`) | `78.88` | **`12.69`** | `11 / 4` (`FN=6, FP=0`) | **`35.79`** |
| **SNFH** | `25.10` | `41 / 8` (`FN=0, FP=0`) | `25.10` | **`3.53`** | `41 / 8` (`FN=0, FP=0`) | **`3.53`** |

### NETC Spatial Overlap, Empty-Reference False Positives & Zero-MRI Foreground

| Diagnostic (41 Fold 0 Inner-Val Scans) | M3E Best | nnU-Net v2 50ep | Change |
| :--- | :---: | :---: | :---: |
| NETC scans with true spatial overlap (of 17 present) | `7/17` (`2` disjoint, `8` missed) | **`11/17`** (`0` disjoint, `6` missed) | `+4` scans |
| NETC true-positive overlap voxels (17 present scans) | `368` | **`1,405`** | **`3.8x`** |
| NETC within-scan FP voxels (17 present scans) | `2,133` | **`837`** | **`-60.8%`** |
| NETC absent-scan FP voxels (24 empty scans) | `546` (`3` scans) | **`0`** (`0` scans) | **`-100%`** |
| ET absent-scan FP voxels | `2,828` | **`0`** | **`-100%`** |
| RC absent-scan FP voxels | `13,254` | **`2,945`** | **`-77.8%`** |
| All-4-zero-MRI foreground voxels | `8,411` | **`2,227`** | **`-73.5%`** |

### Patient-Level Macro-4 Breakdown (All 8 Fold 0 Inner-Validation Patients)

| Patient ID | Scans | M3E All | nnU-Net All | Delta All | M3E Pres | nnU-Net Pres | Delta Pres |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `BraTS-GLI-02092` | `5` | `0.7404` | `0.7791` | `+0.0387` | `0.7122` | `0.7688` | `+0.0566` |
| `BraTS-GLI-02103` | `7` | `0.5004` | `0.5163` | `+0.0159` | `0.5205` | `0.5400` | `+0.0195` |
| `BraTS-GLI-02194` | `8` | `0.7402` | `0.8358` | `+0.0956` | `0.7402` | `0.8358` | `+0.0956` |
| `BraTS-GLI-02199` | `4` | `0.3153` | **`0.8272`** | **`+0.5119`** | `0.5431` | `0.7975` | `+0.2544` |
| `BraTS-GLI-02244` | `4` | `0.5289` | `0.6015` | `+0.0727` | `0.6424` | `0.5954` | `-0.0471` |
| `BraTS-GLI-02247` | `4` | `0.5298` | `0.7141` | `+0.1843` | `0.6107` | `0.6929` | `+0.0822` |
| `BraTS-GLI-02608` | `5` | `0.8636` | `0.9334` | `+0.0698` | `0.8636` | `0.9334` | `+0.0698` |
| `BraTS-GLI-02609` | `4` | `0.6335` | `0.7616` | `+0.1280` | `0.8447` | `0.9321` | `+0.0874` |

---

## 4. Qualitative Findings & Honest Limitations

- **Deterministically selected matched triplanar overlays** (rendered in `research/training/nnunet_v2_fold0_results_review.ipynb`, stored privately under `outputs/nnunet_fold0_results_review/figures/`):
  1. `BraTS-GLI-02609-103` (*largest NETC gain*): tiny `133`-voxel NETC core rose from Dice `0.157` (`12` TP, M3E) to **`0.808`** (`122` TP, nnU-Net 50ep) while eliminating M3E's `1,630`-voxel spurious RC prediction.
  2. `BraTS-GLI-02194-104` (*remaining NETC challenge*): `758`-voxel NETC core was missed (`0` TP) by both pipelines, though nnU-Net sharply improved `RC` (`0.87` vs `0.48`) and `ET` (`0.63` vs `0.50`).
  3. `BraTS-GLI-02199-101` (*largest patient gain*): M3E produced widespread posterior false positives (`ET=1,690v`, `NETC=29v` on absent refs -> Macro-4 All `0.272`), whereas nnU-Net achieved **`0.967`** with `0` ET/NETC FP.
  4. `BraTS-GLI-02244-104` (*worst scan delta*): a small `208`-voxel ET rim was detected by M3E (`ET=234v`, `D=0.62`, Macro-4 All `0.745`) but missed by nnU-Net (`ET=0v`, Macro-4 All `0.476`, `RC D=0.97` vs `0.94`), explaining `BraTS-GLI-02244`'s `-0.0471` Present-Ref delta.
- **Key interpretation & limitations:**
  - Even at a reduced `50`-epoch budget (with **unweighted** CE+Dice and still-rising EMA pseudo-Dice), nnU-Net v2 substantially outperformed M3E across all `8/8` patients on Macro-4 All-State (`0.6065 -> 0.7461`), tripled NETC Present-Ref Dice (`0.0887 -> 0.3111`), and drove both ET and NETC empty-reference false positives to `0` voxels.
  - **Qualified HD95 interpretation:** On full-coverage regions (`WT`: `25.40 -> 3.72 mm`, `SNFH`: `25.10 -> 3.53 mm` across all `41/41` scans / `8/8` patients, where defined-only equals penalized) and on `RC` (defined-only `21.19 -> 6.38 mm` across `34` scans / `7` patients; penalized `70.99 -> 53.48 mm`) and `NETC` (defined-only `17.00 -> 12.69 mm` across `11` scans / `4` patients; penalized `78.88 -> 35.79 mm`), boundary error improved markedly. By contrast, on **`ET`** and **`TC`**, nnU-Net's low defined-only HD95 (`4.23` and `4.40 mm`) reflects only the **`23` detected scans / `4` patients** while excluding **`9` empty-prediction false negatives**; when empty-case failures are included, **penalized HD95** improves only modestly (`ET: 91.95 -> 87.98 mm`; `TC: 92.03 -> 88.07 mm`; `Macro-4: 70.09 -> 58.31 mm`).
  - Small-lesion sensitivity on challenging ET (`Present-Ref 0.4074`, `9` empty-prediction FN scans) and `6/17` missed NETC scans remains an open limitation, and online EMA pseudo-Dice was still climbing at epoch 50. Any future longer-budget (`e.g., 150–250` epochs) or multi-fold nnU-Net investigation remains a separate decision; the outer test set (`8` patients / `41` scans) remains strictly locked.
