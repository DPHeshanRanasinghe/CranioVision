# Corrected Five-Class SwinUNETR Fold 0 Baseline — Results Review

**Review mode:** Read-only analysis from locally recovered artifacts under ignored `outputs/swin_unetr_latest_review/` (**zero training, zero optimizer updates, zero inference reruns, zero redundant downloads, outer test strictly locked**).  
**Review helper:** [`swin_unetr_review_v2.py`](../../src/cranovision/training/swin_unetr_review_v2.py)  
**Clean tracked notebook:** [`swin_unetr_fold0_results_review.ipynb`](swin_unetr_fold0_results_review.ipynb) *(fresh-kernel `ml_env_fixed` executed copy & 7 figures stored privately under ignored `outputs/swin_unetr_results_review/`)*  
**Protocol specification:** [`SWIN_UNETR_FOLD0_BASELINE_PROTOCOL.md`](SWIN_UNETR_FOLD0_BASELINE_PROTOCOL.md)

---

## 1. Run Provenance, Artifact Verification & Failure Separation

### Completed Run Record (Fresh Rerun — Kaggle Version 2)
- **Kaggle source:** `dpheshanranasinghe/craniovision-swinunetr-fold-0` (Kernel ID `149141318`, **Version 2**, `COMPLETE`, `NvidiaTeslaT4`, `14.56 GB`).
- **Source code commit:** `9f86df4063b254976fb8322735f150cb7a31d699` (clean tree, `pin_verified=True`).
- **Configuration:** Pinned `monai==1.5.2`, standard `SwinUNETR` (`use_v2=False`, `in_channels=4`, `out_channels=5`, `feature_size=48`, **`62,192,039`** trainable parameters, `26` non-affine `InstanceNorm3d` + `20` `LayerNorm`), **fresh random weights** with explicit seed **`20260501`**, `patch_size=(128,128,128)`, `batch_size=1`, `use_checkpoint=True`, `use_amp=True`, unweighted 5-class `SoftmaxDiceCELossV2`, `AdamW(lr=1e-4, wd=1e-4)`, `CosineAnnealingLR(T_max=50, eta_min=1e-6)`, native 41-scan inner validation every `2` epochs, pragmatic dev early stopping (`patience=5` validation checks = `10` epochs, `min_delta=0.002`).
- **Measured T4 preflight (actual `SoftmaxDiceCELossV2` + AMP + checkpointing + `AdamW`):** `1.5463 s/step` mean, peak VRAM `7,313.46 MB` allocated / `10,810.00 MB` reserved (`4,101.69 MB` headroom); 2-scan validation probe `16.931 s/scan` (`4,315.89 MB` allocated).
- **Training trajectory & stopping:** Completed **`38 / 50` epochs** (`4,484` optimizer updates = `38 × 118`; `20,171.19 s` = `5.60 h` wall time). Early stopping triggered after `5/5` consecutive validation checks (`10` epochs: displayed epochs `30, 32, 34, 36, 38`) without a qualifying improvement (`> 0.002`) over the best reference score.
- **Explicit 0-based vs. 1-based checkpoint epochs & identities:**
  - **Best checkpoint (`checkpoints/best.pt`):** 0-based epoch **`27`** / displayed epoch **`28`** (**`3,304`** updates = `28 × 118`), `754,111,652` bytes, file SHA-256 `f9f694f1...72692`, weight fingerprint `c145aca0...0feeade` (all `159` model tensors finite, matches `native_val_eval_best.json`).
  - **Final checkpoint (`checkpoints/last.pt`):** 0-based epoch **`37`** / displayed epoch **`38`** (**`4,484`** updates = `38 × 118`), `754,092,772` bytes, file SHA-256 `87f4b3d2...6b44f`, weight fingerprint `52ecb0a8...4b9a821a` (all `159` model tensors finite, matches `native_val_eval_last.json`; distinct from `best.pt`).
- **Verified artifacts:** All `9/9` JSON reports retain their exact SHA-256 hashes in `report_hashes.json`; all `82/82` saved native `.nii.gz` predictions (`41` best + `41` last) match native MRI shape/affine and contain only integer labels `0–4` (`completed_artifact_verification.json`).
- **Fresh-rerun proof (NOT resumed):** `run_metadata.json` records `resumed_from: null`, `resume_compatibility: null`, and `resume_staging_verification: null`; Kaggle Version 2 attached ONLY `nguyenthanhkhanh/brats2024-small-dataset`; and `execution_log_readable.txt` / `epoch_history.json` start at displayed epoch `1` (0-based `0`, cold-cache `446.5 s`) and run continuously through displayed epoch `38` in a single `5.60 h` session.

### Separate Record: Prior Version 1 Validation Failure & Fix
- **Kaggle Version 1** (preserved separately under ignored `outputs/swin_unetr_kaggle_recovered/`, commit `82a42772030b83f6b68e5a0b4cc7c2fc39ac5aee`) completed displayed epoch `1` (0-based `0`) and saved `checkpoints/last.pt` (`754,082,212` bytes, SHA-256 `20c2e5ff...8856e`), then failed during displayed epoch `2`'s first native validation because `evaluate_swin_unetr_native_val_v2()` passed the dataset root and unsupported `require_seg=False` to `resolve_case_paths_v2()`.
- **Correction (`9f86df4063b254976fb8322735f150cb7a31d699`):** Updated the disk-audit call to `resolve_case_paths_v2(Path(data_dir) / cid, cid, require_label=False)` and added a dedicated regression test (`test_native_validation_reads_nested_raw_modalities_for_zero_mri_audit`). No model, optimizer, loss, seed, split, or checkpoint-selection rule was changed. Version 2 was then executed as a clean fresh rerun at commit `9f86df40`.

---

## 2. Verified Fold 0 Inner-Validation Results (8 Base-ID Groups / 41 Scans)

> **Comparison framing & selection policies:** This is a **single-seed Fold 0 inner-validation comparison across different pipelines, training budgets, seeds, and checkpoint-selection rules** (outer test: `8` base-ID groups / `41` scans strictly locked). Original selection policies are preserved unchanged: SwinUNETR and M3E select `best.pt` on patient-averaged native `primary_macro_4.dice_all` (with final checkpoints reported separately), whereas both nnU-Net v2 50-epoch runs used online patch-level EMA pseudo-Dice (`best == final` at epoch `50`). Do **not** attribute differences solely to architecture.

### Headline Patient-Averaged Macro-4 Summary

| Model / Checkpoint | Updates | Macro-4 All-State Dice (95% CI) | Macro-4 Present-Ref Dice (95% CI) | Macro-4 Defined-Only HD95 (mm) | Macro-4 Penalized HD95 (mm) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **SwinUNETR Best (ep 28 / 0-based 27)** | `3,304` | **`0.6581`** (`0.5342–0.7746`) | **`0.7565`** (`0.6778–0.8314`) | `7.97` | **`56.32`** |
| SwinUNETR Final (ep 38 / 0-based 37) | `4,484` | `0.6492` (`0.5277–0.7699`) | `0.7549` (`0.6633–0.8400`) | `8.82` | `50.40` |
| **M3E Best (ep 17 / 0-based 16)** | `2,006` | `0.6065` (`0.4910–0.7186`) | `0.6847` (`0.6041–0.7615`) | `22.12` | `70.09` |
| M3E Final (ep 27 / 0-based 26) | `3,186` | `0.5680` (`0.4530–0.6929`) | `0.6989` (`0.6149–0.7779`) | `21.51` | `72.40` |
| **nnU-Net v2 Orig (ep 50, `best==final`)** | `12,500` | **`0.7461`** (`0.6533–0.8295`) | **`0.7620`** (`0.6686–0.8529`) | **`3.56`** | `58.31` |
| **nnU-Net v2 Seed2026 (ep 50, `best==final`)** | `12,500` | `0.7433` (`0.6525–0.8271`) | `0.7593` (`0.6695–0.8473`) | `3.81` | `58.44` |

*(Exact verified SwinUNETR values: Best All-State `0.6581058633`, Final All-State `0.6491918075`, Best Present-Ref `0.7564934224`, Final Present-Ref `0.7549467654`.)*

### Per-Region Patient-Averaged Dice (Present-Ref / All-State)

| Region | Group | M3E Best | **SwinUNETR Best (ep 28)** | SwinUNETR Final (ep 38) | nnU-Net Orig | nnU-Net Seed2026 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **ET** | Primary | `0.3976 / 0.4970` | **`0.4389`** `/ 0.5088` | `0.4485 / 0.4854` | `0.4074 /` **`0.6699`** | `0.3991 / 0.6616` |
| **TC** | Primary | `0.3975 / 0.4969` | **`0.4366`** `/ 0.5066` | `0.4456 / 0.4826` | `0.4052 /` **`0.6677`** | `0.3970 / 0.6595` |
| **WT** | Primary | `0.7984 / 0.7984` | `0.8902 / 0.8902` | `0.8949 / 0.8949` | `0.9124 / 0.9124` | **`0.9176 / 0.9176`** |
| **RC** | Primary | `0.7243 / 0.6338` | **`0.8374`** `/ 0.7269` | `0.8074 / 0.7338` | `0.8038 /` **`0.7346`** | `0.8037 / 0.7345` |
| **NETC** | Auxiliary | `0.0887 / 0.5863` | **`0.3090`** `/ 0.6795` | `0.3440 / 0.6339` | **`0.3111 / 0.7521`** | `0.3001 / 0.7466` |
| **SNFH** | Auxiliary | `0.7835 / 0.7835` | `0.8790 / 0.8790` | `0.8843 / 0.8843` | `0.9032 / 0.9032` | **`0.9091 / 0.9091`** |

### Defined-Only HD95 (with Contributing Counts) vs. Penalized HD95 (`337 mm`)

> **Qualification:** **Defined-only HD95** averages only over `both_present` scans and excludes empty-prediction false negatives (`FN`) and empty-reference false positives (`FP`). Always read it alongside contributing scan/patient counts and **penalized HD95**.

| Region | M3E Best Def (`sc/pt; FN,FP`) / Pen | **SwinUNETR Best Def (`sc/pt; FN,FP`) / Pen** | SwinUNETR Final Def (`sc/pt; FN,FP`) / Pen | nnU-Net Orig Def (`sc/pt; FN,FP`) / Pen | nnU-Net S26 Def (`sc/pt; FN,FP`) / Pen |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **ET** | `23.84` (`29/8; 3,5`) / `91.95` | `21.86` (`30/8; 2,5`) / **`83.26`** | `19.19` (`32/8; 0,6`) / `73.42` | `4.23` (`23/4; 9,0`) / `87.98` | `5.94` (`23/4; 9,0`) / `88.73` |
| **TC** | `23.92` (`29/8; 3,5`) / `92.03` | `22.03` (`30/8; 2,5`) / **`83.44`** | `19.40` (`32/8; 0,6`) / `73.63` | `4.40` (`23/4; 9,0`) / `88.07` | `6.13` (`23/4; 9,0`) / `88.83` |
| **WT** | `25.40` (`41/8; 0,0`) / `25.40` | `5.29` (`41/8; 0,0`) / `5.29` | `6.65` (`41/8; 0,0`) / `6.65` | `3.72` (`41/8; 0,0`) / `3.72` | **`2.93`** (`41/8; 0,0`) / **`2.93`** |
| **RC** | `21.19` (`35/7; 1,5`) / `70.99` | `6.49` (`36/7; 0,5`) / `53.30` | `5.62` (`35/7; 1,4`) / `47.91` | `6.38` (`34/7; 2,4`) / `53.48` | `6.06` (`34/7; 2,4`) / `53.29` |
| **NETC** | `17.00` (`9/4; 8,3`) / `78.88` | **`9.87`** (`13/4; 4,3`) / `46.12` | `10.47` (`15/4; 2,5`) / `57.07` | `12.69` (`11/4; 6,0`) / **`35.79`** | `13.19` (`10/4; 7,0`) / `40.79` |
| **SNFH** | `25.10` (`41/8; 0,0`) / `25.10` | `5.00` (`41/8; 0,0`) / `5.00` | `6.52` (`41/8; 0,0`) / `6.52` | `3.53` (`41/8; 0,0`) / `3.53` | **`2.79`** (`41/8; 0,0`) / **`2.79`** |

### ET & NETC Overlap, Disjoint Predictions, Misses, Empty-Ref FPs & Zero-MRI FG

| Diagnostic (41 Fold 0 Inner-Val Scans) | M3E Best | M3E Final | **SwinUNETR Best (ep 28)** | SwinUNETR Final (ep 38) | nnU-Net Orig | nnU-Net S26 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **ET overlap / disjoint / empty FN** (of 32 present) | `26 / 3 / 3` | `27 / 5 / 0` | **`26 / 4 / 2`** (`1` grp) | `26 / 6 / 0` (`0` grp) | `23 / 0 / 9` (`5` grps) | `22 / 1 / 9` (`5` grps) |
| **ET empty-ref FP** (of 9 empty scans) | `2,828v` (`5` sc) | `11,716v` (`9` sc) | `705v` (`5` sc) | `833v` (`6` sc) | **`0v`** (`0` sc) | **`0v`** (`0` sc) |
| **NETC overlap / disjoint / empty FN** (of 17 present) | `7 / 2 / 8` | `9 / 4 / 4` | **`13 / 0 / 4`** (`1` grp) | **`15 / 0 / 2`** (`1` grp) | `11 / 0 / 6` | `10 / 0 / 7` |
| **NETC TP / within-scan FP voxels** (17 present) | `368 / 2,133` | `773 / 7,807` | **`1,574`** `/ 4,945` | **`1,918`** `/ 6,158` | `1,405 /` **`837`** | `1,390 /` **`765`** |
| **NETC empty-ref FP** (of 24 empty scans) | `546v` (`3` sc) | `256v` (`6` sc) | `59v` (`3` sc) | `148v` (`5` sc) | **`0v`** (`0` sc) | **`0v`** (`0` sc) |
| **RC empty-ref FP** (of 5 empty scans) | `13,254v` (`5` sc) | `11,225v` (`5` sc) | **`44,495v`** (`5` sc) | `5,239v` (`4` sc) | `2,945v` (`4` sc) | **`2,231v`** (`4` sc) |
| **All-4-zero-MRI foreground voxels** (41 scans) | `8,411v` | `9,809v` | **`112v`** (`9` sc) | `294v` (`9` sc) | `2,227v` | `1,787v` |

### Patient-Level Macro-4 All-State Breakdown (All 8 Inner-Validation Base-ID Groups)

| Base-ID Group | Scans | M3E Best | **SwinUNETR Best (ep 28)** | SwinUNETR Final (ep 38) | nnU-Net Orig | nnU-Net S26 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `BraTS-GLI-02092` | `5` | `0.7404` | **`0.8747`** | `0.8813` | `0.7791` | `0.7796` |
| `BraTS-GLI-02103` | `7` | `0.5004` | **`0.5546`** | `0.5478` | `0.5163` | `0.4959` |
| `BraTS-GLI-02194` | `8` | `0.7402` | `0.7825` | `0.7791` | **`0.8358`** | `0.8247` |
| `BraTS-GLI-02199` | `4` | `0.3153` | `0.4399` | `0.4417` | **`0.8272`** | `0.8266` |
| `BraTS-GLI-02244` | `4` | `0.5289` | `0.4603` | `0.4442` | **`0.6015`** | `0.6003` |
| `BraTS-GLI-02247` | `4` | `0.5298` | `0.5815` | `0.4555` | **`0.7141`** | `0.7131` |
| `BraTS-GLI-02608` | `5` | `0.8636` | `0.8935` | `0.8988` | **`0.9334`** | `0.9354` |
| `BraTS-GLI-02609` | `4` | `0.6335` | `0.6780` | `0.7451` | `0.7616` | **`0.7708`** |

---

## 3. Key Findings & RC Empty-Reference False-Positive Investigation

### Complementary Performance Profile vs. M3E and nnU-Net v2
- **Strong present-reference segmentation at low update budget:** Using unweighted 5-class Dice+CE and only `3,304` optimizer updates, SwinUNETR Best achieved **Macro-4 Present-Ref Dice `0.7565`** (`+0.0718` over M3E Best `0.6847`, and within `0.0055` of nnU-Net Orig `0.7620` / `0.0028` of Seed2026 `0.7593`), led all models on **RC Present-Ref (`0.8374`)** and **ET Present-Ref (`0.4389`)**, matched nnU-Net on **NETC Present-Ref (`0.3090`**, `13/17` spatial-overlap scans, `0` disjoint, `1,574` TP voxels vs. M3E's `0.0887` and `7/17`), achieved the lowest **all-4-zero-MRI foreground leakage (`112` voxels)**, and achieved lower **Macro-4 Penalized HD95 (`56.32 mm`)** than both nnU-Net runs (`58.31` / `58.44 mm`).
- **Recovery on nnU-Net's `9` recurring ET misses:** SwinUNETR Best covered all `22/22` Seed2026-detected ET scans and recovered true spatial overlap on **`3/9`** recurring nnU-Net misses (`BraTS-GLI-02092-101` Dice `0.441`, `02092-102` Dice `0.528`, `02103-102` Dice `0.273`), explaining why SwinUNETR Best beat both nnU-Net runs on `BraTS-GLI-02092` (`0.8747` vs `0.7791`) and `BraTS-GLI-02103` (`0.5546` vs `0.5163`). On the remaining `6/9`, SwinUNETR Best produced `4` disjoint predictions (`02199-104`, `02244-101`, `02247-101`, `02247-103`) and `2` empty-prediction FNs (`02244-103`, `02244-104`).
- **Why All-State Macro-4 trails nnU-Net (`0.6581` vs `0.7461` / `0.7433`):** Almost the entire `-0.0880` All-State gap stems from **empty-reference false positives** — specifically `5/9` empty-ET scans (`705` voxels vs. `0/9` in nnU-Net) and `5/5` empty-RC scans (`44,495` voxels vs. `4/5` and `2,231–2,945` voxels in nnU-Net). Under `0/1` empty-reference Dice scoring, even small absent-class predictions drop scan region Dice from `1.0` to `0.0` (heavily impacting `BraTS-GLI-02199`, `02244`, `02247`, and `02609`).

### RC Empty-Reference FP Investigation (`44,495` vs. `5,239` Voxels)
- **Concentration:** All `5` empty-RC validation scans belong to just **2 base-ID groups** (`BraTS-GLI-02609`: `4` scans; `BraTS-GLI-02103-105`: `1` scan). `BraTS-GLI-02609` alone accounted for **`39,771 / 44,495` (`89.4%`)** of SwinUNETR Best's RC empty-reference FP voxels (`02609-101`: `6,135v`; `-102`: `9,313v`; `-103`: `12,243v`; `-104`: `12,080v`; `02103-105`: `4,724v`).
- **Measured spatial/label breakdown:** `43,192 / 44,495` (`97.1%`) of Best's RC FP voxels fell on reference **Background (`0`)** inside the nonzero MRI volume (only `1` voxel outside nonzero MRI), with `925` on `NETC` (`02609-104`), `208` on `SNFH`, and `170` on `ET`. Visually in matched native T2-FLAIR overlays (`BraTS-GLI-02609-103`, slice `z=85`), Best labeled a large T2-FLAIR-dark background space adjacent to the lesion as `RC`.
- **Shift between Epoch 28 (`best`) and Epoch 38 (`final`):** Between epochs 28 and 38, `39,198` of those `44,495` voxels (`88.1%`) reverted to Background (`0`), slashing total RC empty-ref FPs by **`-88.2%`** (`44,495 -> 5,239` voxels) and eliminating all `6,135` FP voxels on `BraTS-GLI-02609-101` (`both_empty` -> patient `02609` Macro-4 rose `0.6780 -> 0.7451`).
- **Why Epoch 28 remained the selected checkpoint (no retrospective change):** Epoch 38's stronger RC suppression simultaneously degraded true RC on `BraTS-GLI-02103` (`RC Present-Ref` `0.8374 -> 0.8074`, including `1` new RC empty-pred FN on `02103-106`), and Epoch 38 introduced a new empty-reference ET/TC FP on `BraTS-GLI-02247-104` (Macro-4 dropped `0.9469 -> 0.4514`, `-0.4955`, pulling `BraTS-GLI-02247` down `-0.1260`). Per protocol, pre-declared selection (`best.pt` at epoch 28) is preserved unchanged.

### Deterministically Selected Native-Space Overlays (Saved Predictions Only)
Rendered privately under `outputs/swin_unetr_results_review/figures/` and visually inspected:
1. **`04_overlay_et_recovery_over_nnunet_BraTS-GLI-02092-102.png` (z=91, T1c):** SwinUNETR Best (`slice ET=12v`, 3D Dice `0.5278`) and Final (`slice ET=7v`) localize small enhancing foci within SNFH that M3E Best (`0v`) and nnU-Net Seed2026 (`0v`) both missed.
2. **`05_overlay_netc_recovery_over_nnunet_and_m3e_BraTS-GLI-02103-106.png` (z=70, T1c):** SwinUNETR Best catches the `12`-voxel NETC focus (`slice NETC=7v`, 3D Dice `0.9167`, `11/12` TP) missed (`0v`) by both M3E Best and both nnU-Net runs.
3. **`06_overlay_failure_et_empty_pred_fn_BraTS-GLI-02244-104.png` (z=136, T1c):** Shared failure where a `208`-voxel ET rim (`35v` on slice) is missed (`0v`) by SwinUNETR Best, SwinUNETR Final, and nnU-Net Seed2026, while detected by M3E Best (`38v` on slice).
4. **`07_overlay_rc_empty_ref_fp_best_vs_final_BraTS-GLI-02609-103.png` (z=85, T2-FLAIR):** Directly visualizes the large ep-28 RC false-positive patch (`471v` on slice; `12,243v` 3D) over T2-FLAIR-dark background space adjacent to SNFH/ET and its `-90.8%` contraction at ep 38 (`32v` on slice; `1,126v` 3D).

---

## 4. Scientific Qualifications & Limitations

1. **Single-seed Fold 0 inner-validation scope:** Results reflect one random seed (`20260501`) on `8` held-out base-ID groups (`41` scans). This is a development baseline, not a final multi-fold benchmark; the `8`-group / `41`-scan outer test set remains strictly locked.
2. **Confounded pipeline comparison:** SwinUNETR, M3E, and nnU-Net v2 differ in framework, preprocessing, patch/batch size (`128³ bs=1` vs `160×160×128 bs=2`), optimizer/LR schedule (`AdamW/Cosine` vs `SGD/PolyLR`), deep supervision, augmentation, TTA (none vs 8-fold mirror), update budget (`3,304` vs `2,006` vs `12,500`), and selection rule. Differences cannot be attributed solely to model architecture.
3. **Dataset provenance boundary:** All `200/200` case IDs match unique `Train` records in official BraTS-GLI 2024 supplementary metadata (`syn64735496`), comprising `39` base-ID groups from Duke (`173`) and Missouri (`27`). Equivalence of mirrored MRI and segmentation voxel contents to the corrected official `v2` archive (`2024-06-17` label corrections) remains unverified.
4. **No clinical causal inference:** Observed spatial patterns (e.g., RC FP overlap with T2-FLAIR-dark background space or ET/NETC misses) are reported strictly as measured voxel/visual patterns without inferring clinical or biological causes.

---

## 5. Short Recommendation for the Next Experiment

Given the strong **complementary** error profiles between **nnU-Net v2** (high empty-reference specificity: `0` ET/NETC FPs, low RC FP `2,231–2,945v`, strong WT/SNFH `0.91–0.92`, but `9` recurring ET empty-prediction misses) and **SwinUNETR Best** (competitive Present-Ref Macro-4 `0.7565`, highest RC Present-Ref `0.8374`, `13/17` NETC overlap, and recovery of `3/9` recurring nnU-Net ET misses, but empty-reference ET/RC over-prediction under single-pass inference without TTA):

- **Recommended next controlled experiment (before ensembling or architectural edits):** Evaluate a **read-only or targeted SwinUNETR pipeline/probability-calibration check** — specifically, either **(a)** an isolated **SwinUNETR second-seed or pretrained-encoder (`model_swinvit.pt`) single-variable ablation** on Fold 0 to test whether empty-reference ET/RC specificity improves while retaining `0.75+` Present-Ref Dice, **or (b)** a strictly inner-validation-only **nnU-Net + SwinUNETR probability-ensemble feasibility study** (using saved or freshly exported inner-val softmax probabilities, keeping the outer test strictly locked) to quantify whether combining the two complementary pipelines improves both All-State Macro-4 and small-lesion ET/NETC recall simultaneously.
