# Three-Model Hard-Mask Ensemble — Fold 0 Inner-Validation Benchmark (v2)

**Decision Verdict:** **`UI Gate: FAIL (withhold from UI)`**  
**Benchmark Mode:** Evaluation-only on verified saved native-space predictions (**zero training, zero optimizer updates, zero inference reruns, outer test strictly locked**).  
**Fusion Rule:** Deterministic voxel-wise 3-model hard-mask majority vote (`src/cranovision/inference/ensemble_v2.py`, `fuse_hard_masks_majority_v2`) across `(attention_unet, nnunet, swin_unetr)` with fixed prespecified tie-breaker **`nnunet`**. Discrete masks are never treated as probabilities and legacy weights are never reused.  
**Benchmark Runner:** `src/cranovision/analysis/ensemble_benchmark_v2.py`  
**Local Ignored Artifacts:** `outputs/ensemble_fold0_benchmark/` (`fused_predictions/*.nii.gz`, `benchmark_summary.json`, `per_case_metrics.json`, `tie_break_analysis.json`)

---

## 1. Protocol, Artifact Integrity & Baseline Consistency Verification

### Cohort Partition & Outer-Test Lock
- **Split Manifest:** `data/splits/brats_gli_2024_5fold_patient_grouped_v1.json` (`manifest_structure_sha256 = ce8c59dc4cd02e7c98eab9651c532a97939cbfb8ee3746f4afdc297ef926283f`).
- **Evaluated Partition:** Fold 0 **inner validation ONLY** (`8` base-ID groups / `41` scans).
- **Outer Test Lock:** Fold 0 outer test (`8` base-ID groups / `41` scans) had **`0` scans touched** and was explicitly rejected by `enforce_fold0_inner_val_only_v2` across all three prediction directories.

### Verified Read-Only Artifact SHA-256 Digests (`5/5` Matched)

| Artifact | Verified SHA-256 | Size (bytes) | Status |
| :--- | :--- | :---: | :---: |
| Attention U-Net M3E `best.pt` | `469023f6bdd36877f8ecde3dbff91280a5c7c05e61da3efb9a5696f5f458d600` | `283,741,064` | MATCH |
| nnU-Net v2 50ep `checkpoint_best.pth` *(weights == final)* | `db920fce0a5570266c49a2a0d3a58f59c84447c421347bffd95477ff476d3b80` | `249,752,191` | MATCH |
| nnU-Net v2 50ep `dataset.json` | `21d2fd8aae899b43342c7f9b3573b35ec368564f1ddbc897805904c635186c98` | `1,114` | MATCH |
| nnU-Net v2 50ep `plans.json` | `0f82bdaf2fe7128c042cdcdf0dd07a8347e2014193583e6d02ea22b974a6c7f4` | `11,751` | MATCH |
| SwinUNETR Scratch `best.pt` | `f9f694f131babd529e9e8d2feec1c73ace9a7b31797fb4fa2440de16fac72692` | `754,111,652` | MATCH |

*(Informational: `nnunet_checkpoint_final.pth` SHA-256 `4410109cc6e130f812f0626c4a1f42ba609aa020d880608ce17d1e5158916e7a`, `249,752,413` bytes; prior tensor-by-tensor audit verified `0` differing weight tensors vs. `checkpoint_best.pth`.)*

### Geometry & Raw-Label Validation (`41/41` Scans, `0` Errors)
- All `41/41` prediction triplets passed `validate_matched_prediction_triplet_v2` against the audited native reference NIfTI grid:
  - Exact 3D shape match (`(182, 218, 182)`), identical `LAS` orientation, finite affines, pre-cast raw integer labels in `{0, 1, 2, 3, 4}` via `labels_v2.validate_raw_labels`.
  - Affine tolerance `rtol = 0.0, atol = 1e-5`: observed **`max_triplet_affine_abs_diff = 0.0`**, **`max_reference_affine_abs_diff = 0.0`**.

### Unified HD95 Penalty Policy & Baseline Consistency Check
- **Unified HD95 Penalty (`metrics_v2.DEFAULT_HD95_PENALTY_MM = 337.0` mm):** All four outputs (`attention_unet`, `nnunet`, `swin_unetr`, `ensemble`) were recomputed together from scratch via `src/cranovision/training/metrics_v2.py` (`evaluate_case_v2` + `aggregate_cohort_metrics_v2`, `n_bootstrap = 2000`, `seed = 2024`, `95%` patient-clustered percentile CIs) with ONE explicit unified HD95 penalty of **`337.0` mm** (BraTS-GLI 2024 `182×218×182` diagonal cap).
  - *Reconciliation note:* An earlier standalone nnU-Net markdown review (`NNUNET_V2_FOLD0_PILOT_RESULTS_REVIEW.md`) cited `373.13` mm in prose, whereas its underlying `metrics_v2` JSON evaluation actually used `337.0` mm. All penalized HD95 numbers below are strictly comparable under `337.0` mm.

| Model | Recomputed Macro-4 All | Recovered Baseline All | Exact Diff (All) | Recomputed Macro-4 Pres | Recovered Baseline Pres | Exact Diff (Pres) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Attention U-Net M3E** | `0.606523` | `0.606523` | `0.000000` | `0.684685` | `0.684685` | `0.000000` |
| **nnU-Net v2 50ep** | `0.746137` | `0.746137` | `+3.15e-07` | `0.761980` | `0.761980` | `-3.45e-07` |
| **SwinUNETR Scratch** | `0.658106` | `0.658106` | `0.000000` | `0.756493` | `0.756493` | `0.000000` |

*(Max baseline Dice discrepancy across all three models: `3.45e-07`, purely 6-decimal rounding in the stored nnU-Net summary; `0` baseline-consistency errors.)*

---

## 2. Unified Four-Model Benchmark Results (Fold 0 Inner Val: 8 Patients / 41 Scans)

### Headline Patient-Averaged Macro-4 Summary (`95%` Patient-Clustered Bootstrap CIs)

| Model | Macro-4 All-State Dice (95% CI) | Scan-Level All-State | Macro-4 Present-Ref Dice (95% CI) | Scan-Level Pres-Ref | Macro-4 Defined-Only HD95 (mm) *(sc/pt)* | Macro-4 Penalized HD95 `337 mm` (95% CI) | All-4-Zero-MRI FG Leakage |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Attention U-Net M3E** | `0.6065` (`0.4949–0.7182`) | `0.6213` | `0.6847` (`0.6043–0.7676`) | `0.6831` | `22.12` (`41/8`) | `70.09` (`36.11–106.30`) | `8,411v` (`31` sc) |
| **nnU-Net v2 50ep** | **`0.7461`** (`0.6533–0.8295`) | **`0.7434`** | **`0.7620`** (`0.6686–0.8529`) | **`0.7573`** | **`3.56`** (`41/8`) | `58.31` (`31.10–84.10`) | `2,227v` (`29` sc) |
| **SwinUNETR Scratch** | `0.6581` (`0.5495–0.7711`) | `0.6737` | `0.7565` (`0.6736–0.8390`) | `0.7518` | `7.97` (`41/8`) | `56.32` (`23.14–94.28`) | **`112v`** (`9` sc) |
| **Ensemble (Hard Majority, TB=`nnunet`)** | `0.7191` (`0.6178–0.8170`) | `0.7209` | `0.7574` (`0.6693–0.8454`) | `0.7523` | `6.19` (`41/8`) | **`49.20`** (`23.25–76.65`) | `2,004v` (`27` sc) |
| **Delta (`Ensemble − nnU-Net`)** | **`-0.0270`** | `-0.0225` | `-0.0046` | `-0.0050` | `+2.63` | **`-9.11`** | `-223v` (`-2` sc) |

### Per-Region Patient-Averaged Dice (`Present-Ref / All-State`)

| Region | Group | Attention U-Net M3E | nnU-Net v2 50ep | SwinUNETR Scratch | Ensemble (Hard Majority) | Delta (`Ens − nnU-Net`, Pres / All) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **ET** | Primary | `0.3976 / 0.4970` | `0.4074 /` **`0.6699`** | **`0.4389`** `/ 0.5088` | `0.4056 / 0.6346` | `-0.0018 / -0.0353` |
| **TC** | Primary | `0.3975 / 0.4969` | `0.4052 /` **`0.6677`** | **`0.4366`** `/ 0.5066` | `0.4033 / 0.6323` | `-0.0019 / -0.0354` |
| **WT** | Primary | `0.7984 / 0.7984` | **`0.9124 / 0.9124`** | `0.8902 / 0.8902` | `0.9104 / 0.9104` | `-0.0020 / -0.0020` |
| **RC** | Primary | `0.7243 / 0.6338` | `0.8038 /` **`0.7346`** | **`0.8374`** `/ 0.7269` | `0.7991 / 0.6992` | `-0.0047 / -0.0354` |
| **NETC** | Auxiliary | `0.0887 / 0.5863` | **`0.3111 / 0.7521`** | `0.3090 / 0.6795` | `0.2851 / 0.7166` | `-0.0260 / -0.0355` |
| **SNFH** | Auxiliary | `0.7835 / 0.7835` | **`0.9032 / 0.9032`** | `0.8790 / 0.8790` | `0.9008 / 0.9008` | `-0.0024 / -0.0024` |

### Defined-Only HD95 (with Contributing Scan/Patient Counts) vs. Penalized HD95 (`337.0 mm` Cap)

> **Strict Separation Note:** **Defined-only HD95** averages only over `both_present` scans where both reference and prediction are non-empty, thereby **excluding empty-prediction false negatives (`FN`), empty-reference false positives (`FP`), and `both_empty` (`BE`) scans**. **Penalized HD95** assigns `337.0 mm` to every `FN` and `FP` and `0.0 mm` to `both_empty`.

| Region | M3E Def (`sc/pt; FN,FP`) / Pen | nnU-Net Def (`sc/pt; FN,FP`) / Pen | SwinUNETR Def (`sc/pt; FN,FP`) / Pen | Ensemble Def (`sc/pt; FN,FP`) / Pen |
| :--- | :---: | :---: | :---: | :---: |
| **ET** | `23.84` (`29/8; 3,5`) / `91.95` | `4.23` (`23/4; 9,0`) / `87.98` | `21.86` (`30/8; 2,5`) / `83.26` | `16.27` (`27/7; 5,1`) / **`66.45`** |
| **TC** | `23.92` (`29/8; 3,5`) / `92.03` | `4.40` (`23/4; 9,0`) / `88.07` | `22.03` (`30/8; 2,5`) / `83.44` | `16.40` (`27/7; 5,1`) / **`66.57`** |
| **WT** | `25.40` (`41/8; 0,0`) / `25.40` | **`3.72`** (`41/8; 0,0`) / **`3.72`** | `5.29` (`41/8; 0,0`) / `5.29` | `5.28` (`41/8; 0,0`) / `5.28` |
| **RC** | `21.19` (`35/7; 1,5`) / `70.99` | `6.38` (`34/7; 2,4`) / `53.48` | `6.49` (`36/7; 0,5`) / **`53.30`** | **`6.27`** (`35/7; 1,5`) / `58.51` |
| **NETC** | `17.00` (`9/4; 8,3`) / `78.88` | `12.69` (`11/4; 6,0`) / **`35.79`** | **`9.87`** (`13/4; 4,3`) / `46.12` | `12.38` (`10/4; 7,1`) / `49.14` |
| **SNFH** | `25.10` (`41/8; 0,0`) / `25.10` | **`3.53`** (`41/8; 0,0`) / **`3.53`** | `5.00` (`41/8; 0,0`) / `5.00` | `5.13` (`41/8; 0,0`) / `5.13` |

### ET, NETC & RC Spatial Overlap, Empty-Prediction Misses (`FN`) & Empty-Reference False Positives (`FP`)

| Diagnostic (41 Fold 0 Inner-Val Scans) | Attention U-Net M3E | nnU-Net v2 50ep | SwinUNETR Scratch | Ensemble (Hard Majority) |
| :--- | :---: | :---: | :---: | :---: |
| **ET spatial overlap / disjoint / empty FN** *(of 32 present)* | `26 / 3 / 3` (`3` pts) | `23 / 0 / 9` (`5` pts) | **`26 / 4 / 2`** (`1` pt) | `25 / 2 / 5` (`4` pts) |
| **ET TP / within-scan FP voxels** *(32 present)* | `147,292 / 32,355` | **`162,031 / 13,825`** | `148,091 / 17,356` | `157,180 / 14,823` |
| **ET empty-ref FP** *(of 9 empty scans)* | `5` sc (`2,828v`) | **`0` sc (`0v`)** | `5` sc (`705v`) | `1` sc (`166v`: `02244-102`) |
| **NETC spatial overlap / disjoint / empty FN** *(of 17 present)* | `7 / 2 / 8` (`3` pts) | `11 / 0 / 6` (`2` pts) | **`13 / 0 / 4`** (`1` pt) | `10 / 0 / 7` (`2` pts) |
| **NETC TP / within-scan FP voxels** *(17 present)* | `368 / 2,133` | `1,405 /` **`837`** | **`1,574`** `/ 4,990` | `1,281 / 854` |
| **NETC empty-ref FP** *(of 24 empty scans)* | `3` sc (`546v`) | **`0` sc (`0v`)** | `3` sc (`59v`) | `1` sc (`1v`: `02608-104`) |
| **RC spatial overlap / disjoint / empty FN** *(of 36 present)* | `30 / 5 / 1` (`1` pt) | `30 / 4 / 2` (`1` pt) | **`35 / 1 / 0`** (`0` pts) | `30 / 5 / 1` (`1` pt) |
| **RC empty-ref FP** *(of 5 empty scans)* | `5` sc (`13,254v`) | **`4` sc (`2,945v`)** | `5` sc (`44,495v`) | `5` sc (`5,462v`, `1.855×` nnU-Net) |

---

## 3. Paired Patient-Group Breakdown (All 8 Fold 0 Inner-Validation Base-ID Groups)

| Base-ID Group | Scans | M3E All | nnU-Net All | Swin All | Ensemble All | `Ens − nnU-Net` (All) | `Ens − nnU-Net` (Pres) | `Ens − nnU-Net` (Pen HD95 mm) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `BraTS-GLI-02092` | `5` | `0.7404` | `0.7791` | **`0.8747`** | `0.7858` | **`+0.0066`** | **`+0.0071`** | **`-31.78`** (`67.95 -> 36.17`) |
| `BraTS-GLI-02103` | `7` | `0.5004` | `0.5163` | **`0.5546`** | `0.5296` | **`+0.0132`** | **`+0.0129`** | **`-32.83`** (`72.94 -> 40.11`) |
| `BraTS-GLI-02194` | `8` | `0.7402` | **`0.8358`** | `0.7825` | `0.8114` | `-0.0244` | `-0.0244` | `+0.11` (`3.31 -> 3.42`) |
| `BraTS-GLI-02199` | `4` | `0.3153` | **`0.8272`** | `0.4399` | `0.8207` | `-0.0066` | `-0.0118` | `+0.33` (`43.35 -> 43.68`) |
| `BraTS-GLI-02244` | `4` | `0.5289` | **`0.6015`** | `0.4603` | `0.4751` | **`-0.1264`** | `-0.0021` | `+5.28` (`127.00 -> 132.28`) |
| `BraTS-GLI-02247` | `4` | `0.5298` | **`0.7141`** | `0.5815` | `0.7113` | `-0.0028` | `-0.0029` | **`-35.22`** (`85.00 -> 49.78`) |
| `BraTS-GLI-02608` | `5` | `0.8636` | **`0.9334`** | `0.8935` | `0.9264` | `-0.0069` | `-0.0069` | `+0.09` (`2.43 -> 2.52`) |
| `BraTS-GLI-02609` | `4` | `0.6335` | **`0.7616`** | `0.6780` | `0.6928` | **`-0.0688`** | `-0.0084` | `+21.14` (`64.52 -> 85.66`) |

### Paired Group Win / Loss Summary (`8` Base-ID Groups)

| Paired Comparison | Macro-4 All-State (`Win / Tie / Loss`) | Macro-4 Present-Ref (`Win / Tie / Loss`) | Penalized HD95 (`Win / Loss`) |
| :--- | :---: | :---: | :---: |
| **Ensemble vs. nnU-Net v2** | **`2 / 0 / 6`** | `2 / 0 / 6` | `3 / 5` *(mean `-9.11 mm`)* |
| **Ensemble vs. SwinUNETR** | **`6 / 0 / 2`** | `6 / 0 / 2` | `6 / 2` *(mean `-7.12 mm`)* |
| **Ensemble vs. Attention U-Net M3E** | **`7 / 0 / 1`** | `7 / 0 / 1` | `7 / 1` *(mean `-20.89 mm`)* |

---

## 4. Voxel-Wise Voting & 3-Way Tie-Breaker Analysis

### Cohort Voxel Breakdown (`41` Scans = `296,062,312` Total Voxels; `3,753,276` Foreground-Union Voxels)

| Voting Category | Voxel Count | Share of All Voxels | Share of Foreground Union |
| :--- | :---: | :---: | :---: |
| **Unanimous (3-of-3 agree)** | `294,899,730` | `99.6073%` | `69.0249%` (`2,590,694` FG + `292,309,036` BG) |
| **2-of-3 Majority** | `1,149,823` | `0.3884%` | `30.6352%` |
| &nbsp;&nbsp;↳ `nnU-Net + SwinUNETR` (M3E minority) | `657,970` | `0.2222%` | `17.5305%` (`57.2%` of 2-of-3) |
| &nbsp;&nbsp;↳ `Attention U-Net + nnU-Net` (Swin minority) | `347,833` | `0.1175%` | `9.2675%` (`30.3%` of 2-of-3) |
| &nbsp;&nbsp;↳ `Attention U-Net + SwinUNETR` (nnU-Net minority) | `144,020` | `0.0486%` | `3.8372%` (`12.5%` of 2-of-3) |
| **3-Way Ties (all 3 labels distinct)** | **`12,759`** | `0.0043%` | **`0.3399%`** (`41/41` scans nonzero; range `32–2,198`, median `262`) |

### Per-Label Tie Resolution & Alternative Tie-Breaker Sensitivity (`12,759` 3-Way Tie Voxels)

Because all three models output distinct labels on every 3-way tie, replacing the fixed tie-breaker changes **all `12,759` tie voxels** (`0.3399%` of foreground union):

| Fixed Tie-Breaker | Voxels Changed vs. `nnunet` | Tie Labels Resolved (`BG / NETC / SNFH / ET / RC`) | Cohort Macro-4 All-State | Cohort Macro-4 Present-Ref | Cohort NETC Pres-Ref |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`nnunet` (prespecified)** | `0` | `1,549 / 55 / 7,204 / 2,119 / 1,832` | **`0.7191`** | `0.7574` | `0.2851` |
| `attention_unet` | `12,759` | `1,299 / 288 / 3,024 / 5,268 / 2,880` | `0.6946` (`-0.0245`) | **`0.7637`** (`+0.0063`) | `0.2728` |
| `swin_unetr` | `12,759` | `7,007 / 2,349 / 947 / 841 / 1,615` | `0.6710` (`-0.0482`) | `0.7560` (`-0.0014`) | **`0.3109`** |

- **Top 3-way tie triplets (`Attn | nnU-Net | Swin`):** `ET|SNFH|BG` (`2,302v`), `RC|SNFH|BG` (`1,944v`), `ET|SNFH|NETC` (`1,881v`), `SNFH|ET|BG` (`1,069v`), `SNFH|RC|BG` (`982v`).
- **Interpretation:** `nnunet` is unambiguously the strongest fixed tie-breaker on All-State Macro-4 (`+0.0245` over `attention_unet` and `+0.0482` over `swin_unetr`), because `attention_unet` and `swin_unetr` assign far more tie voxels to `ET` (`5,268v`) or `NETC` (`2,349v`), creating additional empty-reference false positives. However, even with `nnunet` breaking every 3-way tie, the `144,020` voxels where `M3E + SwinUNETR` form a 2-of-3 majority still override `nnU-Net` and cause the key regressions below.

---

## 5. Representative Gains & Regressions vs. `nnU-Net v2`

### Top Gains (Where 2-of-3 Majority Helped)
1. **`BraTS-GLI-02103-102` (`+0.1367` Macro-4 All: `0.1937 -> 0.3304`):** `nnU-Net` missed ET completely (`FN`, Dice `0.0`); `M3E` and `SwinUNETR` agreed on the enhancing focus, recovering `ET` Dice `0.2705` (and eliminating `nnU-Net`'s RC empty-pred FN, contributing heavily to patient `02103`'s `-32.83 mm` Penalized HD95 drop).
2. **`BraTS-GLI-02092-101` (`+0.0306` Macro-4 All: `0.4682 -> 0.4988`):** `nnU-Net` missed ET (`FN`, Dice `0.0`); `M3E + SwinUNETR` majority recovered overlapping ET (`Dice 0.0597`), driving patient `02092`'s `-31.78 mm` Penalized HD95 improvement.
3. **`BraTS-GLI-02103-106` (`+0.0094` Macro-4 All: `0.5873 -> 0.5967`):** ET Dice rose `0.7445 -> 0.7665` via 2-of-3 boundary consensus.

### Top Regressions (Root Causes of UI Gate Failure)
1. **`BraTS-GLI-02244-102` (`-0.5026` Macro-4 All: `0.9753 -> 0.4727`; patient `02244` `-0.1264`):** Reference has **0 ET and 0 TC**. `nnU-Net` predicted `0` ET (`both_empty`, Dice `1.0`), whereas **both** `M3E` and `SwinUNETR` predicted overlapping false-positive ET. Their 2-of-3 majority overruled `nnU-Net`, injecting **`166` empty-ref ET FP voxels**, dropping both `ET` and `TC` Dice from `1.0 -> 0.0` (single-handedly failing Rule `c3` and causing roughly half of the entire cohort All-State drop).
2. **`BraTS-GLI-02609-102` (`-0.2674` Macro-4 All: `0.9459 -> 0.6785`; patient `02609` `-0.0688`):** Reference has **0 RC**. `nnU-Net` predicted `0` RC (`both_empty`, Dice `1.0`), whereas **both** `M3E` and `SwinUNETR` over-predicted RC across all `5/5` empty-RC scans. Their 2-of-3 majority overruled `nnU-Net`, turning `02609-102` into an RC empty-ref FP and inflating cohort RC empty-ref FP voxels from `2,945v` (`4/5` scans) to **`5,462v` (`5/5` scans = `1.855×` nnU-Net, failing Rule `c5`)**.
3. **`BraTS-GLI-02194-104` (`-0.0620`: `0.7499 -> 0.6879`) & `BraTS-GLI-02194-106` (`-0.0334`: `0.8487 -> 0.8154`):** On scans where `nnU-Net` is substantially stronger than both `M3E` and `SwinUNETR`, 2-of-3 consensus pulls ET (`0.6305 -> 0.5442`, `0.7542 -> 0.6850`) and RC (`0.8708 -> 0.8059`) toward the two weaker boundaries.
4. **NETC loss on `BraTS-GLI-02194-102` (`11/17 -> 10/17`, failing Rule `c2`):** Unweighted hard-mask majority voting requires 2-of-3 voxel-level agreement on tiny NETC cores; where `M3E` predicts `0` and `nnU-Net`/`SwinUNETR` do not share identical NETC voxel positions, hard voting discards NETC entirely (reducing NETC spatial overlap from `11/17` in `nnU-Net` and `13/17` in `SwinUNETR` down to `10/17`).

---

## 6. Predeclared Ensemble UI Decision Rule Evaluation

The predeclared gate requires **ALL FOUR rules `(a)–(d)`** to pass for experimental UI exposure:

| Rule | Criterion | Threshold | Observed | Status |
| :--- | :--- | :---: | :---: | :---: |
| **(a)** | Artifact / geometry / baseline-consistency errors across 41 scans | `0` errors | `0` errors | **PASS** |
| **(b1)** | Macro-4 All-State delta (`Ensemble − nnU-Net`) | `>= -0.0050` | **`-0.0270`** (`0.7191 vs 0.7461`) | **FAIL** |
| **(b2)** | Macro-4 Present-Ref delta (`Ensemble − nnU-Net`) | `>= -0.0050` | `-0.0046` (`0.7574 vs 0.7620`) | **PASS** |
| **(b3)** | Penalized Macro-4 HD95 (`337 mm`) delta (`Ensemble − nnU-Net`) | `<= +3.00 mm` | **`-9.11 mm`** (`49.20 vs 58.31`) | **PASS** |
| **(c1)** | ET empty-prediction FN scans | `<= 9` scans | **`5`** scans (`nnU-Net: 9`) | **PASS** |
| **(c2)** | NETC spatial-overlap scans (of 17 present) | `>= 11/17` | **`10/17`** (`nnU-Net: 11/17`) | **FAIL** |
| **(c3)** | ET empty-reference FP | `<= 1` scan AND `<= 100` vox | **`1` scan / `166` vox** (`02244-102`) | **FAIL** |
| **(c4)** | NETC empty-reference FP | `<= 1` scan AND `<= 100` vox | `1` scan / `1` vox (`02608-104`) | **PASS** |
| **(c5)** | RC empty-reference FP voxels | `<= 1.20× nnU-Net` (`<= 3,534.0v`) | **`5,462v`** (`1.855×` of `2,945v`) | **FAIL** |
| **(d)** | Improves >=1 primary/key metric OR parity (`±0.005`) with `>=4/8` patients | Any key metric improved | **Improved** Penalized HD95 (`-9.11 mm`) & ET overlap (`+2` sc); patients `2/8` | **PASS** |

### Final Verdict

> **`UI Gate: FAIL (withhold from UI)`**
>
> **Summary of why:** Deterministic 3-model hard-mask majority voting does reduce ET empty-prediction misses (`9 -> 5` scans) and lowers cohort Penalized Macro-4 HD95 (`58.31 -> 49.20 mm`, `-9.11 mm`), and it substantially outperforms both `Attention U-Net M3E` (`+0.1126` All-State) and `SwinUNETR` (`+0.0610` All-State). However, it **fails 4 predeclared gate criteria (`b1`, `c2`, `c3`, `c5`)** relative to `nnU-Net v2`:
> 1. Correlated false positives between `M3E` and `SwinUNETR` form a 2-of-3 majority that overrides `nnU-Net`'s clean empty-reference specificity on `BraTS-GLI-02244-102` (`166` ET FP voxels -> `-0.5026` scan drop) and `BraTS-GLI-02609-102` (`5,462` total RC FP voxels = `1.855×` nnU-Net), dragging patient-averaged Macro-4 All-State down `-0.0270` (`0.7461 -> 0.7191`) and regressing `6/8` patient groups.
> 2. Discrete hard-mask majority voting without calibrated softmax probabilities erodes tiny-lesion NETC consensus (`11/17` in nnU-Net and `13/17` in SwinUNETR -> `10/17` in ensemble).
>
> **Action:** Withhold the 3-model hard-mask ensemble from the UI and keep `nnU-Net v2` as the lead Fold 0 development reference. Future ensemble work (strictly on Fold 0 inner validation, keeping outer test locked) should evaluate **calibrated 2-model softmax probability fusion (`nnU-Net v2 + SwinUNETR`)** rather than unweighted 3-model hard-mask voting with a much weaker third voter (`M3E`).
