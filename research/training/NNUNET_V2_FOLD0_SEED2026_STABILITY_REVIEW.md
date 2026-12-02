# nnU-Net v2 Fold 0 (`3d_fullres`, 50 Epochs) — Seed2026 Run-to-Run Stability, ET-Miss & Provenance Review

**Analysis mode:** Strictly read-only review over saved predictions, checkpoints, and reports (**zero training, zero optimizer updates, zero inference reruns, zero outer-test access, zero full-dataset downloads**).  
**Compared runs (identical dataset, Fold 0 split, frozen plans, architecture, loss, DA, optimizer, 50-epoch PolyLR horizon):**
- **Original pilot (unseeded):** Kaggle `dpheshanranasinghe/notebook3348ff2a06`, `outputs/nnunet_fold0_kaggle_recovered/` (`NonDetMultiThreadedAugmenter(..., seeds=None)`, `cudnn.deterministic=False`, `4.73 h` wall time, median `340.0 s/ep`).
- **Seed2026 run (explicitly seeded, non-bitwise GPU):** Kaggle `dpheshanranasinghe/craniovision-nnu-net-v2-fold-0`, source commit `45394865255d48058f1a190409932779167037b2`, `outputs/nnunet_seed2026_kaggle_recovered/` (explicit seed `2026` propagated to model init, patch sampling, and worker `init_worker(seed)` `[479243620, 777531807, 188892308, 3026267445]` / `[454024514, 3002612623]`, retaining stock `NonDetMultiThreadedAugmenter` and `cudnn.benchmark=True`; `4.63 h` wall time, median `326.7 s/ep`).

> **Stability framing & checkpoint selection discipline:** This comparison is an **exploratory run-to-run stability assessment** (unseeded baseline vs. explicitly seeded non-bitwise GPU run). Predeclared checkpoint selection is preserved (`checkpoint_best.pth == checkpoint_final.pth` at epoch 50 in both runs). **Both runs are reported side-by-side with their two-seed mean and spread; neither seed is selected as a "winning seed" unbiased benchmark.**

---

## 1. Integrity, Provenance, Plan & Partition Verification

- **Recovery SHA-256 verification (`verify_two_seed_recovered_artifacts_v2`):** All `58/58` original files and all `59/59` Seed2026 files verified before and after read-only review (zero mutation).
- **Bit-identical plans & Fold 0 split across both runs:**
  - `dataset_fingerprint.json`: `c2f03a83d6f16ac525fabd6590e0be7fe83d284fab4f6f92470d176d5f87c196` (`118` training shapes only)
  - `nnUNetPlans.json`: `0f82bdaf2fe7128c042cdcdf0dd07a8347e2014193583e6d02ea22b974a6c7f4` (`patch_size=[160, 160, 128]`, `batch_size=2`, `PlainConvUNet`)
  - `splits_final.json`: `04b16e57c938fff67a11cc0c00e0e309b06d0041f11bda3bb86fd4a5f8156981` (`23/118` train, `8/41` inner val, `8/41` outer test **STRICTLY LOCKED**)
- **Weight checks:** Within each run, `checkpoint_best.pth` and `checkpoint_final.pth` are bit-identical (`0/292` differing tensors, all finite, epoch 50). Between Original and Seed2026, **`291/292` weight tensors differ**, confirming independent fresh weights.

---

## 2. Exploratory Two-Seed Run-to-Run Stability (Shared `metrics_v2`, Fold 0 Inner Val)

### Headline Patient-Averaged Macro-4 (8 Patients / 41 Scans)

| Metric (Patient-Averaged, Shared `metrics_v2`) | Original (Unseeded) | Seed2026 (Explicit Seed) | Delta (Seed2026 − Orig) | Two-Seed Mean | Abs Spread |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Macro-4 All-State Dice** | `0.746137` | `0.743308` | `-0.002829` | **`0.744722`** | `0.002829` |
| **Macro-4 Present-Ref Dice** | `0.761980` | `0.759296` | `-0.002684` | **`0.760638`** | `0.002684` |
| **Macro-4 Defined-Only HD95 (mm)** *(excludes FN/FP)* | `3.56` | `3.81` | `+0.25` | `3.69` | `0.25` |
| **Macro-4 Penalized HD95 (mm)** *(penalizes FN/FP)* | `58.31` | `58.44` | `+0.13` | `58.38` | `0.13` |

### Per-Region Dice, Defined-Only HD95 (with Contributing Counts) & Penalized HD95

| Region | Orig Pres Dice | Seed2026 Pres Dice | dPres | Orig All Dice | Seed2026 All Dice | dAll | Orig Defined-Only HD95 (`sc/pt; FN, FP`) | Orig Penalized HD95 | Seed2026 Defined-Only HD95 (`sc/pt; FN, FP`) | Seed2026 Penalized HD95 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **ET** | `0.4074` | `0.3991` | `-0.0083` | `0.6699` | `0.6616` | `-0.0083` | `4.23` (`23/4pt; FN=9, FP=0`) | `87.98` | `5.94` (`23/4pt; FN=9, FP=0`) | `88.73` |
| **TC** | `0.4052` | `0.3970` | `-0.0082` | `0.6677` | `0.6595` | `-0.0082` | `4.40` (`23/4pt; FN=9, FP=0`) | `88.07` | `6.13` (`23/4pt; FN=9, FP=0`) | `88.83` |
| **WT** | `0.9124` | `0.9176` | `+0.0052` | `0.9124` | `0.9176` | `+0.0052` | `3.72` (`41/8pt; FN=0, FP=0`) | `3.72` | `2.93` (`41/8pt; FN=0, FP=0`) | `2.93` |
| **RC** | `0.8038` | `0.8037` | `-0.0001` | `0.7346` | `0.7345` | `-0.0001` | `6.38` (`34/7pt; FN=2, FP=4`) | `53.48` | `6.06` (`34/7pt; FN=2, FP=4`) | `53.29` |
| **NETC** | `0.3111` | `0.3001` | `-0.0110` | `0.7521` | `0.7466` | `-0.0055` | `12.69` (`11/4pt; FN=6, FP=0`) | `35.79` | `13.19` (`10/4pt; FN=7, FP=0`) | `40.79` |
| **SNFH** | `0.9032` | `0.9091` | `+0.0059` | `0.9032` | `0.9091` | `+0.0059` | `3.53` (`41/8pt; FN=0, FP=0`) | `3.53` | `2.79` (`41/8pt; FN=0, FP=0`) | `2.79` |

- **ET/NETC misses & empty-ref FPs:**
  - **ET empty-prediction misses:** `9` in Original, `9` in Seed2026 (`0` ET empty-ref FP voxels in both runs).
  - **NETC spatial overlap:** `11/17` scans (`1,405` TP, `837` within-scan FP, `6` missed) -> `10/17` scans (`1,390` TP, `765` within-scan FP, `7` missed); `0` disjoint predictions and `0` absent-ref NETC FP voxels in both runs.
  - **RC absent-ref FP voxels:** `2,945` -> `2,231`; **All-4-zero-MRI foreground voxels:** `2,227` -> `1,787`.

### Patient-Level Macro-4 Differences (All 8 Fold 0 Inner-Validation Patients)

| Patient ID | Scans | Orig All | Seed2026 All | dAll | Orig Pres | Seed2026 Pres | dPres |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `BraTS-GLI-02092` | `5` | `0.7791` | `0.7793` | `+0.0002` | `0.7688` | `0.7689` | `+0.0001` |
| `BraTS-GLI-02103` | `7` | `0.5163` | `0.4956` | `-0.0207` | `0.5400` | `0.5187` | `-0.0213` |
| `BraTS-GLI-02194` | `8` | `0.8358` | `0.8271` | `-0.0087` | `0.8358` | `0.8271` | `-0.0087` |
| `BraTS-GLI-02199` | `4` | `0.8272` | `0.8283` | `+0.0011` | `0.7975` | `0.7991` | `+0.0016` |
| `BraTS-GLI-02244` | `4` | `0.6015` | `0.6013` | `-0.0002` | `0.5954` | `0.5952` | `-0.0002` |
| `BraTS-GLI-02247` | `4` | `0.7141` | `0.7147` | `+0.0006` | `0.6929` | `0.6934` | `+0.0005` |
| `BraTS-GLI-02608` | `5` | `0.9334` | `0.9341` | `+0.0008` | `0.9334` | `0.9341` | `+0.0008` |
| `BraTS-GLI-02609` | `4` | `0.7616` | `0.7659` | `+0.0043` | `0.9321` | `0.9379` | `+0.0058` |

*Six of eight patients vary by `<= 0.0043` Macro-4 All; the single largest patient shift (`BraTS-GLI-02103`, `-0.0207`) is driven primarily by borderline scan `BraTS-GLI-02103-103` (`249` ref ET voxels).*

---

## 3. Deep-Dive ET-Miss Investigation (32 ET-Present Scans of 41)

- **Exact same 9 scans missed in BOTH runs (`9/9` overlap, `100%` identical set):** Every scan with `>= 968` ref ET voxels (`22/22`) is robustly detected in both runs (`Dice 0.534–0.972`), while all `9` recurring empty-prediction misses fall in `3–208` voxels (`0.003–0.208 cm³`) and concentrate in **4 patients** (`02092`: `2/2`, `02199`: `1/1`, `02244`: `3/3`, `02247`: `2/2`, plus `02103`: `1/7`), explaining why defined-only ET HD95 covers only `23` scans / `4` patients in both runs.
- **Size is NOT the sole failure mechanism — two distinct confusion patterns emerge across the `578` total reference ET voxels in the 9 recurring misses (`0` voxels confused with NETC in either run):**
  1. **SNFH/RC boundary absorption (`8/9` scans, `386` ref ET voxels):** `347/386` (`89.9%`, Orig) and `362/386` (`93.8%`, Seed2026) are absorbed into **SNFH**, with `29` / `24` voxels absorbed into **RC** (thin focal enhancing rims embedded inside post-treatment edema/cavity walls, e.g., `BraTS-GLI-02244-104`).
  2. **Skull-base / extralesional Background (BG) absorption (`BraTS-GLI-02103-102`, `192` vox, 1 compact CC26 — and borderline `BraTS-GLI-02103-103`, `249` vox):** **`180/192` (`93.8%`, Orig) and `177/192` (`92.2%`, Seed2026)** of `BraTS-GLI-02103-102`'s reference ET are predicted as **Background (BG)** at the inferior frontal/skull-base margin adjacent to bright vessels/dura. On the consecutive visit `BraTS-GLI-02103-103` at the exact same anatomical site (`[x=102, y=148, z=61]`), Original barely catches `47` voxels (`39` TP, `D=0.264`, `205/249` BG), whereas Seed2026 predicts only `1` disjoint voxel (`0` TP, `D=0.000`, `242/249` BG) — accounting for both `BraTS-GLI-02103`'s `-0.0207` delta and Seed2026's defined-only ET HD95 increase (`4.23 -> 5.94 mm`).

| Case ID | Ref ET (v) | CC26 (max) | CC6 | Orig Pred / Dice | Orig Confusion (`BG/NETC/SNFH/ET/RC`) | Seed2026 Pred / Dice | Seed2026 Confusion (`BG/NETC/SNFH/ET/RC`) | Status |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `BraTS-GLI-02244-101` | `3` | `2` (`2`) | `3` | `0` / `0.000` | `0 / 0 / 0 / 0 / 3` | `0` / `0.000` | `0 / 0 / 0 / 0 / 3` | Recurring miss (RC) |
| `BraTS-GLI-02247-101` | `12` | `1` (`12`) | `1` | `0` / `0.000` | `0 / 0 / 12 / 0 / 0` | `0` / `0.000` | `0 / 0 / 12 / 0 / 0` | Recurring miss (SNFH) |
| `BraTS-GLI-02247-103` | `18` | `1` (`18`) | `1` | `0` / `0.000` | `0 / 0 / 13 / 0 / 5` | `0` / `0.000` | `0 / 0 / 15 / 0 / 3` | Recurring miss (SNFH/RC) |
| `BraTS-GLI-02199-104` | `19` | `1` (`19`) | `1` | `0` / `0.000` | `0 / 0 / 19 / 0 / 0` | `0` / `0.000` | `0 / 0 / 19 / 0 / 0` | Recurring miss (SNFH) |
| `BraTS-GLI-02092-101` | `36` | `3` (`14`) | `4` | `0` / `0.000` | `3 / 0 / 29 / 0 / 4` | `0` / `0.000` | `0 / 0 / 33 / 0 / 3` | Recurring miss (SNFH/RC) |
| `BraTS-GLI-02244-103` | `42` | `1` (`42`) | `1` | `0` / `0.000` | `0 / 0 / 42 / 0 / 0` | `0` / `0.000` | `0 / 0 / 42 / 0 / 0` | Recurring miss (SNFH) |
| `BraTS-GLI-02092-102` | `50` | `4` (`15`) | `7` | `0` / `0.000` | `0 / 0 / 39 / 0 / 11` | `0` / `0.000` | `0 / 0 / 39 / 0 / 11` | Recurring miss (SNFH/RC) |
| `BraTS-GLI-02103-102` | `192` | `1` (`192`) | `1` | `0` / `0.000` | **`180 / 0 / 12 / 0 / 0`** | `0` / `0.000` | **`177 / 0 / 15 / 0 / 0`** | **Recurring miss (BG)** |
| `BraTS-GLI-02244-104` | `208` | `4` (`136`) | `4` | `0` / `0.000` | `9 / 0 / 193 / 0 / 6` | `0` / `0.000` | `0 / 0 / 202 / 0 / 6` | Recurring miss (SNFH) |
| `BraTS-GLI-02103-103` | `249` | `4` (`151`) | `6` | `47` / `0.264` | `205 / 0 / 5 / 39 / 0` | `1` / `0.000` | `242 / 0 / 7 / 0 / 0` | **Borderline divergence (BG)** |

Matched triplanar MRI overlays (`Reference / Original / Seed2026`) for `BraTS-GLI-02244-104`, `BraTS-GLI-02103-102`, `BraTS-GLI-02103-103`, and representative success `BraTS-GLI-02609-102` (`6,822` vox; Orig `D=0.940`, Seed2026 `D=0.936`) are rendered in `research/training/nnunet_v2_fold0_seed2026_stability_review.ipynb` (saved under git-ignored `outputs/nnunet_seed2026_stability_review/figures/`).

---

## 4. BraTS Dataset-Provenance Findings (`outputs/brats_provenance_review/research_findings.json`)

**Provenance verification is NOT complete.** Technical integrity must be kept strictly distinct from official-release authentication:

- **Technical integrity (established locally):** `200` scans / `39` base-ID groups / `1,000` files with labels `{0: BG, 1: NETC, 2: SNFH, 3: ET, 4: RC}`; local audit integrity passed and the 1,000-file Kaggle-to-local checksum match passed against a **project-generated** baseline (not an organizer-issued manifest). Earlier audit wording in `DATASET_AUDIT_REPORT.md` noting RC prevalence and repeated IDs establishes **task compatibility**, NOT authenticated official release provenance.
- **Official June 17, 2024 label corrections (`syn53708249` discussion thread `11204`):** Organizers corrected incorrect labels on `10–15` cases in `BraTS2024-BraTS-GLI-TrainingData.zip` (`v1` archive MD5 `2a4d884cc365ae2ec4bf1d8c2795ce53` -> `v2` archive MD5 `1d910b17d6cd32e38aa6296b8dfb7c77`). Archive-level MD5s cannot be compared directly to extracted subset files.
- **Unresolved Kaggle mirror release equivalence:** `nguyenthanhkhanh/brats2024-small-dataset` (v1, uploaded `2024-12-01`, `license_field="Unknown"`, empty description) was published after June 2024, which does **not** prove it was built from the corrected `v2` official release. Official image/mask equivalence and official patient mapping remain **unverified**.
- **Official usage terms & citations (`syn53708249/wiki/627759`):** Official access requires a registered Synapse account (`syn64952546`) and acceptance of post-challenge terms (`CC-BY-NC` / `CC BY-NC 4.0`; paper license is not dataset license), with required citations (challenge flagship manuscript, BraTS-GLI 2024 `arXiv:2405.18368`, MedPerf `DOI 10.1038/s42256-023-00652-2`, and specified BraTS attribution statement).
- **Unknown subset-selection method:** How the `39`-group / `200`-scan Kaggle subset was selected from the full BraTS-GLI 2024 release is **undocumented**; current results must therefore be framed as an internal development experiment on an unauthenticated third-party mirror, separate from official BraTS challenge evaluation (following CLAIM `DOI 10.1148/ryai.240300`).

---

## 5. One Evidence-Backed Next-Experiment Recommendation (Not Yet Prepared or Launched)

- **Recommended single next experiment:** **Single-session 100-epoch Fold 0 nnU-Net v2 training-horizon ablation** (`25,000` updates, explicit `Seed2026`, identical frozen training-only plans, Fold 0 split, loss, augmentation, optimizer, and fresh weights — changing **only** the PolyLR horizon from `50` to `100` epochs).
- **Why this single experiment (evidence-backed):**
  1. Two-run variance at `50` epochs is tiny (`Macro-4 All spread = 0.0028`, `9/9` identical ET misses), so additional `50`-epoch seeds will not resolve recurring ET/NETC errors.
  2. Online EMA foreground pseudo-Dice was still climbing steeply through epoch 50 in **both** runs (Original `+0.0336` over epochs 40–50 to `0.7369`; Seed2026 `+0.0300` over epochs 40–50 to `0.7469`; `best == final` at epoch 50 in both), confirming that `50` epochs (`5%` of nnU-Net's standard `1,000`-epoch schedule) is under-trained.
  3. Testing `100` epochs on Fold 0 directly measures whether doubling the horizon reduces recurring SNFH/RC-absorbed and BG-absorbed ET misses, NETC misses (`6–7/17`), and penalized HD95 (`ET ~88 mm`, `Macro-4 ~58 mm`) before committing `5×` compute to multi-fold CV.
- **Compute estimate (Kaggle GPU T4 x1):**
  - Measured two-run mean epoch duration: **`333.4 s/epoch`** (`340.0 s` Orig, `326.7 s` Seed2026).
  - Estimated 100-epoch training time: **`9.26 h`** (`~9.7–10.1 h` end-to-end including preprocessing and native evaluation — fits inside **one** 12-hour Kaggle T4 session with `~2 h` safety margin; `save_every=1` preserves `--c` resume protection).
  - Peak VRAM: **`~7.42 GB`**; working storage: **`~3.0–4.5 GB`**.
  - **Outer test (`8` patients / `41` scans) remains strictly locked.** Independently of Fold 0 modeling, official Synapse source authentication and CLAIM/licensing compliance remain required before any publication claim.
