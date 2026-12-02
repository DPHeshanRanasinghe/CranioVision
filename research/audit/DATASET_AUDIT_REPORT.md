# CranioVision — Milestone 1 Dataset Audit Report

**Date:** 2026-11-27  
**Audit Schema Version:** `1.1.0`  
**Scope:** Reproducible dataset audit with visual evidence across all 200 local MRI scans (`data/raw/BraTS2024_small_dataset/`).  
**Project Context:** CranioVision's intended platform remains **Attention U-Net, SwinUNETR, nnU-Net, and an ensemble for post-treatment adult glioma segmentation and visualization**; the paper research question will be refined after corrected baseline experiments.  
**Decoupling & Preservation Guarantee:** Historical reproduction uses explicit frozen legacy settings (`LEGACY_LABEL_MAP`, `LEGACY_VAL_SPATIAL_SIZE`, `LEGACY_ORIENTATION_AXCODES`, `LEGACY_SPLIT_SEED`, and `legacy_random_split`) independent of mutable production config/splitting. Raw data, model checkpoints, `data/splits/data_split.json`, legacy `outputs/*`, existing `research/*`, preprocessing, and training/app code were not modified.

---

## 1. Measured Facts

All measurements below are generated directly by `src/cranovision/analysis/dataset_audit.py` (`outputs/audit/dataset_audit_summary.json`, `case_inventory.csv`, `patient_summary.csv`) and `src/cranovision/analysis/dataset_audit_viz.py` (`outputs/audit/selected_examples.json`, `outputs/audit/figures/*`) under `C:\Users\hrana\anaconda3\envs\ml_env_fixed\python.exe`, and independently cross-checked by a read-only reviewer.

### 1.1 Dataset Completeness, File Bytes, Integrity & Geometry
- **Explicit audit status (`audit_status`):** `ok = true`, `exit_code = 0`, `failure_reasons = []` (`0` unreadable/corrupt dataset files, `0` empty 0-byte files, `0` incomplete cases, `0` unexpected files inside case folders, `0` top-level non-directory entries, `0` production spatial transform errors, `0` auxiliary artifact read errors).
- **Case & file completeness:** `200 / 200` patient-timepoint directories are complete (`1,000` uncompressed `.nii` files: `t1n`, `t1c`, `t2w`, `t2f`, `seg`; `0` missing, `0` empty, `0` unreadable, `0` unexpected files inside case directories).
- **Exact disk footprint (`completeness.total_bytes`):** `44,590,224,600` bytes (`41.5279 GiB`):
  - Each modality (`t1n`, `t1c`, `t2w`, `t2f`): `9,242,991,360` bytes (`120` files of `57,768,608` B + `80` files of `28,884,480` B).
  - `seg`: `7,618,259,160` bytes (`107` × `57,768,608` B, `85` × `14,442,416` B, `7` × `28,884,480` B, `1` × `7,221,384` B).
- **Within-case and cross-case geometry (`geometry`):**
  - `200 / 200` cases (`1,000 / 1,000` files) share shape `(182, 218, 182)`, isotropic spacing `(1.0, 1.0, 1.0)` mm, orientation `LAS`, and a single identical NIfTI affine (`n_unique_cross_case_affines = 1`, `n_cases_affine_mismatch = 0`, `n_cases_cross_case_affine_mismatch = 0`, `max_cross_case_affine_diff = 0.0`, `all_geometries_uniform = true`), canonical reference `BraTS-GLI-02062-100`: `[[-1, 0, 0, 90], [0, 1, 0, -126], [0, 0, 1, -72], [0, 0, 0, 1]]`.
  - Storage dtypes across `1,000` files: `float64` (`587`), `float32` (`327`), `uint16` (`85`), `uint8` (`1`).
- **Intensity sanity (`intensities`):** `0` NaN, `0` Inf, `0` negative values, and `0` all-zero volumes across all `800` modality files and `200` segmentation masks. Peak `max / p99.5` upper-tail ratios: `t1n = 3.62` (`BraTS-GLI-02103-102`), `t1c = 2.83` (`BraTS-GLI-02093-106`), `t2w = 3.01` (`BraTS-GLI-02082-102`), `t2f = 4.30` (`BraTS-GLI-02082-104`).
- **Exact duplicate check (full-file SHA-256):** `200 / 200` unique `t1c` hashes and `200 / 200` unique `seg` hashes (`0` duplicate scan groups).

### 1.2 Production Spatial Transform Crop-Loss Audit (Raw Labels Preserved)
- **Executed production sequence (`crop_audit.transform_sequence`):** Instantiated directly from `src.cranovision.data.transforms.get_val_transforms(spatial_size=(160, 192, 160))` with only `MapLabelValued` omitted (`raw_labels_preserved = true`):
  `LoadImaged → EnsureChannelFirstd → Orientationd → NormalizeIntensityd → CropForegroundd → SpatialPadd → EnsureTyped → CenterSpatialCropd`.
- **Post-`NormalizeIntensityd` + `CropForegroundd` bounding boxes (RAS, all 200 cases):**
  - `X`: min `121`, median `134`, max `148` (`0` exceeding `160`)
  - `Y`: min `157`, median `173`, max `185` (`0` exceeding `192`)
  - `Z`: min `128`, median `144`, max `158` (`0` exceeding `160`)
- **Per-class raw voxel loss (`per_class_clipped_voxels_total`):** `NETC = 0`, `SNFH = 0`, `ET = 0`, `RC = 0`, `total_tumor = 0` (`0` voxels lost by `CropForegroundd` and `0` voxels lost by `CenterSpatialCropd`; `0 / 200` cases clipped).

### 1.3 Longitudinal Patient Grouping
- **ID schema:** `200 / 200` folder names match `^BraTS-GLI-(\d{5})-(\d{3})$`.
- **Unique patients:** **`39`** patients across `200` scans.
- **Timepoints per patient:** `min = 4`, `median = 4.0`, `mean = 5.1282`, `max = 10` (`BraTS-GLI-02093`). Distribution: `{4: 20, 5: 9, 6: 1, 7: 5, 8: 3, 10: 1}`. **`0 / 39`** single-scan patients; **`39 / 39` (100%)** multi-timepoint longitudinal series.

### 1.4 Original Five-Class Raw Annotations & Decoupled Legacy `LABEL_MAP` Audit
Across all 200 raw `-seg.nii` volumes, exact unique label values are **`[0, 1, 2, 3, 4]`** (`0` unexpected labels, `0` non-integer masks, `0` all-zero masks):

| Raw Label | BraTS-GLI 2024 Tissue Class | Cases Present (`n / 200`) | Empty Cases | Total Voxels (`1,000 vox = 1 cm³`) | Median Volume When Present (`cm³`) |
|---:|---|---:|---:|---:|---:|
| `0` | Background | `200 / 200` (100.0%) | `0` | `1,427,546,515` | `7,150.60` |
| `1` | **NETC** (Non-Enhancing Tumor Core) | **`81 / 200` (40.5%)** | `119` | `267,308` | `0.46` |
| `2` | **SNFH** (Surrounding Non-Enhancing FLAIR Hyperintensity) | `200 / 200` (100.0%) | `0` | `11,802,882` | `44.42` |
| `3` | **ET** (Enhancing Tissue) | **`157 / 200` (78.5%)** | **`43`** | `1,994,453` | `3.02` |
| `4` | **RC** (Resection Cavity) | **`170 / 200` (85.0%)** | `30` | `2,595,242` | `10.18` |

- **Verified MONAI `MapLabelValued` behavior under frozen `LEGACY_LABEL_MAP = {0: 0, 2: 1, 3: 2, 4: 3}`:** Maps `[0, 1, 2, 3, 4]` → **`[0, 1, 1, 2, 3]`**.
  - Raw label `1` (`NETC`) is omitted from `LEGACY_LABEL_MAP`, remains `1`, and merges into mapped class `1` (`"Edema"`) in **`81 / 200` (40.5%)** scans (`267,308` voxels; per affected case: median `0.92%`, mean `4.10%`, p95 `21.79%`, max `36.12%` in `BraTS-GLI-02132-104`).
  - Raw label `4` (`RC`, Resection Cavity) is mapped to class `3` (`"Necrotic core"`) in **`170 / 200` (85.0%)** scans (`2,595,242` voxels) and included in legacy `TC = [2, 3]` and `WT = [1, 2, 3]`.
  - Overall (`label_map_audit.n_cases_affected_any_error`), **`190 / 200` (95.0%)** scans contain raw label `1` and/or raw label `4` and are affected by this legacy mapping mismatch.

### 1.5 Historical Split & Auxiliary Artifact Audit
- **Decoupled `legacy_random_split(seed=42, train=0.70, val=0.15)` on 200 sorted scans (`140` train / `30` val / `30` test):**
  - Exact order match (`True`) with `per_case_ids` / `per_case` in all three saved legacy test files (`outputs/ensemble_test_results.json`, `outputs/swin_unetr_test_results.json`, `outputs/nnunet_test_results.json`).
  - All **`39 / 39`** unique patients appear in `train`; **`31 / 39`** patients span multiple splits (`23` train∩val, `19` train∩test, `11` val∩test, `11` in all 3).
  - **`30 / 30` (100.0%)** validation scans and **`30 / 30` (100.0%)** test scans belong to patients already present in `train` (**`0 / 30`** unseen-patient test cases).
  - The 30 legacy test cases include **`6` empty-ET** cases, **`1` empty-RC** case (`BraTS-GLI-02103-105`), and **`17` empty-NETC** cases.
- **Committed `data/splits/data_split.json`:** Contains only **`10`** scans (`7` train / `1` val / `2` test) from **`2`** patients (`BraTS-GLI-02062`, `BraTS-GLI-02063`); `1 / 2` patients spans all 3 splits (`100%` of val & test cases leak from train; `190` local cases unassigned).
- **Other local artifacts audited:**
  - `research/results/per_case_raw.json`: `10` cases (`2` patients: `6` sim-train, `1` sim-val, `3` sim-test).
  - `research/results/validation_summary.json`: `3` cases (`1` patient `BraTS-GLI-02063`, all in sim-test).
  - `outputs/atlas_cache/`: `11` case folders (`5` sim-train, `3` sim-val, `3` sim-test); `3` with `registration_mask_used=true`, `2` with `t1_hash`, `0` unreadable `warped_mask`, and `8 / 11` with all-zero `warped_mask.nii.gz`.
  - Checkpoints (`models/`, `Resources/Models/`, `Resources/Maths/`): `9` `.pth` files forming `3` byte-identical SHA-256 groups of size `3` (`redundant_duplicate_bytes = 953,370,230` B ≈ `909.2 MiB` redundant copies).

---

## 2. Visual Evidence & Deterministic Example Selection

All visual outputs were regenerated under `outputs/audit/figures/` from the v1.1.0 tables and verified against `case_inventory.csv`, `patient_summary.csv`, `dataset_audit_summary.json`, and `selected_examples.json`:

- **Cohort & leakage charts:**
  - `outputs/audit/figures/patient_timepoint_distribution.png` — All 39 patients sorted by timepoint count (`4–10`) segmented by historical split + timepoint frequency histogram.
  - `outputs/audit/figures/label_presence_and_volume.png` — Foreground label presence/absence bars, present-only log-scale volume distributions (`cm³`), and legacy `LABEL_MAP` corruption/collision impact.
  - `outputs/audit/figures/historical_split_leakage.png` — 39-patient × 3-split matrix + scan-level leakage bars (`30/30` val & test leaked) + committed `data_split.json` inset.
  - `outputs/audit/figures/selected_examples_contact_sheet.png` — Side-by-side axial T1c 5-class overview of all 7 selected examples.
- **Deterministic selection rule (`outputs/audit/selected_examples.json`):** Zero random sampling; ordered selection preferring previously unseen patients (tie-break: `case_id` ascending) across 7 explicit criteria, yielding 7 cases across 6 distinct patients (`rc_absent` had only one `in_legacy_test_json=1` candidate, `BraTS-GLI-02103-105`):

| Category | Selected Case | Patient | Historical Split | RAS `[x, y, z]` | Raw Volumes `cm³` (`NETC / SNFH / ET / RC \| TC / WT`) | Triplanar Overlay (`T1c` + `T2-FLAIR`) |
|---|---|---|---|---|---|---|
| `netc_present` | `BraTS-GLI-02143-104` | `02143` | `val` | `[120, 45, 95]` | `20.36 / 51.48 / 100.44 / 2.01 \| 120.80 / 172.29` *(28.34% Class-1 collision)* | `outputs/audit/figures/overlays/netc_present_BraTS-GLI-02143-104_triplanar.png` |
| `netc_absent` | `BraTS-GLI-02062-102` | `02062` | `train` | `[142, 90, 93]` | `0.00 / 39.36 / 0.55 / 3.68 \| 0.55 / 39.91` | `outputs/audit/figures/overlays/netc_absent_BraTS-GLI-02062-102_triplanar.png` |
| `et_present` | `BraTS-GLI-02103-106` | `02103` | `test` | `[74, 153, 70]` | `0.01 / 154.84 / 3.02 / 0.36 \| 3.03 / 157.87` | `outputs/audit/figures/overlays/et_present_BraTS-GLI-02103-106_triplanar.png` |
| `et_absent` | `BraTS-GLI-02205-102` | `02205` | `test` | `[74, 126, 102]` | `0.00 / 12.81 / 0.00 / 28.33 \| 0.00 / 12.81` | `outputs/audit/figures/overlays/et_absent_BraTS-GLI-02205-102_triplanar.png` |
| `rc_present` | `BraTS-GLI-02111-102` | `02111` | `val` | `[105, 88, 113]` | `0.00 / 31.47 / 0.00 / 10.22 \| 0.00 / 31.47` | `outputs/audit/figures/overlays/rc_present_BraTS-GLI-02111-102_triplanar.png` |
| `rc_absent` | `BraTS-GLI-02103-105` | `02103` | `test` | `[69, 131, 105]` | `0.00 / 200.79 / 0.97 / 0.00 \| 0.97 / 201.76` | `outputs/audit/figures/overlays/rc_absent_BraTS-GLI-02103-105_triplanar.png` |
| `small_lesion` | `BraTS-GLI-02247-101` | `02247` | `train` | `[131, 132, 97]` | `0.00 / 16.65 / 0.012 (12 vox) / 12.06 \| 0.012 / 16.665` | `outputs/audit/figures/overlays/small_lesion_BraTS-GLI-02247-101_triplanar.png` |

---

## 3. Inferred Conclusions

1. **The local cohort is compatible with the BraTS-GLI 2024 post-treatment task.** The 85% resection-cavity prevalence (`label 4`), repeated base IDs and label schema support this interpretation; they do not authenticate an official release or establish visit timing. The subsequent official-metadata reconciliation in Section 6 matches all 200 case IDs to the official training cohort. Clinical framing, anatomical risk logic, and evaluation targets must treat `RC` as a distinct post-surgical compartment outside `TC = NETC + ET` and `WT = NETC + SNFH + ET`.
2. **Legacy quantitative results and existing checkpoints cannot serve as valid baselines.** Two compounding errors invalidate them: (a) **100% patient-level leakage** across train/val/test invalidates generalization estimates, and (b) **95% of scans** were trained/evaluated under a corrupted 4-class mapping that merges `NETC` into `Edema` and mislabels `RC` as `"Necrotic core"`.
3. **The raw files themselves are structurally clean and unclipped on this cohort.** Zero unreadable/empty/unexpected files, zero exact duplicate scans, uniform `1 mm` isotropic `(182, 218, 182)` geometry with a single identical cross-case affine, and **zero per-class voxel loss** through the actual production spatial transform sequence mean no raw-data repair is required before Milestone 2. (Nonetheless, running `NormalizeIntensityd` before `CropForegroundd` can clip peripheral `z < 0` voxels on general/hypointense scans—demonstrated in our regression test—so Milestone 2 should still fix transform ordering and remove `CenterSpatialCropd` from validation/inference.)
4. **Empty-target and small-lesion cases require explicit metric & training handling.** With `21.5%` empty `ET`, `59.5%` empty `NETC`, `15.0%` empty `RC`, and sub-`0.05 cm³` enhancing foci (`12` voxels in `BraTS-GLI-02247-101`), flat global Dice with `denom==0 → 1.0` creates binary 0/1 cliffs. Corrected baselines should adopt BraTS-GLI 2024 **lesion-wise DSC & HD95**, stratified empty vs. non-empty reporting, foreground-oversampled patching, and region-based training (`ET ⊆ TC ⊆ WT` plus separate `RC`).
5. **Committed `data/splits/data_split.json` is an active hazard for local runs.** Because `get_splits()` auto-loads it, any local script calling `get_splits()` silently drops `190 / 200` scans. Milestone 2 should introduce a versioned patient-grouped 5-fold split manifest while preserving legacy files.

---

## 4. Unresolved Questions & Limitations

- **Sample-size limitation (`39` base-ID groups):** The patient-grouped manifest conservatively keeps shared base IDs together, yielding only `7–8` held-out groups per outer fold (`~40` scans/fold). The official metadata reviewed in Section 6 does not independently establish patient identity for every group. As of 2026-12-02, development continues on the fixed 200-case subset; expansion is deferred as a separate study decision.
- **Clinical/acquisition metadata:** The local NIfTI headers do not establish acquisition site, scanner field strength, post-operative interval, IDH/MGMT status, or elapsed days between case suffixes. The official spreadsheet subsequently supplied in Section 6 adds site, field strength, manufacturer, age, sex and glioma-type fields; scan dates, treatment intervals and independent site-subject identifiers for this subset remain unavailable in that spreadsheet.
- **Near-duplicate / temporal similarity not measured:** SHA-256 ruled out byte-identical files, not longitudinal structural similarity between consecutive scans of the same patient.
- **Deferred paper question:** Per project direction, the specific paper question remains intentionally deferred until corrected 5-class patient-grouped baselines (`Attention U-Net`, `SwinUNETR`, `nnU-Net`, and `Ensemble`) are trained and evaluated.
- **Minor non-blocking visual nits (logged by QA):** Median dashed line slightly crosses behind bar label `20` in `patient_timepoint_distribution.png`; mid-blue Train cells in `historical_split_leakage.png` have slightly softer white-numeral contrast; `selected_examples_contact_sheet.png` omits the transparent Background legend swatch and `cm³` units on one panel caption; `small_lesion` header rounds `0.012 cm³` to `0.01 cm³` (exact `12 vox` shown). None affect numerical accuracy.

---

## 5. Reproducibility, Commands & Verification Record

All commands executed from `D:\2_ML PROJECTS\30. Brainstorm\CranioVision` using `C:\Users\hrana\anaconda3\envs\ml_env_fixed\python.exe`:

| Step | Command | Result |
|---|---|---|
| Combined audit + viz regression suite | `python -m pytest tests/test_dataset_audit.py tests/test_dataset_audit_viz.py -v` | **`11 passed, 0 failed`** (`71.67s`) |
| Full 200-scan audit (v1.1.0, production spatial crop check) | `python -m src.cranovision.analysis.dataset_audit --out-dir outputs/audit` | Exit `0` (`656.05s`, `status=PASS`) → `dataset_audit_summary.json`, `case_inventory.csv`, `patient_summary.csv` |
| Full 200-scan visualization regeneration | `python -m src.cranovision.analysis.dataset_audit_viz --audit-dir outputs/audit --data-dir data/raw/BraTS2024_small_dataset` | Exit `0` → `selected_examples.json` + 11 PNGs |
| Preservation check | `git status -s` & `git diff --stat` | `0` modified tracked files; all raw data, checkpoints, splits, legacy outputs preserved |

---

## 6. Official Source and Subset Provenance Update (2026-12-02)

**Current description:** a 200-examination Kaggle-distributed subset whose case IDs all match the official BraTS 2024 Adult Glioma Post-Treatment training metadata. This documents case-ID membership; MRI and segmentation content equivalence to the corrected official archive has not yet been verified.

### Sources and observed evidence

- Official collection: [BraTS-GLI, syn59059776](https://www.synapse.org/Synapse:syn59059776), dataset DOI [10.7303/syn59059776](https://doi.org/10.7303/syn59059776). Task manuscript: [Correia de Verdier et al., 2024](https://doi.org/10.48550/arXiv.2405.18368).
- Acquisition route used for these experiments: [Nguyen Thanh Khanh's Kaggle mirror](https://www.kaggle.com/datasets/nguyenthanhkhanh/brats2024-small-dataset), version 1, dated 2024-12-01. Its metadata description is empty and its declared license is `Unknown`; the original subset-selection procedure is undocumented.
- Official supporting workbook supplied by the user from [syn64735496](https://www.synapse.org/Synapse:syn64735496): `BraTS-PTG supplementary demographic information and metadata.xlsx`, worksheet `Individual Data`. File SHA-256: `0b25f827edd494451eee8184fd404f547d30a82055d35a3d811c8344ebc42025`.
- The workbook contains 1,809 unique case records: 1,350 `Train`, 271 `Train-additional`, and 188 `Validation`. These are case counts, not verified unique-patient counts.
- All **200/200** local case IDs match unique workbook rows; **0** IDs are unmatched and all 200 matched rows are marked **`Train`**. Site distribution is **Duke: 173 scans / 33 base-ID groups** and **Missouri: 27 scans / 6 base-ID groups**. Thus this subset represents two of the contributing institutions, not the full collection's institutional coverage.
- Within each of the 39 base-ID groups, recorded site, sex and glioma type are consistent. `Site Subject ID` is blank in all 200 matched rows. Grouping shared base IDs is a conservative leakage-prevention rule; neither patient identity for every group nor chronological intervals are independently established by this workbook.
- Local completeness, geometry, label validity and prior Kaggle-to-local checksum agreement remain valid technical audit evidence. They do not replace comparison against organizer-issued image and mask content.

The organizer [data changelog](https://www.synapse.org/Synapse:syn53708249/discussion/threadId=11204) records correction of labels in 10–15 cases on 2024-06-17. For `BraTS2024-BraTS-GLI-TrainingData.zip`, the original v1 archive MD5 is `2a4d884cc365ae2ec4bf1d8c2795ce53`; corrected v2 is `1d910b17d6cd32e38aa6296b8dfb7c77`. These whole-archive digests cannot be compared directly with an extracted or repackaged 200-case subset. The mirror's later upload date and matching case names do not establish corrected-mask equivalence.

### Publication wording and limits

Suggested Methods wording:

> We studied 200 MRI examinations distributed through a third-party Kaggle mirror of BraTS 2024 Adult Glioma Post-Treatment data. All examination identifiers matched unique records designated as training data in the official supplementary metadata. The subset comprised 39 shared-base-ID groups from Duke (173 examinations) and Missouri (27 examinations). Shared-base-ID groups were kept together in all experimental partitions. Equivalence of the mirrored image and segmentation contents to the corrected official archive was not independently established.

Update the final sentence only after an actual official-file comparison. Describe the existing Fold 0 train/inner-validation/locked-test partitions (23/8/8 groups; 118/41/41 scans) as **custom internal partitions of official training-case IDs**, not official challenge validation/test sets. The current voxel-based patient/group-averaged evaluation is a study-specific protocol; do not present its scores as official lesion-wise challenge results. Do not claim an unknown subset-selection method was random or representative.

The current official [post-challenge access terms](https://www.synapse.org/Synapse:syn53708249/wiki/627759) specify CC BY-NC, link to CC BY-NC 4.0, and prescribe attribution and citations, including the GLI manuscript and [MedPerf](https://doi.org/10.1038/s42256-023-00652-2). Follow those terms rather than inferring permission from the mirror or the paper's own license. Use [CLAIM 2024](https://doi.org/10.1148/ryai.240300) for transparent reporting of sources, reference annotations, partitions and limitations; it is not dataset certification. Keep MRI data, clinical workbooks, predictions and checkpoints outside the public Git repository.

Private evidence is retained under ignored `outputs/brats_provenance_review/`: official-metadata row reconciliation, workbook digest, Kaggle metadata and public Synapse terms snapshots. No MRI download, training change or outer-test evaluation was performed for this update.

## 7. Development Decision (2026-12-02)

Continue development on the fixed 200-case subset. Defer source-archive content verification and larger-cohort experiments as explicit remaining work; do not relabel unfinished provenance checks as complete.

Preserve both completed 50-epoch nnU-Net Fold 0 runs as development references (Macro-4 All-State Dice 0.746137 and 0.743308; nine recurring empty-prediction ET misses). No 100-epoch run is required before studying another architecture. The existing evidence does not establish that nnU-Net has converged or that longer training would improve training performance alone: validation performance could improve, plateau or worsen. A longer run would change both the optimizer-update budget and PolyLR trajectory.

The next requested model is a separate, corrected five-class SwinUNETR research baseline. Prepare a pinned Kaggle notebook and measured GPU preflight before training; retain the frozen patient-grouped split, outer-test lock, raw labels 0–4, native-space evaluation and small-lesion/empty-target reporting. Record its initialization, preprocessing, sampling, losses, optimizer, update budget and memory settings. Disclose differences from nnU-Net as a pipeline comparison. Validate this baseline before deciding on modifications, ensembles or integration into the legacy application; historical leaked/mis-mapped scores remain historical results.
