# CranioVision — Milestone 2B.1: Deterministic v2 Preprocessing & Native-Space Restoration

**Date:** 2026-11-28  
**Preprocessing Version:** `cranovision_preproc_v2.0.0` (`src/cranovision/data/preprocessing_v2.py`)  
**Label Schema:** `brats_gli_2024_5class_v1` (`src/cranovision/data/labels_v2.py`)  
**Split Manifest:** `brats_gli_2024_5fold_patient_grouped_v1` (`manifest_structure_sha256`: `ce8c59dc4cd02e7c98eab9651c532a97939cbfb8ee3746f4afdc297ef926283f`)  
**Scope Boundary:** Deterministic preprocessing and native-space restoration verification only. Isolated from legacy `transforms.py`, `dataset.py`, `config.py`, `data_split.json`, checkpoints, and legacy results. No random patch sampling, augmentation, or model training occurs in Milestone 2B.1.

---

## 1. Fixed v2 Preprocessing Specification

| Parameter | Fixed Contract (`cranovision_preproc_v2.0.0`) |
|---|---|
| **MRI channel order** | `("t1n", "t1c", "t2w", "t2f")` stacked channel-first `(C, X, Y, Z)` (`C = 4`) |
| **Geometry validation** | All 4 modalities (and label, when supplied) must match in 3D shape and 4×4 affine (`atol = 1e-4`) |
| **Orientation** | Canonical `RAS` via pure axis flips/permutations (`nibabel.orientations`; **no interpolation**) |
| **Target spacing & resampling** | `1.0 × 1.0 × 1.0 mm`. **No resampling** when native spacing matches within `1e-3 mm` (`0/200` audited local scans resampled). When resampling is required on external inputs: linear (`order=1`) for images and **nearest-neighbor (`order=0`)** for labels |
| **Foreground cropping** | Bounding box of voxels where **any** MRI channel `!= 0`, computed from the raw MRI images **before normalization**. Segmentation masks are **never** consulted — image outputs and image-pipeline metadata are bit-identical whether labels are supplied or absent |
| **Intensity normalization** | Per-channel z-score using `float64` mean/std computed over the image-derived foreground mask; voxels outside the mask are set to `0.0` |
| **Spatial padding (val/inference)** | Symmetric constant padding (image `0.0`, label `0`) so every spatial axis is `>= 128` and divisible by `32`. **No fixed center crop** — the complete foreground volume is preserved |
| **Dtypes & raw labels** | Image: `float32` `(4, X, Y, Z)`; Label: `uint8` `(1, X, Y, Z)` with raw labels `0..4` (`BG, NETC, SNFH, ET, RC`) preserved verbatim and validated via `labels_v2.validate_raw_labels` |
| **Native-space restoration** | JSON-serializable per-case transform record inverted by `restore_to_native()` / `restore_label_to_native_nifti()`: unpad → uncrop (zero-fill) → optional nearest-neighbor un-resample for labels → inverse reorientation → original NIfTI shape, affine, and orientation. **Voxel-exact restoration is verified for the current no-resampling cohort (`0/200` scans resampled); resampled inputs retain native output geometry (shape, affine, orientation) with nearest-neighbor label interpolation without a general guarantee of exact voxel recovery.** |

---

## 2. Full-Cohort Audit Results (All 200 Local Scans, 39 Patients)

Executed via `python -m src.cranovision.analysis.preprocessing_v2_audit --workers 4` (`audit_schema_version = 2b1.1.0`, `audit_status.ok = true`, `exit_code = 0`).

| Audit Check | Result | Measured Detail |
|---|---|---|
| Raw images finite (all 4 modalities) | **200 / 200** | `0` `NaN`/`Inf` voxels across all 800 modality volumes |
| Raw labels valid (`{0, 1, 2, 3, 4}`) | **200 / 200** | Strict `labels_v2` validation passed on every scan |
| Modality-modality & image-label alignment | **200 / 200** | All scans native `LAS`, `182×218×182`, `1×1×1 mm`, `max_affine_diff = 0.0` |
| Unnecessary resampling avoided | **200 / 200** | `0 / 200` scans resampled (`resampled = False` everywhere) |
| Preprocessed finite, fixed dtypes, valid padded shapes | **200 / 200** | `float32` image, `uint8` label; padded shapes: `160×192×160` (`165`), `128×192×160` (`28`), `160×160×160` (`6`), `160×160×128` (`1`) |
| Per-class voxel loss during deterministic crop | **200 / 200 (0 lost)** | `NETC`: `267,308→267,308` (`0` lost); `SNFH`: `11,802,882→11,802,882` (`0` lost); `ET`: `1,994,453→1,994,453` (`0` lost); `RC`: `2,595,242→2,595,242` (`0` lost) |
| Image-only vs. image+label equivalence | **200 / 200** | Bit-identical image array, foreground mask, and `image_pipeline` record |
| Exact label round-trip (through NIfTI serialization) | **200 / 200** | `0` mismatched voxels across all 200 scans |
| Restored NIfTI shape, affine, and orientation | **200 / 200** | `182×218×182`, `LAS`, `uint8`, `restored_affine_max_diff = 0.0` |
| Foreground mask round-trip | **200 / 200** | Exact voxel-wise match against native image-derived foreground |
| Image restoration + de-normalization round-trip | **200 / 200** | Max relative error `9.27e-7` (median `4.76e-7`, tolerance `1e-4`) |
| Foreground z-score normalization | **200 / 200** | Max `|mean| = 7.05e-11`, max `|std - 1| = 2.58e-10`, `0` degenerate channels |

### Key Measured Observations
- **Crop tightness:** Image-derived foreground crops span `X: 121–148` (median `134`), `Y: 157–185` (median `174`), `Z: 128–158` (median `144`), retaining `35.8%–54.2%` (median `46.3%`) of the native bounding box while preserving **100% of annotated voxels**.
- **Boundary-adjacent annotations:** `15/200` scans have annotated voxels touching the image-derived crop boundary (`distance = 0` voxels; `59/200` within `<= 2` voxels), confirming why no center crop may be applied and why boundary-lesion preservation must be tested explicitly.
- **Zero-intensity voxels inside bounding box:** Across all 200 scans, `283` annotated voxels (out of `16,659,885` total foreground tumor voxels, `0.0017%`) have `0` intensity in all four raw MRI channels, yet all `283` lie strictly inside the brain foreground bounding box (`0` voxels lost by cropping; intensity remains `0.0` after foreground z-scoring).

---

## 3. Artifacts & Visual Evidence

- Machine-readable audit outputs (`outputs/audit/milestone2b1/`):
  - `preprocessing_audit_summary_v2.json`
  - `preprocessing_case_audit_v2.csv` (200 rows)
  - `preprocessing_records_v2.jsonl` (200 JSON-serializable transform records)
- Figures (`outputs/audit/milestone2b1/figures/`):
  - `preprocessing_audit_summary_v2.png`
  - `roundtrip_BraTS-GLI-02143-104.png` (fixed Milestone 1/2A `netc_present` reference case)
  - `roundtrip_BraTS-GLI-02247-101.png` (fixed Milestone 1 `small_lesion` reference case)
  - `roundtrip_BraTS-GLI-02066-105.png` (data-driven boundary case: `0` vox from crop boundary, `0` lost)
- Interactive notebook: `research/audit/dataset_review.ipynb` (Section 8).

> **Reference Annotations vs. Model Predictions:** All Milestone 2B.1 figures and tables inspect BraTS-GLI 2024 **reference annotations (`*-seg.nii`)** passed through the preprocess → restore pipeline. No model predictions are generated or displayed in Milestone 2B.1.
