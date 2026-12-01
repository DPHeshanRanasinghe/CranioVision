# MU-Glioma-Post Kaggle Mirror — Isolated CPU Audit Protocol

**Kaggle Mirror:** https://www.kaggle.com/datasets/stacyvangepuram/mu-glioma-post  
**Official TCIA Reference:** https://www.cancerimagingarchive.net/collection/mu-glioma-post/  
**Dataset Paper:** https://doi.org/10.1038/s41597-025-06011-7  

## Scope & Isolation Guardrails
- **Strictly isolated from BraTS-GLI 2024:** Implemented in dedicated modules (`src/cranovision/analysis/mu_glioma_post_audit.py` and `src/cranovision/analysis/mu_glioma_post_viz.py`) and notebook (`research/audit/mu_glioma_post_kaggle_cpu_audit.ipynb`). Existing BraTS data, manifests, splits, preprocessing, and training pipelines are untouched.
- **CPU-only, read-only:** Zero GPU required, zero training, zero inference, zero silent repair/remapping/resampling/exclusion, and no final training splits created.
- **Local vs. Kaggle boundary:** Only focused synthetic/local unit tests and notebook syntax/hygiene checks were executed locally; full real-dataset MRI execution is designed to run directly on Kaggle CPU without downloading the full MRI archive locally.

## Six Audit Stages
1. **Provenance & Authenticity:** Auto-discovers nested `PatientID_*/Timepoint_*` folders, records Kaggle owner/slug/version/license/TCIA/paper metadata, and evaluates any supplied reference manifest against **all files** in the dataset root — reporting checked/total/matched/missing/mismatched/uncovered files, manifest source, release identity, and manifest SHA-256. Self-generated hashes establish snapshot reproducibility only; without a manifest, status is **`official_equivalence_unverified`**; a matching subset reports **`partial_manifest_match`** (never full-dataset official equivalence); and a 100% file-coverage match reports **`complete_supplied_manifest_match`**, distinguishing supplied-reference matching from independently established TCIA authority.
2. **Complete Inventory:** Counts unique patients, longitudinal visits, required modalities (`t1n`, `t1c`, `t2w`, `t2f`) + segmentation (`seg`), missing/duplicate-role/extra files, and storage; compares neutrally against the published `203` patients / `596` timepoints without forcing counts; checks optional clinical spreadsheets and documents what cannot be assessed when absent.
3. **File & Geometry Integrity:** Streams every NIfTI on CPU (bounded memory + resumable per-case JSON cache) checking readability, finiteness, dimensionality, shape, spacing, orientation, affine/qform/sform consistency, within-case modality-to-mask alignment, empty/constant/negative/spike intensity flags, and integer-compatible documented labels (`0=BG, 1=NETC, 2=SNFH, 3=ET, 4=RC`). Setting `MAX_CASES_DEBUG` explicitly marks the run as a **PARTIAL DEBUG AUDIT** across statuses and unresolved issues so subset runs never imply full-cohort verification.
4. **Labels, Longitudinal Structure & Content Fingerprints:** Computes per-label prevalence, volumes (`cm³`), tiny-region counts (`<50`, `<100`, `<250` vox), 26-connected 3D components, label voxels outside nonzero-MRI support and outside the MRI bounding box, compression-independent exact array SHA-256 hashes, and low-resolution T1c near-duplicate screening flags (explicitly marked as flags requiring review, not proof).
5. **CranioVision v2 Compatibility & BraTS Overlap:** Compares observed geometry/atlas, orientation, spacing, normalization, cropping, padding, and native-space restoration against CranioVision's fixed v2 contract without assuming automatic suitability. Assesses possible overlap against `brats_gli_2024_5fold_patient_grouped_v1.json`; explicitly states that different IDs or preprocessing do not establish independence and preserves existing held-out BraTS outer-test patients.
6. **Visual Evidence & Case Inspector:** Separates plotting from auditing — summary charts reload cached `mu_glioma_audit_summary.json` without re-reading all volumes, triplanar overlays render clearly labeled **REFERENCE ANNOTATIONS** (T1c + T2-FLAIR) for deterministically selected examples, and a selectable case inspector supports on-demand inspection of any `PatientID_*/Timepoint_*`.

## Final Report Policy
Six independent dimensions (`audit_scope`, `file_integrity`, `completeness`, `label_compatibility`, `provenance_verification`, `brats_overlap`) are always reported separately — unresolved provenance, unresolved cohort overlap, or partial `MAX_CASES_DEBUG` runs are **never** collapsed into an overall PASS.

## Kaggle CPU Setup Instructions
1. Open Kaggle Notebooks and create/upload `research/audit/mu_glioma_post_kaggle_cpu_audit.ipynb`.
2. Set **Accelerator: None (CPU)** and **Internet: ON**.
3. Attach dataset **`stacyvangepuram/mu-glioma-post`** via **+ Add Input** (optionally attach a reference checksum manifest and set `OFFICIAL_MANIFEST_PATH`, `OFFICIAL_MANIFEST_SOURCE`, and `OFFICIAL_MANIFEST_RELEASE_ID`).
4. In Cell 1, set **`PINNED_COMMIT_SHA`** to the exact 40-character commit SHA on `develop` (validated and asserted on every Kaggle bootstrap path, including existing checkouts, with dirty-tree protection and stale-import kernel-restart enforcement). Keep **`MAX_CASES_DEBUG = None`** for a full-cohort audit.
5. Run All (or **Save & Run All**). Cached case JSONs, `mu_glioma_case_inventory.csv`, `mu_glioma_audit_summary.json`, and all figures are written under `/kaggle/working/outputs/mu_glioma_post_audit/`. If interrupted, re-running resumes from cached per-case JSONs automatically.
