# MU-Glioma-Post Kaggle Mirror — Audit Close-Out Report

**Inspected Source:** Kaggle mirror `stacyvangepuram/mu-glioma-post` (`https://www.kaggle.com/datasets/stacyvangepuram/mu-glioma-post`), audited on Kaggle CPU (`dpheshanranasinghe/craniovision-mu-glioma`, commit `e36ba524`).  
**Official Reference (NOT directly audited):** TCIA collection `MU-Glioma-Post` (`https://www.cancerimagingarchive.net/collection/mu-glioma-post/`) and data paper (`https://doi.org/10.1038/s41597-025-06011-7`).  
**Attribution Scope:** Every empirical finding below applies strictly to the **inspected Kaggle mirror snapshot** (`outputs/mu_glioma_kaggle_recovered/`, git-ignored). This audit does **not** establish that the official TCIA collection is defective, nor does it establish that `203` patient folders correspond to `203` independent patients.

---

## 1. Separated Verification Statuses (No Collapsed PASS)

| Dimension | Reported Status (Inspected Kaggle Mirror) |
| --- | --- |
| `audit_scope` | `full_cohort_audited` (`596/596` timepoints audited on Kaggle CPU) |
| `file_integrity` | `verified_clean` (`0` unreadable files, `0` sform/qform diffs, `0` oblique affines) |
| `completeness` | `partial_incomplete_timepoints_present` (`594/596` complete 5-file cases; `2` missing masks) |
| `label_compatibility` | `compatible_5class_0_to_4` (`0` non-integer or unexpected labels across `594` masks) |
| `provenance_verification` | **`official_equivalence_unverified`** (`provenance_verified = false`) |
| `brats_overlap` | **`unresolved_possible_overlap`** (`brats_independence_verified = false`) |

---

## 2. Key Empirical Findings on the Inspected Kaggle Mirror

- **Inventory & geometry:** `203` `PatientID_*` folders, `596` longitudinal `Timepoint_*` visits (`89.15 GB`), `594` complete labeled cases (`t1n`, `t1c`, `t2w`, `t2f`, `seg`), and **no attached clinical spreadsheets**. All `596` visits share `240×240×155`, `1.0×1.0×1.0 mm`, `LPS` geometry (distinct from our BraTS-GLI 2024 cohort's `182×218×182`, `LAS`, MNI-152 space). Across the `594` masks, label prevalence is `NETC 53.0%` (`315/594`, median `1.10 cm³`), `SNFH 99.5%`, `ET 91.9%`, and `RC 87.5%`.
- **Two missing masks:** `PatientID_0187/Timepoint_3` and `PatientID_0191/Timepoint_1` have all four MRI sequences but lack segmentation masks.
- **Eleven cross-ID duplicate MRI pairs linking six patient-ID pairs:** Across the inspected mirror, `11` visit pairs under **six distinct `PatientID_*` pairs** (`0006/0010`, `0018/0032`, `0020/0021`, `0060/0062`, `0113/0132`, `0198/0256`) share **identical raw SHA-256 hashes for all four MRI modalities** (`t1n`, `t1c`, `t2w`, `t2f`); **three** pairs also have identical mask hashes while **eight** pairs have **different** segmentation masks on identical MRI volumes. Consequently, `203` `PatientID_*` folders do **not** establish `203` independent patients, and naive folder-grouped splitting on this mirror would leak identical MRIs (with conflicting masks) across splits.
- **Five image-bounding-box clipping cases (`33` reference voxels total):** Applying image-only nonzero-MRI bounding-box cropping to the inspected mirror would clip `33` annotated voxels across `5` visits:
  - `PatientID_0038/Timepoint_5`: `20` `RC` voxels
  - `PatientID_0191/Timepoint_3`: `5` `SNFH` voxels
  - `PatientID_0208/Timepoint_1`: `4` `ET` voxels
  - `PatientID_0204/Timepoint_4`: `3` `ET` voxels
  - `PatientID_0198/Timepoint_3`: `1` `SNFH` voxel
- **Unresolved provenance & BraTS overlap:** No authoritative official TCIA checksum manifest was available (`official_equivalence_unverified`). Possible subject overlap between this mirror and our BraTS-GLI 2024 cohort (including locked outer-test patients) cannot be ruled out from differing patient IDs or atlas geometry (`unresolved_possible_overlap`).

---

## 3. Decision & Evidence Preservation

- **Decision:** **Defer MU-Glioma-Post training.** Do not mix this mirror into BraTS-GLI 2024 training, do not touch existing BraTS splits or locked outer-test patients, and do not train standalone MU-Glioma-Post models until official TCIA provenance, the 6 cross-ID duplicate patient clusters (and conflicting masks), and BraTS overlap are resolved.
- **Evidence preservation:** All detailed inventories, SHA-256 hashes, audit JSON/CSV reports, logs, and rendered figures are preserved privately under git-ignored `outputs/mu_glioma_kaggle_recovered/` (verified via `recovery_verification.json` and `review_findings.json`). No private inventories, hashes, figures, or clinical materials are committed to Git.
