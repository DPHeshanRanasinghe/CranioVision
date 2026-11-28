# CranioVision — Milestone 2A Protocol: Canonical 5-Class Labels & Patient-Grouped 5-Fold Splits

**Date:** 2026-11-27  
**Manifest ID:** `brats_gli_2024_5fold_patient_grouped_v1`  
**Manifest Path:** `data/splits/brats_gli_2024_5fold_patient_grouped_v1.json`  
**Label Schema:** `brats_gli_2024_5class_v1` (`src/cranovision/data/labels_v2.py`)  
**Scope Boundary:** Isolated from legacy `config.py`, `data/dataset.py`, `data/transforms.py`, `training/metrics.py`, `data/splits/data_split.json`, checkpoints, and legacy results. No preprocessing changes or model training occur in Milestone 2A.

---

## 1. Canonical Five-Class Specification (`labels_v2.py`)

Raw BraTS-GLI 2024 post-treatment adult glioma labels `0–4` are preserved verbatim (identity map `{0:0, 1:1, 2:2, 3:3, 4:4}`):

| Raw Label | Code | BraTS-GLI 2024 Definition | Evaluated Composite Membership |
|---:|---|---|---|
| `0` | `BG` | Background | — |
| `1` | `NETC` | Non-Enhancing Tumor Core | `TC = {1, 3}`, `WT = {1, 2, 3}` |
| `2` | `SNFH` | Surrounding Non-Enhancing FLAIR Hyperintensity | `WT = {1, 2, 3}` |
| `3` | `ET` | Enhancing Tissue | `ET = {3}`, `TC = {1, 3}`, `WT = {1, 2, 3}` |
| `4` | `RC` | Resection Cavity | `RC = {4}` (**strictly excluded from `TC` and `WT`**) |

**Strict Validation Rule:** `validate_raw_labels()` and `ValidateRawLabelsV2d` reject any label value outside `{0, 1, 2, 3, 4}`, any fractional floating-point value, any `NaN`/`Inf`, or boolean masks by raising `ValueError` rather than silently remapping or dropping voxels.

---

## 2. Deterministic Patient-Grouped 5-Fold Evaluation Splits (`patient_splits.py`)

- **Cohort covered:** All `200` audited local scans across all `39` unique patients (`BraTS-GLI-XXXXX`).
- **Grouping rule:** Every longitudinal visit (`4–10` scans per patient) stays inside the exact same partition in every fold.
- **Balanced outer bucketing (`seed=2024`):** Deterministic LPT multi-objective assignment + local pairwise swap refinement partitions the `39` patients into 5 disjoint buckets (`8, 8, 8, 8, 7` patients) balancing scan count and `NETC / ET / RC / empty-ET` prevalence.
- **Outer five-fold CV with inner patient-grouped holdout (`cyclic_next_bucket_patient_grouped`):** This protocol uses **outer five-fold cross-validation with a single cyclic patient-grouped inner holdout per outer fold** (a `3/1/1` bucket rotation), rather than full nested cross-validation. For each outer fold `k ∈ {0, 1, 2, 3, 4}`:
  - `test` = bucket `k` (strictly locked outer test)
  - `val` = bucket `(k + 1) % 5` (patient-grouped inner holdout for checkpoint selection and tuning)
  - `train` = remaining 3 buckets (`23–24` patients, `117–124` scans)

### Verified Per-Fold Summary (All 200 Scans, 39 Patients)

| Fold | Train (Pts / Scans) | Inner Val (Pts / Scans) | Outer Test (Pts / Scans) | Outer-Test `NETC` | Outer-Test `SNFH` | Outer-Test `ET` | Outer-Test `RC` | Outer-Test `TC` | Outer-Test `WT` |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **0** | 23 / 118 | 8 / 41 | 8 / 41 | 17 (41.5%) | 41 (100%) | 32 (78.0%) | 34 (82.9%) | 33 (80.5%) | 41 (100%) |
| **1** | 23 / 118 | 8 / 41 | 8 / 41 | 17 (41.5%) | 41 (100%) | 32 (78.0%) | 36 (87.8%) | 32 (78.0%) | 41 (100%) |
| **2** | 23 / 117 | 8 / 42 | 8 / 41 | 16 (39.0%) | 41 (100%) | 32 (78.0%) | 33 (80.5%) | 32 (78.0%) | 41 (100%) |
| **3** | 24 / 123 | 7 / 35 | 8 / 42 | 16 (38.1%) | 42 (100%) | 33 (78.6%) | 36 (85.7%) | 33 (78.6%) | 42 (100%) |
| **4** | 24 / 124 | 8 / 41 | 7 / 35 | 15 (42.9%) | 35 (100%) | 28 (80.0%) | 31 (88.6%) | 28 (80.0%) | 35 (100%) |

### Verified Invariants
- Valid, unique fold IDs covering `0..4` exactly (`5/5` folds PASS).
- Valid `manifest_structure_sha256` matching the canonical split structure (`ce8c59dc4cd02e7c98eab9651c532a97939cbfb8ee3746f4afdc297ef926283f`).
- Zero duplicate patient or case entries within any partition list (`5/5` folds PASS).
- Zero patient overlap and zero case overlap between `train`, `val`, and `test` within every fold (`5/5` folds PASS).
- Complete coverage (`200/200` scans and `39/39` patients) in every fold (`5/5` folds PASS), with every longitudinal visit of each patient kept in the same partition.
- Full consistency between `patient_outer_fold`, per-fold bucket metadata (`outer_test_bucket`, `inner_val_bucket`, `train_buckets`), and actual `train`/`val`/`test` patient membership (`5/5` folds PASS).
- Exactly one outer-test assignment per patient (`39/39`) and per scan (`200/200`) across the 5 folds.
- Reproducible and input-order-invariant (`manifest_structure_sha256` verified identical across shuffled input order).

---

## 3. Strict Outer-Test Lock Policy

> **Mandatory Protocol Rule:**  
> **Outer-test results (`test` partition of each fold) MUST NOT guide checkpoint selection, early stopping, probability thresholds, post-processing rules (e.g., minimum component filtering), or ensemble weights.**

- All of the above model-selection decisions must use each fold's **inner patient-grouped holdout partition (`val`)** exclusively.
- Outer-test partitions are evaluated once per locked configuration to produce out-of-fold (`OOF`) estimates over all `200` scans (`39` unseen patients).
- Because patients contribute `4–10` correlated longitudinal scans each, future Milestone 2B+ reporting will present **patient-averaged metrics as primary** alongside **scan-level metrics** and **patient-clustered confidence intervals**.

---

## 4. Approved Pilot Protocol Decisions for Milestone 2B

1. **Inner validation strategy (retained `v1` cyclic `3/1/1` holdout):**
   - Retain the cyclic `3/1/1` partition layout (outer five-fold CV with a single cyclic patient-grouped inner holdout `val = bucket (k+1)%5` per fold: `23–24` train patients / `7–8` inner-val patients / `7–8` outer-test patients).
2. **Primary metric aggregation:**
   - Report **patient-averaged metrics** (`n = 39` patients, equal patient weight so 10-scan patient `02093` does not dominate) as the **primary** summary, alongside **scan-level metrics** (`n = 200` scans) and **patient-clustered confidence intervals**.
3. **Training target parameterization:**
   - Start the first engineering baseline with **five-class softmax** (`BG, NETC, SNFH, ET, RC`, raw labels `0–4`), evaluating the four canonical BraTS-GLI 2024 regions (`ET, TC, WT, RC`).
   - Retain **region-based targets** (`ET, TC, WT, RC` sigmoid) as a controlled follow-up experiment rather than changing the initial baseline target.
4. **Pilot cohort scope:**
   - Run the initial Milestone 2B/3 engineering baselines on the current **39-patient (`200`-scan)** cohort manifest first before any expansion to the full BraTS-GLI 2024 Synapse cohort.
