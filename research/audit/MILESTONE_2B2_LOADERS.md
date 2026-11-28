# CranioVision — Milestone 2B.2: Training Data Loading, Patch Sampling & Conservative Augmentation

**Date:** 2026-11-28  
**Loaders Version:** `cranovision_loaders_v2.0.0` (`src/cranovision/data/loaders_v2.py`)  
**Preprocessing Version:** `cranovision_preproc_v2.0.0` (`src/cranovision/data/preprocessing_v2.py`)  
**Label Schema:** `brats_gli_2024_5class_v1` (`src/cranovision/data/labels_v2.py`)  
**Split Manifest:** `brats_gli_2024_5fold_patient_grouped_v1` (`manifest_structure_sha256`: `ce8c59dc4cd02e7c98eab9651c532a97939cbfb8ee3746f4afdc297ef926283f`)  
**Scope Boundary:** Training/evaluation data loading, patient-balanced sampling, foreground-aware patch sampling, conservative augmentation, deterministic caching, and reproducibility verification only. Legacy pipelines, splits, checkpoints, and saved results are preserved untouched. No model training occurs in Milestone 2B.2.

---

## 1. Isolated Loader Architecture, Partition Guards & Caching Boundary

- **Train (`TrainDatasetV2` + `PatientBalancedScanSamplerV2`):** Applies foreground-aware/random 3D patch sampling and conservative augmentation **only** to `train` partitions. Outputs `image` (`torch.float32`, `(B, 4, px, py, pz)`), `label` (`torch.int64` / `long`, `(B, 1, px, py, pz)` with raw labels `0..4` preserved strictly), and `foreground_mask` (`torch.bool`).
- **Validation & Test (`EvalDatasetV2`):** Returns the **complete deterministic preprocessed volume** with no patch cropping, no augmentation, and `batch_size = 1` enforced (preserving variable padded shapes `160×192×160`, `128×192×160`, etc., along with the JSON-serializable transform `record` for native-space restoration).
- **Partition, Fold & Manifest Guards (`validate_case_dicts_against_manifest_v2`):**
  - Rejects any record whose declared `partition` conflicts with the requested `train`/`val`/`test` partition (and rejects missing `partition` metadata on production paths).
  - Rejects any record whose `fold` conflicts with the requested fold or conflicts across records in the same dataset (mixed folds, non-integer/boolean fold IDs).
  - Validates all production records (including subsets passed via `case_dicts_override`) strictly against the approved manifest (`brats_gli_2024_5fold_patient_grouped_v1.json`), catching spoofed `partition` or `fold` metadata. Synthetic test fixtures must opt in explicitly via `allow_synthetic_override=True` (which still enforces partition/fold consistency).
- **Concurrency-Safe Deterministic Preprocessing Cache (`DeterministicPreprocessCacheV2`):**
  - Caches **only** deterministic `preprocessing_v2` outputs (`image`, `foreground_mask`, optional `label`, and UTF-8 `record_json`) inside a **single self-contained `.v2.npz` archive** keyed by `(case_id, preprocessing_version, config_sha256, input_file_fingerprints)`.
  - Writes to a globally unique temporary file (`.<key>.<pid>.<tid>.<uuid>.tmp.npz`), flushes and `fsync`s the complete archive, and publishes atomically via publish-once `os.link` (falling back to `os.replace` on non-hardlink filesystems) with `finally` cleanup—safe under concurrent cold-cache requests from multiple `DataLoader` workers on both Windows and POSIX.
  - Random patch sampling and augmentation always execute dynamically outside the cache, and cached arrays are returned as copies so stochastic ops never mutate cached volumes.
- **Strict Sample Rejection (`validate_preprocessed_sample_v2`):** Rejects any sample with non-finite images (`NaN`/`Inf`), invalid labels outside `{0, 1, 2, 3, 4}` (or fractional/non-finite/bool), modality/label/record geometry mismatches, or any recorded deterministic crop loss (`total_foreground_voxels_lost > 0`).
- **Seeding:** `seed_everything_v2()` seeds Python `random`, NumPy, and PyTorch CPU/CUDA; picklable `WorkerInitFnV2` seeds every DataLoader worker (`spawn`-safe on Windows); and `PatientBalancedScanSamplerV2` yields deterministic per-`(base_seed, epoch, draw_idx, case_idx)` seeds so runs are bit-identical across repeated executions and across `num_workers = 0` vs. `num_workers = 2` / `4`.

---

## 2. Patient-Balanced & Foreground-Aware Patch Sampling Policy

### Patient-Balanced Policy (`patient_uniform_stratified_visits`)
- Each unique training patient receives identical expected sampling probability `1 / n_patients` regardless of longitudinal visit count (`4–10` visits/patient).
- Within each epoch, patients are drawn in shuffled full permutations (each patient appears `floor(M / N_p)` or `ceil(M / N_p)` times), and visits within each patient cycle in shuffled order so each visit receives expected weight `1 / (n_patients × n_visits_of_patient)`.

### Configurable Patch Sampling (`PatchSamplingConfigV2`)
- **Default patch size:** `(128, 128, 128)` (configurable; symmetrically zero-padded only if a custom patch size exceeds a volume axis).
- **Foreground vs. random probability:** `foreground_prob = 0.67` (~2/3 foreground-centered patches, ~1/3 uniform random patches; configurable in `[0.0, 1.0]`).
- **Foreground class weights:** equal default weights `0.25` across all four foreground classes (`1: NETC`, `2: SNFH`, `3: ET`, `4: RC`; configurable).
- **Absent-class handling:** For each scan, weights are renormalized strictly over the scan's present foreground classes (`count > 0`). If a scan has zero annotated foreground voxels, sampling falls back cleanly to `random_fallback_no_foreground`.
- **Tiny-lesion handling (`<= 500` voxels):** Anchor jitter is strictly clamped to guarantee the chosen anchor voxel stays inside the sampled patch **before augmentation** (`100%` pre-augmentation containment), with an interior margin (`tiny_lesion_inner_margin_fraction = 0.25`) keeping tiny lesions away from patch borders whenever volume geometry permits. **Clarification:** These containment results describe **pre-augmentation patch sampling only**; they do **not** guarantee voxel preservation after stochastic small-angle affine augmentation (nearest-neighbor rotation/scaling) and do **not** imply segmentation model accuracy on tiny lesions.

---

## 3. Documented Conservative Augmentation Probabilities (`AugmentationConfigV2`, Train Only)

| Transform | Scope | Probability | Parameters | Label Preservation |
|---|---|---:|---|---|
| Random axis flips (X, Y, Z) | Image + Label + Mask | `0.50` per axis | Independent per spatial axis | Exact array flip (`0..4`) |
| In-plane 90° axial rotation (X–Y) | Image + Label + Mask | `0.25` | `k ∈ {1, 2, 3}` (when `X == Y`) | Exact permutation (`0..4`) |
| Small 3D rotation + isotropic zoom | Image + Label + Mask | `0.20` | `±10.0°` per axis, scale `[0.90, 1.10]` | `order=1` image; **`order=0` nearest-neighbor label & mask** |
| Multiplicative intensity scaling | **Image only** (inside fg mask) | `0.30` | Per-channel `[0.90, 1.10]` | Label & 0-bg untouched |
| Additive intensity shift | **Image only** (inside fg mask) | `0.30` | Per-channel `[-0.10, +0.10]` z-score | Label & 0-bg untouched |
| Contrast scaling around fg mean | **Image only** (inside fg mask) | `0.20` | Per-channel `[0.85, 1.15]` | Label & 0-bg untouched |
| Additive Gaussian noise | **Image only** (inside fg mask) | `0.20` | `σ ∈ [0.01, 0.05]` z-score | Label & 0-bg untouched |

---

## 4. Measured Sampling Audit — Fold 0 Train (`20` Epochs, `2,360` Draws, `23` Patients / `118` Scans)

Executed strictly on **Fold 0 `train`** (`python -m src.cranovision.analysis.loaders_v2_audit`; `audit_status.ok = true`, `exit_code = 0`).

| Metric | Measured Result |
|---|---|
| **Patient sampling share (23 patients)** | Target `4.35%` each → actual **`4.24%–4.49%`** (`max |dev| = 0.144%`), eliminating raw visit-count imbalance (`3.39%–8.47%`, 2.5× skew) |
| **Per-visit sampling share (118 scans)** | Inversely tracks visit count: `1.08%` (`4`-visit pts) → `0.87%` (`5`v) → `0.73%` (`6`v) → `0.62%` (`7`v) → `0.54%` (`8`v) → `0.44%` (`10`-visit pt `02093`) |
| **Sampling mode split** | Foreground-centered: **`1,559` (`66.06%`)**; Random: **`801` (`33.94%`)** (configured `67% / 33%`); `1,144` draws invoked absent-class weight redistribution |
| **Foreground target-class share (of all draws / of FG draws)** | `NETC`: `7.08%` (`10.71%`); `SNFH`: `24.41%` (`36.95%`); `ET`: `15.17%` (`22.96%`); `RC`: `19.41%` (`29.38%`) |
| **Patch-level class presence (combined / FG / random)** | `NETC`: `38.39%` (`38.68%` / `37.83%`); `SNFH`: `100.0%` (`100.0%` / `100.0%`); `ET`: `73.60%` (`74.66%` / `71.54%`); `RC`: `83.98%` (`84.35%` / `83.27%`) |
| **Anchor & tiny-lesion (`<= 500` vox) containment (pre-augmentation patch sampling)** | Anchor contained: **`1,559 / 1,559` (`100.0%`)**; Tiny-lesion targets contained: **`200 / 200` (`100.0%`)** *(patch sampling before augmentation only; not a post-affine preservation or model-accuracy guarantee)* |
| **Live DataLoader verification** | `num_workers=0` vs. `num_workers=2` bit-identical: **`True`**; Epoch 0 vs. Epoch 1 distinct (cache holds deterministic preprocessing only): **`True`**; Fold 0 `val` full volume preserved (`[1, 4, 160, 192, 160]`): **`True`** |

### Visual Evidence (Fold 0 Train Reference Annotations Only — No Model Predictions)
- `outputs/audit/milestone2b2/figures/sampling_frequencies_fold0_train.png`
- `outputs/audit/milestone2b2/figures/sampled_patches_fold0_train_BraTS-GLI-02524-105.png`
- `outputs/audit/milestone2b2/figures/synchronized_augmentation_BraTS-GLI-02524-105.png`
- `outputs/audit/milestone2b2/figures/tiny_lesion_patch_sampling_BraTS-GLI-02205-101.png`
- Interactive notebook: `research/audit/dataset_review.ipynb` (Section 9).
