# CranioVision — Milestone 2C.1: Evaluation Metrics & Baseline Loss Specification

**Date:** 2026-11-28  
**Metrics Module:** `src/cranovision/training/metrics_v2.py` (`METRICS_V2_VERSION = "cranovision_metrics_v2.0.0"`)  
**Loss Module:** `src/cranovision/training/losses_v2.py` (`LOSSES_V2_VERSION = "cranovision_losses_v2.0.0"`)  
**Label Schema:** `brats_gli_2024_5class_v1` (`src/cranovision/data/labels_v2.py`)  
**Scope Boundary:** Isolated from legacy `src/cranovision/training/{metrics.py, trainer.py}`, legacy splits, checkpoints, and saved results. No model training, legacy checkpoint evaluation, or outer-test prediction access occurs in Milestone 2C.1.

---

## 1. BraTS-GLI 2024 Primary Sources & Exact Evaluation Code Citations

### Verified Primary Sources & Code Revisions
1. **de Verdier et al. (2024)**, *"The 2024 Brain Tumor Segmentation (BraTS) Challenge: Glioma Segmentation on Post-treatment MRI"*, `arXiv:2405.18368v1` (May 28, 2024; https://arxiv.org/abs/2405.18368).
   - Defines the four post-treatment glioma foreground labels (`1 = NETC`, `2 = SNFH`, `3 = ET`, `4 = RC`) and six evaluated sub-regions (`ET={3}`, `TC={1,3}`, `WT={1,2,3}`, `RC={4}`, `NETC={1}`, `SNFH={2}`, with `RC` excluded from `TC` and `WT`).
2. **Official BraTS-GLI 2024 Evaluation Implementation:** `rachitsaluja/BraTS-2024-Metrics`, commit `f1131e340e155908553c226675644a6363b998b7` (2025-07-15), file [`metrics_GLI.py`](https://github.com/rachitsaluja/BraTS-2024-Metrics/blob/f1131e340e155908553c226675644a6363b998b7/metrics_GLI.py):
   - **Region definitions (`L134–L158`):** `WT = {1,2,3}`, `TC = {1,3}`, `NETC = {1}`, `SNFH = {2}`, `ET = {3}`, `RC = {4}`.
   - **Lesion-wise connected-component dilation (`L279–L288, L316–L319, L597`):** `dil_factor = 3` (`WT`, `TC`, `ET`) and `dil_factor = 5` (`NETC`, `RC`), 26-connectivity connected components.
   - **Lesion volume filter thresholds (`L311–L314, L892–L895, L929–L930`):** `lesion_volume_thresh = 10` voxels for `ET` and `20` voxels for all other compartments (note: an inline comment at `L911` still mentions `<= 50` from BraTS 2023, whereas the executed BraTS-GLI 2024 thresholds at `L892–L895` are `10` and `20` voxels).
   - **HD95 infinite/FP/FN penalty (`L922–L923, L951–L952, L997`):** replaces `np.inf` and penalizes unmatched FP components with **`337 mm`** (matching the `182×218×182` BraTS-GLI 2024 grid diagonal `≈ 337.3 mm`).
   - *Historical contrast (BraTS 2023):* `rachitsaluja/BraTS-2023-Metrics`, commit `43c905242b2eecf421d4ab2da7af8ece9777d322` (2023-10-12), `metrics.py`, used a `50`-voxel filter and `374 mm` penalty corresponding to the older `240×240×155` pre-operative grid diagonal.
3. **Reinke et al. (2024)**, *"Understanding metric-related pitfalls in image analysis validation"*, *Nature Methods* 21, 182–194 (`DOI: 10.1038/s41592-023-02150-0`).
   - Guides explicit empty-target stratification, reporting defined vs. undefined HD95 counts, tiny-lesion transparency, and patient-clustered aggregation.

### Official Challenge Ranking vs. CranioVision Pilot Conventions

| Aspect | Official BraTS-GLI 2024 Challenge (`metrics_GLI.py@f1131e34`) | CranioVision Milestone 2C.1 Pilot Metrics (`metrics_v2.py`) |
|---|---|---|
| **Evaluated regions** | `WT`, `TC`, `NETC`, `SNFH`, `ET`, `RC` (`L134–L158`, `L250`) | **Primary 4:** `ET={3}`, `TC={1,3}`, `WT={1,2,3}`, `RC={4}` + `primary_macro_4`; **Auxiliary 2 (separate):** `NETC={1}`, `SNFH={2}` |
| **Spatial aggregation** | **Lesion-wise** (connected-component matching, `dil_factor=3/5`, `lesion_volume_thresh=10` for `ET` / `20` others) | **Pilot convention:** whole-volume (global) per-region Dice & symmetric surface HD95 (mm), **no** dilation or small-lesion volume filtering (retains 1–12 voxel `ET` lesions verbatim) |
| **HD95 FP/FN penalty** | `337 mm` per missed/FP lesion (`L923, L952, L997`) | **Pilot convention:** `DEFAULT_HD95_PENALTY_MM = 337.0` adopted as a configurable cap for `hd95_penalized_mm` on our `182×218×182` grid, always paired with unpenalized `hd95_defined_mm` + `n_hd95_defined`/`n_hd95_undefined` |
| **Cohort aggregation & CIs** | Challenge case/rank aggregation | **Pilot convention:** patient-averaged primary (`n = 39` patients, visits averaged within patient first), scan-level secondary (`n = 200`), patient-clustered percentile bootstrap CIs (`n_bootstrap = 2000`, `confidence_level = 0.95`, `seed = 2024`) |
| **Baseline loss settings** | N/A (evaluation only) | **Pilot convention:** 5-class softmax Dice + CE (`dice_weight = ce_weight = 1.0`, `include_background_in_dice = False`, `smooth_nr = smooth_dr = 1e-5`, `dice_mode = "per_sample"`) |

---

## 2. Per-Region Dice & HD95 Specification (`metrics_v2.py`)

For a binary reference mask $R \in \{0,1\}^{X \times Y \times Z}$, binary prediction $P \in \{0,1\}^{X \times Y \times Z}$, and physical voxel spacing $(s_x, s_y, s_z) > 0$ in mm:

- **Surface extraction:** 6-connected 3D binary erosion with `border_value=0` ($\partial A = A \land \neg\,\mathrm{erode}_6(A, \text{border\_value}=0)$), so boundary-touching masks and 1-voxel lesions retain 100% of their surface voxels.
- **Symmetric HD95 (mm):** 95th percentile (`np.percentile(..., 95)`) of pooled anisotropic Euclidean surface distances $d_{P \to R} \cup d_{R \to P}$ (`scipy.ndimage.distance_transform_edt(..., sampling=spacing_mm)`).

### Explicit 4-State Edge-Case Contract

| Case State | Condition | `dice` | `hd95_mm` (unpenalized) | `hd95_defined` | `hd95_penalized_mm` | Notes |
|---|---|---:|---:|:---:|---:|---|
| `both_present` | $\|R\| > 0,\ \|P\| > 0$ | $\frac{2\|P \cap R\|}{\|P\| + \|R\|}$ | exact float $\ge 0$ (`0.0` if $P = R$) | `True` | `= hd95_mm` | Disjoint masks ($\|P \cap R\| = 0$) yield `dice = 0.0` and finite `hd95_mm > 0` |
| `both_empty` (TN) | $\|R\| = 0,\ \|P\| = 0$ | `1.0` | `None` / `NaN` | `False` | `0.0` | Excluded from `dice_present_ref` and `hd95_defined_mm` |
| `false_negative_empty_pred` (FN) | $\|R\| > 0,\ \|P\| = 0$ | `0.0` | `None` / `NaN` | `False` | `337.0` (configurable) | Included in `dice_all` & `dice_present_ref` (`0.0`); surface distance undefined |
| `false_positive_empty_ref` (FP) | $\|R\| = 0,\ \|P\| > 0$ | `0.0` | `None` / `NaN` | `False` | `337.0` (configurable) | Included in `dice_all` (`0.0`); excluded from `dice_present_ref`; tracks `fp_voxels` |

### Presence Statistic Clarification (`nonempty_pred_rate_on_present_ref`)
- `nonempty_pred_rate_on_present_ref = n_both_present / (n_both_present + n_false_negative_empty_pred)` measures **only the fraction of reference-positive scans (`|R| > 0`) that receive any non-empty prediction (`|P| > 0`)**.
- **Important:** It does **not** measure spatially correct lesion detection—a completely disjoint prediction with `Dice = 0.0` still has `|P| > 0` and therefore yields `nonempty_pred_rate_on_present_ref = 1.0`. Spatial overlap must always be read from `dice_present_ref` and `hd95_defined_mm`.

---

## 3. Hierarchical Aggregation, Safeguards & Patient-Clustered Bootstrap CIs

1. **Strict identifier safeguards (before string coercion):** `aggregate_cohort_metrics_v2` rejects missing keys, `None`, non-`str` values (`int`, `bool`, `float`, etc.), blank/whitespace-only strings for both `case_id` and `patient_id`, and **duplicate `case_id` entries**. `patient_clustered_bootstrap_ci` likewise rejects non-string or blank patient keys.
2. **Patient-averaged primary summary:** For each patient $p$ and metric $m$, finite visit values are averaged **within patient $p$ first**, then averaged equally across contributing patients (`n_patients_contributing` reported explicitly).
3. **Scan-level secondary summary:** Unweighted mean, std, median, and IQR across all finite scan records (`n_scans_contributing` reported explicitly).
4. **Patient-clustered bootstrap CIs:** Deterministic seeded resampling of $N_p$ **patients with replacement** (keeping longitudinal visit clusters intact; pilot defaults `n_bootstrap = 2000`, `confidence_level = 0.95`, `seed = 2024`).

---

## 4. Five-Class Softmax Dice + Cross-Entropy Baseline Loss Specification (`losses_v2.py`)

Aligned with the approved Milestone 2A pilot decision (5-class softmax baseline first; region-based targets retained for a later controlled experiment):

### Strict Tensor-Type Separation
- **`logits`**: raw unnormalized floating-point `(B, 5, D, H, W)` (validated finite).
- **`probabilities`**: `torch.softmax(logits.float(), dim=1)` via `logits_to_probabilities_v2`.
- **`targets`**: integer class indices `(B, 1, D, H, W)` or `(B, D, H, W)` strictly in `{0, 1, 2, 3, 4}` (`float` and `bool` rejected).

### Configurable Defaults & Exact Padding Treatment (`DiceCELossConfigV2`)
$$\mathcal{L} = w_{\text{dice}} \mathcal{L}_{\text{Dice}}(\text{softmax}(z), y) + w_{\text{ce}} \mathcal{L}_{\text{CE}}(z, y)$$

| Setting | Pilot Default | Behavior & Rationale |
|---|---|---|
| `num_classes` | `5` | Canonical BraTS-GLI 2024 classes `0=BG, 1=NETC, 2=SNFH, 3=ET, 4=RC` |
| `dice_weight` / `ce_weight` | `1.0` / `1.0` | Equal-weight hybrid Dice + CE baseline |
| `include_background_in_dice` | `False` | Excludes class `0` (`BG`) from the soft-Dice class loop (`NETC, SNFH, ET, RC` only); `CE` supervises all 5 classes `0..4`. |
| `smooth_nr` / `smooth_dr` | `1e-5` / `1e-5` | Laplace smoothing preventing `0/0` NaNs when a class is absent in a patch/batch. |
| `dice_mode` / `class_reduction` | `"per_sample"` / `"mean"` | Per-sample soft Dice averaged across batch and included classes (also supports `"batch"` and `"weighted_mean"`). |
| **Padding treatment (CRITICAL)** | Default `valid_mask = None` (existing formula preserved); optional explicit `valid_mask` | **Excluding class `0` (`BG`) from Dice (`include_background_in_dice=False`) does NOT exclude padded voxels from soft Dice:** padded voxels carry label `0` (`one_hot_inc = 0`), but any non-zero foreground softmax probability $p_c(x) > 0$ predicted at a padded voxel still enters the spatial denominator $\sum_x p_c(x)$ and receives gradients alongside background CE supervision. **Only an explicit boolean padding-validity mask (`valid_mask`)** excludes padded voxels from both soft Dice and CE. |
| **Padding-validity mask vs. MRI foreground mask** | Distinct masks | A **padding-validity mask (`valid_mask`)** is `True` on the entire unpadded cropped bounding box (including unpadded non-brain background voxels) and `False` **only** on constant-padded border voxels. It is **not** the same as `preprocessing_v2`'s **MRI `foreground_mask`** (`any channel != 0`, skull-stripped brain voxels only). |
