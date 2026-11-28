# CranioVision — Milestone 2C.1: Evaluation Metrics & Baseline Loss Specification

**Date:** 2026-11-28  
**Metrics Module:** `src/cranovision/training/metrics_v2.py` (`METRICS_V2_VERSION = "cranovision_metrics_v2.0.0"`)  
**Loss Module:** `src/cranovision/training/losses_v2.py` (`LOSSES_V2_VERSION = "cranovision_losses_v2.0.0"`)  
**Label Schema:** `brats_gli_2024_5class_v1` (`src/cranovision/data/labels_v2.py`)  
**Scope Boundary:** Isolated from legacy `src/cranovision/training/{metrics.py, trainer.py}`, legacy splits, checkpoints, and saved results. No model training, legacy checkpoint evaluation, or outer-test prediction access occurs in Milestone 2C.1.

---

## 1. BraTS-GLI 2024 Primary-Source Conventions vs. CranioVision Pilot Metrics

### Primary Sources Verified
1. **de Verdier et al. (2024)**, *"The 2024 Brain Tumor Segmentation (BraTS) Challenge: Glioma Segmentation on Post-treatment MRI"*, `arXiv:2405.18368` (https://arxiv.org/abs/2405.18368).
   - Defines four raw foreground labels for post-treatment adult diffuse glioma: `1 = NETC` (Non-Enhancing Tumor Core), `2 = SNFH` (Surrounding Non-Enhancing FLAIR Hyperintensity), `3 = ET` (Enhancing Tissue), and `4 = RC` (Resection Cavity).
   - Evaluates six sub-regions: **`ET = {3}`**, **`TC = {1, 3}`**, **`WT = {1, 2, 3}`**, **`RC = {4}`** (`RC` strictly excluded from `TC` and `WT`), plus atomic **`NETC = {1}`** and **`SNFH = {2}`**.
   - Official challenge ranking uses **lesion-wise** Dice Similarity Coefficient (DSC) and **lesion-wise** 95th-percentile Hausdorff Distance (HD95) with connected-component matching (dilation + 50-voxel small-lesion threshold in the official evaluation pipeline), penalizing unmatched false-positive (FP) and false-negative (FN) lesion components with `Dice = 0.0` and fixed worst-case `HD95 = 374.0 mm`.
2. **Reinke et al. (2024)**, *"Understanding metric-related pitfalls in image analysis validation"*, *Nature Methods* 21, 182–194 (`DOI: 10.1038/s41592-023-02150-0`).
   - Documents critical pitfalls for medical segmentation evaluation: silent NaN dropping or inflation on empty reference masks, undefined surface distances on empty predictions/references, tiny-lesion sensitivity, and improper pooling across clustered/longitudinal scans.

### Explicit Distinction: Official Challenge Metrics vs. CranioVision Pilot Metrics

| Aspect | Official BraTS-GLI 2024 Challenge Ranking | CranioVision Milestone 2C.1 Pilot Metrics (`metrics_v2.py`) |
|---|---|---|
| **Evaluated regions** | `ET`, `TC`, `WT`, `RC`, `NETC`, `SNFH` (`RC` excluded from `TC`/`WT`) | **Primary 4:** `ET={3}`, `TC={1,3}`, `WT={1,2,3}`, `RC={4}`; **Auxiliary 2 (reported separately):** `NETC={1}`, `SNFH={2}` |
| **Spatial aggregation** | **Lesion-wise** (instance-level connected-component matching with dilation & 50-voxel threshold) | **Whole-volume (global) per-region Dice and symmetric surface HD95 (mm)** — no dilation or 50-voxel filtering (retains tiny lesions such as 1–12 voxel `ET` verbatim) |
| **Empty / FP / FN handling** | Component-level FP/FN penalized (`Dice = 0`, `HD95 = 374 mm`); empty-empty credited | Explicit 4-state stratification (`both_present`, `both_empty`, `false_positive_empty_ref`, `false_negative_empty_pred`), reporting **both** unpenalized defined-only HD95 (with exact defined/undefined counts) and BraTS-style penalized HD95 (`374.0 mm` FP/FN, `0.0 mm` TN), plus `dice_all` vs. `dice_present_ref` |
| **Cohort aggregation** | Case-level / challenge rank aggregation | **Primary:** patient-averaged (`n = 39` patients, averaging visits within each patient first); **Secondary:** scan-level (`n = 200`); **Uncertainty:** patient-clustered bootstrap 95% CIs |
| **Use** | Official BraTS leaderboard ranking | Reproducible validation checkpoint selection, internal model comparison, and transparent pilot paper reporting (official lesion-wise evaluation may be layered later without conflating the two) |

---

## 2. Per-Region Dice & HD95 Specification (`metrics_v2.py`)

For a binary reference mask $R \in \{0,1\}^{X \times Y \times Z}$, binary prediction $P \in \{0,1\}^{X \times Y \times Z}$, and physical voxel spacing $(s_x, s_y, s_z) > 0$ in mm:

### Surface Extraction & Symmetric HD95
- Surface voxels are extracted via 6-connected 3D binary erosion with `border_value=0`:
  $$\partial A = A \land \neg\,\mathrm{erode}_6(A, \text{border\_value}=0)$$
  Setting `border_value=0` ensures voxels touching the volume boundary are always treated as surface voxels, and 1-voxel or 1-voxel-thick lesions retain 100% of their voxels on $\partial A$.
- Exact anisotropic Euclidean distance transforms (`scipy.ndimage.distance_transform_edt(..., sampling=spacing_mm)`) compute directed surface distances:
  $$d_{P \to R} = \{\mathrm{EDT}(\neg \partial R, s)[p] \mid p \in \partial P\}, \qquad d_{R \to P} = \{\mathrm{EDT}(\neg \partial P, s)[r] \mid r \in \partial R\}$$
- **Symmetric HD95 (mm):** 95th percentile (`np.percentile(..., 95)`) of the pooled symmetric distance array $d_{P \to R} \cup d_{R \to P}$.

### Explicit 4-State Edge-Case Contract

| Case State | Condition | `dice` | `hd95_mm` (unpenalized) | `hd95_defined` | `hd95_penalized_mm` | Notes |
|---|---|---:|---:|:---:|---:|---|
| `both_present` | $\|R\| > 0,\ \|P\| > 0$ | $\frac{2\|P \cap R\|}{\|P\| + \|R\|}$ | exact float $\ge 0$ (`0.0` if $P = R$) | `True` | `= hd95_mm` | Complete spatial miss ($\|P \cap R\|=0$) yields `dice = 0.0` and finite `hd95_mm > 0` |
| `both_empty` (TN) | $\|R\| = 0,\ \|P\| = 0$ | `1.0` | `None` / `NaN` | `False` | `0.0` | Excluded from `dice_present_ref` and `hd95_defined_mm` so empty scans never silently inflate scores |
| `false_negative_empty_pred` (FN) | $\|R\| > 0,\ \|P\| = 0$ | `0.0` | `None` / `NaN` | `False` | `374.0` (configurable) | Included in `dice_all` and `dice_present_ref` (`0.0`); surface distance undefined |
| `false_positive_empty_ref` (FP) | $\|R\| = 0,\ \|P\| > 0$ | `0.0` | `None` / `NaN` | `False` | `374.0` (configurable) | Included in `dice_all` (`0.0`); excluded from `dice_present_ref`; tracks `fp_voxels` & `fp_volume_cm3` |

### Reporting Groups
- **Primary regions:** `("ET", "TC", "WT", "RC")` + macro mean `mean_primary_4` across those 4 regions only.
- **Auxiliary atomic regions (reported separately):** `("NETC", "SNFH")`.
- Every summary reports `dice_all`, `dice_present_ref`, `hd95_defined_mm` (always paired with `n_hd95_defined` and `n_hd95_undefined`), `hd95_penalized_mm`, `empty_ref_specificity`, `present_ref_detection_rate`, and exact 4-state counts.

---

## 3. Hierarchical Aggregation & Patient-Clustered Bootstrap CIs

Because the local cohort contains `4–10` correlated longitudinal scans per patient (`39` patients, `200` scans):
1. **Patient-averaged primary summary:** For every patient $p \in \{1,\dots,N_p\}$ and metric $m$, first average all finite scan values across patient $p$'s visits to obtain $\bar{m}_p$; then average $\bar{m}_p$ equally across all patients with finite $\bar{m}_p$ (`n_patients_contributing` reported explicitly).
2. **Scan-level secondary summary:** Unweighted mean, standard deviation, median, and IQR across all finite scan values (`n_scans_contributing` reported explicitly).
3. **Patient-clustered bootstrap confidence intervals:** Using a deterministic seeded RNG (`seed = 2024`, default `n_bootstrap = 2000`, `confidence_level = 0.95`), each replicate resamples $N_p$ **patients with replacement** (preserving each patient's full cluster of longitudinal visits intact) and recomputes both the patient-averaged statistic and the cluster-pooled scan-level statistic. Percentile intervals (`[2.5%, 97.5%]`) are reported with `n_valid_replicates`.

---

## 4. Five-Class Softmax Dice + Cross-Entropy Baseline Loss Specification (`losses_v2.py`)

Aligned with the approved Milestone 2A pilot decision (start first engineering baseline with 5-class softmax; retain region-based targets for a later controlled experiment):

### Strict Tensor-Type Separation
- **`logits`**: raw, unnormalized floating-point tensor of shape `(B, 5, D, H, W)` (validated finite).
- **`probabilities`**: explicit `torch.softmax(logits.float(), dim=1)` in `[0, 1]` summing to `1` along `dim=1`, used for soft Dice.
- **`targets` (integer labels)**: integer tensor of shape `(B, 1, D, H, W)` or `(B, D, H, W)` with values strictly in `{0, 1, 2, 3, 4}` (`float` and `bool` targets are rejected explicitly).

### Formulation & Configurable Defaults (`DiceCELossConfigV2`)
$$\mathcal{L} = w_{\text{dice}} \mathcal{L}_{\text{Dice}}(\text{softmax}(z), y) + w_{\text{ce}} \mathcal{L}_{\text{CE}}(z, y)$$

| Setting | Default | Behavior & Rationale |
|---|---|---|
| `num_classes` | `5` | Canonical BraTS-GLI 2024 classes `0=BG, 1=NETC, 2=SNFH, 3=ET, 4=RC` |
| `dice_weight` / `ce_weight` | `1.0` / `1.0` | Equal-weight hybrid Dice + CE baseline (configurable) |
| `include_background_in_dice` | `False` | Excludes class `0` (`BG`) from soft Dice so >90% background does not dilute foreground gradients; `CE` supervises all 5 classes `0..4` including background. Configurable to `True` for ablations. |
| `smooth_nr` / `smooth_dr` | `1e-5` / `1e-5` | Laplace smoothing prevents `0/0` NaNs when a foreground class is absent in a patch or batch (`0` target + `0` prediction yields Dice `= 1.0`, loss `= 0.0`). |
| `dice_mode` | `"per_sample"` | Computes soft Dice per `(sample, class)` then averages across batch and classes (identical behavior for `B=1` and `B>1`). Also supports `"batch"` (nnU-Net-style batch-aggregated Dice across `B, D, H, W`). |
| `class_reduction` | `"mean"` | Equal average over included Dice classes (`NETC, SNFH, ET, RC` when `include_background_in_dice=False`), with optional `dice_class_weights` and `ce_class_weights`. |
| **Padding treatment** | Default: supervised as `0 (BG)` in CE; optional `valid_mask` excludes padded voxels from both Dice and CE | Under `preprocessing_v2`, symmetric padding sets `image=0.0, label=0`. By default padded voxels act as background in CE and are excluded from foreground-only Dice. Passing an explicit boolean `valid_mask` `(B, 1, D, H, W)` or `(B, D, H, W)` excludes padded voxels from both Dice and CE cleanly. |
| **Numerical stability** | `float32` accumulation | Softmax Dice and `F.cross_entropy` (direct on raw logits via log-sum-exp) always compute in `float32` for AMP safety. |
