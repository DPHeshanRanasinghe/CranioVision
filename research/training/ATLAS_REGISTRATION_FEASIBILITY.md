# Feature 2 Feasibility Report — Patient-Space & Standard-Brain Atlas Registration (`MNI152NLin6Asym` + Harvard–Oxford)

> **Branch / Release:** CranioVision v2.2 research workstation  
> **Evaluation Partition:** Fold 0 inner validation (`val_cases`, 41 scans / 8 patient groups) **ONLY** — Fold 0 outer test (41 scans / 8 patient groups) strictly locked and never accessed.  
> **Code & Tests:** `src/cranovision/atlas/registration_v2.py`, `src/cranovision/analysis/atlas_registration_feasibility_v2.py`, `tests/test_atlas_registration_v2.py`  
> **Artifacts (git-ignored):** `outputs/atlas_registration_feasibility/feasibility_summary.json`, `outputs/atlas_registration_feasibility/overlays/*_alignment_overlay.png`, `outputs/atlas_registration_feasibility/cache/`

---

## 1. Executive Summary & Feature 2 UI Verdict

### Subsequent QC robustness correction

The code review added QC gate version 2. Non-finite alignment or Jacobian metrics now fail QC explicitly. A supplied deformation-field path that is missing or empty also fails QC. Failed metrics are serialized as JSON null with explicit failure reasons. Cached registrations from the earlier gate are regenerated on their next request to apply the updated checks. Regression cases cover NaN and infinite NCC, missing and empty deformation fields, and non-finite Jacobians.

The six-case results below remain the original feasibility measurements. Whole-brain overlap, image similarity, and deformation plausibility provide evidence about registration quality. Local atlas-region boundary accuracy still requires independent anatomical landmarks or regional annotations, particularly around postoperative tissue and cavities.

### Verdict: **`CONDITIONAL GO`** (Experimental Standard-Brain View & Exploratory Multi-Compartment Atlas Context)

**Recommended Method:** **ANTs Lesion/Cavity-Masked SyN (`syn_masked`)** registering native patient `t1n` to **matched `MNI152NLin6Asym` 1 mm (`LAS` canonicalized)** with dilated foreground (`{1, 2, 3, 4}`, 5-voxel radius) cost-function masking, storing both forward and inverse transforms, and enforcing an automatic independent per-case QC gate (`evaluate_registration_qc_v2`).

**Core Empirical Finding:** Even though **all 41 Fold 0 inner-validation BraTS scans** share the exact same `(182, 218, 182)` shape, `1.0 mm³` voxel spacing, `LAS` orientation, and `[[-1,0,0,90],[0,1,0,-126],[0,0,1,-72],[0,0,0,1]]` affine as FSL Harvard–Oxford (`MNI152NLin6Asym`), **direct grid / identity lookup fails on 41/41 (100%) scans** (mean whole-brain Dice `0.8390`, range `0.7419–0.8960`; mean healthy-tissue NCC `0.2529`; mean brain centroid shift `9.88 mm`, up to `16.0 mm`). Rigid (`0/6` QC pass) and 12-DOF Affine (`0/6` QC pass due to residual sulcal/ventricular NCC `0.378–0.536`) are also insufficient for anatomical parcellation.

In contrast, **Lesion/Cavity-Masked SyN (`syn_masked`)** passed **6/6 (100%)** diverse representative post-operative scans (spanning a `43.4 mL` resection cavity, a `256.0 mL` mass-effect tumor/edema burden, midline-crossing edema, and `13.5–14.4 mm` baseline spatial shifts):
- **Healthy-brain mask Dice:** mean **`0.9703`** (min `0.9592`, max `0.9797` — all `>= 0.90`)
- **Healthy-tissue T1 NCC / MI:** mean NCC **`0.7624`** (vs. `0.2098` Identity, `+0.5526`), mean MI **`0.5191`** (vs. `0.0614` Identity, `8.5×`)
- **Brain centroid shift:** mean **`0.26 mm`** (max `0.43 mm`, vs. `11.69 mm` Identity)
- **Left/Right orientation:** **`0/6` flips**, **`>= 99.70%`** verified agreement against Harvard–Oxford lateralized subcortical labels in both template and inverse-warped native space
- **Diffeomorphic plausibility:** **`0.0000%`** non-positive Jacobian voxels (`det(J) <= 0`) in healthy brain across all 6 cases; minimum `det(J)` across all 6 cases = **`0.1739`** (`> 0.05`)
- **Discrete 5-label integrity:** **`6/6`** exact subset preservation (`{0,1,2,3,4}`, zero fabricated labels)
- **Wall-clock CPU runtime (4 threads):** mean **`73.7 s`** (range `70.9–77.4 s`), cached deterministically by SHA-256 content digest

**Mandatory UI Integration Conditions for `CONDITIONAL GO`:**
1. **Opt-in & Async/Cached Only:** Because first-time CPU registration takes `~71–77 s`, never block inference or PDF export; run on-demand with caching and clear progress state.
2. **Automatic Per-Case QC Suppression:** Display Standard-Brain View and Exploratory Atlas Context **only when `qc_passed == True`**. Any failed case must automatically withhold atlas labels and show the exact `failure_reasons`.
3. **Authoritative Native Measurements:** Always report compartment volumes (`mL`) and evaluation metrics strictly from **native patient space** (nonlinear MNI scaling expanded foreground volumes by `+29.2%` to `+53.5%` on large-lesion cases!).
4. **Exploratory Framing & Disclosures:** Disclose the **25% maximum-probability threshold** (`Harvard-Oxford maxprob-thr25-1mm`), `MNI152NLin6Asym` template edition, FSL non-commercial academic license, and explicit **exploratory anatomical context only** warning — never claim validated functional localization, eloquent-cortex margins, or surgical risk.

---

## 2. F2-1 — Coordinate Space, Template/Atlas Edition, License & Orientation Audit

### 2.1 BraTS 2024 Fold 0 Inner-Validation Cohort Headers (41 Scans)
Auditing all 41 Fold 0 `val_cases` in `data/raw/BraTS2024_small_dataset` (read-only):
- **File format:** uncompressed `.nii` (`t1n`, `t1c`, `t2w`, `t2f`, `seg`)
- **Shape & spacing:** `100%` identical `(182, 218, 182)` at `(1.0, 1.0, 1.0) mm³`
- **Orientation & header codes:** `100%` `LAS` (`sform_code in {1, 2}`, `qform_code in {0, 1}`)
- **Affine (identical across all 41 scans):**
  ```
  [[-1.0,  0.0,  0.0,   90.0],
   [ 0.0,  1.0,  0.0, -126.0],
   [ 0.0,  0.0,  1.0,  -72.0],
   [ 0.0,  0.0,  0.0,    1.0]]
  ```
- **Empirical Identity Alignment Test (All 41 Fold 0 Inner-Val Scans):**
  - Against matched `MNI152NLin6Asym`: whole-brain Dice mean **`0.8390`** (`min 0.7419`, `max 0.8960`, **`0/41 >= 0.90`**); healthy-tissue T1 NCC mean **`0.2529`** (`0.1123–0.4123`); brain centroid shift mean **`9.88 mm`** (`1.5–16.0 mm`).
  - Against legacy `MNI152NLin2009cAsym`: whole-brain Dice mean **`0.8315`**, healthy-tissue T1 NCC mean **`0.2116`**.
  - **Conclusion:** Matching dimensions, voxel spacing, and affine matrices **does not** establish anatomical alignment. Direct grid lookup into Harvard–Oxford is scientifically invalid.

### 2.2 Template & Atlas Edition Provenance and Licensing

| Asset | Edition & Source | Native Grid / Orientation | License | SHA-256 (prefix) |
| :--- | :--- | :--- | :--- | :--- |
| **Target T1 Template (raw)** | TemplateFlow `tpl-MNI152NLin6Asym_res-01_desc-brain_T1w.nii.gz` | `(182, 218, 182)`, `1 mm`, **`RAS`**, `x∈[-91, 90]` | **CC0 1.0 Universal** (TemplateFlow) | `72f8edc99d7e696d` |
| **Target Brain Mask (raw)** | TemplateFlow `tpl-MNI152NLin6Asym_res-01_desc-brain_mask.nii.gz` | `(182, 218, 182)`, `1 mm`, **`RAS`**, `x∈[-91, 90]` | **CC0 1.0 Universal** (TemplateFlow) | `6d540075dac093fa` |
| **Canonical Target T1 (`LAS`)** | `tpl-MNI152NLin6Asym_res-01_desc-brain_T1w_LAS.nii.gz` | `(182, 218, 182)`, `1 mm`, **`LAS`** (exact axis-0 flip, `diff = 0.0`) | Derived from CC0 TemplateFlow | `5b3f97b9d6d7a304` |
| **Canonical Brain Mask (`LAS`)** | `tpl-MNI152NLin6Asym_res-01_desc-brain_mask_LAS.nii.gz` | `(182, 218, 182)`, `1 mm`, **`LAS`** (exact axis-0 flip, `diff = 0.0`) | Derived from CC0 TemplateFlow | `d8806e7b5858fd45` |
| **Cortical Atlas** | FSL `HarvardOxford-cort-maxprob-thr25-1mm.nii.gz` (48 regions, **25% threshold**) | `(182, 218, 182)`, `1 mm`, **`LAS`** (`MNI152NLin6Asym`) | **FSL Non-Commercial Academic License** (Oxford FMRIB) | `109ab2c5b4958185` |
| **Subcortical Atlas** | FSL `HarvardOxford-sub-maxprob-thr25-1mm.nii.gz` (21 regions, **25% threshold**) | `(182, 218, 182)`, `1 mm`, **`LAS`** (`MNI152NLin6Asym`) | **FSL Non-Commercial Academic License** (Oxford FMRIB) | `b5b26dfbe1479760` |

**Resolution of Legacy Edition Mismatch & Array-Order Trap:**
1. **Edition mismatch eliminated:** Legacy `registration.py` registered patient scans to `MNI152NLin2009cAsym` (`(193, 229, 193)`, `RAS`) while nearest-neighbor resampling FSL Harvard–Oxford (`MNI152NLin6Asym`) across incompatible MNI templates (cross-edition world-aligned T1 NCC is only **`0.7683`**, mask Dice `0.9677`). Switching the target template to **`MNI152NLin6Asym` 1 mm** removes the edition mismatch completely and eliminates label resampling blur.
2. **RAS vs. LAS array-order trap eliminated:** TemplateFlow distributes `MNI152NLin6Asym` in `RAS` array order (`affine[0,0]=+1, origin_x=-91`), whereas FSL Harvard–Oxford uses `LAS` (`affine[0,0]=-1, origin_x=+90`). Both cover identical physical RAS bounds (`x∈[-91,90], y∈[-126,91], z∈[-72,109]`), so naive array indexing between raw TemplateFlow and Harvard–Oxford would silently produce a **100% Left/Right flip**! Canonicalizing the TemplateFlow template onto the exact Harvard–Oxford `LAS` grid verified `sum(|resampled - raw[::-1,:,:]|) == 0.0`.

### 2.3 NIfTI `RAS+` vs. ANTs/ITK `LPS+` Empirical L/R Verification
Verified directly via `verify_harvard_oxford_lr_orientation()` on `HarvardOxford-sub-maxprob-thr25-1mm.nii.gz`:
- **NIfTI `RAS+` convention:** `-x = Left`, `+x = Right`
- **ANTs/ITK `LPS+` convention:** `+x = Left`, `-x = Right` (exact negation on `x` and `y`: `lps_to_ras = (-x, -y, +z)`)
- **Empirical measurements:**
  - **Left subcortical labels (`1..7, 9..11`, `n = 803,220`):** RAS `x` mean = **`-28.937 mm`** (`98.57% < 0`, `99.88% <= 0` including `x=0` midline), ANTs LPS `x` mean = **`+28.937 mm`**.
  - **Right subcortical labels (`12..21`, `n = 799,502`):** RAS `x` mean = **`+30.010 mm`** (`100.00% > 0`), ANTs LPS `x` mean = **`-30.010 mm`**.
  - **Max RAS↔LPS algebraic conversion error:** **`0.000000 mm`** (`lr_verified = True`, **0 inversions**).

### 2.4 Legacy `outputs/atlas_cache` Read-Only Audit
Auditing the legacy `outputs/atlas_cache` directory (`11` cached case directories):
- **11/11** target the mismatched `MNI152NLin2009cAsym` edition (`193×229×193`).
- **0/11** store inverse transforms (`inv_warp.nii.gz`) needed to project atlas labels back into native space.
- **0/11** store independent QC metrics or Jacobian checks.
- Most entries ran **without** lesion cost-function masking and warped only binary masks rather than discrete 5-class `{0..4}` masks.
- **Policy:** Legacy cache entries are **strictly not reused**.

---

## 3. F2-2 — Registration Method Comparison Across Representative Post-Op Scans

### 3.1 Representative Fold 0 Inner-Validation Cohort (6 Distinct Patients, 0 Outer-Test)
1. **`BraTS-GLI-02244-104`**: Massive right-hemisphere resection cavity (`RC 43.43 mL`, `SNFH 26.67 mL`, `ET 0.21 mL`)
2. **`BraTS-GLI-02194-103`**: Massive left-hemisphere tumor/edema burden + mass effect + cavity (`WT 256.00 mL`, `ET 32.87 mL`, `NETC 1.07 mL`, `RC 9.62 mL`)
3. **`BraTS-GLI-02092-103`**: Left-hemisphere cavity + near-midline/bifrontal edema (`RC 11.94 mL`, `SNFH 55.36 mL`)
4. **`BraTS-GLI-02247-104`**: Right-hemisphere lateral cavity + severe baseline shift (`RC 13.16 mL`, `SNFH 20.09 mL`, Identity `cShift 13.52 mm`, `NCC 0.1123`)
5. **`BraTS-GLI-02608-105`**: Left-hemisphere combined enhancing + cavity + severe baseline shift (`ET 11.49 mL`, `RC 13.99 mL`, `SNFH 32.44 mL`, Identity `cShift 14.37 mm`)
6. **`BraTS-GLI-02609-101`**: Left-hemisphere non-cavity enhancing/NETC/edema lesion + severe baseline shift (`ET 9.48 mL`, `NETC 0.43 mL`, `SNFH 18.20 mL`, `RC 0.0 mL`, Identity `cShift 13.57 mm`)

### 3.2 Aggregate Method Comparison Table (Independent Healthy-Tissue Alignment Metrics)

| Method | QC Pass | Whole-Brain Dice (mean / min) | Healthy-Brain Dice (mean / min) | Healthy T1 NCC (mean / min) | Healthy MI (mean) | Centroid Shift (mean / max) | Min L/R Agree (Flips) | Healthy `min(det J)` / `% J<=0` | 5-Label Preserved | CPU Runtime (4 threads, mean / max) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Baseline 0: Identity** | **0 / 6** | 0.8345 / 0.8108 | 0.8251 / 0.8020 | 0.2098 / 0.1123 | 0.0614 | 11.69 / 14.37 mm | 99.28% (0) | n/a | 6 / 6 | 0.7 / 0.8 s |
| **Method 1: ANTs Rigid** | **0 / 6** | 0.8754 / 0.8411 | 0.8684 / 0.8353 | 0.3359 / 0.2871 | 0.1132 | 2.19 / 4.87 mm | 99.88% (0) | n/a | 6 / 6 | 15.7 / 16.8 s |
| **Method 2: ANTs Affine (masked)** | **0 / 6** | 0.9411 / 0.8905 | 0.9378 / 0.8885 | 0.4572 / 0.3782 | 0.1710 | 1.33 / 2.70 mm | 99.88% (0) | n/a | 6 / 6 | 16.2 / 18.2 s |
| **Method 3: ANTs SyN (lesion/cavity-masked)** | **6 / 6** | **0.9722 / 0.9626** | **0.9703 / 0.9592** | **0.7624 / 0.6544** | **0.5191** | **0.26 / 0.43 mm** | **99.70% (0)** | **0.1739 / 0.0000%** | **6 / 6** | **73.7 / 77.4 s** |

### 3.3 Per-Case Quantitative Results for `syn_masked` (6/6 QC PASS)

| Case ID | Clinical Profile | Whole Dice | Healthy Dice | Healthy NCC | Healthy MI / NMI | Centroid Shift | L/R Agree (Inv-HO) | Healthy `det(J)` `[min, p01, p50, p99]` (`%<=0`) | Discrete Labels (`Native -> Warped`) | Native FG -> Warped FG (Template Scaling) | Runtime (s) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `BraTS-GLI-02244-104` | Massive R cavity (`RC 43.4 mL`) | 0.9626 | 0.9609 | 0.7916 | 0.5367 / 1.0879 | 0.11 mm | 99.88% (99.94%) | `[0.295, 0.493, 0.990, 1.857]` (`0.000%`) | `[0,2,3,4] -> [0,2,3,4]` | `70.30 -> 107.91 mL` (`+53.5%`) | 70.9 |
| `BraTS-GLI-02194-103` | Massive L tumor/edema (`WT 256.0 mL`) | 0.9652 | 0.9592 | 0.6544 | 0.3475 / 1.0566 | 0.43 mm | 99.70% (99.70%) | `[0.187, 0.455, 0.978, 1.916]` (`0.000%`) | `[0,1,2,3,4] -> [0,1,2,3,4]` | `265.62 -> 343.12 mL` (`+29.2%`) | 77.4 |
| `BraTS-GLI-02092-103` | L cavity + midline edema (`RC 11.9 mL`) | 0.9723 | 0.9708 | 0.6985 | 0.4238 / 1.0748 | 0.13 mm | 99.88% (99.93%) | `[0.266, 0.455, 0.974, 2.182]` (`0.000%`) | `[0,2,4] -> [0,2,4]` | `67.30 -> 100.32 mL` (`+49.1%`) | 74.7 |
| `BraTS-GLI-02247-104` | R lateral cavity (`RC 13.2 mL`) | 0.9736 | 0.9729 | 0.7819 | 0.5585 / 1.0897 | 0.28 mm | 99.88% (99.92%) | `[0.317, 0.509, 0.966, 1.896]` (`0.000%`) | `[0,2,4] -> [0,2,4]` | `33.25 -> 46.15 mL` (`+38.8%`) | 73.4 |
| `BraTS-GLI-02608-105` | L ET + cavity (`ET 11.5, RC 14.0 mL`) | 0.9807 | 0.9797 | 0.8132 | 0.5914 / 1.0883 | 0.27 mm | 99.86% (99.86%) | `[0.188, 0.347, 0.937, 2.612]` (`0.000%`) | `[0,2,3,4] -> [0,2,3,4]` | `57.92 -> 83.57 mL` (`+44.3%`) | 74.0 |
| `BraTS-GLI-02609-101` | L non-cavity ET/NETC (`RC 0.0 mL`) | 0.9788 | 0.9785 | 0.8347 | 0.6566 / 1.0959 | 0.35 mm | 99.87% (99.87%) | `[0.174, 0.343, 0.923, 2.822]` (`0.000%`) | `[0,1,2,3] -> [0,1,2,3]` | `28.12 -> 27.49 mL` (`-2.2%`) | 72.0 |

### 3.4 Masked vs. Unmasked SyN Ablation (Hardest Cavity & Mass-Effect Scans)

| Case ID | Mode | Lesion `min(det J)` | Lesion `max(det J)` | Lesion `% det(J)<=0` | Interpretation |
| :--- | :--- | :---: | :---: | :---: | :--- |
| `BraTS-GLI-02244-104` (`43.4 mL` cavity) | **`syn_masked`** | 0.4160 | **2.0041** | 0.0000% | Smoothly regularized cavity deformation (`max J` reduced by 20%) |
| `BraTS-GLI-02244-104` (`43.4 mL` cavity) | `syn_unmasked` | 0.4990 | 2.4921 | 0.0000% | Stronger unmasked local expansion (`max J = 2.49`) attempting to fill cavity |
| `BraTS-GLI-02194-103` (`256.0 mL` mass effect) | **`syn_masked`** | **0.6261** | **2.0942** | 0.0000% | Prevents unphysical local collapse inside the mass-effect lesion |
| `BraTS-GLI-02194-103` (`256.0 mL` mass effect) | `syn_unmasked` | 0.3405 | 2.1557 | 0.0000% | Nearly 2× harsher local lesion compression (`min J = 0.34` vs `0.63`) |

### 3.5 Tri-Planar Visual Overlay Verification
Crisp Axial/Coronal/Sagittal overlays comparing **Identity vs. Affine vs. Masked SyN** (cyan `MNI152NLin6Asym` brain outline, green Left vs. orange Right Harvard–Oxford lateral ventricles, magenta warped lesion/cavity) were generated and visually inspected for all 6 cases:
- `outputs/atlas_registration_feasibility/overlays/BraTS-GLI-02244-104_alignment_overlay.png`
- `outputs/atlas_registration_feasibility/overlays/BraTS-GLI-02194-103_alignment_overlay.png`
- `outputs/atlas_registration_feasibility/overlays/BraTS-GLI-02092-103_alignment_overlay.png`
- `outputs/atlas_registration_feasibility/overlays/BraTS-GLI-02247-104_alignment_overlay.png`
- `outputs/atlas_registration_feasibility/overlays/BraTS-GLI-02608-105_alignment_overlay.png`
- `outputs/atlas_registration_feasibility/overlays/BraTS-GLI-02609-101_alignment_overlay.png`

Visual inspection confirms: (a) Identity exhibits severe superior/anterior/posterior skull-outline and ventricular misalignment across all 6 cases, (b) Affine improves global brain envelopes but leaves visible cerebellar, temporal-pole, and ventricular-horn offsets, and (c) Masked SyN snaps both cortical boundaries and bilateral lateral ventricles tightly to `MNI152NLin6Asym` with `0` L/R inversions, while honestly exposing compressed ipsilateral ventricles on extreme mass-effect cases (`02194-103`).

---

## 4. F2-3 — Interpolation Policy, Inverse Transform Integrity & Exploratory Multi-Compartment Context

### 4.1 Audited Interpolation & Transform Policy
- **MRI (`t1n`, `t1c`, `t2w`, `t2f`):** `linear`
- **Discrete 5-class segmentation masks (`{0,1,2,3,4}`):** `genericLabel` + strict post-warp assertion `unique_out <= unique_in` (zero fabricated labels)
- **Max-probability Harvard–Oxford atlas:** `nearestNeighbor` (projected inversely into patient native space)
- **Scalar heatmaps (e.g., Grad-CAM):** `linear` + finite non-negative clipping
- **Forward vs. Inverse ANTs transform flags (empirically verified):**
  - Forward (`patient -> MNI152NLin6Asym`): `[fwd_warp.nii.gz, fwd_affine.mat]` with `whichtoinvert = [False, False]`
  - Inverse (`MNI152NLin6Asym / Harvard-Oxford -> patient native`): `[fwd_affine.mat, inv_warp.nii.gz]` with `whichtoinvert = [True, False]` (verified `mean abs diff = 0.0006` vs. ANTs `warpedfixout`, whereas omitting `whichtoinvert` produces `mean diff = 1137.57`!)

### 4.2 Authoritative Native Volumes & Exploratory Multi-Compartment Breakdown (`syn_masked`)
Because MNI152 template brain volume (`~1,827 mL`) is substantially larger than individual patient brains (`~1,114–1,533 mL`), template-space warped foreground volumes differed from native volumes by **`-2.2%` to `+53.5%`**. Therefore, `compute_exploratory_atlas_context_v2` computes all compartment volumes (`mL`) exclusively in **native patient space** and projects Harvard–Oxford labels inversely into native space (`nearestNeighbor`) so native volumes remain 100% authoritative (with `RC` strictly excluded from `TC = NETC + ET` and `WT = NETC + SNFH + ET`):

| Case ID | Compartment | Native Vol (mL) | Lateralization (L% / R%) | Top Exploratory Cortical Region (HO thr25) | Top Exploratory Subcortical Region (HO thr25) | Unlabeled (`<25%` prob / CSF) |
| :--- | :--- | :---: | :---: | :--- | :--- | :---: |
| `02244-104` | `ET` / `SNFH` / `RC` | `0.21` / `26.67` / `43.43` | Right (`96.8–100% R`) | Superior / Middle Frontal Gyrus | Right Cerebral Cortex / White Matter | `0.0–2.1%` |
| `02194-103` | `ET` / `NETC` / `SNFH` / `RC` | `32.87` / `1.07` / `222.06` / `9.62` | Left (`97.2–100% L`) | Temporal Pole / Middle Temporal Gyrus / Frontal Pole | Left Cerebral Cortex / White Matter | `0.0–0.8%` |
| `02092-103` | `SNFH` / `RC` | `55.36` / `11.94` | `SNFH`: Bilateral (`65.8% L / 34.1% R`); `RC`: Left (`96.9% L`) | Frontal Pole (`RC 60.3%`) | Left Cerebral White Matter / Cortex | `0.1–0.4%` |
| `02247-104` | `SNFH` / `RC` | `20.09` / `13.16` | Right (`100.0% R`) | Precentral (`SNFH`) / Postcentral (`RC 31.9%`) Gyrus | Right Cerebral White Matter / Cortex | `0.0–0.02%` |
| `02608-105` | `ET` / `SNFH` / `RC` | `11.49` / `32.44` / `13.99` | Left (`95.9–100% L`) | Lateral Occipital Cortex sup. (`ET 33.7%`, `RC 30.5%`) / Precuneus | Left Cerebral Cortex / White Matter | `0.0–0.02%` |
| `02609-101` | `ET` / `NETC` / `SNFH` | `9.48` / `0.43` / `18.20` | Left (`97.2–100% L`) | Parahippocampal Gyrus (`1.9%`) / deep white matter | Left Cerebral White Matter (`36.3–51.1%`) | `6.6–12.6%` |

---

## 5. F2-4 — Explicit Failure Gate, Acceptance Checklist & Limitations

### 5.1 Per-Case QC Failure Thresholds (`QC_THRESHOLDS_V2`)
Any case failing **any** single check triggers `qc_passed = False`, `suppress_atlas_interpretation = True`, and returns `atlas_available = False, compartments = {}` (verified on `6/6` Identity runs and in unit tests):
- `healthy_brain_dice >= 0.90`
- `healthy_ncc >= 0.55`
- `brain_centroid_shift_mm <= 3.0 mm`
- `lr_hemisphere_agreement_pct >= 99.0%` AND `lesion_lr_flip == False`
- `pct_nonpositive_healthy < 0.5%` AND `min_det_j_healthy >= 0.05` (for nonlinear warps)
- `discrete_labels_preserved == True` (`unique_out <= unique_in` within `{0,1,2,3,4}`)

### 5.2 Predeclared F2-1..F2-4 Acceptance Gate Evaluation

| Criterion | Requirement | Observed Result (`syn_masked`) | Status |
| :--- | :--- | :--- | :---: |
| **F2-1** | Coordinate space, template/atlas edition, license, RAS/LPS orientation verified vs. HO subcortical | `MNI152NLin6Asym` LAS parity (`diff=0.0`), HO L/R verified (`0.000 mm` err, `0` flips), legacy cache audited & excluded | **PASS** |
| **F2-2** | `>= 5` diverse post-op inner-val scans; independent metrics (Dice, NCC, MI, L/R `>=99%`, `J<=0 <0.5%`) | `6/6` scans: healthy Dice `0.9592–0.9797`, NCC `0.6544–0.8347`, MI `0.3475–0.6566`, L/R `>=99.70%`, `J<=0 = 0.0000%` | **PASS** |
| **F2-3** | Type-safe interpolation, 0 invented labels, native volumes unchanged, forward/inverse provenance | `6/6` discrete labels preserved, inverse HO verified, native `mL` authoritative, SHA-256 metadata stored | **PASS** |
| **F2-4** | `>= 80%` pass rate, practical runtime with caching, QC suppression, 25% threshold & exploratory framing | `6/6 (100%)` pass, `73.7 s` mean CPU (cached), `6/6` failed baselines suppressed, 25% & non-clinical disclosures embedded | **PASS** |

### 5.3 Key Limitations & Non-Clinical Scope
1. **Mass-Effect & Post-Surgical Distortion:** Healthy-adult templates (`MNI152NLin6Asym`) do not model displaced gyri, effaced ventricles (`02194-103`), or postoperative cavities (`02244-104`). Cost-function masking protects surrounding healthy anatomy from unphysical warping, but local overlap inside large lesions/cavities remains approximate anatomical context only.
2. **25% Max-Probability Threshold:** Voxels where no single Harvard–Oxford structure exceeds 25% population probability are labeled `0` (`unlabeled_atlas_pct` reached `6.6–12.6%` in deep periventricular white matter on `02609-101`).
3. **Runtime & Licensing:** First-run CPU SyN requires `~71–77 s` per scan (must run asynchronously with SHA-256 disk caching). FSL Harvard–Oxford carries an **academic / non-commercial license**; commercial deployment requires separate licensing or substitution with a CC0/permissively licensed atlas.
4. **No Eloquent-Cortex Risk Claims:** Legacy `eloquent.py` surgical-risk / distance-to-eloquent-cortex language is **explicitly excluded** from Feature 2; anatomical atlas overlap is strictly exploratory research context.

### 5.4 Reusable Public API (`src/cranovision/atlas/registration_v2.py`)
- `resolve_template_and_atlas_paths_v2(template_dir=..., extra_ho_search_dirs=None, allow_download=True) -> Dict[str, Path]`
- `verify_harvard_oxford_lr_orientation(ho_sub_path) -> Dict[str, Any]`
- `register_patient_to_mni_v2(case_id, t1_path, lesion_mask_path=None, *, method="syn_masked", dilate_voxels=5, cache_dir=..., template_dir=..., use_cache=True, enforce_outer_test_lock=True, random_seed=42, qc_thresholds=None) -> Dict[str, Any]`
- `apply_cached_registration_v2(registration_result, volume_path, *, volume_type, direction="forward", template_dir=..., reference_native_path=None) -> ants.ANTsImage`
- `evaluate_registration_qc_v2(...) -> Dict[str, Any]`
- `compute_exploratory_atlas_context_v2(*, native_mask_path, registration_result, top_n_regions=6) -> Dict[str, Any]`
