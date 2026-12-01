# Milestone 3F vs. Milestone 3E — Fold 0 Results Review

**Scope & Guardrails:** Read-only evaluation reusing existing saved predictions, diagnostics, and M3E review helpers (`src/cranovision/analysis/m3f_results_review_v2.py`). Zero training, zero validation inference reruns, zero threshold tuning or masking, and outer-test patients (`8` patients / `41` scans) remain strictly locked. Predeclared checkpoint selection (`primary_macro_4.dice_all.patient_averaged.mean`) is preserved; `last.pt` checkpoints are reported separately.

**Development Decision:** Keep **M3E (`ce_class_weights = (1, 5, 1, 1, 1)`)** as the current Fold 0 development reference. **Do not increase NETC CE weight further.** Treat these weight-10 findings as **single-seed Fold 0 development evidence**, not proof that weight 5 is universally optimal.

---

## 1. Input Identity & Integrity Verification

| Run | Run ID | Training Commit | `ce_class_weights` | Epochs Completed (`T_max=50`) | Best Ep / Macro-4 All | Last Ep / Macro-4 All | SHA-256 Verified |
| --- | --- | --- | --- | --- | --- | --- | --- |
| **M3E** | `m3e_fold0_instancenorm_cew5_50ep` | `7db17ecb` | `(1, 5, 1, 1, 1)` | 27 (`3,186` steps, early-stopped) | ep 16 / `0.6065` | ep 26 / `0.5680` | 93/93 pre & post |
| **M3F** | `m3f_fold0_instancenorm_cew10_50ep` | `5ca4b700` | `(1, 10, 1, 1, 1)` | 23 (`2,714` steps, early-stopped) | ep 12 / `0.5723` | ep 22 / `0.5478` | 93/93 pre & post |

- Identical `manifest_structure_sha256`, unweighted 4-class soft-Dice (`dice_class_weights = None`), `baseline_full_instancenorm`, `seed = 20260401`, and `23/23` matched sampling-plan hashes (`sampling_hashes_matched_first_23 = true`).
- `initial_comparison.json` and all `164` locally resolved native prediction NIfTIs (`41` scans × `4` checkpoints) verified; `outer_test_locked = true`.
- Training losses for `(1, 5, 1, 1, 1)` and `(1, 10, 1, 1, 1)` optimize different objectives and are not directly comparable in absolute value.

---

## 2. Primary Best-vs-Best Comparison (and Separate Last-vs-Last)

| Metric (Fold 0 Val: 8 patients / 41 scans) | M3E Best (ep 16) | M3F Best (ep 12) | Delta (Best) | M3E Last (ep 26) | M3F Last (ep 22) | Delta (Last) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Macro-4 All-State (Primary Selection)** | **0.6065** | 0.5723 | **-0.0342** | 0.5680 | 0.5478 | -0.0202 |
| **Macro-4 Present-Reference Only** | **0.6847** | 0.6577 | **-0.0270** | 0.6989 | 0.6825 | -0.0164 |
| `NETC` Present-Ref Dice (17 scans) | **0.0887** | 0.0630 | **-0.0258** | 0.0907 | 0.1473 | +0.0566 |
| `ET` Present-Ref Dice | **0.3976** | 0.3845 | -0.0132 | 0.4095 | 0.3986 | -0.0109 |
| `TC` Present-Ref Dice | **0.3975** | 0.3815 | -0.0160 | 0.4067 | 0.3865 | -0.0202 |
| `WT` Present-Ref Dice | **0.7984** | 0.7872 | -0.0112 | 0.8239 | 0.8464 | +0.0225 |
| `RC` Present-Ref Dice | **0.7243** | 0.6695 | **-0.0548** | 0.7413 | 0.6577 | -0.0836 |
| `SNFH` Present-Ref Dice | **0.7835** | 0.7710 | -0.0125 | 0.8113 | 0.8343 | +0.0229 |
| NETC Nonzero Spatial Overlap Scans (of 17) | 7/17 | 9/17 | +2 | 9/17 | 12/17 | +3 |
| NETC Disjoint / Missed-Empty Scans (of 17) | 2 / 8 | 3 / 5 | +1 / -3 | 4 / 4 | 5 / 0 | +1 / -4 |
| NETC Overlap TP Voxels (17 present scans) | 368 | 447 | +79 | 773 | 2,137 | +1,364 |
| **NETC Within-Scan FP Voxels (17 present scans)** | **2,133** | **12,238** | **+10,105** | 7,807 | **22,802** | **+14,995** |
| **NETC Absent-Scan FP Voxels (24 empty scans)** | **546** (3/24) | **10,819** (4/24) | **+10,273** | 256 (6/24) | **6,359** (6/24) | **+6,103** |
| `ET` Empty-Ref FP Voxels (9 empty scans) | 2,828 (5/9) | 929 (6/9) | -1,899 | 11,716 (9/9) | 4,845 (9/9) | -6,871 |
| `RC` Empty-Ref FP Voxels (5 empty scans) | 13,254 (5/5) | 21,714 (5/5) | +8,460 | 11,225 (5/5) | 31,974 (5/5) | +20,749 |
| All-Four-Zero MRI Background FG Voxels | 8,411 | **151,832** | **+143,421** | 9,809 | 5,818 | -3,991 |

- **All 8 validation patients regressed** in M3F `best.pt` vs. M3E `best.pt` on both Macro-4 All and Present-Ref (largest All-State regressions: `BraTS-GLI-02092` `-0.1356`, `BraTS-GLI-02608` `-0.0683`, `BraTS-GLI-02103` `-0.0296`, `BraTS-GLI-02609` `-0.0149`).

---

## 3. Why More Overlapped NETC Scans Coexist With Lower Dice

Distinguishing the two distinct NETC false-positive regimes explains the apparent paradox in `best.pt`:

1. **Overprediction within NETC-present scans (`ref > 0`, 17 scans) directly depresses present-reference Dice:**
   Since $\mathrm{Dice} = \frac{2\,\mathrm{TP}}{2\,\mathrm{TP} + \mathrm{FP} + \mathrm{FN}}$, adding within-scan FP shrinks Dice whenever FP expands faster than TP. Moving from weight 5 to weight 10 inflated total predicted NETC voxels inside the 17 NETC-present scans **5.07×** (`2,501 → 12,685`) while TP grew by only `+79` (`368 → 447`), raising within-scan FP from **`2,133` to `12,238`** (aggregate voxel precision collapsed from **`14.7%` to `3.5%`**). Although two additional scans gained nonzero overlap (`BraTS-GLI-02609-104`: `0 → 26` TP, Dice `+0.0448`; `BraTS-GLI-02194-103`: `0 → 1` TP out of `7,426` pred, Dice `+0.0002`), severe overprediction degraded Dice on already-detected scans (`02608-102` `0.315 → 0.104`, `02608-101` `0.240 → 0.112`, `02103-104` `0.162 → 0.038`, `02609-103` `0.157 → 0.133`), pulling mean present-reference NETC Dice down (`0.0887 → 0.0630`).
2. **False positives on NETC-absent scans (`ref == 0`, 24 scans) are separate from present-reference Dice:**
   These scans do not enter present-reference NETC Dice, but any nonzero prediction flips scan NETC Dice from `1.0` to `0.0` (hurting empty-reference specificity and all-state scores). Absent-scan NETC FP surged **19.8×** (`546 → 10,819` voxels across `3/24 → 4/24` scans), accounting for `46.9%` of all M3F `best.pt` NETC FP voxels while within-scan overprediction accounted for the remaining `53.1%`.
3. **Separate `last.pt` behavior:** By M3F `last.pt` (ep 22), present-ref NETC Dice rose to `0.1473` (`12/17` overlap scans, `2,137` TP), yet within-scan FP grew further to `22,802` voxels (precision `8.6%`), absent-scan NETC FP remained `6,359` (`6/24`), RC empty-ref FP reached `31,974`, and Macro-4 All dropped to `0.5478`.

---

## 4. Deterministically Selected Matched MRI Overlays

Rendered on identical native-space slices (`LAS`), BraTS-GLI 2024 colors, and legends across `Reference`, `M3E best`, `M3F best`, and `M3F last` (saved privately under `outputs/m3f_results_review/figures/`):

1. **`additional_netc_recovery` — `BraTS-GLI-02609-104`:** Missed completely in M3E `best.pt` (`0` pred / `1,119` ref); M3F `best.pt` recovered `26` TP (`43` pred, Dice `0.045`), expanding to `280` TP (`342` pred, Dice `0.383`) in M3F `last.pt`, while empty-ref `RC` FP expanded into the ventricle (`959 → 4,671 → 10,081`).
2. **`largest_netc_empty_ref_fp` — `BraTS-GLI-02199-101`:** Reference has `0` NETC; M3F `best.pt` surged from `29` (M3E `best.pt`) to **`9,238` NETC FP voxels** across posterior periventricular white matter alongside `137,887` all-four-zero background FG voxels (contracting to `901` NETC FP / `114` zero-4 FG in M3F `last.pt`).
3. **`largest_patient_regression` — `BraTS-GLI-02092-105` (Patient `BraTS-GLI-02092`, `-0.1356` Macro-4 All):** Macro-4 All fell `0.952 → 0.424` (`-0.527`) in M3F `best.pt` (`0.434` in M3F `last.pt`) due to `8` empty-ref ET FP voxels flipping both `ET` and `TC` from `1.0` to `0.0` combined with `RC` overprediction (`13,980 → 18,393` voxels, RC Dice `0.862 → 0.756`).

---

## 5. Artifacts & Verification

- **Clean source notebook (tracked):** `research/training/milestone3f_results_review.ipynb` (12 cells, 0 outputs, 0 execution counts).
- **Private executed notebook, cached JSON & 6 visually inspected figures (git-ignored):** `outputs/m3f_results_review/`.
- **Focused checks:** `pytest tests/test_m3f_results_review_v2.py tests/test_m3e_results_review_v2.py -v` (**8/8 passed**); fresh `ml_env_fixed` kernel execution succeeded with 93/93 pre- and post-analysis SHA-256 verification for both M3E and M3F.
