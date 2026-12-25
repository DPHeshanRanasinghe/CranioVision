# Patient-Space 3D Grad-CAM Feasibility & Coordinate Alignment Audit (Feature 3)

> **Scope & Data Partition:** Fold 0 inner validation (`val_cases`) ONLY using already-saved native-space float32 Grad-CAM NIfTI volumes (`outputs/gradcam_m3e_feasibility/heatmaps/` and `outputs/gradcam_nnunet_feasibility/heatmaps/`) and read-only raw T1c MRI volumes (`data/raw/BraTS2024_small_dataset/`).  
> **Outer Test Lock:** Fold 0 outer test (41 scans / 8 base-ID groups) was NOT accessed.  
> **Model Scope:** Verified models ONLY (`attention_unet` M3E at `model.1.merge`; `nnunet` v2 at `decoder.stages.4`). `swin_unetr` remains strictly blocked per its prior `NO-GO` verdict. Standard-template (MNI) 3D Grad-CAM is out of scope for this milestone (strictly patient native physical RAS space).

---

## 1. Executive Summary & Explicit Feature 3 UI Verdict

### **Feature 3 UI Verdict: `CONDITIONAL GO`** (Option A — Nested Translucent Scalar Isosurfaces)

Across **20 saved Fold 0 inner-validation native Grad-CAM heatmaps** (10 Attention U-Net M3E + 10 nnU-Net v2: **16 present-class maps** spanning `NETC`, `SNFH`, `ET`, and `RC`, plus **4 predicted-absent maps** on `BraTS-GLI-02092-103` `ET`/`NETC`), **Option A (multi-level translucent scalar isosurfaces via Marching Cubes directly on the saved float32 heatmap volume)** passes every predeclared acceptance criterion (`F3-1` through `F3-4`) with wide headroom:

| Predeclared Criterion | Acceptance Target | Measured Result (Option A) | Status |
| :--- | :--- | :--- | :--- |
| **F3-1 (True Saved Scalar Heatmap Reuse)** | Render directly from saved native float32 `gradcam_cls{c}.nii.gz` for `attention_unet` & `nnunet` only; never color segmentation meshes; block `swin_unetr`. | 100% Marching Cubes directly on saved `[0, 1]` float32 scalar NIfTI; `swin_unetr` hard-rejected (`ValueError` citing `NO-GO`); segmentation meshes untouched. | **PASS** |
| **F3-2 (Rendering Method & Performance Budget)** | CPU extraction `<= 5.0 s`, uncompressed JSON payload `<= 3.5 MB`, smooth WebGL interaction, clear visual readability inside translucent brain shell. | **Median `0.392 s` / Max `1.952 s`** (`16/16 <= 5.0 s`); **Median `536.2 KB` / Max `835.9 KB` (`0.816 MB`)** (`16/16 <= 3.5 MB`); `<= 36,000` triangles total across 3 nested shells. | **PASS** |
| **F3-3 (Physical Coordinate Alignment Proof)** | 3D RAS peak / centroid matches 2D `np.rot90` native slices within `<= 1.0 mm` (`0.0 mm` exact peak parity); `0` outside-brain vertices (1-voxel MC tolerance). | **`0.000 mm`** max 2D-vs-3D peak error across all 16 present maps & all 3 orthogonal axes (`axial`, `coronal`, `sagittal`); **`0`** outside-brain vertices and **`0`** outside-brain-AABB vertices across all extracted meshes. | **PASS** |
| **F3-4 (Isolation, Controls & Suppression)** | Strict model/class/layer provenance; `target_absent` / `uninformative` / `empty_above_threshold` return `surfaces=[]` + reason; threshold/opacity/visibility/reset support. | **`4/4`** absent-target maps cleanly suppressed (`surfaces=[]`); all-zero and below-threshold maps cleanly return `uninformative` / `empty_above_threshold`; non-finite & out-of-range inputs rejected; threshold sweep `0.15..0.9999` verified. | **PASS** |

**Conditions for UI Integration (`CONDITIONAL GO`):**
1. **Verified Models Only:** Expose 3D Grad-CAM strictly for `attention_unet` (`model.1.merge`) and `nnunet` (`decoder.stages.4`). Keep `swin_unetr` visibly withheld with its `NO-GO` explanation and never cross-share heatmaps across models.
2. **True Scalar Geometry Only:** Wire backend/frontend exclusively to `extract_gradcam_3d_isosurfaces_v2(...)` (never legacy `extract_native_heatmap_mesh_for_job`, which colors a segmentation surface!).
3. **Interactive Controls & Dimming Backdrop:** Expose user controls for **Threshold** (`0.15–0.85`, default `0.35`), **Opacity**, **Show/Hide 3D Grad-CAM**, and **Reset**, dimming the 3D segmentation backdrop when 3D Grad-CAM is active so nested shells remain legible inside the translucent patient brain shell.
4. **Honest Framing:** Display the exact `normalization_note` and `experimental_notice` stating that shells show **relative positive Grad-CAM evidence (`[0, 1]`)** normalized per-case and per-class (not calibrated probabilities, not clinical guidance, and not cross-case absolute scores).
5. **Strict Zero-Leakage State Management:** Clear or re-fetch 3D Grad-CAM shells immediately on model switch, target-class switch, or job switch, and surface the explicit `status_reason` banner whenever `status` is `target_absent`, `uninformative`, or `empty_above_threshold`.

---

## 2. Option A vs. Option B Quantitative Comparison (F3-2)

Both candidate representations are derived strictly from the saved native-space float32 Grad-CAM NIfTI (`(182, 218, 182)`, `1.0 mm³`, `LAS` affine mapped to physical `RAS+` mm):

- **Option A — Nested Translucent Scalar Isosurfaces (`extract_gradcam_3d_isosurfaces_v2`):** Runs Marching Cubes directly on the 1-voxel-padded exact active bounding box of the float32 scalar field at up to 3 nested relative-evidence levels (`threshold`, `min(0.95, threshold + 0.25)`, `min(0.95, max(0.75, threshold + 0.45))` — default `0.35 / 0.60 / 0.80`), maps vertices through the full 4×4 native NIfTI `affine` into physical RAS+ `mm`, decimates each shell to `<= 12,000` triangles via quadric decimation (`fast_simplification`), rounds world coordinates to `0.01 mm`, and colors each shell with the exact dark-red -> orange -> yellow palette from `backend/api/prototype.py:_gradcam_colormap_rgb` with nested `opacity_scale` (`0.28 / 0.52 / 0.85`).
- **Option B — Cropped Downsampled Plotly `volume` Trace (`extract_gradcam_3d_volume_trace_v2`):** Extracts a regular 3D rectilinear grid (`x, y, z, value` flattened arrays) cropped to the active heatmap bounding box at `2×` (`2.0 mm`) or `3×` (`3.0 mm`) downsampling for client-side Plotly WebGL volumetric rendering.

| Metric (16 Present Fold 0 Heatmaps, `threshold=0.35`) | **Option A: Nested Scalar Isosurfaces** *(Recommended)* | Option B (2× Cropped Volume Trace) | Option B (3× Cropped Volume Trace) |
| :--- | :---: | :---: | :---: |
| **Effective Spatial Resolution** | **Full `1.0 mm` native** (sub-voxel linear MC interpolation) | `2.0 mm` (2× downsampled) | `3.0 mm` (3× downsampled) |
| **Server CPU Extraction Time (Median / Max)** | **`0.392 s` / `1.952 s`** (includes full triangulation & decimation) | `0.147 s` / `0.598 s` *(server packing only; client does WebGL raycast/MC)* | `0.133 s` / `0.296 s` *(server packing only)* |
| **Uncompressed JSON Payload (Median / Max)** | **`536.2 KB` / `835.9 KB` (`0.816 MB`)** | `471.2 KB` / **`7,822.3 KB` (`7.639 MB`)** | `159.6 KB` / `2,430.0 KB` (`2.373 MB`) |
| **Maps Exceeding F3-2 `3.5 MB` Payload Budget** | **`0 / 16` (100% pass)** | **`4 / 16` FAIL** (nnU-Net SNFH & RC: `5.6–7.6 MB`) | `0 / 16` (but severe 3 mm blurring) |
| **Triangle / Grid Complexity Cap** | Hard-capped `<= 36,000` triangles (`<= 12k`/shell) regardless of tumor size | Unbounded cubic growth (up to `383,904` grid samples) | Up to `119,364` grid samples triangulated client-side in JS/WebGL |
| **Small-Region Fidelity (e.g., `nnunet` NETC)** | Exact closed nested shells (`1,476` verts / `2,856` faces) | Only `~5k` coarse 2 mm samples | Shrinks 61-voxel core to a handful of 3 mm samples; aliases 1–2 mm ET rims |
| **Oblique / Rotated Clinical NIfTI Affines** | **Exact** (transforms every vertex by full 4×4 `affine`) | **Broken / unsupported** (Plotly `volume` requires axis-aligned Cartesian grids) | **Broken / unsupported** |
| **Integration with `PlotlyBrainViewer.tsx`** | **Native `mesh3d`** — same trace type, lighting, camera, and `[x,y,z]/[i,j,k]` schema as Brain shell & segmentation | Separate `volume` trace; heavy browser GPU load + poor depth sorting inside translucent `mesh3d` | Separate `volume` trace; sluggish on CPU/integrated-GPU laptops |

**Why Option A decisively wins:** Option B (2×) fails the `3.5 MB` F3-2 payload limit on **4 of 16** real heatmaps (reaching **`7.64 MB`** on diffuse `nnunet` SNFH and `5.64–6.45 MB` on `nnunet` RC), while Option B (3×) sacrifices 3× spatial resolution (blurring thin postoperative enhancing rims and small NETC cores), breaks on oblique clinical affines, and pushes expensive volumetric raycasting/triangulation onto the user's browser thread. Option A stays strictly **`<= 0.82 MB`** and **`<= 1.95 s`** across every case—including the largest hemispheric diffuse map—while preserving full `1.0 mm` native geometry and exact 4×4 affine handling.

---

## 3. Per-Case Benchmark & Physical Alignment Table (20 Fold 0 Maps)

All 20 evaluated maps live on native `(182, 218, 182)` `LAS` grids (`1.0 mm³`) with exact `affine` parity (`max_diff = 0.0`) against the raw T1c MRI.

| Model | Case ID | Class | Status | Opt A Time (s) | Opt A Payload (KB) | Opt A Verts / Faces | Opt B 2× (KB) | Opt B 3× (KB) | 2D↔3D Peak Err (mm) | Outside-Brain Verts | Hot Shell Centroid↔CoM (mm) |
| :--- | :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `attention_unet` | `BraTS-GLI-02194-103` | `NETC` | `ok` | 1.062 | 507.6 | 11,390 / 22,716 | 891.6 | 307.6 | **0.000** | **0** | 0.965 |
| `attention_unet` | `BraTS-GLI-02194-103` | `SNFH` | `ok` | 0.835 | 829.5 | 18,044 / 36,000 | 2,767.0 | 868.8 | **0.000** | **0** | 1.867 |
| `attention_unet` | `BraTS-GLI-02194-103` | `ET` | `ok` | 0.342 | 626.5 | 14,148 / 28,268 | 423.4 | 144.6 | **0.000** | **0** | 1.908 |
| `attention_unet` | `BraTS-GLI-02194-103` | `RC` | `ok` | 0.335 | 299.9 | 6,814 / 13,600 | 519.0 | 174.7 | **0.000** | **0** | 1.282 |
| `nnunet` | `BraTS-GLI-02194-103` | `NETC` | `ok` | 0.373 | 57.3 | 1,476 / 2,856 | 99.0 | 35.5 | **0.000** | **0** | 0.577 |
| `nnunet` | `BraTS-GLI-02194-103` | `SNFH` | `ok` | 1.952 | 835.9 | 17,830 / 36,000 | **7,822.3** | 2,430.0 | **0.000** | **0** | 11.726* |
| `nnunet` | `BraTS-GLI-02194-103` | `ET` | `ok` | 0.378 | 622.7 | 13,798 / 27,608 | 547.7 | 190.1 | **0.000** | **0** | 2.087 |
| `nnunet` | `BraTS-GLI-02194-103` | `RC` | `ok` | 0.951 | 564.8 | 12,245 / 24,394 | **6,608.6** | 2,085.2 | **0.000** | **0** | 2.151 |
| `attention_unet` | `BraTS-GLI-02608-105` | `ET` | `ok` | 0.332 | 455.7 | 10,105 / 20,146 | 200.6 | 74.3 | **0.000** | **0** | 0.648 |
| `attention_unet` | `BraTS-GLI-02608-105` | `RC` | `ok` | 0.331 | 506.1 | 11,190 / 22,368 | 96.3 | 35.9 | **0.000** | **0** | 1.086 |
| `nnunet` | `BraTS-GLI-02608-105` | `ET` | `ok` | 0.431 | 628.8 | 13,641 / 27,338 | 229.3 | 78.7 | **0.000** | **0** | 1.756 |
| `nnunet` | `BraTS-GLI-02608-105` | `RC` | `ok` | 0.572 | 675.3 | 14,805 / 29,218 | **5,774.1** | 1,832.3 | **0.000** | **0** | 0.996 |
| `attention_unet` | `BraTS-GLI-02092-103` | `NETC` | `target_absent` | 0.080 | 1.6 | 0 / 0 | 0.0 | 0.0 | — (suppressed) | **0** | — |
| `attention_unet` | `BraTS-GLI-02092-103` | `ET` | `target_absent` | 0.090 | 1.5 | 0 / 0 | 0.0 | 0.0 | — (suppressed) | **0** | — |
| `attention_unet` | `BraTS-GLI-02092-103` | `RC` | `ok` | 0.406 | 424.6 | 9,740 / 19,480 | 111.4 | 41.8 | **0.000** | **0** | 1.871 |
| `nnunet` | `BraTS-GLI-02092-103` | `NETC` | `target_absent` | 0.093 | 1.6 | 0 / 0 | 0.0 | 0.0 | — (suppressed) | **0** | — |
| `nnunet` | `BraTS-GLI-02092-103` | `ET` | `target_absent` | 0.096 | 1.6 | 0 / 0 | 0.0 | 0.0 | — (suppressed) | **0** | — |
| `nnunet` | `BraTS-GLI-02092-103` | `RC` | `ok` | 0.862 | 621.5 | 13,947 / 27,696 | **5,934.3** | 1,859.0 | **0.000** | **0** | 0.943 |
| `attention_unet` | `BraTS-GLI-02609-101` | `NETC` | `ok` | 0.354 | 453.1 | 10,157 / 20,278 | 150.0 | 49.9 | **0.000** | **0** | 1.014 |
| `nnunet` | `BraTS-GLI-02609-101` | `NETC` | `ok` | 0.347 | 52.0 | 1,280 / 2,512 | 42.2 | 17.7 | **0.000** | **0** | 1.209 |

*\*Note on `nnunet` `BraTS-GLI-02194-103` `SNFH`:* Because this diffuse hemispheric edema map has `82,974` voxels `>= 0.80` (`128,400` raw hot-shell faces decimated to `12,000`), the unweighted surface-mesh vertex centroid sits `11.7 mm` from the intensity-weighted volumetric center of mass across the broad left-hemisphere region while the peak lies strictly inside the hot shell (`2D↔3D peak error = 0.000 mm`, `outside_brain_vertices = 0`). On all 15 remaining focal/regional maps, the hottest-shell centroid tracks the high-evidence center of mass within **`0.58 – 2.15 mm`**.

### Threshold Sensitivity Sweep (Option A)

| Map | `t = 0.15` | `t = 0.35` (default) | `t = 0.55` | `t = 0.75` | `t = 0.85` | `t = 0.9999` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `attention_unet` `02194-103` `ET` | `688 KB` · `0.44 s` · 3 shells | `626 KB` · `0.42 s` · 3 shells | `362 KB` · `0.41 s` · 3 shells | `152 KB` · `0.30 s` · 2 shells | `47.5 KB` · `0.30 s` · 2 shells | `1.9 KB` · `0.21 s` · 1 shell (8 faces) |
| `nnunet` `02194-103` `SNFH` | `834 KB` · `2.69 s` · 3 shells | `836 KB` · `2.10 s` · 3 shells | `561 KB` · `1.34 s` · 3 shells | `283 KB` · `0.73 s` · 2 shells | `288 KB` · `0.44 s` · 2 shells | `1.9 KB` · `0.25 s` · 1 shell (8 faces) |

Even at the lowest interactive slider setting (`threshold=0.15`) on the largest diffuse `nnunet` SNFH map (`757,355` active voxels), Option A remains well within both F3-2 budgets (`2.69 s <= 5.0 s`, `834 KB <= 3.5 MB`).

---

## 4. Physical Coordinate Alignment Proof Details (F3-3)

1. **Exact `np.rot90` Inverse Parity (`0.000 mm`):** `backend/api/prototype.py:slice_png` renders 2D native slices via `np.rot90(vol[selection], k=1)`. Our `verify_3d_slice_alignment_v2` maps the 3D peak voxel `(ix*, iy*, iz*)` to `(row, col)` on each orthogonal rotated slice (`axis=0` sagittal, `axis=1` coronal, `axis=2` axial), locates the 2D peak, applies the exact algebraic inverse `rot90_slice_pixel_to_voxel_v2`, and transforms via the native NIfTI `affine` into physical RAS+ `mm`. Across all **16 present maps × 3 axes = 48 orthogonal slice checks**, peak parity is **`0.000 mm`** (zero error).
2. **Exact Native Brain Containment (`0` Outside-Brain Vertices):** Every vertex of every extracted shell across all 16 present maps (total `180,605` vertices checked against read-only raw T1c volumes) lies strictly inside the native brain shell AABB (`vertices_outside_brain_aabb == 0`) and within the 1-voxel Marching-Cubes interpolation tolerance of the native brain mask (`outside_brain_vertices == 0`).
3. **Hemisphere / Axis Orientation:** Transforming Marching Cubes vertices through the patient's real native `affine` (`LAS -> RAS+`) yields physical RAS+ world coordinates where `+x = Right (R)` and `-x = Left (L)`, matching `backend/services/mesh_extractor.py:WORLD_X_AXIS_LABELS` and `frontend/components/PlotlyBrainViewer.tsx` (`axis_labels: {x_pos: 'R', x_neg: 'L'}`). Visual proof figures confirm left-hemisphere tumors (`BraTS-GLI-02194-103`, `BraTS-GLI-02608-105`) map to negative `X` (Left) in RAS+ space and align directly with the 2D crosshairs.

---

## 5. Limitations & Honest Risk Disclosure

1. **Relative Per-Case Normalization:** Grad-CAM values are max-normalized to `[0, 1]` independently for each scan and target class. Adjusting the 3D threshold filters *relative* positive evidence within that single map and cannot be compared quantitatively across different patients or classes.
2. **Diffuse Edema (`SNFH`) Visual Clutter at Low Thresholds:** On broad hemispheric `SNFH` heatmaps (particularly `nnunet`), setting `threshold <= 0.35` produces a wide outer shell covering a large fraction of the affected hemisphere. Users should be given a responsive threshold slider (`0.15–0.85`) so they can raise the threshold (e.g. `0.55–0.75`) to isolate focal peaks.
3. **Quadric Decimation on Dense Shells:** Shells exceeding `12,000` raw triangles are quadric-decimated (`fast_simplification`) to keep Plotly WebGL smooth and JSON payloads `< 1 MB`. This preserves overall 3D morphology and brain containment (`0` outside-brain vertices) while smoothing fine sub-millimeter creases on very large shells.
4. **Patient-Native Space Only:** This module operates strictly in each scan's native physical RAS coordinate system. Standard-template (MNI152) 3D Grad-CAM warping is intentionally deferred pending Feature 2 registration gating.
5. **Research-Use Scope:** 3D Grad-CAM is an experimental research visualization of model feature attribution (verified on Fold 0 inner validation only) and is NOT validated for clinical diagnosis, tumor grading, or surgical planning.

---

## 6. Deliverables & Verification Artifacts

- **Reusable 3D Extraction API:** `src/cranovision/inference/gradcam_3d_v2.py`
  - `extract_gradcam_3d_isosurfaces_v2(heatmap_nifti_path, *, threshold=0.35, target_class, model_id, target_layer, status="ok", status_reason="", max_faces_per_shell=12000) -> dict`
  - `verify_3d_slice_alignment_v2(...) -> dict`
  - `extract_gradcam_3d_volume_trace_v2(...) -> dict` (Option B benchmark helper)
- **Feasibility Benchmark Runner:** `src/cranovision/analysis/gradcam_3d_feasibility_v2.py`
- **Automated Test Suite:** `tests/test_gradcam_3d_v2.py`
- **Saved Outputs (`outputs/gradcam_3d_feasibility/`):**
  - `gradcam_3d_benchmark.json`
  - `alignment_verification.json`
  - `option_a_vs_option_b_benchmark.png`
  - `alignment_3d_vs_2d_attention_unet_02194_ET.png`
  - `alignment_3d_vs_2d_nnunet_02194_ET.png`
  - `alignment_3d_vs_2d_attention_unet_02608_RC.png`
  - `alignment_3d_vs_2d_nnunet_02194_SNFH.png`
