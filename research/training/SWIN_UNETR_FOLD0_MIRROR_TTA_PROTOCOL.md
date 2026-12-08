# Controlled SwinUNETR Fold 0 Mirror Test-Time Augmentation (8-View TTA) Protocol

**Status:** Prepared and unit-tested (`RUN_PREFLIGHT_2SCAN = False`, `RUN_FULL_TTA_EVAL = False`; GPU execution NOT yet launched)  
**Scope:** Single-variable inference-only experiment on the frozen Fold 0 SwinUNETR `best.pt` checkpoint — **zero training, zero weight updates, zero checkpoint reselection, outer test strictly locked**.  
**Implementation:** [`swin_unetr_mirror_tta_v2.py`](../../src/cranovision/training/swin_unetr_mirror_tta_v2.py)  
**Clean Kaggle Notebook:** [`swin_unetr_fold0_mirror_tta_kaggle.ipynb`](swin_unetr_fold0_mirror_tta_kaggle.ipynb)

---

## 1. Fixed Reference & Experimental Invariants

| Invariant | Exact Frozen Value |
| :--- | :--- |
| **Frozen Checkpoint** | SwinUNETR Fold 0 `best.pt` — 0-based epoch **`27`** / displayed epoch **`28`** (**`3,304`** updates), commit `9f86df4063b254976fb8322735f150cb7a31d699` |
| **Checkpoint Identity** | File SHA-256 `f9f694f131babd529e9e8d2feec1c73ace9a7b31797fb4fa2440de16fac72692`; weight fingerprint `c145aca0c3daac80aa7fc747cf5cadd5ac28fb87af4c519bc56ae44130feeade` (verified unchanged before and after inference) |
| **Baseline Reference Scores** | Fold 0 inner val (`8` groups / `41` scans): Macro-4 All-State **`0.6581058633`**, Macro-4 Present-Ref **`0.7564934224`**, NETC Present-Ref **`0.3090`** (`13/17` overlap), ET empty-ref FP `705v` (`5` scans), RC empty-ref FP `44,495v` (`5` scans) |
| **Preserved Artifacts (Immutable)** | `outputs/swin_unetr_latest_review/outputs/swin_unetr_fold0_baseline/` (plus all M3A–M3F and nnU-Net runs) |
| **Isolated Output Directory** | `outputs/swin_unetr_fold0_mirror_tta/` (verified non-overlapping with all prior runs) |
| **Unchanged Pipeline Components** | `monai==1.5.2`, `feature_size=48` (`62,192,039` params, `use_checkpoint=True`), `DEFAULT_PREPROCESS_CONFIG_V2`, 4 MRI channels, raw labels `0–4`, sliding window `128³` / `overlap=0.5` / Gaussian blend / `sw_batch_size=1` / AMP FP16, `restore_label_to_native_nifti`, shared `metrics_v2`, and **outer test strictly locked** (`partition="val"` ONLY) |
| **Forbidden Changes** | No probability thresholds, no connected-component or morphological postprocessing, no class weights, no checkpoint reselection, no architectural or training changes |

---

## 2. Hypothesis & Exact 8-View Mirror TTA Method

### Hypothesis
In our completed SwinUNETR Fold 0 baseline review ([`SWIN_UNETR_FOLD0_RESULTS_REVIEW.md`](SWIN_UNETR_FOLD0_RESULTS_REVIEW.md)), single-view SwinUNETR `best.pt` nearly matched nnU-Net v2 on Macro-4 Present-Ref Dice (`0.7565` vs `0.7620`/`0.7593`) and led on RC Present-Ref (`0.8374`) and ET Present-Ref (`0.4389`), while trailing nnU-Net on All-State Macro-4 (`0.6581` vs `0.7461`) primarily due to empty-reference ET (`705v` across `5/9` empty scans) and RC (`44,495v` across `5/5` empty scans) false positives. Unlike nnU-Net v2 (which uses 8-fold mirror TTA by default), SwinUNETR was evaluated with single-pass inference only.

We test the single-variable hypothesis that averaging softmax probabilities across all **8 spatial-axis flip views** reduces view-dependent prediction variance and empty-reference false positives on Fold 0 inner validation without degrading present-reference recall. **Mirror TTA is NOT guaranteed to help** — it could improve some regions/patients while leaving others unchanged or regressing small lesions (e.g., smoothing away tiny ET/NETC foci). Both improvements and regressions will be reported transparently.

### Exact Method (`mirror_tta_sliding_window_infer_v2`)
1. **All 8 spatial-axis flip combinations** on 5D `(1, 4, D, H, W)` preprocessed volumes, explicitly including identity:
   `(), (2,), (3,), (4,), (2, 3), (2, 4), (3, 4), (2, 3, 4)`.
2. **Per-view prediction:** Flip the preprocessed input along `dims` (identity `()` skips flipping), run `sliding_window_infer_v2` with the exact baseline Gaussian sliding-window settings (`eval()`, `no_grad()`, AMP), and obtain `float32` CPU softmax probabilities `(1, 5, D, H, W)`.
3. **Exact inverse alignment & streaming accumulation:** Apply the exact self-inverse `torch.flip(..., dims=dims)` to the predicted probabilities, accumulate in-place into a single CPU `float32` sum tensor (`prob_sum.add_(view_probs)`), and immediately release each view's tensors so GPU VRAM never exceeds single-view inference.
4. **Post-averaging `argmax`:** Divide `prob_sum` by `8.0`, assert probability normalization (`sum == 1` within `1e-3`), and apply `argmax` **only after averaging**.
5. **Identity-path verification:** Run the identity-only path `((),)` on the preflight scans and compare voxel-by-voxel and Macro-4 Dice against the saved baseline `native_preds_best/{case_id}_pred.nii.gz`, flagging any unexpected discrepancy (`voxel_agreement < 0.999` or `|Delta Macro-4| > 1e-3`) for investigation before interpreting TTA deltas.

---

## 3. Predeclared Comparison & Evaluation Criteria

Evaluated on the exact same **41 Fold 0 inner-validation scans (`8` base-ID groups)** via `build_baseline_vs_tta_comparison_v2()` (saved to `baseline_vs_tta8_comparison.json`):
- **Primary headline metrics:** Patient-averaged **Macro-4 All-State Dice** and **Macro-4 Present-Reference Dice** (with 95% patient-clustered bootstrap CIs and exact deltas vs. baseline `0.658106` / `0.756493`).
- **Regional & patient-level metrics:** All 6 regions (`ET, TC, WT, RC, NETC, SNFH`) and all `8` inner-validation base-ID groups, explicitly reporting counts of improved, regressed, and unchanged patients and top-5 scan improvements vs. top-5 scan regressions.
- **ET & NETC sensitivity/specificity:** Spatial overlap, disjoint non-empty predictions, and empty-prediction misses (`FN`).
- **Empty-reference false positives & zero-MRI leakage:** Absent-scan FP counts and voxels for `ET`, `TC`, `RC` (specifically checking baseline's `44,495`-voxel RC empty-ref FP), `NETC`, and all-4-zero-MRI foreground voxels (`baseline: 112v`).
- **Boundary error:** **Defined-only HD95** (explicitly reported with contributing scan/patient counts and excluded FN/FP counts) separately from **Penalized HD95 (`337 mm`)**.
- **Runtime & memory:** Measured wall time and peak GPU VRAM (allocated & reserved MB) vs. baseline.

---

## 4. Opt-In Preflight & Compute Estimate (Kaggle Tesla T4 — Not Guaranteed)

- **Step 1 — Opt-in 2-scan preflight (`RUN_PREFLIGHT_2SCAN = True`, `RUN_FULL_TTA_EVAL = False`):**
  - Runs identity-only (`1` view) + full 8-view mirror TTA on the first `2` deterministic inner-val scans (`BraTS-GLI-02092-101`, `BraTS-GLI-02092-102`).
  - Verifies identity-only agreement against saved baseline `native_preds_best/`, confirms `weights_sha256` unchanged, measures actual T4 VRAM & per-scan latency, and projects 41-scan runtime.
- **Step 2 — Opt-in full 41-scan evaluation (`RUN_FULL_TTA_EVAL = True`):**
  - Runs 8-view mirror TTA across all `41` inner-val scans, writes `native_preds_tta8/*.nii.gz`, `native_val_eval_best_mirror_tta8.json`, and `baseline_vs_tta8_comparison.json` into isolated `/kaggle/working/outputs/swin_unetr_fold0_mirror_tta/`.
- **Rough pre-execution T4 compute estimate (NOT guaranteed — verify via Step 1 preflight):**
  - Baseline single-view 41-scan native evaluation of `best.pt` on Tesla T4 measured **`662.74 s` (`11.05 min`, `~16.2 s/scan`)** at **`4,076.37 MB` allocated / `5,774.0 MB` reserved** VRAM (`native_val_eval_best.json`).
  - Under streaming 8-view mirror TTA (`8×` sliding-window passes, CPU accumulation):
    - **Peak VRAM:** expected near single-view (`~4.1–6.8 GB` on `14.56 GB` T4).
    - **2-scan preflight:** roughly **`~5–7 min`** (includes cold cache for 2 scans + identity + 8-view TTA).
    - **Full 41-scan evaluation:** roughly **`~85–105 min`** (`~1.4–1.8 h`) — well inside one Kaggle 12-hour session, **not guaranteed**.
    - **Disk storage:** `~2.5 MB` for `41` compressed `.nii.gz` predictions + JSON reports (plus optional temporary cache).

---

## 5. Limitations & Provenance Qualifications

- Single-seed (`20260501`), single-checkpoint (`best.pt` ep 28) experiment on Fold 0 inner validation (`8` base-ID groups / `41` scans); outer test (`8` groups / `41` scans) remains strictly locked.
- Dataset provenance distinction preserved: `200/200` case IDs match official BraTS-GLI 2024 training metadata (`syn64735496`), while MRI/segmentation voxel content equivalence to the corrected official `v2` archive remains unverified.
- Mirror TTA incurs an `~8×` inference runtime cost and is not guaranteed to improve performance uniformly across patients or small lesions.
