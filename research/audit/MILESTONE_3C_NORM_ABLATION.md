# Milestone 3C — Controlled Fold 0 Normalization Experiment: `BatchNorm3d` vs. `InstanceNorm3d`

**Status:** Implementation, parity verification, focused tests (`18/18` passed across M3C/M3B/M3A), and fresh-kernel preflight (`RUN_TRAINING = False`) are complete. **No multi-epoch training has been launched; Kaggle execution awaits user review.**

**Scientific Framing:**
- **Single-seed exploratory Fold 0 comparison ONLY** — NOT proof that one normalization scheme is universally superior and NOT unbiased outer-test performance.
- **Outer-test predictions (`8` patients / `41` scans) remain strictly locked.** No threshold tuning or prediction masking is applied.
- **Dice measures spatial voxel overlap (`0` to `1`), not clinical diagnostic accuracy.** Pure-zero `128³` probe outputs are numerical diagnostics, **not** clinical performance metrics.

---

## 1. Explicit Normalization Variant & Complete Layer-Replacement Inventory

The existing `baseline_full` (`BatchNorm3d`) preset and Milestone 3A checkpoint-loading behavior are preserved unchanged. A separately identified preset **`baseline_full_instancenorm`** (`normalization="instance"`, `norm_affine=True`, `norm_track_running_stats=False`) replaces **all `26` `BatchNorm3d` layers** in MONAI `AttentionUnet` (`channels=(32, 64, 128, 256, 512)`, `strides=(2, 2, 2, 2)`, `dropout=0.1`) with `nn.InstanceNorm3d(num_features, eps=1e-5, affine=True, track_running_stats=False)`, while preserving MONAI's **`4` pre-existing decoder `merge.adn.N` `InstanceNorm3d(affine=False, track_running_stats=False)`** layers identically so trainable parameter counts match (`23,628,677 == 23,628,677`).

### Replaced Layers (`26 / 26` `BatchNorm3d` → `InstanceNorm3d(affine=True, track_running_stats=False)`)

| Block Role | Count | Exact Module Paths (`num_features`) |
|---|---:|---|
| **Encoder Conv Blocks** | 8 | `model.0.conv.{0,1}.adn.N` (`32`), `model.1.submodule.0.conv.{0,1}.adn.N` (`64`), `model.1.submodule.1.submodule.0.conv.{0,1}.adn.N` (`128`), `model.1.submodule.1.submodule.1.submodule.0.conv.{0,1}.adn.N` (`256`) |
| **Bottleneck Conv Blocks** | 2 | `model.1.submodule.1.submodule.1.submodule.1.submodule.conv.{0,1}.adn.N` (`512`) |
| **Attention Gates (`W_g`, `W_x`, `psi`)** | 12 | `model.1.attention.{W_g.1(16), W_x.1(16), psi.1(1)}`, `model.1.submodule.1.attention.{W_g.1(32), W_x.1(32), psi.1(1)}`, `model.1.submodule.1.submodule.1.attention.{W_g.1(64), W_x.1(64), psi.1(1)}`, `model.1.submodule.1.submodule.1.submodule.1.attention.{W_g.1(128), W_x.1(128), psi.1(1)}` |
| **Decoder UpConv Blocks** | 4 | `model.1.upconv.up.adn.N` (`32`), `model.1.submodule.1.upconv.up.adn.N` (`64`), `model.1.submodule.1.submodule.1.upconv.up.adn.N` (`128`), `model.1.submodule.1.submodule.1.submodule.1.upconv.up.adn.N` (`256`) |

### Pre-Existing MONAI Decoder Merge Layers (Preserved Unchanged in Both Variants)
- **4 layers (`InstanceNorm3d`, `eps=1e-5`, `affine=False`, `track_running_stats=False`):**
  `model.1.merge.adn.N` (`32`), `model.1.submodule.1.merge.adn.N` (`64`), `model.1.submodule.1.submodule.1.merge.adn.N` (`128`), `model.1.submodule.1.submodule.1.submodule.1.merge.adn.N` (`256`).

---

## 2. Exact Configuration Differences & Verified Parity vs. Milestone 3A

Verified programmatically via `verify_normalization_experiment_parity_v2()`:
- **Identical recipe preserved (`0` unexpected config diffs):** Fold `0`, approved manifest (`ce8c59dc...`: `23/118` train, `8/41` val, `8/41` locked outer test), `seed = 20260401`, `128³` patches, `batch_size = 1`, `grad_accum_steps = 1`, `max_epochs = 10`, `val_every_n_epochs = 1`, `AdamW(lr=1e-4, weight_decay=1e-4)`, `grad_clip_norm = 1.0`, `CosineAnnealingLR(T_max=10, eta_min=1e-6)`, `use_amp = True`, `SoftmaxDiceCELossV2`, `PatientBalancedScanSamplerV2`, `PatchSamplingConfigV2`, `AugmentationConfigV2`, `PreprocessConfigV2`, and `SlidingWindowConfigV2` (`128³`, `overlap=0.5`, Gaussian, `sw_batch_size=1`).
- **Initial weight & parameter parity:** Identical trainable parameters (`23,628,677 == 23,628,677`), identical parameter key order, **`max_abs_diff = 0.0`** across all `66` Conv3d/ConvTranspose3d weight/bias tensors and all `52` replaced norm affine `weight`/`bias` tensors.
- **10-epoch sampling-plan parity:** **`10 / 10`** epoch sampling-plan SHA-256 hashes match Milestone 3A's recorded `epoch_history.json` identically.
- **Recorded intended & unavoidable differences:**
  1. `model_preset`: `"baseline_full"` → `"baseline_full_instancenorm"` (`normalization="instance"`, `norm_affine=True`, `norm_track_running_stats=False`; `0` `BatchNorm3d` layers remaining).
  2. `run_id` & output directory: `"m3a_fold0_pilot"` → `"m3c_fold0_instancenorm_ablation"` (strictly separate output path enforced via `assert_distinct_run_directories_v2`).
  3. **Unavoidable state_dict buffer difference:** `78` `BatchNorm3d` running buffers (`26 × 3` for `running_mean`, `running_var`, `num_batches_tracked`; `5,922` total elements) are absent in `InstanceNorm3d(track_running_stats=False)`.
  4. **Checkpoint & resume guards:** Normalization metadata is encoded in `Fold0PilotConfigV2.to_dict()`, `save_checkpoint_v2()`, `run_metadata.json`, and `V2_PROVENANCE_SOURCE_FILES`; cross-normalization resumes/loads (`BatchNorm3d ↔ InstanceNorm3d`) are strictly rejected while legacy Milestone 3A `BatchNorm3d` checkpoint verification remains backward compatible.
  5. **Separate final-epoch persistence:** `run_fold0_pilot_v2()` now atomically saves BOTH `best_val_summary.json` AND `final_val_summary.json`.

---

## 3. Predeclared Comparison Readouts (`norm_ablation_v2.py`)

Once training completes, Cell 8 (`m3c-16`) computes and saves privately inside `PERSISTENT_RUN_DIR`:
1. **Best-checkpoint (`best.pt`) AND final epoch-10 (`last.pt`) metrics reported separately** (evaluated via `evaluate_ablation_run_diagnostics_v2()` with image-only inference `include_label=False` and outer-test lock).
2. **Patient-averaged `primary_macro_4` Dice** (both all-state and present-reference).
3. **Per-region metrics (`ET, TC, WT, RC, NETC, SNFH`)**, highlighting `NETC` present-reference Dice.
4. **`ET` and `RC` empty-reference false positives** (scan counts, total FP voxels, empty-ref specificity).
5. **Operational all-four-modality-zero MRI foreground counts** (`(t1n==0)&(t1c==0)&(t2w==0)&(t2f==0)` — not a clinically verified brain mask) across all 41 Fold 0 validation scans.
6. **Pure-zero `128³` diagnostic probe** (explicitly labeled as a numerical diagnostic, **not** a clinical metric).
7. **Notebook comparison curves (`m3c_norm_comparison_curves.png`) and matched-case 3-row triplanar overlays** (Reference vs. M3A `BatchNorm3d` vs. M3C `InstanceNorm3d` on `BraTS-GLI-02199-101`, `02609-102`, `02609-104`, `02608-102`).

---

## 4. Verification Results (`ml_env_fixed`)

- **Automated pytest suites:** `pytest tests/test_norm_ablation_v2.py tests/test_pilot_review_v2.py tests/test_pilot_train_v2.py -v` → **18 / 18 PASSED** (`313.15 s`):
  - `tests/test_norm_ablation_v2.py`: `3 / 3` passed (config validation, 26-layer replacement coverage, init & 10-epoch M3A sampling parity, cross-norm checkpoint/resume rejection & legacy M3A loading, sliding-window inference, dual `best_val_summary.json` + `final_val_summary.json`, and direct execution of Milestone 3C Cell 8 `m3c-16` visualization path on a synthetic fixture).
  - `tests/test_pilot_review_v2.py`: `5 / 5` passed.
  - `tests/test_pilot_train_v2.py`: `10 / 10` passed.
- **Fresh-kernel preflight execution (`RUN_TRAINING = False`):** Executed `research/training/milestone3c_fold0_instancenorm_kaggle.ipynb` into ignored `outputs/m3c_fold0_instancenorm_ablation/m3c_preflight_executed_fresh_kernel.ipynb` (`316.9 s`):
  - Audited 200-scan / 1,000-file cohort verification: passed (`1,000 / 1,000` exact raw SHA-256).
  - Controlled-experiment parity check: `all_parity_checks_passed = True`, `10 / 10` M3A sampling-plan SHA-256 matches.
  - Local GTX 1650 preflight (`baseline_full_instancenorm`, `128³`, `bs=1`, AMP, `sw=1`): `train_peak_allocated = 3135.15 MB` / `reserved = 3914.0 MB`, `val_peak_allocated = 1597.37 MB` / `reserved = 2050.0 MB`, `post_cleanup = 0.0 / 0.0 MB`.
  - Confirmed zero checkpoints created (`RUN_TRAINING = False` honored strictly) and all `8 / 8` original recovered M3A files remained byte-for-byte unmodified.

---

## 5. Exact Kaggle Execution & Output-Preservation Instructions

1. **Import notebook:** Upload or pull `research/training/milestone3c_fold0_instancenorm_kaggle.ipynb` on Kaggle.
2. **Attach datasets:**
   - Required: `nguyenthanhkhanh/brats2024-small-dataset` (verified path `/kaggle/input/datasets/nguyenthanhkhanh/brats2024-small-dataset/BraTS2024_small_dataset`).
   - Optional (read-only): Attach your recovered Milestone 3A outputs dataset (`m3a_fold0_pilot`) and set `M3A_BASELINE_DIR_OVERRIDE` in Cell 3 if you want automated side-by-side comparison curves and matched-case overlays in Cell 8 directly on Kaggle (or compare locally afterward).
3. **Configure Kaggle runtime:** **Accelerator → GPU T4 x2 (or P100)**, **Internet → ON**, **Persistence → Files only** (recommended).
4. **Pin exact commit in Cell 1:** Set `PINNED_COMMIT_SHA = "<Milestone 3C commit SHA>"`.
5. **Preflight interactively first (`RUN_TRAINING = False`):** Run Cells 1–6 to confirm all 200 scans / 1,000 files verify, parity passes, and live T4 GPU timing/VRAM projections look healthy.
6. **Launch background training cleanly:** Change `RUN_TRAINING = True` in Cell 5, then click **Save Version → Save & Run All (Commit)** so all 10 epochs execute in the background without browser disconnect.
7. **Preserve outputs:** After Commit succeeds, download `/kaggle/working/m3c_fold0_instancenorm_ablation` (or create a versioned Kaggle Output Dataset from the notebook output) containing `checkpoints/{best,last}.pt`, `best_val_summary.json`, `final_val_summary.json`, `epoch_history.json`, `run_metadata.json`, `experiment_parity_check.json`, `preflight_benchmark.json`, and `figures/`. Keep all outputs private outside Git.
