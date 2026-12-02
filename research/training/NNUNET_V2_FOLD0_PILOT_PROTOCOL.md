# nnU-Net v2 Fold 0 (`3d_fullres`) Feasibility Pilot Protocol

**Purpose:** Prepare an isolated, zero-leakage **nnU-Net v2 (`3d_fullres`)** Fold 0 development pilot on Kaggle T4 for a transparent **pipeline comparison** against our corrected Attention U-Net development reference (**M3E**). Training is **NOT launched** (`RUN_TRAINING = False`). Local verification consists of (a) synthetic unit/regression tests and (b) a tiny real `nnunetv2==2.6.4` preprocessing/trainer/export integration test on synthetic `32³` volumes — **distinct from full real-BraTS Kaggle T4 execution**, which remains pending on Kaggle.

---

## 1. Official References & Version Pin
- **Pinned package:** `nnunetv2==2.6.4` (`https://pypi.org/project/nnunetv2/2.6.4/`, **Requires-Python `>=3.10`**, `torch>=2.1.2,!=2.9.*`; installed on Kaggle with `--upgrade-strategy only-if-needed` to preserve Kaggle's CUDA PyTorch wheel).
- **Official repository & docs:** `https://github.com/MIC-DKFZ/nnUNet` (`dataset_format.md`, `how_to_use_nnunet.md`, `manual_data_splits.md`, `resenc_presets.md`).
- **Primary citations:**
  - Isensee et al., *"nnU-Net: a self-configuring method for deep learning-based biomedical image segmentation"*, *Nature Methods* 18, 203–211 (2021), `https://doi.org/10.1038/s41592-020-01008-z`.
  - Isensee et al., *"nnU-Net Revisited: A Call for Rigorous Validation in 3D Medical Image Segmentation"*, MICCAI 2024 (`https://arxiv.org/abs/2404.09556`).

---

## 2. Exact Patient-Grouped Splits & Zero-Leakage Planning Adapter
- **Reused manifest (`data/splits/brats_gli_2024_5fold_patient_grouped_v1.json`):**
  - **Train:** `23` patients / `118` scans
  - **Inner validation:** `8` patients / `41` scans
  - **Outer test:** `8` patients / `41` scans — **STRICTLY LOCKED** (never symlinked, planned, preprocessed, or evaluated).
- **Channels & labels preserved verbatim:** `_0000=t1n`, `_0001=t1c`, `_0002=t2w`, `_0003=t2f`; labels `0=BG, 1=NETC, 2=SNFH, 3=ET, 4=RC`; reader `NibabelIOWithReorient`.
- **Two-phase train-only planning (`src/cranovision/training/nnunet_v2_fold0_pilot.py`):**
  1. **Phase A (Train-only staging):** Symlinks ONLY the `118` training scans into `nnUNet_raw/Dataset501_CranioVisionBraTSF0/` (`~0 MB` raw duplication).
  2. **Phase B (Train-only fingerprinting & planning):** Runs `nnUNetv2_extract_fingerprint`, `nnUNetv2_plan_experiment -pl ExperimentPlanner -gpu_memory_target 12`, and `nnUNetv2_preprocess -c 3d_fullres` strictly on the `118` training scans; freezes and records SHA-256 hashes of `dataset_fingerprint.json` and `nnUNetPlans.json`.
  3. **Phase C (Frozen-plan val preprocessing, `gt_segmentations/` staging & exact splits):** Stages the `41` inner-val scans, preprocesses them via `DefaultPreprocessor` using the frozen `nnUNetPlans.json`, populates `nnUNet_preprocessed/Dataset501_CranioVisionBraTSF0/gt_segmentations/` with the `41` inner-val native reference masks (`stage_val_gt_segmentations_v2`, required by nnU-Net's post-training `perform_actual_validation` scoring, asserting zero outer-test masks and SHA-256 immutability of fingerprint & plans), and writes deterministic `splits_final.json` (`[{"train": 118, "val": 41}]`) so nnU-Net's default random 5-fold split is never used.

---

## 3. Kaggle T4 Feasibility Target, Actual-Step Preflight & Per-Epoch Resume Policy
- **Hardware & resource targets:** Kaggle T4 (`15 GB` VRAM, `20 GB` `/kaggle/working`). Planning target: `-gpu_memory_target 12` (`<= 13.5 GB` preflight ceiling). Estimated working storage: **`2.5–4.5 GB`** (`< 5 MB` raw symlinks + `1.8–3.2 GB` preprocessed + `0.6–1.2 GB` checkpoints/predictions).
- **Actual trainer-step preflight before training:** Cell 5 (`run_nnunet_t4_preflight_probe_v2`) invokes **`nnUNetTrainer_50epochs_SaveEveryEpoch.train_step(batch)`** directly on CUDA with the configured `DeepSupervisionWrapper(DC_and_CE_loss)`, AMP grad scaler, gradient clipping (`12`), and SGD optimizer. Output separates **`measured_model_step`** (peak VRAM, step latencies, finite loss) from **`estimated_end_to_end_runtime`** (explicitly flagged as an extrapolation excluding live CPU DA workers, disk I/O, and checkpoint serialization).
- **Reduced-budget development pilot with per-epoch checkpointing:**
  - Standard `nnUNetTrainer_50epochs` inherits `save_every=50` and therefore never writes `checkpoint_latest.pth` before epoch 50. Our thin subclass **`nnUNetTrainer_50epochs_SaveEveryEpoch`** (`install_nnunet_save_every_epoch_trainer_v2`) sets `save_every=1` while preserving `num_epochs=50` (`50` epochs × `250` iter/ep = `12,500` updates, PolyLR over `50` epochs), writing `checkpoint_latest.pth` after every completed epoch (`0..48`) and `checkpoint_final.pth` at epoch `49`.
  - Standard nnU-Net v2 uses `1,000` epochs (`250,000` updates); M3E Attention U-Net completed `27` epochs × `118` = `3,186` updates (`batch_size=1`). Do **not** equate nnU-Net epochs with Attention U-Net epochs.
- **Fresh-session Kaggle resume requirements (`--c`):**
  1. Attach read-only BraTS raw dataset and re-stage `nnUNet_raw/` symlinks.
  2. Restore prior `nnUNet_preprocessed/Dataset501_CranioVisionBraTSF0/` (frozen fingerprint, plans, hash record, `splits_final.json`, preprocessed `3d_fullres` data) into writable `/kaggle/working`.
  3. Restore prior `nnUNet_results/Dataset501_CranioVisionBraTSF0/nnUNetTrainer_50epochs_SaveEveryEpoch__nnUNetPlans__3d_fullres/fold_0/` (`checkpoint_latest.pth`, `checkpoint_best.pth`, `debug.json`, logs) into writable `/kaggle/working`.
  4. Reinstall `nnunetv2==2.6.4` and call `install_nnunet_save_every_epoch_trainer_v2()`; verify frozen plan hashes before running `nnUNetv2_train 501 3d_fullres 0 -tr nnUNetTrainer_50epochs_SaveEveryEpoch --c`.

---

## 4. Strict Native-Space Evaluation & Pipeline-Comparison Disclosures
- `evaluate_nnunet_native_predictions_v2` rejects **nonfinite (`NaN`/`Inf`), fractional (non-integer), and out-of-range (outside `{0..4}`)** labels **before** integer conversion, validates native affines with **`rtol=0.0, atol=1e-4`**, verifies exact shape and orientation (`LAS`), enforces outer-test lock, and evaluates both `checkpoint_best.pth` and `checkpoint_final.pth` with CranioVision's exact `metrics_v2` (patient-averaged Macro-4, 4-state empty-case handling, NETC overlap vs within-scan/absent-scan FP, ET/RC empty-ref FP, all-4-zero FG).
- Differences in architecture, optimizer, LR schedule, DA, deep supervision, loss weighting, update budget, and checkpoint selection are disclosed as a **pipeline comparison** vs M3E.
