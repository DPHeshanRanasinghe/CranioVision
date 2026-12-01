# nnU-Net v2 Fold 0 (`3d_fullres`) Feasibility Pilot Protocol

**Purpose:** Prepare an isolated, zero-leakage **nnU-Net v2 (`3d_fullres`)** Fold 0 development pilot on Kaggle T4 for a transparent **pipeline comparison** against our corrected Attention U-Net development reference (**M3E**). Training is **NOT launched** (`RUN_TRAINING = False`); only synthetic/local adapter tests and notebook hygiene checks have been run locally.

---

## 1. Official References & Version Pin
- **Pinned package:** `nnunetv2==2.6.4` (`https://pypi.org/project/nnunetv2/2.6.4/`, requires Python `>=3.9`, PyTorch `>=2.1.2`; installed on Kaggle with `--upgrade-strategy only-if-needed` to preserve Kaggle's CUDA PyTorch wheel).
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
  3. **Phase C (Frozen-plan val preprocessing & exact splits):** Stages the `41` inner-val scans, preprocesses them via `DefaultPreprocessor` using the frozen `nnUNetPlans.json` (asserting SHA-256 immutability of fingerprint & plans), and writes deterministic `splits_final.json` (`[{"train": 118, "val": 41}]`) so nnU-Net's default random 5-fold split is never used.

---

## 3. Kaggle T4 Feasibility Target, Budget & Pipeline-Comparison Disclosures
- **Hardware & resource targets:** Kaggle T4 (`15 GB` VRAM, `20 GB` `/kaggle/working`). Planning target: `-gpu_memory_target 12` (`<= 13.5 GB` preflight ceiling). Estimated working storage: **`2.5–4.5 GB`** (`< 5 MB` raw symlinks + `1.8–3.2 GB` preprocessed + `0.6–1.2 GB` checkpoints/predictions).
- **Live preflight before training:** Cell 5 (`run_nnunet_t4_preflight_probe_v2`) builds the exact frozen `3d_fullres` network on CUDA, runs AMP forward+backward+optimizer steps, and measures peak VRAM, step time, and extrapolated 50-epoch wall hours.
- **Reduced-budget development pilot (NOT standard nnU-Net or equivalent to Attention U-Net epochs):**
  - Trainer: `nnUNetTrainer_50epochs` = **`50` epochs × `250` iter/ep = `12,500` updates** (`batch_size` planned by nnU-Net, typically `2`, PolyLR over `50` epochs).
  - Standard nnU-Net v2 uses `1,000` epochs (`250,000` updates); M3E Attention U-Net completed `27` epochs × `118` = `3,186` updates (`batch_size=1`).
  - Resume policy: `nnUNetv2_train 501 3d_fullres 0 -tr nnUNetTrainer_50epochs --c` from `checkpoint_latest.pth`.
- **Unified native-space evaluation & pipeline disclosures:** Both `checkpoint_best.pth` (selected by nnU-Net's online EMA pseudo-Dice) and `checkpoint_final.pth` are predicted onto native space (`182×218×182`, `LAS`, verified against `*-seg.nii` affine/shape/orientation) and scored with CranioVision's exact `metrics_v2` (patient-averaged Macro-4, 4-state empty-case handling, NETC overlap vs within-scan/absent-scan FP, ET/RC empty-ref FP, all-4-zero FG). Differences in architecture, optimizer, LR schedule, DA, deep supervision, loss weighting, update budget, and checkpoint selection are disclosed as a **pipeline comparison**.
