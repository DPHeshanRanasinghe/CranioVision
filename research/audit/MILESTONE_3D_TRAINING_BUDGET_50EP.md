# Milestone 3D — Fold 0 `InstanceNorm3d` 50-Epoch Training-Budget & Cosine-Horizon Experiment Protocol

**Status:** Prepared & preflight-verified (NOT launched; `RUN_TRAINING = False`).  
**Notebook:** [milestone3d_fold0_instancenorm_50ep_kaggle.ipynb](file:///D:/2_ML%20PROJECTS/30.%20Brainstorm/CranioVision/research/training/milestone3d_fold0_instancenorm_50ep_kaggle.ipynb)  
**Run Identity:** `m3d_fold0_instancenorm_50ep` (fresh weights, strictly separate run directory; original M3A `m3a_fold0_pilot` and M3C `m3c_fold0_instancenorm_ablation` artifacts preserved read-only).

---

## 1. Experimental Framing & Protocol Guardrails

1. **Longer Training-Budget + Longer Cosine-Decay Horizon (Not Pure Duration-Only):**  
   Milestone 3D increases the training budget from **10 epochs (`1,180` updates)** to a fixed maximum of **50 epochs (`5,900` updates)** with `CosineAnnealingLR(T_max=50, eta_min=1e-6)` from fresh weights. Because increasing `T_max` from `10` to `50` also slows learning-rate decay during epochs 1–10 (e.g., epoch 5 LR is `9.84e-5` vs. M3C's `6.58e-5`; epoch 10 LR is `9.23e-5` vs. M3C's `3.42e-6`), **this is a coupled training-budget and cosine-horizon experiment — NOT a pure duration-only comparison**.
2. **Preserved Settings (Identical to Milestone 3C):**  
   - Architecture: `baseline_full_instancenorm` (`4 -> 5` channels, `23,628,677` params, `0` `BatchNorm3d`, `26` replaced `InstanceNorm3d(affine=True, track_running_stats=False)` + `4` MONAI decoder merge `InstanceNorm3d(affine=False)`).
   - Data & Split: Approved Fold 0 manifest (`ce8c59dc...`; `23` train patients / `118` scans, `8` inner-val patients / `41` scans; **`8` outer-test patients / `41` scans strictly LOCKED**).
   - Recipe: `seed = 20260401`, `128³` patches, `batch_size = 1`, `grad_accum_steps = 1`, `AdamW(lr = 1e-4, weight_decay = 1e-4)`, `grad_clip_norm = 1.0`, `AMP`, `SoftmaxDiceCELossV2` (Dice+CE, `include_background_in_dice = False`, per-sample), `PatientBalancedScanSamplerV2` (`samples_per_epoch = None`), `val_every_n_epochs = 1`, conservative 3D augmentation, sliding-window inference (`128³`, `overlap = 0.5`, Gaussian blend, `sw_batch_size = 1`), zero threshold tuning, zero prediction masking.
3. **NETC Spatial-Overlap Evaluation (Replacing `both_present` Presence Counts):**  
   Nonempty `NETC` prediction presence (`both_present`) is **not** lesion detection because predicted and reference masks can be spatially disjoint (as measured in M3A local reproduction, where all `3` `both_present` NETC scans had `0` spatial overlap TP voxels and `Dice = 0.0`). Milestone 3D reports:
   - `NETC` present-reference Dice (patient-averaged and scan-level),
   - `NETC` total spatial overlap (TP) voxels (`confusion_5x5[1][1]`),
   - Scans with **nonzero spatial overlap** (`ref > 0` and `TP > 0`),
   - **Missed-reference scans** (`ref > 0` and `pred == 0`) AND **disjoint both-present scans** (`ref > 0`, `pred > 0`, `TP == 0`), plus empty-reference `NETC` FP voxels.
4. **Exploratory Goals vs. Predeclared Continuous Comparisons:**  
   Numeric references such as patient-averaged Macro-4 Dice `0.58` and `NETC` present-reference Dice `0.10` are **exploratory goals only — NOT validated clinical or benchmark standards**. Primary analysis reports continuous deltas (`M3D - M3C`) and trade-offs across:
   - **Best checkpoint** and **final checkpoint** separately (with explicit `interrupted_partial` labeling whenever `epochs_completed < 50`),
   - Primary Macro-4 Dice (All & Present-Ref) and HD95 Defined,
   - Full per-region metrics (`ET, TC, WT, RC, NETC, SNFH`) + `NETC` spatial overlap,
   - `ET` and `RC` empty-reference FP scans, voxel counts, and empty-reference specificity,
   - Patient-level Macro-4 changes across all 8 Fold 0 inner-validation patients,
   - Operational all-four-zero MRI foreground voxel counts & affected scan counts (explicitly operational input mask, not a clinical brain mask), and pure-zero `128³` diagnostic probe (explicitly non-clinical).
5. **Scoped Negative-Outcome Rule:**  
   If `NETC` spatial overlap remains poor after 50 epochs, conclude **only** that this tested 50-epoch budget and recipe did not resolve `NETC` — do **not** claim that under-training has been ruled out.

---

## 2. Runtime & Storage Estimate (Empirical M3C Tesla T4 Warm Epochs + Live Preflight)

Empirical timings measured directly from Milestone 3C on Kaggle **Tesla T4 (14.56 GB VRAM)** (`commit 27bff8e2`):
- **Cold Epoch 1** (disk cache population + first pass): `train = 317.50 s`, `val = 723.22 s`, total `1,040.72 s` (`17.35 min`).
- **Warm Epochs 2–10 (`n = 9`):**
  - Mean: `train = 57.89 s`, `val = 460.82 s`, epoch total `518.71 s` (`8.65 min`).
  - Median: `train = 53.50 s`, `val = 453.93 s`, epoch total `504.63 s` (`8.41 min`).
- **Post-Training Diagnostics (`evaluate_ablation_run_diagnostics_v2`):**
  - `1x` (if `best.pt == last.pt`): `~560.9 s` + `~45 s` audit/plot overhead ≈ **`10.1 min`**.
  - `2x` (expected over 50 epochs when `best.pt != last.pt`): `~1,121.8 s` + `~75 s` overhead ≈ **`20.0 min`**.
- **Setup, 200-scan checksum verification & live GPU preflight:** **`~4.0 min`**.

| Budget Component (50 Epochs / 5,900 Updates, `val_every_n_epochs = 1`) | Mean Warm Basis | Median Warm Basis |
|---|---:|---:|
| Training + Inner Validation (50 epochs) | `7.35 h` | `7.16 h` |
| Setup + Preflight + `1x` Post-Eval (`best == final`) | `7.58 h` | `7.39 h` |
| **Setup + Preflight + `2x` Post-Eval (`best != final`, expected)** | **`7.75 h`** | **`7.56 h`** |
| **Two-Session Split (`MAX_EPOCHS_THIS_SESSION = 25` × 2)** | Session 1: `~3.82 h` | Session 2 (incl. cache rebuild + `2x` post-eval): `~4.15 h` |

- **Storage Estimate:** `~13.1 GB` ephemeral `/kaggle/temp/preproc_v2_cache` SSD cache; `~0.65 GB` persistent output under `/kaggle/working/m3d_fold0_instancenorm_50ep` (two `270.4 MB` checkpoints `best.pt` & `last.pt`, 41–82 compressed native `.nii.gz` predictions, JSON reports, and figures).
- **Why Both M3C Warm Timings and Live GPU Preflight Are Shown:** Raw 2-step preflight includes cold CUDA/cuDNN kernel warmup (`M3C` raw preflight projected `2.69 h` for 10 epochs vs. `1.59 h` actual). The notebook reports both the empirical M3C warm-epoch projection (scaled by live `val_sec_per_scan` on non-T4 GPUs) and the raw live GPU preflight VRAM/timing probe.

---

## 3. Kaggle Execution & Epoch-Boundary Resume Checklist

1. **Attach datasets:**
   - Required: `nguyenthanhkhanh/brats2024-small-dataset` (`/kaggle/input/datasets/nguyenthanhkhanh/brats2024-small-dataset/BraTS2024_small_dataset`).
   - Optional (read-only reference): your versioned Kaggle Output Dataset containing `m3c_fold0_instancenorm_ablation` (for automated M3D vs. M3C comparison in Cell 8).
2. **Enable hardware:** **Accelerator → GPU T4 x2 (or P100)**, **Internet → ON**.
3. **Pin exact commit:** Set `PINNED_COMMIT_SHA` in Cell 1 to the audited Milestone 3D commit SHA on `develop`.
4. **Interactive preflight first (`RUN_TRAINING = False`):** Run **Restart & Run All** through Cell 6 to verify all 1,000 cohort files, parity/LR-trajectory table, live GPU VRAM (`~4.0 GB` reserved on T4), and updated runtime estimate.
5. **Background commit run (`RUN_TRAINING = True`):**
   - **Single-session path (12h Kaggle Save & Run All Commit):** Leave `MAX_EPOCHS_THIS_SESSION = None`, set `RUN_TRAINING = True`, and click **Save Version → Save & Run All (Commit)** (`~7.6–7.8 h` expected on T4, comfortably inside Kaggle's 12h commit cap).
   - **Two-session resume path (recommended if interactive or slower GPU):** Set `MAX_EPOCHS_THIS_SESSION = 25` for Session 1 (`~3.8 h`), save/attach Session 1's output directory as a Kaggle input (or resume inside persistent directory), copy/point `RESUME_FROM_PATH` to `checkpoints/last.pt` under the **exact same `max_epochs = 50` / `T_max = 50` config**, and run Session 2 (`~4.2 h`) to complete epochs 26–50. Changing `max_epochs` on resume is automatically rejected.
6. **Preserving outputs:** Download or publish `/kaggle/working/m3d_fold0_instancenorm_50ep` as a private versioned Kaggle Output Dataset (never commit checkpoints or MRI previews to Git).
