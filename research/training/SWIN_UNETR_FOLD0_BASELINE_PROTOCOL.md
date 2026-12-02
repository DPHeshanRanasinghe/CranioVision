# Corrected Five-Class SwinUNETR Fold 0 Development Baseline Protocol

**Status:** Prepared and verified (`RUN_TRAINING = False`; GPU training NOT yet launched)  
**Scope:** Isolated Fold 0 development baseline on the fixed 200-case BraTS-GLI 2024 subset — **NOT** a final multi-fold benchmark.  
**Implementation:** [`swin_unetr_fold0_v2.py`](../../src/cranovision/training/swin_unetr_fold0_v2.py)  
**Kaggle Notebook:** [`swin_unetr_fold0_baseline_kaggle.ipynb`](swin_unetr_fold0_baseline_kaggle.ipynb)  
**Legacy Isolation:** Zero changes to legacy 4-class `src/cranovision/models/swin_unetr.py`, legacy app code, Attention U-Net (M3A–M3F) code/outputs, or completed nnU-Net v2 Fold 0 runs.

---

## 1. Dataset Decision & Provenance Distinction

Per [`DATASET_AUDIT_REPORT.md`](../audit/DATASET_AUDIT_REPORT.md) (Sections 6–7):

- **Fixed 200-case subset retained:** Kaggle mirror `nguyenthanhkhanh/brats2024-small-dataset` (v1), `39` shared-base-ID groups (`Duke: 173 scans / 33 groups`; `Missouri: 27 scans / 6 groups`). No dataset expansion or full archive download is performed.
- **Exact provenance boundary preserved:**
  - **Verified:** All `200/200` case IDs match unique rows marked `Train` in the official BraTS-GLI 2024 supplementary workbook (`syn64735496`).
  - **Unverified (deferred):** Equivalence of the mirrored MRI and segmentation voxel contents to the corrected official `v2` archive (`2024-06-17` label corrections on `10–15` cases) has **not** been independently established.
- **Approved Fold 0 patient-grouped internal split (unchanged):**
  - `train`: `23` base-ID groups / `118` scans
  - `val` (inner holdout): `8` base-ID groups / `41` scans (used for validation & checkpoint selection)
  - `test` (outer holdout): `8` base-ID groups / `41` scans (**STRICTLY LOCKED** — refused unconditionally in code)
- **Preserved development references:**
  - Completed 50-epoch nnU-Net v2 Fold 0 runs (`0.746137` original unseeded; `0.743308` Seed2026; `9` recurring empty-prediction ET misses across `5` base-ID groups) are preserved untouched; the 100-epoch nnU-Net experiment remains deferred.

---

## 2. Exact Pinned Architecture, Training & Memory-Saving Specification

| Component | Exact Baseline Setting |
|---|---|
| **Framework / Package Pin** | **`monai==1.5.2`** (`monai.networks.nets.SwinUNETR`), Python `>=3.10`, PyTorch CUDA |
| **Model Architecture** | Standard 3D `SwinUNETR` (`use_v2=False`, `spatial_dims=3`), `in_channels=4` (`t1n, t1c, t2w, t2f`), `out_channels=5` (raw labels `0=BG, 1=NETC, 2=SNFH, 3=ET, 4=RC`) |
| **Dimensions & Heads** | `feature_size=48`, `depths=(2, 2, 2, 2)`, `num_heads=(3, 6, 12, 24)`, `patch_size=2`, `window_size=7`, `mlp_ratio=4.0`, `qkv_bias=True`, `downsample="merging"` |
| **Exact Parameter Count** | **`62,192,039`** trainable parameters (`62.19M`); smoke/unit-test preset `swin_unetr_f24`: `15,705,671` (`15.71M`) |
| **Normalization Layers** | MONAI default `norm_name="instance"` -> **`26` non-affine `InstanceNorm3d`** (`affine=False, track_running_stats=False`) + **`20` `LayerNorm`** (in Swin blocks), `0` `BatchNorm3d` |
| **Dropout** | `drop_rate=0.0`, `attn_drop_rate=0.0`, `dropout_path_rate=0.0` |
| **Initialization & Seed** | **Fresh random weights ONLY** (`pretrained_weights=None`), explicit seed **`20260501`** (propagated to model init, patient-balanced sampler, patching, augmentation). Pretrained weights (`model_swinvit.pt`) and architectural variants (`use_v2=True`, etc.) are explicitly deferred to later experiments. |
| **Memory-Saving Settings** | **`use_checkpoint=True`** (gradient checkpointing in Swin blocks), **`use_amp=True`** (FP16 autocast + `GradScaler`), `batch_size=1`, `grad_accum_steps=1`, `sw_batch_size=1` |
| **Patch & Batch** | `128 × 128 × 128` patches (`divisible by 32`), `batch_size=1`, `grad_accum_steps=1` |
| **Loss** | Unweighted 5-class `SoftmaxDiceCELossV2` (`dice_weight=1.0`, `ce_weight=1.0`, `include_background_in_dice=False`, `dice_mode="per_sample"`, `ce_class_weights=None`) |
| **Optimizer & LR Schedule** | `AdamW(lr=1e-4, weight_decay=1e-4)`, `grad_clip_norm=1.0`, `CosineAnnealingLR(T_max=50, eta_min=1e-6)` |
| **Update Budget & Horizon** | `118` optimizer updates/epoch, **`max_epochs=50`** (**`5,900` max optimizer updates**) |
| **Validation & Early Stopping** | Native-space 41-scan sliding-window val every **`2` epochs** (`val_every_n_epochs=2`, plus final epoch = max `25` checks); pragmatic dev early stopping `patience=5` checks (`10` epochs), `min_delta=0.002` on patient-averaged `primary_macro_4.dice_all` (strictly decoupled from highest-score `best.pt`) |
| **Checkpointing & Resume** | Crash-consistent epoch-boundary commit sequence: (1) on new best, atomic `best.pt` (with embedded `best_val_summary`) + `best_val_summary.json` FIRST; (2) atomic `last.pt` saved after **EVERY completed epoch** (`save_every=1`); (3) atomic `epoch_history.json`; (4) atomic `run_metadata.json` (also written at startup with `run_status="in_progress"`). Strict epoch-boundary recovery reconciles interruptions between writes without silently changing checkpoint selection. |
| **Inference & Native Restore** | Sliding window `128³`, `overlap=0.5`, `blend_mode="gaussian"`, `sw_batch_size=1`, NO test-time augmentation, restored to exact native NIfTI geometry before `metrics_v2`. |

---

## 3. Explicit Pipeline Comparison (vs. Attention U-Net and nnU-Net v2)

Comparing SwinUNETR against nnU-Net v2 is a **full pipeline comparison**, not an architecture-only ablation. Every shared invariant and difference is disclosed below and exported machine-readably in `protocol_and_pipeline_comparison.json`.

| Dimension | SwinUNETR Baseline (This Run) | Attention U-Net (M3D / M3E) | nnU-Net v2 (`3d_fullres`, 50ep & Seed2026) |
|---|---|---|---|
| **Cohort / Fold 0 Split / Labels / Eval Metrics** | **Identical** (`200` scans, `118/41/41 locked`, raw `0–4`, native `metrics_v2`) | **Identical** | **Identical** |
| **Framework** | `monai==1.5.2` + CranioVision v2 loop | Pure PyTorch + CranioVision v2 loop | `nnunetv2==2.6.4` |
| **Architecture & Params** | `SwinUNETR` (`62.19M` params; ViT + CNN) | Custom `AttentionUNet3D` (`23.63M` params) | `PlainConvUNet` (`31.18M` params; 6-stage CNN) |
| **Normalization** | `26` non-affine `InstanceNorm3d` + `20` `LayerNorm` | `26` affine `InstanceNorm3d` | `InstanceNorm3d(affine=True)` |
| **Gradient Checkpointing** | `use_checkpoint=True` | `False` | `False` |
| **Preprocessing** | CranioVision v2 (RAS, nonzero-MRI crop, nonzero z-score, pad `>=128³`) | **Identical** to SwinUNETR | nnU-Net `DefaultPreprocessor` (training-only plans, `NibabelIOWithReorient`, mask z-score) |
| **Patch / Batch Size** | `128³` / `bs=1` | `128³` / `bs=1` | `160×160×128` / `bs=2` |
| **Sampling** | `PatientBalancedScanSamplerV2` (`118`/ep, `67%` FG) | **Identical** to SwinUNETR | `nnUNetDataLoader` (`500` patches/ep, uniform case draw, `33%` FG) |
| **Augmentation** | CranioVision conservative 3D (`DEFAULT_AUGMENTATION_CONFIG_V2`) | **Identical** to SwinUNETR | nnU-Net full spatial/rotation/scaling/gamma/noise/mirroring |
| **Loss & Deep Supervision** | Unweighted `SoftmaxDiceCELossV2`, no DS | M3D: **Identical**; M3E: `ce_class_weights=(1,5,1,1,1)` | `DC_and_CE_loss` + 4-scale deep supervision |
| **Optimizer & Schedule** | `AdamW(1e-4, wd=1e-4)`, `CosineAnnealingLR(T_max=50)` | **Identical** to SwinUNETR | `SGD(0.01, Nesterov 0.99, wd=3e-5)`, `PolyLR(50ep)` |
| **Update Budget** | `118`/ep, max `5,900` (with early stopping) | `118`/ep, max `5,900` (with early stopping) | `250`/ep, `12,500` fixed (no early stopping) |
| **Validation Cadence** | Every `2` epochs (`patience=5` checks = `10` epochs) | Every `1` epoch (`patience=10` checks = `10` epochs) | Patch-level EMA pseudo-Dice every epoch |
| **Inference & TTA** | `128³` Gaussian SW (`overlap=0.5`), **no TTA** | **Identical** to SwinUNETR | `160×160×128` Gaussian SW (`step=0.5`), **8-fold mirror TTA** |
| **Seed** | Explicit `20260501` | Explicit `20260401` | Original: unseeded; Seed2026: explicit `2026` |

---

## 4. Preflight, Evaluation & Recovery Plan

### Bounded T4 Preflight (Run BEFORE Enabling Training)
- `run_swin_unetr_t4_preflight_v2()` runs `1` warmup + `3` timed steps on `(1, 4, 128, 128, 128)` using the **actual** `SwinUNETR(feature_size=48, use_checkpoint=True)`, `SoftmaxDiceCELossV2`, FP16 AMP autocast + `GradScaler`, backward pass, gradient clipping, and `AdamW.step()`, plus a `2`-scan real inner-validation sliding-window probe.
- Separately records:
  1. **Measured model-step latency & peak VRAM** (allocated/reserved MB + T4 headroom),
  2. **Measured 2-scan validation latency & peak val VRAM**,
  3. **Rough non-guaranteed end-to-end runtime & storage extrapolation**.

### Native-Space Evaluation Plan (`best.pt` and `last.pt`)
- Evaluates BOTH `checkpoints/best.pt` and `checkpoints/last.pt` on the `41` inner-validation scans ONLY (`partition="val"` enforced; skips duplicate inference if tensor fingerprints are identical).
- Reports:
  - Patient-averaged (primary, with 95% patient-clustered bootstrap CI) and scan-level (secondary) **Macro-4 All-State** and **Macro-4 Present-Ref** Dice,
  - Per-region (`ET, TC, WT, RC` primary; `NETC, SNFH` auxiliary) Dice, **defined-only HD95** (explicitly labeled with contributing scan/patient counts and excluded FN/FP/both-empty counts), and **penalized HD95 (`337 mm`)** separately,
  - **ET and NETC miss audit** (empty-prediction FN case lists, patient-group counts, and NETC spatial-overlap vs. disjoint-prediction counts),
  - **Empty-reference false positives** per region plus **all-4-zero-MRI foreground voxel audit** across all `41` inner-val scans,
  - **Patient-level results** across all `8` Fold 0 inner-val base-ID groups.

### Rough Kaggle T4 Compute & Storage Estimate (NOT Guaranteed)
- Based on prior Kaggle Tesla T4 (`15 GB`) empirical timings for Attention U-Net (`23.6M` params: `~54–58 s/train epoch`, `~7.6 min/41-scan val check`) and the `~2.6×` parameter/compute footprint of `SwinUNETR(feature_size=48, use_checkpoint=True)` (`62.2M` params):
  - **Measured T4 preflight required first** to confirm exact VRAM & latency on your live Kaggle T4 instance.
  - **Rough estimate per train epoch (`118` updates):** `~2–4 min` (`~1.7–3.3 h` across `50` epochs).
  - **Rough estimate per 41-scan validation check (`sw_overlap=0.5`):** `~10–15 min` (`25` checks over `50` epochs = `~4.2–6.3 h`; if early stopping triggers around epochs `20–35`, validation drops to `~1.7–4.4 h`).
  - **Rough total end-to-end (cold cache + train + val + best/last eval):** `~6–10.5 h` for full `50` epochs (`~3.5–7 h` if early stopping triggers earlier). **Not guaranteed**; multi-session resume is built in via per-epoch `last.pt`.
  - **Storage:** `~712 MB` per full checkpoint (`model + AdamW m,v`), `~1.45 GB` for `best.pt + last.pt`, plus `~13.5 GB` temporary preprocessed disk cache (`159` scans) in `/kaggle/working/cache/` (clearable after run).

### Fresh-Session Multi-Session Recovery Procedure (Abrupt-Interruption Safe)
Because `run_metadata.json` is persisted atomically at startup and after **every completed epoch**, and on new-best epochs `best.pt` is written **before** `last.pt` records the new best epoch, recovery works after both clean session caps and abrupt Kaggle timeouts/exceptions:
1. Save the interrupted session's output (`outputs/swin_unetr_fold0_baseline/`) as a Kaggle Output Dataset and attach it to a new notebook session (keeping `nguyenthanhkhanh/brats2024-small-dataset` attached as well).
2. In Cell 1, set `RESUME_FROM_PRIOR_RUN_DIR = "/kaggle/input/<prior-output-dataset>/outputs/swin_unetr_fold0_baseline"` and `RUN_TRAINING = True`. Pin the reviewed recovery-compatible code commit; normally this is the original pin, but a validation-only bug fix may use a newer pin while preserving the architecture, training configuration, seed, and frozen split.
3. `stage_swin_unetr_resumed_run_dir_v2()` validates run ID, MONAI pin, architecture, seed, manifest SHA-256, and checkpoint hashes without mutating the read-only input directory, deterministically reconciles any interruption between `best.pt`, `best_val_summary.json`, `last.pt`, `epoch_history.json`, and `run_metadata.json` into the fresh writable `/kaggle/working/outputs/swin_unetr_fold0_baseline` (including epochs before the first validation check, when `best.pt` does not exist yet), strictly refuses any unrecoverable `best_epoch` inconsistency rather than silently altering selection, and resumes cleanly from `completed_epoch + 1` with verified next-epoch sampling-plan parity.

### First-Validation Failure Correction (2026-12-03)
The initial Kaggle training run saved epoch 1, then failed during epoch 2 native validation: the raw-MRI audit passed unsupported `require_seg` and the dataset root to `resolve_case_paths_v2`. The corrected call uses `require_label=False` and `data_dir / case_id`. Synthetic runner tests now execute this disk audit instead of bypassing it; a dedicated regression verifies exact all-four-zero MRI and predicted-foreground counts using real temporary NIfTIs, including a missing raw segmentation. Resume from the saved epoch-1 `last.pt`: incomplete epoch-2 work is replayed. Preserve the failed run's artifacts and record both code pins; this correction changes no model, optimizer, loss, seed, split, or checkpoint-selection rule.
