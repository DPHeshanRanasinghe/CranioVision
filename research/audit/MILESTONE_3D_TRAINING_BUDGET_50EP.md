# Milestone 3D — Fold 0 `InstanceNorm3d` Max-50-Epoch Training-Budget & Early-Stopping Protocol

**Status:** Prepared & preflight-verified (NOT launched; `RUN_TRAINING = False`).  
**Notebook:** [milestone3d_fold0_instancenorm_50ep_kaggle.ipynb](file:///D:/2_ML%20PROJECTS/30.%20Brainstorm/CranioVision/research/training/milestone3d_fold0_instancenorm_50ep_kaggle.ipynb)  
**Run Identity:** `m3d_fold0_instancenorm_50ep` (fresh weights, strictly separate run directory; original M3A `m3a_fold0_pilot` and M3C `m3c_fold0_instancenorm_ablation` artifacts preserved read-only).

---

## 1. Experimental Framing & Preserved M3C Settings

1. **Longer Maximum Training Budget + Longer Cosine-Decay Horizon (Not Pure Duration-Only):**  
   Milestone 3D uses **50 epochs (5,900 updates) as a maximum** with `CosineAnnealingLR(T_max=50, eta_min=1e-6)` from fresh weights, coupled with early stopping on the existing patient-averaged validation Macro-4 Dice. Because increasing `T_max` from `10` to `50` also slows learning-rate decay during epochs 1–10 (e.g., epoch 5 LR `9.84e-5` vs. M3C's `6.58e-5`; epoch 10 LR `9.23e-5` vs. M3C's `3.42e-6`), **this is a coupled training-budget and cosine-horizon experiment — NOT a pure duration-only comparison**.
2. **Strictly Preserved M3C Settings (Zero Additional Changes Bundled):**  
   - Architecture: `baseline_full_instancenorm` (`4 -> 5` channels, `23,628,677` params, `0` `BatchNorm3d`, `26` replaced `InstanceNorm3d(affine=True, track_running_stats=False)` + `4` MONAI decoder merge `InstanceNorm3d(affine=False)`).
   - Data & Split: Approved Fold 0 manifest (`ce8c59dc...`; `23` train patients / `118` scans, `8` inner-val patients / `41` scans; **`8` outer-test patients / `41` scans strictly LOCKED**).
   - Training & Inference Recipe: `seed = 20260401`, `128³` patches, `batch_size = 1`, `grad_accum_steps = 1`, `AdamW(lr = 1e-4, weight_decay = 1e-4)`, `grad_clip_norm = 1.0`, `AMP`, `SoftmaxDiceCELossV2` (Dice+CE, `include_background_in_dice = False`, per-sample), `PatientBalancedScanSamplerV2` (`samples_per_epoch = None`), `val_every_n_epochs = 1`, conservative 3D augmentation, sliding-window inference (`128³`, `overlap = 0.5`, Gaussian blend, `sw_batch_size = 1`), zero threshold tuning, zero prediction masking.

---

## 2. Early-Stopping Specification & Checkpoint Persistence

> **Pragmatic Development Settings Disclaimer:** `patience = 10` validation checks and `min_delta = 0.002` on `primary_macro_4.dice_all.patient_averaged.mean` are **pragmatic development settings chosen to bound compute if validation plateaus — NOT validated optimal values**.

### 2.1 Precise Improvement / Reset Rule (Strictly Decoupled From `best.pt`)
- **Highest-score `best.pt` saving (`min_delta = 0.0`):** `best.pt` is saved whenever `val_score > best_selection_score` (strictly greater). It always preserves the highest observed validation Macro-4 Dice checkpoint, even when an epoch improves by `<= 0.002`.
- **Early-stopping tracker (`EarlyStoppingTrackerV2`, strictly separate from `best.pt`):**
  1. **First validation check:** Sets `reference_score = val_score`, `reference_epoch = epoch`, `no_improve_checks = 0`, `checks_completed = 1`.
  2. **Each subsequent validation check:** Tests the strict inequality
     $$\text{val\_score} > \text{reference\_score} + \text{min\_delta} \quad (\text{min\_delta} = 0.002).$$
     - If **True**: updates `reference_score = val_score`, `reference_epoch = epoch`, and resets `no_improve_checks = 0`.
     - If **False** (including small positive gains `0 < val_score - reference_score <= 0.002` that DO update `best.pt`!): keeps `reference_score` fixed (so gradual cumulative creep exceeding `+0.002` across several epochs still resets patience!) and increments `no_improve_checks += 1`.
  3. **Stop trigger:** Stops cleanly after saving epoch artifacts when `no_improve_checks >= 10` (`patience = 10` consecutive validation checks without exceeding `reference_score + 0.002`).

### 2.2 Checkpoint State Persistence, Fresh-Session Validated Recovery & Checkpoint Labeling
- **Persisted state in `checkpoints/last.pt` and `checkpoints/best.pt`:** `extra["early_stopping_state"]` persists `reference_score`, `reference_epoch`, `no_improve_checks`, `checks_completed`, `stopped`, `stop_epoch`, and `stop_reason`.
- **Fresh-Kaggle-session validated recovery (`stage_resumed_run_directory_v2` / `RESUME_FROM_RUN_DIR`):**
  - On Kaggle, a new session starts with an empty `/kaggle/working/m3d_fold0_instancenorm_50ep` while Session 1's output is attached read-only under `/kaggle/input/...`. Resuming from a bare `last.pt` path alone would omit the prior `best.pt` and `best_val_summary.json` if subsequent epochs never exceed the prior best.
  - Therefore, cross-session resume MUST provide the **complete prior run directory** via `RESUME_FROM_RUN_DIR` (passing a bare external `resume_from` without a local `best.pt` is rejected explicitly).
  - Before copying a single byte, `stage_resumed_run_directory_v2` validates:
    1. All required source files exist (`checkpoints/best.pt`, `checkpoints/last.pt`, `best_val_summary.json`, `epoch_history.json`, `run_metadata.json`).
    2. Exact parity of `run_id`, `manifest_structure_sha256`, model architecture/normalization, training config, fixed `max_epochs = 50` / `T_max = 50` schedule, internal `best_epoch`/`best_selection_score` consistency, and persisted `early_stopping_state`.
    3. Zero conflicting core artifacts in `dest_run_dir` (refuses to overwrite another experiment or newer session).
  - Atomically copies `best.pt`, `last.pt`, `best_val_summary.json`, `epoch_history.json`, `run_metadata.json`, and optional prior summaries/reports into the fresh writable `dest_run_dir`, cryptographically verifies every copied file's byte size and SHA-256, confirms the attached read-only source remains byte-identical, writes `resume_staging_verification.json`, and resumes cleanly without resetting best score, optimizer, scheduler, RNG, sampler, or early-stopping patience state.
  - Resuming an already-early-stopped source stages all required checkpoints/summaries cleanly, detects `stopper.stopped == True` (`already_completed = True`), executes `0` additional epochs, and preserves the original `best.pt`, `last.pt`, `epochs_completed`, and `stop_reason`.
- **Accurate checkpoint naming & run status:**
  - Reaches epoch 50 (`50/50`): `run_status = "completed"`, `stop_reason = "reached_max_epochs"`, `last.pt` labeled **`final_epoch`** (`final_val_summary.json`).
  - Stops early before epoch 50 (`K/50`): `run_status = "completed_early_stopped"`, `stop_reason = "early_stopping_patience_reached..."`, `last.pt` labeled **`last_completed_checkpoint`** (`last_completed_val_summary.json`, NOT called epoch-50 final).
  - Interrupted / session-capped before stopping (`K/50`): `run_status = "interrupted_partial"`, `stop_reason = "session_epoch_cap_reached..."`, `last.pt` labeled **`interrupted_partial_last_completed_checkpoint`**.

---

## 3. Predeclared Diagnostics & Interpretation Rules

> **Critical Evaluation Rule:** **Do NOT treat an improved patient-averaged Macro-4 Dice as resolution of all failures.** Macro-4 can rise from `WT`/`RC` gains even while `NETC` remains collapsed or `ET`/`RC` empty-reference false positives worsen.

Every completed or early-stopped run reports **best checkpoint** and **`last.pt` (`final_epoch` or `last_completed_checkpoint`) separately**, alongside actual `epochs_completed` and `stop_reason`:
1. **Primary Macro-4 Dice (Patient-Avg, All & Present-Ref) and HD95 Defined:** continuous delta (`M3D - M3C`; M3C reference `0.5049` All / `0.6018` Present-Ref). Numeric references such as Macro-4 `0.58` and NETC `0.10` are **exploratory goals only — NOT validated standards**.
2. **`NETC` Present-Reference Spatial-Overlap Audit:** reports `NETC` present-reference Dice, total spatial overlap TP voxels (`confusion_5x5[1][1]`), scans with nonzero spatial overlap (`ref > 0` and `TP > 0`), missed empty-prediction scans (`ref > 0` and `pred == 0`), and disjoint both-present scans (`ref > 0`, `pred > 0`, `TP == 0`). **Nonempty prediction presence is never called lesion detection.**
3. **`ET` & `RC` Empty-Reference False Positives:** continuous deltas in affected scan counts, total FP voxels (`M3C`: `ET = 20,660` across `8/9` scans; `RC = 21,074` across `5/5` scans), and empty-ref specificity.
4. **Patient-Level & Operational All-Four-Zero Diagnostics:** per-patient Macro-4 deltas across all 8 Fold 0 patients, operational all-four-zero MRI voxel counts & affected scan counts (operational input mask, not a clinical brain mask), and pure-zero `128³` diagnostic probe (not a clinical metric).
5. **Scoped Negative-Outcome Rule:** If `NETC` spatial overlap remains poor after this run, conclude **only** that this tested max-50-epoch budget and recipe did not resolve `NETC` — do **not** claim that under-training has been ruled out.

---

## 4. Compute & Storage Estimate (Empirical M3C Tesla T4 Warm Epochs + Early-Stopping Scenarios)

Empirical timings from Milestone 3C on Kaggle **Tesla T4 (14.56 GB VRAM)** (`commit 27bff8e2`):
- Cold epoch 1: `train = 317.50 s`, `val = 723.22 s` (`1,040.72 s` = `17.35 min`).
- Warm epochs 2–10 (`n = 9`): mean `518.71 s/ep` (`57.89 s` train + `460.82 s` val); median `507.43 s/ep`.
- Setup + 1,000-file checksum verification + live preflight: `~4.0 min`.
- Post-training diagnostics (`evaluate_ablation_run_diagnostics_v2`): `~10.1 min` (`1x` if `best == last`) or **`~19.9 min` (`2x` if `best != last`, expected with early stopping or 50 epochs)**.

| Scenario (Kaggle Tesla T4, `val_every_n_epochs = 1`) | Updates | Mean Warm Basis (incl. Setup + `2x` Post-Eval) | Median Warm Basis (incl. Setup + `2x` Post-Eval) |
|---|---:|---:|---:|
| Early stop at **20 epochs** | `2,360` | **`3.43 h`** | `3.37 h` |
| Early stop at **25 epochs** | `2,950` | **`4.15 h`** | `4.07 h` |
| Early stop at **30 epochs** | `3,540` | **`4.87 h`** | `4.78 h` |
| Early stop at **35 epochs** | `4,130` | **`5.59 h`** | `5.48 h` |
| Early stop at **40 epochs** | `4,720` | **`6.31 h`** | `6.19 h` |
| **Maximum ceiling: 50 epochs** (`2x` post-eval) | **`5,900`** | **`7.75 h`** (`7.58 h` if `1x`) | **`7.59 h`** |
| Two-session split (`MAX_EPOCHS_THIS_SESSION = 25` × 2) | `2,950 + 2,950` | Session 1: `~3.81 h` | Session 2 (incl. cache rebuild + `2x` post-eval): `~4.15 h` |

- **Storage:** `~13.1 GB` ephemeral `/kaggle/temp/preproc_v2_cache`; `~0.65 GB` persistent output under `/kaggle/working/m3d_fold0_instancenorm_50ep`.
- **Single-session fit:** Even the full 50-epoch ceiling (`~7.75 h`) fits comfortably inside Kaggle's 12-hour **Save & Run All (Commit)** limit; early stopping with `patience = 10` will reduce compute proportionally if Macro-4 plateaus earlier.

---

## 5. Untested Improvement Candidates (Explicitly Excluded From Milestone 3D)

To preserve scientific attribution, **none** of the following changes are bundled into Milestone 3D. Each is tracked separately for potential future single-variable ablations on Fold 0 inner validation (outer test locked) if Milestone 3D leaves specific failure modes unresolved:

| # | Untested Candidate | Rationale | Verification Requirements Before Adoption |
|---|---|---|---|
| 1 | **Rare-class (`NETC`) loss weighting / Focal-Dice or Tversky loss** | `NETC` is the smallest, rarest sub-region (`0` spatial overlap in M3A/M3C under uniform 4-class soft-Dice + unweighted CE); explicit rare-class weighting or focal CE may increase gradient signal on `NETC` vs. `RC` boundaries. | Single-variable ablation vs. Milestone 3D best recipe on Fold 0 (fresh weights, separate run dir); must verify `NETC` present-ref overlap TP voxels & Dice improve **without** inflating `NETC`/`ET`/`RC` empty-ref FPs or degrading `WT`/`RC` Dice. |
| 2 | **`NETC`-stratified & empty-region hard-negative patch sampling** | Current `67%` foreground sampling weights all 4 classes equally per scan (`0.25` each) only when present; scans lacking `NETC` never supply `NETC` patches, while `33%` random patches may under-sample difficult background/ventricular regions driving `ET`/`RC` FPs. | Single-variable ablation with deterministic sampling-plan SHA-256 logging; verify `NETC` overlap gains alongside `ET`/`RC` empty-ref FP voxel reduction and operational all-four-zero stability across all 41 validation scans. |
| 3 | **Effective `batch_size >= 2` / `GroupNorm` vs. `InstanceNorm3d`** | At `batch_size = 1`, `InstanceNorm3d` decouples eval statistics from foreground-biased running stats, but gradient variance per step remains single-patch and `GroupNorm` / multi-patch gradient accumulation could stabilize optimization. | Capacity/VRAM check first (`batch_size = 2` vs. gradient accumulation on `128³`); single-variable Fold 0 comparison verifying per-patient stability, empty-ref FPs, and all-four-zero counts (distinguishing grad accumulation from true batch-level Dice). |
| 4 | **Optimizer & LR schedule variants (e.g., warmup + higher initial LR `3e-4`, or nnU-Net SGD+Nesterov + PolyLR)** | `AdamW(lr=1e-4)` with cosine decay may under-explore early feature representations or decay sub-optimally on small 3D medical cohorts compared with standard nnU-Net schedules. | Single-variable optimizer/LR ablation from fresh weights; must verify training stability (finite gradients, zero loss spikes), best vs. last-completed checkpoint gap, and full sub-region/FP trade-offs. |
| 5 | **Expanded 3D MRI augmentation (gamma, bias field, low-res simulation, elastic deformation)** | Current conservative flips/90° rotations/mild affine/intensity jitter may under-regularize against scanner/intensity heterogeneity seen in difficult patients (`02199`, `02103`). | Single-variable augmentation ablation; verify augmentation does not distort tiny `NETC`/`ET` masks (`< 500` voxels) via visual patch QA and Fold 0 inner-val small-lesion & patient-level metrics. |
| 6 | **Architecture upgrades (residual 3D encoder, deep supervision, nnU-Net-style PlainConv/ResEnc U-Net)** | Plain Attention U-Net without deep supervision may struggle to propagate gradients cleanly to tiny deep-core `NETC` structures. | Separate architecture milestone with full capacity/VRAM check, matched preprocessing/manifest/metrics, and multi-fold inner validation before any outer-test evaluation. |
