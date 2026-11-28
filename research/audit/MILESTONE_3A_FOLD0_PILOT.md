# Milestone 3A — Fold 0 Attention U-Net Development Pilot

**Status:** Reusable v2 pilot training module, tracked 200-scan audited cohort checksum table, focused unit/integration tests, and clean Colab/Kaggle pilot notebook are implemented and verified locally. **No multi-epoch training has been launched (`RUN_TRAINING = False` by default); cloud execution on Colab/Kaggle awaits user review.**

**Scope & Scientific Framing:** This is a **Fold 0 development pilot — NOT a final benchmark**. Outer-test predictions (`8` patients / `41` scans) remain **strictly locked** and are never accessed or tuned against.

---

## 1. Approved Manifest & Audited Cohort Verification

- **Approved manifest (unchanged):** `data/splits/brats_gli_2024_5fold_patient_grouped_v1.json` (`manifest_structure_sha256 = ce8c59dc4cd02e7c98eab9651c532a97939cbfb8ee3746f4afdc297ef926283f`)
  - **Fold 0 Train:** `23` patients / `118` scans
  - **Fold 0 Inner Validation (checkpoint selection only):** `8` patients / `41` scans
  - **Fold 0 Outer Test:** `8` patients / `41` scans (**LOCKED** — zero loaders, predictions, or tuning)
- **Tracked non-PHI cohort verification table:** `data/splits/brats_gli_2024_cohort_checksums_v1.json` (`200` audited cases, `39` patients, `cohort_checksums_sha256 = 64c2ecea4bfef71f3cb321cb7fa439abe2a968fe954f94c2dc52813f534cd451`).
- **Dataset access modes (credentials in platform secrets ONLY; data kept outside Git):**
  - **Direct Kaggle download (`DATA_SOURCE_MODE = "kaggle"`):** Downloads `nguyenthanhkhanh/brats2024-small-dataset` using Colab Secrets / Kaggle Secrets / `~/.kaggle/kaggle.json`, records Kaggle dataset version metadata, and verifies every case against `brats_gli_2024_cohort_checksums_v1.json` (exact `t1c_sha256` & `seg_sha256` on `.nii`, or exact `182x218x182 LAS 1mm` + exact `0..4` label voxel counts on `.nii.gz`) BEFORE training starts.
  - **Existing dataset folder (`DATA_SOURCE_MODE = "existing_folder"`):** Uses local `data/raw/BraTS2024_small_dataset`, mounted Drive, or Kaggle input dataset and runs the identical 200-scan cohort verification.

---

## 2. Explicit Training Hyperparameter Contract (`Fold0PilotConfigV2`)

| Component | Setting | Notes |
|---|---|---|
| **Architecture** | `baseline_full` 3D Attention U-Net (`in=4`, `out=5`, `channels=(32, 64, 128, 256, 512)`, `strides=(2, 2, 2, 2)`, `dropout=0.1`, `23,628,677` params) | Fresh weights; never relies on legacy 4-class factory defaults |
| **Input & Patch** | `t1n, t1c, t2w, t2f`; `patch_size=(128, 128, 128)`; `batch_size=1`; `grad_accum_steps=1` | Verified on Colab T4 in Milestone 2C.3 (`2949 MiB` alloc / `3934 MiB` reserved) |
| **Precision & Seed** | `use_amp=True` (`GradScaler`); `seed=20260401` | Deterministic seeding across Python, NumPy, PyTorch, DataLoader workers |
| **Pilot Budget** | `max_epochs=10` (configurable); `samples_per_epoch=118`; `val_every_n_epochs=1` | Gated behind **`RUN_TRAINING = False`** (explicit opt-in) |
| **Optimizer & LR** | `AdamW(lr=1e-4, weight_decay=1e-4)`, `grad_clip_norm=1.0`, `CosineAnnealingLR(T_max=max_epochs, eta_min=1e-6)` | Logged per epoch in `epoch_history.json` |
| **Preprocessing & Cache** | `preprocessing_v2` (image-only foreground crop, per-modality foreground z-score, native geometry metadata); `cache_mode="disk"` | Caches ONLY deterministic `.v2.npz` preprocessing on fast runtime-local SSD; stochastic ops run dynamically |
| **Sampling & Augmentation** | `PatientBalancedScanSamplerV2` (`1/23` per patient); `foreground_prob=0.67` with equal weights across `NETC/SNFH/ET/RC`; conservative synchronized v2 spatial + image-only intensity augmentation | Applied to `train` ONLY |
| **Loss** | `SoftmaxDiceCELossV2` (`include_background_in_dice=False`, `dice_weight=1.0`, `ce_weight=1.0`, `smooth=1e-5`) | Five-class softmax baseline |
| **Inner Validation** | Complete deterministic preprocessed volumes, `eval()` mode, sliding-window `roi=(128,128,128)`, `overlap=0.5`, Gaussian blend, `sw_batch_size=1`, restored to native `182x218x182 LAS` NIfTI before `metrics_v2` | Reports primary `ET/TC/WT/RC` + auxiliary `NETC/SNFH`, patient-averaged & scan-level summaries, and empty-reference strata |
| **Best Checkpoint Selection** | Strictly patient-averaged `primary_macro_4.dice_all` on inner holdout (`8` patients / `41` scans) | Never tuned against outer test |

---

## 3. Persistent Storage & Epoch-Boundary Resume Contract

- **Saved privately outside Git (`PERSISTENT_RUN_DIR`, e.g., Google Drive on Colab):**
  - `checkpoints/last.pt` (atomic write at end of every completed epoch)
  - `checkpoints/best.pt` (atomic write whenever inner-val patient-averaged `primary_macro_4.dice_all` improves)
  - `run_metadata.json`, `epoch_history.json`, `best_val_summary.json`, `preflight_benchmark.json`, `figures/*.png`
- **State preserved at epoch boundary:** `model`, `optimizer`, `scheduler`, `GradScaler`, `step`, `epoch`, `next_epoch`, Python/NumPy/PyTorch CPU+CUDA RNG state, `PatientBalancedScanSamplerV2` state (`next_epoch`), `next_epoch_sampling_plan_sha256`, `best_selection_score`, `best_epoch`, `history`, config, git/source provenance, and `manifest_structure_sha256`.
- **Partial-epoch interruption policy (explicit):** Checkpoints are written at **epoch boundaries only**. Interrupted partial-epoch work is discarded and restarts cleanly from the start of the epoch following the last completed checkpoint (`last.pt`).

---

## 4. Locally Verified Behavior vs. Cloud Execution Awaiting User

### 4.1 Exact Local Verification Results (`ml_env_fixed`)
- **Automated pytest suite:** `pytest tests/test_pilot_train_v2.py tests/test_capacity_check_v2.py tests/test_smoke_test_v2.py -v` -> **27 / 27 PASSED** (`6` new M3A tests + `7` M2C.3 tests + `14` M2C.2 tests; `245.62 s`).
- **Fresh-kernel local execution of `milestone3a_fold0_pilot_colab_kaggle.ipynb`** (`RUN_TRAINING = False`, executed into ignored `outputs/m3a_fold0_pilot/m3a_executed_local_fresh_kernel.ipynb` on `Windows-10`, Python `3.11.14`, `torch 2.5.1+cu118`, `monai 1.5.2`, GTX 1650 Max-Q `4.0 GB`):
  - **200-scan audited cohort verification:** `n_cases_checked = 200`, **`n_exact_sha256_matched = 200 / 200`**, Fold 0 exact `23/118` train, `8/41` inner-val, `8/41` locked outer-test.
  - **Local preflight benchmark (`2` train steps + `2` inner-val scans, `baseline_full`, `128^3`, `bs=1`, AMP, `sw_batch_size=1`; probe wall time `75.14 s`):**
    - `cold_loader_sec_per_step = 2.27 s`, `warm_loader_sec_per_step = 0.355 s`
    - `train_step_sec = 5.115 s` (`peak_allocated = 3135.18 MB`, `peak_reserved = 3916.0 MB`)
    - `val_sec_per_scan = 25.082 s` (`peak_allocated = 1597.41 MB`, `peak_reserved = 2052.0 MB`)
    - `post_cleanup_allocated_mb = 0.0 MB`, `post_cleanup_reserved_mb = 0.0 MB`
    - Measured `.v2.npz` cache entry size: `84.38 MB` -> projected 159-scan local SSD cache **`13.10 GB`**; projected `last.pt` + `best.pt` + plots persistent storage **`0.58 GB`** (`~270.4 MB` per checkpoint).
    - Local GTX 1650 10-epoch projection: `~284 min` (`4.73 hrs`); actual Colab T4 timing will be measured live in Cell 6 before the user enables `RUN_TRAINING = True`.
  - **Training gate confirmed:** Cell 7 exited cleanly without launching multi-epoch training (`RUN_TRAINING = False`).

### 4.2 Local vs. Cloud Verification Matrix

| Check | Local Status (`ml_env_fixed`, GTX 1650 Max-Q `4.0 GB`) | Cloud Status (`Colab T4 / Kaggle GPU`) |
|---|---|---|
| Milestone 3A focused tests (`tests/test_pilot_train_v2.py`) + M2C.3 / M2C.2 tests | **Verified locally (27 / 27 passed)** | Optional |
| 200-scan audited cohort verification (`brats_gli_2024_cohort_checksums_v1.json`) | **Verified locally (`200 / 200` exact SHA-256 matched)** | Runs automatically after Kaggle download in Cell 4 — **awaiting cloud run** |
| Direct Kaggle download via platform secrets & remote version capture | Helper implemented & credential-isolated | **Awaiting cloud run with Colab/Kaggle Secrets** |
| Epoch-boundary resume equivalence (next-epoch sampling plan + optimizer/scheduler/RNG) | **Verified locally** (`verify_epoch_boundary_resume_v2` + synthetic 2->3 epoch resume) | Exercised automatically on Colab resume |
| Preflight timing/storage/runtime benchmark (`baseline_full`, `128^3`, `bs=1`, `sw=1`) | **Verified locally** (`13.10 GB` cache / `0.58 GB` persistent ckpts; `75.14 s` probe) | Re-runs live on actual Colab T4 in Cell 6 — **awaiting cloud run** |
| Full Fold 0 10-epoch development pilot (`RUN_TRAINING = True`, 118 train / 41 inner-val scans) | **NOT run locally** | **Awaiting user review & opt-in cloud execution** |

---

## 5. Exact Cloud Instructions (Google Colab / Kaggle)

1. **Open the clean Milestone 3A notebook in a GPU runtime:**
   - **Colab:** Open `research/training/milestone3a_fold0_pilot_colab_kaggle.ipynb` at the exact Milestone 3A commit SHA and select **Runtime → Change runtime type → T4 GPU**.
   - **Kaggle:** Import `research/training/milestone3a_fold0_pilot_colab_kaggle.ipynb`, enable **Accelerator → GPU T4 x2 / P100**, and turn **Internet ON**.
2. **Pin the exact commit in Cell 1 (REQUIRED on cloud):** Set `PINNED_COMMIT_SHA = "<Milestone 3A commit SHA>"`.
3. **Configure Kaggle credentials in platform secrets ONLY (never in code):**
   - **Colab:** Open the left-sidebar **Secrets (key icon)** and add `KAGGLE_USERNAME` and `KAGGLE_KEY` (toggle notebook access ON), then set `DATA_SOURCE_MODE = "kaggle"` and `MOUNT_COLAB_DRIVE = True` in **Cell 3**.
   - **Kaggle:** Attach the dataset or set `DATA_DIR_OVERRIDE` with `DATA_SOURCE_MODE = "existing_folder"`.
4. **Run Cells 1–6 first with `RUN_TRAINING = False` (Restart → Run All):**
   - Confirm Cell 4 passes all 200 audited cohort verifications (and records the Kaggle dataset version).
   - Review Cell 6's measured T4 loader/step/validation timing, peak VRAM, estimated cache + checkpoint storage, and estimated 10-epoch wall time.
5. **Opt in to training ONLY after review:** Set `RUN_TRAINING = True` (and adjust `MAX_EPOCHS` if desired) in **Cell 5**, then run Cells 5–8. If Colab disconnects mid-epoch, reconnect, re-run Cells 1–7 (`auto_resume_last=True`), and training resumes cleanly from the last completed epoch in `PERSISTENT_RUN_DIR/checkpoints/last.pt`.
6. **Keep outputs private:** All checkpoints, summaries, and overlay figures stay inside `PERSISTENT_RUN_DIR` outside Git. Never commit executed notebook outputs or MRI previews.
