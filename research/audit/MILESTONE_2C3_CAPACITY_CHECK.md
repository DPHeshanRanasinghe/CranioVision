# Milestone 2C.3 — Full-Size Attention U-Net (`baseline_full`) Capacity Check

**Status:** Reusable v2 capacity-check module, automated tests, and clean Colab/Kaggle capacity notebook are implemented and verified locally. **The user's Colab Tesla T4 run passed full-size batch-size-1 training-step and sliding-window-batch-size-1 inference checks; its supplied evidence was reviewed on 2026-11-28 (Section 4.3). Batch size 2 and Kaggle execution remain unverified.**

**Scope Boundary:** This milestone measures hardware memory capacity, synchronized timing, and numerical/geometric integrity for **`baseline_full`** ONLY. **No baseline training, no cross-validation training, and no 30-step micro-overfit are launched or required.** Validation and test predictions are NEVER accessed.

---

## 1. Immutable Prior Colab Evidence & Dataset Provenance

### 1.1 Prior Colab `smoke_reduced` Evidence (Kept Strictly Immutable)
Milestone 2C.3 builds on the verified Colab `smoke_reduced` engineering smoke test recorded in `research/audit/MILESTONE_2C2_SMOKE_TEST.md` (Section 4.1):
- **Original private evidence file (read-only / ignored):** `outputs/audit/cloud_evidence/colab_smoke_reduced_7f0e8889_summary.json`
- **Immutable file SHA-256:** `3d3698a66f8c54788e5b8ec0b19d9504f2cc89d54731002c81139b6e5a2efbfb`
- **Pinned commit & combined source SHA-256:** `7f0e88893ee9187d8a4d193539f49ab844d4facf` / `d2f9223ae4de51b443471f6082f182b1f325f82916b80ec4d72c41905456eed1`
- **Observed Colab runtime:** Tesla T4 (`14.56 GiB` reported VRAM), Python `3.13.16`, PyTorch `2.14.1+cu130`, MONAI `1.6.2`, `smoke_reduced` (`1,467,913` params, `64^3`, AMP), all 5 enabled checks `PASS`, `428.68 MB` peak CUDA **allocated** memory (which does **not** prove `baseline_full` fits).
- **Historical provenance marker preserved:** The immutable JSON retains `PENDING_USER_KAGGLE_LINK` as originally produced at commit `7f0e8889`; it has **not** been modified.

### 1.2 User-Reported Dataset Download Source
- **User-reported Kaggle URL:** [nguyenthanhkhanh/brats2024-small-dataset](https://www.kaggle.com/datasets/nguyenthanhkhanh/brats2024-small-dataset/data)
- **Provenance qualification:** This URL is recorded as **user-reported provenance**. The remote dataset version and upstream BraTS release still require independent verification.
- **Pinned Fold 0 training examinations (2 patients, 2 scans, 10/10 SHA-256 checksums verified):**
  - `BraTS-GLI-02524-105` (patient `BraTS-GLI-02524`, Fold 0 `train`)
  - `BraTS-GLI-02205-101` (patient `BraTS-GLI-02205`, Fold 0 `train`)
  - Approved manifest: `data/splits/brats_gli_2024_5fold_patient_grouped_v1.json` (`manifest_structure_sha256`: `ce8c59dc4cd02e7c98eab9651c532a97939cbfb8ee3746f4afdc297ef926283f`).

---

## 2. Isolated v2 Deliverables

| Deliverable | Path | Purpose |
|---|---|---|
| Capacity-check module | `src/cranovision/training/capacity_check_v2.py` | Isolated `baseline_full` probes (`run_training_step_capacity_probe_v2`, `run_sliding_window_capacity_probe_v2`, gated `run_optional_bs2_capacity_probe_v2`), `release_gpu_memory_v2`, honest `OOM_FAILED` recording (zero silent architecture/patch-size changes), read-only `inspect_prior_colab_smoke_summary_v2`, and `evaluate_capacity_check_acceptance_v2`. |
| Capacity-check notebook | `research/training/milestone2c3_capacity_check_colab_kaggle.ipynb` | Clean (output-stripped) 17-cell notebook with Git-checkout-aware safe bootstrap (independent of `capacity_check_v2.py`, verifying `origin` remote, preserving dirty trees, rejecting non-Git conflicts, requiring kernel restart if checkout changes `HEAD` while modules are already imported), fresh-kernel/module guards, required explicit cloud commit pin, phase-by-phase GPU cleanup, `bs=1` -> `sw_batch_size=1` -> opt-in `bs=2`, and JSON summary saved outside Git. |
| Unit & integration tests | `tests/test_capacity_check_v2.py` | Tests legacy isolation, strict `baseline_full` contract (`23,628,677` params), immutable prior Colab evidence check, CPU proxy `bs=1` / image-only `sw=1` / gated `bs=2`, and simulated OOM recording without silent fallback. |
| Provenance & hygiene | `src/cranovision/training/runtime_checks_v2.py`, `.gitignore` | Added `capacity_check_v2.py` to `V2_PROVENANCE_SOURCE_FILES` (11 v2 modules fingerprinted) and added clean-source `.gitignore` exception for the Milestone 2C.3 notebook. |

---

## 3. Target `baseline_full` Capacity Protocol (No Silent Fallback)

| Phase | Target Config | Measured Quantities | Cleanup After Phase |
|---|---|---|---|
| **Phase 1 (Required)** | `baseline_full` (`in=4`, `out=5`, `channels=(32,64,128,256,512)`, `23,628,677` params), `patch_size=(128,128,128)`, `AMP=True`, **`batch_size=1`** | Forward/backward/AdamW step, finite non-zero gradients, non-zero parameter L2 update, **peak allocated MB**, **peak reserved MB**, **CUDA-synchronized step seconds**, honest `OOM_FAILED` if OOM | `del model, optimizer, scaler, tensors` + `gc.collect()` + `torch.cuda.empty_cache()` + post-cleanup allocated/reserved MB |
| **Phase 2 (Required)** | `baseline_full`, strictly **image-only** full-volume sliding-window on `BraTS-GLI-02524-105` (`seg` omitted), `roi_size=(128,128,128)`, **`sw_batch_size=1`**, `overlap=0.5`, Gaussian blend, `AMP=True` | `eval()` mode, 100% voxel coverage, exact restored native `182x218x182 LAS` NIfTI geometry (`affine_max_diff=0.0`), **peak allocated MB**, **peak reserved MB**, **CUDA-synchronized inference seconds**, honest `OOM_FAILED` if OOM | `del model, infer_res` + `gc.collect()` + `torch.cuda.empty_cache()` + post-cleanup allocated/reserved MB |
| **Phase 3 (Explicit Opt-In)** | `baseline_full`, `patch_size=(128,128,128)`, `AMP=True`, **`batch_size=2`** (`ENABLE_BATCH_SIZE_2 = False` by default; gated behind Phase 1 `PASSED`) | Same training-step metrics + honest `OOM_FAILED` if OOM; `SKIPPED` when disabled or `SKIPPED_BS1_FAILED` if Phase 1 failed | Same aggressive cleanup |

---

## 4. Local and Cloud Verification

### 4.1 Exact Local Verification Results (`ml_env_fixed`)
- **Automated pytest suite:** `pytest tests/test_capacity_check_v2.py tests/test_smoke_test_v2.py -v` -> **19 / 19 PASSED** (`5` new Milestone 2C.3 tests + `14` Milestone 2C.2 tests; `169.41 s`).
- **Immutable Colab evidence check:** Verified `outputs/audit/cloud_evidence/colab_smoke_reduced_7f0e8889_summary.json` SHA-256 matches `3d3698a66f8c54788e5b8ec0b19d9504f2cc89d54731002c81139b6e5a2efbfb` and `PENDING_USER_KAGGLE_LINK` marker remains preserved untouched.
- **Fresh-kernel local GPU execution of `milestone2c3_capacity_check_colab_kaggle.ipynb`** (executed into ignored `outputs/capacity_check_v2/capacity_check_executed_local_fresh_kernel.ipynb` on `Windows-10`, Python `3.11.14`, `torch 2.5.1` CUDA `11.8`, `monai 1.5.2`, `NVIDIA GeForce GTX 1650 with Max-Q Design`, `4.0 GB` VRAM, seed `20260401`, total wall time `55.64 s`):
  - **Pre-flight validation:** Approved manifest SHA-256, 2 Fold 0 train examinations (`BraTS-GLI-02524-105`, `BraTS-GLI-02205-101`), 10/10 exact SHA-256 checksum matches.
  - **Phase 1 (`train_step_bs1` — `baseline_full`, `23,628,677` params, `in=4`, `out=5`, `128^3`, AMP, `batch_size=1`):** **`PASSED`**
    - `loss=2.8324` (`dice=0.9798`, `ce=1.8526`), `118/118` trainable tensors got finite non-zero gradients (`total_grad_norm=1.975708`) and updated (`param_update_l2_norm=0.484903`).
    - Synchronized step time: **`7.5716 s`**
    - Peak CUDA allocated: **`2953.05 MB`** | Peak CUDA reserved: **`3890.00 MB`**
    - Post-cleanup CUDA allocated: **`0.00 MB`** | Post-cleanup CUDA reserved: **`4.00 MB`**
  - **Phase 2 (`sliding_window_infer_sw1` — `baseline_full`, image-only `BraTS-GLI-02524-105`, `roi=128^3`, `sw_batch_size=1`, AMP):** **`PASSED`**
    - `image_only_inference=True`, `eval_mode_enforced=True`, `8` windows (`2x2x2`), `min_voxel_coverage=1`, `max_voxel_coverage=8`.
    - Native NIfTI geometry verified: `[182, 218, 182] LAS`, `affine_max_diff=0.0`, `uint8` `{0, 1, 2, 3, 4}`.
    - Synchronized inference time: **`25.4101 s`**
    - Peak CUDA allocated: **`1504.69 MB`** | Peak CUDA reserved: **`1918.00 MB`**
    - Post-cleanup CUDA allocated: **`0.00 MB`** | Post-cleanup CUDA reserved: **`0.00 MB`**
  - **Phase 3 (`train_step_bs2`):** **`SKIPPED`** (`ENABLE_BATCH_SIZE_2 = False` default opt-in).
  - **Overall local verdict:** `overall_status = "PASS"` (`core_bs1_sw1_passed = True`, `all_enabled_passed = True`, `skipped_checks = ["train_step_bs2"]`).

### 4.2 Local vs. Cloud Verification Matrix

| Check | Local Workstation (`GTX 1650 Max-Q, 4.0 GB`, PyTorch `2.5.1+cu118`) | Cloud GPU (`Colab Tesla T4 / Kaggle GPU`) |
|---|---|---|
| Isolated capacity tests (`tests/test_capacity_check_v2.py`) + Milestone 2C.2 tests | **Verified locally (19/19 passed)** | Optional |
| Immutable Colab `smoke_reduced` SHA-256 & `PENDING_USER_KAGGLE_LINK` check | **Verified locally (`3d3698a6...` exact match)** | Read-only reference metadata logged |
| `baseline_full` (`23.629 M`, `128^3`, AMP) `bs=1` training step & `sw_batch_size=1` inference | **Verified locally (`2953.05 MB` alloc / `3890.0 MB` reserved; `7.57 s` step, `25.41 s` SW)** | **Verified on Colab T4** in the supplied summary reviewed 2026-11-28 (Section 4.3). Kaggle execution remains unverified. |
| Optional `batch_size=2` (`128^3`, AMP) on `baseline_full` | Gating & honest OOM recording unit-tested locally (not run on 4 GB GPU) | **Awaiting explicit opt-in cloud run (`ENABLE_BATCH_SIZE_2 = True`) after `bs=1` passes — NOT YET RUN** |

---

### 4.3 User-Run Colab Capacity Evidence (Reviewed 2026-11-28)

The supplied `capacity_check_summary.json` was checked independently against
the pinned code, approved manifest, ten examination-file hashes, acceptance
flags, parameter counts, loss arithmetic, coverage, and restored geometry.
The original JSON is preserved privately and unchanged under ignored
`outputs/audit/cloud_evidence/colab_capacity_baseline_full_bb994f07_summary.json`.

- Summary SHA-256: `69f63548e265a134ccea23424faaae837bda3d0103016a782d1975419f9f9ca7`.
- Code commit: `bb994f07fb7b943a1a30f84f7432421342900732`, clean cloud checkout.
- Combined source SHA-256: `99cda1f6e07d9618d7f068a993ff8e1e02f4b407a841f06d88f45dbe7f091162`.
- Environment: Colab Tesla T4, 14.56 GiB reported VRAM, Python 3.13.16,
  PyTorch 2.14.1+cu130, MONAI 1.6.2, nibabel 5.4.2, NumPy 2.4.6, SciPy 1.16.3.
- Overall capacity verdict: **PASS**; no failed or OOM checks.
- Data: the same two approved Fold 0 training examinations, ten matching file
  hashes, and manifest structure hash `ce8c59dc4cd02e7c98eab9651c532a97939cbfb8ee3746f4afdc297ef926283f`.
- Required training probe: full-size 23,628,677-parameter Attention U-Net,
  four inputs/five outputs, `128^3` patch, batch size 1, AMP enabled.
  All 118 trainable parameter tensors received finite gradients and updated;
  loss was 2.83207655. One synchronized step took 2.5239 s.
- Training peak allocated memory: 2949.05 MiB; peak reserved memory: 3934.00 MiB.
  After cleanup: 0.00 MiB allocated, 4.00 MiB reserved.
- Required inference probe: fresh full-size model, strictly image-only,
  `128^3` windows, sliding-window batch size 1, Gaussian blending, overlap 0.5.
  Eight windows covered every voxel. Serialized output restored the original
  `182 x 218 x 182` LAS grid with affine maximum difference 0 and labels 0..4.
- Synchronized inference phase: 4.1685 s, including the surrounding case
  processing; the nested sliding-window function reported 3.044 s.
  Peak allocated/reserved memory: 1504.69/1918.00 MiB; both zero after cleanup.
- Optional batch size 2: **SKIPPED**, not a measured success or failure.
- Interactive wall-clock duration: 552.04 s, including pauses between cells;
  this is not a training-speed benchmark.

These measurements establish that the specified one-step training and
full-volume inference configurations fit this Colab session. They do not
establish sustained throughput, long-run stability, baseline segmentation
accuracy, or a safe batch size of 2. The next development pilot can start with
batch size 1, AMP, `128^3` patches, and sliding-window batch size 1. It still
requires a reviewed training runner, full-cohort identity checks, persistent
checkpoints, and validation restricted to the approved inner holdout.

## 5. Exact Cloud Run Instructions (Colab / Kaggle)

1. **Open the notebook in a GPU runtime:**
   - **Google Colab:** Open `research/training/milestone2c3_capacity_check_colab_kaggle.ipynb` from `develop` at the pinned Milestone 2C.3 commit SHA and choose **Runtime → Change runtime type → T4 GPU**.
   - **Kaggle:** Import `research/training/milestone2c3_capacity_check_colab_kaggle.ipynb`, enable **Accelerator → GPU T4 x2 / P100**, and turn **Internet ON**.
2. **Set the exact commit pin in Cell 1 (REQUIRED on cloud):**
   ```python
   PINNED_COMMIT_SHA = "<Milestone 2C.3 commit SHA reported on delivery>"
   ```
   Do **not** embed GitHub or Kaggle tokens.
3. **Supply the 2 Fold 0 training examinations privately (never publicly):**
   - **Colab private ZIP upload (already verified in M2C.2):** Upload `cranio_smoke_2cases.zip` to `/content/cranio_smoke_2cases.zip` and set `PRIVATE_ARCHIVE_PATH = "/content/cranio_smoke_2cases.zip"` in **Cell 3**.
   - **Existing private folder (Drive / private Kaggle dataset):** Set `DATA_DIR_OVERRIDE = "<path-to-folder>"` in **Cell 3**.
4. **Run in a fresh kernel (**Restart → Run All**):**
   - First pass: keep `ENABLE_BATCH_SIZE_2 = False` in Cell 4 to verify `baseline_full` `batch_size=1` training step and `sw_batch_size=1` full-volume inference cleanly.
   - Optional second pass (ONLY if `batch_size=1` passes): restart kernel, set `ENABLE_BATCH_SIZE_2 = True` in Cell 4, and re-run to measure `batch_size=2` (or record `OOM_FAILED` honestly).
5. **Download and archive `capacity_check_summary.json` outside Git:** Located in `/content/capacity_check_v2_outputs/capacity_check_summary.json` (Colab) or `/kaggle/working/capacity_check_v2_outputs/capacity_check_summary.json` (Kaggle). Never commit outputs, NIfTIs, or executed notebook outputs to Git.
