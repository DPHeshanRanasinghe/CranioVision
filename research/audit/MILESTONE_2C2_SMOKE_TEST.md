# Milestone 2C.2 — Notebook-Led End-to-End Engineering Smoke Test (Local / Colab / Kaggle)

**Status:** Local engineering tests and local GTX 1650 Max-Q GPU end-to-end verification **PASSED** (`smoke_reduced` preset). Cloud GPU execution (`baseline_full` on Colab / Kaggle `>=12 GB` VRAM) has **NOT** been run yet and remains for the user's cloud run.

**Scope Boundary:** This milestone prepares and verifies the isolated five-class engineering smoke test ONLY. **Full baseline or cross-validation training has NOT been launched.** Validation and test predictions are NEVER accessed.

---

## 1. Isolated v2 Deliverables

| Deliverable | Path | Purpose |
|---|---|---|
| Checkpoint save/load & resume verification | `src/cranovision/training/checkpoints_v2.py` | Atomic full-state checkpointing (`model`, `optimizer`, `scheduler`, optional `scaler`, `step`, `epoch`, Python/NumPy/PyTorch/CUDA RNG state, `PatientBalancedScanSamplerV2` state, config, git commit SHA, manifest SHA-256) + uninterrupted-vs-resumed equivalence verifier. |
| Image-only 5-class sliding-window inference | `src/cranovision/inference/sliding_window_v2.py` | Strictly image-only (`include_label=False`) `eval()`-mode full-volume sliding-window inference with 100% voxel coverage, Gaussian/constant overlap blending, `{0..4}` `uint8` output, native-space NIfTI geometry restoration, and strictly post-hoc reference scoring. |
| Reusable smoke-test orchestrator | `src/cranovision/training/smoke_test_v2.py` | Explicit 4-in / 5-out Attention U-Net presets (`smoke_reduced` vs. `baseline_full`), runtime/GPU/dependency reporting, safe private-archive extraction with path-traversal guards, Fold 0 train case & SHA-256 validator, single-batch checker, opt-in fixed-patch micro-overfit runner, and clearly separated prediction-vs-reference visualization helpers. |
| Unit & integration test suite | `tests/test_smoke_test_v2.py` | 10 focused tests covering legacy isolation, explicit 4-in/5-out contract, single-batch update, opt-in micro-overfit, checkpoint resume equivalence + manifest guard, sliding-window coverage/blending/`eval()`, strictly image-only native NIfTI restoration, zip-slip archive guard, and real Fold 0 train checksums + `val`/`test` rejection. |
| Colab / Kaggle / Local smoke notebook | `research/training/milestone2c2_smoke_test_colab_kaggle.ipynb` | Clean (output-stripped) 19-cell notebook driving the reusable v2 modules across Local, Google Colab, and Kaggle runtimes without embedded tokens or committed MRI outputs. |

Legacy four-class modules (`src/cranovision/config.py`, `src/cranovision/models/attention_unet.py`, `src/cranovision/training/trainer.py`, legacy splits/checkpoints/results) remain untouched.

---

## 2. Pinned Fold 0 Training Cases & Provenance

- **Approved manifest:** `data/splits/brats_gli_2024_5fold_patient_grouped_v1.json`
- **Manifest structure SHA-256:** `ce8c59dc4cd02e7c98eab9651c532a97939cbfb8ee3746f4afdc297ef926283f`
- **Partition restriction:** Fold `0`, `train` ONLY (`2` patients, `2` examinations). Any Fold 0 `val`/`test` case or `>2` patients is rejected automatically by `prepare_and_validate_smoke_cases_v2()`.
- **Dataset download provenance:** `PENDING_USER_KAGGLE_LINK` (not invented; supply BraTS data privately via an existing folder or private archive copied to runtime-local storage — **never upload BraTS scans publicly**).

| Case ID | Patient ID | Role in Smoke Test | Modality | Filename | Bytes | Verified SHA-256 |
|---|---|---|---|---|---:|---|
| `BraTS-GLI-02524-105` | `BraTS-GLI-02524` | Primary rich 4-class Fold 0 train case (NETC=13,531; SNFH=49,750; ET=6,581; RC=22,356 vox) | `t1n` | `BraTS-GLI-02524-105-t1n.nii` | 28,884,480 | `be4052203a2bb54b03a3be5695d7b130bb69b676746b61c8e7bf8c677867a304` |
| `BraTS-GLI-02524-105` | `BraTS-GLI-02524` | Primary rich 4-class Fold 0 train case | `t1c` | `BraTS-GLI-02524-105-t1c.nii` | 28,884,480 | `ae134b024e0978193acef2f0fa5208d8d25476b4ace4f8423ace92ef01a79baa` |
| `BraTS-GLI-02524-105` | `BraTS-GLI-02524` | Primary rich 4-class Fold 0 train case | `t2w` | `BraTS-GLI-02524-105-t2w.nii` | 28,884,480 | `d857ad29e22ee92f93a016f0e9f59809046ea4f6104d9dccbdc29c68b54eb40f` |
| `BraTS-GLI-02524-105` | `BraTS-GLI-02524` | Primary rich 4-class Fold 0 train case | `t2f` | `BraTS-GLI-02524-105-t2f.nii` | 28,884,480 | `8fbfab5d5d045ca4bbb808ac540f4f444ef2282e4a5181f5942d17f77b64dbad` |
| `BraTS-GLI-02524-105` | `BraTS-GLI-02524` | Primary rich 4-class Fold 0 train case | `seg` | `BraTS-GLI-02524-105-seg.nii` | 28,884,480 | `1e0aacac8126b79ccceb36b6720587964ef1e67b4f0e2f85a3492c5860ed9f89` |
| `BraTS-GLI-02205-101` | `BraTS-GLI-02205` | Secondary Fold 0 train case (tiny ET=12 vox, absent NETC=0, SNFH=13,022, RC=28,516 vox) | `t1n` | `BraTS-GLI-02205-101-t1n.nii` | 28,884,480 | `e58e1e26751c95d2aca2f505b37433a6e2e5121d3e4169a08c1dfe55683bff13` |
| `BraTS-GLI-02205-101` | `BraTS-GLI-02205` | Secondary Fold 0 train case | `t1c` | `BraTS-GLI-02205-101-t1c.nii` | 28,884,480 | `d7433d8e722351eddd665abc647dff1dd5883550e4a1452dcfa91e79ac3b5ada` |
| `BraTS-GLI-02205-101` | `BraTS-GLI-02205` | Secondary Fold 0 train case | `t2w` | `BraTS-GLI-02205-101-t2w.nii` | 28,884,480 | `c20965ebf10e83f3f9f5e9b916d1f65f382f4bca284ed93428116ed0520acecd` |
| `BraTS-GLI-02205-101` | `BraTS-GLI-02205` | Secondary Fold 0 train case | `t2f` | `BraTS-GLI-02205-101-t2f.nii` | 28,884,480 | `24530d806b1d3b354c3d88ced94da6b81cdfa5553f668250902dc27afeaadbd5` |
| `BraTS-GLI-02205-101` | `BraTS-GLI-02205` | Secondary Fold 0 train case | `seg` | `BraTS-GLI-02205-101-seg.nii` | 14,442,416 | `73ee0328fc0109ec9b5c72929aacffbe5164d9241c43c724113abcd49b3bfdfb` |

---

## 3. Explicit Five-Class Attention U-Net Architecture Presets

`build_attention_unet_v2()` constructs a freshly initialized `monai.networks.nets.AttentionUnet` directly with explicit `in_channels=4` (`t1n, t1c, t2w, t2f`) and `out_channels=5` (`0=BG, 1=NETC, 2=SNFH, 3=ET, 4=RC`). It raises `ValueError` for any non-5-class configuration and never loads legacy checkpoints or legacy 4-class factory defaults.

| Preset | `is_baseline_architecture` | Encoder Channels | Strides | Dropout | Trainable Params | Patch / SW ROI Size | Target Hardware |
|---|---:|---|---|---:|---:|---|---|
| `smoke_reduced` | `False` (**NOT baseline**) | `(16, 32, 64, 128)` | `(2, 2, 2)` | `0.0` | `1,467,913` (`1.468 M`) | `(64, 64, 64)` | Local `<=4 GB` VRAM GPU or CPU |
| `baseline_full` | `True` (eventual pilot baseline) | `(32, 64, 128, 256, 512)` | `(2, 2, 2, 2)` | `0.1` | `23,628,677` (`23.629 M`) | `(128, 128, 128)` | Cloud GPU `>=12 GB` VRAM (Colab T4 / Kaggle P100 or T4) |

---

## 4. Exact Local Verification Results vs. Cloud GPU Pending Scope

### 4.1 Local Automated Test Suite (`ml_env_fixed`)
- **Command:** `pytest tests/test_smoke_test_v2.py tests/test_metrics_and_losses_v2.py tests/test_loaders_v2.py tests/test_preprocessing_v2.py tests/test_milestone2a_labels_and_splits.py -v`
- **Result:** **59 / 59 PASSED** (`10` new Milestone 2C.2 tests + `49` regression tests from Milestones 2A, 2B.1, 2B.2, 2C.1).
- **Non-fatal environment warnings (external site-packages):** `pip_system_certs` truststore startup error, `ignite` TorchScript functional-optimizer `DeprecationWarning`, `tensorflow` `distutils` deprecation & oneDNN log, Windows `zmq` `ProactorEventLoop` `RuntimeWarning` during `nbclient` execution.

### 4.2 Local End-to-End GPU Notebook Execution (`smoke_reduced` Preset)
Executed all 19 cells of `research/training/milestone2c2_smoke_test_colab_kaggle.ipynb` into an untracked copy (`outputs/smoke_test_v2/_executed_local_check.ipynb`) on the local workstation:
- **Runtime & Hardware:** `Windows-10-10.0.26300-SP0`, Python `3.11.14`, `torch 2.5.1` (CUDA `11.8`), `monai 1.5.2`, `nibabel 5.4.2`, `numpy 1.26.4`, `scipy 1.15.3`, GPU `NVIDIA GeForce GTX 1650 with Max-Q Design` (`4.0 GB` VRAM), seed `20260401`, `cudnn.deterministic=True`, total wall time `43.23 s`.
- **Pre-flight data validation:** Verified approved manifest SHA-256, Fold 0 `train` membership for `BraTS-GLI-02524-105` and `BraTS-GLI-02205-101`, `182x218x182 LAS` alignment, finite voxels, labels `0..4`, and **10 / 10 exact SHA-256 checksum matches**.
- **Single-batch verification (`(2, 4, 64, 64, 64)`):** `logits_shape=[2, 5, 64, 64, 64]`, `unique_batch_labels=[0, 1, 2, 3, 4]`, `loss=2.8185` (`dice=0.9239`, `ce=1.8945`), `91/91` trainable tensors received finite non-zero gradients (`total_grad_norm=3.146647`) and updated (`param_update_l2_norm=1.210917`) in `0.966 s`.
- **Checkpoint save/load & resume equivalence (`smoke_resume_smoke_reduced.pt`, `17.79 MB`, saved outside Git):**
  - Pre-step eval logits max abs diff: **`0.0`** (tolerance `<= 1e-5`)
  - Next-step loss abs diff: **`0.0`** (`2.33186984` vs `2.33186984`, tolerance `<= 1e-5`)
  - Updated parameter max abs diff: **`0.0`** (tolerance `<= 1e-4`)
  - Post-step eval logits max abs diff: **`0.0`** (tolerance `<= 1e-4`)
  - Python / NumPy / PyTorch CPU / CUDA RNG exact match: **`True`**
  - `PatientBalancedScanSamplerV2` epoch restored (`2`): **`True`**
  - *Note:* Deterministic cuDNN (`cudnn.deterministic=True`, `cudnn.benchmark=False`) is temporarily enabled inside `verify_checkpoint_resume_equivalence_v2()` on CUDA so non-deterministic 3D Conv/ConvTranspose `atomicAdd` jitter (`~2e-4` observed prior to enabling deterministic cuDNN) does not obscure true state fidelity.
- **Opt-in fixed-patch micro-overfit (`RUN_MICRO_OVERFIT=True`, 30 steps, `lr=3e-3`, augmentation disabled — memorization sanity check ONLY, NOT generalization):**
  - Loss: `2.7919 -> 1.6122` (**42.25% relative drop**, predeclared threshold `>= 35%`)
  - Mean nonempty-target Dice: `0.0620 -> 0.7075` (**+0.6455 gain**, predeclared threshold `>= +0.15`)
  - Predeclared criteria met: **`True`** in `15.33 s`.
- **Full-volume image-only sliding-window inference & native-space restoration (`BraTS-GLI-02524-105`, `seg` omitted from inference inputs):**
  - `image_only_inference=True`, `eval_mode_enforced=True`, `80` windows (`4x5x4`), `roi_size=(64,64,64)`, `overlap=0.5`, Gaussian blending, `min_voxel_coverage=1`, `max_voxel_coverage=8`, runtime `8.887 s`.
  - Restored NIfTI verified via round-trip read: shape `[182, 218, 182]` (exact match), axcodes `LAS` (exact match), `affine_max_diff=0.0`, dtype `uint8`, unique labels `[0, 1, 2, 3, 4]`.
  - Post-hoc `metrics_v2` scoring (strictly after restoration, on 30-step single-patch smoke weights — **NOT** benchmark accuracy): `ET Dice=0.4006`, `TC=0.2319`, `WT=0.3105`, `RC=0.1312`, `NETC=0.1769`, `SNFH=0.2582` (full-brain visual inspection confirms cortical false positives outside the memorized patch, demonstrating why fixed-patch memorization is not generalization).

### 4.3 What Ran Locally vs. What Still Requires a Cloud GPU

| Verification Item | Local Status (`GTX 1650 Max-Q, 4 GB`) | Cloud GPU Status (`Colab / Kaggle >=12 GB`) |
|---|---|---|
| Combined v2 unit & integration test suite (59 tests) | **Verified locally (59/59 passed)** | Re-run optional |
| Fold 0 train case validation & 10/10 SHA-256 checksums | **Verified locally** | Re-runs automatically on user's private cloud data |
| `smoke_reduced` (`1.468 M`, `64^3`) single-batch, resume, micro-overfit, full-volume SW + native restoration | **Verified locally end-to-end (`43.23 s`)** | Covered (or overridden by `baseline_full`) |
| `baseline_full` (`23.629 M`, `128^3`, AMP) single-batch, resume, micro-overfit, `128^3` sliding-window inference | **NOT run locally** (exceeds 4 GB local VRAM for `B=2, 128^3`) | **Requires cloud GPU (`>=12 GB` VRAM)** — NOT YET RUN |
| Actual Colab Drive / Kaggle `/kaggle/input` mount & private archive runtime-local extraction on cloud storage | Unit-tested locally (synthetic zip + zip-slip guard) | **Requires actual Colab / Kaggle runtime** — NOT YET RUN |

---

## 5. Exact Instructions to Run in Google Colab or Kaggle

1. **Provision GPU runtime:**
   - **Colab:** Open `research/training/milestone2c2_smoke_test_colab_kaggle.ipynb` (via GitHub `develop` branch or file upload) and select **Runtime -> Change runtime type -> T4 GPU** (`15 GB` VRAM).
   - **Kaggle:** Import `research/training/milestone2c2_smoke_test_colab_kaggle.ipynb`, enable **Accelerator -> GPU T4 x2** or **GPU P100** (`16 GB` VRAM), and enable **Internet** only if cloning the public repo / installing `monai`.
2. **Pin the exact audited commit:** In **Cell 1**, set `PINNED_COMMIT_SHA = "<Milestone 2C.2 commit SHA>"` (reported in the delivery summary). Do **not** add any GitHub or Kaggle tokens to the notebook.
3. **Supply the 2 Fold 0 training cases privately (never publicly):**
   - **Option A (Existing folder):** Mount Google Drive in Colab (or attach your **private** Kaggle dataset) containing `BraTS-GLI-02524-105/` and `BraTS-GLI-02205-101/`, and set `DATA_DIR_OVERRIDE = "<path-to-folder>"` in **Cell 3**.
   - **Option B (Private archive -> runtime-local fast storage):** Upload a private `.zip` or `.tar.gz` containing only those 2 folders to Drive / private Kaggle input, and set `PRIVATE_ARCHIVE_PATH = "<path-to-archive>"` in **Cell 3**.
4. **Run all cells top-to-bottom:** On a `>=12 GB` cloud GPU, Cell 4 automatically selects `ARCH_PRESET_NAME = "baseline_full"` (`channels=(32, 64, 128, 256, 512)`, `patch_size=(128, 128, 128)`, `USE_AMP=True`).
5. **Inspect outputs & keep them outside Git:** Review the printed single-batch check, checkpoint resume equivalence (`all_passed=True`), opt-in micro-overfit learning curves & patch overlay, and restored native-space `182x218x182 LAS` full-volume overlay saved in `OUTPUT_DIR` (`/content/smoke_test_v2_outputs` or `/kaggle/working/smoke_test_v2_outputs`). Never commit checkpoints, NIfTIs, or executed notebook outputs to Git.
