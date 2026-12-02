# nnU-Net v2 Fold 0 (`3d_fullres`) Additional-Seed Reproducibility Protocol (`Seed2026`)

**Reference completed pilot:** Kaggle kernel `dpheshanranasinghe/notebook3348ff2a06` (reviewed at commit `3a52e0de0ac38ae230fbc11791c297908d9338e8`).  
**Status:** Prepared and verified locally (`RUN_TRAINING = False` in tracked source; training **not** launched).

---

## 1. Original Pilot Seed & Determinism Audit (Factual Findings)

Direct inspection of `outputs/nnunet_fold0_kaggle_recovered/.../fold_0/debug.json` and `nnunetv2==2.6.4` (`run_training.py`, `nnUNetTrainer.py`) confirms:
- **Explicit training seed:** **None (unseeded).** Stock `nnunetv2==2.6.4` does not call `torch.manual_seed`, `np.random.seed`, or `random.seed` during training. It did **not** match CranioVision Attention U-Net's seed `42`.
- **Augmentation workers:** `batchgenerators.dataloading.nondet_multi_threaded_augmenter.NonDetMultiThreadedAugmenter(..., seeds=None)` with `num_processes=4` (train) and `2` (val).
- **cuDNN settings:** `run_training.py` sets `torch.backends.cudnn.deterministic = False` and `torch.backends.cudnn.benchmark = True`.
- **Internal split seed (`12345`):** Stock `nnUNetTrainer.do_split()` uses `seed=12345` only when `splits_final.json` is missing; this was bypassed because our deterministic Fold 0 `splits_final.json` (`118` train / `41` val) was pre-written.

---

## 2. Seed2026 Experimental Contract (Strict Parity)

- **Only experimental change:** Fresh weights initialized and trained using explicit seed **`2026`** via custom subclass **`nnUNetTrainer_50epochs_SaveEveryEpoch_Seed2026`** in an isolated output directory (`outputs/nnunet_v2_fold0_pilot_seed2026`).
- **Verified seed propagation:**
  1. **Model initialization:** `random.seed(2026)`, `np.random.seed(2026)`, `torch.manual_seed(2026)`, and `torch.cuda.manual_seed_all(2026)` applied inside `initialize()` immediately before network construction (`PlainConvUNet` + `InitWeights_He`).
  2. **Patch sampling & augmentation workers:** Deterministic uint32 per-worker seeds derived via `np.random.SeedSequence(2026).spawn(2)` and passed into `NonDetMultiThreadedAugmenter(..., seeds=tr_seeds / va_seeds)` (where `init_worker(seed)` seeds `np.random`, `random`, and `torch` in every worker process) — and deterministically applied in `SingleThreadedAugmenter` when `n_proc_DA == 0`.
  3. **Determinism disclosure:** Preserves stock `NonDetMultiThreadedAugmenter` and `cudnn.deterministic=False, cudnn.benchmark=True` from `run_training.py` to match the original Kaggle T4 runtime profile; exact bitwise GPU replay across runs is not claimed, while seed propagation to model init, patch sampling, and augmentation workers is verified by unit and real `nnunetv2==2.6.4` tests.
- **Held strictly identical:** BraTS-GLI 2024 dataset, Fold 0 patient split (`23/118` train, `8/41` inner val, `8/41` outer test **STRICTLY LOCKED**), frozen training-only plans (`patch_size=[160, 160, 128]`, `batch_size=2`, `PlainConvUNet`, `ZScoreNormalization`), `DC_and_CE_loss` + deep supervision, augmentation policy, `SGD(lr=0.01, momentum=0.99, nesterov=True, weight_decay=3e-5)`, `50`-epoch PolyLR horizon (`250` updates/ep = `12,500` updates), `save_every=1`, EMA checkpoint selection, and inference settings.
- **Included reliability fixes:**
  - **MONAI dependency fix:** PEP 562 lazy imports in `src/cranovision/data/__init__.py` and `src/cranovision/training/__init__.py` so nnU-Net training and `metrics_v2` evaluation import cleanly on fresh Kaggle runtimes without MONAI.
  - **`gt_segmentations/` correction:** `stage_val_gt_segmentations_v2` runs automatically inside Phase C so all `41` inner-validation reference masks are present before training (`0` outer-test masks).
  - **Frozen-plan reuse or automatic train-only regeneration:** Reuses verified frozen `nnUNet_preprocessed/` if attached; otherwise runs training-only Phases A–C automatically and asserts strict plan equivalence (`verify_nnunet_plan_equivalence_v2`) against the original pilot before training.

---

## 3. Shared `metrics_v2` Two-Seed Comparison Policy

Both `checkpoint_best.pth` and `checkpoint_final.pth` are evaluated natively in BraTS space (`rtol=0.0, atol=1e-4` affines, `LAS`, exact `{0..4}` pre-cast labels, outer test locked) and compared against the original unseeded pilot via `compare_nnunet_fold0_seeds_v2(...)` across:
- Patient-averaged **Macro-4 All-State & Present-Ref** (both seeds, delta, two-seed mean, and spread),
- **Per-region Dice** (`ET`, `TC`, `WT`, `RC`, `NETC`, `SNFH`),
- **Defined-only HD95 (with exact scan/patient counts and `FN/FP` strata)** and **Penalized HD95** separately,
- **ET & NETC misses** and NETC spatial overlap vs. within-scan FP,
- **Empty-reference false positives** (`NETC`, `ET`, `RC`, all-4-zero-MRI foreground),
- **Patient-level changes** across all `8` Fold 0 inner-validation patients.

**Non-selection rule:** Report both seeds transparently; **never** select a "winning seed" as an unbiased benchmark.
