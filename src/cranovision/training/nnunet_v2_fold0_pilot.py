"""
CranioVision — Isolated nnU-Net v2 Fold 0 Feasibility Pilot Adapter & Evaluation Bridge.

Strictly isolated from existing BraTS-GLI 2024 Attention U-Net checkpoints, splits,
and preprocessing code:
  - Reuses ``data/splits/brats_gli_2024_5fold_patient_grouped_v1.json`` verbatim:
      * Train            : 23 patients / 118 scans
      * Inner validation :  8 patients /  41 scans
      * Outer test       :  8 patients /  41 scans (STRICTLY LOCKED — never staged)
  - Zero-leakage two-phase staging:
      1. Stage ONLY the 118 training scans into ``nnUNet_raw/Dataset501_.../`` so
         ``nnUNetv2_extract_fingerprint`` and ``nnUNetv2_plan_experiment`` use
         training data ONLY.
      2. Freeze & SHA-256 hash ``dataset_fingerprint.json`` and ``nnUNetPlans.json``.
      3. Stage the 41 inner-validation scans and preprocess them using the FROZEN
         training plans (via nnU-Net v2's ``DefaultPreprocessor``), verifying that
         fingerprint and plan hashes are bit-identical before and after.
      4. Write deterministic ``splits_final.json`` matching Fold 0 exactly so
         nnU-Net's default random 5-fold splitting is NEVER used.
  - Resumable 50-epoch pilot trainer:
      Registers ``nnUNetTrainer_50epochs_SaveEveryEpoch`` (``num_epochs=50``,
      ``save_every=1``), preserving the exact 50-epoch PolyLR horizon while saving
      a resumable ``checkpoint_latest.pth`` after every completed epoch.
  - Actual trainer-step preflight:
      Runs ``trainer.train_step(batch)`` with configured deep supervision,
      ``DC_and_CE_loss``, AMP, gradient clipping, and optimizer, separating
      measured model-step timing from rough end-to-end runtime estimates.
  - Strict native-space evaluation bridge:
      Rejects nonfinite, fractional, and out-of-range labels BEFORE integer
      conversion, validates native affines with ``rtol=0.0`` and declared
      ``atol=1e-4``, enforces outer-test lock, and evaluates with CranioVision's
      exact ``metrics_v2``.

Official nnU-Net v2 Citations:
  - Isensee et al., Nature Methods 18, 203-211 (2021),
    https://doi.org/10.1038/s41592-020-01008-z
  - Isensee et al., "nnU-Net Revisited: A Call for Rigorous Validation in 3D Medical
    Image Segmentation", MICCAI 2024, https://arxiv.org/abs/2404.09556
  - Repository & Docs: https://github.com/MIC-DKFZ/nnUNet
  - Pinned PyPI package: nnunetv2==2.6.4 (https://pypi.org/project/nnunetv2/2.6.4/,
    Requires-Python >=3.10, torch>=2.1.2, !=2.9.*)
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import nibabel as nib
import numpy as np
from nibabel.orientations import aff2axcodes

from ..data.labels_v2 import validate_raw_labels
from ..data.preprocessing_v2 import MODALITY_ORDER_V2, load_verified_manifest_v2
from .metrics_v2 import (
    DEFAULT_HD95_PENALTY_MM,
    aggregate_cohort_metrics_v2,
    evaluate_case_v2,
)

NNUNET_PILOT_ADAPTER_VERSION = "cranovision_nnunet_v2_fold0_pilot_v1.1.0"
NNUNET_V2_PINNED_SPEC = "nnunetv2==2.6.4"
NNUNET_V2_REQUIRES_PYTHON = ">=3.10"
NNUNET_DATASET_ID = 501
NNUNET_DATASET_NAME = f"Dataset{NNUNET_DATASET_ID:03d}_CranioVisionBraTSF0"
NNUNET_PILOT_TRAINER = "nnUNetTrainer_50epochs_SaveEveryEpoch"
NNUNET_PILOT_BASE_TRAINER = "nnUNetTrainer_50epochs"
NNUNET_REPRO_SEED_DEFAULT = 2026
NNUNET_REPRO_TRAINER_PREFIX = "nnUNetTrainer_50epochs_SaveEveryEpoch_Seed"
NNUNET_REPRO_TRAINER_SEED2026 = f"{NNUNET_REPRO_TRAINER_PREFIX}{NNUNET_REPRO_SEED_DEFAULT}"
NNUNET_PILOT_CONFIG = "3d_fullres"
NNUNET_PILOT_PLANNER = "ExperimentPlanner"
NNUNET_T4_GPU_MEMORY_TARGET_GB = 12.0

# Factual audit of the completed original 50-epoch pilot (dpheshanranasinghe/notebook3348ff2a06)
NNUNET_ORIGINAL_PILOT_SEED_AUDIT_V2: Dict[str, Any] = {
    "source_kaggle_kernel": "dpheshanranasinghe/notebook3348ff2a06",
    "source_commit_sha": "d8feeadbdaacaee5ca0c1fe68d8dc66b73774bd8",
    "reviewed_commit_sha": "3a52e0de0ac38ae230fbc11791c297908d9338e8",
    "trainer": NNUNET_PILOT_TRAINER,
    "nnunetv2_version": "2.6.4",
    "explicit_training_seed": None,
    "matches_attention_unet_seed_42": False,
    "model_init_seeded": False,
    "dataloader_class": "batchgenerators.dataloading.nondet_multi_threaded_augmenter.NonDetMultiThreadedAugmenter",
    "dataloader_train_num_processes": 4,
    "dataloader_val_num_processes": 2,
    "dataloader_worker_seeds": None,
    "cudnn_deterministic": False,
    "cudnn_benchmark": True,
    "split_seed_12345_used": False,
    "split_seed_note": (
        "Stock nnUNetTrainer uses seed=12345 only inside do_split() when splits_final.json is absent; "
        "this was bypassed because deterministic Fold 0 splits_final.json was written beforehand."
    ),
    "summary": (
        "The original nnU-Net v2 Fold 0 pilot ran UNSEEDED (no torch/numpy/python seed set in run_training.py "
        "or nnUNetTrainer; NonDetMultiThreadedAugmenter used seeds=None; cudnn.deterministic=False, "
        "cudnn.benchmark=True). It did NOT use CranioVision Attention U-Net's seed 42."
    ),
}

# Canonical training-only frozen plan contract recorded from the original Fold 0 pilot
NNUNET_FOLD0_REFERENCE_PLAN_CONTRACT_V2: Dict[str, Any] = {
    "dataset_name": NNUNET_DATASET_NAME,
    "plans_name": "nnUNetPlans",
    "dataset_fingerprint_sha256": "c2f03a83d6f16ac525fabd6590e0be7fe83d284fab4f6f92470d176d5f87c196",
    "plans_sha256": "0f82bdaf2fe7128c042cdcdf0dd07a8347e2014193583e6d02ea22b974a6c7f4",
    "n_fingerprinted_shapes": 118,
    "image_reader_writer": "NibabelIOWithReorient",
    "original_median_spacing_after_transp": [1.0, 1.0, 1.0],
    "original_median_shape_after_transp": [146, 174, 135],
    "transpose_forward": [0, 1, 2],
    "transpose_backward": [0, 1, 2],
    "configuration_name": NNUNET_PILOT_CONFIG,
    "configuration_3d_fullres": {
        "data_identifier": "nnUNetPlans_3d_fullres",
        "preprocessor_name": "DefaultPreprocessor",
        "batch_size": 2,
        "patch_size": [160, 160, 128],
        "spacing": [1.0, 1.0, 1.0],
        "normalization_schemes": [
            "ZScoreNormalization",
            "ZScoreNormalization",
            "ZScoreNormalization",
            "ZScoreNormalization",
        ],
        "use_mask_for_norm": [True, True, True, True],
        "batch_dice": False,
        "architecture": {
            "network_class_name": "dynamic_network_architectures.architectures.unet.PlainConvUNet",
            "arch_kwargs": {
                "n_stages": 6,
                "features_per_stage": [32, 64, 128, 256, 320, 320],
                "conv_op": "torch.nn.modules.conv.Conv3d",
                "kernel_sizes": [[3, 3, 3]] * 6,
                "strides": [[1, 1, 1], [2, 2, 2], [2, 2, 2], [2, 2, 2], [2, 2, 2], [2, 2, 2]],
                "n_conv_per_stage": [2, 2, 2, 2, 2, 2],
                "n_conv_per_stage_decoder": [2, 2, 2, 2, 2],
                "conv_bias": True,
                "norm_op": "torch.nn.modules.instancenorm.InstanceNorm3d",
                "norm_op_kwargs": {"eps": 1e-05, "affine": True},
                "dropout_op": None,
                "dropout_op_kwargs": None,
                "nonlin": "torch.nn.LeakyReLU",
                "nonlin_kwargs": {"inplace": True},
            },
        },
    },
    "foreground_intensity_properties_per_channel": {
        "0": {"mean": 594.3777465820312, "median": 344.19122314453125, "std": 600.077392578125},
        "1": {"mean": 671.2333984375, "median": 382.90869140625, "std": 685.2700805664062},
        "2": {"mean": 837.6295166015625, "median": 670.3825073242188, "std": 537.2117309570312},
        "3": {"mean": 468.31646728515625, "median": 349.9529113769531, "std": 428.37725830078125},
    },
}

NNUNET_OFFICIAL_REFERENCES: Dict[str, Any] = {
    "package_pin": NNUNET_V2_PINNED_SPEC,
    "requires_python": NNUNET_V2_REQUIRES_PYTHON,
    "requires_torch": "torch>=2.1.2,!=2.9.*",
    "pypi_url": "https://pypi.org/project/nnunetv2/2.6.4/",
    "github_repo": "https://github.com/MIC-DKFZ/nnUNet",
    "docs_dataset_format": "https://github.com/MIC-DKFZ/nnUNet/blob/master/documentation/dataset_format.md",
    "docs_how_to_use": "https://github.com/MIC-DKFZ/nnUNet/blob/master/documentation/how_to_use_nnunet.md",
    "docs_manual_splits": "https://github.com/MIC-DKFZ/nnUNet/blob/master/documentation/manual_data_splits.md",
    "docs_resenc_presets": "https://github.com/MIC-DKFZ/nnUNet/blob/master/documentation/resenc_presets.md",
    "paper_nature_methods_2021": "https://doi.org/10.1038/s41592-020-01008-z",
    "paper_revisited_2024": "https://arxiv.org/abs/2404.09556",
}

NNUNET_CHANNEL_NAMES: Dict[str, str] = {
    "0": "t1n",
    "1": "t1c",
    "2": "t2w",
    "3": "t2f",
}

NNUNET_LABELS_MAP: Dict[str, int] = {
    "background": 0,
    "NETC": 1,
    "SNFH": 2,
    "ET": 3,
    "RC": 4,
}

_CUSTOM_TRAINER_SOURCE = '''"""CranioVision custom nnU-Net v2 trainer: 50-epoch horizon with per-epoch checkpoint_latest.pth."""
import torch
from nnunetv2.training.nnUNetTrainer.variants.training_length.nnUNetTrainer_Xepochs import (
    nnUNetTrainer_50epochs,
)


class nnUNetTrainer_50epochs_SaveEveryEpoch(nnUNetTrainer_50epochs):
    """
    Preserves nnUNetTrainer_50epochs (num_epochs=50, 250 iter/ep, PolyLR over 50 epochs)
    while setting save_every=1 so checkpoint_latest.pth is written after every completed
    epoch (epochs 0..48) for reliable Kaggle fresh-session --c resume.
    """

    def __init__(
        self,
        plans: dict,
        configuration: str,
        fold: int,
        dataset_json: dict,
        device: torch.device = torch.device("cuda"),
    ):
        super().__init__(plans, configuration, fold, dataset_json, device)
        self.num_epochs = 50
        self.save_every = 1
'''


def install_nnunet_save_every_epoch_trainer_v2() -> Dict[str, Any]:
    """
    Idempotently install ``nnUNetTrainer_50epochs_SaveEveryEpoch`` into the active
    ``nnunetv2`` package's ``variants/training_length/`` directory so both
    ``nnUNetv2_train -tr nnUNetTrainer_50epochs_SaveEveryEpoch`` and
    ``nnUNetv2_predict -tr nnUNetTrainer_50epochs_SaveEveryEpoch`` discover it via
    ``recursive_find_python_class``.
    """
    import importlib
    import nnunetv2
    from nnunetv2.utilities.find_class_by_name import recursive_find_python_class

    pkg_root = Path(nnunetv2.__file__).resolve().parent
    target_path = (
        pkg_root
        / "training"
        / "nnUNetTrainer"
        / "variants"
        / "training_length"
        / f"{NNUNET_PILOT_TRAINER}.py"
    )
    if not target_path.is_file() or target_path.read_text(encoding="utf-8") != _CUSTOM_TRAINER_SOURCE:
        target_path.write_text(_CUSTOM_TRAINER_SOURCE, encoding="utf-8")
        importlib.invalidate_caches()

    cls = recursive_find_python_class(
        str(pkg_root / "training" / "nnUNetTrainer"),
        NNUNET_PILOT_TRAINER,
        current_module="nnunetv2.training.nnUNetTrainer",
    )
    if cls is None:
        raise RuntimeError(f"Failed to register/discover {NNUNET_PILOT_TRAINER} under {pkg_root}")
    return {
        "trainer_name": NNUNET_PILOT_TRAINER,
        "installed_path": str(target_path),
        "discovered_class": f"{cls.__module__}.{cls.__name__}",
    }


def derive_nnunet_worker_seeds_v2(
    seed: int,
    *,
    n_train_workers: int,
    n_val_workers: int,
) -> Dict[str, Any]:
    """
    Deterministically derive distinct uint32 worker seeds for nnU-Net training
    and validation augmentation workers from a single explicit integer seed.
    """
    seed_int = int(seed)
    if seed_int < 0 or seed_int >= 2**31:
        raise ValueError(f"Explicit seed must be in [0, 2^31 - 1], got {seed_int}")
    n_tr = max(1, int(n_train_workers))
    n_va = max(1, int(n_val_workers))
    ss = np.random.SeedSequence(seed_int)
    c_tr, c_va = ss.spawn(2)
    train_seeds = [int(x) for x in c_tr.generate_state(n_tr, dtype=np.uint32)]
    val_seeds = [int(x) for x in c_va.generate_state(n_va, dtype=np.uint32)]
    return {
        "base_seed": seed_int,
        "train_worker_seeds": train_seeds,
        "val_worker_seeds": val_seeds,
    }


def _render_seeded_trainer_source_v2(seed: int) -> Tuple[str, str]:
    seed_int = int(seed)
    trainer_name = f"{NNUNET_REPRO_TRAINER_PREFIX}{seed_int}"
    src = f'''"""CranioVision custom seeded nnU-Net v2 trainer (50-epoch horizon, save_every=1, explicit seed={seed_int})."""
import random
import numpy as np
import torch
from batchgenerators.dataloading.nondet_multi_threaded_augmenter import NonDetMultiThreadedAugmenter
from batchgenerators.dataloading.single_threaded_augmenter import SingleThreadedAugmenter
from nnunetv2.training.dataloading.data_loader import nnUNetDataLoader
from nnunetv2.training.dataloading.nnunet_dataset import infer_dataset_class
from nnunetv2.training.nnUNetTrainer.variants.training_length.nnUNetTrainer_50epochs_SaveEveryEpoch import (
    nnUNetTrainer_50epochs_SaveEveryEpoch,
)
from nnunetv2.utilities.default_n_proc_DA import get_allowed_n_proc_DA


def _cranovision_apply_seed(seed_val: int) -> None:
    random.seed(int(seed_val))
    np.random.seed(int(seed_val))
    torch.manual_seed(int(seed_val))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(seed_val))


def _cranovision_derive_worker_seeds(base_seed: int, n_tr: int, n_va: int):
    ss = np.random.SeedSequence(int(base_seed))
    c_tr, c_va = ss.spawn(2)
    tr_seeds = [int(x) for x in c_tr.generate_state(max(1, int(n_tr)), dtype=np.uint32)]
    va_seeds = [int(x) for x in c_va.generate_state(max(1, int(n_va)), dtype=np.uint32)]
    return tr_seeds, va_seeds


class {trainer_name}(nnUNetTrainer_50epochs_SaveEveryEpoch):
    """
    Preserves nnUNetTrainer_50epochs_SaveEveryEpoch (num_epochs=50, save_every=1,
    250 iter/ep, PolyLR, SGD, DC_and_CE_loss, deep supervision, DA policy, EMA
    selection, and inference settings) while propagating explicit seed={seed_int}
    to:
      1. Model weight initialization (random/numpy/torch/cuda seeded before initialize()),
      2. Patch sampling (nnUNetDataLoader RNG seeded per worker via init_worker(seed)),
      3. Augmentation workers (NonDetMultiThreadedAugmenter passed explicit seeds=[...],
         or SingleThreadedAugmenter seeded deterministically when n_proc_DA==0).

    Determinism disclosure: keeps nnU-Net's Kaggle runtime profile (NonDetMultiThreadedAugmenter
    and run_training.py's cudnn.deterministic=False / cudnn.benchmark=True), so multi-worker
    queue ordering and cuDNN kernel selection remain non-bitwise across GPU runs while ensuring
    a distinct, explicitly propagated seed reaches model init, patch sampling, and DA workers.
    """

    CRANOVISION_SEED = {seed_int}

    def __init__(
        self,
        plans: dict,
        configuration: str,
        fold: int,
        dataset_json: dict,
        device: torch.device = torch.device("cuda"),
    ):
        super().__init__(plans, configuration, fold, dataset_json, device)
        self.num_epochs = 50
        self.save_every = 1
        self.cranovision_seed = int(self.CRANOVISION_SEED)
        self.cranovision_train_worker_seeds = None
        self.cranovision_val_worker_seeds = None
        self.cranovision_determinism_disclosure = (
            "Explicit seed propagated to model initialization, nnUNetDataLoader patch sampling, "
            "and augmentation worker init_worker(seed) (numpy+random+torch). Preserves stock "
            "NonDetMultiThreadedAugmenter and cudnn.benchmark=True / cudnn.deterministic=False "
            "from run_training.py for runtime parity with the original Kaggle pilot."
        )

    def initialize(self):
        if not self.was_initialized:
            _cranovision_apply_seed(self.cranovision_seed)
        super().initialize()

    def get_dataloaders(self):
        if self.dataset_class is None:
            self.dataset_class = infer_dataset_class(self.preprocessed_dataset_folder)

        patch_size = self.configuration_manager.patch_size
        deep_supervision_scales = self._get_deep_supervision_scales()
        (
            rotation_for_DA,
            do_dummy_2d_data_aug,
            initial_patch_size,
            mirror_axes,
        ) = self.configure_rotation_dummyDA_mirroring_and_inital_patch_size()

        tr_transforms = self.get_training_transforms(
            patch_size,
            rotation_for_DA,
            deep_supervision_scales,
            mirror_axes,
            do_dummy_2d_data_aug,
            use_mask_for_norm=self.configuration_manager.use_mask_for_norm,
            is_cascaded=self.is_cascaded,
            foreground_labels=self.label_manager.foreground_labels,
            regions=self.label_manager.foreground_regions if self.label_manager.has_regions else None,
            ignore_label=self.label_manager.ignore_label,
        )
        val_transforms = self.get_validation_transforms(
            deep_supervision_scales,
            is_cascaded=self.is_cascaded,
            foreground_labels=self.label_manager.foreground_labels,
            regions=self.label_manager.foreground_regions if self.label_manager.has_regions else None,
            ignore_label=self.label_manager.ignore_label,
        )

        dataset_tr, dataset_val = self.get_tr_and_val_datasets()

        dl_tr = nnUNetDataLoader(
            dataset_tr,
            self.batch_size,
            initial_patch_size,
            self.configuration_manager.patch_size,
            self.label_manager,
            oversample_foreground_percent=self.oversample_foreground_percent,
            sampling_probabilities=None,
            pad_sides=None,
            transforms=tr_transforms,
            probabilistic_oversampling=self.probabilistic_oversampling,
        )
        dl_val = nnUNetDataLoader(
            dataset_val,
            self.batch_size,
            self.configuration_manager.patch_size,
            self.configuration_manager.patch_size,
            self.label_manager,
            oversample_foreground_percent=self.oversample_foreground_percent,
            sampling_probabilities=None,
            pad_sides=None,
            transforms=val_transforms,
            probabilistic_oversampling=self.probabilistic_oversampling,
        )

        allowed_num_processes = get_allowed_n_proc_DA()
        n_val_proc = max(1, allowed_num_processes // 2) if allowed_num_processes > 0 else 1
        tr_seeds, va_seeds = _cranovision_derive_worker_seeds(
            self.cranovision_seed,
            max(1, allowed_num_processes),
            n_val_proc,
        )
        self.cranovision_train_worker_seeds = list(tr_seeds)
        self.cranovision_val_worker_seeds = list(va_seeds)

        if allowed_num_processes == 0:
            mt_gen_train = SingleThreadedAugmenter(dl_tr, None)
            mt_gen_val = SingleThreadedAugmenter(dl_val, None)
            mt_gen_train.seeds = list(tr_seeds)
            mt_gen_val.seeds = list(va_seeds)
            _cranovision_apply_seed(tr_seeds[0])
            _ = next(mt_gen_train)
            _cranovision_apply_seed(va_seeds[0])
            _ = next(mt_gen_val)
            # Re-seed active train RNG deterministically for subsequent single-threaded iterations
            _cranovision_apply_seed(tr_seeds[0] ^ 0x5A5A5A5A)
        else:
            mt_gen_train = NonDetMultiThreadedAugmenter(
                data_loader=dl_tr,
                transform=None,
                num_processes=allowed_num_processes,
                num_cached=max(6, allowed_num_processes // 2),
                seeds=tr_seeds,
                pin_memory=self.device.type == "cuda",
                wait_time=0.002,
            )
            mt_gen_val = NonDetMultiThreadedAugmenter(
                data_loader=dl_val,
                transform=None,
                num_processes=n_val_proc,
                num_cached=max(3, allowed_num_processes // 4),
                seeds=va_seeds,
                pin_memory=self.device.type == "cuda",
                wait_time=0.002,
            )
            _ = next(mt_gen_train)
            _ = next(mt_gen_val)
        return mt_gen_train, mt_gen_val
'''
    return trainer_name, src


def install_nnunet_seeded_save_every_epoch_trainer_v2(
    seed: int = NNUNET_REPRO_SEED_DEFAULT,
) -> Dict[str, Any]:
    """
    Idempotently install ``nnUNetTrainer_50epochs_SaveEveryEpoch_Seed<seed>`` into
    the active ``nnunetv2`` package so both ``nnUNetv2_train -tr ...`` and
    ``nnUNetv2_predict -tr ...`` discover it automatically.
    """
    import importlib
    import nnunetv2
    from nnunetv2.utilities.find_class_by_name import recursive_find_python_class

    seed_int = int(seed)
    if seed_int < 0 or seed_int >= 2**31:
        raise ValueError(f"Explicit seed must be in [0, 2^31 - 1], got {seed_int}")

    # Ensure base SaveEveryEpoch trainer is installed first
    install_nnunet_save_every_epoch_trainer_v2()

    trainer_name, src = _render_seeded_trainer_source_v2(seed_int)
    pkg_root = Path(nnunetv2.__file__).resolve().parent
    target_path = (
        pkg_root
        / "training"
        / "nnUNetTrainer"
        / "variants"
        / "training_length"
        / f"{trainer_name}.py"
    )
    if not target_path.is_file() or target_path.read_text(encoding="utf-8") != src:
        target_path.write_text(src, encoding="utf-8")
        importlib.invalidate_caches()

    cls = recursive_find_python_class(
        str(pkg_root / "training" / "nnUNetTrainer"),
        trainer_name,
        current_module="nnunetv2.training.nnUNetTrainer",
    )
    if cls is None:
        raise RuntimeError(f"Failed to discover installed seeded nnU-Net trainer {trainer_name!r}")
    return {
        "trainer_name": trainer_name,
        "seed": seed_int,
        "installed_path": str(target_path),
        "discovered_class": f"{cls.__module__}.{cls.__name__}",
    }


def verify_output_isolation_v2(
    *,
    new_work_root: Path,
    reference_work_root: Path,
    new_trainer: str,
    reference_trainer: str = NNUNET_PILOT_TRAINER,
) -> Dict[str, Any]:
    """Verify strict output-directory and trainer-name isolation from the original pilot."""
    nr = Path(new_work_root).resolve()
    rr = Path(reference_work_root).resolve()
    if nr == rr:
        raise RuntimeError(f"OUTPUT ISOLATION VIOLATION: new_work_root == reference_work_root ({nr})")
    try:
        nr.relative_to(rr)
        raise RuntimeError(f"OUTPUT ISOLATION VIOLATION: new_work_root ({nr}) is nested inside reference ({rr})")
    except ValueError:
        pass
    try:
        rr.relative_to(nr)
        raise RuntimeError(f"OUTPUT ISOLATION VIOLATION: reference ({rr}) is nested inside new_work_root ({nr})")
    except ValueError:
        pass
    if str(new_trainer) == str(reference_trainer):
        raise RuntimeError(f"OUTPUT ISOLATION VIOLATION: new_trainer == reference_trainer ({new_trainer})")
    return {
        "isolated": True,
        "new_work_root": str(nr),
        "reference_work_root": str(rr),
        "new_trainer": str(new_trainer),
        "reference_trainer": str(reference_trainer),
    }


def verify_nnunet_plan_equivalence_v2(
    *,
    nnunet_preprocessed_root: Path,
    reference_contract: Mapping[str, Any] = NNUNET_FOLD0_REFERENCE_PLAN_CONTRACT_V2,
    dataset_name: str = NNUNET_DATASET_NAME,
    intensity_rtol: float = 1e-4,
    intensity_atol: float = 1e-4,
) -> Dict[str, Any]:
    """
    Verify that a prepared ``nnUNet_preprocessed/<dataset_name>/`` folder matches
    the original training-only Fold 0 frozen plan contract (reporting both exact
    SHA-256 identity and strict structural equivalence of all load-bearing fields).
    Raises ``RuntimeError`` on any structural mismatch.
    """
    pp_dir = Path(nnunet_preprocessed_root) / dataset_name
    fp_path = pp_dir / "dataset_fingerprint.json"
    pl_path = pp_dir / "nnUNetPlans.json"
    if not fp_path.is_file() or not pl_path.is_file():
        raise FileNotFoundError(f"Missing fingerprint or plans in {pp_dir}")

    fp = json.loads(fp_path.read_text(encoding="utf-8"))
    pl = json.loads(pl_path.read_text(encoding="utf-8"))
    fp_sha = _sha256_file(fp_path)
    pl_sha = _sha256_file(pl_path)

    mismatches: List[str] = []
    n_shapes = len(fp.get("shapes_after_crop", []))
    if n_shapes != int(reference_contract["n_fingerprinted_shapes"]):
        mismatches.append(f"n_fingerprinted_shapes={n_shapes} != {reference_contract['n_fingerprinted_shapes']}")

    for key in (
        "dataset_name",
        "plans_name",
        "image_reader_writer",
        "original_median_spacing_after_transp",
        "original_median_shape_after_transp",
        "transpose_forward",
        "transpose_backward",
    ):
        if pl.get(key) != reference_contract[key]:
            mismatches.append(f"plans[{key!r}]={pl.get(key)!r} != {reference_contract[key]!r}")

    cfg_name = str(reference_contract["configuration_name"])
    cfg_now = pl.get("configurations", {}).get(cfg_name)
    cfg_ref = reference_contract["configuration_3d_fullres"]
    if cfg_now is None:
        mismatches.append(f"Missing configuration {cfg_name!r} in nnUNetPlans.json")
    else:
        for k in (
            "data_identifier",
            "preprocessor_name",
            "batch_size",
            "patch_size",
            "spacing",
            "normalization_schemes",
            "use_mask_for_norm",
            "batch_dice",
        ):
            if cfg_now.get(k) != cfg_ref[k]:
                mismatches.append(f"{cfg_name}[{k!r}]={cfg_now.get(k)!r} != {cfg_ref[k]!r}")
        arch_now = cfg_now.get("architecture", {})
        arch_ref = cfg_ref["architecture"]
        if arch_now.get("network_class_name") != arch_ref["network_class_name"]:
            mismatches.append(
                f"architecture.network_class_name={arch_now.get('network_class_name')!r} != {arch_ref['network_class_name']!r}"
            )
        ak_now = arch_now.get("arch_kwargs", {})
        for ak, aval in arch_ref["arch_kwargs"].items():
            if ak_now.get(ak) != aval:
                mismatches.append(f"arch_kwargs[{ak!r}]={ak_now.get(ak)!r} != {aval!r}")

    fg_now = pl.get("foreground_intensity_properties_per_channel", {})
    for ch, stats_ref in reference_contract["foreground_intensity_properties_per_channel"].items():
        stats_now = fg_now.get(ch)
        if stats_now is None:
            mismatches.append(f"Missing foreground_intensity_properties_per_channel[{ch!r}]")
            continue
        for sk, sval in stats_ref.items():
            cur = float(stats_now.get(sk, float("nan")))
            if not np.isclose(cur, float(sval), rtol=intensity_rtol, atol=intensity_atol):
                mismatches.append(f"channel {ch} {sk}={cur} != {sval}")

    if mismatches:
        raise RuntimeError(
            "PLAN EQUIVALENCE CHECK FAILED against original Fold 0 frozen plans:\n  - "
            + "\n  - ".join(mismatches)
        )

    return {
        "plan_equivalent": True,
        "dataset_fingerprint_sha256": fp_sha,
        "plans_sha256": pl_sha,
        "fingerprint_sha256_identical": fp_sha == reference_contract["dataset_fingerprint_sha256"],
        "plans_sha256_identical": pl_sha == reference_contract["plans_sha256"],
        "n_fingerprinted_shapes": n_shapes,
        "patch_size": list(cfg_now["patch_size"]),
        "batch_size": int(cfg_now["batch_size"]),
    }


def resolve_or_reuse_frozen_nnunet_preprocessed_v2(
    *,
    candidate_preprocessed_roots: Sequence[Path],
    target_preprocessed_root: Path,
    fold0: Mapping[str, Any],
    reference_contract: Mapping[str, Any] = NNUNET_FOLD0_REFERENCE_PLAN_CONTRACT_V2,
    dataset_name: str = NNUNET_DATASET_NAME,
    configuration_data_id: str = "nnUNetPlans_3d_fullres",
) -> Dict[str, Any]:
    """
    Inspect candidate existing ``nnUNet_preprocessed`` roots for a verified,
    complete frozen Fold 0 preprocessed dataset (matching the reference plan
    contract, exact ``splits_final.json``, and all 159 preprocessed + ``gt_segmentations``
    files with zero outer-test cases). If found, safely link/copy it into
    ``target_preprocessed_root`` without mutating the source; otherwise return
    ``reused=False`` so the caller generates it from training scans only.
    """
    target_root = Path(target_preprocessed_root)
    target_ds = target_root / dataset_name
    train_set = set(fold0["train_cases"])
    val_set = set(fold0["val_cases"])
    test_set = set(fold0["test_cases_locked"])
    expected_cases = train_set | val_set

    checked: List[Dict[str, Any]] = []
    for cand_root in candidate_preprocessed_roots:
        cand_root = Path(cand_root)
        cand_ds = cand_root / dataset_name
        if not cand_ds.is_dir():
            checked.append({"candidate": str(cand_ds), "status": "not_found"})
            continue
        try:
            eq = verify_nnunet_plan_equivalence_v2(
                nnunet_preprocessed_root=cand_root,
                reference_contract=reference_contract,
                dataset_name=dataset_name,
            )
            splits_p = cand_ds / "splits_final.json"
            data_dir = cand_ds / configuration_data_id
            gt_dir = cand_ds / "gt_segmentations"
            if not (splits_p.is_file() and data_dir.is_dir() and gt_dir.is_dir()):
                checked.append({"candidate": str(cand_ds), "status": "incomplete_subdirs"})
                continue

            splits = json.loads(splits_p.read_text(encoding="utf-8"))
            if not (
                isinstance(splits, list)
                and len(splits) >= 1
                and set(splits[0].get("train", [])) == train_set
                and set(splits[0].get("val", [])) == val_set
            ):
                checked.append({"candidate": str(cand_ds), "status": "splits_mismatch"})
                continue

            # Check preprocessed .pkl/.b2nd or .npz files cover all 159 train+val cases and 0 outer test
            pkl_ids = {p.stem for p in data_dir.glob("*.pkl")}
            if not expected_cases.issubset(pkl_ids) or (pkl_ids & test_set):
                checked.append({"candidate": str(cand_ds), "status": "preprocessed_cases_incomplete_or_leak"})
                continue

            gt_ids = {p.name.replace(".nii.gz", "").replace(".nii", "") for p in gt_dir.iterdir() if p.is_file()}
            if not expected_cases.issubset(gt_ids) or (gt_ids & test_set):
                checked.append({"candidate": str(cand_ds), "status": "gt_segmentations_incomplete_or_leak"})
                continue

            # Verified complete! Materialize into target_ds if different from cand_ds
            if cand_ds.resolve() != target_ds.resolve():
                target_ds.mkdir(parents=True, exist_ok=True)
                for item in cand_ds.iterdir():
                    dst = target_ds / item.name
                    if dst.exists() or dst.is_symlink():
                        continue
                    if item.is_dir():
                        try:
                            dst.symlink_to(item.resolve(), target_is_directory=True)
                        except OSError:
                            shutil.copytree(str(item), str(dst))
                    else:
                        shutil.copy2(str(item), str(dst))

            return {
                "reused": True,
                "source_preprocessed_root": str(cand_root),
                "target_preprocessed_root": str(target_root),
                "plan_equivalence": eq,
                "n_preprocessed_cases_verified": len(expected_cases),
                "n_gt_segmentations_verified": len(gt_ids),
                "outer_test_locked": True,
                "checked_candidates": checked,
            }
        except Exception as exc:
            checked.append({"candidate": str(cand_ds), "status": f"rejected: {exc}"})

    return {
        "reused": False,
        "source_preprocessed_root": None,
        "target_preprocessed_root": str(target_root),
        "checked_candidates": checked,
    }


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _resolve_brats_case_files(raw_data_dir: Path, case_id: str) -> Tuple[Dict[str, Path], str]:
    """Locate the 4 MRI modalities and segmentation file for a BraTS-GLI 2024 case."""
    cdir = Path(raw_data_dir) / case_id
    if not cdir.is_dir():
        raise FileNotFoundError(f"Case directory missing: {cdir}")

    detected_ext: Optional[str] = None
    paths: Dict[str, Path] = {}
    for role in (*MODALITY_ORDER_V2, "seg"):
        found: Optional[Path] = None
        for ext in (".nii", ".nii.gz"):
            cand = cdir / f"{case_id}-{role}{ext}"
            if cand.is_file():
                found = cand
                if detected_ext is None:
                    detected_ext = ext
                elif detected_ext != ext:
                    raise ValueError(
                        f"Mixed file endings inside {case_id}: expected {detected_ext}, found {ext} for {role}."
                    )
                break
        if found is None:
            raise FileNotFoundError(f"Missing {case_id}-{role}.nii[.gz] under {cdir}")
        paths[role] = found
    assert detected_ext is not None
    return paths, detected_ext


def _link_or_copy(src: Path, dst: Path, *, mode: str = "symlink") -> str:
    """Create a symlink (preferred on Kaggle Linux, zero data duplication), or fallback copy if requested."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() or dst.is_symlink():
        if dst.is_symlink() and dst.resolve() == src.resolve():
            return "symlink_existing"
        raise FileExistsError(f"Refusing to overwrite existing destination file: {dst}")
    if mode == "symlink":
        try:
            os.symlink(str(src.resolve()), str(dst))
            return "symlink"
        except OSError:
            # Windows non-admin fallback for small synthetic unit-test fixtures only
            shutil.copy2(str(src), str(dst))
            return "copy_fallback"
    elif mode == "hardlink":
        os.link(str(src), str(dst))
        return "hardlink"
    elif mode == "copy":
        shutil.copy2(str(src), str(dst))
        return "copy"
    raise ValueError(f"Unsupported link mode: {mode!r}")


# ══════════════════════════════════════════════════════════════════════════════
# 1. MANIFEST LOADING & STRICT FOLD 0 PARTITION VERIFICATION
# ══════════════════════════════════════════════════════════════════════════════


def load_fold0_manifest_partition_v2(
    manifest_path: Path,
    *,
    expected_train_patients: int = 23,
    expected_train_scans: int = 118,
    expected_val_patients: int = 8,
    expected_val_scans: int = 41,
    expected_test_patients: int = 8,
    expected_test_scans: int = 41,
    strict_brats_counts: bool = True,
) -> Dict[str, Any]:
    """
    Load the verified CranioVision 5-fold patient-grouped manifest and return
    Fold 0 partitions with strict patient-disjointness and outer-test lock checks.
    """
    manifest = load_verified_manifest_v2(manifest_path)
    f0 = manifest["folds"][0]
    train_pts = sorted(f0["train_patients"])
    val_pts = sorted(f0["val_patients"])
    test_pts = sorted(f0["test_patients"])
    train_cases = sorted(f0["train_cases"])
    val_cases = sorted(f0["val_cases"])
    test_cases = sorted(f0["test_cases"])

    if set(train_pts) & set(val_pts) or set(train_pts) & set(test_pts) or set(val_pts) & set(test_pts):
        raise ValueError("Patient leakage detected across Fold 0 train/val/test partitions!")
    if set(train_cases) & set(val_cases) or set(train_cases) & set(test_cases) or set(val_cases) & set(test_cases):
        raise ValueError("Scan leakage detected across Fold 0 train/val/test partitions!")

    if strict_brats_counts:
        assert len(train_pts) == expected_train_patients and len(train_cases) == expected_train_scans
        assert len(val_pts) == expected_val_patients and len(val_cases) == expected_val_scans
        assert len(test_pts) == expected_test_patients and len(test_cases) == expected_test_scans

    case_to_patient: Dict[str, str] = {}
    for cid in train_cases + val_cases + test_cases:
        parts = cid.rsplit("-", 1)
        case_to_patient[cid] = parts[0] if len(parts) == 2 else cid

    return {
        "manifest_id": manifest["manifest_id"],
        "manifest_structure_sha256": manifest["manifest_structure_sha256"],
        "fold": 0,
        "train_patients": train_pts,
        "val_patients": val_pts,
        "test_patients_locked": test_pts,
        "train_cases": train_cases,
        "val_cases": val_cases,
        "test_cases_locked": test_cases,
        "case_to_patient": case_to_patient,
        "outer_test_locked": True,
    }


# ══════════════════════════════════════════════════════════════════════════════
# 2. ZERO-LEAKAGE TWO-PHASE nnU-Net v2 DATASET STAGING & FROZEN-PLAN VERIFICATION
# ══════════════════════════════════════════════════════════════════════════════


def stage_nnunet_fold0_train_only_raw_v2(
    *,
    raw_data_dir: Path,
    nnunet_raw_root: Path,
    fold0: Mapping[str, Any],
    dataset_name: str = NNUNET_DATASET_NAME,
    link_mode: str = "symlink",
) -> Dict[str, Any]:
    """
    Phase A (Train-only raw dataset for fingerprinting & planning):
    Stages ONLY Fold 0 training scans into ``nnUNet_raw/<dataset_name>/{imagesTr,labelsTr}``.
    Validation and outer-test scans are strictly excluded so ``nnUNetv2_extract_fingerprint``
    and ``nnUNetv2_plan_experiment`` see training data ONLY.
    """
    ds_dir = Path(nnunet_raw_root) / dataset_name
    images_tr = ds_dir / "imagesTr"
    labels_tr = ds_dir / "labelsTr"
    if ds_dir.exists() and any(ds_dir.iterdir()):
        raise FileExistsError(
            f"Refusing to overwrite non-empty nnUNet raw dataset dir: {ds_dir}. "
            "Use a clean directory or inspect existing staged artifacts."
        )
    images_tr.mkdir(parents=True, exist_ok=True)
    labels_tr.mkdir(parents=True, exist_ok=True)

    train_cases = list(fold0["train_cases"])
    val_set = set(fold0["val_cases"])
    test_set = set(fold0["test_cases_locked"])

    file_ending: Optional[str] = None
    link_methods: Dict[str, int] = defaultdict(int)
    for cid in train_cases:
        if cid in val_set or cid in test_set:
            raise ValueError(f"Leakage guard triggered: {cid} is in val or outer-test!")
        cfiles, ext = _resolve_brats_case_files(raw_data_dir, cid)
        if file_ending is None:
            file_ending = ext
        elif file_ending != ext:
            raise ValueError(f"Inconsistent file ending across cases: {file_ending} vs {ext} ({cid}).")
        for ch_idx, mod in enumerate(MODALITY_ORDER_V2):
            m = _link_or_copy(cfiles[mod], images_tr / f"{cid}_{ch_idx:04d}{file_ending}", mode=link_mode)
            link_methods[m] += 1
        m_seg = _link_or_copy(cfiles["seg"], labels_tr / f"{cid}{file_ending}", mode=link_mode)
        link_methods[m_seg] += 1

    assert file_ending is not None
    dataset_json = {
        "channel_names": dict(NNUNET_CHANNEL_NAMES),
        "labels": dict(NNUNET_LABELS_MAP),
        "numTraining": len(train_cases),
        "file_ending": file_ending,
        "overwrite_image_reader_writer": "NibabelIOWithReorient",
        "_cranovision_provenance": {
            "adapter_version": NNUNET_PILOT_ADAPTER_VERSION,
            "staging_phase": "phase_a_train_only_for_fingerprinting_and_planning",
            "manifest_id": fold0["manifest_id"],
            "manifest_structure_sha256": fold0["manifest_structure_sha256"],
            "n_train_patients": len(fold0["train_patients"]),
            "n_train_scans": len(train_cases),
            "val_excluded_during_planning": True,
            "outer_test_locked": True,
        },
    }
    (ds_dir / "dataset.json").write_text(json.dumps(dataset_json, indent=2), encoding="utf-8")

    staged_labels = {p.name[:-len(file_ending)] for p in labels_tr.iterdir() if p.is_file() or p.is_symlink()}
    assert staged_labels == set(train_cases)
    assert len(staged_labels & val_set) == 0
    assert len(staged_labels & test_set) == 0

    return {
        "dataset_dir": str(ds_dir),
        "file_ending": file_ending,
        "n_train_cases_staged": len(train_cases),
        "n_val_cases_staged": 0,
        "n_outer_test_cases_staged": 0,
        "link_methods": dict(link_methods),
        "dataset_json_path": str(ds_dir / "dataset.json"),
    }


def record_frozen_nnunet_plan_hashes_v2(
    *,
    nnunet_preprocessed_root: Path,
    dataset_name: str = NNUNET_DATASET_NAME,
    plans_filename: str = "nnUNetPlans.json",
) -> Dict[str, Any]:
    """Record SHA-256 hashes of train-only dataset_fingerprint.json and nnUNetPlans.json."""
    pp_dir = Path(nnunet_preprocessed_root) / dataset_name
    fp_path = pp_dir / "dataset_fingerprint.json"
    pl_path = pp_dir / plans_filename
    if not fp_path.is_file() or not pl_path.is_file():
        raise FileNotFoundError(
            f"Expected train-only fingerprint and plans under {pp_dir} ({fp_path.name}, {pl_path.name})."
        )
    fp_obj = json.loads(fp_path.read_text(encoding="utf-8"))
    pl_obj = json.loads(pl_path.read_text(encoding="utf-8"))
    record = {
        "dataset_name": dataset_name,
        "dataset_fingerprint_path": str(fp_path),
        "dataset_fingerprint_sha256": _sha256_file(fp_path),
        "plans_path": str(pl_path),
        "plans_sha256": _sha256_file(pl_path),
        "n_fingerprinted_shapes": len(fp_obj.get("shapes_after_crop", [])),
        "configurations_planned": sorted(pl_obj.get("configurations", {}).keys()),
    }
    (pp_dir / "cranovision_frozen_train_plan_hashes.json").write_text(
        json.dumps(record, indent=2), encoding="utf-8"
    )
    return record


def verify_frozen_nnunet_plan_hashes_v2(
    frozen_record: Mapping[str, Any],
) -> Dict[str, Any]:
    """Assert train-only fingerprint and plans files were NOT modified after validation preprocessing."""
    fp_now = _sha256_file(Path(frozen_record["dataset_fingerprint_path"]))
    pl_now = _sha256_file(Path(frozen_record["plans_path"]))
    if fp_now != frozen_record["dataset_fingerprint_sha256"]:
        raise RuntimeError(
            "DATA LEAKAGE GUARD FAILED: dataset_fingerprint.json changed after train-only freeze!"
        )
    if pl_now != frozen_record["plans_sha256"]:
        raise RuntimeError(
            "DATA LEAKAGE GUARD FAILED: nnUNetPlans.json changed after train-only freeze!"
        )
    return {
        "fingerprint_unchanged": True,
        "plans_unchanged": True,
        "dataset_fingerprint_sha256": fp_now,
        "plans_sha256": pl_now,
    }


def stage_nnunet_fold0_val_after_frozen_plan_v2(
    *,
    raw_data_dir: Path,
    nnunet_raw_root: Path,
    fold0: Mapping[str, Any],
    frozen_record: Mapping[str, Any],
    dataset_name: str = NNUNET_DATASET_NAME,
    link_mode: str = "symlink",
) -> Dict[str, Any]:
    """
    Phase C (Post-freeze inner-validation staging):
    Verify train-only plan hashes are frozen, then stage ONLY the 41 Fold 0
    inner-validation scans into ``imagesTr`` / ``labelsTr`` plus a clean
    ``imagesVal_fold0/`` folder for ``nnUNetv2_predict``. Outer-test cases remain
    strictly absent.
    """
    verify_frozen_nnunet_plan_hashes_v2(frozen_record)

    ds_dir = Path(nnunet_raw_root) / dataset_name
    ds_json_path = ds_dir / "dataset.json"
    ds_json = json.loads(ds_json_path.read_text(encoding="utf-8"))
    file_ending = str(ds_json["file_ending"])

    images_tr = ds_dir / "imagesTr"
    labels_tr = ds_dir / "labelsTr"
    images_val_predict = ds_dir / "imagesVal_fold0"
    images_val_predict.mkdir(parents=True, exist_ok=True)

    train_set = set(fold0["train_cases"])
    val_cases = list(fold0["val_cases"])
    test_set = set(fold0["test_cases_locked"])

    for cid in val_cases:
        if cid in train_set or cid in test_set:
            raise ValueError(f"Leakage guard triggered for val case {cid}!")
        cfiles, ext = _resolve_brats_case_files(raw_data_dir, cid)
        if ext != file_ending:
            raise ValueError(f"Val case {cid} file_ending {ext} != {file_ending}")
        for ch_idx, mod in enumerate(MODALITY_ORDER_V2):
            _link_or_copy(cfiles[mod], images_tr / f"{cid}_{ch_idx:04d}{file_ending}", mode=link_mode)
            _link_or_copy(cfiles[mod], images_val_predict / f"{cid}_{ch_idx:04d}{file_ending}", mode=link_mode)
        _link_or_copy(cfiles["seg"], labels_tr / f"{cid}{file_ending}", mode=link_mode)

    ds_json["numTraining"] = len(train_set) + len(val_cases)
    ds_json["_cranovision_provenance"]["staging_phase"] = "phase_c_train_plus_inner_val_after_frozen_plan"
    ds_json["_cranovision_provenance"]["n_val_patients"] = len(fold0["val_patients"])
    ds_json["_cranovision_provenance"]["n_val_scans"] = len(val_cases)
    ds_json["_cranovision_provenance"]["frozen_train_fingerprint_sha256"] = frozen_record["dataset_fingerprint_sha256"]
    ds_json["_cranovision_provenance"]["frozen_train_plans_sha256"] = frozen_record["plans_sha256"]
    ds_json_path.write_text(json.dumps(ds_json, indent=2), encoding="utf-8")

    staged_labels = {p.name[:-len(file_ending)] for p in labels_tr.iterdir() if p.is_file() or p.is_symlink()}
    assert staged_labels == (train_set | set(val_cases))
    assert len(staged_labels & test_set) == 0

    return {
        "dataset_dir": str(ds_dir),
        "images_val_predict_dir": str(images_val_predict),
        "n_train_plus_val_staged": len(staged_labels),
        "n_outer_test_staged": 0,
        "frozen_plan_check": verify_frozen_nnunet_plan_hashes_v2(frozen_record),
    }


def write_nnunet_fold0_splits_final_v2(
    *,
    nnunet_preprocessed_root: Path,
    fold0: Mapping[str, Any],
    dataset_name: str = NNUNET_DATASET_NAME,
) -> Dict[str, Any]:
    """
    Write deterministic ``splits_final.json`` into ``nnUNet_preprocessed/<dataset_name>/``
    matching our exact patient-grouped Fold 0 train/val partition (never random splits,
    zero outer-test cases).
    """
    pp_dir = Path(nnunet_preprocessed_root) / dataset_name
    pp_dir.mkdir(parents=True, exist_ok=True)
    train_cases = sorted(fold0["train_cases"])
    val_cases = sorted(fold0["val_cases"])
    test_set = set(fold0["test_cases_locked"])
    assert len(set(train_cases) & set(val_cases)) == 0
    assert len((set(train_cases) | set(val_cases)) & test_set) == 0

    splits_payload = [{"train": train_cases, "val": val_cases}]
    splits_path = pp_dir / "splits_final.json"
    splits_path.write_text(json.dumps(splits_payload, indent=2), encoding="utf-8")
    return {
        "splits_final_path": str(splits_path),
        "splits_final_sha256": _sha256_file(splits_path),
        "n_folds_written": 1,
        "fold0_train_cases": len(train_cases),
        "fold0_val_cases": len(val_cases),
        "outer_test_cases_in_splits": 0,
    }


def stage_val_gt_segmentations_v2(
    *,
    nnunet_raw_root: Path,
    nnunet_preprocessed_root: Path,
    fold0: Mapping[str, Any],
    frozen_record: Mapping[str, Any],
    dataset_name: str = NNUNET_DATASET_NAME,
) -> Dict[str, Any]:
    """
    Populate ``nnUNet_preprocessed/<dataset_name>/gt_segmentations/`` with the
    Fold 0 inner-validation native reference masks so nnU-Net v2's post-training
    ``perform_actual_validation`` scoring succeeds without touching frozen plans
    or leaking outer-test masks.
    """
    verify_frozen_nnunet_plan_hashes_v2(frozen_record)

    ds_raw = Path(nnunet_raw_root) / dataset_name
    ds_pp = Path(nnunet_preprocessed_root) / dataset_name
    dataset_json = json.loads((ds_raw / "dataset.json").read_text(encoding="utf-8"))
    file_ending = str(dataset_json["file_ending"])

    gt_dir = ds_pp / "gt_segmentations"
    gt_dir.mkdir(parents=True, exist_ok=True)

    val_cases = sorted(fold0["val_cases"])
    test_set = set(fold0["test_cases_locked"])
    copied = 0
    already_present = 0
    for cid in val_cases:
        if cid in test_set:
            raise ValueError(f"OUTER-TEST LOCK VIOLATION: {cid} is in outer test!")
        src = ds_raw / "labelsTr" / f"{cid}{file_ending}"
        if not src.is_file():
            raise FileNotFoundError(f"Missing staged val label mask: {src}")
        dst = gt_dir / f"{cid}{file_ending}"
        if dst.is_file():
            already_present += 1
        else:
            shutil.copy2(str(src.resolve()), str(dst))
            copied += 1

    # Guard: ensure every val mask is present and ZERO outer-test masks exist in gt_segmentations/
    gt_names = {p.name[:-len(file_ending)] for p in gt_dir.iterdir() if p.is_file() and p.name.endswith(file_ending)}
    missing_val = sorted(set(val_cases) - gt_names)
    leaked_test = sorted(gt_names & test_set)
    if missing_val:
        raise RuntimeError(f"gt_segmentations missing inner-val masks: {missing_val[:10]}")
    if leaked_test:
        raise RuntimeError(f"OUTER-TEST LOCK VIOLATION in gt_segmentations: {leaked_test[:10]}")

    post_check = verify_frozen_nnunet_plan_hashes_v2(frozen_record)
    return {
        "gt_segmentations_dir": str(gt_dir),
        "n_val_gt_copied": copied,
        "n_val_gt_already_present": already_present,
        "n_val_gt_verified": len(val_cases),
        "n_total_gt_segmentations": len(gt_names),
        "n_outer_test_gt_present": 0,
        "frozen_plan_post_check": post_check,
    }


def preprocess_val_cases_with_frozen_plans_v2(
    *,
    nnunet_raw_root: Path,
    nnunet_preprocessed_root: Path,
    fold0: Mapping[str, Any],
    frozen_record: Mapping[str, Any],
    dataset_name: str = NNUNET_DATASET_NAME,
    configuration_name: str = NNUNET_PILOT_CONFIG,
    plans_filename: str = "nnUNetPlans.json",
) -> Dict[str, Any]:
    """
    Preprocess ONLY the Fold 0 inner-validation cases using nnU-Net v2's
    ``DefaultPreprocessor`` driven strictly by the frozen training plans
    (``nnUNetPlans.json``), AND populate ``gt_segmentations/`` with the 41
    inner-validation native reference masks required by nnU-Net's post-training
    scoring. Never calls fingerprint extraction or planning. Asserts fingerprint
    and plan SHA-256 hashes remain bit-identical afterward.
    """
    verify_frozen_nnunet_plan_hashes_v2(frozen_record)
    from nnunetv2.preprocessing.preprocessors.default_preprocessor import DefaultPreprocessor
    from nnunetv2.utilities.plans_handling.plans_handler import PlansManager

    ds_raw = Path(nnunet_raw_root) / dataset_name
    ds_pp = Path(nnunet_preprocessed_root) / dataset_name
    dataset_json = json.loads((ds_raw / "dataset.json").read_text(encoding="utf-8"))
    plans_manager = PlansManager(str(ds_pp / plans_filename))
    config_manager = plans_manager.get_configuration(configuration_name)
    out_dir = ds_pp / config_manager.data_identifier
    out_dir.mkdir(parents=True, exist_ok=True)
    (ds_pp / "dataset.json").write_text(json.dumps(dataset_json, indent=2), encoding="utf-8")

    file_ending = str(dataset_json["file_ending"])
    preprocessor = DefaultPreprocessor(verbose=False)
    val_cases = sorted(fold0["val_cases"])
    t0 = time.perf_counter()
    for cid in val_cases:
        img_files = [str(ds_raw / "imagesTr" / f"{cid}_{ch:04d}{file_ending}") for ch in range(len(MODALITY_ORDER_V2))]
        seg_file = str(ds_raw / "labelsTr" / f"{cid}{file_ending}")
        out_stub = str(out_dir / cid)
        preprocessor.run_case_save(out_stub, img_files, seg_file, plans_manager, config_manager, dataset_json)

    gt_staging = stage_val_gt_segmentations_v2(
        nnunet_raw_root=nnunet_raw_root,
        nnunet_preprocessed_root=nnunet_preprocessed_root,
        fold0=fold0,
        frozen_record=frozen_record,
        dataset_name=dataset_name,
    )

    post_check = verify_frozen_nnunet_plan_hashes_v2(frozen_record)
    return {
        "n_val_cases_preprocessed": len(val_cases),
        "configuration": configuration_name,
        "output_dir": str(out_dir),
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
        "gt_segmentations_staging": gt_staging,
        "frozen_plan_post_check": post_check,
    }


# ══════════════════════════════════════════════════════════════════════════════
# 3. KAGGLE T4 FEASIBILITY PILOT SPEC & ACTUAL TRAINER-STEP PREFLIGHT PROBE
# ══════════════════════════════════════════════════════════════════════════════


def build_nnunet_fold0_pilot_spec_v2(
    *,
    fold0: Mapping[str, Any],
    trainer_name: str = NNUNET_PILOT_TRAINER,
    num_epochs: int = 50,
    iterations_per_epoch: int = 250,
    gpu_memory_target_gb: float = NNUNET_T4_GPU_MEMORY_TARGET_GB,
) -> Dict[str, Any]:
    """Return the explicit Kaggle T4 nnU-Net v2 Fold 0 feasibility pilot specification."""
    total_updates = int(num_epochs) * int(iterations_per_epoch)
    return {
        "adapter_version": NNUNET_PILOT_ADAPTER_VERSION,
        "official_references": dict(NNUNET_OFFICIAL_REFERENCES),
        "experiment_type": "REDUCED_BUDGET_DEVELOPMENT_PILOT_AND_PIPELINE_COMPARISON",
        "dataset_id": NNUNET_DATASET_ID,
        "dataset_name": NNUNET_DATASET_NAME,
        "configuration": NNUNET_PILOT_CONFIG,
        "planner": NNUNET_PILOT_PLANNER,
        "trainer": trainer_name,
        "base_trainer": NNUNET_PILOT_BASE_TRAINER,
        "save_every_epochs": 1,
        "gpu_memory_target_gb": float(gpu_memory_target_gb),
        "target_hardware": "Kaggle NVIDIA Tesla T4 (15 GB VRAM, ~9-12 h session ceiling, 20 GB /kaggle/working)",
        "package_requirements": [
            NNUNET_V2_PINNED_SPEC,
            f"Python {NNUNET_V2_REQUIRES_PYTHON}",
            "torch>=2.1.2,!=2.9.* (preserve Kaggle preinstalled CUDA wheel)",
            "nibabel",
            "SimpleITK>=2.2.1",
            "batchgeneratorsv2>=0.3.0",
            "acvl-utils<0.3,>=0.2.3",
            "blosc2>=3.0.0b1",
        ],
        "storage_estimate_gb": {
            "nnUNet_raw_symlinks": 0.005,
            "nnUNet_preprocessed_159_cases_3d_fullres": "1.8 - 3.2 GB",
            "nnUNet_results_checkpoints_and_41_val_preds": "0.6 - 1.2 GB",
            "total_estimated_working_gb": "2.5 - 4.5 GB (within 20 GB Kaggle /kaggle/working limit)",
        },
        "partition_contract": {
            "manifest_id": fold0["manifest_id"],
            "manifest_structure_sha256": fold0["manifest_structure_sha256"],
            "train_patients": len(fold0["train_patients"]),
            "train_scans": len(fold0["train_cases"]),
            "val_patients": len(fold0["val_patients"]),
            "val_scans": len(fold0["val_cases"]),
            "outer_test_patients_locked": len(fold0["test_patients_locked"]),
            "outer_test_scans_locked": len(fold0["test_cases_locked"]),
            "train_only_fingerprinting_and_planning": True,
            "custom_splits_final_json": True,
            "nnunet_default_random_splits_disabled": True,
        },
        "training_budget_and_schedule": {
            "pilot_label": "REDUCED-BUDGET DEVELOPMENT PILOT (NOT standard 1000-epoch nnU-Net)",
            "num_epochs": int(num_epochs),
            "iterations_per_epoch": int(iterations_per_epoch),
            "total_optimizer_updates": total_updates,
            "standard_nnunet_recipe_updates": 250_000,
            "m3e_attention_unet_completed_updates": 3_186,
            "epoch_equivalence_warning": (
                "Do NOT equate nnU-Net epochs (250 iter/ep, batch_size=2) with CranioVision Attention U-Net "
                "epochs (118 iter/ep, batch_size=1), and do NOT treat this 50-epoch pilot as the full "
                "1000-epoch nnU-Net v2 benchmark."
            ),
            "validation_cadence": (
                "Online patch-level pseudo-Dice every epoch (50 val steps/ep, EMA smoothing) for nnU-Net "
                "checkpoint_best.pth; followed by full native-space sliding-window validation on BOTH "
                "checkpoint_best.pth and checkpoint_final.pth evaluated with CranioVision metrics_v2."
            ),
            "checkpoint_selection_policy": (
                "nnU-Net selects checkpoint_best.pth via online EMA foreground pseudo-Dice (distinct from "
                "M3E's exact native-space patient-averaged Macro-4 selection). Both checkpoint_best.pth and "
                "checkpoint_final.pth are evaluated and reported separately in CranioVision metrics_v2."
            ),
            "resume_policy": {
                "checkpoint_cadence": (
                    "Custom subclass nnUNetTrainer_50epochs_SaveEveryEpoch sets save_every=1 while preserving "
                    "num_epochs=50 (PolyLR over 50 epochs), writing checkpoint_latest.pth after every completed "
                    "epoch (epochs 0..48) and checkpoint_final.pth at epoch 49."
                ),
                "command": (
                    f"nnUNetv2_train {NNUNET_DATASET_ID} {NNUNET_PILOT_CONFIG} 0 "
                    f"-tr {trainer_name} --c"
                ),
                "fresh_kaggle_session_requirements": [
                    "1. Attach read-only BraTS raw dataset and re-run Phase A+C symlinks into writable nnUNet_raw/.",
                    "2. Copy/restore prior nnUNet_preprocessed/Dataset501_CranioVisionBraTSF0/ (including frozen dataset_fingerprint.json, nnUNetPlans.json, cranovision_frozen_train_plan_hashes.json, splits_final.json, and 3d_fullres data) into writable /kaggle/working.",
                    "3. Copy/restore prior nnUNet_results/Dataset501_CranioVisionBraTSF0/nnUNetTrainer_50epochs_SaveEveryEpoch__nnUNetPlans__3d_fullres/fold_0/ (containing checkpoint_latest.pth, checkpoint_best.pth, debug.json, and logs) into writable /kaggle/working.",
                    "4. Reinstall nnunetv2==2.6.4 and call install_nnunet_save_every_epoch_trainer_v2() before launching nnUNetv2_train ... --c.",
                    "5. Verify frozen fingerprint/plan SHA-256 hashes match before resuming; never re-run extract_fingerprint or plan_experiment.",
                ],
            },
        },
        "pipeline_comparison_disclosures": [
            "Architecture: nnU-Net v2 auto-configured PlainConvUNet (deep supervision, stride downsampling) vs M3E Attention U-Net (InstanceNorm3d, dropout=0.1).",
            "Optimizer & LR: nnU-Net SGD(lr=1e-2, Nesterov=0.99, PolyLR over 50 epochs) vs M3E AdamW(lr=1e-4, CosineAnnealingLR T_max=50).",
            "Loss: nnU-Net unweighted batch-Dice + unweighted CE with deep supervision vs M3E unweighted 4-class soft-Dice + NETC-weighted CE (1,5,1,1,1).",
            "Sampling & DA: nnU-Net oversample_foreground=0.33 + full 3D geometric/intensity/mirroring DA vs M3E patient-balanced sampler + conservative 3D DA.",
            "Checkpoint selection: nnU-Net online EMA pseudo-Dice vs M3E native-space patient-averaged Macro-4 All-State.",
        ],
    }


def _build_trainer_preflight_batch_v2(
    *,
    trainer: Any,
    batch_size: int,
    n_channels: int,
    n_classes: int,
    patch_size: Tuple[int, int, int],
) -> Dict[str, Any]:
    """Build a synthetic batch matching nnUNetTrainer.train_step (including deep-supervision target scales)."""
    import torch
    import torch.nn.functional as F

    x = torch.randn((batch_size, n_channels, *patch_size), dtype=torch.float32)
    y_full = torch.randint(0, n_classes, (batch_size, 1, *patch_size), dtype=torch.int64)

    if getattr(trainer, "enable_deep_supervision", False):
        ds_scales = trainer._get_deep_supervision_scales()
        targets: List[torch.Tensor] = []
        for sc in ds_scales:
            sz = tuple(max(1, int(round(p * s))) for p, s in zip(patch_size, sc))
            if sz == patch_size:
                targets.append(y_full)
            else:
                y_s = F.interpolate(y_full.float(), size=sz, mode="nearest").to(torch.int64)
                targets.append(y_s)
        return {"data": x, "target": targets}
    return {"data": x, "target": y_full}


def run_nnunet_t4_preflight_probe_v2(
    *,
    nnunet_preprocessed_root: Path,
    dataset_name: str = NNUNET_DATASET_NAME,
    configuration_name: str = NNUNET_PILOT_CONFIG,
    trainer_name: str = NNUNET_PILOT_TRAINER,
    n_warmup: int = 2,
    n_timed: int = 5,
    max_safe_vram_gb: float = 13.5,
    device_str: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Run a bounded synthetic preflight probe calling the selected nnU-Net trainer's
    ACTUAL ``train_step(batch)`` — exercising the configured ``DeepSupervisionWrapper``,
    ``DC_and_CE_loss``, AMP autocast, gradient clipping, grad_scaler, and SGD optimizer.

    Explicitly separates measured model-step timing from rough end-to-end runtime
    extrapolations (which exclude live CPU data-augmentation workers, disk I/O, and
    checkpoint serialization).
    """
    import torch
    import nnunetv2
    from nnunetv2.utilities.find_class_by_name import recursive_find_python_class

    if trainer_name == NNUNET_PILOT_TRAINER:
        install_nnunet_save_every_epoch_trainer_v2()
    elif trainer_name.startswith(NNUNET_REPRO_TRAINER_PREFIX):
        seed_suffix = trainer_name[len(NNUNET_REPRO_TRAINER_PREFIX):]
        install_nnunet_seeded_save_every_epoch_trainer_v2(seed=int(seed_suffix))

    use_device = device_str or ("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(use_device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU requested for preflight probe but torch.cuda.is_available() is False.")

    pp_dir = Path(nnunet_preprocessed_root) / dataset_name
    plans = json.loads((pp_dir / "nnUNetPlans.json").read_text(encoding="utf-8"))
    ds_json = json.loads((pp_dir / "dataset.json").read_text(encoding="utf-8"))
    cfg = plans["configurations"][configuration_name]
    patch_size = tuple(int(x) for x in cfg["patch_size"])
    batch_size = int(cfg["batch_size"])
    n_channels = len(ds_json["channel_names"])
    n_classes = len(ds_json["labels"])

    pkg_root = Path(nnunetv2.__file__).resolve().parent
    trainer_cls = recursive_find_python_class(
        str(pkg_root / "training" / "nnUNetTrainer"),
        trainer_name,
        current_module="nnunetv2.training.nnUNetTrainer",
    )
    if trainer_cls is None:
        raise RuntimeError(f"Could not locate nnU-Net trainer class {trainer_name!r}")

    trainer = trainer_cls(
        plans=plans,
        configuration=configuration_name,
        fold=0,
        dataset_json=ds_json,
        device=device,
    )
    trainer.initialize()
    trainer.network.train()

    batch = _build_trainer_preflight_batch_v2(
        trainer=trainer,
        batch_size=batch_size,
        n_channels=n_channels,
        n_classes=n_classes,
        patch_size=patch_size,
    )

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()

    last_loss_val: Optional[float] = None
    for _ in range(n_warmup):
        out = trainer.train_step(batch)
        last_loss_val = float(out["loss"])
    if device.type == "cuda":
        torch.cuda.synchronize()

    step_times: List[float] = []
    for _ in range(n_timed):
        t0 = time.perf_counter()
        out = trainer.train_step(batch)
        if device.type == "cuda":
            torch.cuda.synchronize()
        step_times.append(time.perf_counter() - t0)
        last_loss_val = float(out["loss"])

    peak_gb = float(torch.cuda.max_memory_allocated() / (1024.0**3)) if device.type == "cuda" else 0.0
    gpu_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu"
    gpu_total_gb = (
        round(torch.cuda.get_device_properties(0).total_memory / (1024.0**3), 2)
        if device.type == "cuda"
        else None
    )

    mean_step_s = float(np.mean(step_times))
    median_step_s = float(np.median(step_times))
    model_only_ep_s = mean_step_s * float(trainer.num_iterations_per_epoch)
    model_only_50ep_h = (model_only_ep_s * float(trainer.num_epochs)) / 3600.0
    est_25pct_overhead_ep_s = model_only_ep_s * 1.25
    est_25pct_overhead_50ep_h = (est_25pct_overhead_ep_s * float(trainer.num_epochs)) / 3600.0

    ds_enabled = bool(getattr(trainer, "enable_deep_supervision", False))
    n_ds_scales = len(batch["target"]) if isinstance(batch["target"], list) else 1
    loss_cls_name = type(trainer.loss).__name__
    opt_cls_name = type(trainer.optimizer).__name__
    amp_enabled = bool(device.type == "cuda" and trainer.grad_scaler is not None)
    num_epochs = int(trainer.num_epochs)
    save_every = int(trainer.save_every)

    del batch, trainer
    if device.type == "cuda":
        torch.cuda.empty_cache()

    return {
        "hardware": {
            "device": str(device),
            "gpu_name": gpu_name,
            "gpu_total_vram_gb": gpu_total_gb,
        },
        "trainer_config": {
            "configuration": configuration_name,
            "trainer": trainer_name,
            "num_epochs": num_epochs,
            "save_every": save_every,
            "planned_batch_size": batch_size,
            "planned_patch_size": list(patch_size),
            "uses_actual_trainer_train_step": True,
            "deep_supervision_enabled": ds_enabled,
            "n_deep_supervision_scales": n_ds_scales,
            "loss_class": loss_cls_name,
            "optimizer_class": opt_cls_name,
            "amp_grad_scaler_active": amp_enabled,
        },
        "measured_model_step": {
            "n_warmup": int(n_warmup),
            "n_timed": int(n_timed),
            "step_times_seconds": [round(t, 4) for t in step_times],
            "mean_step_seconds": round(mean_step_s, 4),
            "median_step_seconds": round(median_step_s, 4),
            "last_step_loss_finite": bool(last_loss_val is not None and np.isfinite(last_loss_val)),
            "last_step_loss": round(last_loss_val, 5) if last_loss_val is not None else None,
            "peak_vram_gb": round(peak_gb, 3),
            "within_vram_budget": bool(peak_gb <= max_safe_vram_gb),
        },
        "estimated_end_to_end_runtime": {
            "note": (
                "EXTRAPOLATION ONLY — excludes live CPU data-augmentation worker contention, "
                "disk I/O, online patch validation, and checkpoint I/O. Confirm real epoch wall "
                "time on the first completed epoch."
            ),
            "model_step_only_epoch_seconds": round(model_only_ep_s, 1),
            "model_step_only_full_pilot_hours": round(model_only_50ep_h, 2),
            "indicative_plus_25pct_overhead_epoch_seconds": round(est_25pct_overhead_ep_s, 1),
            "indicative_plus_25pct_overhead_full_pilot_hours": round(est_25pct_overhead_50ep_h, 2),
        },
    }


# ══════════════════════════════════════════════════════════════════════════════
# 4. STRICT NATIVE-SPACE RESTORATION CHECK & UNIFIED CRANIOVISION V2 EVALUATION
# ══════════════════════════════════════════════════════════════════════════════


def _load_and_validate_strict_label_mask_v2(img: nib.Nifti1Image, *, context: str) -> np.ndarray:
    """
    Strictly validate a label NIfTI BEFORE integer conversion:
      1. Reject any NaN or +/-Inf values.
      2. Reject any fractional / non-integer values (zero silent rounding).
      3. Reject any out-of-range label outside {0, 1, 2, 3, 4}.
    """
    raw = np.asarray(img.dataobj)
    if np.issubdtype(raw.dtype, np.floating):
        if not np.all(np.isfinite(raw)):
            n_bad = int((~np.isfinite(raw)).sum())
            raise ValueError(f"[{context}] Label mask contains {n_bad} nonfinite (NaN/Inf) voxels.")
        if not np.all(raw == np.floor(raw)):
            max_frac = float(np.max(np.abs(raw - np.rint(raw))))
            raise ValueError(
                f"[{context}] Label mask contains fractional non-integer values (max_frac_err={max_frac:.6g}); "
                "refusing silent rounding."
            )
        if np.any((raw < 0.0) | (raw > 4.0)):
            bad_vals = sorted(set(float(v) for v in np.unique(raw[(raw < 0.0) | (raw > 4.0)])))[:10]
            raise ValueError(f"[{context}] Label mask contains out-of-range values outside {{0..4}}: {bad_vals}")
        arr = raw.astype(np.int64)
    elif np.issubdtype(raw.dtype, np.integer):
        if np.any((raw < 0) | (raw > 4)):
            bad_vals = sorted(set(int(v) for v in np.unique(raw[(raw < 0) | (raw > 4)])))[:10]
            raise ValueError(f"[{context}] Label mask contains out-of-range values outside {{0..4}}: {bad_vals}")
        arr = raw.astype(np.int64, copy=False)
    else:
        raise ValueError(f"[{context}] Unsupported label mask dtype: {raw.dtype}")

    validate_raw_labels(arr, context=context)
    return arr


def evaluate_nnunet_native_predictions_v2(
    *,
    pred_dir: Path,
    raw_data_dir: Path,
    fold0: Mapping[str, Any],
    checkpoint_label: str,
    affine_tol: float = 1e-4,
    n_bootstrap: int = 2000,
    penalty_hd95_mm: float = DEFAULT_HD95_PENALTY_MM,
) -> Dict[str, Any]:
    """
    Verify native-space restoration of nnU-Net v2 predictions on the exact Fold 0
    inner-validation set (41 scans / 8 patients; rejecting outer-test cases) and
    evaluate with CranioVision's exact ``metrics_v2`` contract.

    Checks:
      - Exact shape match
      - Finite affines matching strictly with ``rtol=0.0, atol=affine_tol``
      - Exact orientation (``aff2axcodes``) match
      - Rejects nonfinite, fractional, and out-of-range labels BEFORE integer conversion
    """
    pred_dir = Path(pred_dir)
    val_cases = sorted(fold0["val_cases"])
    test_set = set(fold0["test_cases_locked"])
    c2p = fold0["case_to_patient"]

    for f in pred_dir.iterdir():
        for tcid in test_set:
            if f.name.startswith(tcid):
                raise ValueError(f"OUTER-TEST LOCK VIOLATION: found outer-test prediction {f.name} in {pred_dir}!")

    case_results: List[Dict[str, Any]] = []
    netc_overlap_scans = 0
    netc_disjoint_scans = 0
    netc_missed_empty_scans = 0
    netc_present_scans = 0
    netc_tp_total = 0
    netc_within_fp_total = 0
    netc_absent_fp_total = 0
    netc_absent_fp_scans = 0
    et_absent_fp_total = 0
    rc_absent_fp_total = 0
    all_four_zero_fg_total = 0

    for cid in val_cases:
        pred_path: Optional[Path] = None
        for ext in (".nii.gz", ".nii"):
            cand = pred_dir / f"{cid}{ext}"
            if cand.is_file():
                pred_path = cand
                break
        if pred_path is None:
            raise FileNotFoundError(f"Missing nnU-Net prediction for validation case {cid} in {pred_dir}")

        cfiles, _ext = _resolve_brats_case_files(raw_data_dir, cid)
        ref_img = nib.load(str(cfiles["seg"]))
        pred_img = nib.load(str(pred_path))

        # Strict native-space restoration verification (rtol=0.0, pure absolute tolerance!)
        if tuple(pred_img.shape) != tuple(ref_img.shape):
            raise ValueError(f"[{cid}] Native shape mismatch: pred {pred_img.shape} != ref {ref_img.shape}")
        if not (np.all(np.isfinite(pred_img.affine)) and np.all(np.isfinite(ref_img.affine))):
            raise ValueError(f"[{cid}] Nonfinite affine detected in pred or ref NIfTI.")
        if not np.allclose(pred_img.affine, ref_img.affine, rtol=0.0, atol=affine_tol):
            max_diff = float(np.max(np.abs(pred_img.affine - ref_img.affine)))
            raise ValueError(
                f"[{cid}] Native affine mismatch (max_abs={max_diff:.6g} > atol={affine_tol}, rtol=0.0)"
            )
        if aff2axcodes(pred_img.affine) != aff2axcodes(ref_img.affine):
            raise ValueError(f"[{cid}] Native orientation mismatch: {aff2axcodes(pred_img.affine)} != {aff2axcodes(ref_img.affine)}")

        ref_arr = _load_and_validate_strict_label_mask_v2(ref_img, context=f"{cid}:ref")
        pred_arr = _load_and_validate_strict_label_mask_v2(pred_img, context=f"{cid}:pred")

        spacing = tuple(float(z) for z in ref_img.header.get_zooms()[:3])
        res = evaluate_case_v2(
            pred_arr,
            ref_arr,
            case_id=cid,
            patient_id=c2p[cid],
            spacing_mm=spacing,
            penalty_hd95_mm=penalty_hd95_mm,
        )
        case_results.append(res)

        any_nz = np.zeros(ref_arr.shape, dtype=bool)
        for mod in MODALITY_ORDER_V2:
            any_nz |= np.asarray(nib.load(str(cfiles[mod])).dataobj, dtype=np.float32) != 0.0
        all_four_zero_fg_total += int(((pred_arr > 0) & (~any_nz)).sum())

        r_netc = res["auxiliary_regions"]["NETC"]
        if r_netc["ref_voxels"] > 0:
            netc_present_scans += 1
            netc_tp_total += int(r_netc["intersection_voxels"])
            netc_within_fp_total += int(r_netc["fp_voxels"])
            if r_netc["intersection_voxels"] > 0:
                netc_overlap_scans += 1
            elif r_netc["pred_voxels"] > 0:
                netc_disjoint_scans += 1
            else:
                netc_missed_empty_scans += 1
        elif r_netc["pred_voxels"] > 0:
            netc_absent_fp_scans += 1
            netc_absent_fp_total += int(r_netc["pred_voxels"])

        r_et = res["primary_regions"]["ET"]
        if r_et["ref_voxels"] == 0 and r_et["pred_voxels"] > 0:
            et_absent_fp_total += int(r_et["pred_voxels"])
        r_rc = res["primary_regions"]["RC"]
        if r_rc["ref_voxels"] == 0 and r_rc["pred_voxels"] > 0:
            rc_absent_fp_total += int(r_rc["pred_voxels"])

    cohort = aggregate_cohort_metrics_v2(case_results, n_bootstrap=n_bootstrap, seed=2024)
    return {
        "adapter_version": NNUNET_PILOT_ADAPTER_VERSION,
        "checkpoint_label": checkpoint_label,
        "outer_test_locked": True,
        "native_geometry_verified_scans": len(case_results),
        "affine_check_policy": {"rtol": 0.0, "atol": float(affine_tol)},
        "cohort_metrics_v2": cohort,
        "netc_overlap_and_fp_diagnostics": {
            "n_present_ref_scans": netc_present_scans,
            "n_nonzero_spatial_overlap_scans": netc_overlap_scans,
            "n_disjoint_both_present_scans": netc_disjoint_scans,
            "n_missed_empty_pred_scans": netc_missed_empty_scans,
            "total_overlap_tp_voxels": netc_tp_total,
            "total_within_scan_fp_voxels": netc_within_fp_total,
            "n_absent_ref_fp_scans": netc_absent_fp_scans,
            "total_absent_ref_fp_voxels": netc_absent_fp_total,
        },
        "other_empty_ref_fp_voxels": {
            "ET": et_absent_fp_total,
            "RC": rc_absent_fp_total,
            "all_four_zero_mri_fg": all_four_zero_fg_total,
        },
        "per_case_results": case_results,
    }


__all__ = [
    "NNUNET_CHANNEL_NAMES",
    "NNUNET_DATASET_ID",
    "NNUNET_DATASET_NAME",
    "NNUNET_FOLD0_REFERENCE_PLAN_CONTRACT_V2",
    "NNUNET_LABELS_MAP",
    "NNUNET_OFFICIAL_REFERENCES",
    "NNUNET_ORIGINAL_PILOT_SEED_AUDIT_V2",
    "NNUNET_PILOT_ADAPTER_VERSION",
    "NNUNET_PILOT_BASE_TRAINER",
    "NNUNET_PILOT_CONFIG",
    "NNUNET_PILOT_PLANNER",
    "NNUNET_PILOT_TRAINER",
    "NNUNET_REPRO_SEED_DEFAULT",
    "NNUNET_REPRO_TRAINER_PREFIX",
    "NNUNET_REPRO_TRAINER_SEED2026",
    "NNUNET_T4_GPU_MEMORY_TARGET_GB",
    "NNUNET_V2_PINNED_SPEC",
    "NNUNET_V2_REQUIRES_PYTHON",
    "build_nnunet_fold0_pilot_spec_v2",
    "derive_nnunet_worker_seeds_v2",
    "evaluate_nnunet_native_predictions_v2",
    "install_nnunet_save_every_epoch_trainer_v2",
    "install_nnunet_seeded_save_every_epoch_trainer_v2",
    "load_fold0_manifest_partition_v2",
    "preprocess_val_cases_with_frozen_plans_v2",
    "record_frozen_nnunet_plan_hashes_v2",
    "resolve_or_reuse_frozen_nnunet_preprocessed_v2",
    "run_nnunet_t4_preflight_probe_v2",
    "stage_nnunet_fold0_train_only_raw_v2",
    "stage_nnunet_fold0_val_after_frozen_plan_v2",
    "stage_val_gt_segmentations_v2",
    "verify_frozen_nnunet_plan_hashes_v2",
    "verify_nnunet_plan_equivalence_v2",
    "verify_output_isolation_v2",
    "write_nnunet_fold0_splits_final_v2",
]
