"""
CranioVision — Isolated Five-Class SwinUNETR Fold 0 Development Baseline (v2).

Strictly isolated from legacy four-class ``src/cranovision/models/swin_unetr.py``,
legacy application code, existing Attention U-Net (M3A–M3F) runs, and completed
nnU-Net v2 Fold 0 runs.

Design guarantees:
  1. Reuses the fixed 200-case subset and approved patient-grouped Fold 0 split
     (``data/splits/brats_gli_2024_5fold_patient_grouped_v1.json``):
       - Train            : 23 base-ID groups / 118 scans
       - Inner validation :  8 base-ID groups /  41 scans (checkpoint selection)
       - Outer test       :  8 base-ID groups /  41 scans (STRICTLY LOCKED)
     Preserves the documented provenance distinction: all 200/200 case IDs match
     official BraTS-GLI 2024 training metadata (syn64735496), while MRI and
     segmentation content equivalence to the corrected official v2 archive
     remains unverified.
  2. Uses pinned ``monai==1.5.2`` standard ``SwinUNETR`` (``use_v2=False``,
     ``in_channels=4``, ``out_channels=5``, ``feature_size=48``, ``62,192,039``
     parameters) initialized from **fresh weights** with an explicit seed
     (default ``20260501``). Pretrained weights and architectural modifications
     are explicitly rejected in this baseline and deferred to later experiments.
  3. Reuses verified v2 preprocessing, patient-balanced scan sampling,
     128^3 foreground-oversampled patching, conservative 3D augmentation,
     unweighted 5-class ``SoftmaxDiceCELossV2``, sliding-window inference,
     native NIfTI restoration, and shared ``metrics_v2`` evaluation.
  4. Explicitly discloses every pipeline difference relative to both Attention
     U-Net (M3D/M3E) and nnU-Net v2 (``3d_fullres``).
  5. Provides a bounded T4 capacity/runtime preflight using the **actual**
     ``SoftmaxDiceCELossV2`` loss, AMP autocast, gradient checkpointing,
     backward pass, gradient clipping, and ``AdamW`` optimizer step, strictly
     separating measured model-step timings/VRAM from non-guaranteed rough
     end-to-end runtime estimates.
  6. Saves atomic epoch-boundary checkpoints (``last.pt`` after EVERY completed
     epoch + ``best.pt`` on highest patient-averaged ``primary_macro_4.dice_all``)
     and supports strict validated epoch-boundary resume.
  7. Evaluates BOTH ``best.pt`` and ``last.pt`` in native NIfTI geometry on the
     inner validation holdout ONLY, reporting Macro-4 Dice, per-region Dice,
     defined-only HD95 with contributing counts separately from penalized HD95,
     ET and NETC misses, empty-reference false positives (including all-4-zero
     MRI foreground voxel audit), and patient-level summaries.
  8. Honors ``run_training=False`` strictly by default.
"""
from __future__ import annotations

import hashlib
import importlib.metadata
import json
import os
import shutil
import threading
import time
import uuid
from collections import defaultdict
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import nibabel as nib
import numpy as np
import torch
import torch.nn as nn

from ..analysis.dataset_audit import compute_file_sha256
from ..data.labels_v2 import LABEL_SCHEMA_VERSION, NUM_CLASSES_V2
from ..data.loaders_v2 import (
    DEFAULT_AUGMENTATION_CONFIG_V2,
    DEFAULT_PATCH_SAMPLING_CONFIG_V2,
    DEFAULT_SAMPLER_CONFIG_V2,
    AugmentationConfigV2,
    PatchSamplingConfigV2,
    PatientBalancedSamplerConfigV2,
    build_eval_loader_v2,
    build_train_loader_v2,
    seed_everything_v2,
)
from ..data.patient_splits import DEFAULT_MANIFEST_PATH
from ..data.preprocessing_v2 import (
    DEFAULT_PREPROCESS_CONFIG_V2,
    LABEL_DTYPE_V2,
    MODALITY_ORDER_V2,
    PreprocessConfigV2,
    load_verified_manifest_v2,
    resolve_case_paths_v2,
    restore_label_to_native_nifti,
)
from ..inference.sliding_window_v2 import SlidingWindowConfigV2, sliding_window_infer_v2
from .capacity_check_v2 import release_gpu_memory_v2
from .checkpoints_v2 import _extract_model_normalization_summary, load_checkpoint_v2, save_checkpoint_v2
from .losses_v2 import DiceCELossConfigV2, SoftmaxDiceCELossV2
from .metrics_v2 import (
    ALL_REPORTED_REGIONS_V2,
    AUXILIARY_REGIONS_V2,
    CASE_STATE_BOTH_EMPTY,
    CASE_STATE_BOTH_PRESENT,
    CASE_STATE_FN_EMPTY_PRED,
    CASE_STATE_FP_EMPTY_REF,
    DEFAULT_HD95_PENALTY_MM,
    PRIMARY_REGIONS_V2,
    aggregate_cohort_metrics_v2,
    evaluate_case_v2,
)
from .pilot_train_v2 import (
    EARLY_STOPPING_IMPROVEMENT_RULE_V2,
    HARMLESS_RESUME_RUNTIME_KEYS,
    KAGGLE_DATASET_SLUG,
    PARTIAL_EPOCH_RESTART_NOTE,
    RESUME_GRANULARITY_POLICY,
    SELECTION_METRIC_NAME,
    EarlyStoppingTrackerV2,
    _atomic_copy_file_v2,
    _train_one_epoch_v2,
    _write_json_atomic,
    canonicalize_early_stopping_config_v2,
    hash_sampling_plan_v2,
    select_median_and_worst_cases_v2,
)
from .runtime_checks_v2 import get_git_provenance_v2
from .smoke_test_v2 import count_model_parameters_v2

SWIN_UNETR_V2_VERSION = "cranovision_swin_unetr_fold0_v2.0.0"
SWIN_UNETR_MONAI_PACKAGE_PIN = "monai==1.5.2"
SWIN_UNETR_MONAI_VERSION = "1.5.2"
SWIN_UNETR_DEFAULT_RUN_ID = "swin_unetr_fold0_baseline_50ep"
SWIN_UNETR_DEFAULT_SEED = 20260501
SWIN_UNETR_DEFAULT_OUTPUT_SUBDIR = "swin_unetr_fold0_baseline"
SWIN_UNETR_EXPECTED_PARAMS_F48 = 62_192_039
SWIN_UNETR_EXPECTED_PARAMS_F24 = 15_705_671
SWIN_UNETR_DEFAULT_LABEL = (
    "Corrected Five-Class SwinUNETR Fold 0 Development Baseline "
    "(Fresh Weights, MONAI 1.5.2, feature_size=48, 62.19M Params, Unweighted Softmax Dice+CE, "
    "Max 50 Epochs / 5,900 Updates — Development Baseline, NOT Final Benchmark)"
)

DATASET_PROVENANCE_DISCLOSURE_V2: Dict[str, Any] = {
    "dataset_description": (
        "Fixed 200-examination Kaggle-distributed subset of BraTS 2024 Adult Glioma "
        "Post-Treatment MRI (nguyenthanhkhanh/brats2024-small-dataset, v1)."
    ),
    "case_id_membership_verified": True,
    "case_id_membership_detail": (
        "All 200/200 case IDs match unique rows marked Train in official supplementary "
        "metadata workbook syn64735496 (Duke: 173 scans / 33 base-ID groups; "
        "Missouri: 27 scans / 6 base-ID groups)."
    ),
    "official_content_equivalence_verified": False,
    "official_content_equivalence_detail": (
        "MRI and segmentation content equivalence to the corrected official v2 archive "
        "(2024-06-17 label corrections on 10-15 cases) has NOT been independently verified "
        "and remains explicitly deferred."
    ),
    "fold0_internal_partitions": {
        "description": "Custom internal partitions of official training-case IDs (not official challenge val/test).",
        "train_groups": 23,
        "train_scans": 118,
        "inner_val_groups": 8,
        "inner_val_scans": 41,
        "outer_test_groups_locked": 8,
        "outer_test_scans_locked": 41,
    },
    "preserved_nnunet_references": {
        "original_50ep_macro4_all_state_dice": 0.746137,
        "seed2026_50ep_macro4_all_state_dice": 0.743308,
        "recurring_et_empty_pred_misses": 9,
        "recurring_et_miss_patient_groups": 5,
        "nnunet_100ep_status": "deferred",
    },
}


# ══════════════════════════════════════════════════════════════════════════════
# 1. PINNED MONAI SWINUNETR ARCHITECTURE SPEC & PRESETS
# ══════════════════════════════════════════════════════════════════════════════

@dataclass(frozen=True)
class SwinUNETRArchConfigV2:
    """Explicit, immutable MONAI ``SwinUNETR`` architecture configuration (5-class)."""

    preset_name: str = "swin_unetr_f48"
    architecture_family: str = "SwinUNETR"
    monai_class: str = "monai.networks.nets.SwinUNETR"
    monai_version_pin: str = SWIN_UNETR_MONAI_PACKAGE_PIN
    in_channels: int = 4
    out_channels: int = NUM_CLASSES_V2
    feature_size: int = 48
    depths: Tuple[int, int, int, int] = (2, 2, 2, 2)
    num_heads: Tuple[int, int, int, int] = (3, 6, 12, 24)
    patch_size_embed: int = 2
    window_size: int = 7
    qkv_bias: bool = True
    mlp_ratio: float = 4.0
    norm_name: str = "instance"
    drop_rate: float = 0.0
    attn_drop_rate: float = 0.0
    dropout_path_rate: float = 0.0
    normalize: bool = True
    patch_norm: bool = False
    use_checkpoint: bool = True
    spatial_dims: int = 3
    downsample: str = "merging"
    use_v2: bool = False

    def __post_init__(self) -> None:
        if int(self.in_channels) != len(MODALITY_ORDER_V2):
            raise ValueError(f"in_channels must be {len(MODALITY_ORDER_V2)}, got {self.in_channels}.")
        if int(self.out_channels) != NUM_CLASSES_V2:
            raise ValueError(f"out_channels must be {NUM_CLASSES_V2}, got {self.out_channels}.")
        if int(self.feature_size) % 12 != 0 or int(self.feature_size) <= 0:
            raise ValueError(f"feature_size must be a positive multiple of 12, got {self.feature_size}.")
        if int(self.spatial_dims) != 3:
            raise ValueError(f"SwinUNETR baseline requires spatial_dims=3, got {self.spatial_dims}.")
        if bool(self.use_v2):
            raise ValueError(
                "Baseline SwinUNETR requires use_v2=False (standard SwinUNETR). "
                "Architectural variants (e.g., SwinUNETR-v2) belong to separate later experiments."
            )

    def to_monai_kwargs(self) -> Dict[str, Any]:
        return {
            "in_channels": int(self.in_channels),
            "out_channels": int(self.out_channels),
            "patch_size": int(self.patch_size_embed),
            "depths": tuple(int(d) for d in self.depths),
            "num_heads": tuple(int(h) for h in self.num_heads),
            "window_size": int(self.window_size),
            "qkv_bias": bool(self.qkv_bias),
            "mlp_ratio": float(self.mlp_ratio),
            "feature_size": int(self.feature_size),
            "norm_name": str(self.norm_name),
            "drop_rate": float(self.drop_rate),
            "attn_drop_rate": float(self.attn_drop_rate),
            "dropout_path_rate": float(self.dropout_path_rate),
            "normalize": bool(self.normalize),
            "patch_norm": bool(self.patch_norm),
            "use_checkpoint": bool(self.use_checkpoint),
            "spatial_dims": int(self.spatial_dims),
            "downsample": str(self.downsample),
            "use_v2": bool(self.use_v2),
        }

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["depths"] = list(self.depths)
        d["num_heads"] = list(self.num_heads)
        return d


SWIN_UNETR_PRESETS_V2: Dict[str, SwinUNETRArchConfigV2] = {
    "swin_unetr_f48": SwinUNETRArchConfigV2(
        preset_name="swin_unetr_f48",
        feature_size=48,
        use_checkpoint=True,
    ),
    "swin_unetr_f24": SwinUNETRArchConfigV2(
        preset_name="swin_unetr_f24",
        feature_size=24,
        use_checkpoint=True,
    ),
}


@dataclass(frozen=True)
class SwinUNETRFold0ConfigV2:
    """Complete, immutable hyperparameter contract for SwinUNETR Fold 0 baseline."""

    # Scope & safety gates
    run_id: str = SWIN_UNETR_DEFAULT_RUN_ID
    pilot_label: str = SWIN_UNETR_DEFAULT_LABEL
    is_development_baseline: bool = True
    fold: int = 0
    outer_test_locked: bool = True
    run_training: bool = False  # Explicit opt-in gate!

    # Architecture & initialization (fresh weights ONLY)
    model_preset: str = "swin_unetr_f48"
    pretrained_weights: Optional[str] = None
    use_checkpoint: bool = True
    patch_size: Tuple[int, int, int] = (128, 128, 128)
    batch_size: int = 1
    grad_accum_steps: int = 1

    # Training horizon & validation cadence
    max_epochs: int = 50
    samples_per_epoch: Optional[int] = None  # Defaults to 118 under PatientBalancedScanSamplerV2
    val_every_n_epochs: int = 2  # 25 inner-val checks over 50 epochs (last.pt still saved EVERY epoch)

    # Optimization & precision
    optimizer_name: str = "AdamW"
    lr: float = 1e-4
    weight_decay: float = 1e-4
    grad_clip_norm: float = 1.0
    scheduler_name: str = "CosineAnnealingLR"
    eta_min: float = 1e-6
    use_amp: bool = True
    seed: int = SWIN_UNETR_DEFAULT_SEED

    # DataLoader & deterministic preprocessing cache
    num_workers: int = 2
    pin_memory: bool = True
    cache_mode: str = "disk"

    # Pragmatic dev early stopping (5 checks * 2 epochs = 10-epoch window, matching M3D/M3E)
    early_stopping_enabled: bool = True
    early_stopping_patience: Optional[int] = 5
    early_stopping_min_delta: float = 0.002

    # Full-volume inner-validation sliding window & selection metric (exact parity with M3D/M3E)
    sw_roi_size: Tuple[int, int, int] = (128, 128, 128)
    sw_overlap: float = 0.5
    sw_blend_mode: str = "gaussian"
    sw_batch_size: int = 1
    selection_metric: str = SELECTION_METRIC_NAME
    val_n_bootstrap: int = 500

    # Reused verified v2 preprocessing, sampling, augmentation, and unweighted 5-class loss
    preprocess_config: PreprocessConfigV2 = DEFAULT_PREPROCESS_CONFIG_V2
    sampling_config: PatchSamplingConfigV2 = field(
        default_factory=lambda: PatchSamplingConfigV2(
            patch_size=(128, 128, 128),
            foreground_prob=DEFAULT_PATCH_SAMPLING_CONFIG_V2.foreground_prob,
            class_weights=DEFAULT_PATCH_SAMPLING_CONFIG_V2.class_weights,
            center_jitter_fraction=DEFAULT_PATCH_SAMPLING_CONFIG_V2.center_jitter_fraction,
            tiny_lesion_voxel_threshold=DEFAULT_PATCH_SAMPLING_CONFIG_V2.tiny_lesion_voxel_threshold,
            tiny_lesion_inner_margin_fraction=DEFAULT_PATCH_SAMPLING_CONFIG_V2.tiny_lesion_inner_margin_fraction,
        )
    )
    aug_config: AugmentationConfigV2 = DEFAULT_AUGMENTATION_CONFIG_V2
    loss_config: DiceCELossConfigV2 = field(default_factory=DiceCELossConfigV2)

    def __post_init__(self) -> None:
        if int(self.fold) != 0:
            raise ValueError(f"SwinUNETR baseline is scoped strictly to Fold 0, got fold={self.fold}.")
        if not self.outer_test_locked:
            raise ValueError("outer_test_locked MUST remain True in SwinUNETR Fold 0 development baseline.")
        if self.pretrained_weights is not None:
            raise ValueError(
                f"First SwinUNETR baseline must start from fresh weights (pretrained_weights=None), "
                f"got {self.pretrained_weights!r}. Treat pretrained weights as a separate later experiment."
            )
        if self.model_preset not in SWIN_UNETR_PRESETS_V2:
            raise ValueError(
                f"Unknown model_preset={self.model_preset!r}; expected one of {sorted(SWIN_UNETR_PRESETS_V2)}."
            )
        for dim_name, shp in (("patch_size", self.patch_size), ("sw_roi_size", self.sw_roi_size)):
            if len(shp) != 3 or any(int(s) < 64 or int(s) % 32 != 0 for s in shp):
                raise ValueError(
                    f"SwinUNETR requires {dim_name} dimensions to be multiples of 32 and >= 64 "
                    f"(to keep bottleneck spatial size > 1 for InstanceNorm3d), got {shp!r}."
                )
        if tuple(self.sampling_config.patch_size) != tuple(self.patch_size):
            raise ValueError(
                f"sampling_config.patch_size={self.sampling_config.patch_size} must match patch_size={self.patch_size}."
            )
        if int(self.batch_size) < 1 or int(self.grad_accum_steps) < 1:
            raise ValueError("batch_size and grad_accum_steps must be >= 1.")
        if int(self.max_epochs) < 1 or int(self.val_every_n_epochs) < 1:
            raise ValueError("max_epochs and val_every_n_epochs must be >= 1.")
        if float(self.lr) <= 0.0:
            raise ValueError(f"lr must be > 0, got {self.lr}.")
        if self.selection_metric != SELECTION_METRIC_NAME:
            raise ValueError(
                f"SwinUNETR baseline requires selection_metric={SELECTION_METRIC_NAME!r}, "
                f"got {self.selection_metric!r}."
            )
        canonicalize_early_stopping_config_v2(
            {
                "enabled": self.early_stopping_enabled,
                "metric": self.selection_metric,
                "patience": self.early_stopping_patience,
                "min_delta": self.early_stopping_min_delta,
            }
        )

    def resolved_arch_config(self) -> SwinUNETRArchConfigV2:
        base = SWIN_UNETR_PRESETS_V2[self.model_preset]
        if bool(base.use_checkpoint) == bool(self.use_checkpoint):
            return base
        return SwinUNETRArchConfigV2(
            preset_name=base.preset_name,
            feature_size=base.feature_size,
            use_checkpoint=bool(self.use_checkpoint),
        )

    def early_stopping_config_dict(self) -> Dict[str, Any]:
        return canonicalize_early_stopping_config_v2(
            {
                "enabled": self.early_stopping_enabled,
                "metric": self.selection_metric,
                "patience": self.early_stopping_patience,
                "min_delta": self.early_stopping_min_delta,
            }
        )

    def to_dict(self) -> Dict[str, Any]:
        arch = self.resolved_arch_config()
        steps_per_ep_default = int(self.samples_per_epoch) if self.samples_per_epoch is not None else 118
        updates_per_ep = max(1, (steps_per_ep_default + int(self.batch_size) * int(self.grad_accum_steps) - 1) // (int(self.batch_size) * int(self.grad_accum_steps)))
        return {
            "baseline_version": SWIN_UNETR_V2_VERSION,
            "run_id": self.run_id,
            "pilot_label": self.pilot_label,
            "is_development_baseline": bool(self.is_development_baseline),
            "fold": int(self.fold),
            "outer_test_locked": bool(self.outer_test_locked),
            "run_training": bool(self.run_training),
            "monai_version_pin": SWIN_UNETR_MONAI_PACKAGE_PIN,
            "initialization": {
                "mode": "fresh_random_weights",
                "pretrained_weights": None,
                "explicit_seed": int(self.seed),
                "deferred_experiments": [
                    "pretrained_swinvit_weights",
                    "swin_unetr_v2_or_arch_modifications",
                    "class_weighted_ce_or_region_based_loss",
                ],
            },
            "model_preset": self.model_preset,
            "model_architecture": arch.to_dict(),
            "memory_saving_settings": {
                "use_checkpoint": bool(self.use_checkpoint),
                "use_amp": bool(self.use_amp),
                "batch_size": int(self.batch_size),
                "grad_accum_steps": int(self.grad_accum_steps),
                "sw_batch_size": int(self.sw_batch_size),
            },
            "patch_size": list(self.patch_size),
            "batch_size": int(self.batch_size),
            "grad_accum_steps": int(self.grad_accum_steps),
            "effective_batch_size": int(self.batch_size) * int(self.grad_accum_steps),
            "max_epochs": int(self.max_epochs),
            "samples_per_epoch": self.samples_per_epoch,
            "planned_optimizer_updates_per_epoch_full_fold0": updates_per_ep,
            "planned_max_optimizer_updates_full_fold0": int(self.max_epochs) * updates_per_ep,
            "val_every_n_epochs": int(self.val_every_n_epochs),
            "checkpoint_save_every_epoch": 1,
            "optimizer": {
                "name": self.optimizer_name,
                "lr": float(self.lr),
                "weight_decay": float(self.weight_decay),
                "grad_clip_norm": float(self.grad_clip_norm),
            },
            "scheduler": {
                "name": self.scheduler_name,
                "T_max": int(self.max_epochs),
                "eta_min": float(self.eta_min),
            },
            "use_amp": bool(self.use_amp),
            "seed": int(self.seed),
            "dataloader": {
                "num_workers": int(self.num_workers),
                "pin_memory": bool(self.pin_memory),
                "cache_mode": self.cache_mode,
                "sampler_policy": DEFAULT_SAMPLER_CONFIG_V2.policy,
            },
            "sliding_window": {
                "roi_size": list(self.sw_roi_size),
                "overlap": float(self.sw_overlap),
                "blend_mode": self.sw_blend_mode,
                "sw_batch_size": int(self.sw_batch_size),
            },
            "selection_metric": self.selection_metric,
            "early_stopping": self.early_stopping_config_dict(),
            "val_n_bootstrap": int(self.val_n_bootstrap),
            "resume_granularity": RESUME_GRANULARITY_POLICY,
            "partial_epoch_policy": PARTIAL_EPOCH_RESTART_NOTE,
            "preprocess_config": self.preprocess_config.to_dict(),
            "sampling_config": self.sampling_config.to_dict(),
            "augmentation_config": self.aug_config.to_dict(),
            "loss_config": self.loss_config.to_dict(),
            "dataset_provenance": DATASET_PROVENANCE_DISCLOSURE_V2,
        }


def check_monai_version_pin_v2(*, strict: bool = True) -> Dict[str, Any]:
    """Verify that the installed MONAI package matches the pinned baseline version."""
    try:
        installed = importlib.metadata.version("monai")
    except importlib.metadata.PackageNotFoundError as exc:
        raise RuntimeError(
            f"MONAI is not installed; SwinUNETR baseline requires {SWIN_UNETR_MONAI_PACKAGE_PIN}."
        ) from exc
    matches = str(installed) == SWIN_UNETR_MONAI_VERSION
    if strict and not matches:
        raise RuntimeError(
            f"MONAI version mismatch: installed monai=={installed}, expected {SWIN_UNETR_MONAI_PACKAGE_PIN}."
        )
    return {
        "required_pin": SWIN_UNETR_MONAI_PACKAGE_PIN,
        "installed_version": str(installed),
        "matches_pin": matches,
    }


def build_swin_unetr_v2(
    arch_config: SwinUNETRArchConfigV2,
    *,
    seed: Optional[int] = None,
    strict_monai_pin: bool = False,
) -> Tuple[nn.Module, Dict[str, Any]]:
    """
    Build a fresh 5-class MONAI ``SwinUNETR`` model deterministically from an
    explicit seed, returning ``(model, metadata)`` with exact parameter counts
    and normalization inventory.
    """
    monai_info = check_monai_version_pin_v2(strict=strict_monai_pin)
    if seed is not None:
        seed_everything_v2(int(seed))

    from monai.networks.nets import SwinUNETR  # lazy import to keep non-MONAI modules unaffected

    model = SwinUNETR(**arch_config.to_monai_kwargs())
    param_stats = count_model_parameters_v2(model)
    norm_summary = _extract_model_normalization_summary(model)
    n_layernorm = sum(1 for m in model.modules() if isinstance(m, nn.LayerNorm))
    norm_summary["n_layernorm"] = int(n_layernorm)

    meta = {
        "architecture_family": arch_config.architecture_family,
        "monai_class": arch_config.monai_class,
        "monai_info": monai_info,
        "arch_config": arch_config.to_dict(),
        "seed_used": None if seed is None else int(seed),
        "pretrained_weights": None,
        "parameter_counts": param_stats,
        "normalization_summary": norm_summary,
    }
    return model, meta


# ══════════════════════════════════════════════════════════════════════════════
# 2. PIPELINE-DIFFERENCE DISCLOSURE & OUTPUT ISOLATION GUARD
# ══════════════════════════════════════════════════════════════════════════════

def build_swin_unetr_pipeline_comparison_spec_v2(
    config: Optional[SwinUNETRFold0ConfigV2] = None,
) -> Dict[str, Any]:
    """
    Explicitly disclose every shared invariant and every pipeline difference
    between the SwinUNETR Fold 0 baseline, Attention U-Net (M3D/M3E), and
    nnU-Net v2 (3d_fullres).
    """
    cfg = config or SwinUNETRFold0ConfigV2()
    return {
        "spec_version": SWIN_UNETR_V2_VERSION,
        "shared_experimental_invariants": {
            "cohort": "200 BraTS-GLI 2024 cases (39 base-ID groups: 173 Duke / 27 Missouri)",
            "fold0_split": "23 train groups (118 scans) / 8 inner-val groups (41 scans) / 8 outer-test groups (41 scans, LOCKED)",
            "input_channels": list(MODALITY_ORDER_V2),
            "label_schema": f"{LABEL_SCHEMA_VERSION} (raw integer labels 0=BG, 1=NETC, 2=SNFH, 3=ET, 4=RC)",
            "evaluation_space": "Full native NIfTI geometry scored with shared metrics_v2",
            "primary_selection_metric_for_cranovision_v2": SELECTION_METRIC_NAME,
            "outer_test_locked": True,
        },
        "vs_attention_unet_m3d_m3e": {
            "identical_components": [
                "Fold 0 patient-grouped split & 200-case cohort",
                "Preprocessing (RAS orient, nonzero-MRI bbox crop, per-channel nonzero z-score, symmetric pad >=128^3)",
                "PatientBalancedScanSamplerV2 (118 samples/epoch) & 128^3 foreground-oversampled patching (fg_prob=0.67)",
                "Conservative 3D augmentation policy (DEFAULT_AUGMENTATION_CONFIG_V2)",
                "Patch size (128^3), batch_size=1, grad_accum_steps=1, 118 updates/epoch, max 50 epochs (5,900 max updates)",
                "AdamW(lr=1e-4, weight_decay=1e-4), grad_clip_norm=1.0, CosineAnnealingLR(T_max=50, eta_min=1e-6), AMP FP16",
                "Sliding-window inference (128^3, overlap=0.5, Gaussian blend, no TTA) & native NIfTI restoration",
                "Loss vs M3D: identical unweighted 5-class SoftmaxDiceCELossV2",
            ],
            "differing_components": {
                "architecture": "MONAI SwinUNETR (62,192,039 params, hierarchical shifted-window transformer encoder + CNN decoder) vs custom AttentionUNet3D (23,628,677 params)",
                "normalization": "26 non-affine InstanceNorm3d + 20 LayerNorm (MONAI SwinUNETR default) vs 26 affine InstanceNorm3d (M3D/M3E)",
                "gradient_checkpointing": f"use_checkpoint={cfg.use_checkpoint} (enabled for T4 VRAM headroom) vs False in Attention U-Net",
                "random_seed": f"{cfg.seed} (distinct explicit seed) vs 20260401 (M3D/M3E)",
                "validation_cadence_and_early_stopping": (
                    f"val_every_n_epochs={cfg.val_every_n_epochs} with patience={cfg.early_stopping_patience} val checks "
                    f"({int(cfg.early_stopping_patience or 0) * int(cfg.val_every_n_epochs)} epochs, min_delta={cfg.early_stopping_min_delta}) "
                    "vs val_every_n_epochs=1 with patience=10 checks (10 epochs, min_delta=0.002); "
                    "last.pt is still saved every completed epoch"
                ),
                "loss_vs_m3e": (
                    "Unweighted CE (ce_class_weights=None) for clean architecture baseline vs "
                    "M3E's exploratory ce_class_weights=(1, 5, 1, 1, 1) on NETC"
                ),
            },
        },
        "vs_nnunet_v2_3d_fullres": {
            "comparison_framing": (
                "Full pipeline comparison (NOT an architecture-only ablation): framework, "
                "preprocessing details, patch/batch size, optimizer/schedule, update budget, "
                "deep supervision, sampling, augmentation, TTA, and checkpoint selection all differ."
            ),
            "differing_components": {
                "framework": f"{SWIN_UNETR_MONAI_PACKAGE_PIN} + CranioVision v2 loop vs nnunetv2==2.6.4",
                "architecture": "MONAI SwinUNETR (62.19M params, 3D ViT + CNN decoder) vs PlainConvUNet (31.18M params, 6-stage 3D CNN)",
                "preprocessing": (
                    "CranioVision v2: RAS orient, nonzero-MRI bbox crop, per-channel nonzero z-score, pad to >=128^3 vs "
                    "nnU-Net v2: NibabelIOWithReorient, training-only fingerprint/plans, DefaultPreprocessor, per-channel mask z-score"
                ),
                "patch_and_batch_size": f"{list(cfg.patch_size)}, batch_size={cfg.batch_size} vs [160, 160, 128], batch_size=2",
                "optimizer_and_lr_schedule": (
                    f"AdamW(lr={cfg.lr}, wd={cfg.weight_decay}), CosineAnnealingLR(T_max={cfg.max_epochs}, eta_min={cfg.eta_min}) vs "
                    "SGD(lr=0.01, Nesterov momentum=0.99, wd=3e-5), PolyLR(exponent=0.9, 50 epochs)"
                ),
                "optimizer_update_budget": (
                    f"118 updates/epoch, max {cfg.max_epochs * 118:,} updates (with early stopping) vs "
                    "250 updates/epoch, 12,500 updates (no early stopping)"
                ),
                "deep_supervision": "Disabled (single full-resolution head) vs Enabled (4 multi-scale decoder heads)",
                "sampling": (
                    "PatientBalancedScanSamplerV2 (118 scans/epoch, equal patient weight, fg_prob=0.67) vs "
                    "nnUNetDataLoader (500 patches/epoch, uniform case draw, fg_prob=0.33)"
                ),
                "augmentation": "CranioVision conservative 3D augmentation vs nnU-Net full spatial/rotation/scaling/gamma/noise/mirroring",
                "checkpoint_selection": (
                    f"Native-space patient-averaged {SELECTION_METRIC_NAME} on all 41 val scans vs "
                    "nnU-Net patch-level validation foreground EMA pseudo-Dice"
                ),
                "inference_and_tta": (
                    "Sliding window 128^3 (overlap=0.5, Gaussian blend), NO test-time augmentation vs "
                    "Sliding window 160x160x128 (step=0.5, Gaussian), 8-fold mirror TTA"
                ),
                "seeding": (
                    f"Explicit seed={cfg.seed} vs original nnU-Net pilot (unseeded) and Seed2026 run (explicit seed=2026)"
                ),
            },
        },
        "dataset_provenance": DATASET_PROVENANCE_DISCLOSURE_V2,
    }


def verify_swin_unetr_output_isolation_v2(
    *,
    output_dir: Path,
    forbidden_roots: Sequence[Path] = (),
) -> Dict[str, Any]:
    """
    Guarantee that the SwinUNETR output directory is strictly isolated from all
    previous Attention U-Net (M3A-M3F) and nnU-Net output directories.
    """
    out = Path(output_dir).resolve()
    checked: List[str] = []
    for root in forbidden_roots:
        ref = Path(root).resolve()
        checked.append(str(ref))
        if out == ref or out in ref.parents or ref in out.parents:
            raise ValueError(
                f"SwinUNETR output_dir ({out}) overlaps forbidden reference directory ({ref}). "
                "Use a strictly separate output directory."
            )
    return {
        "isolated": True,
        "output_dir": str(out),
        "checked_forbidden_roots": checked,
    }


# ══════════════════════════════════════════════════════════════════════════════
# 3. BOUNDED T4 CAPACITY & ACTUAL-STEP RUNTIME PREFLIGHT
# ══════════════════════════════════════════════════════════════════════════════

def run_swin_unetr_t4_preflight_v2(
    *,
    config: SwinUNETRFold0ConfigV2,
    device: torch.device,
    n_warmup_steps: int = 1,
    n_timed_steps: int = 3,
    data_dir: Optional[Path] = None,
    cache_dir: Optional[Path] = None,
    manifest_path: Path = DEFAULT_MANIFEST_PATH,
    n_val_scans_probe: int = 0,
    strict_monai_pin: bool = False,
    model_init_hook: Optional[Callable[[nn.Module, Dict[str, Any]], Dict[str, Any]]] = None,
    extra_storage_bytes: int = 0,
    val_case_dicts_override: Optional[Sequence[Mapping[str, Any]]] = None,
    allow_synthetic_override: bool = False,
) -> Dict[str, Any]:
    """
    Run a bounded capacity and timing preflight using the **actual** configured
    ``SwinUNETR``, ``SoftmaxDiceCELossV2``, AMP autocast + GradScaler, backward
    pass, gradient clipping, and ``AdamW`` optimizer step.

    Strictly separates:
      1. ``measured_model_step``: synchronized forward + actual loss + backward +
         AdamW step latency and peak VRAM on ``(batch_size, 4, *patch_size)``.
      2. ``measured_val_probe`` (optional when ``data_dir`` and ``n_val_scans_probe > 0``):
         real full-volume sliding-window inference + native restore + ``metrics_v2``.
      3. ``rough_end_to_end_t4_estimate``: non-guaranteed wall-time & storage
         extrapolation (explicitly separated from measured numbers).
    """
    if int(n_timed_steps) < 1:
        raise ValueError(f"n_timed_steps must be >= 1, got {n_timed_steps}.")
    if int(n_warmup_steps) < 0:
        raise ValueError(f"n_warmup_steps must be >= 0, got {n_warmup_steps}.")

    t_total = time.perf_counter()
    arch_cfg = config.resolved_arch_config()
    use_amp_eff = bool(config.use_amp and device.type == "cuda")

    release_gpu_memory_v2(device)
    if device.type == "cuda" and torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats(device)

    model, model_meta = build_swin_unetr_v2(
        arch_cfg, seed=config.seed, strict_monai_pin=strict_monai_pin
    )
    init_hook_report: Optional[Dict[str, Any]] = None
    if model_init_hook is not None:
        init_hook_report = dict(model_init_hook(model, model_meta))
    model = model.to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=config.lr, weight_decay=config.weight_decay
    )
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp_eff) if use_amp_eff else None
    loss_fn = SoftmaxDiceCELossV2(config.loss_config)

    rng_gen = torch.Generator(device="cpu").manual_seed(int(config.seed))
    b = int(config.batch_size)
    d, h, w = (int(x) for x in config.patch_size)
    x_syn = torch.randn((b, len(MODALITY_ORDER_V2), d, h, w), generator=rng_gen, dtype=torch.float32)
    y_syn = torch.randint(0, NUM_CLASSES_V2, (b, 1, d, h, w), generator=rng_gen, dtype=torch.long)

    step_times: List[float] = []
    step_losses: List[float] = []
    step_dice_losses: List[float] = []
    step_ce_losses: List[float] = []
    grad_norms: List[float] = []

    total_iters = int(n_warmup_steps) + int(n_timed_steps)
    for it in range(total_iters):
        x = x_syn.to(device, non_blocking=False)
        y = y_syn.to(device, non_blocking=False)
        if device.type == "cuda" and torch.cuda.is_available():
            torch.cuda.synchronize(device)
        ts = time.perf_counter()

        model.train()
        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", enabled=use_amp_eff):
            logits = model(x)
            if not torch.isfinite(logits).all():
                raise RuntimeError(f"Preflight produced non-finite logits at iter={it}.")
            comp = loss_fn(logits, y, return_components=True)
            loss = comp["loss"]

        if not torch.isfinite(loss):
            raise RuntimeError(f"Preflight produced non-finite loss at iter={it}.")

        if scaler is not None:
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            gnorm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), config.grad_clip_norm))
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            gnorm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), config.grad_clip_norm))
            optimizer.step()

        if device.type == "cuda" and torch.cuda.is_available():
            torch.cuda.synchronize(device)
        elapsed = time.perf_counter() - ts

        if not np.isfinite(gnorm):
            raise RuntimeError(f"Preflight produced non-finite gradient norm ({gnorm}) at iter={it}.")

        if it >= int(n_warmup_steps):
            step_times.append(elapsed)
            step_losses.append(float(loss.detach().item()))
            step_dice_losses.append(float(comp["dice_loss"].detach().item()))
            step_ce_losses.append(float(comp["ce_loss"].detach().item()))
            grad_norms.append(gnorm)

        del x, y, logits, comp, loss

    train_peak_alloc_mb = (
        round(torch.cuda.max_memory_allocated(device) / (1024**2), 2)
        if (device.type == "cuda" and torch.cuda.is_available())
        else None
    )
    train_peak_res_mb = (
        round(torch.cuda.max_memory_reserved(device) / (1024**2), 2)
        if (device.type == "cuda" and torch.cuda.is_available())
        else None
    )
    gpu_total_mb = (
        round(torch.cuda.get_device_properties(device).total_memory / (1024**2), 2)
        if (device.type == "cuda" and torch.cuda.is_available())
        else None
    )
    gpu_name = (
        torch.cuda.get_device_name(device)
        if (device.type == "cuda" and torch.cuda.is_available())
        else "cpu"
    )

    # Optional real validation-scan probe (strictly partition='val')
    val_probe: Optional[Dict[str, Any]] = None
    if data_dir is not None and int(n_val_scans_probe) > 0:
        del optimizer, scaler
        release_gpu_memory_v2(device)
        if device.type == "cuda" and torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats(device)

        val_loader, _ = build_eval_loader_v2(
            fold=config.fold,
            partition="val",
            manifest_path=manifest_path,
            data_dir=Path(data_dir),
            include_label=True,
            num_workers=0,
            pin_memory=False,
            preprocess_config=config.preprocess_config,
            cache_mode=config.cache_mode if cache_dir is not None else "none",
            cache_dir=cache_dir,
            seed=config.seed,
            case_dicts_override=val_case_dicts_override,
            allow_synthetic_override=allow_synthetic_override,
        )
        sw_cfg = SlidingWindowConfigV2(
            roi_size=config.sw_roi_size,
            overlap=config.sw_overlap,
            blend_mode=config.sw_blend_mode,
            sw_batch_size=config.sw_batch_size,
            use_amp=use_amp_eff,
        )
        val_times: List[float] = []
        probed_cases: List[str] = []
        model.eval()
        with torch.no_grad():
            for i, vbatch in enumerate(val_loader):
                if i >= int(n_val_scans_probe):
                    break
                tv = time.perf_counter()
                infer_res = sliding_window_infer_v2(model, vbatch["image"], config=sw_cfg, device=device)
                pred_nii = restore_label_to_native_nifti(infer_res["pred_labels_pp"], vbatch["record"][0])
                ref_nii = restore_label_to_native_nifti(
                    vbatch["label"][0].numpy().astype(LABEL_DTYPE_V2), vbatch["record"][0]
                )
                _ = evaluate_case_v2(
                    np.asarray(pred_nii.dataobj).astype(LABEL_DTYPE_V2),
                    np.asarray(ref_nii.dataobj).astype(LABEL_DTYPE_V2),
                    case_id=str(vbatch["case_id"][0]),
                    patient_id=str(vbatch["patient_id"][0]),
                )
                if device.type == "cuda" and torch.cuda.is_available():
                    torch.cuda.synchronize(device)
                val_times.append(time.perf_counter() - tv)
                probed_cases.append(str(vbatch["case_id"][0]))

        val_peak_alloc_mb = (
            round(torch.cuda.max_memory_allocated(device) / (1024**2), 2)
            if (device.type == "cuda" and torch.cuda.is_available())
            else None
        )
        val_peak_res_mb = (
            round(torch.cuda.max_memory_reserved(device) / (1024**2), 2)
            if (device.type == "cuda" and torch.cuda.is_available())
            else None
        )
        val_probe = {
            "n_val_scans_probed": len(val_times),
            "probed_case_ids": probed_cases,
            "val_sec_per_scan_mean": round(float(np.mean(val_times)), 3),
            "val_sec_per_scan_median": round(float(np.median(val_times)), 3),
            "val_peak_allocated_mb": val_peak_alloc_mb,
            "val_peak_reserved_mb": val_peak_res_mb,
        }
    else:
        del optimizer, scaler

    del model, x_syn, y_syn
    post_mem = release_gpu_memory_v2(device)

    mean_step_sec = float(np.mean(step_times))
    median_step_sec = float(np.median(step_times))
    max_step_sec = float(np.max(step_times))
    param_count = int(model_meta["parameter_counts"]["total"])

    # Rough end-to-end runtime & storage projection (strictly separated from measured step time)
    steps_per_ep = int(config.samples_per_epoch) if config.samples_per_epoch is not None else 118
    n_val_scans = 41
    n_val_checks_full = (int(config.max_epochs) // int(config.val_every_n_epochs)) + (
        1 if (int(config.max_epochs) % int(config.val_every_n_epochs) != 0) else 0
    )
    # Approximate dataloader overhead per cached step ~0.20s on Kaggle T4
    est_warm_loader_overhead_sec = 0.20
    est_train_epoch_min = round((steps_per_ep * (mean_step_sec + est_warm_loader_overhead_sec)) / 60.0, 2)
    if val_probe is not None:
        val_sec_per_scan = float(val_probe["val_sec_per_scan_mean"])
        val_estimate_basis = "measured_val_probe"
    else:
        # Conservative fallback: ~15-18 sliding-window forward passes per 128^3-overlap-0.5 scan
        val_sec_per_scan = max(12.0, mean_step_sec * 9.0)
        val_estimate_basis = "heuristic_from_step_time_not_measured"
    est_val_check_min = round((n_val_scans * val_sec_per_scan) / 60.0, 2)
    est_cold_cache_min = 12.0  # 159 scans one-time disk cache warm-up
    est_post_eval_both_min = round(2.0 * est_val_check_min, 2)
    est_full_50ep_min = round(
        est_cold_cache_min
        + int(config.max_epochs) * est_train_epoch_min
        + n_val_checks_full * est_val_check_min
        + est_post_eval_both_min,
        2,
    )
    # 1 checkpoint = fp32 weights (4B) + AdamW m,v fp32 (8B) ~ 12B/param
    est_single_ckpt_mb = round((param_count * 12.0) / (1024**2), 1)
    extra_storage_mb = round(float(extra_storage_bytes) / (1024**2), 2)
    est_two_ckpts_plus_cache_gb = round(((2.0 * est_single_ckpt_mb) + (159 * 85.0) + extra_storage_mb) / 1024.0, 2)

    return {
        "preflight_version": SWIN_UNETR_V2_VERSION,
        "status": "PASS",
        "device": str(device),
        "gpu_name": gpu_name,
        "gpu_total_mb": gpu_total_mb,
        "model_metadata": model_meta,
        "model_init_hook_report": init_hook_report,
        "memory_saving_settings": {
            "use_checkpoint": bool(config.use_checkpoint),
            "use_amp_requested": bool(config.use_amp),
            "use_amp_effective": bool(use_amp_eff),
            "batch_size": int(config.batch_size),
            "grad_accum_steps": int(config.grad_accum_steps),
            "patch_size": list(config.patch_size),
        },
        "measured_model_step": {
            "step_type": "actual_SoftmaxDiceCELossV2_forward_backward_clip_AdamW",
            "n_warmup_steps": int(n_warmup_steps),
            "n_timed_steps": len(step_times),
            "step_sec_mean": round(mean_step_sec, 4),
            "step_sec_median": round(median_step_sec, 4),
            "step_sec_max": round(max_step_sec, 4),
            "all_losses_finite": True,
            "all_grads_finite": True,
            "mean_loss": round(float(np.mean(step_losses)), 5),
            "mean_dice_loss": round(float(np.mean(step_dice_losses)), 5),
            "mean_ce_loss": round(float(np.mean(step_ce_losses)), 5),
            "mean_grad_norm": round(float(np.mean(grad_norms)), 5),
            "train_peak_allocated_mb": train_peak_alloc_mb,
            "train_peak_reserved_mb": train_peak_res_mb,
            "headroom_vs_gpu_total_mb": (
                round(gpu_total_mb - train_peak_res_mb, 2)
                if (gpu_total_mb is not None and train_peak_res_mb is not None)
                else None
            ),
            "post_cleanup_allocated_mb": post_mem["allocated_mb"],
            "post_cleanup_reserved_mb": post_mem["reserved_mb"],
        },
        "measured_val_probe": val_probe,
        "rough_end_to_end_t4_estimate": {
            "is_guaranteed": False,
            "val_estimate_basis": val_estimate_basis,
            "steps_per_epoch": steps_per_ep,
            "max_epochs": int(config.max_epochs),
            "val_every_n_epochs": int(config.val_every_n_epochs),
            "n_val_checks_if_full_50ep": n_val_checks_full,
            "est_one_time_cold_cache_min": est_cold_cache_min,
            "est_train_epoch_min": est_train_epoch_min,
            "est_val_check_41scans_min": est_val_check_min,
            "est_post_eval_best_and_last_min": est_post_eval_both_min,
            "est_full_50ep_total_min": est_full_50ep_min,
            "est_full_50ep_total_hours": round(est_full_50ep_min / 60.0, 2),
            "est_single_checkpoint_mb": est_single_ckpt_mb,
            "est_storage_2ckpts_plus_159cache_gb": est_two_ckpts_plus_cache_gb,
            "caveat": (
                "Rough extrapolation only — NOT guaranteed. Actual Kaggle T4 wall time "
                "depends on CPU I/O, disk cache contention, GPU throttling, and whether "
                "early stopping triggers before epoch 50. Because last.pt is saved every "
                "completed epoch, multi-session resume is supported if a 12-hour session ends early."
            ),
        },
        "preflight_wall_seconds": round(time.perf_counter() - t_total, 2),
    }


# ══════════════════════════════════════════════════════════════════════════════
# 4. STRICT RESUME VALIDATION & FRESH-SESSION STAGING
# ══════════════════════════════════════════════════════════════════════════════

def validate_swin_unetr_resume_compatibility_v2(
    ckpt_config: Mapping[str, Any],
    live_config: Mapping[str, Any],
) -> Dict[str, Any]:
    """
    Strictly validate checkpoint-vs-live compatibility BEFORE restoring any
    SwinUNETR state. Rejects cross-architecture, cross-preset, cross-seed,
    cross-loss, or cross-schedule resumes.
    """
    strict_keys = (
        "run_id",
        "fold",
        "outer_test_locked",
        "monai_version_pin",
        "model_preset",
        "model_architecture",
        "patch_size",
        "batch_size",
        "grad_accum_steps",
        "max_epochs",
        "samples_per_epoch",
        "val_every_n_epochs",
        "optimizer",
        "scheduler",
        "use_amp",
        "seed",
        "sliding_window",
        "selection_metric",
        "preprocess_config",
        "sampling_config",
        "augmentation_config",
        "loss_config",
    )
    incompatibilities: List[str] = []
    for k in strict_keys:
        if k not in ckpt_config or k not in live_config:
            incompatibilities.append(f"missing required config key {k!r}")
            continue
        if ckpt_config[k] != live_config[k]:
            incompatibilities.append(f"{k}: checkpoint={ckpt_config[k]!r} != live={live_config[k]!r}")

    c_es = canonicalize_early_stopping_config_v2(ckpt_config.get("early_stopping"))
    l_es = canonicalize_early_stopping_config_v2(live_config.get("early_stopping"))
    if c_es != l_es:
        incompatibilities.append(f"early_stopping: checkpoint={c_es!r} != live={l_es!r}")

    ckpt_dl = ckpt_config.get("dataloader", {})
    live_dl = live_config.get("dataloader", {})
    if ckpt_dl.get("sampler_policy") != live_dl.get("sampler_policy"):
        incompatibilities.append(
            f"dataloader.sampler_policy: checkpoint={ckpt_dl.get('sampler_policy')!r} != live={live_dl.get('sampler_policy')!r}"
        )

    if "initialization" in ckpt_config or "initialization" in live_config:
        if ckpt_config.get("initialization") != live_config.get("initialization"):
            incompatibilities.append(
                f"initialization: checkpoint={ckpt_config.get('initialization')!r} != live={live_config.get('initialization')!r}"
            )

    if incompatibilities:
        detail = "\n".join(f"  - {item}" for item in incompatibilities)
        raise ValueError(
            "Incompatible SwinUNETR training configuration detected on checkpoint resume!\n"
            f"Mismatches:\n{detail}\n"
            "Use a separate output directory for any new architecture, preset, seed, loss, or schedule."
        )

    harmless_diffs: Dict[str, Dict[str, Any]] = {}
    for dl_key in ("num_workers", "pin_memory", "cache_mode"):
        if ckpt_dl.get(dl_key) != live_dl.get(dl_key):
            harmless_diffs[f"dataloader.{dl_key}"] = {
                "checkpoint": ckpt_dl.get(dl_key),
                "live": live_dl.get(dl_key),
            }
    if ckpt_config.get("val_n_bootstrap") != live_config.get("val_n_bootstrap"):
        harmless_diffs["val_n_bootstrap"] = {
            "checkpoint": ckpt_config.get("val_n_bootstrap"),
            "live": live_config.get("val_n_bootstrap"),
        }

    return {
        "compatible": True,
        "harmless_runtime_keys_allowed": list(HARMLESS_RESUME_RUNTIME_KEYS),
        "harmless_runtime_diffs": harmless_diffs,
    }


def _build_swin_unetr_run_metadata_v2(
    *,
    config: SwinUNETRFold0ConfigV2,
    effective_config_dict: Mapping[str, Any],
    run_status: str,
    stop_reason: str,
    stopped_early: bool,
    is_partial_run: bool,
    planned_total_updates: int,
    epochs_completed: int,
    global_step: int,
    best_epoch: int,
    best_selection_score: float,
    resumed_from_path: Optional[str],
    resume_compatibility: Optional[Mapping[str, Any]],
    resume_staging_verification: Optional[Mapping[str, Any]],
    early_stopping_state: Mapping[str, Any],
    session_wall_seconds: float,
    manifest_id: str,
    manifest_sha: str,
    code_provenance: Mapping[str, Any],
    model_meta: Mapping[str, Any],
    pipeline_comparison: Mapping[str, Any],
    started_at_utc: str,
) -> Dict[str, Any]:
    now_utc = datetime.now(timezone.utc).isoformat()
    return {
        "baseline_version": SWIN_UNETR_V2_VERSION,
        "run_id": config.run_id,
        "pilot_label": config.pilot_label,
        "is_development_baseline": True,
        "outer_test_locked": True,
        "run_status": run_status,
        "stop_reason": stop_reason,
        "stopped_early": bool(stopped_early),
        "is_partial_run": bool(is_partial_run),
        "planned_max_epochs": int(config.max_epochs),
        "planned_total_updates": int(planned_total_updates),
        "epochs_completed": int(epochs_completed),
        "global_step": int(global_step),
        "best_epoch": int(best_epoch),
        "best_selection_score": float(best_selection_score),
        "resumed_from": resumed_from_path,
        "resume_compatibility": dict(resume_compatibility) if resume_compatibility is not None else None,
        "resume_staging_verification": (
            dict(resume_staging_verification) if resume_staging_verification is not None else None
        ),
        "early_stopping_state": dict(early_stopping_state),
        "started_at_utc": started_at_utc,
        "updated_at_utc": now_utc,
        "completed_at_utc": now_utc if run_status in ("completed", "completed_early_stopped", "interrupted_partial") else None,
        "session_wall_seconds": round(float(session_wall_seconds), 2),
        "manifest_id": str(manifest_id),
        "manifest_structure_sha256": str(manifest_sha),
        "code_provenance": dict(code_provenance),
        "model_metadata": dict(model_meta),
        "config": dict(effective_config_dict),
        "pipeline_comparison": dict(pipeline_comparison),
    }


def _inspect_and_reconcile_run_dir_state_v2(
    *,
    source_run_dir: Path,
    live_config: Mapping[str, Any],
    expected_manifest_sha256: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Read-only inspection and crash-consistent reconciliation plan for a prior
    SwinUNETR run directory without mutating ``source_run_dir``.

    Handles abrupt interruptions between any two epoch-boundary writes:
      - Normal synchronized state: ``last.pt``, ``best.pt`` (if ``best_epoch >= 0``),
        ``best_val_summary.json``, ``epoch_history.json``, and ``run_metadata.json`` match.
      - Interrupted after ``best.pt`` at new-best epoch E, before ``last.pt`` at E:
        detects ``best.pt["epoch"] == E == last_epoch + 1`` (or ``last.pt`` absent for E==0)
        and promotes ``best.pt`` as the authoritative epoch-E checkpoint for BOTH
        ``best.pt`` and ``last.pt``, preserving the selected checkpoint cleanly.
      - Interrupted after ``last.pt`` at E where ``best_epoch == E``, before ``best.pt``:
        detects ``last.pt["epoch"] == last.pt["extra"]["best_epoch"] == E`` and
        reconstructs ``best.pt`` from ``last.pt`` (exact same epoch-E weights).
      - Interrupted before ``best_val_summary.json``, ``epoch_history.json``, or
        ``run_metadata.json`` flush (or missing ``run_metadata.json``): validates any
        present files as consistent prefixes/configs and marks them for reconciliation
        from the authoritative checkpoint.

    Strictly REFUSES any inconsistency that would silently alter checkpoint selection
    (e.g., ``best_epoch == B < last_epoch`` while ``best.pt`` is missing or at a
    different epoch, or ``epoch_history.json`` diverging from checkpoint history, or
    a gap > 1 epoch between ``best.pt`` and ``last.pt``).
    """
    src = Path(source_run_dir).resolve()
    last_src = src / "checkpoints" / "last.pt"
    best_src = src / "checkpoints" / "best.pt"
    hist_src = src / "epoch_history.json"
    meta_src = src / "run_metadata.json"
    best_sum_src = src / "best_val_summary.json"

    has_last_file = last_src.is_file()
    has_best_file = best_src.is_file()
    if not has_last_file and not has_best_file:
        raise FileNotFoundError(
            f"Incomplete prior run directory {src}: neither checkpoints/last.pt nor checkpoints/best.pt exists."
        )

    ck_last = torch.load(str(last_src), map_location="cpu", weights_only=False) if has_last_file else None
    ck_best = torch.load(str(best_src), map_location="cpu", weights_only=False) if has_best_file else None

    for name, ck in (("last.pt", ck_last), ("best.pt", ck_best)):
        if ck is None:
            continue
        if expected_manifest_sha256 is not None and ck.get("manifest_structure_sha256") != expected_manifest_sha256:
            raise ValueError(
                f"Prior {name} manifest_structure_sha256={ck.get('manifest_structure_sha256')} != {expected_manifest_sha256}."
            )
        validate_swin_unetr_resume_compatibility_v2(ck.get("config", {}), live_config)

    # Determine authoritative epoch-boundary checkpoint & best-checkpoint source
    reconciliation_actions: List[str] = []
    reconciled_last_from_newer_best = False
    reconciled_best_from_matching_last = False

    if ck_best is not None and (ck_last is None or int(ck_best["epoch"]) > int(ck_last["epoch"])):
        # Interruption occurred right after saving best.pt at new-best epoch E, before saving last.pt at E
        best_ep_file = int(ck_best["epoch"])
        last_ep_file = -1 if ck_last is None else int(ck_last["epoch"])
        if best_ep_file != last_ep_file + 1:
            raise ValueError(
                f"Unrecoverable checkpoint epoch gap in {src}: best.pt epoch={best_ep_file}, "
                f"last.pt epoch={last_ep_file} (expected gap of at most 1 epoch)."
            )
        best_extra = ck_best.get("extra", {})
        if int(best_extra.get("best_epoch", -1)) != best_ep_file:
            raise ValueError(
                f"Corrupted newer best.pt in {src}: best.pt epoch={best_ep_file} != extra.best_epoch={best_extra.get('best_epoch')}."
            )
        auth_ckpt = ck_best
        auth_last_source_rel = "checkpoints/best.pt"
        auth_best_source_rel: Optional[str] = "checkpoints/best.pt"
        reconciled_last_from_newer_best = True
        reconciliation_actions.append(
            f"promoted_newer_best_pt_as_last_pt (epoch={best_ep_file} > prior_last_epoch={last_ep_file})"
        )
    else:
        assert ck_last is not None
        auth_ckpt = ck_last
        auth_last_source_rel = "checkpoints/last.pt"
        last_ep_file = int(ck_last["epoch"])
        last_extra = ck_last.get("extra", {})
        rec_best_ep = int(last_extra.get("best_epoch", -1))
        if rec_best_ep < 0:
            if ck_best is not None:
                raise ValueError(
                    f"Inconsistent checkpoints in {src}: last.pt records best_epoch={rec_best_ep} (no validation best yet), "
                    f"but checkpoints/best.pt exists at epoch={ck_best.get('epoch')}."
                )
            auth_best_source_rel = None
        else:
            if ck_best is not None and int(ck_best["epoch"]) == rec_best_ep:
                auth_best_source_rel = "checkpoints/best.pt"
            elif rec_best_ep == last_ep_file:
                # Crash between last.pt (epoch=E, best_epoch=E) and best.pt (epoch=E):
                # last.pt literally holds the exact selected epoch-E weights.
                auth_best_source_rel = "checkpoints/last.pt"
                reconciled_best_from_matching_last = True
                reconciliation_actions.append(
                    f"reconstructed_best_pt_from_matching_last_pt (epoch={last_ep_file} == best_epoch)"
                )
            else:
                # best_epoch < last_ep_file and best.pt is missing or at wrong epoch -> CANNOT recover without changing selection!
                actual_best_ep = None if ck_best is None else int(ck_best["epoch"])
                raise ValueError(
                    f"Inconsistent best checkpoint selection in {src}: last.pt (epoch={last_ep_file}) "
                    f"records best_epoch={rec_best_ep}, but checkpoints/best.pt has epoch={actual_best_ep!r}. "
                    "Refusing to silently change checkpoint selection."
                )

    compat = validate_swin_unetr_resume_compatibility_v2(auth_ckpt.get("config", {}), live_config)
    auth_extra = auth_ckpt.get("extra", {})
    auth_epoch = int(auth_ckpt["epoch"])
    auth_step = int(auth_ckpt["step"])
    auth_history = list(auth_extra.get("history", []))
    auth_best_epoch = int(auth_extra.get("best_epoch", -1))
    auth_best_score = float(auth_extra.get("best_selection_score", -1.0))
    auth_manifest_id = str(auth_ckpt.get("manifest_id", "unknown"))
    auth_manifest_sha = str(auth_ckpt.get("manifest_structure_sha256", ""))
    has_best = auth_best_epoch >= 0

    if len(auth_history) != auth_epoch + 1:
        raise ValueError(
            f"Corrupted checkpoint history in {src}: len(history)={len(auth_history)} != epoch+1 ({auth_epoch + 1})."
        )

    # Validate epoch_history.json (must match or be an exact prefix of checkpoint history if interrupted before write)
    reconcile_epoch_history = False
    if hist_src.is_file():
        disk_hist = json.loads(hist_src.read_text(encoding="utf-8")).get("history", [])
        if disk_hist == auth_history:
            reconcile_epoch_history = False
        elif len(disk_hist) < len(auth_history) and auth_history[: len(disk_hist)] == disk_hist:
            reconcile_epoch_history = True
            reconciliation_actions.append(
                f"reconciled_stale_epoch_history (disk_len={len(disk_hist)} -> ckpt_len={len(auth_history)})"
            )
        else:
            raise ValueError(
                f"Divergent epoch_history.json in {src}: disk length={len(disk_hist)} does not match "
                f"or form a prefix of authoritative checkpoint history (len={len(auth_history)})."
            )
    else:
        reconcile_epoch_history = True
        reconciliation_actions.append(f"reconstructed_missing_epoch_history (len={len(auth_history)})")

    # Validate run_metadata.json (persisted at startup and each epoch; reconcile if stale or missing after abrupt crash)
    src_meta: Optional[Dict[str, Any]] = None
    reconcile_run_metadata = False
    if meta_src.is_file():
        src_meta = json.loads(meta_src.read_text(encoding="utf-8"))
        validate_swin_unetr_resume_compatibility_v2(src_meta.get("config", {}), live_config)
        meta_msha = src_meta.get("manifest_structure_sha256")
        if expected_manifest_sha256 is not None and meta_msha != expected_manifest_sha256:
            raise ValueError(
                f"Prior run_metadata.json manifest_structure_sha256={meta_msha} != {expected_manifest_sha256}."
            )
        meta_ep_done = int(src_meta.get("epochs_completed", -1))
        if meta_ep_done > len(auth_history):
            raise ValueError(
                f"Inconsistent run_metadata.json in {src}: epochs_completed={meta_ep_done} > "
                f"authoritative checkpoint history length ({len(auth_history)})."
            )
        if meta_ep_done < len(auth_history) or int(src_meta.get("best_epoch", -2)) != auth_best_epoch:
            reconcile_run_metadata = True
            reconciliation_actions.append(
                f"reconciled_stale_run_metadata (disk_epochs={meta_ep_done} -> ckpt_epochs={len(auth_history)})"
            )
    else:
        reconcile_run_metadata = True
        reconciliation_actions.append(
            f"reconstructed_missing_run_metadata (epochs_completed={len(auth_history)})"
        )

    # Validate best_val_summary.json when best_epoch >= 0
    reconcile_best_val_summary = False
    reconstructed_best_val_summary: Optional[Dict[str, Any]] = None
    if has_best:
        best_ckpt_for_summary = ck_best if auth_best_source_rel == "checkpoints/best.pt" else ck_last
        embedded_best_summary = (
            (best_ckpt_for_summary.get("extra") or {}).get("best_val_summary")
            if best_ckpt_for_summary is not None
            else None
        )
        if best_sum_src.is_file():
            disk_best_sum = json.loads(best_sum_src.read_text(encoding="utf-8"))
            if int(disk_best_sum.get("best_epoch", -999)) == auth_best_epoch:
                reconcile_best_val_summary = False
            elif embedded_best_summary is not None and int(embedded_best_summary.get("best_epoch", -999)) == auth_best_epoch:
                reconcile_best_val_summary = True
                reconstructed_best_val_summary = dict(embedded_best_summary)
                reconciliation_actions.append(
                    f"reconciled_stale_best_val_summary (disk_best_epoch={disk_best_sum.get('best_epoch')} -> {auth_best_epoch})"
                )
            else:
                raise ValueError(
                    f"Inconsistent best_val_summary.json in {src}: disk best_epoch={disk_best_sum.get('best_epoch')} "
                    f"!= authoritative best_epoch={auth_best_epoch}, and no embedded summary available to reconcile."
                )
        else:
            if embedded_best_summary is not None and int(embedded_best_summary.get("best_epoch", -999)) == auth_best_epoch:
                reconcile_best_val_summary = True
                reconstructed_best_val_summary = dict(embedded_best_summary)
                reconciliation_actions.append(
                    f"reconstructed_missing_best_val_summary_from_checkpoint (best_epoch={auth_best_epoch})"
                )
            else:
                raise FileNotFoundError(
                    f"Prior run records best_epoch={auth_best_epoch}, but {best_sum_src} is missing "
                    "and checkpoint lacks embedded best_val_summary."
                )

    # Build reconciled run_metadata payload when needed
    reconciled_meta_payload: Optional[Dict[str, Any]] = None
    if reconcile_run_metadata:
        base_meta = dict(src_meta) if src_meta is not None else {}
        now_utc = datetime.now(timezone.utc).isoformat()
        base_meta.update(
            {
                "baseline_version": SWIN_UNETR_V2_VERSION,
                "run_id": live_config.get("run_id"),
                "outer_test_locked": True,
                "run_status": "interrupted_recovered",
                "stop_reason": (
                    f"recovered_after_abrupt_interruption (completed {len(auth_history)}/"
                    f"{live_config.get('max_epochs')} epochs)"
                ),
                "is_partial_run": bool(len(auth_history) < int(live_config.get("max_epochs", 0))),
                "epochs_completed": len(auth_history),
                "global_step": auth_step,
                "best_epoch": auth_best_epoch,
                "best_selection_score": auth_best_score,
                "early_stopping_state": auth_extra.get("early_stopping_state"),
                "manifest_id": auth_manifest_id,
                "manifest_structure_sha256": auth_manifest_sha,
                "config": dict(auth_ckpt.get("config", {})),
                "reconciled_at_utc": now_utc,
                "reconciliation_actions": list(reconciliation_actions),
            }
        )
        reconciled_meta_payload = base_meta

    return {
        "source_run_dir": src,
        "resume_compatibility": compat,
        "auth_last_source_rel": auth_last_source_rel,
        "auth_best_source_rel": auth_best_source_rel,
        "has_best_checkpoint": has_best,
        "auth_epoch": auth_epoch,
        "auth_epochs_completed": len(auth_history),
        "auth_step": auth_step,
        "auth_best_epoch": auth_best_epoch,
        "auth_best_selection_score": auth_best_score,
        "auth_history": auth_history,
        "reconciled_last_from_newer_best": reconciled_last_from_newer_best,
        "reconciled_best_from_matching_last": reconciled_best_from_matching_last,
        "reconcile_epoch_history": reconcile_epoch_history,
        "reconcile_run_metadata": reconcile_run_metadata,
        "reconciled_meta_payload": reconciled_meta_payload,
        "reconcile_best_val_summary": reconcile_best_val_summary,
        "reconstructed_best_val_summary": reconstructed_best_val_summary,
        "reconciliation_actions": reconciliation_actions,
    }


def stage_swin_unetr_resumed_run_dir_v2(
    *,
    source_run_dir: Path,
    dest_run_dir: Path,
    live_config: Mapping[str, Any],
    expected_manifest_sha256: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Validate and stage a prior SwinUNETR run directory (e.g., attached read-only
    Kaggle Output Dataset, including after an abrupt crash/termination between
    epoch-boundary writes) into a fresh writable ``dest_run_dir``.

    Never mutates ``source_run_dir``. Reconciles stale/missing JSON metadata or
    checkpoint-pair interrupts deterministically into ``dest_run_dir`` while
    strictly refusing any inconsistency that would silently alter selection.
    """
    src = Path(source_run_dir).resolve()
    dst = Path(dest_run_dir).resolve()
    if not src.is_dir():
        raise FileNotFoundError(f"Prior source_run_dir does not exist: {src}")
    if src == dst or src in dst.parents or dst in src.parents:
        raise ValueError(
            f"source_run_dir ({src}) and dest_run_dir ({dst}) must be strictly separate non-nested directories."
        )

    plan = _inspect_and_reconcile_run_dir_state_v2(
        source_run_dir=src,
        live_config=live_config,
        expected_manifest_sha256=expected_manifest_sha256,
    )

    dst.mkdir(parents=True, exist_ok=True)
    copied: List[Dict[str, Any]] = []
    reconciled_written: List[str] = []

    def _copy_verified(src_rel: str, dst_rel: str) -> None:
        sp = src / src_rel
        dp = dst / dst_rel
        src_sha = compute_file_sha256(sp)
        src_bytes = int(sp.stat().st_size)
        if dp.is_file():
            if (int(dp.stat().st_size), compute_file_sha256(dp)) != (src_bytes, src_sha):
                raise ValueError(
                    f"Destination conflict at {dp}: refusing to overwrite differing existing artifact."
                )
        else:
            _atomic_copy_file_v2(sp, dp)
        dst_sha = compute_file_sha256(dp)
        if dst_sha != src_sha:
            raise RuntimeError(f"Copied file SHA-256 mismatch for {src_rel} -> {dst_rel}.")
        copied.append(
            {
                "source_rel": src_rel,
                "dest_rel": dst_rel,
                "bytes": src_bytes,
                "sha256": dst_sha,
                "verified": True,
            }
        )

    # 1. Stage authoritative checkpoints (last.pt and, when present, best.pt)
    _copy_verified(plan["auth_last_source_rel"], "checkpoints/last.pt")
    if plan["has_best_checkpoint"] and plan["auth_best_source_rel"] is not None:
        _copy_verified(plan["auth_best_source_rel"], "checkpoints/best.pt")

    # 2. Stage or reconcile best_val_summary.json
    if plan["has_best_checkpoint"]:
        if plan["reconcile_best_val_summary"]:
            assert plan["reconstructed_best_val_summary"] is not None
            _write_json_atomic(dst / "best_val_summary.json", plan["reconstructed_best_val_summary"])
            reconciled_written.append("best_val_summary.json")
        else:
            _copy_verified("best_val_summary.json", "best_val_summary.json")

    # 3. Stage or reconcile epoch_history.json
    if plan["reconcile_epoch_history"]:
        _write_json_atomic(dst / "epoch_history.json", {"history": plan["auth_history"]})
        reconciled_written.append("epoch_history.json")
    else:
        _copy_verified("epoch_history.json", "epoch_history.json")

    # 4. Stage or reconcile run_metadata.json
    if plan["reconcile_run_metadata"]:
        assert plan["reconciled_meta_payload"] is not None
        _write_json_atomic(dst / "run_metadata.json", plan["reconciled_meta_payload"])
        reconciled_written.append("run_metadata.json")
    else:
        _copy_verified("run_metadata.json", "run_metadata.json")

    # 5. Copy optional prior summaries/reports if present
    for opt_rel in (
        "latest_val_summary.json",
        "last_completed_val_summary.json",
        "final_val_summary.json",
        "preflight_report.json",
        "protocol_and_pipeline_comparison.json",
    ):
        if (src / opt_rel).is_file():
            _copy_verified(opt_rel, opt_rel)

    receipt = {
        "staged_at_utc": datetime.now(timezone.utc).isoformat(),
        "source_run_dir": str(src),
        "dest_run_dir": str(dst),
        "run_id": live_config.get("run_id"),
        "source_epochs_completed": int(plan["auth_epochs_completed"]),
        "source_best_epoch": int(plan["auth_best_epoch"]),
        "source_best_selection_score": float(plan["auth_best_selection_score"]),
        "has_best_checkpoint": bool(plan["has_best_checkpoint"]),
        "reconciled_last_from_newer_best": bool(plan["reconciled_last_from_newer_best"]),
        "reconciled_best_from_matching_last": bool(plan["reconciled_best_from_matching_last"]),
        "reconcile_epoch_history": bool(plan["reconcile_epoch_history"]),
        "reconcile_run_metadata": bool(plan["reconcile_run_metadata"]),
        "reconcile_best_val_summary": bool(plan["reconcile_best_val_summary"]),
        "reconciliation_actions": list(plan["reconciliation_actions"]),
        "reconciled_files_written": reconciled_written,
        "resume_compatibility": plan["resume_compatibility"],
        "n_files_verified": len(copied),
        "files": copied,
    }
    _write_json_atomic(dst / "resume_staging_verification.json", receipt)
    return receipt


# ══════════════════════════════════════════════════════════════════════════════
# 5. COMPREHENSIVE NATIVE-SPACE EVALUATION (BEST & LAST, MISSES, EMPTY-REF FPs)
# ══════════════════════════════════════════════════════════════════════════════

def _checkpoint_weights_fingerprint(state_dict: Mapping[str, torch.Tensor]) -> str:
    """Deterministic SHA-256 digest of model state_dict tensors (keys + shapes + bytes)."""
    h = hashlib.sha256()
    for k in sorted(state_dict.keys()):
        t = state_dict[k].detach().cpu().contiguous()
        h.update(k.encode("utf-8"))
        h.update(str(tuple(t.shape)).encode("utf-8"))
        h.update(str(t.dtype).encode("utf-8"))
        h.update(t.numpy().tobytes())
    return h.hexdigest()


def _summarize_swin_unetr_native_results_v2(
    *,
    case_results: Sequence[Mapping[str, Any]],
    all_four_zero_audit_rows: Sequence[Mapping[str, Any]],
    n_bootstrap: int,
    seed: int,
    checkpoint_role: str,
    checkpoint_path: Optional[Path],
    checkpoint_epoch: Optional[int],
    weights_sha256: Optional[str],
    eval_seconds: float,
    peak_alloc_mb: Optional[float],
    peak_res_mb: Optional[float],
) -> Dict[str, Any]:
    """
    Aggregate native-space case results into the full SwinUNETR reporting schema:
      - Macro-4 All-State & Present-Ref (patient-averaged primary, scan-level secondary)
      - Per-region Dice, Defined-Only HD95 (with exact contributing scan/patient counts
        and excluded FN/FP/both-empty counts), and Penalized HD95 separately
      - ET and NETC misses (empty-prediction FN scans & groups; NETC spatial overlap vs disjoint)
      - Empty-reference false positives per region + all-4-zero-MRI foreground audit
      - Per-patient summary table across all inner-validation base-ID groups
    """
    agg = aggregate_cohort_metrics_v2(case_results, n_bootstrap=n_bootstrap, seed=seed)
    selection_score = float(agg["primary_macro_4"]["dice_all"]["patient_averaged"]["mean"])

    # Structured per-region summary explicitly separating defined-only vs penalized HD95
    per_region_report: Dict[str, Any] = {}
    empty_ref_fp_report: Dict[str, Any] = {}

    for grp_key, rnames in (("primary_regions", PRIMARY_REGIONS_V2), ("auxiliary_regions", AUXILIARY_REGIONS_V2)):
        for rname in rnames:
            ra = agg[grp_key][rname]
            st = ra["state_counts"]
            fp_cases = []
            for cr in case_results:
                rm = cr[grp_key][rname]
                if rm["state"] == CASE_STATE_FP_EMPTY_REF:
                    fp_cases.append(
                        {
                            "case_id": str(cr["case_id"]),
                            "patient_id": str(cr["patient_id"]),
                            "fp_voxels": int(rm["fp_voxels"]),
                            "pred_volume_cm3": float(rm["pred_volume_cm3"]),
                        }
                    )

            n_pres_ref = int(st[CASE_STATE_BOTH_PRESENT]) + int(st[CASE_STATE_FN_EMPTY_PRED])
            n_empty_ref = int(st[CASE_STATE_BOTH_EMPTY]) + int(st[CASE_STATE_FP_EMPTY_REF])
            fp_rate_empty_ref = (
                float(st[CASE_STATE_FP_EMPTY_REF] / n_empty_ref) if n_empty_ref > 0 else None
            )

            per_region_report[rname] = {
                "group": "primary" if grp_key == "primary_regions" else "auxiliary",
                "dice_all_patient_avg": ra["dice_all"]["patient_averaged"],
                "dice_all_scan_level": ra["dice_all"]["scan_level"],
                "dice_present_ref_patient_avg": ra["dice_present_ref"]["patient_averaged"],
                "dice_present_ref_scan_level": ra["dice_present_ref"]["scan_level"],
                "defined_only_hd95_mm": {
                    "label": "defined-only HD95 (both_present scans only; excludes FN empty-pred, FP empty-ref, and both-empty)",
                    "patient_averaged": ra["hd95_defined_mm"]["patient_averaged"],
                    "scan_level": ra["hd95_defined_mm"]["scan_level"],
                    "n_scans_contributing": int(st[CASE_STATE_BOTH_PRESENT]),
                    "n_patients_contributing": int(ra["hd95_defined_mm"]["patient_averaged"]["n_patients_contributing"]),
                    "n_excluded_fn_empty_pred": int(st[CASE_STATE_FN_EMPTY_PRED]),
                    "n_excluded_fp_empty_ref": int(st[CASE_STATE_FP_EMPTY_REF]),
                    "n_excluded_both_empty": int(st[CASE_STATE_BOTH_EMPTY]),
                },
                "penalized_hd95_mm": {
                    "label": f"penalized HD95 ({DEFAULT_HD95_PENALTY_MM:.0f} mm penalty for FN/FP, 0 mm for both-empty)",
                    "penalty_mm": float(DEFAULT_HD95_PENALTY_MM),
                    "patient_averaged": ra["hd95_penalized_mm"]["patient_averaged"],
                    "scan_level": ra["hd95_penalized_mm"]["scan_level"],
                },
                "state_counts": dict(st),
                "n_present_ref_scans": n_pres_ref,
                "n_empty_ref_scans": n_empty_ref,
                "nonempty_pred_rate_on_present_ref": st["nonempty_pred_rate_on_present_ref"],
            }

            empty_ref_fp_report[rname] = {
                "n_empty_ref_scans": n_empty_ref,
                "n_both_empty_scans": int(st[CASE_STATE_BOTH_EMPTY]),
                "n_fp_empty_ref_scans": int(st[CASE_STATE_FP_EMPTY_REF]),
                "fp_rate_on_empty_ref": fp_rate_empty_ref,
                "empty_ref_specificity": st["empty_ref_specificity"],
                "total_fp_voxels_on_empty_ref": int(st["total_fp_voxels_on_empty_ref"]),
                "fp_cases": fp_cases,
            }

    # Explicit ET and NETC miss audit
    et_fn_cases: List[Dict[str, Any]] = []
    et_present_count = 0
    et_overlap_count = 0
    et_disjoint_count = 0

    netc_fn_cases: List[Dict[str, Any]] = []
    netc_present_count = 0
    netc_overlap_count = 0
    netc_disjoint_count = 0
    netc_overlap_cases: List[Dict[str, Any]] = []

    for cr in case_results:
        et_m = cr["primary_regions"]["ET"]
        if int(et_m["ref_voxels"]) > 0:
            et_present_count += 1
            if et_m["state"] == CASE_STATE_FN_EMPTY_PRED:
                et_fn_cases.append(
                    {
                        "case_id": str(cr["case_id"]),
                        "patient_id": str(cr["patient_id"]),
                        "ref_voxels": int(et_m["ref_voxels"]),
                        "ref_volume_cm3": float(et_m["ref_volume_cm3"]),
                    }
                )
            elif int(et_m["intersection_voxels"]) > 0:
                et_overlap_count += 1
            else:
                et_disjoint_count += 1

        nc_m = cr["auxiliary_regions"]["NETC"]
        if int(nc_m["ref_voxels"]) > 0:
            netc_present_count += 1
            if nc_m["state"] == CASE_STATE_FN_EMPTY_PRED:
                netc_fn_cases.append(
                    {
                        "case_id": str(cr["case_id"]),
                        "patient_id": str(cr["patient_id"]),
                        "ref_voxels": int(nc_m["ref_voxels"]),
                        "ref_volume_cm3": float(nc_m["ref_volume_cm3"]),
                    }
                )
            elif int(nc_m["intersection_voxels"]) > 0:
                netc_overlap_count += 1
                netc_overlap_cases.append(
                    {
                        "case_id": str(cr["case_id"]),
                        "patient_id": str(cr["patient_id"]),
                        "dice": float(nc_m["dice"]),
                        "intersection_voxels": int(nc_m["intersection_voxels"]),
                        "pred_voxels": int(nc_m["pred_voxels"]),
                        "ref_voxels": int(nc_m["ref_voxels"]),
                    }
                )
            else:
                netc_disjoint_count += 1

    et_and_netc_miss_audit = {
        "ET": {
            "n_present_ref_scans": et_present_count,
            "n_empty_pred_fn_scans": len(et_fn_cases),
            "n_empty_pred_fn_patient_groups": len({c["patient_id"] for c in et_fn_cases}),
            "n_spatial_overlap_scans": et_overlap_count,
            "n_disjoint_nonempty_pred_scans": et_disjoint_count,
            "empty_pred_fn_cases": sorted(et_fn_cases, key=lambda x: x["case_id"]),
        },
        "NETC": {
            "n_present_ref_scans": netc_present_count,
            "n_empty_pred_fn_scans": len(netc_fn_cases),
            "n_empty_pred_fn_patient_groups": len({c["patient_id"] for c in netc_fn_cases}),
            "n_spatial_overlap_scans": netc_overlap_count,
            "n_disjoint_nonempty_pred_scans": netc_disjoint_count,
            "empty_pred_fn_cases": sorted(netc_fn_cases, key=lambda x: x["case_id"]),
            "spatial_overlap_cases": sorted(netc_overlap_cases, key=lambda x: x["case_id"]),
        },
    }

    # All-4-zero-MRI foreground audit summary
    total_all4zero_fg_vox = sum(int(r["pred_fg_on_all_four_zero_mri_voxels"]) for r in all_four_zero_audit_rows)
    n_scans_with_all4zero_fg = sum(
        1 for r in all_four_zero_audit_rows if int(r["pred_fg_on_all_four_zero_mri_voxels"]) > 0
    )
    all_four_zero_mri_audit = {
        "n_scans_audited": len(all_four_zero_audit_rows),
        "n_scans_with_nonzero_fg_on_all4zero_mri": n_scans_with_all4zero_fg,
        "total_pred_fg_voxels_on_all4zero_mri": int(total_all4zero_fg_vox),
        "per_scan": list(all_four_zero_audit_rows),
    }

    # Patient-level summary table across all inner-validation base-ID groups
    by_pt: Dict[str, List[Mapping[str, Any]]] = defaultdict(list)
    for cr in case_results:
        by_pt[str(cr["patient_id"])].append(cr)

    patient_level_results: List[Dict[str, Any]] = []
    for pid in sorted(by_pt.keys()):
        rows = by_pt[pid]
        m4_all = [float(r["primary_macro_4"]["dice_all"]) for r in rows]
        m4_pres = [
            float(r["primary_macro_4"]["dice_present_ref"])
            for r in rows
            if r["primary_macro_4"]["dice_present_ref"] is not None
        ]
        reg_means: Dict[str, float] = {}
        for rname in PRIMARY_REGIONS_V2:
            reg_means[f"{rname}_dice_all"] = round(
                float(np.mean([float(r["primary_regions"][rname]["dice"]) for r in rows])), 6
            )
        for rname in AUXILIARY_REGIONS_V2:
            reg_means[f"{rname}_dice_all"] = round(
                float(np.mean([float(r["auxiliary_regions"][rname]["dice"]) for r in rows])), 6
            )
        patient_level_results.append(
            {
                "patient_id": pid,
                "n_scans": len(rows),
                "case_ids": sorted(str(r["case_id"]) for r in rows),
                "primary_macro_4_dice_all_mean": round(float(np.mean(m4_all)), 6),
                "primary_macro_4_dice_present_ref_mean": (
                    round(float(np.mean(m4_pres)), 6) if m4_pres else None
                ),
                "et_empty_pred_fn_scans": sum(
                    1 for r in rows if r["primary_regions"]["ET"]["state"] == CASE_STATE_FN_EMPTY_PRED
                ),
                "netc_empty_pred_fn_scans": sum(
                    1 for r in rows if r["auxiliary_regions"]["NETC"]["state"] == CASE_STATE_FN_EMPTY_PRED
                ),
                **reg_means,
            }
        )

    case_scores = [
        {
            "case_id": str(cr["case_id"]),
            "patient_id": str(cr["patient_id"]),
            "primary_macro_4_dice_all": float(cr["primary_macro_4"]["dice_all"]),
        }
        for cr in case_results
    ]

    return {
        "evaluation_version": SWIN_UNETR_V2_VERSION,
        "partition": "val",
        "outer_test_locked": True,
        "checkpoint_role": checkpoint_role,
        "checkpoint_path": None if checkpoint_path is None else str(checkpoint_path),
        "checkpoint_epoch": checkpoint_epoch,
        "weights_sha256": weights_sha256,
        "selection_metric_name": SELECTION_METRIC_NAME,
        "selection_score": selection_score,
        "n_patients": int(agg["n_patients"]),
        "n_scans": int(agg["n_scans"]),
        "primary_macro_4": agg["primary_macro_4"],
        "per_region_metrics": per_region_report,
        "et_and_netc_miss_audit": et_and_netc_miss_audit,
        "empty_reference_fp_audit": empty_ref_fp_report,
        "all_four_zero_mri_audit": all_four_zero_mri_audit,
        "patient_level_results": patient_level_results,
        "selected_overlay_cases": select_median_and_worst_cases_v2(case_scores),
        "case_results": list(case_results),
        "eval_seconds": round(float(eval_seconds), 2),
        "peak_allocated_mb": peak_alloc_mb,
        "peak_reserved_mb": peak_res_mb,
    }


def evaluate_swin_unetr_native_val_v2(
    *,
    model: nn.Module,
    val_loader: Any,
    sw_config: SlidingWindowConfigV2,
    device: torch.device,
    data_dir: Optional[Path] = None,
    partition: str = "val",
    n_bootstrap: int = 500,
    seed: int = SWIN_UNETR_DEFAULT_SEED,
    checkpoint_role: str = "live_model",
    checkpoint_path: Optional[Path] = None,
    checkpoint_epoch: Optional[int] = None,
    weights_sha256: Optional[str] = None,
    save_predictions_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    """
    Evaluate a 5-class SwinUNETR model in native NIfTI geometry strictly on the
    inner validation holdout (``partition='val'``). Unconditionally refuses
    ``partition='test'`` to enforce the outer-test lock.
    """
    if partition != "val":
        raise ValueError(
            f"Outer-test evaluation is STRICTLY LOCKED in SwinUNETR Fold 0 baseline "
            f"(got partition={partition!r}; only 'val' is allowed)."
        )

    t0 = time.perf_counter()
    if device.type == "cuda" and torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats(device)

    if save_predictions_dir is not None:
        save_predictions_dir = Path(save_predictions_dir)
        save_predictions_dir.mkdir(parents=True, exist_ok=True)

    model.eval()
    case_results: List[Dict[str, Any]] = []
    all4zero_rows: List[Dict[str, Any]] = []

    with torch.no_grad():
        for batch in val_loader:
            if batch["partition"][0] != "val":
                raise ValueError(
                    f"Validation batch has forbidden partition={batch['partition'][0]!r}; expected 'val'."
                )
            cid = str(batch["case_id"][0])
            pid = str(batch["patient_id"][0])
            record = batch["record"][0]
            pp_img = batch["image"]
            pp_lbl = batch["label"]

            infer_res = sliding_window_infer_v2(model, pp_img, config=sw_config, device=device)
            pred_native_nii = restore_label_to_native_nifti(infer_res["pred_labels_pp"], record)
            ref_native_nii = restore_label_to_native_nifti(
                pp_lbl[0].numpy().astype(LABEL_DTYPE_V2), record
            )
            pred_native = np.asarray(pred_native_nii.dataobj).astype(LABEL_DTYPE_V2, copy=False)
            ref_native = np.asarray(ref_native_nii.dataobj).astype(LABEL_DTYPE_V2, copy=False)
            spacing = tuple(float(z) for z in pred_native_nii.header.get_zooms()[:3])

            if save_predictions_dir is not None:
                nib.save(pred_native_nii, str(save_predictions_dir / f"{cid}_pred.nii.gz"))

            cr = evaluate_case_v2(
                pred_native,
                ref_native,
                case_id=cid,
                patient_id=pid,
                spacing_mm=spacing,
            )
            case_results.append(cr)

            # Audit foreground predictions on all-4-zero native MRI voxels when raw data_dir is available
            all4zero_fg_vox = 0
            all4zero_total_vox: Optional[int] = None
            if data_dir is not None:
                cpaths = resolve_case_paths_v2(Path(data_dir) / cid, cid, require_label=False)
                nonzero_any = np.zeros(pred_native.shape, dtype=np.bool_)
                for mod in MODALITY_ORDER_V2:
                    vol = np.asarray(nib.load(str(cpaths[mod])).dataobj)
                    nonzero_any |= vol != 0
                all4zero_mask = ~nonzero_any
                all4zero_total_vox = int(np.count_nonzero(all4zero_mask))
                all4zero_fg_vox = int(np.count_nonzero((pred_native > 0) & all4zero_mask))

            all4zero_rows.append(
                {
                    "case_id": cid,
                    "patient_id": pid,
                    "all_four_zero_mri_voxels": all4zero_total_vox,
                    "pred_fg_on_all_four_zero_mri_voxels": all4zero_fg_vox,
                }
            )

    if device.type == "cuda" and torch.cuda.is_available():
        torch.cuda.synchronize(device)
        peak_alloc_mb: Optional[float] = round(torch.cuda.max_memory_allocated(device) / (1024**2), 2)
        peak_res_mb: Optional[float] = round(torch.cuda.max_memory_reserved(device) / (1024**2), 2)
    else:
        peak_alloc_mb = None
        peak_res_mb = None

    return _summarize_swin_unetr_native_results_v2(
        case_results=case_results,
        all_four_zero_audit_rows=all4zero_rows,
        n_bootstrap=n_bootstrap,
        seed=seed,
        checkpoint_role=checkpoint_role,
        checkpoint_path=checkpoint_path,
        checkpoint_epoch=checkpoint_epoch,
        weights_sha256=weights_sha256,
        eval_seconds=time.perf_counter() - t0,
        peak_alloc_mb=peak_alloc_mb,
        peak_res_mb=peak_res_mb,
    )


def evaluate_swin_unetr_best_and_last_v2(
    *,
    config: SwinUNETRFold0ConfigV2,
    run_dir: Path,
    data_dir: Path,
    cache_dir: Path,
    device: torch.device,
    manifest_path: Path = DEFAULT_MANIFEST_PATH,
    save_predictions: bool = True,
    val_case_dicts_override: Optional[Sequence[Mapping[str, Any]]] = None,
    allow_synthetic_override: bool = False,
    strict_monai_pin: bool = False,
) -> Dict[str, Any]:
    """
    Evaluate BOTH ``checkpoints/best.pt`` and ``checkpoints/last.pt`` in native
    NIfTI geometry on the inner validation holdout ONLY.

    Checks exact tensor fingerprint equality first: if ``best.pt`` and ``last.pt``
    hold identical weights, skips redundant second inference and explicitly marks
    ``best_and_last_weights_identical=True``.
    """
    run_dir = Path(run_dir)
    best_path = run_dir / "checkpoints" / "best.pt"
    last_path = run_dir / "checkpoints" / "last.pt"
    if not last_path.is_file():
        raise FileNotFoundError(f"Missing last checkpoint for native evaluation: {last_path}")
    if not best_path.is_file():
        raise FileNotFoundError(f"Missing best checkpoint for native evaluation: {best_path}")

    if allow_synthetic_override:
        expected_manifest_sha: Optional[str] = "0" * 64
    else:
        expected_manifest_sha = load_verified_manifest_v2(manifest_path)["manifest_structure_sha256"]

    ck_best_raw = torch.load(str(best_path), map_location="cpu", weights_only=False)
    ck_last_raw = torch.load(str(last_path), map_location="cpu", weights_only=False)
    best_w_sha = _checkpoint_weights_fingerprint(ck_best_raw["model_state_dict"])
    last_w_sha = _checkpoint_weights_fingerprint(ck_last_raw["model_state_dict"])
    weights_identical = best_w_sha == last_w_sha
    best_ep = int(ck_best_raw["epoch"])
    last_ep = int(ck_last_raw["epoch"])
    del ck_best_raw, ck_last_raw

    val_loader, _ = build_eval_loader_v2(
        fold=config.fold,
        partition="val",
        manifest_path=manifest_path,
        data_dir=Path(data_dir),
        include_label=True,
        num_workers=0,
        pin_memory=False,
        preprocess_config=config.preprocess_config,
        cache_mode=config.cache_mode,
        cache_dir=Path(cache_dir),
        seed=config.seed,
        case_dicts_override=val_case_dicts_override,
        allow_synthetic_override=allow_synthetic_override,
    )

    use_amp_eff = bool(config.use_amp and device.type == "cuda")
    sw_cfg = SlidingWindowConfigV2(
        roi_size=config.sw_roi_size,
        overlap=config.sw_overlap,
        blend_mode=config.sw_blend_mode,
        sw_batch_size=config.sw_batch_size,
        use_amp=use_amp_eff,
    )
    arch_cfg = config.resolved_arch_config()
    model, _ = build_swin_unetr_v2(arch_cfg, seed=config.seed, strict_monai_pin=strict_monai_pin)
    model = model.to(device)

    raw_data_for_audit = Path(data_dir)

    # 1. Evaluate best.pt
    load_checkpoint_v2(
        best_path,
        model=model,
        restore_rng=False,
        map_location=device,
        expected_manifest_sha256=expected_manifest_sha,
    )
    best_eval = evaluate_swin_unetr_native_val_v2(
        model=model,
        val_loader=val_loader,
        sw_config=sw_cfg,
        device=device,
        data_dir=raw_data_for_audit,
        partition="val",
        n_bootstrap=config.val_n_bootstrap,
        seed=config.seed + 1001,
        checkpoint_role="best",
        checkpoint_path=best_path,
        checkpoint_epoch=best_ep,
        weights_sha256=best_w_sha,
        save_predictions_dir=(run_dir / "native_preds_best") if save_predictions else None,
    )
    _write_json_atomic(run_dir / "native_val_eval_best.json", best_eval)

    # 2. Evaluate last.pt (or reuse verified identical best_eval)
    if weights_identical:
        last_eval = dict(best_eval)
        last_eval["checkpoint_role"] = "last"
        last_eval["checkpoint_path"] = str(last_path)
        last_eval["checkpoint_epoch"] = last_ep
        last_eval["weights_sha256"] = last_w_sha
        last_eval["reused_from_identical_best_weights"] = True
    else:
        load_checkpoint_v2(
            last_path,
            model=model,
            restore_rng=False,
            map_location=device,
            expected_manifest_sha256=expected_manifest_sha,
        )
        last_eval = evaluate_swin_unetr_native_val_v2(
            model=model,
            val_loader=val_loader,
            sw_config=sw_cfg,
            device=device,
            data_dir=raw_data_for_audit,
            partition="val",
            n_bootstrap=config.val_n_bootstrap,
            seed=config.seed + 1002,
            checkpoint_role="last",
            checkpoint_path=last_path,
            checkpoint_epoch=last_ep,
            weights_sha256=last_w_sha,
            save_predictions_dir=(run_dir / "native_preds_last") if save_predictions else None,
        )
        last_eval["reused_from_identical_best_weights"] = False
    _write_json_atomic(run_dir / "native_val_eval_last.json", last_eval)

    del model
    release_gpu_memory_v2(device)

    combined = {
        "evaluation_version": SWIN_UNETR_V2_VERSION,
        "evaluated_at_utc": datetime.now(timezone.utc).isoformat(),
        "run_id": config.run_id,
        "outer_test_locked": True,
        "best_epoch": best_ep,
        "last_epoch": last_ep,
        "best_weights_sha256": best_w_sha,
        "last_weights_sha256": last_w_sha,
        "best_and_last_weights_identical": weights_identical,
        "best_selection_score": best_eval["selection_score"],
        "last_selection_score": last_eval["selection_score"],
        "best_eval_path": str(run_dir / "native_val_eval_best.json"),
        "last_eval_path": str(run_dir / "native_val_eval_last.json"),
        "best_eval": best_eval,
        "last_eval": last_eval,
    }
    _write_json_atomic(run_dir / "native_val_eval_combined_summary.json", combined)
    return combined


# ══════════════════════════════════════════════════════════════════════════════
# 6. MAIN EPOCH-BOUNDARY TRAINING RUNNER (OPT-IN GATED)
# ══════════════════════════════════════════════════════════════════════════════

def run_swin_unetr_fold0_baseline_v2(
    *,
    config: SwinUNETRFold0ConfigV2,
    data_dir: Path,
    run_dir: Path,
    cache_dir: Path,
    device: torch.device,
    manifest_path: Path = DEFAULT_MANIFEST_PATH,
    resume_from: Optional[Path] = None,
    resume_from_run_dir: Optional[Path] = None,
    auto_resume_last: bool = True,
    max_epochs_this_session: Optional[int] = None,
    verbose_epoch_log: bool = True,
    strict_monai_pin: bool = False,
    model_init_hook: Optional[Callable[[nn.Module, Dict[str, Any]], Dict[str, Any]]] = None,
    initialization_config_override: Optional[Mapping[str, Any]] = None,
    # Test-only overrides (synthetic unit tests must opt in explicitly)
    train_case_dicts_override: Optional[Sequence[Mapping[str, Any]]] = None,
    val_case_dicts_override: Optional[Sequence[Mapping[str, Any]]] = None,
    allow_synthetic_override: bool = False,
) -> Dict[str, Any]:
    """
    Execute the corrected 5-class SwinUNETR Fold 0 development baseline with:
      - strict ``config.run_training=False`` opt-in gate,
      - fresh-weight explicit-seed initialization (or an explicitly audited
        encoder-initialization hook when invoked by a controlled transfer
        experiment),
      - atomic per-epoch ``last.pt`` saving (EVERY completed epoch) + ``best.pt``
        selection on patient-averaged ``primary_macro_4.dice_all``,
      - strict validated epoch-boundary resume (in-place or from prior run dir).
    """
    effective_config_dict = config.to_dict()
    if initialization_config_override is not None:
        effective_config_dict["initialization"] = dict(initialization_config_override)

    if not config.run_training:
        return {
            "training_executed": False,
            "reason": "SwinUNETRFold0ConfigV2.run_training is False (explicit opt-in required).",
            "config": effective_config_dict,
        }

    t_run = time.perf_counter()
    run_dir = Path(run_dir)
    ckpt_dir = run_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    last_ckpt_path = ckpt_dir / "last.pt"
    best_ckpt_path = ckpt_dir / "best.pt"

    if last_ckpt_path.is_file() and resume_from is None and not auto_resume_last:
        raise ValueError(
            f"Existing checkpoint found at {last_ckpt_path} with auto_resume_last=False. "
            "Use a separate run_dir or set auto_resume_last=True to resume."
        )

    if allow_synthetic_override:
        manifest_id = "synthetic_unit_test_manifest"
        manifest_sha = "0" * 64
    else:
        manifest = load_verified_manifest_v2(manifest_path)
        manifest_id = manifest["manifest_id"]
        manifest_sha = manifest["manifest_structure_sha256"]

    seed_everything_v2(config.seed)
    use_amp_eff = bool(config.use_amp and device.type == "cuda")

    train_loader, _, train_sampler = build_train_loader_v2(
        fold=config.fold,
        manifest_path=manifest_path,
        data_dir=Path(data_dir),
        batch_size=config.batch_size,
        num_workers=config.num_workers,
        pin_memory=bool(config.pin_memory and device.type == "cuda"),
        preprocess_config=config.preprocess_config,
        sampling_config=config.sampling_config,
        aug_config=config.aug_config,
        sampler_config=PatientBalancedSamplerConfigV2(
            samples_per_epoch=config.samples_per_epoch,
            base_seed=config.seed,
        ),
        cache_mode=config.cache_mode,
        cache_dir=Path(cache_dir),
        seed=config.seed,
        case_dicts_override=train_case_dicts_override,
        allow_synthetic_override=allow_synthetic_override,
    )
    val_loader, _ = build_eval_loader_v2(
        fold=config.fold,
        partition="val",
        manifest_path=manifest_path,
        data_dir=Path(data_dir),
        include_label=True,
        num_workers=0,
        pin_memory=False,
        preprocess_config=config.preprocess_config,
        cache_mode=config.cache_mode,
        cache_dir=Path(cache_dir),
        seed=config.seed,
        case_dicts_override=val_case_dicts_override,
        allow_synthetic_override=allow_synthetic_override,
    )

    arch_cfg = config.resolved_arch_config()
    model, model_meta = build_swin_unetr_v2(
        arch_cfg, seed=config.seed, strict_monai_pin=strict_monai_pin
    )
    if model_init_hook is not None:
        init_hook_report = dict(model_init_hook(model, model_meta))
        model_meta["model_init_hook_report"] = init_hook_report
    model = model.to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=config.lr, weight_decay=config.weight_decay
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=int(config.max_epochs), eta_min=float(config.eta_min)
    )
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp_eff) if use_amp_eff else None
    loss_fn = SoftmaxDiceCELossV2(config.loss_config)
    sw_cfg = SlidingWindowConfigV2(
        roi_size=config.sw_roi_size,
        overlap=config.sw_overlap,
        blend_mode=config.sw_blend_mode,
        sw_batch_size=config.sw_batch_size,
        use_amp=use_amp_eff,
    )

    start_epoch = 0
    global_step = 0
    best_selection_score = -1.0
    best_epoch = -1
    history: List[Dict[str, Any]] = []
    resumed_from_path: Optional[str] = None
    resume_compatibility: Optional[Dict[str, Any]] = None
    resume_staging_verification: Optional[Dict[str, Any]] = None

    stopper = EarlyStoppingTrackerV2(
        enabled=bool(config.early_stopping_enabled),
        patience=config.early_stopping_patience,
        min_delta=float(config.early_stopping_min_delta),
        metric_name=config.selection_metric,
    )

    if resume_from is not None and resume_from_run_dir is not None:
        raise ValueError("Pass either resume_from_run_dir or resume_from, not both.")

    if resume_from_run_dir is not None:
        resume_staging_verification = stage_swin_unetr_resumed_run_dir_v2(
            source_run_dir=Path(resume_from_run_dir),
            dest_run_dir=run_dir,
            live_config=effective_config_dict,
            expected_manifest_sha256=manifest_sha,
        )
        effective_resume: Optional[Path] = last_ckpt_path
    elif resume_from is not None:
        effective_resume = Path(resume_from)
    elif auto_resume_last and (last_ckpt_path.is_file() or best_ckpt_path.is_file()):
        # In-place recovery reconciliation (handles abrupt crash between best.pt / last.pt / JSONs)
        in_place_plan = _inspect_and_reconcile_run_dir_state_v2(
            source_run_dir=run_dir,
            live_config=effective_config_dict,
            expected_manifest_sha256=manifest_sha,
        )
        if in_place_plan["reconciled_last_from_newer_best"]:
            _atomic_copy_file_v2(best_ckpt_path, last_ckpt_path)
        if in_place_plan["reconciled_best_from_matching_last"]:
            _atomic_copy_file_v2(last_ckpt_path, best_ckpt_path)
        if in_place_plan["reconcile_best_val_summary"] and in_place_plan["reconstructed_best_val_summary"] is not None:
            _write_json_atomic(run_dir / "best_val_summary.json", in_place_plan["reconstructed_best_val_summary"])
        if in_place_plan["reconcile_epoch_history"]:
            _write_json_atomic(run_dir / "epoch_history.json", {"history": in_place_plan["auth_history"]})
        if in_place_plan["reconcile_run_metadata"] and in_place_plan["reconciled_meta_payload"] is not None:
            _write_json_atomic(run_dir / "run_metadata.json", in_place_plan["reconciled_meta_payload"])
        effective_resume = last_ckpt_path
    else:
        effective_resume = None

    if effective_resume is not None:
        raw_ckpt_meta = torch.load(str(effective_resume), map_location="cpu", weights_only=False)
        resume_compatibility = validate_swin_unetr_resume_compatibility_v2(
            raw_ckpt_meta.get("config", {}),
            effective_config_dict,
        )
        del raw_ckpt_meta

        ckpt = load_checkpoint_v2(
            Path(effective_resume),
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            scaler=scaler,
            sampler=train_sampler,
            restore_rng=True,
            map_location=device,
            expected_manifest_sha256=manifest_sha,
        )
        extra = ckpt.get("extra", {})
        start_epoch = int(extra.get("next_epoch", int(ckpt["epoch"]) + 1))
        global_step = int(ckpt["step"])
        best_selection_score = float(extra.get("best_selection_score", -1.0))
        best_epoch = int(extra.get("best_epoch", -1))
        history = list(extra.get("history", []))
        if "early_stopping_state" in extra:
            stopper.load_state_dict(extra["early_stopping_state"])
        elif stopper.enabled:
            raise ValueError(
                "Early stopping is enabled in live config, but resumed checkpoint lacks "
                "extra['early_stopping_state']; refusing to resume with reset patience."
            )
        expected_plan_sha = extra.get("next_epoch_sampling_plan_sha256")
        if expected_plan_sha is not None and start_epoch < int(config.max_epochs) and not stopper.stopped:
            actual_plan_sha = hash_sampling_plan_v2(train_sampler.plan_epoch(start_epoch))
            if actual_plan_sha != expected_plan_sha:
                raise RuntimeError(
                    f"Epoch-boundary resume sampling plan mismatch for epoch {start_epoch}: "
                    f"actual={actual_plan_sha}, expected={expected_plan_sha}."
                )
        resumed_from_path = str(Path(effective_resume))

    already_completed = bool(start_epoch >= int(config.max_epochs) or stopper.stopped)
    end_epoch_exclusive = start_epoch if already_completed else int(config.max_epochs)
    if max_epochs_this_session is not None and not already_completed:
        if int(max_epochs_this_session) < 1:
            raise ValueError(f"max_epochs_this_session must be >= 1, got {max_epochs_this_session}.")
        end_epoch_exclusive = min(int(config.max_epochs), start_epoch + int(max_epochs_this_session))

    planned_steps_per_epoch = int(len(train_loader))
    planned_total_updates = int(config.max_epochs) * planned_steps_per_epoch
    raw_data_for_audit = Path(data_dir)
    epoch_log_lines: List[str] = []
    started_at_utc = datetime.now(timezone.utc).isoformat()
    code_provenance = get_git_provenance_v2()
    pipeline_comparison = build_swin_unetr_pipeline_comparison_spec_v2(config)

    best_val_summary_path = run_dir / "best_val_summary.json"
    latest_val_summary_path = run_dir / "latest_val_summary.json"
    final_val_summary_path = run_dir / "final_val_summary.json"

    # Persist startup metadata & history atomically BEFORE epoch loop so abrupt crashes remain recoverable
    if not (run_dir / "epoch_history.json").is_file():
        _write_json_atomic(run_dir / "epoch_history.json", {"history": history})
    startup_metadata = _build_swin_unetr_run_metadata_v2(
        config=config,
        effective_config_dict=effective_config_dict,
        run_status="completed" if already_completed else "in_progress",
        stop_reason="already_completed_prior_session" if already_completed else "training_in_progress",
        stopped_early=bool(stopper.stopped and len(history) < int(config.max_epochs)),
        is_partial_run=bool(len(history) < int(config.max_epochs) and not stopper.stopped),
        planned_total_updates=planned_total_updates,
        epochs_completed=len(history),
        global_step=global_step,
        best_epoch=best_epoch,
        best_selection_score=best_selection_score,
        resumed_from_path=resumed_from_path,
        resume_compatibility=resume_compatibility,
        resume_staging_verification=resume_staging_verification,
        early_stopping_state=stopper.state_dict(),
        session_wall_seconds=time.perf_counter() - t_run,
        manifest_id=manifest_id,
        manifest_sha=manifest_sha,
        code_provenance=code_provenance,
        model_meta=model_meta,
        pipeline_comparison=pipeline_comparison,
        started_at_utc=started_at_utc,
    )
    _write_json_atomic(run_dir / "run_metadata.json", startup_metadata)

    for epoch in range(start_epoch, end_epoch_exclusive):
        t_ep = time.perf_counter()
        train_sampler.set_epoch(epoch)
        epoch_plan_sha = hash_sampling_plan_v2(train_sampler.plan_epoch(epoch))
        lr_before = float(optimizer.param_groups[0]["lr"])

        tr = _train_one_epoch_v2(
            model=model,
            train_loader=train_loader,
            optimizer=optimizer,
            loss_fn=loss_fn,
            scaler=scaler,
            device=device,
            use_amp_eff=use_amp_eff,
            grad_accum_steps=config.grad_accum_steps,
            grad_clip_norm=config.grad_clip_norm,
            global_step=global_step,
        )
        global_step = int(tr["global_step"])
        scheduler.step()

        should_val = ((epoch + 1) % int(config.val_every_n_epochs) == 0) or (
            (epoch + 1) == int(config.max_epochs)
        )
        val_summary: Optional[Dict[str, Any]] = None
        new_best_val_summary: Optional[Dict[str, Any]] = None
        is_new_best = False
        es_step_info: Optional[Dict[str, Any]] = None

        if should_val:
            val_res = evaluate_swin_unetr_native_val_v2(
                model=model,
                val_loader=val_loader,
                sw_config=sw_cfg,
                device=device,
                data_dir=raw_data_for_audit,
                partition="val",
                n_bootstrap=config.val_n_bootstrap,
                seed=config.seed + epoch,
                checkpoint_role=f"epoch_{epoch + 1}",
                checkpoint_epoch=epoch,
            )
            sel_score = float(val_res["selection_score"])
            # Compact epoch val summary (omit full case_results from per-epoch JSON to keep small)
            val_summary = {k: v for k, v in val_res.items() if k != "case_results"}

            if sel_score > best_selection_score:
                best_selection_score = sel_score
                best_epoch = epoch
                is_new_best = True
                new_best_val_summary = {"best_epoch": best_epoch, **val_summary}

            if stopper.enabled:
                es_step_info = stopper.update(sel_score, epoch)

        ckpt_save_status = "best+last" if is_new_best else "last"
        ep_elapsed_s = round(time.perf_counter() - t_ep, 2)
        cum_elapsed_s = round(time.perf_counter() - t_run, 2)

        epoch_record: Dict[str, Any] = {
            "epoch": epoch,
            "lr": lr_before,
            "sampling_plan_sha256": epoch_plan_sha,
            "train_loss": tr["mean_loss"],
            "train_dice_loss": tr["mean_dice_loss"],
            "train_ce_loss": tr["mean_ce_loss"],
            "n_train_batches": tr["n_batches"],
            "n_unique_train_patients": tr["n_unique_patients_seen"],
            "train_seconds": tr["train_seconds"],
            "global_step": global_step,
            "val_selection_score": val_summary["selection_score"] if val_summary is not None else None,
            "val_seconds": val_summary["eval_seconds"] if val_summary is not None else None,
            "is_new_best": is_new_best,
            "ckpt_save_status": ckpt_save_status,
            "early_stopping_step": es_step_info,
            "epoch_wall_seconds": ep_elapsed_s,
            "session_elapsed_seconds": cum_elapsed_s,
        }
        history.append(epoch_record)

        # Advance sampler to next_epoch BEFORE saving checkpoints so resume starts cleanly at epoch+1
        next_epoch = epoch + 1
        train_sampler.set_epoch(next_epoch)
        next_plan_sha = hash_sampling_plan_v2(train_sampler.plan_epoch(next_epoch))

        ckpt_extra: Dict[str, Any] = {
            "completed_epoch": epoch,
            "next_epoch": next_epoch,
            "next_epoch_sampling_plan_sha256": next_plan_sha,
            "resume_granularity": RESUME_GRANULARITY_POLICY,
            "partial_epoch_policy": PARTIAL_EPOCH_RESTART_NOTE,
            "best_selection_score": best_selection_score,
            "best_epoch": best_epoch,
            "selection_metric": SELECTION_METRIC_NAME,
            "early_stopping_state": stopper.state_dict(),
            "history": history,
        }
        if new_best_val_summary is not None:
            ckpt_extra["best_val_summary"] = new_best_val_summary

        # Crash-consistent epoch-boundary commit order:
        #   1. If new best: save best.pt FIRST (with full epoch state + embedded best_val_summary)
        #      and best_val_summary.json BEFORE last.pt ever records the new best_epoch.
        #   2. Write latest/final val summaries (if validated).
        #   3. Save last.pt atomically (every completed epoch).
        #   4. Write epoch_history.json atomically.
        #   5. Write run_metadata.json atomically (so recovery works after any abrupt crash).
        if is_new_best:
            save_checkpoint_v2(
                best_ckpt_path,
                model=model,
                optimizer=optimizer,
                scheduler=scheduler,
                scaler=scaler,
                sampler=train_sampler,
                step=global_step,
                epoch=epoch,
                seed=config.seed,
                manifest_id=manifest_id,
                manifest_structure_sha256=manifest_sha,
                config=effective_config_dict,
                extra=ckpt_extra,
            )
            assert new_best_val_summary is not None
            _write_json_atomic(best_val_summary_path, new_best_val_summary)

        if should_val and val_summary is not None:
            _write_json_atomic(latest_val_summary_path, {"latest_epoch": epoch, **val_summary})
            if (epoch + 1) == int(config.max_epochs):
                _write_json_atomic(final_val_summary_path, {"final_epoch": epoch, **val_summary})

        save_checkpoint_v2(
            last_ckpt_path,
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            scaler=scaler,
            sampler=train_sampler,
            step=global_step,
            epoch=epoch,
            seed=config.seed,
            manifest_id=manifest_id,
            manifest_structure_sha256=manifest_sha,
            config=effective_config_dict,
            extra=ckpt_extra,
        )

        _write_json_atomic(run_dir / "epoch_history.json", {"history": history})

        ep_meta = _build_swin_unetr_run_metadata_v2(
            config=config,
            effective_config_dict=effective_config_dict,
            run_status="in_progress",
            stop_reason="training_in_progress",
            stopped_early=bool(stopper.stopped and len(history) < int(config.max_epochs)),
            is_partial_run=bool(len(history) < int(config.max_epochs) and not stopper.stopped),
            planned_total_updates=planned_total_updates,
            epochs_completed=len(history),
            global_step=global_step,
            best_epoch=best_epoch,
            best_selection_score=best_selection_score,
            resumed_from_path=resumed_from_path,
            resume_compatibility=resume_compatibility,
            resume_staging_verification=resume_staging_verification,
            early_stopping_state=stopper.state_dict(),
            session_wall_seconds=time.perf_counter() - t_run,
            manifest_id=manifest_id,
            manifest_sha=manifest_sha,
            code_provenance=code_provenance,
            model_meta=model_meta,
            pipeline_comparison=pipeline_comparison,
            started_at_utc=started_at_utc,
        )
        _write_json_atomic(run_dir / "run_metadata.json", ep_meta)

        val_str = f"{val_summary['selection_score']:.4f}" if val_summary is not None else "skipped"
        log_line = (
            f"[SwinUNETR Ep {epoch + 1:02d}/{int(config.max_epochs):02d} | step {global_step}/{planned_total_updates}] "
            f"loss={tr['mean_loss']:.4f} (dice={tr['mean_dice_loss']:.4f}, ce={tr['mean_ce_loss']:.4f}) | "
            f"val_macro4={val_str} | lr={lr_before:.2e} | ep={ep_elapsed_s:.1f}s | ckpt={ckpt_save_status}"
        )
        epoch_log_lines.append(log_line)
        if verbose_epoch_log:
            print(log_line, flush=True)

        if stopper.stopped:
            break

    epochs_completed_count = len(history)
    reached_max = bool(epochs_completed_count >= int(config.max_epochs))
    stopped_early = bool(stopper.stopped and not reached_max)
    is_partial_run = bool(not reached_max and not stopped_early)
    if reached_max:
        run_status = "completed"
        stop_reason = "reached_max_epochs"
    elif stopped_early:
        run_status = "completed_early_stopped"
        stop_reason = str(stopper.stop_reason or "early_stopping_patience_reached")
    else:
        run_status = "interrupted_partial"
        stop_reason = (
            f"session_epoch_cap_reached (completed {epochs_completed_count}/{int(config.max_epochs)} epochs)"
            if max_epochs_this_session is not None
            else f"interrupted_partial (completed {epochs_completed_count}/{int(config.max_epochs)} epochs)"
        )

    run_metadata = _build_swin_unetr_run_metadata_v2(
        config=config,
        effective_config_dict=effective_config_dict,
        run_status=run_status,
        stop_reason=stop_reason,
        stopped_early=stopped_early,
        is_partial_run=is_partial_run,
        planned_total_updates=planned_total_updates,
        epochs_completed=epochs_completed_count,
        global_step=global_step,
        best_epoch=best_epoch,
        best_selection_score=best_selection_score,
        resumed_from_path=resumed_from_path,
        resume_compatibility=resume_compatibility,
        resume_staging_verification=resume_staging_verification,
        early_stopping_state=stopper.state_dict(),
        session_wall_seconds=time.perf_counter() - t_run,
        manifest_id=manifest_id,
        manifest_sha=manifest_sha,
        code_provenance=code_provenance,
        model_meta=model_meta,
        pipeline_comparison=pipeline_comparison,
        started_at_utc=started_at_utc,
    )
    _write_json_atomic(run_dir / "run_metadata.json", run_metadata)

    del model, optimizer, scheduler, scaler
    release_gpu_memory_v2(device)

    return {
        "training_executed": True,
        "run_dir": str(run_dir),
        "run_status": run_status,
        "stop_reason": stop_reason,
        "epochs_completed": epochs_completed_count,
        "global_step": global_step,
        "best_epoch": best_epoch,
        "best_selection_score": best_selection_score,
        "last_checkpoint": str(last_ckpt_path) if last_ckpt_path.is_file() else None,
        "best_checkpoint": str(best_ckpt_path) if best_ckpt_path.is_file() else None,
        "epoch_log_lines": epoch_log_lines,
        "run_metadata": run_metadata,
    }


__all__ = [
    "DATASET_PROVENANCE_DISCLOSURE_V2",
    "SWIN_UNETR_DEFAULT_LABEL",
    "SWIN_UNETR_DEFAULT_OUTPUT_SUBDIR",
    "SWIN_UNETR_DEFAULT_RUN_ID",
    "SWIN_UNETR_DEFAULT_SEED",
    "SWIN_UNETR_EXPECTED_PARAMS_F24",
    "SWIN_UNETR_EXPECTED_PARAMS_F48",
    "SWIN_UNETR_MONAI_PACKAGE_PIN",
    "SWIN_UNETR_MONAI_VERSION",
    "SWIN_UNETR_PRESETS_V2",
    "SWIN_UNETR_V2_VERSION",
    "SwinUNETRArchConfigV2",
    "SwinUNETRFold0ConfigV2",
    "build_swin_unetr_pipeline_comparison_spec_v2",
    "build_swin_unetr_v2",
    "check_monai_version_pin_v2",
    "evaluate_swin_unetr_best_and_last_v2",
    "evaluate_swin_unetr_native_val_v2",
    "run_swin_unetr_fold0_baseline_v2",
    "run_swin_unetr_t4_preflight_v2",
    "stage_swin_unetr_resumed_run_dir_v2",
    "validate_swin_unetr_resume_compatibility_v2",
    "verify_swin_unetr_output_isolation_v2",
]
