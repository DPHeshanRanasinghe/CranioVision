"""
CranioVision Milestone 3A — Isolated Fold 0 Attention U-Net Development Pilot
Training, Cohort Verification, Preflight Timing/Storage Estimation, Inner-Val
Selection, and Epoch-Boundary Resume (v2).

Strictly isolated from all legacy four-class training/model/inference code.
Development pilot ONLY — NOT a final benchmark.

Key invariants:
  1. Uses the approved patient-grouped manifest unchanged:
       - Fold 0 train : 23 patients / 118 scans
       - Fold 0 val   :  8 patients /  41 scans (inner holdout for checkpoint selection)
       - Fold 0 test  :  8 patients /  41 scans (LOCKED — zero predictions/tuning)
  2. Supports direct Kaggle dataset ingestion (credentials from platform secrets
     ONLY, never embedded) OR an existing private dataset folder, verifying
     cloud files against the audited 200-scan cohort checksums before training.
  3. Trains fresh ``baseline_full`` Attention U-Net (4 inputs, 5 outputs,
     23,628,677 params, 128^3 patches, batch_size=1, AMP) with the reviewed v2
     preprocessing, patient-balanced sampling, conservative augmentation, and
     five-class softmax Dice+CE loss.
  4. Configurable short pilot (default ``max_epochs=10``) gated behind
     ``run_training=False`` (explicit opt-in) with a pre-training timing,
     storage, and runtime estimator.
  5. Evaluates complete preprocessed volumes restored to native NIfTI geometry
     on the inner holdout ONLY; selects ``best.pt`` strictly via patient-averaged
     ``primary_macro_4.dice_all`` while reporting per-region metrics and
     empty-reference strata.
  6. Saves ``last.pt``, ``best.pt``, and run metadata atomically to private
     persistent storage outside Git, supporting verified **epoch-boundary**
     resume (model, optimizer, scheduler, scaler, RNG state, sampler epoch, and
     next epoch's sampling plan). Interrupted partial-epoch work restarts from
     the last completed epoch checkpoint.
"""
from __future__ import annotations

import copy
import hashlib
import importlib.util
import json
import os
import random
import shutil
import subprocess
import sys
import threading
import time
import uuid
from collections import defaultdict
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import nibabel as nib
import numpy as np
import torch
import torch.nn as nn
from nibabel.orientations import aff2axcodes

from ..analysis.dataset_audit import compute_file_sha256
from ..data.labels_v2 import NUM_CLASSES_V2, validate_raw_labels
from ..data.loaders_v2 import (
    DEFAULT_AUGMENTATION_CONFIG_V2,
    DEFAULT_PATCH_SAMPLING_CONFIG_V2,
    DEFAULT_SAMPLER_CONFIG_V2,
    AugmentationConfigV2,
    PatchSamplingConfigV2,
    PatientBalancedSamplerConfigV2,
    PatientBalancedScanSamplerV2,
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
from ..inference.sliding_window_v2 import (
    SlidingWindowConfigV2,
    sliding_window_infer_v2,
)
from .capacity_check_v2 import (
    USER_REPORTED_KAGGLE_SOURCE_URL,
    release_gpu_memory_v2,
)
from .checkpoints_v2 import load_checkpoint_v2, save_checkpoint_v2
from .losses_v2 import DiceCELossConfigV2, SoftmaxDiceCELossV2
from .metrics_v2 import (
    AUXILIARY_REGIONS_V2,
    PRIMARY_REGIONS_V2,
    aggregate_cohort_metrics_v2,
    evaluate_case_v2,
)
from .runtime_checks_v2 import get_git_provenance_v2
from .smoke_test_v2 import (
    ATTENTION_UNET_PRESETS_V2,
    AttentionUNetV2Config,
    build_attention_unet_v2,
    canonicalize_model_architecture_v2,
    count_model_parameters_v2,
    inspect_model_normalization_v2,
)

PILOT_TRAIN_V2_VERSION = "cranovision_fold0_pilot_v2.0.0"
KAGGLE_DATASET_SLUG = "nguyenthanhkhanh/brats2024-small-dataset"
DEFAULT_COHORT_CHECKSUMS_PATH = (
    Path(__file__).resolve().parents[3]
    / "data"
    / "splits"
    / "brats_gli_2024_cohort_checksums_v1.json"
)
EXPECTED_COHORT_CHECKSUMS_SHA256 = (
    "c2e7719e5147cbb3b0fe833673bc409ca98cf1497691a68be48a314d0f4b819a"
)
SELECTION_METRIC_NAME = "primary_macro_4.dice_all.patient_averaged.mean"
RESUME_GRANULARITY_POLICY = "epoch_boundary_only"
PARTIAL_EPOCH_RESTART_NOTE = (
    "Checkpoints are written atomically at epoch boundaries only. Interrupted "
    "partial-epoch work is discarded and restarts cleanly from the start of the "
    "epoch following the last completed checkpoint (last.pt)."
)
HARMLESS_RESUME_RUNTIME_KEYS: Tuple[str, ...] = (
    "num_workers",
    "pin_memory",
    "cache_mode",
    "val_n_bootstrap",
    "run_training",
)


# ══════════════════════════════════════════════════════════════════════════════
# EXPLICIT HYPERPARAMETER CONFIGURATION (REQ 3, 4)
# ══════════════════════════════════════════════════════════════════════════════

EARLY_STOPPING_IMPROVEMENT_RULE_V2 = "val_score > reference_score + min_delta"


def canonicalize_early_stopping_config_v2(raw: Optional[Mapping[str, Any]]) -> Dict[str, Any]:
    """
    Canonicalize an early-stopping config dict so legacy M3A/M3C checkpoints
    (lacking the ``early_stopping`` key) map unambiguously to ``enabled=False``,
    while enabled runs enforce strict patience/min_delta/metric parity on resume.
    """
    if not raw or not bool(raw.get("enabled", False)):
        return {
            "enabled": False,
            "metric": SELECTION_METRIC_NAME,
            "patience": None,
            "min_delta": 0.0,
            "improvement_rule": EARLY_STOPPING_IMPROVEMENT_RULE_V2,
            "best_checkpoint_decoupled": True,
            "setting_status": "disabled",
        }
    patience = raw.get("patience")
    if patience is None or int(patience) < 1:
        raise ValueError(f"early_stopping.patience must be >= 1 when enabled, got {patience!r}.")
    min_delta = float(raw.get("min_delta", 0.0))
    if min_delta < 0.0:
        raise ValueError(f"early_stopping.min_delta must be >= 0.0, got {min_delta!r}.")
    metric = str(raw.get("metric", SELECTION_METRIC_NAME))
    return {
        "enabled": True,
        "metric": metric,
        "patience": int(patience),
        "min_delta": min_delta,
        "improvement_rule": EARLY_STOPPING_IMPROVEMENT_RULE_V2,
        "best_checkpoint_decoupled": True,
        "setting_status": "pragmatic_development_setting_not_validated_optimal",
    }


@dataclass
class EarlyStoppingTrackerV2:
    """
    Stateful validation-check early stopper on patient-averaged Macro-4 Dice.

    Precise improvement & reset rule (strictly decoupled from highest-score ``best.pt`` saving):
      1. First validation check establishes ``reference_score = val_score``,
         ``reference_epoch = epoch``, ``no_improve_checks = 0``.
      2. Each subsequent validation check tests ``val_score > reference_score + min_delta``:
         - If True: updates ``reference_score = val_score``, ``reference_epoch = epoch``,
           and resets ``no_improve_checks = 0``.
         - If False: keeps ``reference_score`` unchanged and increments
           ``no_improve_checks += 1`` (even if ``val_score > best_selection_score``
           updated ``best.pt`` by ``<= min_delta``).
      3. Triggers early stop when ``no_improve_checks >= patience``.

    Note: ``patience=10, min_delta=0.002`` are pragmatic development settings,
    NOT validated optimal values.
    """

    enabled: bool = False
    patience: Optional[int] = None
    min_delta: float = 0.0
    metric_name: str = SELECTION_METRIC_NAME
    reference_score: Optional[float] = None
    reference_epoch: int = -1
    no_improve_checks: int = 0
    checks_completed: int = 0
    stopped: bool = False
    stop_epoch: Optional[int] = None
    stop_reason: Optional[str] = None

    def __post_init__(self) -> None:
        if self.enabled:
            if self.patience is None or int(self.patience) < 1:
                raise ValueError(f"EarlyStoppingTrackerV2 patience must be >= 1 when enabled, got {self.patience!r}.")
            if float(self.min_delta) < 0.0:
                raise ValueError(f"EarlyStoppingTrackerV2 min_delta must be >= 0.0, got {self.min_delta!r}.")
            self.patience = int(self.patience)
            self.min_delta = float(self.min_delta)
        else:
            self.patience = None
            self.min_delta = 0.0

    def update(self, val_score: float, epoch: int) -> Dict[str, Any]:
        """Record one validation check and return material-improvement / stop status."""
        if not self.enabled:
            return {
                "enabled": False,
                "material_improvement": False,
                "triggered_stop": False,
                "no_improve_checks": 0,
                "reference_score": None,
                "reference_epoch": -1,
            }
        if self.stopped:
            return {
                "enabled": True,
                "material_improvement": False,
                "triggered_stop": True,
                "no_improve_checks": int(self.no_improve_checks),
                "reference_score": self.reference_score,
                "reference_epoch": int(self.reference_epoch),
            }

        score = float(val_score)
        ep = int(epoch)
        self.checks_completed += 1
        material_improvement = False

        if self.reference_score is None:
            self.reference_score = score
            self.reference_epoch = ep
            self.no_improve_checks = 0
            material_improvement = True
        elif score > float(self.reference_score) + float(self.min_delta):
            self.reference_score = score
            self.reference_epoch = ep
            self.no_improve_checks = 0
            material_improvement = True
        else:
            self.no_improve_checks += 1

        triggered_stop = False
        assert self.patience is not None
        if self.no_improve_checks >= self.patience:
            self.stopped = True
            self.stop_epoch = ep
            self.stop_reason = (
                f"early_stopping_patience_reached: no improvement > min_delta={self.min_delta} "
                f"for {self.no_improve_checks}/{self.patience} consecutive validation checks "
                f"after ref_epoch={self.reference_epoch} (ref_score={self.reference_score:.6f})"
            )
            triggered_stop = True

        return {
            "enabled": True,
            "material_improvement": material_improvement,
            "triggered_stop": triggered_stop,
            "no_improve_checks": int(self.no_improve_checks),
            "checks_completed": int(self.checks_completed),
            "reference_score": float(self.reference_score),
            "reference_epoch": int(self.reference_epoch),
        }

    def state_dict(self) -> Dict[str, Any]:
        return {
            "enabled": bool(self.enabled),
            "patience": None if self.patience is None else int(self.patience),
            "min_delta": float(self.min_delta),
            "metric_name": str(self.metric_name),
            "improvement_rule": EARLY_STOPPING_IMPROVEMENT_RULE_V2,
            "reference_score": None if self.reference_score is None else float(self.reference_score),
            "reference_epoch": int(self.reference_epoch),
            "no_improve_checks": int(self.no_improve_checks),
            "checks_completed": int(self.checks_completed),
            "stopped": bool(self.stopped),
            "stop_epoch": None if self.stop_epoch is None else int(self.stop_epoch),
            "stop_reason": self.stop_reason,
        }

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        if bool(state.get("enabled", False)) != bool(self.enabled):
            raise ValueError(
                f"EarlyStoppingTrackerV2 enabled mismatch: checkpoint={state.get('enabled')!r} != live={self.enabled!r}."
            )
        if self.enabled:
            if int(state["patience"]) != int(self.patience) or float(state["min_delta"]) != float(self.min_delta):
                raise ValueError(
                    f"EarlyStoppingTrackerV2 settings mismatch: checkpoint=(patience={state.get('patience')}, "
                    f"min_delta={state.get('min_delta')}) != live=(patience={self.patience}, min_delta={self.min_delta})."
                )
        ref_s = state.get("reference_score")
        self.reference_score = None if ref_s is None else float(ref_s)
        self.reference_epoch = int(state.get("reference_epoch", -1))
        self.no_improve_checks = int(state.get("no_improve_checks", 0))
        self.checks_completed = int(state.get("checks_completed", 0))
        self.stopped = bool(state.get("stopped", False))
        se = state.get("stop_epoch")
        self.stop_epoch = None if se is None else int(se)
        self.stop_reason = None if state.get("stop_reason") is None else str(state["stop_reason"])


@dataclass(frozen=True)
class Fold0PilotConfigV2:
    """Complete, explicitly documented hyperparameter contract for Milestone 3A."""

    # Scope & safety gates
    run_id: str = "m3a_fold0_pilot"
    pilot_label: str = "Milestone 3A Fold 0 Development Pilot (NOT Final Benchmark)"
    is_development_pilot: bool = True
    fold: int = 0
    outer_test_locked: bool = True
    run_training: bool = False  # Explicit opt-in gate!

    # Model architecture (fresh baseline_full weights, explicit 4-in / 5-out)
    model_preset: str = "baseline_full"
    patch_size: Tuple[int, int, int] = (128, 128, 128)
    batch_size: int = 1
    grad_accum_steps: int = 1

    # Short pilot schedule
    max_epochs: int = 10
    samples_per_epoch: Optional[int] = None  # Defaults to len(train_cases) = 118 under PatientBalancedScanSamplerV2
    val_every_n_epochs: int = 1

    # Optimization & precision
    optimizer_name: str = "AdamW"
    lr: float = 1e-4
    weight_decay: float = 1e-4
    grad_clip_norm: float = 1.0
    scheduler_name: str = "CosineAnnealingLR"
    eta_min: float = 1e-6
    use_amp: bool = True
    seed: int = 20260401

    # DataLoader & deterministic preprocessing cache
    num_workers: int = 2
    pin_memory: bool = True
    cache_mode: str = "disk"

    # Early stopping on existing patient-averaged validation macro-4 Dice (opt-in; pragmatic dev settings)
    early_stopping_enabled: bool = False
    early_stopping_patience: Optional[int] = None
    early_stopping_min_delta: float = 0.0

    # Full-volume inner-validation sliding window & selection metric
    sw_roi_size: Tuple[int, int, int] = (128, 128, 128)
    sw_overlap: float = 0.5
    sw_blend_mode: str = "gaussian"
    sw_batch_size: int = 1
    selection_metric: str = SELECTION_METRIC_NAME
    val_n_bootstrap: int = 500

    # Reviewed v2 preprocessing, sampling, augmentation, and loss configs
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
            raise ValueError(f"Milestone 3A pilot is scoped strictly to Fold 0, got fold={self.fold}.")
        if not self.outer_test_locked:
            raise ValueError("outer_test_locked MUST remain True in Milestone 3A.")
        if self.model_preset not in ATTENTION_UNET_PRESETS_V2:
            raise ValueError(f"Unknown model_preset={self.model_preset!r}.")
        if int(self.batch_size) < 1 or int(self.grad_accum_steps) < 1:
            raise ValueError("batch_size and grad_accum_steps must be >= 1.")
        if int(self.max_epochs) < 1:
            raise ValueError(f"max_epochs must be >= 1, got {self.max_epochs}.")
        if float(self.lr) <= 0.0:
            raise ValueError(f"lr must be > 0, got {self.lr}.")
        if self.selection_metric != SELECTION_METRIC_NAME:
            raise ValueError(
                f"Milestone 3A requires selection_metric={SELECTION_METRIC_NAME!r}, got {self.selection_metric!r}."
            )
        if tuple(self.sampling_config.patch_size) != tuple(self.patch_size):
            raise ValueError(
                f"sampling_config.patch_size={self.sampling_config.patch_size} must match patch_size={self.patch_size}."
            )
        # Validate early-stopping settings via canonicalizer
        canonicalize_early_stopping_config_v2(
            {
                "enabled": self.early_stopping_enabled,
                "metric": self.selection_metric,
                "patience": self.early_stopping_patience,
                "min_delta": self.early_stopping_min_delta,
            }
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
        arch_dict = ATTENTION_UNET_PRESETS_V2[self.model_preset].to_dict()
        return {
            "pilot_version": PILOT_TRAIN_V2_VERSION,
            "run_id": self.run_id,
            "pilot_label": self.pilot_label,
            "is_development_pilot": self.is_development_pilot,
            "fold": int(self.fold),
            "outer_test_locked": bool(self.outer_test_locked),
            "run_training": bool(self.run_training),
            "model_preset": self.model_preset,
            "model_architecture": arch_dict,
            "normalization": arch_dict["normalization"],
            "normalization_options": {
                "affine": bool(arch_dict["norm_affine"]),
                "track_running_stats": bool(arch_dict["norm_track_running_stats"]),
            },
            "patch_size": list(self.patch_size),
            "batch_size": int(self.batch_size),
            "grad_accum_steps": int(self.grad_accum_steps),
            "effective_batch_size": int(self.batch_size) * int(self.grad_accum_steps),
            "max_epochs": int(self.max_epochs),
            "samples_per_epoch": self.samples_per_epoch,
            "val_every_n_epochs": int(self.val_every_n_epochs),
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
        }


# ══════════════════════════════════════════════════════════════════════════════
# ATOMIC JSON HELPER & SAMPLING PLAN FINGERPRINT
# ══════════════════════════════════════════════════════════════════════════════

def _write_json_atomic(path: Path, payload: Mapping[str, Any]) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    token = f"{os.getpid()}.{threading.get_ident()}.{uuid.uuid4().hex[:8]}"
    tmp = path.parent / f".{path.name}.{token}.tmp"
    try:
        tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)
    return path


def hash_sampling_plan_v2(plan: Sequence[Tuple[int, int]]) -> str:
    """Return deterministic SHA-256 fingerprint of an epoch's ``[(ds_idx, sample_seed), ...]`` plan."""
    canonical = [[int(i), int(s)] for i, s in plan]
    raw = json.dumps(canonical, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


# ══════════════════════════════════════════════════════════════════════════════
# KAGGLE DATASET INGESTION & 200-SCAN AUDITED COHORT VERIFICATION (REQ 2)
# ══════════════════════════════════════════════════════════════════════════════

def _find_brats_cases_root(root_dir: Path, sample_case_id: str = "BraTS-GLI-02524-105") -> Path:
    """Locate the directory directly containing BraTS-GLI case subdirectories."""
    root_dir = Path(root_dir)
    if (root_dir / sample_case_id).is_dir():
        return root_dir
    for match in root_dir.rglob(sample_case_id):
        if match.is_dir():
            return match.parent
    raise FileNotFoundError(
        f"Could not find BraTS case directory '{sample_case_id}' inside {root_dir}."
    )


def _configure_kaggle_credentials_from_platform_secrets() -> str:
    """
    Configure Kaggle credentials strictly from platform secrets or environment
    without ever printing, logging, or hardcoding secret values.
    """
    if os.environ.get("KAGGLE_USERNAME") and os.environ.get("KAGGLE_KEY"):
        return "environment_variables"

    # Try Google Colab Secrets (userdata) if running on Colab
    try:
        from google.colab import userdata  # type: ignore[import-not-found]

        u = userdata.get("KAGGLE_USERNAME")
        k = userdata.get("KAGGLE_KEY")
        if u and k:
            os.environ["KAGGLE_USERNAME"] = str(u).strip()
            os.environ["KAGGLE_KEY"] = str(k).strip()
            return "colab_userdata_secrets"
    except Exception:
        pass

    kaggle_json = Path.home() / ".kaggle" / "kaggle.json"
    if kaggle_json.is_file():
        return "kaggle_json_file"

    raise RuntimeError(
        "Kaggle credentials not found in platform secrets. Configure KAGGLE_USERNAME and "
        "KAGGLE_KEY via Colab Secrets, Kaggle Secrets/env vars, or ~/.kaggle/kaggle.json "
        "(never hardcode credentials in notebooks or Git)."
    )


def _redact_secrets(text: str) -> str:
    """Strip any active Kaggle secret values from diagnostic text so credentials are never disclosed."""
    out = str(text)
    for var in ("KAGGLE_KEY", "KAGGLE_USERNAME"):
        val = os.environ.get(var)
        if val and len(val) >= 4:
            out = out.replace(val, f"<REDACTED_{var}>")
    return out


def ensure_kaggle_download_dependency_v2(
    *,
    prefer_kagglehub: bool = True,
    auto_install: bool = False,
) -> Dict[str, Any]:
    """
    Check (and optionally install) the required Kaggle download dependency
    BEFORE attempting any dataset download, raising actionable errors with zero
    credential disclosure.
    """
    has_kagglehub = importlib.util.find_spec("kagglehub") is not None
    has_kaggle_pkg = importlib.util.find_spec("kaggle") is not None
    has_kaggle_cli = shutil.which("kaggle") is not None

    installed_now: List[str] = []
    if not ((prefer_kagglehub and has_kagglehub) or has_kaggle_pkg or has_kaggle_cli):
        if auto_install:
            pkgs = ["kagglehub", "kaggle"] if prefer_kagglehub else ["kaggle"]
            try:
                subprocess.run(
                    [sys.executable, "-m", "pip", "install", "-q", *pkgs],
                    check=True,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.PIPE,
                    text=True,
                )
            except Exception as exc:
                raise RuntimeError(
                    f"Automatic installation of Kaggle download dependencies ({pkgs}) failed: "
                    f"{_redact_secrets(str(exc))}. Install manually with: pip install kagglehub kaggle"
                ) from exc
            installed_now = pkgs
            has_kagglehub = importlib.util.find_spec("kagglehub") is not None
            has_kaggle_pkg = importlib.util.find_spec("kaggle") is not None
            has_kaggle_cli = shutil.which("kaggle") is not None

    if not ((prefer_kagglehub and has_kagglehub) or has_kaggle_pkg or has_kaggle_cli):
        raise RuntimeError(
            "Missing required Kaggle download dependency ('kagglehub' and 'kaggle' are not installed). "
            "Install them before downloading with: pip install kagglehub kaggle "
            "(or pass auto_install_deps=True in the notebook). "
            "No credentials were accessed or disclosed."
        )

    return {
        "kagglehub_available": has_kagglehub,
        "kaggle_pkg_available": has_kaggle_pkg,
        "kaggle_cli_available": has_kaggle_cli,
        "installed_now": installed_now,
    }


def download_kaggle_dataset_v2(
    *,
    dataset_slug: str = KAGGLE_DATASET_SLUG,
    target_dir: Path,
    prefer_kagglehub: bool = True,
    auto_install_deps: bool = False,
) -> Dict[str, Any]:
    """
    Check/install required Kaggle dependencies, read credentials strictly from
    platform secrets (never disclosed), download the dataset, capture Kaggle
    version metadata without fabricating it, and return the resolved directory.
    """
    dep_status = ensure_kaggle_download_dependency_v2(
        prefer_kagglehub=prefer_kagglehub,
        auto_install=auto_install_deps,
    )
    creds_source = _configure_kaggle_credentials_from_platform_secrets()
    target_dir = Path(target_dir)
    target_dir.mkdir(parents=True, exist_ok=True)

    version_meta: Dict[str, Any] = {
        "dataset_slug": dataset_slug,
        "dataset_url": USER_REPORTED_KAGGLE_SOURCE_URL,
        "version_number": None,
        "last_updated": None,
        "metadata_source": None,
    }

    # Attempt to query exact Kaggle dataset metadata/version via kaggle CLI if available
    if dep_status["kaggle_cli_available"]:
        try:
            meta_dir = target_dir / "_kaggle_metadata"
            meta_dir.mkdir(parents=True, exist_ok=True)
            subprocess.run(
                ["kaggle", "datasets", "metadata", dataset_slug, "-p", str(meta_dir)],
                check=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=30,
            )
            meta_file = meta_dir / "dataset-metadata.json"
            if meta_file.is_file():
                m = json.loads(meta_file.read_text(encoding="utf-8"))
                version_meta["metadata_source"] = "kaggle_cli_metadata"
                version_meta["dataset_title"] = m.get("title")
                version_meta["dataset_id"] = m.get("id")
                version_meta["licenses"] = m.get("licenses")
                version_meta["version_number"] = m.get("currentVersionNumber")
                version_meta["last_updated"] = m.get("lastUpdated")
        except Exception:
            pass

    download_method = ""
    downloaded_root: Optional[Path] = None

    try:
        if prefer_kagglehub and dep_status["kagglehub_available"]:
            import kagglehub  # type: ignore[import-not-found]

            dl_path = Path(kagglehub.dataset_download(dataset_slug))
            downloaded_root = dl_path
            download_method = "kagglehub"
            parts = dl_path.parts
            if "versions" in parts:
                v_idx = parts.index("versions")
                if v_idx + 1 < len(parts):
                    version_meta["kagglehub_version_dir"] = parts[v_idx + 1]
                    if version_meta["version_number"] is None:
                        version_meta["version_number"] = parts[v_idx + 1]
                        version_meta["metadata_source"] = version_meta["metadata_source"] or "kagglehub_path"

        if downloaded_root is None:
            subprocess.run(
                ["kaggle", "datasets", "download", "-d", dataset_slug, "-p", str(target_dir), "--unzip"],
                check=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
                text=True,
            )
            downloaded_root = target_dir
            download_method = "kaggle_cli_download"
    except Exception as exc:
        raise RuntimeError(
            f"Kaggle dataset download failed for {dataset_slug!r}: {_redact_secrets(str(exc))}"
        ) from exc

    resolved_data_dir = _find_brats_cases_root(downloaded_root)
    return {
        "dataset_slug": dataset_slug,
        "dependency_status": dep_status,
        "credentials_source": creds_source,
        "download_method": download_method,
        "downloaded_root": str(downloaded_root),
        "resolved_data_dir": str(resolved_data_dir),
        "kaggle_version_metadata": version_meta,
    }


def compute_nifti_content_sha256_v2(path: Path, *, is_label: bool = False) -> Dict[str, Any]:
    """
    Compute compression-independent SHA-256 over canonical NIfTI geometry
    (shape, axcodes, rounded float64 little-endian affine) and C-contiguous
    voxel bytes (``<f4`` with ``-0.0`` normalized for MRI; ``uint8`` for ``seg``).

    Identical across ``.nii`` and ``.nii.gz``; sensitive to any single-voxel
    edit in any MRI channel or any spatial rearrangement of ``seg`` voxels even
    when per-class label counts remain unchanged.
    """
    nii = nib.load(str(path))
    shape = [int(s) for s in nii.shape]
    zooms = [round(float(z), 4) for z in nii.header.get_zooms()[:3]]
    aff = np.round(np.asarray(nii.affine, dtype=np.float64), 6)
    aff[aff == 0.0] = 0.0
    ax = "".join(aff2axcodes(nii.affine))

    h = hashlib.sha256()
    h.update(
        json.dumps({"shape": shape, "axcodes": ax, "is_label": bool(is_label)}, separators=(",", ":")).encode("utf-8")
    )
    h.update(np.ascontiguousarray(aff, dtype="<f8").tobytes(order="C"))

    if is_label:
        arr = np.ascontiguousarray(np.rint(nii.get_fdata(dtype=np.float32)).astype(LABEL_DTYPE_V2))
        validate_raw_labels(arr, context=str(path.name))
        h.update(arr.tobytes(order="C"))
        counts = {str(c): int(np.count_nonzero(arr == c)) for c in range(NUM_CLASSES_V2)}
    else:
        arr = np.ascontiguousarray(nii.get_fdata(dtype=np.float32), dtype="<f4")
        if not np.all(np.isfinite(arr)):
            raise ValueError(f"Non-finite MRI voxels detected in {path.name}.")
        arr[arr == 0.0] = 0.0
        h.update(arr.tobytes(order="C"))
        counts = None

    return {
        "content_sha256": h.hexdigest(),
        "shape": shape,
        "spacing_mm": zooms,
        "axcodes": ax,
        "label_voxel_counts": counts,
    }


def load_verified_cohort_checksums_v2(
    checksums_path: Path = DEFAULT_COHORT_CHECKSUMS_PATH,
    *,
    expected_manifest_sha256: Optional[str] = None,
) -> Dict[str, Any]:
    """Load and cryptographically validate ``brats_gli_2024_cohort_checksums_v1.json`` (v2 5-file schema)."""
    p = Path(checksums_path)
    if not p.is_file():
        raise FileNotFoundError(f"Audited cohort checksums file not found: {p}")
    data = json.loads(p.read_text(encoding="utf-8"))
    if data.get("schema_version") != "cranovision_cohort_checksums_v2.0.0":
        raise ValueError(
            f"Unsupported cohort checksums schema {data.get('schema_version')!r}; "
            "expected 'cranovision_cohort_checksums_v2.0.0'."
        )
    cases = data.get("cases")
    if not isinstance(cases, dict) or len(cases) != 200:
        raise ValueError(f"Expected 200 audited cases in {p}, got {0 if not isinstance(cases, dict) else len(cases)}.")
    canonical = json.dumps(cases, sort_keys=True, separators=(",", ":")).encode("utf-8")
    actual_sha = hashlib.sha256(canonical).hexdigest()
    recorded_sha = data.get("cohort_checksums_sha256")
    if actual_sha != recorded_sha:
        raise ValueError(
            f"Cohort checksum table integrity mismatch: computed={actual_sha}, recorded={recorded_sha}."
        )
    if expected_manifest_sha256 is not None and data.get("manifest_structure_sha256") != expected_manifest_sha256:
        raise ValueError(
            f"Cohort checksum manifest_structure_sha256={data.get('manifest_structure_sha256')!r} "
            f"!= expected {expected_manifest_sha256!r}."
        )
    return data


def verify_cohort_against_audited_v2(
    data_dir: Path,
    *,
    manifest_path: Path = DEFAULT_MANIFEST_PATH,
    checksums_path: Path = DEFAULT_COHORT_CHECKSUMS_PATH,
    fold: int = 0,
    verify_checksums: bool = True,
    force_content_hash: bool = False,
    case_ids_subset: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    """
    Verify ALL FIVE files (``t1n, t1c, t2w, t2f, seg``) for every audited scan
    against the approved manifest AND compression-independent content + geometry
    fingerprints (supporting both ``.nii`` and ``.nii.gz``).

    - On uncompressed ``.nii`` (when ``force_content_hash=False``), a matching
      ``uncompressed_file_sha256`` cryptographically verifies the exact 352-byte
      NIfTI header and all voxel bytes.
    - On ``.nii.gz``, or whenever ``force_content_hash=True``, or whenever the
      uncompressed file hash differs (e.g. rewritten wrapper), computes the
      compression-independent ``content_sha256`` + geometry check across ALL 5
      files so any single-voxel edit in any MRI channel or any spatially
      rearranged ``seg`` mask (even with identical label counts) is rejected.
    """
    data_dir = Path(data_dir)
    if not data_dir.is_dir():
        raise FileNotFoundError(f"Dataset directory not found: {data_dir}")

    manifest = load_verified_manifest_v2(manifest_path)
    fold_obj = manifest["folds"][int(fold)]
    if int(fold) == 0:
        if (
            len(fold_obj["train_patients"]) != 23
            or len(fold_obj["train_cases"]) != 118
            or len(fold_obj["val_patients"]) != 8
            or len(fold_obj["val_cases"]) != 41
            or len(fold_obj["test_patients"]) != 8
            or len(fold_obj["test_cases"]) != 41
        ):
            raise ValueError("Approved Fold 0 manifest counts deviated from expected 23/118, 8/41, 8/41.")

    checksum_table = load_verified_cohort_checksums_v2(
        checksums_path, expected_manifest_sha256=manifest["manifest_structure_sha256"]
    )
    audited_cases = checksum_table["cases"]

    all_five = (*MODALITY_ORDER_V2, "seg")
    target_cases = list(case_ids_subset) if case_ids_subset is not None else sorted(audited_cases.keys())
    missing_cases: List[str] = []
    missing_files: List[str] = []
    mismatches: List[str] = []
    n_files_raw_sha256 = 0
    n_files_content_sha256 = 0

    for cid in target_cases:
        if cid not in audited_cases:
            raise ValueError(f"Case {cid!r} is not in the audited 200-scan cohort.")
        expected = audited_cases[cid]
        cdir = data_dir / cid
        if not cdir.is_dir():
            missing_cases.append(cid)
            continue
        try:
            paths = resolve_case_paths_v2(cdir, cid, require_label=True)
        except Exception as exc:
            missing_files.append(f"{cid}: {exc}")
            continue

        if not verify_checksums:
            continue

        exp_files = expected["files"]
        for sfx in all_five:
            p = Path(paths[sfx])  # type: ignore[arg-type]
            exp_entry = exp_files[sfx]

            # Fast path for unmodified uncompressed .nii (exact header + voxel bytes)
            if not force_content_hash and not p.name.endswith(".gz"):
                raw_sha = compute_file_sha256(p)
                if raw_sha == exp_entry["uncompressed_file_sha256"]:
                    n_files_raw_sha256 += 1
                    continue

            # Compression-independent content + geometry check (.nii.gz, rewritten .nii, or forced)
            try:
                cinfo = compute_nifti_content_sha256_v2(p, is_label=(sfx == "seg"))
            except Exception as exc:
                mismatches.append(f"{cid}:{sfx} unreadable/invalid: {exc}")
                continue

            if (
                cinfo["shape"] != expected["shape"]
                or cinfo["axcodes"] != expected["axcodes"]
                or cinfo["spacing_mm"] != [round(float(z), 4) for z in expected["spacing_mm"]]
            ):
                mismatches.append(
                    f"{cid}:{sfx} geometry mismatch: got {cinfo['shape']}/{cinfo['axcodes']}/{cinfo['spacing_mm']} "
                    f"!= expected {expected['shape']}/{expected['axcodes']}/{expected['spacing_mm']}"
                )
            elif cinfo["content_sha256"] != exp_entry["content_sha256"]:
                mismatches.append(
                    f"{cid}:{sfx} content_sha256 mismatch: {cinfo['content_sha256']} != {exp_entry['content_sha256']}"
                )
            else:
                n_files_content_sha256 += 1

    if missing_cases or missing_files or mismatches:
        raise ValueError(
            "Cohort verification against audited 5-file BraTS-GLI 2024 cohort FAILED: "
            f"missing_cases={len(missing_cases)} ({missing_cases[:5]}), "
            f"missing_files={len(missing_files)} ({missing_files[:5]}), "
            f"mismatches={len(mismatches)} ({mismatches[:5]})."
        )

    return {
        "all_verified": True,
        "data_dir": str(data_dir.resolve()),
        "manifest_id": manifest["manifest_id"],
        "manifest_structure_sha256": manifest["manifest_structure_sha256"],
        "cohort_checksums_sha256": checksum_table["cohort_checksums_sha256"],
        "modalities_verified": list(all_five),
        "fold": int(fold),
        "fold_counts": {
            "train_patients": len(fold_obj["train_patients"]),
            "train_cases": len(fold_obj["train_cases"]),
            "val_patients": len(fold_obj["val_patients"]),
            "val_cases": len(fold_obj["val_cases"]),
            "test_patients_locked": len(fold_obj["test_patients"]),
            "test_cases_locked": len(fold_obj["test_cases"]),
        },
        "outer_test_predictions_locked": True,
        "n_cases_checked": len(target_cases),
        "n_files_checked": len(target_cases) * len(all_five),
        "verify_checksums": bool(verify_checksums),
        "n_files_exact_raw_sha256": n_files_raw_sha256,
        "n_files_content_sha256_verified": n_files_content_sha256,
    }


# ══════════════════════════════════════════════════════════════════════════════
# RESUME COMPATIBILITY VALIDATOR & MEASURED OVERLAY SELECTOR (FINDINGS 2 & 4)
# ══════════════════════════════════════════════════════════════════════════════

def validate_resume_compatibility_v2(
    ckpt_config: Mapping[str, Any],
    live_config: Mapping[str, Any],
) -> Dict[str, Any]:
    """
    Strictly validate checkpoint-vs-live experiment compatibility BEFORE
    restoring model, optimizer, scheduler, scaler, or sampler state.

    Rejects ANY mismatch in training-defining settings:
      model architecture/preset, fold, patch_size, batch_size, grad_accum_steps,
      max_epochs, samples_per_epoch, val_every_n_epochs, optimizer, scheduler
      (including cosine T_max & eta_min), use_amp, seed, sliding_window,
      selection_metric, preprocess_config, sampling_config, augmentation_config,
      loss_config, and sampler_policy.

    Explicitly permits and logs harmless runtime-only changes:
      dataloader.{num_workers, pin_memory, cache_mode}, val_n_bootstrap, run_training.
    """
    strict_top_keys = (
        "fold",
        "outer_test_locked",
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
    for key in strict_top_keys:
        if key not in ckpt_config or key not in live_config:
            incompatibilities.append(f"missing required config key {key!r}")
            continue
        if key == "model_architecture":
            c_arch = canonicalize_model_architecture_v2(ckpt_config[key])
            l_arch = canonicalize_model_architecture_v2(live_config[key])
            if c_arch != l_arch:
                incompatibilities.append(
                    f"model_architecture (incl. normalization): checkpoint={c_arch!r} != live={l_arch!r}"
                )
        elif ckpt_config[key] != live_config[key]:
            incompatibilities.append(
                f"{key}: checkpoint={ckpt_config[key]!r} != live={live_config[key]!r}"
            )

    # Validate canonical early-stopping config (legacy checkpoints without the key map to enabled=False)
    c_es = canonicalize_early_stopping_config_v2(ckpt_config.get("early_stopping"))
    l_es = canonicalize_early_stopping_config_v2(live_config.get("early_stopping"))
    if c_es != l_es:
        incompatibilities.append(
            f"early_stopping: checkpoint={c_es!r} != live={l_es!r}"
        )

    # Also validate explicit run_id if recorded in both configs (prevents cross-experiment resume)
    if "run_id" in ckpt_config and "run_id" in live_config and ckpt_config["run_id"] != live_config["run_id"]:
        incompatibilities.append(
            f"run_id: checkpoint={ckpt_config['run_id']!r} != live={live_config['run_id']!r}"
        )

    ckpt_dl = ckpt_config.get("dataloader", {})
    live_dl = live_config.get("dataloader", {})
    if ckpt_dl.get("sampler_policy") != live_dl.get("sampler_policy"):
        incompatibilities.append(
            f"dataloader.sampler_policy: checkpoint={ckpt_dl.get('sampler_policy')!r} "
            f"!= live={live_dl.get('sampler_policy')!r}"
        )

    if incompatibilities:
        detail = "\n".join(f"  - {item}" for item in incompatibilities)
        raise ValueError(
            "Incompatible training configuration detected on checkpoint resume!\n"
            f"Mismatches:\n{detail}\n"
            "Changing model, preprocessing, loss, augmentation, sampling, optimizer, or schedule/max_epochs "
            "requires a separate run_dir for a new experiment (never silently resume with an incompatible schedule)."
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


def select_median_and_worst_cases_v2(
    case_scores: Sequence[Mapping[str, Any]],
) -> Dict[str, Dict[str, Any]]:
    """
    Deterministically select the measured WORST and MEDIAN inner-validation
    examinations using per-case ``primary_macro_4_dice_all`` scores.
    """
    if len(case_scores) == 0:
        raise ValueError("case_scores cannot be empty.")
    ordered = sorted(
        case_scores,
        key=lambda r: (float(r["primary_macro_4_dice_all"]), str(r["case_id"])),
    )
    worst = dict(ordered[0])
    median = dict(ordered[len(ordered) // 2])
    return {"worst": worst, "median": median}


# ══════════════════════════════════════════════════════════════════════════════
# FULL-VOLUME INNER-VALIDATION EVALUATOR (REQ 5 — STRICTLY VAL ONLY)
# ══════════════════════════════════════════════════════════════════════════════

def evaluate_inner_validation_v2(
    *,
    model: nn.Module,
    val_loader: Any,
    sw_config: SlidingWindowConfigV2,
    device: torch.device,
    partition: str = "val",
    n_bootstrap: int = 500,
    seed: int = 20260401,
    save_overlay_case_ids: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    """
    Evaluate complete preprocessed volumes strictly on the inner validation
    holdout (``partition='val'``), restoring every 5-class prediction to native
    NIfTI geometry before scoring with ``metrics_v2``.

    Refuses ``partition='test'`` unconditionally so outer-test predictions stay locked.
    """
    if partition != "val":
        raise ValueError(
            f"Outer-test evaluation is LOCKED during Milestone 3A pilot (got partition={partition!r}; only 'val' allowed)."
        )

    t0 = time.perf_counter()
    if device.type == "cuda" and torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats(device)

    model.eval()
    case_results: List[Dict[str, Any]] = []
    saved_overlays: Dict[str, Dict[str, Any]] = {}
    want_overlays = set(save_overlay_case_ids or [])

    with torch.no_grad():
        for batch in val_loader:
            if batch["partition"][0] != "val":
                raise ValueError(
                    f"Validation batch has forbidden partition={batch['partition'][0]!r}; expected 'val'."
                )
            cid = str(batch["case_id"][0])
            pid = str(batch["patient_id"][0])
            record = batch["record"][0]
            pp_img = batch["image"]  # (1, 4, D, H, W)
            pp_lbl = batch["label"]  # (1, 1, D, H, W)

            infer_res = sliding_window_infer_v2(model, pp_img, config=sw_config, device=device)
            pred_native_nii = restore_label_to_native_nifti(infer_res["pred_labels_pp"], record)
            ref_native_nii = restore_label_to_native_nifti(
                pp_lbl[0].numpy().astype(LABEL_DTYPE_V2), record
            )
            pred_native = np.asarray(pred_native_nii.dataobj).astype(LABEL_DTYPE_V2, copy=False)
            ref_native = np.asarray(ref_native_nii.dataobj).astype(LABEL_DTYPE_V2, copy=False)
            spacing = tuple(float(z) for z in pred_native_nii.header.get_zooms()[:3])

            cr = evaluate_case_v2(
                pred_native,
                ref_native,
                case_id=cid,
                patient_id=pid,
                spacing_mm=spacing,
            )
            case_results.append(cr)

            if cid in want_overlays:
                saved_overlays[cid] = {
                    "case_id": cid,
                    "patient_id": pid,
                    "pred_native": pred_native.copy(),
                    "ref_native": ref_native.copy(),
                    "primary_macro_4_dice_all": cr["primary_macro_4"]["dice_all"],
                }

    if device.type == "cuda" and torch.cuda.is_available():
        torch.cuda.synchronize(device)
        val_peak_alloc_mb = round(torch.cuda.max_memory_allocated(device) / (1024**2), 2)
        val_peak_res_mb = round(torch.cuda.max_memory_reserved(device) / (1024**2), 2)
    else:
        val_peak_alloc_mb = None
        val_peak_res_mb = None

    agg = aggregate_cohort_metrics_v2(case_results, n_bootstrap=n_bootstrap, seed=seed)
    selection_score = float(agg["primary_macro_4"]["dice_all"]["patient_averaged"]["mean"])

    # Per-patient summary table (primary macro + per-region Dice averaged over visits)
    by_pt: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for cr in case_results:
        by_pt[str(cr["patient_id"])].append(cr)

    patient_rows: List[Dict[str, Any]] = []
    for pid in sorted(by_pt.keys()):
        items = by_pt[pid]
        row: Dict[str, Any] = {
            "patient_id": pid,
            "n_visits": len(items),
            "primary_macro_4_dice_all": round(
                float(np.mean([it["primary_macro_4"]["dice_all"] for it in items])), 4
            ),
        }
        for rname in PRIMARY_REGIONS_V2:
            row[f"{rname}_dice_all"] = round(
                float(np.mean([it["primary_regions"][rname]["dice"] for it in items])), 4
            )
        for rname in AUXILIARY_REGIONS_V2:
            row[f"{rname}_dice_all"] = round(
                float(np.mean([it["auxiliary_regions"][rname]["dice"] for it in items])), 4
            )
        patient_rows.append(row)

    # Compact per-region & empty-reference strata summary
    per_region_summary: Dict[str, Any] = {}
    for group_key, rnames in (("primary_regions", PRIMARY_REGIONS_V2), ("auxiliary_regions", AUXILIARY_REGIONS_V2)):
        for rname in rnames:
            ra = agg[group_key][rname]
            per_region_summary[rname] = {
                "group": "primary" if group_key == "primary_regions" else "auxiliary",
                "patient_avg_dice_all": ra["dice_all"]["patient_averaged"]["mean"],
                "scan_level_dice_all": ra["dice_all"]["scan_level"]["mean"],
                "patient_avg_dice_present_ref": ra["dice_present_ref"]["patient_averaged"]["mean"],
                "patient_avg_hd95_defined_mm": ra["hd95_defined_mm"]["patient_averaged"]["mean"],
                "patient_avg_hd95_penalized_mm": ra["hd95_penalized_mm"]["patient_averaged"]["mean"],
                "empty_reference_strata": ra["state_counts"],
            }

    return {
        "partition": "val",
        "selection_metric_name": SELECTION_METRIC_NAME,
        "selection_score": selection_score,
        "n_patients": agg["n_patients"],
        "n_scans": agg["n_scans"],
        "primary_macro_4": agg["primary_macro_4"],
        "per_region_summary": per_region_summary,
        "patient_rows": patient_rows,
        "case_results": case_results,
        "saved_overlays": saved_overlays,
        "val_seconds": round(time.perf_counter() - t0, 3),
        "peak_allocated_mb": val_peak_alloc_mb,
        "peak_reserved_mb": val_peak_res_mb,
    }


# ══════════════════════════════════════════════════════════════════════════════
# PRE-TRAINING TIMING, STORAGE & RUNTIME ESTIMATOR (REQ 4)
# ══════════════════════════════════════════════════════════════════════════════

def run_pilot_preflight_benchmark_v2(
    *,
    config: Fold0PilotConfigV2,
    data_dir: Path,
    cache_dir: Path,
    device: torch.device,
    manifest_path: Path = DEFAULT_MANIFEST_PATH,
    n_train_steps: int = 2,
    n_val_scans: int = 2,
) -> Dict[str, Any]:
    """
    Measure cold preprocessing, cached loader/step timing, full-volume inner-val
    timing, peak allocated/reserved GPU memory, and disk cache size on a tiny
    Fold 0 train/val subset BEFORE the user enables ``RUN_TRAINING=True``, then
    project storage and runtime for the full configured pilot.
    """
    t_total = time.perf_counter()
    manifest = load_verified_manifest_v2(manifest_path)
    fold0 = manifest["folds"][int(config.fold)]
    n_train_total = len(fold0["train_cases"])  # 118
    n_val_total = len(fold0["val_cases"])      # 41
    steps_per_epoch = int(config.samples_per_epoch or n_train_total) // int(config.batch_size)

    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)

    train_loader, train_ds, train_sampler = build_train_loader_v2(
        fold=config.fold,
        manifest_path=manifest_path,
        data_dir=data_dir,
        batch_size=config.batch_size,
        num_workers=0,  # deterministic local measurement
        pin_memory=False,
        preprocess_config=config.preprocess_config,
        sampling_config=config.sampling_config,
        aug_config=config.aug_config,
        sampler_config=PatientBalancedSamplerConfigV2(
            samples_per_epoch=max(int(n_train_steps) * int(config.batch_size), 2),
            base_seed=config.seed,
        ),
        cache_mode=config.cache_mode,
        cache_dir=cache_dir,
        seed=config.seed,
    )
    train_sampler.set_epoch(0)

    # Measure cold cache + warm cached loader timing on n_train_steps batches
    t_cold0 = time.perf_counter()
    cold_batches = []
    for i, batch in enumerate(train_loader):
        cold_batches.append(batch)
        if i + 1 >= int(n_train_steps):
            break
    cold_loader_sec = (time.perf_counter() - t_cold0) / max(len(cold_batches), 1)

    t_warm0 = time.perf_counter()
    warm_batches = []
    for i, batch in enumerate(train_loader):
        warm_batches.append(batch)
        if i + 1 >= int(n_train_steps):
            break
    warm_loader_sec = (time.perf_counter() - t_warm0) / max(len(warm_batches), 1)

    # Measure single-cache-entry disk size
    cache_files = list(cache_dir.glob("*.v2.npz"))
    avg_cache_entry_mb = (
        float(np.mean([f.stat().st_size for f in cache_files])) / (1024**2)
        if cache_files
        else 22.0
    )

    # Measure baseline_full synchronized training step timing & VRAM
    use_amp_eff = bool(config.use_amp and device.type == "cuda")
    model_cfg = ATTENTION_UNET_PRESETS_V2[config.model_preset]
    release_gpu_memory_v2(device)
    if device.type == "cuda" and torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats(device)

    model = build_attention_unet_v2(model_cfg, seed=config.seed).to(device)
    param_stats = count_model_parameters_v2(model)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.lr, weight_decay=config.weight_decay)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp_eff) if use_amp_eff else None
    loss_fn = SoftmaxDiceCELossV2(config.loss_config)

    step_times: List[float] = []
    for batch in warm_batches:
        x = batch["image"].to(device)
        y = batch["label"].to(device)
        if device.type == "cuda" and torch.cuda.is_available():
            torch.cuda.synchronize(device)
        ts = time.perf_counter()
        model.train()
        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", enabled=use_amp_eff):
            logits = model(x)
            loss = loss_fn(logits, y)
        if scaler is not None:
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), config.grad_clip_norm)
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), config.grad_clip_norm)
            optimizer.step()
        if device.type == "cuda" and torch.cuda.is_available():
            torch.cuda.synchronize(device)
        step_times.append(time.perf_counter() - ts)
        del x, y, logits, loss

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
    mean_train_step_sec = float(np.mean(step_times))

    # Measure inner-validation full-volume timing on n_val_scans scans
    del optimizer, scaler
    release_gpu_memory_v2(device)
    if device.type == "cuda" and torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats(device)

    val_loader, _ = build_eval_loader_v2(
        fold=config.fold,
        partition="val",
        manifest_path=manifest_path,
        data_dir=data_dir,
        include_label=True,
        num_workers=0,
        preprocess_config=config.preprocess_config,
        cache_mode=config.cache_mode,
        cache_dir=cache_dir,
        seed=config.seed,
    )
    sw_cfg = SlidingWindowConfigV2(
        roi_size=config.sw_roi_size,
        overlap=config.sw_overlap,
        blend_mode=config.sw_blend_mode,
        sw_batch_size=config.sw_batch_size,
        use_amp=use_amp_eff,
    )
    val_times: List[float] = []
    model.eval()
    with torch.no_grad():
        for i, vbatch in enumerate(val_loader):
            if i >= int(n_val_scans):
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
                case_id=vbatch["case_id"][0],
                patient_id=vbatch["patient_id"][0],
            )
            if device.type == "cuda" and torch.cuda.is_available():
                torch.cuda.synchronize(device)
            val_times.append(time.perf_counter() - tv)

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
    mean_val_scan_sec = float(np.mean(val_times))

    del model, warm_batches, cold_batches
    post_mem = release_gpu_memory_v2(device)

    # Storage & runtime projections for full Fold 0 pilot (118 train + 41 inner-val scans)
    n_cached_scans = n_train_total + n_val_total  # 159
    est_cache_gb = round((n_cached_scans * avg_cache_entry_mb) / 1024.0, 2)
    # 1 checkpoint = model fp32 (4B) + AdamW m & v fp32 (8B) ≈ 12B/param
    est_single_ckpt_mb = round((param_stats["total"] * 12.0) / (1024**2), 1)
    est_persistent_ckpts_gb = round((2.0 * est_single_ckpt_mb + 50.0) / 1024.0, 2)

    est_one_time_cold_cache_min = round((n_cached_scans * max(cold_loader_sec - warm_loader_sec, 0.25)) / 60.0, 2)
    est_train_epoch_min = round((steps_per_epoch * (warm_loader_sec + mean_train_step_sec)) / 60.0, 2)
    est_val_epoch_min = round((n_val_total * mean_val_scan_sec) / 60.0, 2)
    n_val_runs = max(1, config.max_epochs // max(config.val_every_n_epochs, 1))
    est_total_pilot_min = round(
        est_one_time_cold_cache_min + config.max_epochs * est_train_epoch_min + n_val_runs * est_val_epoch_min,
        2,
    )

    return {
        "measured": {
            "n_train_steps_probed": len(step_times),
            "n_val_scans_probed": len(val_times),
            "cold_loader_sec_per_step": round(cold_loader_sec, 3),
            "warm_loader_sec_per_step": round(warm_loader_sec, 3),
            "train_step_sec": round(mean_train_step_sec, 3),
            "val_sec_per_scan": round(mean_val_scan_sec, 3),
            "avg_cache_entry_mb": round(avg_cache_entry_mb, 2),
            "train_peak_allocated_mb": train_peak_alloc_mb,
            "train_peak_reserved_mb": train_peak_res_mb,
            "val_peak_allocated_mb": val_peak_alloc_mb,
            "val_peak_reserved_mb": val_peak_res_mb,
            "post_cleanup_allocated_mb": post_mem["allocated_mb"],
            "post_cleanup_reserved_mb": post_mem["reserved_mb"],
        },
        "estimates_for_configured_pilot": {
            "max_epochs": int(config.max_epochs),
            "steps_per_epoch": steps_per_epoch,
            "n_train_scans": n_train_total,
            "n_inner_val_scans": n_val_total,
            "est_local_cache_gb": est_cache_gb,
            "est_single_checkpoint_mb": est_single_ckpt_mb,
            "est_persistent_storage_gb": est_persistent_ckpts_gb,
            "est_one_time_cold_cache_min": est_one_time_cold_cache_min,
            "est_train_epoch_min": est_train_epoch_min,
            "est_inner_val_epoch_min": est_val_epoch_min,
            "est_total_pilot_min": est_total_pilot_min,
            "est_total_pilot_hours": round(est_total_pilot_min / 60.0, 2),
            "caveat": (
                "Estimates extrapolate from a tiny probe and exclude Colab/Drive I/O "
                "variability or interactive pauses. Verify against session limits before enabling RUN_TRAINING."
            ),
        },
        "preflight_wall_seconds": round(time.perf_counter() - t_total, 2),
    }


# ══════════════════════════════════════════════════════════════════════════════
# EPOCH-BOUNDARY TRAINING RUNNER & RESUME VERIFICATION (REQ 5, 6)
# ══════════════════════════════════════════════════════════════════════════════

def _train_one_epoch_v2(
    *,
    model: nn.Module,
    train_loader: Any,
    optimizer: torch.optim.Optimizer,
    loss_fn: SoftmaxDiceCELossV2,
    scaler: Optional[Any],
    device: torch.device,
    use_amp_eff: bool,
    grad_accum_steps: int,
    grad_clip_norm: float,
    global_step: int,
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    model.train()
    optimizer.zero_grad(set_to_none=True)

    losses: List[float] = []
    dice_losses: List[float] = []
    ce_losses: List[float] = []
    n_batches = 0
    patient_counts: Dict[str, int] = defaultdict(int)

    for b_idx, batch in enumerate(train_loader):
        if batch["partition"][0] != "train":
            raise ValueError(f"Training batch has forbidden partition={batch['partition'][0]!r}.")
        for pid in batch["patient_id"]:
            patient_counts[str(pid)] += 1

        x = batch["image"].to(device, non_blocking=False)
        y = batch["label"].to(device, non_blocking=False)

        with torch.amp.autocast("cuda", enabled=use_amp_eff):
            logits = model(x)
            if not torch.isfinite(logits).all():
                raise RuntimeError(f"Non-finite logits at global_step={global_step}, batch={b_idx}.")
            comp = loss_fn(logits, y, return_components=True)
            loss = comp["loss"]
            scaled_loss = loss / float(grad_accum_steps)

        if not torch.isfinite(loss):
            raise RuntimeError(f"Non-finite loss at global_step={global_step}, batch={b_idx}.")

        if scaler is not None:
            scaler.scale(scaled_loss).backward()
        else:
            scaled_loss.backward()

        is_step_boundary = ((b_idx + 1) % int(grad_accum_steps) == 0) or ((b_idx + 1) == len(train_loader))
        if is_step_boundary:
            if scaler is not None:
                scaler.unscale_(optimizer)
                if grad_clip_norm > 0.0:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip_norm)
                scaler.step(optimizer)
                scaler.update()
            else:
                if grad_clip_norm > 0.0:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip_norm)
                optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            global_step += 1

        losses.append(float(loss.detach().item()))
        dice_losses.append(float(comp["dice_loss"].detach().item()))
        ce_losses.append(float(comp["ce_loss"].detach().item()))
        n_batches += 1

    if device.type == "cuda" and torch.cuda.is_available():
        torch.cuda.synchronize(device)

    return {
        "mean_loss": float(np.mean(losses)) if losses else float("nan"),
        "mean_dice_loss": float(np.mean(dice_losses)) if dice_losses else float("nan"),
        "mean_ce_loss": float(np.mean(ce_losses)) if ce_losses else float("nan"),
        "n_batches": n_batches,
        "global_step": global_step,
        "n_unique_patients_seen": len(patient_counts),
        "train_seconds": round(time.perf_counter() - t0, 3),
    }


def _atomic_copy_file_v2(src: Path, dst: Path) -> None:
    """Copy a file into ``dst`` atomically without mutating ``src`` (safe on read-only sources)."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    token = f"{os.getpid()}.{threading.get_ident()}.{uuid.uuid4().hex[:8]}"
    tmp = dst.parent / f".{dst.name}.{token}.tmp"
    try:
        shutil.copyfile(str(src), str(tmp))
        os.replace(tmp, dst)
    finally:
        tmp.unlink(missing_ok=True)


def stage_resumed_run_directory_v2(
    *,
    source_run_dir: Path,
    dest_run_dir: Path,
    live_config: Mapping[str, Any],
    expected_manifest_sha256: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Validated recovery workflow for resuming a prior run (e.g., an attached
    read-only Kaggle Output Dataset) into a fresh writable ``dest_run_dir``.

    Before copying any file, validates:
      1. ``source_run_dir`` and ``dest_run_dir`` are distinct, non-nested paths.
      2. All required source artifacts exist: ``checkpoints/last.pt``,
         ``checkpoints/best.pt``, ``best_val_summary.json``,
         ``epoch_history.json``, and ``run_metadata.json``.
      3. Run identity (``run_id``), manifest SHA-256, model architecture &
         normalization, training config, fixed cosine schedule (``max_epochs`` /
         ``T_max``), and early-stopping config & persisted stopper state all
         match ``live_config`` and are internally consistent across ``last.pt``,
         ``best.pt``, ``best_val_summary.json``, ``epoch_history.json``, and
         ``run_metadata.json``.
      4. ``dest_run_dir`` has NO conflicting checkpoints or core experiment
         artifacts (never overwrites another experiment or newer session).

    Then copies ``best.pt``, ``last.pt``, ``best_val_summary.json``,
    ``epoch_history.json``, ``run_metadata.json``, and any optional prior
    summaries/reports atomically into ``dest_run_dir``, verifies exact byte size
    and SHA-256 for every copied file AND confirms ``source_run_dir`` remains
    byte-for-byte unchanged.
    """
    src = Path(source_run_dir).resolve()
    dst = Path(dest_run_dir).resolve()
    if not src.is_dir():
        raise FileNotFoundError(f"Prior source_run_dir does not exist: {src}")
    if src == dst or src in dst.parents or dst in src.parents:
        raise ValueError(
            f"source_run_dir ({src}) and dest_run_dir ({dst}) must be strictly separate non-nested directories. "
            "For in-place resume in the same folder, leave resume_from_run_dir=None with auto_resume_last=True."
        )

    required_core_rel = (
        "checkpoints/last.pt",
        "checkpoints/best.pt",
        "best_val_summary.json",
        "epoch_history.json",
        "run_metadata.json",
    )
    optional_core_rel = (
        "latest_val_summary.json",
        "last_completed_val_summary.json",
        "final_val_summary.json",
    )
    optional_report_rel = (
        "m3f_ce_weighting_parity_check.json",
        "m3e_ce_weighting_parity_check.json",
        "m3d_budget_parity_check.json",
        "experiment_parity_check.json",
        "preflight_benchmark.json",
    )

    missing_req = [rel for rel in required_core_rel if not (src / rel).is_file()]
    if missing_req:
        raise FileNotFoundError(
            f"Incomplete prior run directory {src}: missing required files {missing_req}. "
            "Provide the complete prior run folder containing both checkpoints/best.pt and checkpoints/last.pt."
        )

    # 1. Deep validation BEFORE copying a single byte
    src_meta = json.loads((src / "run_metadata.json").read_text(encoding="utf-8"))
    src_best_sum = json.loads((src / "best_val_summary.json").read_text(encoding="utf-8"))
    src_hist_doc = json.loads((src / "epoch_history.json").read_text(encoding="utf-8"))
    src_hist = src_hist_doc.get("history", [])

    ck_last = torch.load(str(src / "checkpoints" / "last.pt"), map_location="cpu", weights_only=False)
    ck_best = torch.load(str(src / "checkpoints" / "best.pt"), map_location="cpu", weights_only=False)

    # Run identity consistency across metadata, last.pt, best.pt, and live_config
    live_run_id = live_config.get("run_id")
    meta_run_id = src_meta.get("run_id")
    last_run_id = ck_last.get("config", {}).get("run_id")
    best_run_id = ck_best.get("config", {}).get("run_id")
    if not (live_run_id == meta_run_id == last_run_id == best_run_id):
        raise ValueError(
            "Run identity mismatch during resume staging: "
            f"live={live_run_id!r}, metadata={meta_run_id!r}, last.pt={last_run_id!r}, best.pt={best_run_id!r}."
        )

    # Manifest SHA-256 consistency
    meta_msha = src_meta.get("manifest_structure_sha256")
    last_msha = ck_last.get("manifest_structure_sha256")
    best_msha = ck_best.get("manifest_structure_sha256")
    if not (meta_msha and meta_msha == last_msha == best_msha):
        raise ValueError(
            "Manifest SHA-256 mismatch across prior run artifacts: "
            f"metadata={meta_msha!r}, last.pt={last_msha!r}, best.pt={best_msha!r}."
        )
    if expected_manifest_sha256 is not None and meta_msha != expected_manifest_sha256:
        raise ValueError(
            f"Prior run manifest_structure_sha256 ({meta_msha}) != live expected ({expected_manifest_sha256})."
        )

    # Strict training config, model architecture, normalization, fixed schedule & early-stopping config validation
    compat_last = validate_resume_compatibility_v2(ck_last.get("config", {}), live_config)
    validate_resume_compatibility_v2(ck_best.get("config", {}), live_config)
    validate_resume_compatibility_v2(src_meta.get("config", {}), live_config)

    if set(ck_last["model_state_dict"].keys()) != set(ck_best["model_state_dict"].keys()):
        raise ValueError("Prior last.pt and best.pt have mismatched model_state_dict keys.")

    # Internal consistency of best_epoch / best_selection_score / history
    last_extra = ck_last.get("extra", {})
    if int(ck_best["epoch"]) != int(last_extra.get("best_epoch", -999)) or int(ck_best["epoch"]) != int(src_best_sum.get("best_epoch", -998)):
        raise ValueError(
            "Inconsistent best_epoch across prior run artifacts: "
            f"best.pt={ck_best.get('epoch')}, last.pt.extra={last_extra.get('best_epoch')}, "
            f"best_val_summary={src_best_sum.get('best_epoch')}."
        )
    best_score_ckpt = float(last_extra.get("best_selection_score", -1.0))
    best_score_sum = float(src_best_sum.get("selection_score", -2.0))
    if abs(best_score_ckpt - best_score_sum) > 1e-6:
        raise ValueError(
            f"Inconsistent best_selection_score: last.pt.extra={best_score_ckpt} != best_val_summary={best_score_sum}."
        )
    if len(src_hist) != int(src_meta.get("epochs_completed", -1)):
        raise ValueError(
            f"Inconsistent epoch_history length ({len(src_hist)}) != run_metadata.epochs_completed ({src_meta.get('epochs_completed')})."
        )

    # Validate persisted early-stopping state BEFORE copying
    live_es_cfg = canonicalize_early_stopping_config_v2(live_config.get("early_stopping"))
    es_state = last_extra.get("early_stopping_state")
    if live_es_cfg["enabled"]:
        if es_state is None:
            raise ValueError(
                "Live config has early_stopping enabled, but prior last.pt lacks extra['early_stopping_state']; "
                "refusing to stage resume with missing patience state."
            )
        probe_stopper = EarlyStoppingTrackerV2(
            enabled=True,
            patience=live_es_cfg["patience"],
            min_delta=live_es_cfg["min_delta"],
            metric_name=live_es_cfg["metric"],
        )
        probe_stopper.load_state_dict(es_state)
        validated_es_state = probe_stopper.state_dict()
    else:
        validated_es_state = es_state

    del ck_last, ck_best

    # 2. Hash all source files to be copied BEFORE touching destination
    core_to_copy = list(required_core_rel) + [rel for rel in optional_core_rel if (src / rel).is_file()]
    reports_to_copy = [rel for rel in optional_report_rel if (src / rel).is_file()]

    src_pre_hashes: Dict[str, Tuple[int, str]] = {}
    for rel in core_to_copy + reports_to_copy:
        sp = src / rel
        src_pre_hashes[rel] = (int(sp.stat().st_size), compute_file_sha256(sp))

    # 3. Strict destination conflict guard (NEVER overwrite another experiment or newer session)
    dst_ckpt_dir = dst / "checkpoints"
    if dst_ckpt_dir.is_dir():
        unexpected_ckpts = sorted(
            p.name for p in dst_ckpt_dir.iterdir()
            if p.is_file() and p.name not in ("best.pt", "last.pt")
        )
        if unexpected_ckpts:
            raise ValueError(
                f"Conflicting destination checkpoint files detected in {dst_ckpt_dir}: {unexpected_ckpts}. "
                "Refusing to overwrite; choose a fresh dest_run_dir."
            )

    existing_core = [rel for rel in required_core_rel + optional_core_rel if (dst / rel).exists()]
    if existing_core:
        # Permit ONLY an exact idempotent match of the full core set; reject any partial or conflicting artifacts
        missing_in_dst = [rel for rel in core_to_copy if not (dst / rel).is_file()]
        extra_in_dst = [rel for rel in existing_core if rel not in core_to_copy]
        mismatched_in_dst: List[str] = []
        for rel in existing_core:
            dp = dst / rel
            if not dp.is_file():
                mismatched_in_dst.append(rel)
                continue
            if rel in src_pre_hashes:
                d_bytes = int(dp.stat().st_size)
                d_sha = compute_file_sha256(dp)
                if (d_bytes, d_sha) != src_pre_hashes[rel]:
                    mismatched_in_dst.append(rel)
        if missing_in_dst or extra_in_dst or mismatched_in_dst:
            raise ValueError(
                f"Conflicting destination artifacts detected in {dst}: "
                f"mismatched={mismatched_in_dst}, missing_core={missing_in_dst}, extra_core={extra_in_dst}. "
                "Refusing to overwrite an existing experiment or newer session. "
                "Use a fresh dest_run_dir or clear resume_from_run_dir to resume in-place."
            )

    # 4. Copy files atomically into dest_run_dir & verify bytes + SHA-256 on BOTH dst and untouched src
    dst.mkdir(parents=True, exist_ok=True)
    copied_records: List[Dict[str, Any]] = []

    for rel in core_to_copy:
        sp = src / rel
        dp = dst / rel
        exp_bytes, exp_sha = src_pre_hashes[rel]
        if not dp.is_file():
            _atomic_copy_file_v2(sp, dp)
        dst_bytes = int(dp.stat().st_size)
        dst_sha = compute_file_sha256(dp)
        if dst_bytes != exp_bytes or dst_sha != exp_sha:
            raise RuntimeError(
                f"Copied file verification FAILED for {rel}: dst=({dst_bytes}, {dst_sha}) != src=({exp_bytes}, {exp_sha})."
            )
        copied_records.append(
            {"source_rel": rel, "dest_rel": rel, "bytes": dst_bytes, "sha256": dst_sha, "verified": True}
        )

    for rel in reports_to_copy:
        sp = src / rel
        exp_bytes, exp_sha = src_pre_hashes[rel]
        dp = dst / rel
        dest_rel = rel
        if dp.is_file():
            # Preserve fresh-session preflight/parity receipts; archive prior session's copy alongside
            if (int(dp.stat().st_size), compute_file_sha256(dp)) != (exp_bytes, exp_sha):
                dest_rel = f"prior_session_reports/{rel}"
                dp = dst / dest_rel
        if not dp.is_file():
            _atomic_copy_file_v2(sp, dp)
        dst_bytes = int(dp.stat().st_size)
        dst_sha = compute_file_sha256(dp)
        if dst_bytes != exp_bytes or dst_sha != exp_sha:
            raise RuntimeError(
                f"Copied report verification FAILED for {rel} -> {dest_rel}: dst=({dst_bytes}, {dst_sha}) != src=({exp_bytes}, {exp_sha})."
            )
        copied_records.append(
            {"source_rel": rel, "dest_rel": dest_rel, "bytes": dst_bytes, "sha256": dst_sha, "verified": True}
        )

    # Confirm attached source remained 100% byte-for-byte unchanged
    for rel, (exp_bytes, exp_sha) in src_pre_hashes.items():
        sp = src / rel
        if int(sp.stat().st_size) != exp_bytes or compute_file_sha256(sp) != exp_sha:
            raise RuntimeError(f"Source integrity violation detected on {sp} after staging!")

    receipt: Dict[str, Any] = {
        "staged_at_utc": datetime.now(timezone.utc).isoformat(),
        "source_run_dir": str(src),
        "dest_run_dir": str(dst),
        "run_id": live_run_id,
        "manifest_structure_sha256": meta_msha,
        "source_epochs_completed": int(src_meta["epochs_completed"]),
        "source_run_status": src_meta.get("run_status"),
        "source_best_epoch": int(src_best_sum["best_epoch"]),
        "source_best_selection_score": best_score_sum,
        "resume_compatibility": compat_last,
        "validated_early_stopping_state": validated_es_state,
        "staged_last_checkpoint": str(dst / "checkpoints" / "last.pt"),
        "staged_best_checkpoint": str(dst / "checkpoints" / "best.pt"),
        "source_verified_unchanged": True,
        "n_files_verified": len(copied_records),
        "files": copied_records,
    }
    _write_json_atomic(dst / "resume_staging_verification.json", receipt)
    return receipt


def run_fold0_pilot_v2(
    *,
    config: Fold0PilotConfigV2,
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
    # Optional test-only overrides (synthetic unit tests must opt in explicitly)
    model_config_override: Optional[AttentionUNetV2Config] = None,
    train_case_dicts_override: Optional[Sequence[Mapping[str, Any]]] = None,
    val_case_dicts_override: Optional[Sequence[Mapping[str, Any]]] = None,
    allow_synthetic_override: bool = False,
) -> Dict[str, Any]:
    """
    Execute the configurable Fold 0 Attention U-Net development pilot with
    epoch-boundary checkpointing (``last.pt`` & ``best.pt``), strict resume
    compatibility validation, and inner-val selection via patient-averaged
    ``primary_macro_4.dice_all``.

    Honors ``config.run_training=False`` strictly (exits without training).
    Use a separate ``run_dir`` for any new experiment or changed schedule.
    """
    if not config.run_training:
        return {
            "training_executed": False,
            "reason": "Fold0PilotConfigV2.run_training is False (explicit opt-in required).",
            "config": config.to_dict(),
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
            "Use a separate run_dir for a new experiment, or set auto_resume_last=True to resume."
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

    train_loader, train_ds, train_sampler = build_train_loader_v2(
        fold=config.fold,
        manifest_path=manifest_path,
        data_dir=data_dir,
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
        cache_dir=cache_dir,
        seed=config.seed,
        case_dicts_override=train_case_dicts_override,
        allow_synthetic_override=allow_synthetic_override,
    )
    val_loader, val_ds = build_eval_loader_v2(
        fold=config.fold,
        partition="val",
        manifest_path=manifest_path,
        data_dir=data_dir,
        include_label=True,
        num_workers=0,
        pin_memory=False,
        preprocess_config=config.preprocess_config,
        cache_mode=config.cache_mode,
        cache_dir=cache_dir,
        seed=config.seed,
        case_dicts_override=val_case_dicts_override,
        allow_synthetic_override=allow_synthetic_override,
    )

    model_cfg = model_config_override or ATTENTION_UNET_PRESETS_V2[config.model_preset]
    effective_config_dict = config.to_dict()
    effective_arch_dict = model_cfg.to_dict()
    effective_config_dict["model_architecture"] = effective_arch_dict
    effective_config_dict["normalization"] = effective_arch_dict["normalization"]
    effective_config_dict["normalization_options"] = {
        "affine": bool(effective_arch_dict["norm_affine"]),
        "track_running_stats": bool(effective_arch_dict["norm_track_running_stats"]),
    }

    model = build_attention_unet_v2(model_cfg, seed=config.seed).to(device)
    param_stats = count_model_parameters_v2(model)
    norm_inventory = inspect_model_normalization_v2(model)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.lr, weight_decay=config.weight_decay)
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
        raise ValueError(
            "Pass either resume_from_run_dir (complete prior run directory for fresh-folder resume) "
            "or resume_from (in-place checkpoint path), not both."
        )

    if resume_from_run_dir is not None:
        resume_staging_verification = stage_resumed_run_directory_v2(
            source_run_dir=Path(resume_from_run_dir),
            dest_run_dir=run_dir,
            live_config=effective_config_dict,
            expected_manifest_sha256=manifest_sha,
        )
        effective_resume: Optional[Path] = last_ckpt_path
    elif resume_from is not None:
        res_p = Path(resume_from).resolve()
        if res_p != last_ckpt_path.resolve() and not best_ckpt_path.is_file():
            raise ValueError(
                f"resume_from={res_p} points outside run_dir ({run_dir.resolve()}) while "
                f"{best_ckpt_path} does not exist. Resuming a single last.pt into a fresh folder "
                "without bringing forward the prior best.pt and best_val_summary.json risks losing "
                "the best checkpoint if resumed validation never exceeds the prior best. "
                "Pass resume_from_run_dir=<complete prior run directory> instead (or stage via "
                "stage_resumed_run_directory_v2)."
            )
        effective_resume = Path(resume_from)
    else:
        effective_resume = last_ckpt_path if (auto_resume_last and last_ckpt_path.is_file()) else None
    if effective_resume is not None:
        # Validate config compatibility BEFORE restoring any training state
        raw_ckpt_meta = torch.load(str(effective_resume), map_location="cpu", weights_only=False)
        resume_compatibility = validate_resume_compatibility_v2(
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
                "extra['early_stopping_state']; refusing to resume with reset patience state."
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

    best_val_summary: Optional[Dict[str, Any]] = None
    best_val_summary_path = run_dir / "best_val_summary.json"
    if best_val_summary_path.is_file():
        best_val_summary = json.loads(best_val_summary_path.read_text(encoding="utf-8"))

    final_val_summary: Optional[Dict[str, Any]] = None
    final_val_summary_path = run_dir / "final_val_summary.json"
    if final_val_summary_path.is_file():
        final_val_summary = json.loads(final_val_summary_path.read_text(encoding="utf-8"))

    latest_val_summary: Optional[Dict[str, Any]] = None
    latest_val_summary_path = run_dir / "latest_val_summary.json"
    if latest_val_summary_path.is_file():
        latest_val_summary = json.loads(latest_val_summary_path.read_text(encoding="utf-8"))

    last_completed_val_summary_path = run_dir / "last_completed_val_summary.json"

    end_epoch_exclusive = start_epoch if already_completed else int(config.max_epochs)
    if max_epochs_this_session is not None and not already_completed:
        if int(max_epochs_this_session) < 1:
            raise ValueError(f"max_epochs_this_session must be >= 1, got {max_epochs_this_session}.")
        end_epoch_exclusive = min(int(config.max_epochs), start_epoch + int(max_epochs_this_session))

    planned_steps_per_epoch = int(len(train_loader))
    planned_total_updates = int(config.max_epochs) * planned_steps_per_epoch
    epoch_log_lines: List[str] = []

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

        should_val = ((epoch + 1) % int(config.val_every_n_epochs) == 0) or ((epoch + 1) == int(config.max_epochs))
        val_summary: Optional[Dict[str, Any]] = None
        is_new_best = False
        es_step_info: Optional[Dict[str, Any]] = None

        if should_val:
            val_res = evaluate_inner_validation_v2(
                model=model,
                val_loader=val_loader,
                sw_config=sw_cfg,
                device=device,
                partition="val",
                n_bootstrap=config.val_n_bootstrap,
                seed=config.seed + epoch,
            )
            sel_score = float(val_res["selection_score"])
            case_scores = [
                {
                    "case_id": cr["case_id"],
                    "patient_id": cr["patient_id"],
                    "primary_macro_4_dice_all": float(cr["primary_macro_4"]["dice_all"]),
                }
                for cr in val_res["case_results"]
            ]
            val_summary = {
                "selection_metric_name": SELECTION_METRIC_NAME,
                "selection_score": sel_score,
                "n_patients": val_res["n_patients"],
                "n_scans": val_res["n_scans"],
                "primary_macro_4": val_res["primary_macro_4"],
                "per_region_summary": val_res["per_region_summary"],
                "patient_rows": val_res["patient_rows"],
                "case_scores": case_scores,
                "selected_overlay_cases": select_median_and_worst_cases_v2(case_scores),
                "val_seconds": val_res["val_seconds"],
                "peak_allocated_mb": val_res["peak_allocated_mb"],
                "peak_reserved_mb": val_res["peak_reserved_mb"],
            }
            # 1. Highest-score best.pt saving (strictly decoupled from early-stopping min_delta)
            if sel_score > best_selection_score:
                best_selection_score = sel_score
                best_epoch = epoch
                is_new_best = True
                best_val_summary = {"best_epoch": best_epoch, **val_summary}
                _write_json_atomic(best_val_summary_path, best_val_summary)

            # 2. Early-stopping update (uses val_score > reference_score + min_delta)
            if stopper.enabled:
                es_step_info = stopper.update(sel_score, epoch)

            is_final_planned = ((epoch + 1) == int(config.max_epochs))
            if is_final_planned:
                ep_run_status = "completed"
                ep_ckpt_role = "final_epoch"
            elif stopper.stopped:
                ep_run_status = "completed_early_stopped"
                ep_ckpt_role = "last_completed_checkpoint"
            else:
                ep_run_status = "interrupted_partial"
                ep_ckpt_role = "interrupted_partial_last_completed_checkpoint"

            latest_val_summary = {
                "latest_epoch": epoch,
                "planned_max_epochs": int(config.max_epochs),
                "is_final_planned_epoch": is_final_planned,
                "stopped_early": bool(stopper.stopped),
                "run_status": ep_run_status,
                "checkpoint_role": ep_ckpt_role,
                **val_summary,
            }
            _write_json_atomic(latest_val_summary_path, latest_val_summary)
            if stopper.stopped and not is_final_planned:
                _write_json_atomic(last_completed_val_summary_path, latest_val_summary)
            if is_final_planned:
                final_val_summary = {
                    "final_epoch": epoch,
                    "run_status": "completed",
                    "checkpoint_role": "final_epoch",
                    **val_summary,
                }
                _write_json_atomic(final_val_summary_path, final_val_summary)

        ckpt_save_status = "last+best" if is_new_best else "last"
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
            "val_per_region_patient_avg_dice_all": (
                {r: d["patient_avg_dice_all"] for r, d in val_summary["per_region_summary"].items()}
                if val_summary is not None
                else None
            ),
            "val_seconds": val_summary["val_seconds"] if val_summary is not None else None,
            "is_new_best": is_new_best,
            "ckpt_save_status": ckpt_save_status,
            "early_stopping_step": es_step_info,
            "epoch_wall_seconds": ep_elapsed_s,
            "session_elapsed_seconds": cum_elapsed_s,
        }
        history.append(epoch_record)

        # Advance sampler to next_epoch BEFORE saving last.pt so resume starts at epoch+1
        next_epoch = epoch + 1
        train_sampler.set_epoch(next_epoch)
        next_plan_sha = hash_sampling_plan_v2(train_sampler.plan_epoch(next_epoch))

        ckpt_extra = {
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

        _write_json_atomic(run_dir / "epoch_history.json", {"history": history})

        val_str = f"{val_summary['selection_score']:.4f}" if val_summary is not None else "skipped"
        val_t_str = f"{val_summary['val_seconds']:.1f}s" if val_summary is not None else "0.0s"
        es_str = ""
        if stopper.enabled and es_step_info is not None:
            if es_step_info["triggered_stop"]:
                es_str = f" | es=STOP({es_step_info['no_improve_checks']}/{stopper.patience}, ref={es_step_info['reference_score']:.4f}@ep{es_step_info['reference_epoch'] + 1})"
            else:
                es_str = f" | es={es_step_info['no_improve_checks']}/{stopper.patience}(ref={es_step_info['reference_score']:.4f}@ep{es_step_info['reference_epoch'] + 1})"
        log_line = (
            f"[Epoch {epoch + 1:02d}/{int(config.max_epochs):02d} | step {global_step}/{planned_total_updates}] "
            f"loss={tr['mean_loss']:.4f} (dice={tr['mean_dice_loss']:.4f}, ce={tr['mean_ce_loss']:.4f}) | "
            f"val_macro4={val_str} | lr={lr_before:.2e} | "
            f"ep={ep_elapsed_s:.1f}s (tr={tr['train_seconds']:.1f}s, val={val_t_str}) | "
            f"elapsed={cum_elapsed_s / 60.0:.1f}m | ckpt={ckpt_save_status}{es_str}"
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
        latest_ckpt_role = "final_epoch"
    elif stopped_early:
        run_status = "completed_early_stopped"
        stop_reason = str(stopper.stop_reason or "early_stopping_patience_reached")
        latest_ckpt_role = "last_completed_checkpoint"
    else:
        run_status = "interrupted_partial"
        stop_reason = (
            f"session_epoch_cap_reached (max_epochs_this_session={max_epochs_this_session}; "
            f"completed {epochs_completed_count}/{int(config.max_epochs)} epochs)"
            if max_epochs_this_session is not None
            else f"interrupted_partial (completed {epochs_completed_count}/{int(config.max_epochs)} epochs)"
        )
        latest_ckpt_role = "interrupted_partial_last_completed_checkpoint"

    run_metadata: Dict[str, Any] = {
        "pilot_version": PILOT_TRAIN_V2_VERSION,
        "run_id": config.run_id,
        "pilot_label": config.pilot_label,
        "is_development_pilot": True,
        "outer_test_locked": True,
        "run_status": run_status,
        "stop_reason": stop_reason,
        "stopped_early": stopped_early,
        "is_partial_run": is_partial_run,
        "planned_max_epochs": int(config.max_epochs),
        "planned_total_updates": planned_total_updates,
        "completed_at_utc": datetime.now(timezone.utc).isoformat(),
        "code_provenance": get_git_provenance_v2(),
        "manifest_id": manifest_id,
        "manifest_structure_sha256": manifest_sha,
        "resumed_from": resumed_from_path,
        "resumed_from_run_dir": str(Path(resume_from_run_dir).resolve()) if resume_from_run_dir is not None else None,
        "resume_staging_verification": (
            {
                "source_run_dir": resume_staging_verification["source_run_dir"],
                "n_files_verified": resume_staging_verification["n_files_verified"],
                "source_verified_unchanged": resume_staging_verification["source_verified_unchanged"],
                "receipt_path": str(run_dir / "resume_staging_verification.json"),
            }
            if resume_staging_verification is not None
            else None
        ),
        "resume_compatibility": resume_compatibility,
        "already_completed": already_completed,
        "resume_granularity": RESUME_GRANULARITY_POLICY,
        "partial_epoch_policy": PARTIAL_EPOCH_RESTART_NOTE,
        "early_stopping_state": stopper.state_dict(),
        "model_parameters": param_stats,
        "normalization_inventory": norm_inventory,
        "config": effective_config_dict,
        "epochs_completed": epochs_completed_count,
        "global_step": global_step,
        "best_epoch": best_epoch,
        "final_epoch": int(history[-1]["epoch"]) if (history and reached_max) else None,
        "latest_completed_epoch": int(history[-1]["epoch"]) if history else -1,
        "latest_checkpoint_role": latest_ckpt_role,
        "best_selection_metric": SELECTION_METRIC_NAME,
        "best_selection_score": best_selection_score,
        "final_selection_score": (
            float(final_val_summary["selection_score"])
            if (final_val_summary is not None and reached_max)
            else None
        ),
        "latest_selection_score": (
            float(latest_val_summary["selection_score"])
            if latest_val_summary is not None
            else (float(history[-1]["val_selection_score"]) if history and history[-1].get("val_selection_score") is not None else None)
        ),
        "last_checkpoint": str(last_ckpt_path) if last_ckpt_path.is_file() else None,
        "best_checkpoint": str(best_ckpt_path) if best_ckpt_path.is_file() else None,
        "total_wall_seconds": round(time.perf_counter() - t_run, 2),
    }
    _write_json_atomic(run_dir / "run_metadata.json", run_metadata)

    return {
        "training_executed": True,
        "run_metadata": run_metadata,
        "resume_staging_verification": resume_staging_verification,
        "history": history,
        "epoch_log_lines": epoch_log_lines,
        "early_stopping_state": stopper.state_dict(),
        "best_val_summary": best_val_summary,
        "final_val_summary": final_val_summary,
        "latest_val_summary": latest_val_summary,
    }


def verify_epoch_boundary_resume_v2(
    *,
    train_case_dicts: Sequence[Mapping[str, Any]],
    model_config: AttentionUNetV2Config,
    patch_size: Tuple[int, int, int],
    work_dir: Path,
    device: torch.device = torch.device("cpu"),
    seed: int = 2026,
    use_amp: bool = False,
    allow_synthetic_override: bool = True,
    loss_atol: float = 1e-5,
    param_atol: float = 1e-4,
    logits_atol: float = 1e-4,
) -> Dict[str, Any]:
    """
    Prove exact **epoch-boundary** resume continuity across 2 epochs:
      - Uninterrupted reference: trains epoch 0 -> epoch 1 continuously.
      - Resumed path: trains epoch 0 -> saves ``last.pt`` at boundary ->
        instantiates fresh model/optimizer/scheduler/scaler/sampler -> loads
        ``last.pt`` -> confirms exact epoch-1 sampling plan & SHA-256 ->
        trains epoch 1.
      - Verifies identical epoch-1 sampling plan, loss, updated parameters,
        post-epoch-1 eval logits, and RNG probe within documented tolerances.
    """
    work_dir = Path(work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    use_amp_eff = bool(use_amp and device.type == "cuda")

    prev_det = bool(torch.backends.cudnn.deterministic)
    prev_bench = bool(torch.backends.cudnn.benchmark)
    if device.type == "cuda":
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

    def _build_stack():
        seed_everything_v2(seed)
        loader, ds, sampler = build_train_loader_v2(
            fold=0,
            batch_size=1,
            num_workers=0,
            pin_memory=False,
            sampling_config=PatchSamplingConfigV2(patch_size=patch_size),
            aug_config=DEFAULT_AUGMENTATION_CONFIG_V2,
            sampler_config=PatientBalancedSamplerConfigV2(samples_per_epoch=len(train_case_dicts), base_seed=seed),
            cache_mode="memory",
            seed=seed,
            case_dicts_override=train_case_dicts,
            allow_synthetic_override=allow_synthetic_override,
        )
        mdl = build_attention_unet_v2(model_config, seed=seed).to(device)
        opt = torch.optim.AdamW(mdl.parameters(), lr=1e-3, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=4, eta_min=1e-6)
        scl = torch.amp.GradScaler("cuda", enabled=use_amp_eff) if use_amp_eff else None
        return loader, sampler, mdl, opt, sched, scl

    loss_fn = SoftmaxDiceCELossV2(DiceCELossConfigV2())
    probe_x = torch.zeros((1, len(MODALITY_ORDER_V2), *patch_size), dtype=torch.float32, device=device)

    try:
        # 1. Uninterrupted 2-epoch reference
        ref_loader, ref_sampler, ref_mdl, ref_opt, ref_sched, ref_scl = _build_stack()
        ref_sampler.set_epoch(0)
        ep0_ref = _train_one_epoch_v2(
            model=ref_mdl, train_loader=ref_loader, optimizer=ref_opt, loss_fn=loss_fn,
            scaler=ref_scl, device=device, use_amp_eff=use_amp_eff, grad_accum_steps=1,
            grad_clip_norm=1.0, global_step=0,
        )
        ref_sched.step()
        ref_sampler.set_epoch(1)
        ref_plan_ep1 = ref_sampler.plan_epoch(1)
        ref_plan_ep1_sha = hash_sampling_plan_v2(ref_plan_ep1)

        ckpt_path = work_dir / "epoch0_boundary_last.pt"
        save_checkpoint_v2(
            ckpt_path,
            model=ref_mdl,
            optimizer=ref_opt,
            scheduler=ref_sched,
            scaler=ref_scl,
            sampler=ref_sampler,
            step=ep0_ref["global_step"],
            epoch=0,
            seed=seed,
            manifest_id="resume_verification",
            manifest_structure_sha256="a" * 64,
            config={"patch_size": list(patch_size)},
            extra={"next_epoch": 1, "next_epoch_sampling_plan_sha256": ref_plan_ep1_sha},
        )

        # Continue uninterrupted reference through epoch 1
        ep1_ref = _train_one_epoch_v2(
            model=ref_mdl, train_loader=ref_loader, optimizer=ref_opt, loss_fn=loss_fn,
            scaler=ref_scl, device=device, use_amp_eff=use_amp_eff, grad_accum_steps=1,
            grad_clip_norm=1.0, global_step=ep0_ref["global_step"],
        )
        ref_sched.step()
        ref_mdl.eval()
        with torch.no_grad():
            ref_logits = ref_mdl(probe_x).detach().float().cpu()
        ref_params = {k: v.detach().float().cpu().clone() for k, v in ref_mdl.named_parameters()}
        ref_rng = (float(random.random()), float(np.random.random()), float(torch.rand(1).item()))

        # 2. Fresh stack resumed strictly at epoch 1 boundary
        res_loader, res_sampler, res_mdl, res_opt, res_sched, res_scl = _build_stack()
        res_sampler.set_epoch(99)  # mutate before load to prove restoration
        ckpt = load_checkpoint_v2(
            ckpt_path,
            model=res_mdl,
            optimizer=res_opt,
            scheduler=res_sched,
            scaler=res_scl,
            sampler=res_sampler,
            restore_rng=True,
            map_location=device,
            expected_manifest_sha256="a" * 64,
        )
        res_plan_ep1 = res_sampler.plan_epoch(res_sampler._epoch)
        res_plan_ep1_sha = hash_sampling_plan_v2(res_plan_ep1)
        plan_exact_match = (res_plan_ep1 == ref_plan_ep1) and (res_plan_ep1_sha == ckpt["extra"]["next_epoch_sampling_plan_sha256"])

        ep1_res = _train_one_epoch_v2(
            model=res_mdl, train_loader=res_loader, optimizer=res_opt, loss_fn=loss_fn,
            scaler=res_scl, device=device, use_amp_eff=use_amp_eff, grad_accum_steps=1,
            grad_clip_norm=1.0, global_step=int(ckpt["step"]),
        )
        res_sched.step()
        res_mdl.eval()
        with torch.no_grad():
            res_logits = res_mdl(probe_x).detach().float().cpu()
        res_params = {k: v.detach().float().cpu().clone() for k, v in res_mdl.named_parameters()}
        res_rng = (float(random.random()), float(np.random.random()), float(torch.rand(1).item()))
    finally:
        if device.type == "cuda":
            torch.backends.cudnn.deterministic = prev_det
            torch.backends.cudnn.benchmark = prev_bench

    loss_diff = abs(ep1_ref["mean_loss"] - ep1_res["mean_loss"])
    max_param_diff = max(
        float((ref_params[k] - res_params[k]).abs().max().item()) for k in ref_params
    )
    max_logits_diff = float((ref_logits - res_logits).abs().max().item())
    rng_exact = (ref_rng == res_rng)
    passed = bool(
        plan_exact_match
        and int(res_sampler._epoch) == 1
        and loss_diff <= loss_atol
        and max_param_diff <= param_atol
        and max_logits_diff <= logits_atol
        and rng_exact
    )
    return {
        "all_passed": passed,
        "resume_granularity": RESUME_GRANULARITY_POLICY,
        "partial_epoch_policy": PARTIAL_EPOCH_RESTART_NOTE,
        "next_epoch_sampling_plan_exact_match": plan_exact_match,
        "next_epoch_sampling_plan_sha256": res_plan_ep1_sha,
        "epoch1_loss_abs_diff": loss_diff,
        "max_abs_diff_params_after_epoch1": max_param_diff,
        "max_abs_diff_eval_logits_after_epoch1": max_logits_diff,
        "rng_state_exact_match": rng_exact,
        "ref_epoch1_loss": ep1_ref["mean_loss"],
        "resumed_epoch1_loss": ep1_res["mean_loss"],
    }


# ══════════════════════════════════════════════════════════════════════════════
# VISUALIZATION HELPERS FOR NOTEBOOK (REQ 7)
# ══════════════════════════════════════════════════════════════════════════════

def plot_pilot_training_curves_v2(
    history: Sequence[Mapping[str, Any]],
    output_path: Path,
    *,
    title: Optional[str] = None,
    train_loss_label: str = "Train Dice+CE loss",
) -> str:
    """Render training loss & inner-validation Dice curves for a Fold 0 development run."""
    if not history:
        raise ValueError("Cannot plot pilot training curves: history is empty.")
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    epochs = [int(h["epoch"]) + 1 for h in history]
    tr_loss = [float(h["train_loss"]) for h in history]
    val_pts = [(int(h["epoch"]) + 1, h) for h in history if h.get("val_selection_score") is not None]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 4.8), dpi=160)
    fig.subplots_adjust(left=0.07, right=0.97, top=0.80, bottom=0.14, wspace=0.25)

    ax1.plot(epochs, tr_loss, "-o", color="#2563EB", lw=2.0, ms=4.5, label=train_loss_label)
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Mean Loss")
    ax1.set_title("Fold 0 Train Loss (Patient-Balanced)", fontweight="bold")
    ax1.grid(alpha=0.35, ls="--")
    ax1.legend(fontsize=8.5)

    if val_pts:
        v_ep = [p[0] for p in val_pts]
        v_macro = [float(p[1]["val_selection_score"]) for p in val_pts]
        ax2.plot(v_ep, v_macro, "-s", color="#0F172A", lw=2.4, ms=5.5, label="Primary Macro-4 (selection)")
        colors = {"ET": "#EF4444", "TC": "#F97316", "WT": "#10B981", "RC": "#A855F7"}
        for rname, col in colors.items():
            vals = [p[1]["val_per_region_patient_avg_dice_all"].get(rname) for p in val_pts]
            if all(v is not None for v in vals):
                ax2.plot(v_ep, vals, "--", color=col, lw=1.4, label=rname)
        best_i = int(np.argmax(v_macro))
        ax2.scatter([v_ep[best_i]], [v_macro[best_i]], s=140, marker="*", color="#EAB308", edgecolor="#0F172A", zorder=5, label=f"Best (ep {v_ep[best_i]}: {v_macro[best_i]:.3f})")
    ax2.set_ylim(-0.02, 1.05)
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Patient-Averaged Dice (All Scans)")
    ax2.set_title("Inner Validation Holdout (8 Patients / 41 Scans)", fontweight="bold")
    ax2.grid(alpha=0.35, ls="--")
    ax2.legend(fontsize=7.8, ncol=2)

    default_title = "Milestone 3A — Fold 0 Attention U-Net Development Pilot (NOT Final Benchmark; Outer-Test Locked)"
    fig.suptitle(title if title is not None else default_title, fontsize=11.5, fontweight="bold", y=0.96)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=160)
    plt.close(fig)
    return str(output_path)


def plot_pilot_patient_summary_v2(
    patient_rows: Sequence[Mapping[str, Any]],
    output_path: Path,
    *,
    title: Optional[str] = None,
) -> str:
    """Render horizontal per-patient inner-validation primary_macro_4 Dice summary."""
    if not patient_rows:
        raise ValueError("Cannot plot patient summary: patient_rows is empty.")
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = sorted(patient_rows, key=lambda r: float(r["primary_macro_4_dice_all"]))
    labels = [f"{r['patient_id']} (n={r['n_visits']})" for r in rows]
    vals = [float(r["primary_macro_4_dice_all"]) for r in rows]
    mean_v = float(np.mean(vals))

    fig, ax = plt.subplots(figsize=(9.5, max(3.6, 0.52 * len(rows) + 1.4)), dpi=160)
    fig.subplots_adjust(left=0.28, right=0.94, top=0.82, bottom=0.15)
    bars = ax.barh(labels, vals, color="#2563EB", edgecolor="#1E3A8A", height=0.62)
    ax.axvline(mean_v, color="#DC2626", ls="--", lw=1.4, label=f"Patient-avg mean = {mean_v:.3f}")
    for b, v in zip(bars, vals):
        ax.text(min(v + 0.015, 0.96), b.get_y() + b.get_height() / 2.0, f"{v:.3f}", va="center", fontsize=8.5, fontweight="bold")
    ax.set_xlim(0.0, 1.05)
    ax.set_xlabel("Patient-Averaged Primary Macro-4 Dice (ET, TC, WT, RC)")
    default_title = "Milestone 3A Inner-Validation Per-Patient Summary (Development Pilot)"
    ax.set_title(title if title is not None else default_title, fontweight="bold")
    ax.grid(axis="x", alpha=0.35, ls="--")
    ax.legend(fontsize=8.5, loc="lower right")

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=160)
    plt.close(fig)
    return str(output_path)
