"""
CranioVision Milestone 2C.3 — Isolated Full-Size Attention U-Net (``baseline_full``)
Capacity Check Module (v2).

Strictly scoped to hardware capacity, GPU memory, synchronized timing, and
numerical/geometric integrity verification on the two pinned Fold 0 training
examinations. Does NOT launch baseline or cross-validation training and does
NOT require a 30-step micro-overfit.

Key guarantees:
  1. Preserves prior immutable Colab ``smoke_reduced`` verification evidence
     (``outputs/audit/cloud_evidence/colab_smoke_reduced_7f0e8889_summary.json``)
     strictly read-only without rewriting its historical ``PENDING_USER_KAGGLE_LINK``
     provenance marker.
  2. Uses ``baseline_full`` Attention U-Net (explicit ``in_channels=4``,
     ``out_channels=5``, ``channels=(32, 64, 128, 256, 512)``, ``23,628,677``
     params, ``128^3`` patches, AMP, ``batch_size=1`` first, then image-only
     sliding-window inference with ``sw_batch_size=1``).
  3. Releases unused models, optimizers, scalers, and tensors between phases
     via ``gc.collect()`` + ``torch.cuda.empty_cache()``.
  4. Attempts ``batch_size=2`` ONLY when explicitly enabled AND AFTER
     ``batch_size=1`` has succeeded.
  5. Records OOM failures honestly (status ``"OOM_FAILED"``, peak allocated
     and reserved GPU memory, exact exception) WITHOUT silently changing the
     architecture, channel width, or patch size.
"""
from __future__ import annotations

import gc
import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Tuple

import numpy as np
import torch

from ..analysis.dataset_audit import compute_file_sha256
from ..data.labels_v2 import NUM_CLASSES_V2, validate_raw_labels
from ..data.preprocessing_v2 import MODALITY_ORDER_V2
from ..inference.sliding_window_v2 import (
    SlidingWindowConfigV2,
    predict_case_to_native_v2,
)
from .losses_v2 import SoftmaxDiceCELossV2
from .smoke_test_v2 import (
    ATTENTION_UNET_PRESETS_V2,
    AttentionUNetV2Config,
    build_attention_unet_v2,
    count_model_parameters_v2,
)

CAPACITY_CHECK_V2_VERSION = "cranovision_capacity_v2.0.0"

# User-reported dataset download source (remote dataset version and upstream
# release remain to be independently established; historical Colab smoke JSON
# intentionally retains its original PENDING_USER_KAGGLE_LINK marker).
USER_REPORTED_KAGGLE_SOURCE_URL = (
    "https://www.kaggle.com/datasets/nguyenthanhkhanh/brats2024-small-dataset/data"
)
DATASET_PROVENANCE_NOTE_V2C3 = (
    "User-reported Kaggle source URL recorded for documentation only; remote dataset "
    "version and upstream BraTS release remain to be independently verified. "
    "Immutable historical Colab smoke evidence retains PENDING_USER_KAGGLE_LINK."
)

PRIOR_COLAB_SMOKE_SUMMARY_REF: Dict[str, Any] = {
    "relative_path": "outputs/audit/cloud_evidence/colab_smoke_reduced_7f0e8889_summary.json",
    "expected_sha256": "3d3698a66f8c54788e5b8ec0b19d9504f2cc89d54731002c81139b6e5a2efbfb",
    "git_commit": "7f0e88893ee9187d8a4d193539f49ab844d4facf",
    "combined_source_sha256": "d2f9223ae4de51b443471f6082f182b1f325f82916b80ec4d72c41905456eed1",
    "preset_name": "smoke_reduced",
    "gpu_name": "Tesla T4",
    "gpu_vram_gb": 14.56,
    "peak_cuda_allocated_mb": 428.68,
    "historical_provenance_marker": "PENDING_USER_KAGGLE_LINK",
}


@dataclass(frozen=True)
class CapacityCheckConfigV2:
    """Explicit configuration for the Milestone 2C.3 full-size capacity check."""

    preset_name: str = "baseline_full"
    patch_size: Tuple[int, int, int] = (128, 128, 128)
    sw_roi_size: Tuple[int, int, int] = (128, 128, 128)
    sw_batch_size: int = 1
    sw_overlap: float = 0.5
    sw_blend_mode: str = "gaussian"
    use_amp: bool = True
    run_batch_size_2: bool = False
    lr: float = 1e-4
    weight_decay: float = 1e-4
    seed: int = 20260401

    def __post_init__(self) -> None:
        if self.preset_name not in ATTENTION_UNET_PRESETS_V2:
            raise ValueError(
                f"Unknown preset_name={self.preset_name!r}; expected one of "
                f"{sorted(ATTENTION_UNET_PRESETS_V2.keys())}."
            )
        if len(self.patch_size) != 3 or any(int(s) <= 0 for s in self.patch_size):
            raise ValueError(f"patch_size must be 3 positive ints, got {self.patch_size}.")
        if len(self.sw_roi_size) != 3 or any(int(s) <= 0 for s in self.sw_roi_size):
            raise ValueError(f"sw_roi_size must be 3 positive ints, got {self.sw_roi_size}.")
        if int(self.sw_batch_size) < 1:
            raise ValueError(f"sw_batch_size must be >= 1, got {self.sw_batch_size}.")
        if float(self.lr) <= 0.0:
            raise ValueError(f"lr must be > 0, got {self.lr}.")

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["patch_size"] = list(self.patch_size)
        d["sw_roi_size"] = list(self.sw_roi_size)
        d["capacity_check_version"] = CAPACITY_CHECK_V2_VERSION
        return d


def inspect_prior_colab_smoke_summary_v2(
    summary_path: Optional[Path] = None,
    *,
    repo_root: Optional[Path] = None,
) -> Dict[str, Any]:
    """
    Strictly read-only inspection of the immutable Colab ``smoke_reduced``
    summary JSON. Verifies file SHA-256 and confirms its historical
    ``PENDING_USER_KAGGLE_LINK`` marker remains intact. On cloud runtimes where
    ignored local ``outputs/`` is absent, reports ``available_on_runtime=False``
    alongside the documented immutable reference metadata.
    """
    if summary_path is None:
        root = Path(repo_root).resolve() if repo_root is not None else Path(__file__).resolve().parents[3]
        summary_path = root / PRIOR_COLAB_SMOKE_SUMMARY_REF["relative_path"]
    else:
        summary_path = Path(summary_path)

    if not summary_path.is_file():
        return {
            "available_on_runtime": False,
            "path": str(summary_path),
            "immutable_reference": dict(PRIOR_COLAB_SMOKE_SUMMARY_REF),
            "user_reported_kaggle_source_url": USER_REPORTED_KAGGLE_SOURCE_URL,
            "provenance_note": DATASET_PROVENANCE_NOTE_V2C3,
        }

    actual_sha = compute_file_sha256(summary_path)
    expected_sha = PRIOR_COLAB_SMOKE_SUMMARY_REF["expected_sha256"]
    data = json.loads(summary_path.read_text(encoding="utf-8"))
    hist_marker = data.get("environment", {}).get("dataset_download_provenance")

    return {
        "available_on_runtime": True,
        "path": str(summary_path),
        "actual_sha256": actual_sha,
        "expected_sha256": expected_sha,
        "sha256_matches_immutable_evidence": actual_sha == expected_sha,
        "historical_provenance_marker": hist_marker,
        "historical_pending_marker_preserved": hist_marker == "PENDING_USER_KAGGLE_LINK",
        "prior_git_commit": data.get("environment", {}).get("git_commit"),
        "prior_preset": data.get("architecture", {}).get("preset_name"),
        "prior_gpu": data.get("environment", {}).get("gpu", {}).get("device_name"),
        "prior_peak_allocated_mb": data.get("peak_cuda_memory_mb"),
        "prior_overall_status": data.get("acceptance", {}).get("overall_status"),
        "user_reported_kaggle_source_url": USER_REPORTED_KAGGLE_SOURCE_URL,
        "provenance_note": DATASET_PROVENANCE_NOTE_V2C3,
    }


def is_oom_error_v2(exc: BaseException) -> bool:
    """Return True if ``exc`` represents a CUDA / PyTorch out-of-memory failure."""
    oom_types = [torch.cuda.OutOfMemoryError]
    if hasattr(torch, "OutOfMemoryError"):
        oom_types.append(torch.OutOfMemoryError)
    if isinstance(exc, tuple(oom_types)):
        return True
    msg = str(exc).lower()
    return (
        "out of memory" in msg
        or "cuda error: out of memory" in msg
        or "cublas_status_alloc_failed" in msg
    )


def _cuda_sync_if_needed(device: torch.device) -> None:
    if device.type == "cuda" and torch.cuda.is_available():
        torch.cuda.synchronize(device)


def _cuda_mem_snapshot_mb(device: torch.device) -> Dict[str, Optional[float]]:
    if device.type != "cuda" or not torch.cuda.is_available():
        return {
            "allocated_mb": None,
            "reserved_mb": None,
            "peak_allocated_mb": None,
            "peak_reserved_mb": None,
        }
    return {
        "allocated_mb": round(torch.cuda.memory_allocated(device) / (1024**2), 2),
        "reserved_mb": round(torch.cuda.memory_reserved(device) / (1024**2), 2),
        "peak_allocated_mb": round(torch.cuda.max_memory_allocated(device) / (1024**2), 2),
        "peak_reserved_mb": round(torch.cuda.max_memory_reserved(device) / (1024**2), 2),
    }


def release_gpu_memory_v2(device: Optional[torch.device] = None) -> Dict[str, Optional[float]]:
    """
    Aggressively release unused Python/PyTorch objects and cached CUDA memory
    between capacity-check phases, returning post-cleanup allocated/reserved MB.
    """
    gc.collect()
    if torch.cuda.is_available() and (device is None or device.type == "cuda"):
        dev = device if device is not None else torch.device("cuda")
        torch.cuda.synchronize(dev)
        torch.cuda.empty_cache()
        if hasattr(torch.cuda, "ipc_collect"):
            torch.cuda.ipc_collect()
        return {
            "allocated_mb": round(torch.cuda.memory_allocated(dev) / (1024**2), 2),
            "reserved_mb": round(torch.cuda.memory_reserved(dev) / (1024**2), 2),
        }
    return {"allocated_mb": None, "reserved_mb": None}


def run_training_step_capacity_probe_v2(
    *,
    model_config: AttentionUNetV2Config,
    loss_fn: SoftmaxDiceCELossV2,
    batch_image: torch.Tensor,
    batch_label: torch.Tensor,
    batch_size: int,
    device: torch.device,
    use_amp: bool = True,
    lr: float = 1e-4,
    weight_decay: float = 1e-4,
    seed: int = 20260401,
    phase_name: str = "train_step",
) -> Dict[str, Any]:
    """
    Measure ONE full training step (forward, 5-class Dice+CE loss, backward,
    finite gradient check, AdamW optimizer update, non-zero parameter update
    verification, synchronized step timing, and peak allocated/reserved GPU
    memory) for the exact requested ``model_config``, ``patch_size``, and
    ``batch_size``.

    Never silently changes architecture, channel width, or patch size on OOM;
    records OOM honestly with ``status="OOM_FAILED"`` and releases GPU memory
    in ``finally`` before returning.
    """
    if int(batch_size) < 1:
        raise ValueError(f"batch_size must be >= 1, got {batch_size}.")
    if batch_image.ndim != 5 or batch_label.ndim != 5:
        raise ValueError(
            f"Expected 5D batch_image/batch_label, got {tuple(batch_image.shape)} / {tuple(batch_label.shape)}."
        )
    if batch_image.shape[0] < int(batch_size) or batch_label.shape[0] < int(batch_size):
        raise ValueError(
            f"Requested batch_size={batch_size}, but supplied batch has "
            f"image B={batch_image.shape[0]}, label B={batch_label.shape[0]}."
        )
    if batch_image.shape[1] != len(MODALITY_ORDER_V2):
        raise ValueError(
            f"Expected {len(MODALITY_ORDER_V2)} input channels, got {batch_image.shape[1]}."
        )

    use_amp_eff = bool(use_amp and device.type == "cuda")
    patch_size = [int(s) for s in batch_image.shape[2:]]

    pre_mem = release_gpu_memory_v2(device)
    if device.type == "cuda" and torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats(device)

    model = None
    optimizer = None
    scaler = None
    x = None
    y = None
    logits = None
    comp = None
    loss = None
    params_before: Optional[Dict[str, torch.Tensor]] = None
    param_stats: Optional[Dict[str, Any]] = None

    try:
        model = build_attention_unet_v2(model_config, seed=seed)
        param_stats = count_model_parameters_v2(model)
        # Snapshot initial trainable weights on CPU before moving to GPU
        params_before = {
            k: p.detach().float().clone()
            for k, p in model.named_parameters()
            if p.requires_grad
        }
        model = model.to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=float(lr), weight_decay=float(weight_decay))
        scaler = torch.amp.GradScaler("cuda", enabled=use_amp_eff) if use_amp_eff else None

        x = batch_image[: int(batch_size)].to(device, non_blocking=False)
        y = batch_label[: int(batch_size)].to(device, non_blocking=False)
        if not torch.isfinite(x).all():
            raise ValueError("Batch image contains non-finite values.")
        validate_raw_labels(y, context=phase_name)

        _cuda_sync_if_needed(device)
        t0 = time.perf_counter()

        model.train()
        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", enabled=use_amp_eff):
            logits = model(x)
            if logits.ndim != 5 or logits.shape[1] != NUM_CLASSES_V2 or tuple(logits.shape[2:]) != tuple(x.shape[2:]):
                raise RuntimeError(
                    f"Unexpected logits shape {tuple(logits.shape)} for input {tuple(x.shape)}."
                )
            if not torch.isfinite(logits).all():
                raise RuntimeError("Non-finite logits produced in capacity probe.")
            comp = loss_fn(logits, y, return_components=True)
            loss = comp["loss"]

        if not torch.isfinite(loss):
            raise RuntimeError("Non-finite loss produced in capacity probe.")

        if scaler is not None:
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
        else:
            loss.backward()

        grad_norms: List[float] = []
        n_params_with_grad = 0
        for name, p in model.named_parameters():
            if not p.requires_grad or p.grad is None:
                continue
            if not torch.isfinite(p.grad).all():
                raise RuntimeError(f"Non-finite gradient in parameter '{name}'.")
            n_params_with_grad += 1
            grad_norms.append(float(p.grad.detach().float().norm().item()))

        total_grad_norm = float(np.sqrt(sum(g * g for g in grad_norms))) if grad_norms else 0.0
        if total_grad_norm <= 0.0:
            raise RuntimeError("Zero total gradient norm after backward().")

        if scaler is not None:
            scaler.step(optimizer)
            scaler.update()
        else:
            optimizer.step()

        _cuda_sync_if_needed(device)
        step_seconds = round(time.perf_counter() - t0, 4)

        peak_mem = _cuda_mem_snapshot_mb(device)

        # Verify actual parameter updates against CPU snapshot
        delta_sq = 0.0
        n_updated = 0
        for k, p in model.named_parameters():
            if k in params_before:
                d = float((p.detach().float().cpu() - params_before[k]).norm().item())
                if d > 0.0:
                    n_updated += 1
                delta_sq += d * d
        param_update_norm = float(np.sqrt(delta_sq))
        if param_update_norm <= 0.0:
            raise RuntimeError("No parameters updated after optimizer.step().")

        result: Dict[str, Any] = {
            "phase": phase_name,
            "status": "PASSED",
            "passed": True,
            "oom": False,
            "preset_name": model_config.preset_name,
            "is_baseline_architecture": bool(model_config.is_baseline_architecture),
            "in_channels": int(model_config.in_channels),
            "out_channels": int(model_config.out_channels),
            "channels": list(model_config.channels),
            "parameters": param_stats,
            "batch_size": int(batch_size),
            "patch_size": patch_size,
            "input_shape": list(x.shape),
            "logits_shape": list(logits.shape),
            "use_amp_requested": bool(use_amp),
            "use_amp_effective": use_amp_eff,
            "device": str(device),
            "loss": float(loss.detach().item()),
            "dice_loss": float(comp["dice_loss"].detach().item()),
            "ce_loss": float(comp["ce_loss"].detach().item()),
            "n_params_with_grad": n_params_with_grad,
            "total_grad_norm": round(total_grad_norm, 6),
            "n_params_updated": n_updated,
            "param_update_l2_norm": round(param_update_norm, 6),
            "synchronized_step_seconds": step_seconds,
            "pre_allocated_mb": pre_mem["allocated_mb"],
            "pre_reserved_mb": pre_mem["reserved_mb"],
            "peak_allocated_mb": peak_mem["peak_allocated_mb"],
            "peak_reserved_mb": peak_mem["peak_reserved_mb"],
            "error_type": None,
            "error_message": None,
        }
    except Exception as exc:
        peak_mem = _cuda_mem_snapshot_mb(device)
        oom = is_oom_error_v2(exc)
        result = {
            "phase": phase_name,
            "status": "OOM_FAILED" if oom else "FAILED",
            "passed": False,
            "oom": oom,
            "preset_name": model_config.preset_name,
            "is_baseline_architecture": bool(model_config.is_baseline_architecture),
            "in_channels": int(model_config.in_channels),
            "out_channels": int(model_config.out_channels),
            "channels": list(model_config.channels),
            "parameters": param_stats,
            "batch_size": int(batch_size),
            "patch_size": patch_size,
            "input_shape": [int(batch_size), len(MODALITY_ORDER_V2), *patch_size],
            "logits_shape": None,
            "use_amp_requested": bool(use_amp),
            "use_amp_effective": use_amp_eff,
            "device": str(device),
            "loss": None,
            "dice_loss": None,
            "ce_loss": None,
            "n_params_with_grad": 0,
            "total_grad_norm": None,
            "n_params_updated": 0,
            "param_update_l2_norm": None,
            "synchronized_step_seconds": None,
            "pre_allocated_mb": pre_mem["allocated_mb"],
            "pre_reserved_mb": pre_mem["reserved_mb"],
            "peak_allocated_mb": peak_mem["peak_allocated_mb"],
            "peak_reserved_mb": peak_mem["peak_reserved_mb"],
            "error_type": type(exc).__name__,
            "error_message": str(exc),
        }
    finally:
        del model, optimizer, scaler, x, y, logits, comp, loss, params_before
        post_mem = release_gpu_memory_v2(device)

    result["post_cleanup_allocated_mb"] = post_mem["allocated_mb"]
    result["post_cleanup_reserved_mb"] = post_mem["reserved_mb"]
    return result


def run_sliding_window_capacity_probe_v2(
    *,
    model_config: AttentionUNetV2Config,
    image_only_paths: Mapping[str, Optional[Path]],
    case_id: str,
    sw_config: SlidingWindowConfigV2,
    device: torch.device,
    seed: int = 20260401,
    save_native_nifti_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """
    Measure full-volume image-only sliding-window inference and native-space
    NIfTI restoration for the exact requested ``model_config`` and ``sw_config``
    (default ``sw_batch_size=1``, ``roi_size=(128, 128, 128)``).

    Refuses any ``"seg"`` key in ``image_only_paths``, records OOM honestly
    without silently changing architecture or ROI size, and releases GPU memory
    in ``finally`` before returning.
    """
    if "seg" in image_only_paths:
        raise ValueError("image_only_paths must NOT contain 'seg' during image-only inference.")

    pre_mem = release_gpu_memory_v2(device)
    if device.type == "cuda" and torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats(device)

    model = None
    infer_res = None
    param_stats: Optional[Dict[str, Any]] = None

    try:
        model = build_attention_unet_v2(model_config, seed=seed)
        param_stats = count_model_parameters_v2(model)
        model = model.to(device)

        _cuda_sync_if_needed(device)
        t0 = time.perf_counter()

        infer_res = predict_case_to_native_v2(
            model,
            image_only_paths,
            case_id=case_id,
            sw_config=sw_config,
            device=device,
            save_native_nifti_path=save_native_nifti_path,
        )

        _cuda_sync_if_needed(device)
        infer_seconds = round(time.perf_counter() - t0, 4)
        peak_mem = _cuda_mem_snapshot_mb(device)

        sw_stats = infer_res["sliding_window_stats"]
        geo = infer_res["native_geometry_verified"]
        passed = bool(
            infer_res["image_only_inference"] is True
            and sw_stats["eval_mode_enforced"] is True
            and int(sw_stats["min_voxel_coverage"]) >= 1
            and geo["matches_input_shape"] is True
            and geo["matches_input_axcodes"] is True
            and float(geo["affine_max_diff"]) <= 1e-5
        )
        result: Dict[str, Any] = {
            "phase": "sliding_window_infer_sw1" if sw_config.sw_batch_size == 1 else f"sliding_window_infer_sw{sw_config.sw_batch_size}",
            "status": "PASSED" if passed else "FAILED",
            "passed": passed,
            "oom": False,
            "case_id": case_id,
            "image_only_inference": True,
            "preset_name": model_config.preset_name,
            "is_baseline_architecture": bool(model_config.is_baseline_architecture),
            "in_channels": int(model_config.in_channels),
            "out_channels": int(model_config.out_channels),
            "parameters": param_stats,
            "sw_config": sw_config.to_dict(),
            "device": str(device),
            "sliding_window_stats": sw_stats,
            "native_geometry_verified": geo,
            "saved_native_nifti_path": infer_res["saved_native_nifti_path"],
            "synchronized_infer_seconds": infer_seconds,
            "pre_allocated_mb": pre_mem["allocated_mb"],
            "pre_reserved_mb": pre_mem["reserved_mb"],
            "peak_allocated_mb": peak_mem["peak_allocated_mb"],
            "peak_reserved_mb": peak_mem["peak_reserved_mb"],
            "error_type": None,
            "error_message": None,
        }
    except Exception as exc:
        peak_mem = _cuda_mem_snapshot_mb(device)
        oom = is_oom_error_v2(exc)
        result = {
            "phase": "sliding_window_infer_sw1" if sw_config.sw_batch_size == 1 else f"sliding_window_infer_sw{sw_config.sw_batch_size}",
            "status": "OOM_FAILED" if oom else "FAILED",
            "passed": False,
            "oom": oom,
            "case_id": case_id,
            "image_only_inference": True,
            "preset_name": model_config.preset_name,
            "is_baseline_architecture": bool(model_config.is_baseline_architecture),
            "in_channels": int(model_config.in_channels),
            "out_channels": int(model_config.out_channels),
            "parameters": param_stats,
            "sw_config": sw_config.to_dict(),
            "device": str(device),
            "sliding_window_stats": None,
            "native_geometry_verified": None,
            "saved_native_nifti_path": None,
            "synchronized_infer_seconds": None,
            "pre_allocated_mb": pre_mem["allocated_mb"],
            "pre_reserved_mb": pre_mem["reserved_mb"],
            "peak_allocated_mb": peak_mem["peak_allocated_mb"],
            "peak_reserved_mb": peak_mem["peak_reserved_mb"],
            "error_type": type(exc).__name__,
            "error_message": str(exc),
        }
    finally:
        del model, infer_res
        post_mem = release_gpu_memory_v2(device)

    result["post_cleanup_allocated_mb"] = post_mem["allocated_mb"]
    result["post_cleanup_reserved_mb"] = post_mem["reserved_mb"]
    return result


def run_optional_bs2_capacity_probe_v2(
    *,
    enable_batch_size_2: bool,
    bs1_result: Mapping[str, Any],
    model_config: AttentionUNetV2Config,
    loss_fn: SoftmaxDiceCELossV2,
    batch_image: torch.Tensor,
    batch_label: torch.Tensor,
    device: torch.device,
    use_amp: bool = True,
    lr: float = 1e-4,
    weight_decay: float = 1e-4,
    seed: int = 20260401,
) -> Dict[str, Any]:
    """
    Explicitly opt-in ``batch_size=2`` capacity probe, attempted ONLY when
    ``enable_batch_size_2=True`` AND ``bs1_result["passed"] is True``.
    """
    if not enable_batch_size_2:
        return {
            "phase": "train_step_bs2",
            "status": "SKIPPED",
            "skipped": True,
            "passed": None,
            "oom": False,
            "reason": "Explicitly disabled (run_batch_size_2=False).",
        }
    if not bs1_result.get("passed"):
        return {
            "phase": "train_step_bs2",
            "status": "SKIPPED_BS1_FAILED",
            "skipped": True,
            "passed": None,
            "oom": False,
            "reason": (
                f"Not attempted because batch_size=1 did not succeed "
                f"(train_step_bs1 status={bs1_result.get('status')!r})."
            ),
        }

    res = run_training_step_capacity_probe_v2(
        model_config=model_config,
        loss_fn=loss_fn,
        batch_image=batch_image,
        batch_label=batch_label,
        batch_size=2,
        device=device,
        use_amp=use_amp,
        lr=lr,
        weight_decay=weight_decay,
        seed=seed,
        phase_name="train_step_bs2",
    )
    res["skipped"] = False
    return res


def evaluate_capacity_check_acceptance_v2(
    *,
    data_validation_passed: bool,
    bs1_result: Mapping[str, Any],
    sw_result: Mapping[str, Any],
    bs2_result: Mapping[str, Any],
) -> Dict[str, Any]:
    """
    Compute honest Milestone 2C.3 capacity-check acceptance without requiring
    30-step micro-overfit.

    Clearly distinguishes:
      - ``core_bs1_sw1_passed``: data validation + ``baseline_full`` ``bs=1``
        training step + ``sw_batch_size=1`` image-only sliding-window inference.
      - ``all_enabled_passed``: every enabled check (including opt-in ``bs=2``
        when enabled) passed.
      - ``oom_checks``, ``failed_checks``, ``passed_checks``, ``skipped_checks``.
    """
    checks: Dict[str, Dict[str, Any]] = {
        "data_validation": {
            "status": "PASSED" if bool(data_validation_passed) else "FAILED",
            "required": True,
            "oom": False,
        },
        "train_step_bs1": {
            "status": str(bs1_result.get("status", "FAILED")),
            "required": True,
            "oom": bool(bs1_result.get("oom", False)),
            "peak_allocated_mb": bs1_result.get("peak_allocated_mb"),
            "peak_reserved_mb": bs1_result.get("peak_reserved_mb"),
        },
        "sliding_window_infer_sw1": {
            "status": str(sw_result.get("status", "FAILED")),
            "required": True,
            "oom": bool(sw_result.get("oom", False)),
            "peak_allocated_mb": sw_result.get("peak_allocated_mb"),
            "peak_reserved_mb": sw_result.get("peak_reserved_mb"),
        },
        "train_step_bs2": {
            "status": str(bs2_result.get("status", "SKIPPED")),
            "required": False,
            "oom": bool(bs2_result.get("oom", False)),
            "peak_allocated_mb": bs2_result.get("peak_allocated_mb"),
            "peak_reserved_mb": bs2_result.get("peak_reserved_mb"),
            "reason": bs2_result.get("reason"),
        },
    }

    passed_checks = [k for k, v in checks.items() if v["status"] == "PASSED"]
    oom_checks = [k for k, v in checks.items() if v["status"] == "OOM_FAILED"]
    failed_checks = [k for k, v in checks.items() if v["status"] in ("FAILED", "OOM_FAILED")]
    skipped_checks = [k for k, v in checks.items() if v["status"] in ("SKIPPED", "SKIPPED_BS1_FAILED")]

    core_passed = bool(
        checks["data_validation"]["status"] == "PASSED"
        and checks["train_step_bs1"]["status"] == "PASSED"
        and checks["sliding_window_infer_sw1"]["status"] == "PASSED"
    )
    all_enabled_passed = bool(core_passed and len(failed_checks) == 0)

    if all_enabled_passed:
        overall_status = "PASS"
    elif core_passed and checks["train_step_bs2"]["status"] == "OOM_FAILED":
        overall_status = "PARTIAL_BS1_AND_SW1_PASS_BS2_OOM"
    elif oom_checks:
        overall_status = "OOM_FAILED"
    else:
        overall_status = "FAIL"

    return {
        "overall_status": overall_status,
        "core_bs1_sw1_passed": core_passed,
        "all_enabled_passed": all_enabled_passed,
        "micro_overfit_required": False,
        "passed_checks": passed_checks,
        "oom_checks": oom_checks,
        "failed_checks": failed_checks,
        "skipped_checks": skipped_checks,
        "checks": checks,
    }
