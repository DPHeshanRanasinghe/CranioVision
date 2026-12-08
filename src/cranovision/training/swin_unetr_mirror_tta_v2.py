"""
CranioVision — Controlled Five-Class SwinUNETR Fold 0 Mirror Test-Time
Augmentation (8-View Spatial-Flip TTA) Evaluation Module (v2).

Single-variable inference experiment on the frozen SwinUNETR Fold 0 best
checkpoint (0-based epoch 27 / displayed epoch 28 / 3,304 updates; baseline
Macro-4 All-State Dice 0.6581058633).

Design guarantees:
  1. Preserves exact checkpoint weights, preprocessing (DEFAULT_PREPROCESS_CONFIG_V2),
     5-class label schema (0-4), sliding-window config (128^3, overlap=0.5,
     Gaussian blend, sw_batch_size=1, AMP), native-space restoration, shared
     metrics_v2, and the strict outer-test lock (partition='val' ONLY).
  2. Uses all 8 spatial-axis mirror combinations, explicitly including identity:
       (), (2,), (3,), (4,), (2, 3), (2, 4), (3, 4), (2, 3, 4)
     on 5D (1, C, D, H, W) preprocessed tensors.
  3. Predicts softmax probabilities for each flipped view using the same frozen
     checkpoint, undoes each exact spatial flip before streaming in-place CPU
     probability accumulation (controlling VRAM & RAM), and applies argmax ONLY
     after averaging across all 8 views.
  4. Introduces ZERO thresholds, postprocessing, class weights, checkpoint
     reselection, or architectural changes.
  5. Verifies the identity-only path directly against saved baseline native
     predictions and verifies exact model weight immutability before/after.
  6. Gates both the 2-scan preflight (run_preflight=False) and full 41-scan
     evaluation (run_full_eval=False) behind explicit opt-in flags, writing to
     an isolated output directory while leaving all prior artifacts immutable.
"""
from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import nibabel as nib
import numpy as np
import torch
import torch.nn as nn

from ..analysis.dataset_audit import compute_file_sha256
from ..data.labels_v2 import NUM_CLASSES_V2, validate_raw_labels
from ..data.loaders_v2 import build_eval_loader_v2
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
from .checkpoints_v2 import load_checkpoint_v2
from .losses_v2 import probabilities_to_labels_v2
from .metrics_v2 import ALL_REPORTED_REGIONS_V2, evaluate_case_v2
from .pilot_train_v2 import _write_json_atomic
from .runtime_checks_v2 import get_git_provenance_v2
from .swin_unetr_fold0_v2 import (
    DATASET_PROVENANCE_DISCLOSURE_V2,
    SWIN_UNETR_DEFAULT_SEED,
    SWIN_UNETR_MONAI_PACKAGE_PIN,
    SWIN_UNETR_PRESETS_V2,
    SwinUNETRArchConfigV2,
    _checkpoint_weights_fingerprint,
    _summarize_swin_unetr_native_results_v2,
    build_swin_unetr_v2,
    verify_swin_unetr_output_isolation_v2,
)

SWIN_TTA_V2_VERSION = "cranovision_swin_unetr_mirror_tta_v2.0.0"
SWIN_TTA_DEFAULT_RUN_ID = "swin_unetr_fold0_best_ep28_mirror_tta8"
SWIN_TTA_DEFAULT_OUTPUT_SUBDIR = "swin_unetr_fold0_mirror_tta"

# Fixed reference checkpoint provenance (SwinUNETR Fold 0 best.pt, commit 9f86df40)
SWIN_TTA_FIXED_EPOCH_ZERO_BASED = 27
SWIN_TTA_FIXED_EPOCH_ONE_BASED = 28
SWIN_TTA_FIXED_UPDATES = 3304
SWIN_TTA_EXPECTED_BEST_CKPT_SHA256 = "f9f694f131babd529e9e8d2feec1c73ace9a7b31797fb4fa2440de16fac72692"
SWIN_TTA_EXPECTED_BEST_WEIGHTS_SHA256 = "c145aca0c3daac80aa7fc747cf5cadd5ac28fb87af4c519bc56ae44130feeade"
SWIN_TTA_BASELINE_MACRO4_ALL_DICE = 0.6581058632934799
SWIN_TTA_BASELINE_MACRO4_PRES_DICE = 0.7564934224497468

# All 8 spatial-axis flip combinations on 5D (B, C, D, H, W) tensors (dims 2, 3, 4), identity first
MIRROR_TTA_AXES_3D_V2: Tuple[Tuple[int, ...], ...] = (
    (),
    (2,),
    (3,),
    (4,),
    (2, 3),
    (2, 4),
    (3, 4),
    (2, 3, 4),
)
IDENTITY_ONLY_AXES_3D_V2: Tuple[Tuple[int, ...], ...] = ((),)


@dataclass(frozen=True)
class SwinUNETRMirrorTTAConfigV2:
    """Immutable single-variable inference contract for SwinUNETR 8-view mirror TTA."""

    run_id: str = SWIN_TTA_DEFAULT_RUN_ID
    fold: int = 0
    partition: str = "val"
    outer_test_locked: bool = True

    # Explicit opt-in gates (both False by default in tracked source!)
    run_preflight_2scan: bool = False
    run_full_eval: bool = False
    preflight_n_scans: int = 2

    # Frozen baseline model & sliding-window settings (exact parity with SwinUNETR baseline)
    model_preset: str = "swin_unetr_f48"
    use_checkpoint: bool = True
    sw_roi_size: Tuple[int, int, int] = (128, 128, 128)
    sw_overlap: float = 0.5
    sw_blend_mode: str = "gaussian"
    sw_sigma_scale: float = 0.125
    sw_batch_size: int = 1
    use_amp: bool = True

    # Mirror TTA settings (no thresholds, no postprocessing, no class weights)
    mirror_axes: Tuple[Tuple[int, ...], ...] = MIRROR_TTA_AXES_3D_V2
    probability_averaging_before_argmax: bool = True
    stream_cpu_accumulation: bool = True
    thresholds_applied: bool = False
    postprocessing_applied: bool = False
    class_weights_applied: bool = False

    # Evaluation & determinism
    preprocess_config: PreprocessConfigV2 = DEFAULT_PREPROCESS_CONFIG_V2
    val_n_bootstrap: int = 500
    eval_seed: int = SWIN_UNETR_DEFAULT_SEED + 1001  # Exact match to baseline best.pt bootstrap seed
    cache_mode: str = "disk"

    def __post_init__(self) -> None:
        if int(self.fold) != 0:
            raise ValueError(f"SwinUNETR mirror TTA is scoped strictly to Fold 0, got fold={self.fold}.")
        if self.partition != "val" or not self.outer_test_locked:
            raise ValueError(
                f"Outer test is STRICTLY LOCKED (require partition='val' and outer_test_locked=True; "
                f"got partition={self.partition!r}, outer_test_locked={self.outer_test_locked!r})."
            )
        if self.model_preset not in SWIN_UNETR_PRESETS_V2:
            raise ValueError(f"Unknown model_preset={self.model_preset!r}.")
        if self.sw_blend_mode != "gaussian":
            raise ValueError(
                f"Controlled TTA requires preserving Gaussian sliding-window blending, got {self.sw_blend_mode!r}."
            )
        if not self.probability_averaging_before_argmax:
            raise ValueError("Controlled TTA requires applying argmax strictly AFTER probability averaging.")
        if self.thresholds_applied or self.postprocessing_applied or self.class_weights_applied:
            raise ValueError(
                "Controlled TTA forbids thresholds, postprocessing, or class-weight changes."
            )
        if len(self.mirror_axes) == 0 or () not in self.mirror_axes:
            raise ValueError("mirror_axes must be non-empty and include the identity view ().")
        for ax in self.mirror_axes:
            if any(d not in (2, 3, 4) for d in ax) or len(set(ax)) != len(ax):
                raise ValueError(f"Invalid 5D spatial flip axes {ax!r}; expected unique dims in (2, 3, 4).")
        if int(self.preflight_n_scans) < 1:
            raise ValueError(f"preflight_n_scans must be >= 1, got {self.preflight_n_scans}.")

    def sliding_window_config(self, device: torch.device) -> SlidingWindowConfigV2:
        return SlidingWindowConfigV2(
            roi_size=self.sw_roi_size,
            overlap=self.sw_overlap,
            blend_mode=self.sw_blend_mode,
            sigma_scale=self.sw_sigma_scale,
            sw_batch_size=self.sw_batch_size,
            use_amp=bool(self.use_amp and device.type == "cuda"),
        )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "tta_version": SWIN_TTA_V2_VERSION,
            "run_id": self.run_id,
            "fold": int(self.fold),
            "partition": self.partition,
            "outer_test_locked": bool(self.outer_test_locked),
            "run_preflight_2scan": bool(self.run_preflight_2scan),
            "run_full_eval": bool(self.run_full_eval),
            "preflight_n_scans": int(self.preflight_n_scans),
            "monai_version_pin": SWIN_UNETR_MONAI_PACKAGE_PIN,
            "model_preset": self.model_preset,
            "use_checkpoint": bool(self.use_checkpoint),
            "fixed_reference_checkpoint": {
                "epoch_zero_based": SWIN_TTA_FIXED_EPOCH_ZERO_BASED,
                "epoch_one_based": SWIN_TTA_FIXED_EPOCH_ONE_BASED,
                "optimizer_updates": SWIN_TTA_FIXED_UPDATES,
                "expected_file_sha256": SWIN_TTA_EXPECTED_BEST_CKPT_SHA256,
                "expected_weights_sha256": SWIN_TTA_EXPECTED_BEST_WEIGHTS_SHA256,
                "baseline_macro4_all_dice": SWIN_TTA_BASELINE_MACRO4_ALL_DICE,
            },
            "sliding_window": {
                "roi_size": list(self.sw_roi_size),
                "overlap": float(self.sw_overlap),
                "blend_mode": self.sw_blend_mode,
                "sigma_scale": float(self.sw_sigma_scale),
                "sw_batch_size": int(self.sw_batch_size),
                "use_amp": bool(self.use_amp),
            },
            "mirror_tta": {
                "n_views": len(self.mirror_axes),
                "mirror_axes_5d": [list(a) for a in self.mirror_axes],
                "probability_averaging_before_argmax": True,
                "stream_cpu_accumulation": bool(self.stream_cpu_accumulation),
                "thresholds_applied": False,
                "postprocessing_applied": False,
                "class_weights_applied": False,
                "checkpoint_reselection_applied": False,
            },
            "preprocess_config": self.preprocess_config.to_dict(),
            "val_n_bootstrap": int(self.val_n_bootstrap),
            "eval_seed": int(self.eval_seed),
            "cache_mode": self.cache_mode,
            "dataset_provenance": DATASET_PROVENANCE_DISCLOSURE_V2,
        }


# ══════════════════════════════════════════════════════════════════════════════
# 1. STREAMING 8-VIEW MIRROR TTA SLIDING-WINDOW INFERENCE
# ══════════════════════════════════════════════════════════════════════════════

def mirror_tta_sliding_window_infer_v2(
    model: nn.Module,
    image: Any,
    *,
    sw_config: SlidingWindowConfigV2,
    device: torch.device,
    mirror_axes: Sequence[Tuple[int, ...]] = MIRROR_TTA_AXES_3D_V2,
    return_probabilities: bool = False,
) -> Dict[str, Any]:
    """
    Run streaming multi-view spatial-mirror TTA around ``sliding_window_infer_v2``.

    For every flip combination ``dims`` in ``mirror_axes`` (5D dims in ``(2, 3, 4)``):
      1. Flip the preprocessed ``(1, 4, D, H, W)`` image along ``dims`` (identity
         view ``()`` passes the tensor unchanged without flipping).
      2. Predict softmax probabilities ``(1, 5, D, H, W)`` via ``sliding_window_infer_v2``
         (preserving Gaussian overlap blending, ``eval()``, ``no_grad()``, and AMP).
      3. Undo the exact spatial flip on the predicted probabilities.
      4. Stream-accumulate into a single CPU ``float32`` sum buffer (releasing each
         view immediately so peak VRAM stays bounded at single-view sliding window).
    After all views finish, divide by ``len(mirror_axes)`` and apply ``argmax``
    ONLY once on the averaged probabilities.
    """
    if len(mirror_axes) == 0:
        raise ValueError("mirror_axes cannot be empty.")

    t0 = time.perf_counter()
    arr = torch.as_tensor(image, dtype=torch.float32)
    if arr.ndim == 4:
        arr = arr.unsqueeze(0)
    if arr.ndim != 5 or arr.shape[0] != 1 or arr.shape[1] != len(MODALITY_ORDER_V2):
        raise ValueError(
            f"Expected image shape (4, D, H, W) or (1, 4, D, H, W), got {tuple(arr.shape)}."
        )
    if not torch.isfinite(arr).all():
        raise ValueError("Input image to mirror_tta_sliding_window_infer_v2 contains non-finite values.")

    arr_cpu = arr.detach().cpu()
    prob_sum: Optional[torch.Tensor] = None
    per_view_seconds: List[float] = []
    n_windows_per_view: Optional[int] = None

    for raw_dims in mirror_axes:
        dims = tuple(int(d) for d in raw_dims)
        if any(d not in (2, 3, 4) for d in dims) or len(set(dims)) != len(dims):
            raise ValueError(f"Invalid 5D spatial flip dims {dims!r}; expected unique values in (2, 3, 4).")

        tv = time.perf_counter()
        view_img = torch.flip(arr_cpu, dims=dims) if dims else arr_cpu
        res = sliding_window_infer_v2(model, view_img, config=sw_config, device=device)
        view_probs = res["probabilities"]
        if dims:
            view_probs = torch.flip(view_probs, dims=dims)

        if not torch.isfinite(view_probs).all():
            raise RuntimeError(f"Non-finite probabilities produced on mirror view dims={dims!r}.")

        if prob_sum is None:
            prob_sum = view_probs.clone()
            n_windows_per_view = int(res["n_windows"])
        else:
            if tuple(view_probs.shape) != tuple(prob_sum.shape):
                raise RuntimeError(
                    f"Mirror view dims={dims!r} probability shape {tuple(view_probs.shape)} != {tuple(prob_sum.shape)}."
                )
            prob_sum.add_(view_probs)

        per_view_seconds.append(round(time.perf_counter() - tv, 4))
        del res, view_probs
        if dims:
            del view_img

    assert prob_sum is not None
    avg_probs = prob_sum.div_(float(len(mirror_axes)))
    if not torch.isfinite(avg_probs).all():
        raise RuntimeError("Non-finite averaged probabilities in mirror_tta_sliding_window_infer_v2.")
    prob_norm_err = float((avg_probs.sum(dim=1) - 1.0).abs().max().item())
    if prob_norm_err > 1e-3:
        raise RuntimeError(f"Averaged TTA probabilities do not sum to 1.0 (max_err={prob_norm_err:.6f}).")

    # Argmax applied strictly AFTER probability averaging across all views
    pred_labels_t = probabilities_to_labels_v2(avg_probs)
    pred_labels_np = pred_labels_t[0].numpy().astype(LABEL_DTYPE_V2)
    validate_raw_labels(pred_labels_np, context="mirror_tta_sliding_window_infer_v2")

    out: Dict[str, Any] = {
        "pred_labels_pp": pred_labels_np,
        "n_views": len(mirror_axes),
        "mirror_axes_5d": [list(a) for a in mirror_axes],
        "n_windows_per_view": n_windows_per_view,
        "blend_mode": sw_config.blend_mode,
        "overlap": float(sw_config.overlap),
        "roi_size": list(sw_config.roi_size),
        "max_prob_sum_error": round(prob_norm_err, 8),
        "unique_pred_labels": sorted(int(v) for v in np.unique(pred_labels_np).tolist()),
        "per_view_seconds": per_view_seconds,
        "runtime_seconds": round(time.perf_counter() - t0, 3),
    }
    if return_probabilities:
        out["probabilities"] = avg_probs
    return out


# ══════════════════════════════════════════════════════════════════════════════
# 2. FROZEN CHECKPOINT LOADING & IDENTITY-PATH VERIFICATION
# ══════════════════════════════════════════════════════════════════════════════

def load_frozen_swin_unetr_best_checkpoint_v2(
    *,
    checkpoint_path: Path,
    config: SwinUNETRMirrorTTAConfigV2,
    device: torch.device,
    expected_manifest_sha256: Optional[str] = None,
    enforce_reference_identity: bool = True,
    strict_monai_pin: bool = False,
) -> Tuple[nn.Module, Dict[str, Any]]:
    """
    Load the frozen SwinUNETR Fold 0 ``best.pt`` checkpoint into ``eval()`` mode,
    verifying file hash, epoch, and weight fingerprint before inference.
    """
    ckpt_path = Path(checkpoint_path)
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"Missing frozen SwinUNETR best checkpoint: {ckpt_path}")

    file_sha256 = compute_file_sha256(ckpt_path)
    if enforce_reference_identity and file_sha256 != SWIN_TTA_EXPECTED_BEST_CKPT_SHA256:
        raise ValueError(
            f"Checkpoint file SHA-256 mismatch: got {file_sha256}, "
            f"expected fixed best.pt {SWIN_TTA_EXPECTED_BEST_CKPT_SHA256}."
        )

    base_arch = SWIN_UNETR_PRESETS_V2[config.model_preset]
    arch_cfg = (
        base_arch
        if bool(base_arch.use_checkpoint) == bool(config.use_checkpoint)
        else SwinUNETRArchConfigV2(
            preset_name=base_arch.preset_name,
            feature_size=base_arch.feature_size,
            use_checkpoint=bool(config.use_checkpoint),
        )
    )
    model, model_meta = build_swin_unetr_v2(
        arch_cfg, seed=SWIN_UNETR_DEFAULT_SEED, strict_monai_pin=strict_monai_pin
    )
    model = model.to(device)
    ckpt = load_checkpoint_v2(
        ckpt_path,
        model=model,
        restore_rng=False,
        map_location=device,
        expected_manifest_sha256=expected_manifest_sha256,
    )
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    ep0 = int(ckpt["epoch"])
    weights_sha256 = _checkpoint_weights_fingerprint(model.state_dict())
    if enforce_reference_identity:
        if ep0 != SWIN_TTA_FIXED_EPOCH_ZERO_BASED:
            raise ValueError(
                f"Expected fixed best.pt at 0-based epoch {SWIN_TTA_FIXED_EPOCH_ZERO_BASED} (displayed 28), got {ep0}."
            )
        if weights_sha256 != SWIN_TTA_EXPECTED_BEST_WEIGHTS_SHA256:
            raise ValueError(
                f"Loaded model weights fingerprint {weights_sha256} != expected {SWIN_TTA_EXPECTED_BEST_WEIGHTS_SHA256}."
            )

    ckpt_meta = {
        "checkpoint_path": str(ckpt_path.resolve()),
        "file_bytes": int(ckpt_path.stat().st_size),
        "file_sha256": file_sha256,
        "epoch_zero_based": ep0,
        "epoch_one_based": ep0 + 1,
        "step": int(ckpt["step"]),
        "weights_sha256": weights_sha256,
        "enforce_reference_identity": bool(enforce_reference_identity),
        "model_metadata": model_meta,
    }
    return model, ckpt_meta


def compare_native_prediction_against_saved_baseline_v2(
    *,
    case_id: str,
    patient_id: str,
    identity_pred_nii: nib.Nifti1Image,
    ref_native_nii: nib.Nifti1Image,
    baseline_pred_path: Path,
    affine_atol: float = 1e-4,
) -> Dict[str, Any]:
    """
    Compare an identity-only native prediction voxel-by-voxel and metric-by-metric
    against the saved baseline ``native_preds_best/{case_id}_pred.nii.gz``.
    """
    if not Path(baseline_pred_path).is_file():
        raise FileNotFoundError(f"Missing saved baseline native prediction: {baseline_pred_path}")

    base_nii = nib.load(str(baseline_pred_path))
    id_arr = np.asarray(identity_pred_nii.dataobj).astype(LABEL_DTYPE_V2, copy=False)
    base_arr = np.asarray(base_nii.dataobj).astype(LABEL_DTYPE_V2, copy=False)
    ref_arr = np.asarray(ref_native_nii.dataobj).astype(LABEL_DTYPE_V2, copy=False)

    shape_match = tuple(id_arr.shape) == tuple(base_arr.shape) == tuple(ref_arr.shape)
    affine_match = bool(
        np.allclose(identity_pred_nii.affine, base_nii.affine, rtol=0.0, atol=affine_atol)
        and np.allclose(identity_pred_nii.affine, ref_native_nii.affine, rtol=0.0, atol=affine_atol)
    )
    if not shape_match or not affine_match:
        raise ValueError(
            f"[{case_id}] Geometry mismatch vs saved baseline: shape_match={shape_match}, affine_match={affine_match}."
        )

    n_total = int(id_arr.size)
    diff_mask = id_arr != base_arr
    n_diff = int(np.count_nonzero(diff_mask))
    agree_rate = float(1.0 - (n_diff / max(n_total, 1)))

    spacing = tuple(float(z) for z in identity_pred_nii.header.get_zooms()[:3])
    id_eval = evaluate_case_v2(id_arr, ref_arr, case_id=case_id, patient_id=patient_id, spacing_mm=spacing)
    base_eval = evaluate_case_v2(base_arr, ref_arr, case_id=case_id, patient_id=patient_id, spacing_mm=spacing)
    id_m4 = float(id_eval["primary_macro_4"]["dice_all"])
    base_m4 = float(base_eval["primary_macro_4"]["dice_all"])
    abs_m4_diff = abs(id_m4 - base_m4)

    class_count_diffs = {
        str(c): int(np.count_nonzero(id_arr == c)) - int(np.count_nonzero(base_arr == c))
        for c in range(NUM_CLASSES_V2)
    }
    unexpected_diff = bool(abs_m4_diff > 1e-3 or agree_rate < 0.999)

    return {
        "case_id": case_id,
        "patient_id": patient_id,
        "shape": list(id_arr.shape),
        "shape_exact_match": shape_match,
        "affine_exact_match": affine_match,
        "n_total_voxels": n_total,
        "n_differing_voxels": n_diff,
        "voxel_agreement_rate": round(agree_rate, 8),
        "exact_voxel_match": bool(n_diff == 0),
        "baseline_macro4_all_dice": round(base_m4, 8),
        "identity_macro4_all_dice": round(id_m4, 8),
        "abs_macro4_dice_diff": round(abs_m4_diff, 8),
        "class_voxel_count_diffs_identity_minus_baseline": class_count_diffs,
        "unexpected_difference_flagged": unexpected_diff,
    }


# ══════════════════════════════════════════════════════════════════════════════
# 3. OPT-IN 2-SCAN PREFLIGHT (ACTUAL VRAM, RUNTIME, 41-SCAN ESTIMATE & ID CHECK)
# ══════════════════════════════════════════════════════════════════════════════

def run_swin_unetr_tta_preflight_2scan_v2(
    *,
    config: SwinUNETRMirrorTTAConfigV2,
    checkpoint_path: Path,
    data_dir: Path,
    cache_dir: Path,
    output_dir: Path,
    device: torch.device,
    baseline_preds_dir: Optional[Path] = None,
    manifest_path: Path = DEFAULT_MANIFEST_PATH,
    enforce_reference_identity: bool = True,
    strict_monai_pin: bool = False,
    val_case_dicts_override: Optional[Sequence[Mapping[str, Any]]] = None,
    allow_synthetic_override: bool = False,
) -> Dict[str, Any]:
    """
    Opt-in 2-scan preflight measuring actual VRAM, per-scan identity vs. 8-view
    TTA runtime, rough 41-scan runtime projection, weight immutability, and
    identity-only voxel agreement against saved baseline native predictions.

    Honors ``config.run_preflight_2scan=False`` strictly.
    """
    if not config.run_preflight_2scan:
        return {
            "preflight_executed": False,
            "reason": "SwinUNETRMirrorTTAConfigV2.run_preflight_2scan is False (explicit opt-in required).",
            "config": config.to_dict(),
        }

    t_total = time.perf_counter()
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    expected_manifest_sha = (
        "0" * 64
        if allow_synthetic_override
        else load_verified_manifest_v2(manifest_path)["manifest_structure_sha256"]
    )
    release_gpu_memory_v2(device)
    if device.type == "cuda" and torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats(device)

    model, ckpt_meta = load_frozen_swin_unetr_best_checkpoint_v2(
        checkpoint_path=checkpoint_path,
        config=config,
        device=device,
        expected_manifest_sha256=expected_manifest_sha,
        enforce_reference_identity=enforce_reference_identity,
        strict_monai_pin=strict_monai_pin,
    )
    weights_before = ckpt_meta["weights_sha256"]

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
        seed=SWIN_UNETR_DEFAULT_SEED,
        case_dicts_override=val_case_dicts_override,
        allow_synthetic_override=allow_synthetic_override,
    )
    sw_cfg = config.sliding_window_config(device)

    identity_checks: List[Dict[str, Any]] = []
    identity_times: List[float] = []
    tta8_times: List[float] = []
    probed_cases: List[str] = []

    for idx, batch in enumerate(val_loader):
        if idx >= int(config.preflight_n_scans):
            break
        if batch["partition"][0] != "val":
            raise ValueError(f"Forbidden partition in preflight batch: {batch['partition'][0]!r}.")
        cid = str(batch["case_id"][0])
        pid = str(batch["patient_id"][0])
        record = batch["record"][0]
        pp_img = batch["image"]
        pp_lbl = batch["label"]
        probed_cases.append(cid)

        # 1. Identity-only view
        if device.type == "cuda" and torch.cuda.is_available():
            torch.cuda.synchronize(device)
        t_id0 = time.perf_counter()
        id_res = mirror_tta_sliding_window_infer_v2(
            model, pp_img, sw_config=sw_cfg, device=device, mirror_axes=IDENTITY_ONLY_AXES_3D_V2
        )
        id_nii = restore_label_to_native_nifti(id_res["pred_labels_pp"], record)
        ref_nii = restore_label_to_native_nifti(pp_lbl[0].numpy().astype(LABEL_DTYPE_V2), record)
        if device.type == "cuda" and torch.cuda.is_available():
            torch.cuda.synchronize(device)
        identity_times.append(time.perf_counter() - t_id0)

        if baseline_preds_dir is not None:
            chk = compare_native_prediction_against_saved_baseline_v2(
                case_id=cid,
                patient_id=pid,
                identity_pred_nii=id_nii,
                ref_native_nii=ref_nii,
                baseline_pred_path=Path(baseline_preds_dir) / f"{cid}_pred.nii.gz",
            )
            identity_checks.append(chk)

        # 2. Full 8-view mirror TTA
        if device.type == "cuda" and torch.cuda.is_available():
            torch.cuda.synchronize(device)
        t_tta0 = time.perf_counter()
        tta_res = mirror_tta_sliding_window_infer_v2(
            model, pp_img, sw_config=sw_cfg, device=device, mirror_axes=config.mirror_axes
        )
        _ = restore_label_to_native_nifti(tta_res["pred_labels_pp"], record)
        if device.type == "cuda" and torch.cuda.is_available():
            torch.cuda.synchronize(device)
        tta8_times.append(time.perf_counter() - t_tta0)

    weights_after = _checkpoint_weights_fingerprint(model.state_dict())
    if weights_after != weights_before:
        raise RuntimeError("Model weights mutated during inference preflight!")

    if device.type == "cuda" and torch.cuda.is_available():
        peak_alloc_mb: Optional[float] = round(torch.cuda.max_memory_allocated(device) / (1024**2), 2)
        peak_res_mb: Optional[float] = round(torch.cuda.max_memory_reserved(device) / (1024**2), 2)
        gpu_total_mb: Optional[float] = round(torch.cuda.get_device_properties(device).total_memory / (1024**2), 2)
        gpu_name = torch.cuda.get_device_name(device)
    else:
        peak_alloc_mb = None
        peak_res_mb = None
        gpu_total_mb = None
        gpu_name = "cpu"

    del model
    post_mem = release_gpu_memory_v2(device)

    mean_id_sec = float(np.mean(identity_times))
    mean_tta8_sec = float(np.mean(tta8_times))
    est_41_min = round((41.0 * mean_tta8_sec) / 60.0, 2)

    any_unexpected_id_diff = any(c["unexpected_difference_flagged"] for c in identity_checks)
    report: Dict[str, Any] = {
        "preflight_version": SWIN_TTA_V2_VERSION,
        "preflight_executed": True,
        "status": "PASS_WITH_IDENTITY_WARNING" if any_unexpected_id_diff else "PASS",
        "outer_test_locked": True,
        "device": str(device),
        "gpu_name": gpu_name,
        "gpu_total_mb": gpu_total_mb,
        "checkpoint_metadata": ckpt_meta,
        "weights_unchanged_verified": True,
        "measured_2scan_preflight": {
            "n_scans_probed": len(probed_cases),
            "probed_case_ids": probed_cases,
            "identity_sec_per_scan_mean": round(mean_id_sec, 3),
            "tta8_sec_per_scan_mean": round(mean_tta8_sec, 3),
            "tta8_vs_identity_ratio": round(mean_tta8_sec / max(mean_id_sec, 1e-6), 2),
            "peak_allocated_mb": peak_alloc_mb,
            "peak_reserved_mb": peak_res_mb,
            "headroom_vs_gpu_total_mb": (
                round(gpu_total_mb - peak_res_mb, 2)
                if (gpu_total_mb is not None and peak_res_mb is not None)
                else None
            ),
            "post_cleanup_allocated_mb": post_mem["allocated_mb"],
            "post_cleanup_reserved_mb": post_mem["reserved_mb"],
        },
        "identity_path_vs_saved_baseline": {
            "checked": bool(baseline_preds_dir is not None),
            "n_scans_checked": len(identity_checks),
            "all_exact_voxel_match": all(c["exact_voxel_match"] for c in identity_checks) if identity_checks else None,
            "any_unexpected_difference": any_unexpected_id_diff,
            "min_voxel_agreement_rate": (
                min(c["voxel_agreement_rate"] for c in identity_checks) if identity_checks else None
            ),
            "max_abs_macro4_dice_diff": (
                max(c["abs_macro4_dice_diff"] for c in identity_checks) if identity_checks else None
            ),
            "per_scan": identity_checks,
        },
        "rough_41scan_estimate": {
            "is_guaranteed": False,
            "n_val_scans": 41,
            "est_41scan_tta8_minutes": est_41_min,
            "est_41scan_tta8_hours": round(est_41_min / 60.0, 2),
            "caveat": (
                "Rough extrapolation from 2 scans only — NOT guaranteed. Actual 41-scan runtime "
                "depends on volume bounding-box sizes (varying sliding-window counts), CPU I/O, "
                "and GPU clock throttling."
            ),
        },
        "preflight_wall_seconds": round(time.perf_counter() - t_total, 2),
    }
    _write_json_atomic(output_dir / "tta_preflight_2scan_report.json", report)
    return report


# ══════════════════════════════════════════════════════════════════════════════
# 4. PREDECLARED BASELINE VS. 8-VIEW MIRROR TTA COMPARISON
# ══════════════════════════════════════════════════════════════════════════════

def build_baseline_vs_tta_comparison_v2(
    *,
    baseline_eval: Mapping[str, Any],
    tta_eval: Mapping[str, Any],
) -> Dict[str, Any]:
    """
    Build the predeclared side-by-side comparison between fixed SwinUNETR
    baseline (1-view, no TTA) and 8-view mirror TTA on the exact same 41
    inner-validation scans, explicitly reporting BOTH improvements and regressions.
    """
    if int(baseline_eval["n_scans"]) != int(tta_eval["n_scans"]):
        raise ValueError(
            f"Scan count mismatch between baseline ({baseline_eval['n_scans']}) and TTA ({tta_eval['n_scans']})."
        )

    b_m4_all = float(baseline_eval["primary_macro_4"]["dice_all"]["patient_averaged"]["mean"])
    t_m4_all = float(tta_eval["primary_macro_4"]["dice_all"]["patient_averaged"]["mean"])
    b_m4_pres = float(baseline_eval["primary_macro_4"]["dice_present_ref"]["patient_averaged"]["mean"])
    t_m4_pres = float(tta_eval["primary_macro_4"]["dice_present_ref"]["patient_averaged"]["mean"])
    b_hd_def = float(baseline_eval["primary_macro_4"]["hd95_defined_mm"]["patient_averaged"]["mean"])
    t_hd_def = float(tta_eval["primary_macro_4"]["hd95_defined_mm"]["patient_averaged"]["mean"])
    b_hd_pen = float(baseline_eval["primary_macro_4"]["hd95_penalized_mm"]["patient_averaged"]["mean"])
    t_hd_pen = float(tta_eval["primary_macro_4"]["hd95_penalized_mm"]["patient_averaged"]["mean"])

    # Per-region comparison (Dice all/pres, defined-only HD95 with counts, penalized HD95, empty-ref FP)
    region_rows: Dict[str, Any] = {}
    for rname in ALL_REPORTED_REGIONS_V2:
        br = baseline_eval["per_region_metrics"][rname]
        tr = tta_eval["per_region_metrics"][rname]
        b_da = float(br["dice_all_patient_avg"]["mean"])
        t_da = float(tr["dice_all_patient_avg"]["mean"])
        b_dp = float(br["dice_present_ref_patient_avg"]["mean"])
        t_dp = float(tr["dice_present_ref_patient_avg"]["mean"])
        b_hd = br["defined_only_hd95_mm"]["patient_averaged"]["mean"]
        t_hd = tr["defined_only_hd95_mm"]["patient_averaged"]["mean"]
        b_hp = float(br["penalized_hd95_mm"]["patient_averaged"]["mean"])
        t_hp = float(tr["penalized_hd95_mm"]["patient_averaged"]["mean"])
        b_fp = int(baseline_eval["empty_reference_fp_audit"][rname]["total_fp_voxels_on_empty_ref"])
        t_fp = int(tta_eval["empty_reference_fp_audit"][rname]["total_fp_voxels_on_empty_ref"])
        b_fp_sc = int(baseline_eval["empty_reference_fp_audit"][rname]["n_fp_empty_ref_scans"])
        t_fp_sc = int(tta_eval["empty_reference_fp_audit"][rname]["n_fp_empty_ref_scans"])

        region_rows[rname] = {
            "dice_all_baseline": round(b_da, 6),
            "dice_all_tta8": round(t_da, 6),
            "dice_all_delta": round(t_da - b_da, 6),
            "dice_present_ref_baseline": round(b_dp, 6),
            "dice_present_ref_tta8": round(t_dp, 6),
            "dice_present_ref_delta": round(t_dp - b_dp, 6),
            "defined_only_hd95_baseline_mm": None if b_hd is None else round(float(b_hd), 3),
            "defined_only_hd95_baseline_counts": {
                "n_scans": int(br["defined_only_hd95_mm"]["n_scans_contributing"]),
                "n_patients": int(br["defined_only_hd95_mm"]["n_patients_contributing"]),
                "n_excluded_fn": int(br["defined_only_hd95_mm"]["n_excluded_fn_empty_pred"]),
                "n_excluded_fp": int(br["defined_only_hd95_mm"]["n_excluded_fp_empty_ref"]),
            },
            "defined_only_hd95_tta8_mm": None if t_hd is None else round(float(t_hd), 3),
            "defined_only_hd95_tta8_counts": {
                "n_scans": int(tr["defined_only_hd95_mm"]["n_scans_contributing"]),
                "n_patients": int(tr["defined_only_hd95_mm"]["n_patients_contributing"]),
                "n_excluded_fn": int(tr["defined_only_hd95_mm"]["n_excluded_fn_empty_pred"]),
                "n_excluded_fp": int(tr["defined_only_hd95_mm"]["n_excluded_fp_empty_ref"]),
            },
            "penalized_hd95_baseline_mm": round(b_hp, 3),
            "penalized_hd95_tta8_mm": round(t_hp, 3),
            "penalized_hd95_delta_mm": round(t_hp - b_hp, 3),
            "empty_ref_fp_baseline_voxels": b_fp,
            "empty_ref_fp_baseline_scans": b_fp_sc,
            "empty_ref_fp_tta8_voxels": t_fp,
            "empty_ref_fp_tta8_scans": t_fp_sc,
            "empty_ref_fp_delta_voxels": t_fp - b_fp,
        }

    # ET & NETC spatial overlap / disjoint / misses comparison
    b_et = baseline_eval["et_and_netc_miss_audit"]["ET"]
    t_et = tta_eval["et_and_netc_miss_audit"]["ET"]
    b_nc = baseline_eval["et_and_netc_miss_audit"]["NETC"]
    t_nc = tta_eval["et_and_netc_miss_audit"]["NETC"]

    # Patient-level comparison (explicitly counts improvements vs regressions)
    b_pts = {r["patient_id"]: r for r in baseline_eval["patient_level_results"]}
    t_pts = {r["patient_id"]: r for r in tta_eval["patient_level_results"]}
    patient_rows: List[Dict[str, Any]] = []
    n_pt_imp = 0
    n_pt_reg = 0
    n_pt_tie = 0
    for pid in sorted(b_pts):
        ba = float(b_pts[pid]["primary_macro_4_dice_all_mean"])
        ta = float(t_pts[pid]["primary_macro_4_dice_all_mean"])
        da = ta - ba
        if da > 1e-6:
            n_pt_imp += 1
        elif da < -1e-6:
            n_pt_reg += 1
        else:
            n_pt_tie += 1
        bp = b_pts[pid]["primary_macro_4_dice_present_ref_mean"]
        tp = t_pts[pid]["primary_macro_4_dice_present_ref_mean"]
        patient_rows.append(
            {
                "patient_id": pid,
                "n_scans": int(b_pts[pid]["n_scans"]),
                "macro4_all_baseline": round(ba, 6),
                "macro4_all_tta8": round(ta, 6),
                "macro4_all_delta": round(da, 6),
                "macro4_pres_baseline": None if bp is None else round(float(bp), 6),
                "macro4_pres_tta8": None if tp is None else round(float(tp), 6),
                "macro4_pres_delta": None if (bp is None or tp is None) else round(float(tp) - float(bp), 6),
                "et_fn_baseline": int(b_pts[pid]["et_empty_pred_fn_scans"]),
                "et_fn_tta8": int(t_pts[pid]["et_empty_pred_fn_scans"]),
                "netc_fn_baseline": int(b_pts[pid]["netc_empty_pred_fn_scans"]),
                "netc_fn_tta8": int(t_pts[pid]["netc_empty_pred_fn_scans"]),
            }
        )

    # Scan-level improvements & regressions
    b_cases = {c["case_id"]: c for c in baseline_eval["case_results"]}
    t_cases = {c["case_id"]: c for c in tta_eval["case_results"]}
    scan_deltas: List[Dict[str, Any]] = []
    for cid in sorted(b_cases):
        bd = float(b_cases[cid]["primary_macro_4"]["dice_all"])
        td = float(t_cases[cid]["primary_macro_4"]["dice_all"])
        scan_deltas.append(
            {
                "case_id": cid,
                "patient_id": str(b_cases[cid]["patient_id"]),
                "baseline_macro4_all": round(bd, 6),
                "tta8_macro4_all": round(td, 6),
                "delta": round(td - bd, 6),
            }
        )
    scan_deltas_sorted = sorted(scan_deltas, key=lambda r: (r["delta"], r["case_id"]))

    return {
        "comparison_version": SWIN_TTA_V2_VERSION,
        "outer_test_locked": True,
        "n_patients": int(tta_eval["n_patients"]),
        "n_scans": int(tta_eval["n_scans"]),
        "scientific_caveat": (
            "Single-variable, single-seed Fold 0 inner-validation comparison on frozen best.pt "
            "(ep 28 / 3,304 updates). Mirror TTA is NOT guaranteed to improve every metric or patient; "
            "both improvements and regressions are reported."
        ),
        "headline_macro_4": {
            "dice_all_baseline": round(b_m4_all, 6),
            "dice_all_tta8": round(t_m4_all, 6),
            "dice_all_delta": round(t_m4_all - b_m4_all, 6),
            "dice_present_ref_baseline": round(b_m4_pres, 6),
            "dice_present_ref_tta8": round(t_m4_pres, 6),
            "dice_present_ref_delta": round(t_m4_pres - b_m4_pres, 6),
            "defined_only_hd95_baseline_mm": round(b_hd_def, 3),
            "defined_only_hd95_tta8_mm": round(t_hd_def, 3),
            "defined_only_hd95_delta_mm": round(t_hd_def - b_hd_def, 3),
            "penalized_hd95_baseline_mm": round(b_hd_pen, 3),
            "penalized_hd95_tta8_mm": round(t_hd_pen, 3),
            "penalized_hd95_delta_mm": round(t_hd_pen - b_hd_pen, 3),
        },
        "per_region_comparison": region_rows,
        "et_and_netc_overlap_and_misses": {
            "ET": {
                "baseline_overlap_disjoint_fn": [
                    int(b_et["n_spatial_overlap_scans"]),
                    int(b_et["n_disjoint_nonempty_pred_scans"]),
                    int(b_et["n_empty_pred_fn_scans"]),
                ],
                "tta8_overlap_disjoint_fn": [
                    int(t_et["n_spatial_overlap_scans"]),
                    int(t_et["n_disjoint_nonempty_pred_scans"]),
                    int(t_et["n_empty_pred_fn_scans"]),
                ],
            },
            "NETC": {
                "baseline_overlap_disjoint_fn": [
                    int(b_nc["n_spatial_overlap_scans"]),
                    int(b_nc["n_disjoint_nonempty_pred_scans"]),
                    int(b_nc["n_empty_pred_fn_scans"]),
                ],
                "tta8_overlap_disjoint_fn": [
                    int(t_nc["n_spatial_overlap_scans"]),
                    int(t_nc["n_disjoint_nonempty_pred_scans"]),
                    int(t_nc["n_empty_pred_fn_scans"]),
                ],
            },
        },
        "all_four_zero_mri_fg": {
            "baseline_voxels": int(baseline_eval["all_four_zero_mri_audit"]["total_pred_fg_voxels_on_all4zero_mri"]),
            "tta8_voxels": int(tta_eval["all_four_zero_mri_audit"]["total_pred_fg_voxels_on_all4zero_mri"]),
            "delta_voxels": (
                int(tta_eval["all_four_zero_mri_audit"]["total_pred_fg_voxels_on_all4zero_mri"])
                - int(baseline_eval["all_four_zero_mri_audit"]["total_pred_fg_voxels_on_all4zero_mri"])
            ),
        },
        "patient_level_comparison": {
            "n_patients_improved_macro4_all": n_pt_imp,
            "n_patients_regressed_macro4_all": n_pt_reg,
            "n_patients_unchanged_macro4_all": n_pt_tie,
            "rows": patient_rows,
        },
        "scan_level_extremes": {
            "n_scans_improved": sum(1 for r in scan_deltas if r["delta"] > 1e-6),
            "n_scans_regressed": sum(1 for r in scan_deltas if r["delta"] < -1e-6),
            "n_scans_unchanged": sum(1 for r in scan_deltas if abs(r["delta"]) <= 1e-6),
            "top_5_regressions": scan_deltas_sorted[:5],
            "top_5_improvements": list(reversed(scan_deltas_sorted[-5:])),
        },
        "runtime_and_memory": {
            "baseline_eval_seconds": baseline_eval.get("eval_seconds"),
            "tta8_eval_seconds": tta_eval.get("eval_seconds"),
            "baseline_peak_allocated_mb": baseline_eval.get("peak_allocated_mb"),
            "tta8_peak_allocated_mb": tta_eval.get("peak_allocated_mb"),
            "tta8_peak_reserved_mb": tta_eval.get("peak_reserved_mb"),
        },
    }


# ══════════════════════════════════════════════════════════════════════════════
# 5. FULL 41-SCAN OPT-IN MIRROR TTA EVALUATION RUNNER
# ══════════════════════════════════════════════════════════════════════════════

def run_swin_unetr_mirror_tta_eval_v2(
    *,
    config: SwinUNETRMirrorTTAConfigV2,
    checkpoint_path: Path,
    data_dir: Path,
    cache_dir: Path,
    output_dir: Path,
    device: torch.device,
    baseline_eval_json_path: Optional[Path] = None,
    baseline_preds_dir: Optional[Path] = None,
    verify_identity_first_n_scans: int = 2,
    manifest_path: Path = DEFAULT_MANIFEST_PATH,
    save_predictions: bool = True,
    enforce_reference_identity: bool = True,
    strict_monai_pin: bool = False,
    val_case_dicts_override: Optional[Sequence[Mapping[str, Any]]] = None,
    allow_synthetic_override: bool = False,
) -> Dict[str, Any]:
    """
    Execute the full 41-scan inner-validation 8-view mirror TTA evaluation on
    the frozen SwinUNETR ``best.pt`` checkpoint, saving native predictions and
    the predeclared Baseline vs. TTA comparison into an isolated ``output_dir``.

    Honors ``config.run_full_eval=False`` strictly.
    """
    if not config.run_full_eval:
        return {
            "full_eval_executed": False,
            "reason": "SwinUNETRMirrorTTAConfigV2.run_full_eval is False (explicit opt-in required).",
            "config": config.to_dict(),
        }

    t0 = time.perf_counter()
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    preds_dir = (output_dir / "native_preds_tta8") if save_predictions else None
    if preds_dir is not None:
        preds_dir.mkdir(parents=True, exist_ok=True)

    expected_manifest_sha = (
        "0" * 64
        if allow_synthetic_override
        else load_verified_manifest_v2(manifest_path)["manifest_structure_sha256"]
    )
    release_gpu_memory_v2(device)
    if device.type == "cuda" and torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats(device)

    model, ckpt_meta = load_frozen_swin_unetr_best_checkpoint_v2(
        checkpoint_path=checkpoint_path,
        config=config,
        device=device,
        expected_manifest_sha256=expected_manifest_sha,
        enforce_reference_identity=enforce_reference_identity,
        strict_monai_pin=strict_monai_pin,
    )
    weights_before = ckpt_meta["weights_sha256"]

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
        seed=SWIN_UNETR_DEFAULT_SEED,
        case_dicts_override=val_case_dicts_override,
        allow_synthetic_override=allow_synthetic_override,
    )
    sw_cfg = config.sliding_window_config(device)

    case_results: List[Dict[str, Any]] = []
    all4zero_rows: List[Dict[str, Any]] = []
    identity_verification_rows: List[Dict[str, Any]] = []
    per_scan_seconds: List[float] = []

    for idx, batch in enumerate(val_loader):
        if batch["partition"][0] != "val":
            raise ValueError(f"Validation batch has forbidden partition={batch['partition'][0]!r}; expected 'val'.")
        cid = str(batch["case_id"][0])
        pid = str(batch["patient_id"][0])
        record = batch["record"][0]
        pp_img = batch["image"]
        pp_lbl = batch["label"]

        ref_native_nii = restore_label_to_native_nifti(pp_lbl[0].numpy().astype(LABEL_DTYPE_V2), record)
        ref_native = np.asarray(ref_native_nii.dataobj).astype(LABEL_DTYPE_V2, copy=False)

        # Optional identity-only verification against saved baseline predictions
        if baseline_preds_dir is not None and idx < int(verify_identity_first_n_scans):
            id_res = mirror_tta_sliding_window_infer_v2(
                model, pp_img, sw_config=sw_cfg, device=device, mirror_axes=IDENTITY_ONLY_AXES_3D_V2
            )
            id_nii = restore_label_to_native_nifti(id_res["pred_labels_pp"], record)
            identity_verification_rows.append(
                compare_native_prediction_against_saved_baseline_v2(
                    case_id=cid,
                    patient_id=pid,
                    identity_pred_nii=id_nii,
                    ref_native_nii=ref_native_nii,
                    baseline_pred_path=Path(baseline_preds_dir) / f"{cid}_pred.nii.gz",
                )
            )

        t_sc = time.perf_counter()
        tta_res = mirror_tta_sliding_window_infer_v2(
            model, pp_img, sw_config=sw_cfg, device=device, mirror_axes=config.mirror_axes
        )
        pred_native_nii = restore_label_to_native_nifti(tta_res["pred_labels_pp"], record)
        pred_native = np.asarray(pred_native_nii.dataobj).astype(LABEL_DTYPE_V2, copy=False)
        spacing = tuple(float(z) for z in pred_native_nii.header.get_zooms()[:3])
        if device.type == "cuda" and torch.cuda.is_available():
            torch.cuda.synchronize(device)
        per_scan_seconds.append(round(time.perf_counter() - t_sc, 3))

        if preds_dir is not None:
            nib.save(pred_native_nii, str(preds_dir / f"{cid}_pred.nii.gz"))

        cr = evaluate_case_v2(
            pred_native,
            ref_native,
            case_id=cid,
            patient_id=pid,
            spacing_mm=spacing,
        )
        case_results.append(cr)

        # All-4-zero raw native MRI foreground audit (same exact path as baseline)
        cpaths = resolve_case_paths_v2(Path(data_dir) / cid, cid, require_label=False)
        nonzero_any = np.zeros(pred_native.shape, dtype=np.bool_)
        for mod in MODALITY_ORDER_V2:
            nonzero_any |= np.asarray(nib.load(str(cpaths[mod])).dataobj) != 0
        all4zero_mask = ~nonzero_any
        all4zero_rows.append(
            {
                "case_id": cid,
                "patient_id": pid,
                "all_four_zero_mri_voxels": int(np.count_nonzero(all4zero_mask)),
                "pred_fg_on_all_four_zero_mri_voxels": int(np.count_nonzero((pred_native > 0) & all4zero_mask)),
            }
        )

    weights_after = _checkpoint_weights_fingerprint(model.state_dict())
    if weights_after != weights_before:
        raise RuntimeError("Model weights mutated during full mirror TTA evaluation!")

    if device.type == "cuda" and torch.cuda.is_available():
        torch.cuda.synchronize(device)
        peak_alloc_mb: Optional[float] = round(torch.cuda.max_memory_allocated(device) / (1024**2), 2)
        peak_res_mb: Optional[float] = round(torch.cuda.max_memory_reserved(device) / (1024**2), 2)
    else:
        peak_alloc_mb = None
        peak_res_mb = None

    del model
    release_gpu_memory_v2(device)

    eval_seconds = time.perf_counter() - t0
    tta_eval = _summarize_swin_unetr_native_results_v2(
        case_results=case_results,
        all_four_zero_audit_rows=all4zero_rows,
        n_bootstrap=config.val_n_bootstrap,
        seed=config.eval_seed,
        checkpoint_role="best_mirror_tta8",
        checkpoint_path=Path(checkpoint_path),
        checkpoint_epoch=ckpt_meta["epoch_zero_based"],
        weights_sha256=weights_before,
        eval_seconds=eval_seconds,
        peak_alloc_mb=peak_alloc_mb,
        peak_res_mb=peak_res_mb,
    )
    tta_eval["tta_config"] = config.to_dict()
    tta_eval["checkpoint_metadata"] = ckpt_meta
    tta_eval["weights_unchanged_verified"] = True
    tta_eval["per_scan_seconds_mean"] = round(float(np.mean(per_scan_seconds)), 3)
    tta_eval["per_scan_seconds_median"] = round(float(np.median(per_scan_seconds)), 3)
    tta_eval["identity_path_verification"] = identity_verification_rows
    tta_eval["code_provenance"] = get_git_provenance_v2()
    tta_eval["completed_at_utc"] = datetime.now(timezone.utc).isoformat()
    _write_json_atomic(output_dir / "native_val_eval_best_mirror_tta8.json", tta_eval)

    comparison: Optional[Dict[str, Any]] = None
    if baseline_eval_json_path is not None:
        base_eval = json.loads(Path(baseline_eval_json_path).read_text(encoding="utf-8"))
        comparison = build_baseline_vs_tta_comparison_v2(baseline_eval=base_eval, tta_eval=tta_eval)
        _write_json_atomic(output_dir / "baseline_vs_tta8_comparison.json", comparison)

    return {
        "full_eval_executed": True,
        "output_dir": str(output_dir),
        "outer_test_locked": True,
        "weights_unchanged_verified": True,
        "n_scans_evaluated": len(case_results),
        "eval_seconds": round(eval_seconds, 2),
        "peak_allocated_mb": peak_alloc_mb,
        "peak_reserved_mb": peak_res_mb,
        "tta_selection_score_macro4_all": tta_eval["selection_score"],
        "tta_eval_path": str(output_dir / "native_val_eval_best_mirror_tta8.json"),
        "comparison_path": str(output_dir / "baseline_vs_tta8_comparison.json") if comparison is not None else None,
        "tta_eval": tta_eval,
        "comparison": comparison,
    }


__all__ = [
    "IDENTITY_ONLY_AXES_3D_V2",
    "MIRROR_TTA_AXES_3D_V2",
    "SWIN_TTA_BASELINE_MACRO4_ALL_DICE",
    "SWIN_TTA_BASELINE_MACRO4_PRES_DICE",
    "SWIN_TTA_DEFAULT_OUTPUT_SUBDIR",
    "SWIN_TTA_DEFAULT_RUN_ID",
    "SWIN_TTA_EXPECTED_BEST_CKPT_SHA256",
    "SWIN_TTA_EXPECTED_BEST_WEIGHTS_SHA256",
    "SWIN_TTA_FIXED_EPOCH_ONE_BASED",
    "SWIN_TTA_FIXED_EPOCH_ZERO_BASED",
    "SWIN_TTA_FIXED_UPDATES",
    "SWIN_TTA_V2_VERSION",
    "SwinUNETRMirrorTTAConfigV2",
    "build_baseline_vs_tta_comparison_v2",
    "compare_native_prediction_against_saved_baseline_v2",
    "load_frozen_swin_unetr_best_checkpoint_v2",
    "mirror_tta_sliding_window_infer_v2",
    "run_swin_unetr_mirror_tta_eval_v2",
    "run_swin_unetr_tta_preflight_2scan_v2",
]
