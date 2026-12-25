"""
CranioVision — Bounded Fold 0 Inner-Validation Feasibility Study for Corrected
5-Class Scratch SwinUNETR Grad-CAM (v2).

Scope & Scientific Boundaries
-----------------------------
- Target model ONLY: frozen 5-class scratch SwinUNETR (``swin_unetr_f48``,
  ``monai==1.5.2``, ``62,192,039`` parameters, epoch 27 ``best.pt``).
- Partition lock: strictly Fold 0 inner-validation scans from
  ``data/splits/brats_gli_2024_5fold_patient_grouped_v1.json``. The 41-scan /
  8-patient outer-test partition is strictly locked and rejected by an explicit
  manifest guard.
- Predeclared acceptance criteria: evaluates C1–C8 from
  ``research/training/GRADCAM_MULTIMODEL_ACCEPTANCE_CRITERIA.md`` across the
  exact 5-case / 15-evaluation panel (12 predicted-present + 3 predicted-absent)
  using SwinUNETR's OWN saved Fold 0 inner-validation native predictions as fixed
  target support ``Omega_c``.
- Epistemic boundary: passing C1–C8 establishes technical sanity and sensitivity
  ONLY (supporting an opt-in, asynchronous, explicitly experimental viewer
  overlay); clinical validity, diagnostic utility, and external generalization
  remain open.
"""
from __future__ import annotations

import argparse
import copy
import gc
import hashlib
import json
import math
import os
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..data.labels_v2 import CLASS_CODES_V2, LABEL_DEFINITIONS_V2, NUM_CLASSES_V2
from ..data.patient_splits import DEFAULT_MANIFEST_PATH
from ..data.preprocessing_v2 import (
    DEFAULT_PREPROCESS_CONFIG_V2,
    LABEL_DTYPE_V2,
    load_case_v2,
    load_verified_manifest_v2,
    preprocess_loaded_case,
    resolve_case_paths_v2,
    restore_label_to_native_nifti,
)
from ..inference.gradcam_swin_v2 import (
    DEFAULT_SWIN_TARGET_LAYER_V2,
    SWIN_DECODER1_CONV_BLOCK_V2,
    SWIN_DRY_RUN_CANDIDATE_LAYERS_V2,
    SWIN_EXPECTED_CHECKPOINT_SHA256,
    SWIN_TARGET_LAYER_SELECTION_RATIONALE_V2,
    align_native_prediction_to_preprocessed_v2,
    default_swin_gradcam_config_v2,
    load_frozen_swin_unetr_v2,
    load_saved_swin_prediction_nifti_v2,
    run_swin_target_layer_dry_run_v2,
)
from ..inference.gradcam_v2 import (
    GradCAMConfigV2,
    _compute_patch_gradcam_v2,
    _pad_volume_for_roi_v2,
    compute_gradcam_for_preprocessed_volume_v2,
    resolve_target_layer_v2,
    restore_float_volume_to_native_v2,
)
from ..inference.sliding_window_v2 import (
    SlidingWindowConfigV2,
    compute_window_starts_1d,
    make_blend_weight_3d,
)
from .gradcam_feasibility_v2 import (
    ADEBAYO_RANDOMIZATION_SEED_V2,
    DELETION_FRACTIONS_V2,
    FEASIBILITY_CASE_SPECS_V2,
    RANDOM_DELETION_SEEDS_V2,
    compute_concentration_ratio_v2,
    compute_map_correlations_v2,
    compute_peak_displacement_mm_v2,
    compute_signal_background_ratio_v2,
    save_native_gradcam_overlay_png_v2,
)

GRADCAM_SWIN_FEASIBILITY_V2_VERSION = "cranovision_gradcam_swin_feasibility_v2.0.0"

# Predeclared C8 asynchronous workstation CPU thresholds
ASYNC_CPU_MEDIAN_LIMIT_SECONDS_V2: float = 120.0
ASYNC_CPU_MAX_LIMIT_SECONDS_V2: float = 180.0

_REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_RAW_DATA_DIR = Path(
    os.getenv("CRANIOVISION_DATA_DIR", str(_REPO_ROOT / "data" / "raw" / "BraTS2024_small_dataset"))
)
DEFAULT_SWIN_CHECKPOINT_PATH = Path(
    os.getenv(
        "CRANIOVISION_SWIN_CHECKPOINT",
        str(_REPO_ROOT / "outputs" / "swin_unetr_latest_review" / "outputs" / "swin_unetr_fold0_baseline" / "checkpoints" / "best.pt"),
    )
)
DEFAULT_SWIN_PREDICTIONS_DIR = Path(
    os.getenv(
        "CRANIOVISION_SWIN_PREDICTIONS_DIR",
        str(_REPO_ROOT / "outputs" / "swin_unetr_latest_review" / "outputs" / "swin_unetr_fold0_baseline" / "native_preds_best"),
    )
)
DEFAULT_SWIN_OUTPUT_DIR = _REPO_ROOT / "outputs" / "gradcam_swin_feasibility"


def _is_cuda_oom(exc: BaseException) -> bool:
    if isinstance(exc, torch.cuda.OutOfMemoryError):
        return True
    msg = str(exc).lower()
    return "out of memory" in msg or "cuda error" in msg


def _select_uncontested_device_v2(
    requested_device: torch.device,
    *,
    min_free_vram_mb: float = 3100.0,
    context: str = "",
) -> torch.device:
    """
    Use CUDA only when sufficient uncontested VRAM is available (avoiding
    4 GB WDDM shared-memory thrashing when another process occupies the GPU).
    """
    if requested_device.type != "cuda" or not torch.cuda.is_available():
        return torch.device("cpu")
    try:
        torch.cuda.empty_cache()
        free_b, total_b = torch.cuda.mem_get_info()
        free_mb = free_b / (1024.0**2)
        if free_mb >= float(min_free_vram_mb):
            return requested_device
        tag = f" ({context})" if context else ""
        print(
            f"     [vram-guard]{tag} Free VRAM {free_mb:.0f}/{total_b/(1024.0**2):.0f} MB "
            f"< {min_free_vram_mb:.0f} MB; running on CPU to avoid WDDM thrashing.",
            flush=True,
        )
        return torch.device("cpu")
    except Exception:
        return torch.device("cpu")


def compute_model_param_sha256_v2(model: nn.Module) -> str:
    """Deterministic SHA-256 over all model parameter bytes."""
    h = hashlib.sha256()
    for p in model.parameters():
        h.update(p.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


# ══════════════════════════════════════════════════════════════════════════════
# ADEBAYO CASCADING PARAMETER RANDOMIZATION FOR SWINUNETR (FIXED SUPPORT)
# ══════════════════════════════════════════════════════════════════════════════

def build_swin_cascading_randomized_model_v2(
    trained_model: nn.Module,
    *,
    level: str = "full_model_cascade",
    seed: int = ADEBAYO_RANDOMIZATION_SEED_V2,
) -> Tuple[nn.Module, Dict[str, Any]]:
    """
    Create a deep-copied SwinUNETR with deterministic Adebayo-style top-down
    cascading parameter randomization. Never mutates ``trained_model``.

    Supported levels:
      - ``"top_decoder_cascade"``: randomizes ``out.*`` and ``decoder1.*``.
      - ``"full_model_cascade"``: cascades top-down through every parameter-bearing
        module across the CNN decoder, CNN encoder, and SwinViT transformer
        (``Conv3d``, ``ConvTranspose3d``, ``Linear``, ``LayerNorm``, affine
        ``InstanceNorm3d``, and ``relative_position_bias_table``), randomizing
        100% of learnable parameters.
    """
    if level not in ("top_decoder_cascade", "full_model_cascade"):
        raise ValueError(f"Unsupported randomization level {level!r}.")

    rand_model = copy.deepcopy(trained_model).cpu()
    gen = torch.Generator(device="cpu").manual_seed(int(seed))

    top_prefixes = ("out", "decoder1")
    named_mods = list(rand_model.named_modules())
    randomized_modules: List[str] = []
    randomized_param_ids: set[int] = set()
    randomized_param_count = 0

    with torch.no_grad():
        for name, mod in reversed(named_mods):
            if not name:
                continue
            if level == "top_decoder_cascade" and not any(
                name == p or name.startswith(p + ".") for p in top_prefixes
            ):
                continue

            touched = False
            if isinstance(mod, (nn.Conv3d, nn.ConvTranspose3d)):
                fan_in = mod.weight.shape[1] * int(np.prod(mod.weight.shape[2:]))
                std = math.sqrt(2.0 / max(fan_in, 1))
                mod.weight.copy_(
                    torch.randn(mod.weight.shape, generator=gen, dtype=mod.weight.dtype) * std
                )
                randomized_param_ids.add(id(mod.weight))
                randomized_param_count += int(mod.weight.numel())
                if mod.bias is not None:
                    mod.bias.copy_(
                        torch.randn(mod.bias.shape, generator=gen, dtype=mod.bias.dtype) * 0.05
                    )
                    randomized_param_ids.add(id(mod.bias))
                    randomized_param_count += int(mod.bias.numel())
                touched = True
            elif isinstance(mod, nn.Linear):
                fan_in = mod.weight.shape[1]
                std = math.sqrt(2.0 / max(fan_in, 1))
                mod.weight.copy_(
                    torch.randn(mod.weight.shape, generator=gen, dtype=mod.weight.dtype) * std
                )
                randomized_param_ids.add(id(mod.weight))
                randomized_param_count += int(mod.weight.numel())
                if mod.bias is not None:
                    mod.bias.copy_(
                        torch.randn(mod.bias.shape, generator=gen, dtype=mod.bias.dtype) * 0.05
                    )
                    randomized_param_ids.add(id(mod.bias))
                    randomized_param_count += int(mod.bias.numel())
                touched = True
            elif isinstance(mod, nn.LayerNorm):
                if mod.weight is not None:
                    mod.weight.copy_(
                        1.0 + 0.1 * torch.randn(mod.weight.shape, generator=gen, dtype=mod.weight.dtype)
                    )
                    randomized_param_ids.add(id(mod.weight))
                    randomized_param_count += int(mod.weight.numel())
                if mod.bias is not None:
                    mod.bias.copy_(
                        0.1 * torch.randn(mod.bias.shape, generator=gen, dtype=mod.bias.dtype)
                    )
                    randomized_param_ids.add(id(mod.bias))
                    randomized_param_count += int(mod.bias.numel())
                touched = True
            elif isinstance(mod, nn.InstanceNorm3d) and getattr(mod, "affine", False):
                if mod.weight is not None:
                    mod.weight.copy_(
                        1.0 + 0.1 * torch.randn(mod.weight.shape, generator=gen, dtype=mod.weight.dtype)
                    )
                    randomized_param_ids.add(id(mod.weight))
                    randomized_param_count += int(mod.weight.numel())
                if mod.bias is not None:
                    mod.bias.copy_(
                        0.1 * torch.randn(mod.bias.shape, generator=gen, dtype=mod.bias.dtype)
                    )
                    randomized_param_ids.add(id(mod.bias))
                    randomized_param_count += int(mod.bias.numel())
                touched = True

            # Direct custom parameters (e.g., WindowAttention.relative_position_bias_table)
            for pname, param in mod.named_parameters(recurse=False):
                if id(param) not in randomized_param_ids:
                    param.copy_(
                        torch.randn(param.shape, generator=gen, dtype=param.dtype) * 0.02
                    )
                    randomized_param_ids.add(id(param))
                    randomized_param_count += int(param.numel())
                    touched = True

            if touched:
                randomized_modules.append(name)

    total_params = sum(int(p.numel()) for p in rand_model.parameters())
    rand_model.eval()
    meta = {
        "level": level,
        "seed": int(seed),
        "n_randomized_modules": len(randomized_modules),
        "randomized_modules": randomized_modules,
        "randomized_param_count": int(randomized_param_count),
        "total_param_count": int(total_params),
        "randomized_param_fraction": round(randomized_param_count / max(total_params, 1), 6),
    }
    return rand_model, meta


def compute_swin_gradcam_vram_safe_v2(
    model_cpu: nn.Module,
    image_pp: np.ndarray,
    foreground_mask_pp: np.ndarray,
    *,
    target_class: int,
    config: GradCAMConfigV2,
    fixed_target_support_pp: np.ndarray,
    aux_device: torch.device,
) -> Dict[str, Any]:
    """
    Compute exact Grad-CAM for auxiliary checks (Adebayo parameter randomization)
    with 4 GB VRAM safety on GTX 1650:
      - On CPU: calls ``compute_gradcam_for_preprocessed_volume_v2`` directly.
      - On CUDA for penultimate ``decoder1`` / ``decoder1.conv_block`` (which feeds
        exclusively into ``model.out``): runs ``no_grad()`` forward on CUDA to capture
        ``decoder1`` activation to CPU (avoiding GPU autograd OOM on 4 GB VRAM), then
        computes exact ``torch.autograd.grad`` through ``model.out`` on CPU. Falls
        back automatically to CPU ``compute_gradcam_for_preprocessed_volume_v2`` if
        CUDA OOMs or if another layer is requested.
    """
    eff_device = _select_uncontested_device_v2(aux_device, context="Adebayo")
    if (
        eff_device.type != "cuda"
        or config.target_layer_name not in (DEFAULT_SWIN_TARGET_LAYER_V2, SWIN_DECODER1_CONV_BLOCK_V2)
        or not hasattr(model_cpu, "out")
    ):
        return compute_gradcam_for_preprocessed_volume_v2(
            model_cpu,
            image_pp,
            foreground_mask_pp,
            target_class=target_class,
            config=config,
            fixed_target_support_pp=fixed_target_support_pp,
            device=torch.device("cpu"),
        )

    t0 = time.perf_counter()
    arr = torch.as_tensor(image_pp, dtype=torch.float32).unsqueeze(0)
    orig_spatial = tuple(int(s) for s in arr.shape[2:])
    fg_np = np.asarray(foreground_mask_pp, dtype=bool)
    sup = np.asarray(fixed_target_support_pp, dtype=bool)
    n_sup = int(np.count_nonzero(sup))
    if n_sup == 0:
        return compute_gradcam_for_preprocessed_volume_v2(
            model_cpu,
            image_pp,
            foreground_mask_pp,
            target_class=target_class,
            config=config,
            fixed_target_support_pp=fixed_target_support_pp,
            device=torch.device("cpu"),
        )

    roi = tuple(int(s) for s in config.sw_config.roi_size)
    vol, pad_before, pad_after = _pad_volume_for_roi_v2(arr, roi)
    work_spatial = tuple(int(s) for s in vol.shape[2:])
    if any(p > 0 for p in pad_before) or any(p > 0 for p in pad_after):
        sup_work = np.pad(
            sup,
            [(pad_before[0], pad_after[0]), (pad_before[1], pad_after[1]), (pad_before[2], pad_after[2])],
            mode="constant",
            constant_values=False,
        )
    else:
        sup_work = sup

    starts_x = compute_window_starts_1d(work_spatial[0], roi[0], config.sw_config.overlap)
    starts_y = compute_window_starts_1d(work_spatial[1], roi[1], config.sw_config.overlap)
    starts_z = compute_window_starts_1d(work_spatial[2], roi[2], config.sw_config.overlap)
    all_windows = [(sx, sy, sz) for sx in starts_x for sy in starts_y for sz in starts_z]
    active_windows = [
        (sx, sy, sz)
        for (sx, sy, sz) in all_windows
        if np.any(sup_work[sx:sx + roi[0], sy:sy + roi[1], sz:sz + roi[2]])
    ]
    blend_w_np = make_blend_weight_3d(
        roi,
        blend_mode=config.sw_config.blend_mode,
        sigma_scale=config.sw_config.sigma_scale,
        device=torch.device("cpu"),
    )[0, 0].numpy()

    acc_cam = np.zeros(work_spatial, dtype=np.float64)
    acc_weight = np.zeros(work_spatial, dtype=np.float64)
    active_mask_work = np.zeros(work_spatial, dtype=bool)
    all_patch_finite = True
    act_shape: Optional[List[int]] = None

    # Keep a CPU copy of the tiny 1x1x1 head (48->5, 245 params) for exact CPU autograd
    out_head_cpu = copy.deepcopy(model_cpu.out).cpu().eval()
    for p in out_head_cpu.parameters():
        p.requires_grad_(False)

    holder: Dict[str, torch.Tensor] = {}
    handle = None
    try:
        torch.cuda.empty_cache()
        model_gpu = model_cpu.to(aux_device)
        model_gpu.eval()
        target_layer_gpu = resolve_target_layer_v2(model_gpu, config.target_layer_name)

        def _cap_hook(_mod: nn.Module, _inp: Any, out: torch.Tensor) -> None:
            holder["act_cpu"] = out.detach().float().cpu()

        handle = target_layer_gpu.register_forward_hook(_cap_hook)

        for sx, sy, sz in active_windows:
            holder.clear()
            patch_gpu = vol[:, :, sx:sx + roi[0], sy:sy + roi[1], sz:sz + roi[2]].to(aux_device)
            with torch.no_grad():
                _ = model_gpu(patch_gpu)
            torch.cuda.synchronize(aux_device)
            del patch_gpu
            torch.cuda.empty_cache()

            act_cpu = holder.pop("act_cpu")
            if act_shape is None:
                act_shape = [int(s) for s in act_cpu.shape]
            sup_patch = torch.from_numpy(
                np.ascontiguousarray(sup_work[sx:sx + roi[0], sy:sy + roi[1], sz:sz + roi[2]])
            )
            act_req = act_cpu.detach().requires_grad_(True)
            with torch.set_grad_enabled(True):
                logits_cpu = out_head_cpu(act_req)
                score = logits_cpu[0, target_class][sup_patch].sum()
                grad_cpu = torch.autograd.grad(score, act_req, retain_graph=False, create_graph=False)[0].detach()

            if not (torch.isfinite(act_cpu).all().item() and torch.isfinite(grad_cpu).all().item()):
                all_patch_finite = False
            weights = grad_cpu.mean(dim=(2, 3, 4), keepdim=True)
            cam_low = F.relu((weights * act_cpu).sum(dim=1, keepdim=True))
            if tuple(cam_low.shape[2:]) != roi:
                cam_low = F.interpolate(cam_low, size=roi, mode="trilinear", align_corners=False)
            cam_p = cam_low[0, 0].numpy().astype(np.float32)
            if not np.all(np.isfinite(cam_p)):
                all_patch_finite = False

            acc_cam[sx:sx + roi[0], sy:sy + roi[1], sz:sz + roi[2]] += cam_p.astype(np.float64) * blend_w_np
            acc_weight[sx:sx + roi[0], sy:sy + roi[1], sz:sz + roi[2]] += blend_w_np
            active_mask_work[sx:sx + roi[0], sy:sy + roi[1], sz:sz + roi[2]] = True
            del act_cpu, act_req, logits_cpu, score, grad_cpu, weights, cam_low, cam_p
    except Exception as exc:
        if handle is not None:
            handle.remove()
            handle = None
        model_cpu.to("cpu")
        torch.cuda.empty_cache()
        gc.collect()
        if _is_cuda_oom(exc):
            print(f"     [vram-fallback] CUDA OOM in Adebayo Grad-CAM; falling back to CPU...", flush=True)
            return compute_gradcam_for_preprocessed_volume_v2(
                model_cpu,
                image_pp,
                foreground_mask_pp,
                target_class=target_class,
                config=config,
                fixed_target_support_pp=fixed_target_support_pp,
                device=torch.device("cpu"),
            )
        raise
    finally:
        if handle is not None:
            handle.remove()
        model_cpu.to("cpu")
        torch.cuda.empty_cache()
        gc.collect()

    blended_work = np.zeros(work_spatial, dtype=np.float32)
    covered = acc_weight > 0.0
    blended_work[covered] = (acc_cam[covered] / acc_weight[covered]).astype(np.float32)

    sl_unpad = (
        slice(pad_before[0], pad_before[0] + orig_spatial[0]),
        slice(pad_before[1], pad_before[1] + orig_spatial[1]),
        slice(pad_before[2], pad_before[2] + orig_spatial[2]),
    )
    cam_pp_raw = np.where(fg_np, blended_work[sl_unpad], 0.0).astype(np.float32)
    is_finite = bool(all_patch_finite and np.all(np.isfinite(cam_pp_raw)))
    raw_max = float(np.max(cam_pp_raw)) if (is_finite and cam_pp_raw.size) else float("nan")
    elapsed = round(time.perf_counter() - t0, 3)

    if (not is_finite) or (raw_max <= float(config.min_raw_max)):
        return {
            "status": "uninformative",
            "raw_max": 0.0 if not is_finite else raw_max,
            "all_finite": is_finite,
            "heatmap_pp": np.zeros(orig_spatial, dtype=np.float32),
            "activation_shape": act_shape,
            "eval_device": f"{aux_device}+cpu_head",
            "gradcam_only_runtime_seconds": elapsed,
        }

    cam_pp_norm = np.where(fg_np, np.clip(cam_pp_raw / raw_max, 0.0, 1.0), 0.0).astype(np.float32)
    return {
        "status": "ok",
        "raw_max": raw_max,
        "all_finite": True,
        "heatmap_pp": cam_pp_norm,
        "activation_shape": act_shape,
        "eval_device": f"{aux_device}+cpu_head",
        "gradcam_only_runtime_seconds": elapsed,
    }


# ══════════════════════════════════════════════════════════════════════════════
# VRAM-SAFE PERTURBATION DELETION WITH EXACT SHARED RANDOM BASELINE CACHE
# ══════════════════════════════════════════════════════════════════════════════

def _eval_windows_blended_logits_cpu_acc_v2(
    model_cpu: nn.Module,
    image_pp: np.ndarray,
    *,
    active_windows: Sequence[Sequence[int]],
    sw_config: SlidingWindowConfigV2,
    aux_device: torch.device,
    model_on_aux: Optional[nn.Module] = None,
) -> Tuple[np.ndarray, str]:
    """
    Run ``no_grad()`` FP32 forward passes over ``active_windows``, keeping the
    output accumulator strictly on CPU so peak GPU VRAM never exceeds a single
    ``128^3`` patch. Automatically falls back to CPU if CUDA OOM occurs.

    Returns ``(blended_logits_pp_np[5, D, H, W], actual_device_str)``.
    """
    arr = torch.from_numpy(np.ascontiguousarray(image_pp, dtype=np.float32)).unsqueeze(0)
    orig_spatial = tuple(int(s) for s in arr.shape[2:])
    roi = tuple(int(s) for s in sw_config.roi_size)
    vol, pad_before, _ = _pad_volume_for_roi_v2(arr, roi)
    work_spatial = tuple(int(s) for s in vol.shape[2:])

    blend_w_cpu = make_blend_weight_3d(
        roi,
        blend_mode=sw_config.blend_mode,
        sigma_scale=sw_config.sigma_scale,
        device=torch.device("cpu"),
    )
    acc_logits = torch.zeros((1, NUM_CLASSES_V2, *work_spatial), dtype=torch.float32)
    acc_weights = torch.zeros((1, 1, *work_spatial), dtype=torch.float32)

    cur_device = aux_device
    mdl = model_on_aux if (model_on_aux is not None and aux_device.type == "cuda") else model_cpu
    if cur_device.type == "cuda" and model_on_aux is None:
        try:
            torch.cuda.empty_cache()
            mdl = model_cpu.to(cur_device)
        except Exception as exc:
            if _is_cuda_oom(exc):
                model_cpu.to("cpu")
                torch.cuda.empty_cache()
                cur_device = torch.device("cpu")
                mdl = model_cpu
            else:
                raise

    mdl.eval()
    try:
        with torch.no_grad():
            for sx, sy, sz in active_windows:
                patch_cpu = vol[:, :, sx:sx + roi[0], sy:sy + roi[1], sz:sz + roi[2]]
                if cur_device.type == "cuda":
                    try:
                        patch_dev = patch_cpu.to(cur_device)
                        out_cpu = mdl(patch_dev).float().cpu()
                        torch.cuda.synchronize(cur_device)
                        del patch_dev
                        torch.cuda.empty_cache()
                    except Exception as exc:
                        if _is_cuda_oom(exc):
                            print(
                                "     [vram-fallback] CUDA OOM during perturbation forward; "
                                "switching remaining patches to CPU...",
                                flush=True,
                            )
                            model_cpu.to("cpu")
                            torch.cuda.empty_cache()
                            gc.collect()
                            cur_device = torch.device("cpu")
                            mdl = model_cpu
                            out_cpu = mdl(patch_cpu).float()
                        else:
                            raise
                else:
                    out_cpu = mdl(patch_cpu).float()

                acc_logits[:, :, sx:sx + roi[0], sy:sy + roi[1], sz:sz + roi[2]] += out_cpu * blend_w_cpu
                acc_weights[:, :, sx:sx + roi[0], sy:sy + roi[1], sz:sz + roi[2]] += blend_w_cpu
                del out_cpu
    finally:
        if model_on_aux is None and cur_device.type == "cuda":
            model_cpu.to("cpu")
            torch.cuda.empty_cache()

    sl_unpad = (
        slice(pad_before[0], pad_before[0] + orig_spatial[0]),
        slice(pad_before[1], pad_before[1] + orig_spatial[1]),
        slice(pad_before[2], pad_before[2] + orig_spatial[2]),
    )
    acc_l_u = acc_logits[0, :, sl_unpad[0], sl_unpad[1], sl_unpad[2]]
    acc_w_u = acc_weights[0, 0, sl_unpad[0], sl_unpad[1], sl_unpad[2]]
    blended = torch.zeros_like(acc_l_u)
    cov = acc_w_u > 0.0
    blended[:, cov] = acc_l_u[:, cov] / acc_w_u[cov].unsqueeze(0)
    return blended.numpy(), str(cur_device)


def _score_blended_logits_on_support_v2(
    blended_logits_pp: np.ndarray,
    *,
    target_class: int,
    fixed_support_pp: np.ndarray,
) -> Dict[str, float]:
    sup_logits = torch.from_numpy(np.ascontiguousarray(blended_logits_pp[:, fixed_support_pp], dtype=np.float32))
    sup_probs = torch.softmax(sup_logits, dim=0)
    return {
        "mean_prob": float(sup_probs[target_class].mean().item()),
        "mean_logit": float(sup_logits[target_class].mean().item()),
        "sum_logit": float(sup_logits[target_class].sum().item()),
    }


def compute_shared_random_deletion_baselines_v2(
    model_cpu: nn.Module,
    image_pp: np.ndarray,
    *,
    active_brain_fg_pp: np.ndarray,
    active_windows: Sequence[Sequence[int]],
    class_supports_pp: Mapping[int, np.ndarray],
    sw_config: SlidingWindowConfigV2,
    fractions: Sequence[float] = DELETION_FRACTIONS_V2,
    random_seeds: Sequence[int] = RANDOM_DELETION_SEEDS_V2,
    aux_device: torch.device = torch.device("cpu"),
) -> Dict[int, Dict[str, Any]]:
    """
    Compute the unperturbed baseline AND 3-seed random deletion baseline ONCE for
    all classes in a scan that share the exact same ``active_windows`` &
    ``active_brain_fg_pp`` pool.

    Because the random perturbation pool, RNG permutation per seed, and zeroed
    voxels depend ONLY on ``active_brain_fg_pp`` and ``seed`` (never on class),
    evaluating the 5-channel blended logits once per ``(seed, fraction)`` and
    scoring each class's ``fixed_support_pp`` is bit-for-bit identical to running
    them independently while eliminating redundant forward passes.
    """
    t0 = time.perf_counter()
    pool_flat_idx = np.flatnonzero(active_brain_fg_pp.ravel())
    n_pool = int(pool_flat_idx.size)
    if n_pool == 0:
        raise ValueError("Empty active brain foreground for shared random deletion baseline.")

    model_dev: Optional[nn.Module] = None
    cur_dev = _select_uncontested_device_v2(aux_device, context="shared-rand-base")
    if cur_dev.type == "cuda":
        try:
            torch.cuda.empty_cache()
            model_dev = model_cpu.to(cur_dev)
            model_dev.eval()
        except Exception as exc:
            if _is_cuda_oom(exc):
                model_cpu.to("cpu")
                torch.cuda.empty_cache()
                cur_dev = torch.device("cpu")
                model_dev = None
            else:
                raise

    per_class_base: Dict[int, Dict[str, float]] = {}
    per_class_seed_curves: Dict[int, Dict[str, Dict[str, Any]]] = {
        int(cls): {} for cls in class_supports_pp
    }
    used_device = str(cur_dev)

    try:
        # 1. Unperturbed baseline
        t_b0 = time.perf_counter()
        base_logits, used_device = _eval_windows_blended_logits_cpu_acc_v2(
            model_cpu,
            image_pp,
            active_windows=active_windows,
            sw_config=sw_config,
            aux_device=cur_dev,
            model_on_aux=model_dev,
        )
        print(
            f"     [shared-rand-del] baseline done in {time.perf_counter()-t_b0:.1f}s (device={used_device})",
            flush=True,
        )
        if used_device == "cpu":
            cur_dev = torch.device("cpu")
            model_dev = None

        for cls, sup in class_supports_pp.items():
            per_class_base[int(cls)] = _score_blended_logits_on_support_v2(
                base_logits, target_class=int(cls), fixed_support_pp=sup
            )
        del base_logits

        # 2. 3-seed random deletion baselines
        for s_idx, seed in enumerate(random_seeds, start=1):
            t_s0 = time.perf_counter()
            if cur_dev.type == "cpu" and aux_device.type == "cuda":
                probe_dev = _select_uncontested_device_v2(aux_device, context=f"rand-seed-{s_idx}")
                if probe_dev.type == "cuda":
                    try:
                        model_dev = model_cpu.to(probe_dev)
                        model_dev.eval()
                        cur_dev = probe_dev
                    except Exception:
                        model_cpu.to("cpu")
                        torch.cuda.empty_cache()
                        cur_dev = torch.device("cpu")
                        model_dev = None

            rng = np.random.default_rng(int(seed))
            rand_order = rng.permutation(n_pool)
            perturbed = np.array(image_pp, dtype=np.float32, copy=True)
            flat_view = perturbed.reshape(perturbed.shape[0], -1)

            prob_vals_by_c: Dict[int, List[float]] = {int(c): [] for c in class_supports_pp}
            prob_drops_by_c: Dict[int, List[float]] = {int(c): [] for c in class_supports_pp}
            logit_vals_by_c: Dict[int, List[float]] = {int(c): [] for c in class_supports_pp}
            logit_drops_by_c: Dict[int, List[float]] = {int(c): [] for c in class_supports_pp}

            n_done = 0
            for frac in fractions:
                n_target = max(1, min(n_pool, int(round(float(frac) * n_pool))))
                step_idx = pool_flat_idx[rand_order[n_done:n_target]]
                flat_view[:, step_idx] = 0.0
                n_done = n_target

                step_logits, used_device = _eval_windows_blended_logits_cpu_acc_v2(
                    model_cpu,
                    perturbed,
                    active_windows=active_windows,
                    sw_config=sw_config,
                    aux_device=cur_dev,
                    model_on_aux=model_dev,
                )
                if used_device == "cpu":
                    cur_dev = torch.device("cpu")
                    model_dev = None

                for cls, sup in class_supports_pp.items():
                    c_int = int(cls)
                    sc = _score_blended_logits_on_support_v2(
                        step_logits, target_class=c_int, fixed_support_pp=sup
                    )
                    bp = per_class_base[c_int]["mean_prob"]
                    bl = per_class_base[c_int]["mean_logit"]
                    p_cur = sc["mean_prob"]
                    l_cur = sc["mean_logit"]
                    prob_vals_by_c[c_int].append(p_cur)
                    prob_drops_by_c[c_int].append(
                        (bp - p_cur) / bp if bp > 1e-8 else float("nan")
                    )
                    logit_vals_by_c[c_int].append(l_cur)
                    logit_drops_by_c[c_int].append(bl - l_cur)
                del step_logits

            for cls in class_supports_pp:
                c_int = int(cls)
                per_class_seed_curves[c_int][str(int(seed))] = {
                    "mean_prob_curve": [round(x, 6) for x in prob_vals_by_c[c_int]],
                    "prob_rel_drop_curve": [round(x, 6) for x in prob_drops_by_c[c_int]],
                    "aopc_prob": float(np.mean(prob_drops_by_c[c_int])),
                    "mean_logit_curve": [round(x, 6) for x in logit_vals_by_c[c_int]],
                    "logit_drop_curve": [round(x, 6) for x in logit_drops_by_c[c_int]],
                    "aopc_logit": float(np.mean(logit_drops_by_c[c_int])),
                }
            print(
                f"     [shared-rand-del] seed {s_idx}/{len(random_seeds)} ({seed}) done in "
                f"{time.perf_counter()-t_s0:.1f}s (device={used_device})",
                flush=True,
            )
            del perturbed
            gc.collect()
    finally:
        model_cpu.to("cpu")
        if aux_device.type == "cuda":
            torch.cuda.empty_cache()
        gc.collect()

    elapsed = round(time.perf_counter() - t0, 2)
    out: Dict[int, Dict[str, Any]] = {}
    for cls in class_supports_pp:
        c_int = int(cls)
        rand_curves = per_class_seed_curves[c_int]
        rand_aopc_probs = [rand_curves[str(int(s))]["aopc_prob"] for s in random_seeds]
        rand_aopc_logits = [rand_curves[str(int(s))]["aopc_logit"] for s in random_seeds]
        out[c_int] = {
            "n_pool_voxels": n_pool,
            "eval_device": used_device,
            "baseline_mean_prob": round(float(per_class_base[c_int]["mean_prob"]), 6),
            "baseline_mean_logit": round(float(per_class_base[c_int]["mean_logit"]), 6),
            "random_baseline_by_seed": rand_curves,
            "random_baseline_summary": {
                "aopc_prob_mean": round(float(np.mean(rand_aopc_probs)), 6),
                "aopc_prob_std": round(float(np.std(rand_aopc_probs)), 6),
                "aopc_logit_mean": round(float(np.mean(rand_aopc_logits)), 6),
                "aopc_logit_std": round(float(np.std(rand_aopc_logits)), 6),
                "mean_prob_rel_drop_curve": [
                    round(
                        float(
                            np.mean(
                                [rand_curves[str(int(s))]["prob_rel_drop_curve"][i] for s in random_seeds]
                            )
                        ),
                        6,
                    )
                    for i in range(len(fractions))
                ],
                "mean_logit_drop_curve": [
                    round(
                        float(
                            np.mean(
                                [rand_curves[str(int(s))]["logit_drop_curve"][i] for s in random_seeds]
                            )
                        ),
                        6,
                    )
                    for i in range(len(fractions))
                ],
            },
            "shared_baseline_runtime_seconds": elapsed,
        }
    return out


def run_swin_perturbation_deletion_check_v2(
    model_cpu: nn.Module,
    image_pp: np.ndarray,
    heatmap_pp: np.ndarray,
    *,
    target_class: int,
    fixed_support_pp: np.ndarray,
    active_brain_fg_pp: np.ndarray,
    active_windows: Sequence[Sequence[int]],
    sw_config: SlidingWindowConfigV2,
    fractions: Sequence[float] = DELETION_FRACTIONS_V2,
    random_seeds: Sequence[int] = RANDOM_DELETION_SEEDS_V2,
    aux_device: torch.device = torch.device("cpu"),
    precomputed_baseline_and_random: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    """
    Run progressive top-Grad-CAM deletion vs. 3-seed random deletion baseline on
    the exact active-patch brain foreground pool holding ``fixed_support_pp`` fixed.
    """
    t0 = time.perf_counter()
    pool_flat_idx = np.flatnonzero(active_brain_fg_pp.ravel())
    n_pool = int(pool_flat_idx.size)
    if n_pool == 0 or not np.any(fixed_support_pp):
        raise ValueError("Empty active brain foreground or empty fixed support for deletion check.")

    if precomputed_baseline_and_random is None:
        shared = compute_shared_random_deletion_baselines_v2(
            model_cpu,
            image_pp,
            active_brain_fg_pp=active_brain_fg_pp,
            active_windows=active_windows,
            class_supports_pp={int(target_class): fixed_support_pp},
            sw_config=sw_config,
            fractions=fractions,
            random_seeds=random_seeds,
            aux_device=aux_device,
        )[int(target_class)]
    else:
        shared = dict(precomputed_baseline_and_random)

    base_prob = float(shared["baseline_mean_prob"])
    base_logit = float(shared["baseline_mean_logit"])

    # Run top-Grad-CAM progressive deletion curve (with CPU accumulator & VRAM safety)
    pool_scores = heatmap_pp.ravel()[pool_flat_idx]
    gradcam_order = np.argsort(-pool_scores, kind="mergesort")
    perturbed = np.array(image_pp, dtype=np.float32, copy=True)
    flat_view = perturbed.reshape(perturbed.shape[0], -1)

    model_dev: Optional[nn.Module] = None
    cur_dev = _select_uncontested_device_v2(aux_device, context="gradcam-deletion")
    if cur_dev.type == "cuda":
        try:
            torch.cuda.empty_cache()
            model_dev = model_cpu.to(cur_dev)
            model_dev.eval()
        except Exception as exc:
            if _is_cuda_oom(exc):
                model_cpu.to("cpu")
                torch.cuda.empty_cache()
                cur_dev = torch.device("cpu")
                model_dev = None
            else:
                raise

    prob_vals: List[float] = []
    prob_rel_drops: List[float] = []
    logit_vals: List[float] = []
    logit_drops: List[float] = []
    used_device = str(cur_dev)

    try:
        n_done = 0
        for frac in fractions:
            n_target = max(1, min(n_pool, int(round(float(frac) * n_pool))))
            step_idx = pool_flat_idx[gradcam_order[n_done:n_target]]
            flat_view[:, step_idx] = 0.0
            n_done = n_target

            step_logits, used_device = _eval_windows_blended_logits_cpu_acc_v2(
                model_cpu,
                perturbed,
                active_windows=active_windows,
                sw_config=sw_config,
                aux_device=cur_dev,
                model_on_aux=model_dev,
            )
            if used_device == "cpu":
                cur_dev = torch.device("cpu")
                model_dev = None

            sc = _score_blended_logits_on_support_v2(
                step_logits, target_class=int(target_class), fixed_support_pp=fixed_support_pp
            )
            del step_logits
            p_cur = float(sc["mean_prob"])
            l_cur = float(sc["mean_logit"])
            prob_vals.append(p_cur)
            prob_rel_drops.append(
                (base_prob - p_cur) / base_prob if base_prob > 1e-8 else float("nan")
            )
            logit_vals.append(l_cur)
            logit_drops.append(base_logit - l_cur)
    finally:
        model_cpu.to("cpu")
        if aux_device.type == "cuda":
            torch.cuda.empty_cache()
        gc.collect()

    gc_curve = {
        "mean_prob_curve": [round(x, 6) for x in prob_vals],
        "prob_rel_drop_curve": [round(x, 6) for x in prob_rel_drops],
        "aopc_prob": float(np.mean(prob_rel_drops)),
        "mean_logit_curve": [round(x, 6) for x in logit_vals],
        "logit_drop_curve": [round(x, 6) for x in logit_drops],
        "aopc_logit": float(np.mean(logit_drops)),
    }
    rand_prob_mean = float(shared["random_baseline_summary"]["aopc_prob_mean"])
    rand_logit_mean = float(shared["random_baseline_summary"]["aopc_logit_mean"])

    return {
        "fractions": [float(f) for f in fractions],
        "random_seeds": [int(s) for s in random_seeds],
        "perturbation_pool": "active_patch_brain_foreground",
        "perturbation_operator": "zero_all_4_zscored_mri_channels",
        "n_pool_voxels": n_pool,
        "n_fixed_support_voxels": int(np.count_nonzero(fixed_support_pp)),
        "eval_device": used_device,
        "baseline_mean_prob": round(base_prob, 6),
        "baseline_mean_logit": round(base_logit, 6),
        "gradcam": gc_curve,
        "random_baseline_by_seed": shared["random_baseline_by_seed"],
        "random_baseline_summary": shared["random_baseline_summary"],
        "delta_aopc_prob": round(float(gc_curve["aopc_prob"]) - rand_prob_mean, 6),
        "delta_aopc_logit": round(float(gc_curve["aopc_logit"]) - rand_logit_mean, 6),
        "gradcam_beats_random_prob": bool(float(gc_curve["aopc_prob"]) > rand_prob_mean),
        "gradcam_beats_random_logit": bool(float(gc_curve["aopc_logit"]) > rand_logit_mean),
        "runtime_seconds": round(time.perf_counter() - t0, 2),
    }


def save_swin_deletion_summary_png_v2(
    present_rows: Sequence[Mapping[str, Any]],
    output_path: Path,
) -> Path:
    """Plot Scratch SwinUNETR Grad-CAM deletion vs. 3-seed random deletion curves."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    n = len(present_rows)
    if n == 0:
        return output_path
    ncols = min(4, n)
    nrows = int(math.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(4.2 * ncols, 3.4 * nrows), dpi=140, squeeze=False)

    for idx, row in enumerate(present_rows):
        ax = axes[idx // ncols, idx % ncols]
        del_info = row["deletion_sensitivity"]
        fracs = [f * 100.0 for f in del_info["fractions"]]
        gc_drop = del_info["gradcam"]["prob_rel_drop_curve"]
        rnd_drop = del_info["random_baseline_summary"]["mean_prob_rel_drop_curve"]
        ax.plot(
            fracs,
            gc_drop,
            marker="o",
            linewidth=2.0,
            color="#DC2626",
            label=f"Grad-CAM (AOPC={del_info['gradcam']['aopc_prob']:.3f})",
        )
        ax.plot(
            fracs,
            rnd_drop,
            marker="s",
            linestyle="--",
            linewidth=1.6,
            color="#4B5563",
            label=f"Random 3-seed (AOPC={del_info['random_baseline_summary']['aopc_prob_mean']:.3f})",
        )
        ax.set_title(
            f"{row['case_id']}\n{row['target_class_code']} (ΔAOPC={del_info['delta_aopc_prob']:+.3f})",
            fontsize=8.8,
        )
        ax.set_xlabel("% Active Brain Voxels Zeroed", fontsize=8)
        ax.set_ylabel("Rel. Target Prob Drop", fontsize=8)
        ax.set_ylim(-0.05, 1.05)
        ax.grid(alpha=0.25)
        ax.legend(fontsize=7.2, loc="lower right")

    for idx in range(n, nrows * ncols):
        axes[idx // ncols, idx % ncols].axis("off")

    fig.suptitle(
        "Scratch SwinUNETR Grad-CAM (decoder1) Perturbation Deletion Sensitivity vs. 3-Seed Random Baseline\n"
        "(Fixed Original Predicted Support Ω_c; Active-Patch Brain Foreground; 4-Channel Zeroing)",
        fontsize=10.5,
        fontweight="bold",
    )
    plt.tight_layout(rect=[0, 0.01, 1, 0.94])
    fig.savefig(str(output_path), bbox_inches="tight")
    plt.close(fig)
    return output_path


# ══════════════════════════════════════════════════════════════════════════════
# PREDECLARED C1–C8 ACCEPTANCE GATE EVALUATOR
# ══════════════════════════════════════════════════════════════════════════════

def evaluate_swin_acceptance_criteria_v2(
    *,
    dry_run_report: Mapping[str, Any],
    selected_layer: str,
    all_eval_rows: Sequence[Mapping[str, Any]],
    all_pairs: Sequence[Mapping[str, Any]],
    weights_unchanged: bool,
    hooks_clean: bool,
    eval_mode_restored: bool,
) -> Dict[str, Any]:
    """Evaluate predeclared C1–C8 acceptance criteria strictly without softening."""
    present_evals = [r for r in all_eval_rows if r["status"] == "ok"]
    absent_evals = [r for r in all_eval_rows if r["status"] == "target_absent"]

    # C1: Decoder layer dry-run verification
    cand_by_name = {c["layer_name"]: c for c in dry_run_report.get("candidates", []) if c.get("present")}
    sel_cand = cand_by_name.get(selected_layer, {})
    focal_probe = dry_run_report.get("focal_multiclass_probe", {}).get(selected_layer, {})
    focal_ok = bool(focal_probe) and all(
        v.get("activations_finite")
        and v.get("gradients_finite")
        and not v.get("collapsed", True)
        and float(v.get("patch_raw_max", 0.0)) > 1e-8
        for v in focal_probe.values()
    )
    c1_pass = bool(
        sel_cand.get("present")
        and sel_cand.get("activations_finite")
        and sel_cand.get("gradients_finite")
        and sel_cand.get("instancenorm_gap_collapsed") is False
        and float(sel_cand.get("patch_raw_max", 0.0)) > 1e-8
        and focal_ok
    )

    # C2: Native-space geometry & finiteness
    c2_geom_ok = len(all_eval_rows) == 15 and all(
        r["all_finite"]
        and 0.0 <= float(r["native_min"]) <= float(r["native_max"]) <= 1.0
        and list(r["native_geometry"]["native_shape"]) == [182, 218, 182]
        and float(r["native_geometry"]["affine_max_diff"]) <= 1e-5
        and str(r["native_geometry"]["native_axcodes"]) == "LAS"
        and float(r["native_geometry"]["outside_brain_mass"]) == 0.0
        for r in all_eval_rows
    )
    c2_present_ok = len(present_evals) == 12 and all(
        r["status"] == "ok" and float(r["raw_max"]) > 1e-8 for r in present_evals
    )
    c2_pass = bool(c2_geom_ok and c2_present_ok)

    # C3: Strict absent-target & uninformative guards
    c3_pass = bool(
        len(absent_evals) == 3
        and all(
            r["status"] == "target_absent"
            and float(r["native_max"]) == 0.0
            and r["all_finite"]
            and bool(r.get("status_reason"))
            for r in absent_evals
        )
    )

    # C4: Repeatability & weight immutability
    c4_rep_ok = len(present_evals) == 12 and all(
        float(r["repeatability"]["max_abs_diff"]) <= 1e-5
        and r["repeatability"]["pearson_r"] is not None
        and float(r["repeatability"]["pearson_r"]) >= 0.9999
        for r in present_evals
    )
    c4_pass = bool(c4_rep_ok and weights_unchanged and hooks_clean and eval_mode_restored)

    # C5: Target-class sensitivity
    pair_rs = [float(p["pearson_r"]) for p in all_pairs if p["pearson_r"] is not None]
    mean_pair_r = float(np.mean(pair_rs)) if pair_rs else float("nan")
    sep_pairs = [
        p
        for p in all_pairs
        if {p["class_a_code"], p["class_b_code"]} in ({"ET", "RC"}, {"SNFH", "RC"})
    ]
    sep_ok = bool(sep_pairs) and all(
        p["pearson_r"] is not None
        and float(p["pearson_r"]) < 0.50
        and float(p["peak_displacement_mm"]) > 5.0
        for p in sep_pairs
    )
    c5_pass = bool(len(all_pairs) == 11 and mean_pair_r < 0.70 and sep_ok)

    # C6: Parameter randomization sanity check (Adebayo full cascade, fixed Omega_c)
    adebayo_full_rs = [
        float(r["parameter_randomization"]["full_model_cascade"]["pearson_r"])
        for r in present_evals
        if r["parameter_randomization"]["full_model_cascade"]["pearson_r"] is not None
    ]
    mean_adebayo_full_r = float(np.mean(adebayo_full_rs)) if adebayo_full_rs else float("nan")
    max_adebayo_full_r = float(np.max(adebayo_full_rs)) if adebayo_full_rs else float("nan")
    c6_pass = bool(
        len(adebayo_full_rs) == 12
        and mean_adebayo_full_r < 0.50
        and max_adebayo_full_r < 0.65
    )

    # C7: Perturbation deletion sensitivity vs. 3-seed random baseline
    n_beat_prob = sum(1 for r in present_evals if r["deletion_sensitivity"]["gradcam_beats_random_prob"])
    n_beat_logit = sum(1 for r in present_evals if r["deletion_sensitivity"]["gradcam_beats_random_logit"])
    mean_delta_prob = (
        float(np.mean([float(r["deletion_sensitivity"]["delta_aopc_prob"]) for r in present_evals]))
        if present_evals
        else float("nan")
    )
    mean_delta_logit = (
        float(np.mean([float(r["deletion_sensitivity"]["delta_aopc_logit"]) for r in present_evals]))
        if present_evals
        else float("nan")
    )
    c7_pass = bool(
        len(present_evals) == 12
        and n_beat_prob >= 11
        and n_beat_logit >= 11
        and mean_delta_prob >= 0.10
    )

    # C8: Asynchronous workstation practicality (CPU, warm Grad-CAM reusing saved prediction)
    cpu_times_run1 = [float(r["runtime_cpu"]["gradcam_only_cpu_seconds"]) for r in present_evals]
    cpu_times_run2 = [float(r["repeatability"]["run2_cpu_seconds"]) for r in present_evals]
    median_cpu_r1 = float(np.median(cpu_times_run1)) if cpu_times_run1 else float("nan")
    max_cpu_r1 = float(np.max(cpu_times_run1)) if cpu_times_run1 else float("nan")
    median_cpu_r2 = float(np.median(cpu_times_run2)) if cpu_times_run2 else float("nan")
    max_cpu_r2 = float(np.max(cpu_times_run2)) if cpu_times_run2 else float("nan")
    c8_pass = bool(
        len(cpu_times_run1) == 12
        and median_cpu_r1 <= ASYNC_CPU_MEDIAN_LIMIT_SECONDS_V2
        and max_cpu_r1 <= ASYNC_CPU_MAX_LIMIT_SECONDS_V2
    )

    criteria = {
        "C1_decoder_dry_run": {
            "pass": c1_pass,
            "selected_layer": selected_layer,
            "activation_shape": sel_cand.get("activation_shape"),
            "instancenorm_gap_collapsed": sel_cand.get("instancenorm_gap_collapsed"),
            "focal_all_4_classes_ok": focal_ok,
        },
        "C2_native_geometry_finiteness": {
            "pass": c2_pass,
            "n_total_evals": len(all_eval_rows),
            "n_present_ok": len(present_evals),
            "all_geometry_and_bounds_ok": c2_geom_ok,
        },
        "C3_absent_and_uninformative_guards": {
            "pass": c3_pass,
            "n_absent_clean_zero": len(absent_evals),
        },
        "C4_repeatability_and_immutability": {
            "pass": c4_pass,
            "max_abs_diff": max((float(r["repeatability"]["max_abs_diff"]) for r in present_evals), default=0.0),
            "min_pearson_r": min((float(r["repeatability"]["pearson_r"]) for r in present_evals), default=0.0),
            "weights_unchanged": weights_unchanged,
            "hooks_clean": hooks_clean,
            "eval_mode_restored": eval_mode_restored,
        },
        "C5_target_class_sensitivity": {
            "pass": c5_pass,
            "n_pairs": len(all_pairs),
            "mean_pair_pearson_r": round(mean_pair_r, 4) if math.isfinite(mean_pair_r) else None,
            "separated_pairs_count": len(sep_pairs),
            "separated_pairs_all_pass": sep_ok,
            "max_separated_pair_r": max((float(p["pearson_r"]) for p in sep_pairs), default=None),
            "min_separated_pair_disp_mm": min((float(p["peak_displacement_mm"]) for p in sep_pairs), default=None),
        },
        "C6_adebayo_parameter_randomization": {
            "pass": c6_pass,
            "seed": ADEBAYO_RANDOMIZATION_SEED_V2,
            "mean_full_cascade_pearson_r": round(mean_adebayo_full_r, 4) if math.isfinite(mean_adebayo_full_r) else None,
            "max_full_cascade_pearson_r": round(max_adebayo_full_r, 4) if math.isfinite(max_adebayo_full_r) else None,
        },
        "C7_perturbation_deletion_sensitivity": {
            "pass": c7_pass,
            "n_beats_random_prob": int(n_beat_prob),
            "n_beats_random_logit": int(n_beat_logit),
            "mean_delta_aopc_prob": round(mean_delta_prob, 4) if math.isfinite(mean_delta_prob) else None,
            "mean_delta_aopc_logit": round(mean_delta_logit, 4) if math.isfinite(mean_delta_logit) else None,
        },
        "C8_async_cpu_practicality": {
            "pass": c8_pass,
            "median_limit_seconds": ASYNC_CPU_MEDIAN_LIMIT_SECONDS_V2,
            "max_limit_seconds": ASYNC_CPU_MAX_LIMIT_SECONDS_V2,
            "run1_median_cpu_seconds": round(median_cpu_r1, 2) if math.isfinite(median_cpu_r1) else None,
            "run1_max_cpu_seconds": round(max_cpu_r1, 2) if math.isfinite(max_cpu_r1) else None,
            "run2_median_cpu_seconds": round(median_cpu_r2, 2) if math.isfinite(median_cpu_r2) else None,
            "run2_max_cpu_seconds": round(max_cpu_r2, 2) if math.isfinite(max_cpu_r2) else None,
        },
    }

    all_pass = all(v["pass"] for v in criteria.values())
    failed = [k for k, v in criteria.items() if not v["pass"]]
    verdict = "CONDITIONAL GO" if all_pass else "NO-GO (withhold from UI)"
    return {
        "verdict": verdict,
        "all_criteria_passed": all_pass,
        "failed_criteria": failed,
        "criteria": criteria,
    }


# ══════════════════════════════════════════════════════════════════════════════
# FULL SWINUNETR FEASIBILITY STUDY RUNNER
# ══════════════════════════════════════════════════════════════════════════════

def run_gradcam_swin_feasibility_study_v2(
    *,
    checkpoint_path: Path = DEFAULT_SWIN_CHECKPOINT_PATH,
    raw_data_dir: Path = DEFAULT_RAW_DATA_DIR,
    saved_predictions_dir: Path = DEFAULT_SWIN_PREDICTIONS_DIR,
    manifest_path: Path = DEFAULT_MANIFEST_PATH,
    output_dir: Path = DEFAULT_SWIN_OUTPUT_DIR,
    target_layer_name: str = DEFAULT_SWIN_TARGET_LAYER_V2,
    case_specs: Sequence[Mapping[str, Any]] = FEASIBILITY_CASE_SPECS_V2,
    aux_device_mode: str = "auto",
    cpu_threads: int = 4,
    save_niftis: bool = True,
    save_overlays: bool = True,
    reuse_dry_run_path: Optional[Path] = None,
    resume: bool = False,
) -> Dict[str, Any]:
    """
    Execute the bounded Fold 0 inner-validation Grad-CAM feasibility study for
    frozen scratch SwinUNETR (``swin_unetr_f48``) and write JSON + NIfTI + PNG
    artifacts strictly under ``output_dir``.
    """
    study_t0 = time.perf_counter()
    torch.set_num_threads(int(cpu_threads))
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    heatmaps_dir = output_dir / "heatmaps"
    overlays_dir = output_dir / "overlays"
    cases_ckpt_dir = output_dir / "cases"
    class_ckpt_dir = output_dir / "class_ckpts"
    for d in (heatmaps_dir, overlays_dir, cases_ckpt_dir, class_ckpt_dir):
        d.mkdir(parents=True, exist_ok=True)

    # 1. Strict Fold 0 inner-val manifest verification (outer test strictly locked)
    manifest = load_verified_manifest_v2(manifest_path)
    fold0 = manifest["folds"][0]
    val_case_set = set(fold0["val_cases"])
    test_case_set = set(fold0["test_cases"])
    selected_cids = [str(s["case_id"]) for s in case_specs]
    for cid in selected_cids:
        if cid in test_case_set:
            raise ValueError(f"OUTER-TEST LOCK VIOLATION: {cid} is in Fold 0 outer test!")
        if cid not in val_case_set:
            raise ValueError(f"Case {cid} is not in Fold 0 inner validation partition!")

    # 2. Load frozen scratch SwinUNETR on CPU (strict MONAI 1.5.2 pin + SHA-256 + manifest SHA-256)
    cpu_device = torch.device("cpu")
    if aux_device_mode == "auto":
        aux_device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
    else:
        aux_device = torch.device(aux_device_mode)

    print(
        f"[swin-feasibility] Loading frozen SwinUNETR (cpu_threads={cpu_threads}, aux_device={aux_device})...",
        flush=True,
    )
    model_cpu, model_prov = load_frozen_swin_unetr_v2(
        checkpoint_path,
        preset_name="swin_unetr_f48",
        manifest_path=manifest_path,
        expected_checkpoint_sha256=SWIN_EXPECTED_CHECKPOINT_SHA256,
        strict_monai_pin=True,
        device=cpu_device,
    )
    initial_param_hash = compute_model_param_sha256_v2(model_cpu)

    # 3. C1 dry-run report (reuse verified dry-run JSON or run live)
    dry_report_path = output_dir / "dry_run_report.json"
    if reuse_dry_run_path is not None and Path(reuse_dry_run_path).is_file():
        print(f"[swin-feasibility] Reusing dry-run report from {reuse_dry_run_path}...", flush=True)
        dry_report = json.loads(Path(reuse_dry_run_path).read_text(encoding="utf-8"))
        dry_report["selected_target_layer"] = target_layer_name
        dry_report["selection_rationale"] = SWIN_TARGET_LAYER_SELECTION_RATIONALE_V2
        dry_report_path.write_text(json.dumps(dry_report, indent=2), encoding="utf-8")
    else:
        dry_cid = selected_cids[0]
        print(f"[swin-feasibility] Running C1 decoder layer dry run on {dry_cid}...", flush=True)
        dry_paths = resolve_case_paths_v2(Path(raw_data_dir) / dry_cid, dry_cid, require_label=False)
        dry_loaded = load_case_v2(dry_paths, case_id=dry_cid, include_label=False)
        dry_pp = preprocess_loaded_case(dry_loaded, include_label=False, config=DEFAULT_PREPROCESS_CONFIG_V2)
        del dry_loaded
        gc.collect()
        pred_nat_dry, pred_aff_dry, _ = load_saved_swin_prediction_nifti_v2(saved_predictions_dir, dry_cid)
        pred_pp_dry, _ = align_native_prediction_to_preprocessed_v2(
            pred_nat_dry, dry_pp.record, pred_affine=pred_aff_dry, case_id=dry_cid
        )
        sx_l = compute_window_starts_1d(pred_pp_dry.shape[0], 128, 0.5)
        sy_l = compute_window_starts_1d(pred_pp_dry.shape[1], 128, 0.5)
        sz_l = compute_window_starts_1d(pred_pp_dry.shape[2], 128, 0.5)
        best_win = max(
            ((sx, sy, sz) for sx in sx_l for sy in sy_l for sz in sz_l),
            key=lambda w: (
                sum(1 for c in (1, 2, 3, 4) if np.any(pred_pp_dry[w[0]:w[0]+128, w[1]:w[1]+128, w[2]:w[2]+128] == c)),
                min(int(np.count_nonzero(pred_pp_dry[w[0]:w[0]+128, w[1]:w[1]+128, w[2]:w[2]+128] == c)) for c in (1, 2, 3, 4)),
            ),
        )
        sx, sy, sz = best_win
        dry_patch = torch.from_numpy(dry_pp.image[:, sx:sx+128, sy:sy+128, sz:sz+128].copy()).unsqueeze(0)
        fg_patch = dry_pp.foreground_mask[sx:sx+128, sy:sy+128, sz:sz+128].copy()
        pred_patch = pred_pp_dry[sx:sx+128, sy:sy+128, sz:sz+128].copy()
        del dry_pp, pred_nat_dry, pred_pp_dry
        gc.collect()

        dry_report = run_swin_target_layer_dry_run_v2(
            model_cpu,
            candidate_layers=SWIN_DRY_RUN_CANDIDATE_LAYERS_V2,
            target_class=2,
            input_patch=dry_patch,
            support_mask=(pred_patch == 2),
            device=cpu_device,
        )
        focal_probe: Dict[str, Dict[str, Any]] = {}
        for lname in ("decoder1", "decoder2", "decoder3"):
            mod = resolve_target_layer_v2(model_cpu, lname)
            focal_probe[lname] = {}
            for cls in (3, 1, 4, 2):
                code = CLASS_CODES_V2[cls]
                sup_m = pred_patch == cls
                res = _compute_patch_gradcam_v2(
                    model_cpu, dry_patch, mod, cls, torch.from_numpy(sup_m), use_downstream_only_grad=True
                )
                cam = np.where(fg_patch, res["cam_patch_raw"], 0.0)
                rmax = float(cam.max())
                if rmax > 1e-8:
                    cam_n = cam / rmax
                    sbr = compute_signal_background_ratio_v2(cam_n, sup_m, fg_patch)
                    conc = compute_concentration_ratio_v2(cam_n, sup_m, fg_patch)
                else:
                    sbr, conc = 0.0, 0.0
                gap_ratio = (
                    float(res["gap_weight_abs_max"] / max(res["grad_abs_mean"], 1e-12))
                    if res["grad_abs_mean"] > 0
                    else 0.0
                )
                focal_probe[lname][code] = {
                    "target_class": cls,
                    "code": code,
                    "n_support_voxels": int(sup_m.sum()),
                    "activation_shape": res["activation_shape"],
                    "activations_finite": res["activations_finite"],
                    "gradients_finite": res["gradients_finite"],
                    "grad_abs_mean": res["grad_abs_mean"],
                    "gap_weight_abs_max": res["gap_weight_abs_max"],
                    "gap_to_grad_ratio": gap_ratio,
                    "patch_raw_max": rmax,
                    "sbr": None if sbr is None else round(sbr, 4),
                    "conc": None if conc is None else round(conc, 4),
                    "collapsed": bool(res["grad_abs_mean"] > 1e-12 and gap_ratio < 1e-2),
                }
                del res, cam
                gc.collect()

        dry_report["dry_run_case_id"] = dry_cid
        dry_report["dry_run_window_start"] = [sx, sy, sz]
        dry_report["patch_predicted_class_counts"] = {
            CLASS_CODES_V2[c]: int(np.count_nonzero(pred_patch == c)) for c in range(NUM_CLASSES_V2)
        }
        dry_report["focal_multiclass_probe"] = focal_probe
        dry_report["selected_target_layer"] = target_layer_name
        dry_report["selection_rationale"] = SWIN_TARGET_LAYER_SELECTION_RATIONALE_V2
        dry_report_path.write_text(json.dumps(dry_report, indent=2), encoding="utf-8")
        del dry_patch, fg_patch, pred_patch
        gc.collect()

    # 4. Pre-build deterministic Adebayo randomized SwinUNETR copies (CPU)
    print(
        f"[swin-feasibility] Building Adebayo randomized SwinUNETR models (seed={ADEBAYO_RANDOMIZATION_SEED_V2})...",
        flush=True,
    )
    rand_top_model, rand_top_meta = build_swin_cascading_randomized_model_v2(
        model_cpu, level="top_decoder_cascade", seed=ADEBAYO_RANDOMIZATION_SEED_V2
    )
    rand_full_model, rand_full_meta = build_swin_cascading_randomized_model_v2(
        model_cpu, level="full_model_cascade", seed=ADEBAYO_RANDOMIZATION_SEED_V2
    )
    print(
        f"  Adebayo top_decoder_cascade: {rand_top_meta['n_randomized_modules']} modules "
        f"({rand_top_meta['randomized_param_count']:,}/{rand_top_meta['total_param_count']:,} params); "
        f"full_model_cascade: {rand_full_meta['n_randomized_modules']} modules "
        f"({rand_full_meta['randomized_param_count']:,}/{rand_full_meta['total_param_count']:,} params, "
        f"{rand_full_meta['randomized_param_fraction']*100:.2f}%)",
        flush=True,
    )

    gc_cfg = default_swin_gradcam_config_v2(target_layer_name=target_layer_name)
    sw_cfg = gc_cfg.sw_config

    case_results: List[Dict[str, Any]] = []
    all_eval_rows: List[Dict[str, Any]] = []
    present_rows_for_plot: List[Dict[str, Any]] = []

    for spec in case_specs:
        cid = str(spec["case_id"])
        pid = str(spec["patient_id"])
        tclasses = [int(c) for c in spec["target_classes"]]
        ckpt_file = cases_ckpt_dir / f"{cid}.json"
        if resume and ckpt_file.is_file():
            print(f"\n[swin-feasibility] === Resuming completed case {cid} ===", flush=True)
            cached_case = json.loads(ckpt_file.read_text(encoding="utf-8"))
            case_results.append(cached_case)
            for row in cached_case["class_evaluations"]:
                all_eval_rows.append(row)
                if row["status"] == "ok":
                    present_rows_for_plot.append(row)
            continue

        print(f"\n[swin-feasibility] === Case {cid} (patient={pid}, classes={tclasses}) ===", flush=True)

        # Strictly image-only load & preprocess (seg NEVER read)
        cpaths = resolve_case_paths_v2(Path(raw_data_dir) / cid, cid, require_label=False)
        loaded = load_case_v2(cpaths, case_id=cid, include_label=False)
        assert loaded.label is None
        t1c_native = loaded.images[1].copy()
        t2f_native = loaded.images[3].copy()
        brain_mask_native = (
            (loaded.images[0] != 0)
            | (loaded.images[1] != 0)
            | (loaded.images[2] != 0)
            | (loaded.images[3] != 0)
        )
        ref_header = copy.deepcopy(loaded.reference_header)
        spacing_mm = [float(z) for z in ref_header.get_zooms()[:3]]
        pp = preprocess_loaded_case(loaded, include_label=False, config=DEFAULT_PREPROCESS_CONFIG_V2)
        del loaded
        gc.collect()

        # Load SwinUNETR's OWN saved native prediction and align to preprocessing_v2 grid
        pred_native, pred_aff, saved_pred_path = load_saved_swin_prediction_nifti_v2(
            saved_predictions_dir, cid
        )
        pred_labels_pp, align_info = align_native_prediction_to_preprocessed_v2(
            pred_native,
            pp.record,
            pred_affine=pred_aff,
            case_id=cid,
            affine_tolerance=DEFAULT_PREPROCESS_CONFIG_V2.affine_tolerance,
        )
        # Round-trip sanity check against native grid
        rt_nii = restore_label_to_native_nifti(pred_labels_pp[None], pp.record, reference_header=ref_header)
        rt_arr = np.asarray(rt_nii.dataobj, dtype=LABEL_DTYPE_V2)
        roundtrip_diff_voxels = int(np.count_nonzero(rt_arr != pred_native))
        del rt_nii, rt_arr

        pred_counts_native = align_info["counts_native"]
        print(
            f"  Saved SwinUNETR pred ({saved_pred_path.name}): counts={pred_counts_native} | "
            f"pp_shape={align_info['preprocessed_shape']} | roundtrip_diff_vox={roundtrip_diff_voxels}",
            flush=True,
        )

        # Precompute shared random deletion baselines per unique active-window group in this case
        # (only for classes not already checkpointed under --resume)
        roi = tuple(int(s) for s in sw_cfg.roi_size)
        arr_dummy = torch.zeros((1, 1, *pp.foreground_mask.shape), dtype=torch.float32)
        _, pad_b, pad_a = _pad_volume_for_roi_v2(arr_dummy, roi)
        work_spatial = tuple(
            pp.foreground_mask.shape[i] + pad_b[i] + pad_a[i] for i in range(3)
        )
        del arr_dummy
        sx_l = compute_window_starts_1d(work_spatial[0], roi[0], sw_cfg.overlap)
        sy_l = compute_window_starts_1d(work_spatial[1], roi[1], sw_cfg.overlap)
        sz_l = compute_window_starts_1d(work_spatial[2], roi[2], sw_cfg.overlap)
        all_wins = [(sx, sy, sz) for sx in sx_l for sy in sy_l for sz in sz_l]

        rand_cache_file = cases_ckpt_dir / f"{cid}_shared_rand_del.json"
        shared_rand_by_cls: Dict[int, Dict[str, Any]] = {}
        if resume and rand_cache_file.is_file():
            raw_rc = json.loads(rand_cache_file.read_text(encoding="utf-8"))
            shared_rand_by_cls = {int(k): v for k, v in raw_rc.items()}

        # Group present uncached classes by their exact active_windows tuple
        win_groups: Dict[Tuple[Tuple[int, int, int], ...], List[int]] = {}
        for cls in tclasses:
            cls_ckpt_file = class_ckpt_dir / f"{cid}_cls{cls}.json"
            nifti_out = heatmaps_dir / f"{cid}_cls{cls}_{CLASS_CODES_V2[cls]}_gradcam_native.nii.gz"
            if resume and cls_ckpt_file.is_file() and (not save_niftis or nifti_out.is_file()):
                continue
            if cls in shared_rand_by_cls:
                continue
            sup = pred_labels_pp == cls
            if not np.any(sup):
                continue
            sup_w = (
                np.pad(sup, [(pad_b[0], pad_a[0]), (pad_b[1], pad_a[1]), (pad_b[2], pad_a[2])], constant_values=False)
                if any(p > 0 for p in pad_b + pad_a)
                else sup
            )
            act_w = tuple(
                w for w in all_wins if np.any(sup_w[w[0]:w[0]+roi[0], w[1]:w[1]+roi[1], w[2]:w[2]+roi[2]])
            )
            win_groups.setdefault(act_w, []).append(cls)

        for act_w, grp_classes in win_groups.items():
            act_mask_w = np.zeros(work_spatial, dtype=bool)
            for sx, sy, sz in act_w:
                act_mask_w[sx:sx + roi[0], sy:sy + roi[1], sz:sz + roi[2]] = True
            sl_u = (
                slice(pad_b[0], pad_b[0] + pp.foreground_mask.shape[0]),
                slice(pad_b[1], pad_b[1] + pp.foreground_mask.shape[1]),
                slice(pad_b[2], pad_b[2] + pp.foreground_mask.shape[2]),
            )
            active_brain_fg = pp.foreground_mask & act_mask_w[sl_u]
            supports_map = {c: (pred_labels_pp == c) for c in grp_classes}
            print(
                f"  [shared-rand-del] Computing baseline + 3-seed random deletion once for "
                f"classes={[CLASS_CODES_V2[c] for c in grp_classes]} ({len(act_w)}/{len(all_wins)} wins, aux={aux_device})...",
                flush=True,
            )
            grp_res = compute_shared_random_deletion_baselines_v2(
                model_cpu,
                pp.image,
                active_brain_fg_pp=active_brain_fg,
                active_windows=act_w,
                class_supports_pp=supports_map,
                sw_config=sw_cfg,
                fractions=DELETION_FRACTIONS_V2,
                random_seeds=RANDOM_DELETION_SEEDS_V2,
                aux_device=aux_device,
            )
            shared_rand_by_cls.update(grp_res)
            rand_cache_file.write_text(
                json.dumps({str(k): v for k, v in shared_rand_by_cls.items()}, indent=2),
                encoding="utf-8",
            )
            gc.collect()

        # Per-class Grad-CAM + C2–C8 checks
        class_native_maps: Dict[int, np.ndarray] = {}
        class_rows: List[Dict[str, Any]] = []

        for cls in tclasses:
            cls_code = CLASS_CODES_V2[cls]
            cls_ckpt_file = class_ckpt_dir / f"{cid}_cls{cls}.json"
            nifti_out = (
                heatmaps_dir / f"{cid}_cls{cls}_{cls_code}_gradcam_native.nii.gz"
                if save_niftis
                else None
            )
            if resume and cls_ckpt_file.is_file() and (nifti_out is None or nifti_out.is_file()):
                cached_row = json.loads(cls_ckpt_file.read_text(encoding="utf-8"))
                print(
                    f"  -- Class {cls} ({cls_code}): resumed from {cls_ckpt_file.name} "
                    f"(status={cached_row['status']})",
                    flush=True,
                )
                if cached_row["status"] == "ok" and nifti_out is not None:
                    class_native_maps[cls] = np.asarray(nib.load(str(nifti_out)).dataobj, dtype=np.float32)
                    present_rows_for_plot.append(cached_row)
                class_rows.append(cached_row)
                all_eval_rows.append(cached_row)
                continue

            print(f"  -- Class {cls} ({cls_code}): Official CPU Run 1 (threads={cpu_threads})...", flush=True)
            gc1 = compute_gradcam_for_preprocessed_volume_v2(
                model_cpu,
                pp.image,
                pp.foreground_mask,
                target_class=cls,
                config=gc_cfg,
                pred_labels_pp=pred_labels_pp,
                device=cpu_device,
            )
            rest1 = restore_float_volume_to_native_v2(
                gc1["heatmap_pp"],
                pp.record,
                reference_header=ref_header,
                clip_range=(0.0, 1.0),
                brain_mask_native=brain_mask_native,
                save_nifti_path=nifti_out,
            )
            hm_native = rest1["heatmap_native"]
            geom = rest1["geometry_verified"]
            status = str(gc1["status"])
            gc_cpu_s = float(gc1["gradcam_only_runtime_seconds"])

            row: Dict[str, Any] = {
                "case_id": cid,
                "patient_id": pid,
                "target_class": cls,
                "target_class_code": cls_code,
                "target_layer_name": target_layer_name,
                "status": status,
                "status_reason": gc1["status_reason"],
                "support_source": "saved_swin_native_prediction",
                "n_support_voxels_pp": int(gc1["n_support_voxels"]),
                "n_support_voxels_native": int(np.count_nonzero(pred_native == cls)),
                "n_active_windows": int(gc1["n_active_windows"]),
                "n_total_windows": int(gc1["n_total_windows"]),
                "activation_shape": gc1["activation_shape"],
                "gradient_shape": gc1["gradient_shape"],
                "raw_max": float(gc1["raw_max"]),
                "all_finite": bool(gc1["all_finite"] and geom["all_finite"]),
                "native_min": float(geom["min_value"]),
                "native_max": float(geom["max_value"]),
                "native_geometry": geom,
                "saved_nifti_path": rest1["saved_nifti_path"],
                "runtime_cpu": {
                    "cpu_threads": int(cpu_threads),
                    "gradcam_only_cpu_seconds": gc_cpu_s,
                    "async_median_limit_seconds": ASYNC_CPU_MEDIAN_LIMIT_SECONDS_V2,
                    "async_max_limit_seconds": ASYNC_CPU_MAX_LIMIT_SECONDS_V2,
                    "within_120s_gradcam_only": bool(gc_cpu_s <= ASYNC_CPU_MEDIAN_LIMIT_SECONDS_V2),
                    "within_180s_gradcam_only": bool(gc_cpu_s <= ASYNC_CPU_MAX_LIMIT_SECONDS_V2),
                },
            }

            if status == "ok":
                class_native_maps[cls] = hm_native
                sbr = compute_signal_background_ratio_v2(hm_native, pred_native == cls, brain_mask_native)
                conc = compute_concentration_ratio_v2(hm_native, pred_native == cls, brain_mask_native)
                row["spatial_descriptors"] = {
                    "signal_to_background_ratio": None if sbr is None else round(sbr, 4),
                    "concentration_ratio": None if conc is None else round(conc, 4),
                }

                # C4 Repeatability: 2nd independent CPU run
                print(f"     Official CPU Repeatability Run 2 (threads={cpu_threads})...", flush=True)
                gc2 = compute_gradcam_for_preprocessed_volume_v2(
                    model_cpu,
                    pp.image,
                    pp.foreground_mask,
                    target_class=cls,
                    config=gc_cfg,
                    pred_labels_pp=pred_labels_pp,
                    device=cpu_device,
                )
                rest2 = restore_float_volume_to_native_v2(
                    gc2["heatmap_pp"],
                    pp.record,
                    reference_header=ref_header,
                    clip_range=(0.0, 1.0),
                    brain_mask_native=brain_mask_native,
                )
                hm2_native = rest2["heatmap_native"]
                rep_max_diff = float(np.max(np.abs(hm_native - hm2_native)))
                rep_corr = compute_map_correlations_v2(
                    hm_native, hm2_native, brain_mask_native, compute_spearman=False
                )
                row["repeatability"] = {
                    "run2_cpu_seconds": float(gc2["gradcam_only_runtime_seconds"]),
                    "max_abs_diff": rep_max_diff,
                    "pearson_r": rep_corr["pearson_r"],
                    "exact_match": bool(rep_max_diff <= 1e-5 and (rep_corr["pearson_r"] or 0.0) >= 0.9999),
                }
                del gc2, rest2, hm2_native
                gc.collect()

                # C6 Adebayo cascading parameter randomization (holding ORIGINAL fixed_target_support_pp fixed!)
                fixed_sup = gc1["target_support_pp"]
                print(f"     C6 Adebayo cascading randomization (seed={ADEBAYO_RANDOMIZATION_SEED_V2}, aux={aux_device})...", flush=True)
                rand_checks: Dict[str, Any] = {}
                for lvl, r_mdl, r_meta in (
                    ("top_decoder_cascade", rand_top_model, rand_top_meta),
                    ("full_model_cascade", rand_full_model, rand_full_meta),
                ):
                    gc_r = compute_swin_gradcam_vram_safe_v2(
                        r_mdl,
                        pp.image,
                        pp.foreground_mask,
                        target_class=cls,
                        config=gc_cfg,
                        fixed_target_support_pp=fixed_sup,
                        aux_device=aux_device,
                    )
                    if gc_r["status"] == "ok":
                        hm_r_nat = restore_float_volume_to_native_v2(
                            gc_r["heatmap_pp"],
                            pp.record,
                            reference_header=ref_header,
                            clip_range=(0.0, 1.0),
                            brain_mask_native=brain_mask_native,
                        )["heatmap_native"]
                        rcorr = compute_map_correlations_v2(
                            hm_native, hm_r_nat, brain_mask_native, compute_spearman=True
                        )
                        del hm_r_nat
                    else:
                        rcorr = {"pearson_r": None, "spearman_rho": None}
                    rand_checks[lvl] = {
                        "seed": ADEBAYO_RANDOMIZATION_SEED_V2,
                        "n_randomized_modules": int(r_meta["n_randomized_modules"]),
                        "randomized_param_fraction": float(r_meta["randomized_param_fraction"]),
                        "eval_device": gc_r.get("eval_device", str(gc_r.get("device", "cpu"))),
                        "status": gc_r["status"],
                        "raw_max": float(gc_r["raw_max"]),
                        "pearson_r": None if rcorr["pearson_r"] is None else round(rcorr["pearson_r"], 4),
                        "spearman_rho": None if rcorr["spearman_rho"] is None else round(rcorr["spearman_rho"], 4),
                    }
                    del gc_r
                    gc.collect()
                row["parameter_randomization"] = rand_checks

                # C7 Perturbation deletion sensitivity (Grad-CAM curve vs shared 3-seed random baseline)
                print(f"     C7 Perturbation deletion Grad-CAM curve (aux={aux_device})...", flush=True)
                active_brain_fg = pp.foreground_mask & gc1["active_window_mask_pp"]
                del_res = run_swin_perturbation_deletion_check_v2(
                    model_cpu,
                    pp.image,
                    gc1["heatmap_pp"],
                    target_class=cls,
                    fixed_support_pp=fixed_sup,
                    active_brain_fg_pp=active_brain_fg,
                    active_windows=gc1["active_windows"],
                    sw_config=sw_cfg,
                    fractions=DELETION_FRACTIONS_V2,
                    random_seeds=RANDOM_DELETION_SEEDS_V2,
                    aux_device=aux_device,
                    precomputed_baseline_and_random=shared_rand_by_cls.get(cls),
                )
                row["deletion_sensitivity"] = del_res

                metrics_note = (
                    f"CPU={gc_cpu_s:.1f}s [R2={row['repeatability']['run2_cpu_seconds']:.1f}s] | "
                    f"SBR={row['spatial_descriptors']['signal_to_background_ratio']} | "
                    f"Conc={row['spatial_descriptors']['concentration_ratio']} | "
                    f"AOPC_prob={del_res['gradcam']['aopc_prob']:.3f} vs Rnd={del_res['random_baseline_summary']['aopc_prob_mean']:.3f} "
                    f"(Δ={del_res['delta_aopc_prob']:+.3f}) | "
                    f"Adebayo_full r={rand_checks['full_model_cascade']['pearson_r']}"
                )
                print(f"     -> {metrics_note}", flush=True)
                present_rows_for_plot.append(row)
            else:
                metrics_note = (
                    f"Status={status} | n_support=0 | outside_brain_mass={geom['outside_brain_mass']} | "
                    f"CPU={gc_cpu_s:.3f}s | {gc1['status_reason']}"
                )
                print(f"     -> {metrics_note}", flush=True)

            if save_overlays:
                ov_path = overlays_dir / f"{cid}_cls{cls}_{cls_code}_overlay.png"
                save_native_gradcam_overlay_png_v2(
                    t1c_native=t1c_native,
                    t2f_native=t2f_native,
                    pred_native=pred_native,
                    heatmap_native=hm_native,
                    case_id=cid,
                    target_class=cls,
                    status=status,
                    target_layer_name=target_layer_name,
                    metrics_note=metrics_note,
                    output_path=ov_path,
                )
                row["overlay_png_path"] = str(ov_path)

            cls_ckpt_file.write_text(json.dumps(row, indent=2), encoding="utf-8")
            class_rows.append(row)
            all_eval_rows.append(row)
            del gc1, rest1
            gc.collect()

        # C5 Pairwise within-scan class sensitivity
        present_cls_ids = sorted(class_native_maps.keys())
        class_sensitivity_pairs: List[Dict[str, Any]] = []
        for i in range(len(present_cls_ids)):
            for j in range(i + 1, len(present_cls_ids)):
                ca, cb = present_cls_ids[i], present_cls_ids[j]
                corr = compute_map_correlations_v2(
                    class_native_maps[ca], class_native_maps[cb], brain_mask_native, compute_spearman=True
                )
                disp = compute_peak_displacement_mm_v2(
                    class_native_maps[ca], class_native_maps[cb], spacing_mm
                )
                pair_entry = {
                    "case_id": cid,
                    "class_a": ca,
                    "class_a_code": CLASS_CODES_V2[ca],
                    "class_b": cb,
                    "class_b_code": CLASS_CODES_V2[cb],
                    "pair_label": f"{CLASS_CODES_V2[ca]}_vs_{CLASS_CODES_V2[cb]}",
                    "pearson_r": None if corr["pearson_r"] is None else round(corr["pearson_r"], 4),
                    "spearman_rho": None if corr["spearman_rho"] is None else round(corr["spearman_rho"], 4),
                    "peak_displacement_mm": round(disp["peak_displacement_mm"], 2),
                    "peak_voxel_a": disp["peak_voxel_a"],
                    "peak_voxel_b": disp["peak_voxel_b"],
                }
                class_sensitivity_pairs.append(pair_entry)
                print(
                    f"  Pair {pair_entry['pair_label']}: r={pair_entry['pearson_r']} "
                    f"rho={pair_entry['spearman_rho']} peak_disp={pair_entry['peak_displacement_mm']:.1f}mm",
                    flush=True,
                )

        case_entry = {
            "case_id": cid,
            "patient_id": pid,
            "role": str(spec["role"]),
            "native_shape": list(t1c_native.shape),
            "spacing_mm": spacing_mm,
            "saved_swin_prediction_path": str(saved_pred_path),
            "saved_swin_prediction_roundtrip_diff_voxels": roundtrip_diff_voxels,
            "predicted_counts_native": pred_counts_native,
            "prediction_alignment": align_info,
            "class_evaluations": class_rows,
            "class_sensitivity_pairs": class_sensitivity_pairs,
        }
        ckpt_file.write_text(json.dumps(case_entry, indent=2), encoding="utf-8")
        case_results.append(case_entry)
        del t1c_native, t2f_native, brain_mask_native, pred_native, pred_labels_pp, pp, class_native_maps
        gc.collect()

    # 5. Verify strict weight immutability, hook cleanup, and eval() restoration
    final_param_hash = compute_model_param_sha256_v2(model_cpu)
    weights_unchanged = bool(initial_param_hash == final_param_hash)
    hooks_clean = all(
        len(m._forward_hooks) == 0 and len(m._backward_hooks) == 0 and len(m._backward_pre_hooks) == 0
        for m in model_cpu.modules()
    )
    eval_mode_restored = all(not m.training for m in model_cpu.modules())
    if not weights_unchanged:
        raise RuntimeError("CRITICAL: SwinUNETR weights mutated during Grad-CAM feasibility study!")

    summary_del_png: Optional[str] = None
    if save_overlays and present_rows_for_plot:
        summary_del_png = str(
            save_swin_deletion_summary_png_v2(
                present_rows_for_plot, overlays_dir / "summary_deletion_curves.png"
            )
        )

    present_evals = [r for r in all_eval_rows if r["status"] == "ok"]
    absent_evals = [r for r in all_eval_rows if r["status"] == "target_absent"]
    all_pairs = [p for c in case_results for p in c["class_sensitivity_pairs"]]

    gate = evaluate_swin_acceptance_criteria_v2(
        dry_run_report=dry_report,
        selected_layer=target_layer_name,
        all_eval_rows=all_eval_rows,
        all_pairs=all_pairs,
        weights_unchanged=weights_unchanged,
        hooks_clean=hooks_clean,
        eval_mode_restored=eval_mode_restored,
    )

    cpu_r1_list = [float(r["runtime_cpu"]["gradcam_only_cpu_seconds"]) for r in present_evals]
    cpu_r2_list = [float(r["repeatability"]["run2_cpu_seconds"]) for r in present_evals]

    agg = {
        "n_cases": len(case_results),
        "n_unique_patients": len({c["patient_id"] for c in case_results}),
        "n_present_class_evals": len(present_evals),
        "n_absent_class_evals": len(absent_evals),
        "n_uninformative_evals": len([r for r in all_eval_rows if r["status"] == "uninformative"]),
        "all_present_finite_0_1": all(
            r["all_finite"] and 0.0 <= float(r["native_min"]) <= float(r["native_max"]) <= 1.0
            for r in present_evals
        ),
        "all_absent_clean_zero": all(
            r["status"] == "target_absent" and float(r["native_max"]) == 0.0 and r["all_finite"]
            for r in absent_evals
        ),
        "all_native_geometry_verified": all(
            r["native_geometry"]["matches_native_shape"]
            and r["native_geometry"]["matches_native_axcodes"]
            and float(r["native_geometry"]["affine_max_diff"]) <= 1e-5
            and float(r["native_geometry"]["outside_brain_mass"]) == 0.0
            for r in all_eval_rows
        ),
        "all_repeatability_passed": all(r["repeatability"]["exact_match"] for r in present_evals),
        "max_repeatability_abs_diff": max(
            (float(r["repeatability"]["max_abs_diff"]) for r in present_evals), default=0.0
        ),
        "mean_class_pair_pearson_r": round(
            float(np.mean([p["pearson_r"] for p in all_pairs if p["pearson_r"] is not None])), 4
        ) if all_pairs else None,
        "mean_class_pair_spearman_rho": round(
            float(np.mean([p["spearman_rho"] for p in all_pairs if p["spearman_rho"] is not None])), 4
        ) if all_pairs else None,
        "mean_class_pair_peak_displacement_mm": round(
            float(np.mean([p["peak_displacement_mm"] for p in all_pairs])), 2
        ) if all_pairs else None,
        "mean_adebayo_top_pearson_r": round(
            float(
                np.mean([
                    r["parameter_randomization"]["top_decoder_cascade"]["pearson_r"]
                    for r in present_evals
                    if r["parameter_randomization"]["top_decoder_cascade"]["pearson_r"] is not None
                ])
            ),
            4,
        ) if present_evals else None,
        "mean_adebayo_full_pearson_r": round(
            float(
                np.mean([
                    r["parameter_randomization"]["full_model_cascade"]["pearson_r"]
                    for r in present_evals
                    if r["parameter_randomization"]["full_model_cascade"]["pearson_r"] is not None
                ])
            ),
            4,
        ) if present_evals else None,
        "max_adebayo_full_pearson_r": round(
            float(
                max(
                    r["parameter_randomization"]["full_model_cascade"]["pearson_r"]
                    for r in present_evals
                    if r["parameter_randomization"]["full_model_cascade"]["pearson_r"] is not None
                )
            ),
            4,
        ) if present_evals else None,
        "mean_gradcam_aopc_prob": round(
            float(np.mean([r["deletion_sensitivity"]["gradcam"]["aopc_prob"] for r in present_evals])), 4
        ) if present_evals else None,
        "mean_random_aopc_prob": round(
            float(np.mean([r["deletion_sensitivity"]["random_baseline_summary"]["aopc_prob_mean"] for r in present_evals])), 4
        ) if present_evals else None,
        "mean_delta_aopc_prob": round(
            float(np.mean([r["deletion_sensitivity"]["delta_aopc_prob"] for r in present_evals])), 4
        ) if present_evals else None,
        "n_gradcam_beats_random_prob": int(
            sum(1 for r in present_evals if r["deletion_sensitivity"]["gradcam_beats_random_prob"])
        ),
        "mean_gradcam_aopc_logit": round(
            float(np.mean([r["deletion_sensitivity"]["gradcam"]["aopc_logit"] for r in present_evals])), 4
        ) if present_evals else None,
        "mean_random_aopc_logit": round(
            float(np.mean([r["deletion_sensitivity"]["random_baseline_summary"]["aopc_logit_mean"] for r in present_evals])), 4
        ) if present_evals else None,
        "mean_delta_aopc_logit": round(
            float(np.mean([r["deletion_sensitivity"]["delta_aopc_logit"] for r in present_evals])), 4
        ) if present_evals else None,
        "n_gradcam_beats_random_logit": int(
            sum(1 for r in present_evals if r["deletion_sensitivity"]["gradcam_beats_random_logit"])
        ),
        "cpu_runtime_summary": {
            "cpu_threads": int(cpu_threads),
            "async_median_limit_seconds": ASYNC_CPU_MEDIAN_LIMIT_SECONDS_V2,
            "async_max_limit_seconds": ASYNC_CPU_MAX_LIMIT_SECONDS_V2,
            "run1_median_gradcam_cpu_seconds": round(float(np.median(cpu_r1_list)), 2) if cpu_r1_list else None,
            "run1_mean_gradcam_cpu_seconds": round(float(np.mean(cpu_r1_list)), 2) if cpu_r1_list else None,
            "run1_min_gradcam_cpu_seconds": round(float(np.min(cpu_r1_list)), 2) if cpu_r1_list else None,
            "run1_max_gradcam_cpu_seconds": round(float(np.max(cpu_r1_list)), 2) if cpu_r1_list else None,
            "run2_median_gradcam_cpu_seconds": round(float(np.median(cpu_r2_list)), 2) if cpu_r2_list else None,
            "run2_mean_gradcam_cpu_seconds": round(float(np.mean(cpu_r2_list)), 2) if cpu_r2_list else None,
            "run2_max_gradcam_cpu_seconds": round(float(np.max(cpu_r2_list)), 2) if cpu_r2_list else None,
            "n_present_within_120s": int(sum(1 for t in cpu_r1_list if t <= ASYNC_CPU_MEDIAN_LIMIT_SECONDS_V2)),
            "n_present_within_180s": int(sum(1 for t in cpu_r1_list if t <= ASYNC_CPU_MAX_LIMIT_SECONDS_V2)),
        },
        "model_weights_strictly_immutable": weights_unchanged,
        "hooks_strictly_cleaned": hooks_clean,
        "eval_mode_restored": eval_mode_restored,
        "model_param_sha256": final_param_hash,
    }

    report = {
        "feasibility_version": GRADCAM_SWIN_FEASIBILITY_V2_VERSION,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "outer_test_locked": True,
        "partition": "fold0_inner_val_only",
        "model_provenance": model_prov,
        "gradcam_config": gc_cfg.to_dict(),
        "aux_device_requested": str(aux_device),
        "cpu_threads": int(cpu_threads),
        "deletion_fractions": list(DELETION_FRACTIONS_V2),
        "random_deletion_seeds": list(RANDOM_DELETION_SEEDS_V2),
        "adebayo_randomization_seed": ADEBAYO_RANDOMIZATION_SEED_V2,
        "adebayo_randomization_meta": {
            "top_decoder_cascade": {
                k: v for k, v in rand_top_meta.items() if k != "randomized_modules"
            },
            "full_model_cascade": {
                k: v for k, v in rand_full_meta.items() if k != "randomized_modules"
            },
        },
        "scientific_framing_disclaimer": (
            "These metrics evaluate predeclared C1-C8 technical sanity, sensitivity, and "
            "workstation practicality checks ONLY. Passing does NOT establish clinical "
            "validity, radiologist agreement, diagnostic faithfulness, or external generalization."
        ),
        "dry_run_report_path": str(dry_report_path),
        "summary_deletion_png_path": summary_del_png,
        "acceptance_gate_c1_c8": gate,
        "aggregate_summary": agg,
        "cases": case_results,
        "total_study_wall_seconds": round(time.perf_counter() - study_t0, 2),
    }

    out_json = output_dir / "gradcam_swin_feasibility_results.json"
    out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(
        f"\n[swin-feasibility] Completed in {report['total_study_wall_seconds']:.1f}s -> {out_json} | "
        f"VERDICT: {gate['verdict']} (failed={gate['failed_criteria']})",
        flush=True,
    )
    return report


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_SWIN_CHECKPOINT_PATH)
    parser.add_argument("--raw-data-dir", type=Path, default=DEFAULT_RAW_DATA_DIR)
    parser.add_argument("--saved-predictions-dir", type=Path, default=DEFAULT_SWIN_PREDICTIONS_DIR)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST_PATH)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_SWIN_OUTPUT_DIR)
    parser.add_argument("--target-layer", type=str, default=DEFAULT_SWIN_TARGET_LAYER_V2)
    parser.add_argument("--aux-device", type=str, default="auto", choices=("auto", "cpu", "cuda"))
    parser.add_argument("--cpu-threads", type=int, default=4)
    parser.add_argument("--no-niftis", action="store_true")
    parser.add_argument("--no-overlays", action="store_true")
    parser.add_argument("--reuse-dry-run", type=Path, default=None)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args(argv)

    run_gradcam_swin_feasibility_study_v2(
        checkpoint_path=args.checkpoint,
        raw_data_dir=args.raw_data_dir,
        saved_predictions_dir=args.saved_predictions_dir,
        manifest_path=args.manifest,
        output_dir=args.output_dir,
        target_layer_name=args.target_layer,
        aux_device_mode=args.aux_device,
        cpu_threads=args.cpu_threads,
        save_niftis=not args.no_niftis,
        save_overlays=not args.no_overlays,
        reuse_dry_run_path=args.reuse_dry_run,
        resume=args.resume,
    )


if __name__ == "__main__":
    main()
