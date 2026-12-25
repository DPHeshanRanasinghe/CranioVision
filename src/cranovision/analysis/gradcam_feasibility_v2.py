"""
CranioVision — Bounded Fold 0 Inner-Validation Feasibility Study for Corrected
5-Class Attention U-Net M3E Grad-CAM (v2).

Scope & Scientific Boundaries
-----------------------------
- Target model ONLY: frozen 5-class Attention U-Net M3E
  (``baseline_full_instancenorm``, epoch 16 ``best.pt``).
- Partition lock: strictly Fold 0 inner-validation scans from
  ``data/splits/brats_gli_2024_5fold_patient_grouped_v1.json``. Outer-test
  patients/scans (41 scans / 8 patients) are strictly locked and rejected by
  an explicit guard.
- Sanity & sensitivity checks ONLY:
  1. Dry-run activation/gradient audit across candidate decoder & bottleneck layers.
  2. Finite ``[0, 1]`` range, non-triviality on present targets, clean
     ``target_absent`` zero-map handling on predicted-absent classes.
  3. Exact native-space geometry alignment (shape, affine, axcodes, 0 outside-brain mass).
  4. Repeatability (2 independent CPU runs: max abs diff, Pearson r).
  5. Target-class sensitivity (pairwise Pearson r, Spearman rho, peak displacement mm).
  6. Adebayo cascading parameter randomization (fixed seed ``20260511``) holding
     the ORIGINAL predicted support ``Omega_c`` and scalar objective strictly fixed.
  7. Perturbation deletion sensitivity (top-Grad-CAM vs. 3-seed random-voxel
     baseline ``[20260501, 20260502, 20260503]`` inside the exact same
     active-patch brain foreground, budget ``(0.05, 0.10, 0.20, 0.30, 0.50)``,
     zeroing all 4 z-scored MRI channels, holding original ``Omega_c`` fixed).
  8. Exact local CPU wall-clock runtime per scan/class compared against the
     ``60 s`` interactive opt-in time limit.
- Passing these sanity and sensitivity checks does NOT establish clinical
  validity, diagnostic faithfulness, or cross-site generalization.
"""
from __future__ import annotations

import argparse
import copy
import gc
import os
import hashlib
import json
import math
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
from scipy import stats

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
from ..inference.gradcam_v2 import (
    DEFAULT_TARGET_LAYER_V2,
    DRY_RUN_CANDIDATE_LAYERS_V2,
    M3E_EXPECTED_CHECKPOINT_SHA256,
    GradCAMConfigV2,
    _pad_volume_for_roi_v2,
    compute_gradcam_for_preprocessed_volume_v2,
    dry_run_target_layers_v2,
    load_frozen_m3e_model_v2,
    restore_float_volume_to_native_v2,
)
from ..inference.sliding_window_v2 import (
    SlidingWindowConfigV2,
    make_blend_weight_3d,
    sliding_window_infer_v2,
)

GRADCAM_FEASIBILITY_V2_VERSION = "cranovision_gradcam_feasibility_v2.0.0"

DELETION_FRACTIONS_V2: Tuple[float, ...] = (0.05, 0.10, 0.20, 0.30, 0.50)
RANDOM_DELETION_SEEDS_V2: Tuple[int, ...] = (20260501, 20260502, 20260503)
ADEBAYO_RANDOMIZATION_SEED_V2: int = 20260511
INTERACTIVE_CPU_LIMIT_SECONDS_V2: float = 60.0

# Deterministic, bounded Fold 0 inner-validation cohort (5 distinct patients;
# outer-test partition strictly untouched).
FEASIBILITY_CASE_SPECS_V2: Tuple[Dict[str, Any], ...] = (
    {
        "case_id": "BraTS-GLI-02194-103",
        "patient_id": "BraTS-GLI-02194",
        "role": "Rich 4-class predicted-present multi-compartment scan (ET, RC, SNFH, NETC all present)",
        "target_classes": (3, 4, 2, 1),
    },
    {
        "case_id": "BraTS-GLI-02608-105",
        "patient_id": "BraTS-GLI-02608",
        "role": "Multi-compartment predicted-present scan with substantial ET, RC, and SNFH",
        "target_classes": (3, 4, 2),
    },
    {
        "case_id": "BraTS-GLI-02609-101",
        "patient_id": "BraTS-GLI-02609",
        "role": "Enhancing-dominant predicted-present scan with NETC present",
        "target_classes": (3, 1),
    },
    {
        "case_id": "BraTS-GLI-02092-103",
        "patient_id": "BraTS-GLI-02092",
        "role": "Post-resection scan with predicted-ABSENT ET & NETC and predicted-present RC & SNFH",
        "target_classes": (3, 1, 4, 2),
    },
    {
        "case_id": "BraTS-GLI-02247-104",
        "patient_id": "BraTS-GLI-02247",
        "role": "Second post-resection scan with predicted-ABSENT ET and predicted-present RC",
        "target_classes": (3, 4),
    },
)

_REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_RAW_DATA_DIR = Path(
    os.getenv("CRANIOVISION_DATA_DIR", str(_REPO_ROOT / "data" / "raw" / "BraTS2024_small_dataset"))
)
DEFAULT_M3E_CHECKPOINT_PATH = Path(
    os.getenv(
        "CRANIOVISION_ATTENTION_CHECKPOINT",
        str(_REPO_ROOT / "outputs" / "m3e_kaggle_recovered" / "m3e_fold0_instancenorm_cew5_50ep" / "checkpoints" / "best.pt"),
    )
)
DEFAULT_M3E_PREDICTIONS_DIR = Path(
    os.getenv(
        "CRANIOVISION_M3E_PREDICTIONS_DIR",
        str(_REPO_ROOT / "outputs" / "m3e_kaggle_recovered" / "m3e_fold0_instancenorm_cew5_50ep" / "post_eval" / "best_checkpoint" / "predictions"),
    )
)
DEFAULT_OUTPUT_DIR = _REPO_ROOT / "outputs" / "gradcam_m3e_feasibility"


# ══════════════════════════════════════════════════════════════════════════════
# SPATIAL DESCRIPTORS & CORRELATION UTILITIES
# ══════════════════════════════════════════════════════════════════════════════

def compute_signal_background_ratio_v2(
    heatmap: np.ndarray,
    target_mask: np.ndarray,
    brain_mask: np.ndarray,
) -> Optional[float]:
    """Mean heatmap inside predicted target support divided by mean inside remaining brain."""
    tgt = np.asarray(target_mask, dtype=bool)
    bg = np.asarray(brain_mask, dtype=bool) & ~tgt
    if not tgt.any() or not bg.any():
        return None
    sig = float(np.mean(heatmap[tgt]))
    bg_mean = float(np.mean(heatmap[bg]))
    if bg_mean <= 1e-12:
        return float("inf") if sig > 0.0 else None
    return float(sig / bg_mean)


def compute_concentration_ratio_v2(
    heatmap: np.ndarray,
    target_mask: np.ndarray,
    brain_mask: Optional[np.ndarray] = None,
) -> Optional[float]:
    """Fraction of total heatmap mass (within brain) falling inside predicted target support."""
    tgt = np.asarray(target_mask, dtype=bool)
    if brain_mask is not None:
        bm = np.asarray(brain_mask, dtype=bool)
        total = float(np.sum(heatmap[bm]))
        inside = float(np.sum(heatmap[tgt & bm]))
    else:
        total = float(np.sum(heatmap))
        inside = float(np.sum(heatmap[tgt]))
    if total <= 1e-12:
        return None
    return float(inside / total)


def compute_map_correlations_v2(
    map_a: np.ndarray,
    map_b: np.ndarray,
    mask: np.ndarray,
    *,
    compute_spearman: bool = True,
) -> Dict[str, Optional[float]]:
    """Compute Pearson r and (optionally) Spearman rho over boolean ``mask``."""
    m = np.asarray(mask, dtype=bool)
    va = np.asarray(map_a[m], dtype=np.float64)
    vb = np.asarray(map_b[m], dtype=np.float64)
    if va.size < 2:
        return {"pearson_r": None, "spearman_rho": None}
    std_a = float(np.std(va))
    std_b = float(np.std(vb))
    if std_a <= 1e-12 or std_b <= 1e-12:
        return {"pearson_r": None, "spearman_rho": None}
    pearson_r = float(np.corrcoef(va, vb)[0, 1])
    spearman_rho: Optional[float] = None
    if compute_spearman:
        res = stats.spearmanr(va, vb)
        val = float(res.statistic)
        spearman_rho = val if math.isfinite(val) else None
    return {
        "pearson_r": pearson_r if math.isfinite(pearson_r) else None,
        "spearman_rho": spearman_rho,
    }


def compute_peak_displacement_mm_v2(
    map_a: np.ndarray,
    map_b: np.ndarray,
    spacing_mm: Sequence[float],
) -> Dict[str, Any]:
    """Return peak voxel coordinates and Euclidean displacement in mm between two 3D maps."""
    idx_a = np.unravel_index(int(np.argmax(map_a)), map_a.shape)
    idx_b = np.unravel_index(int(np.argmax(map_b)), map_b.shape)
    sp = np.asarray(spacing_mm, dtype=np.float64)
    diff_mm = (np.asarray(idx_a, dtype=np.float64) - np.asarray(idx_b, dtype=np.float64)) * sp
    return {
        "peak_voxel_a": [int(i) for i in idx_a],
        "peak_voxel_b": [int(i) for i in idx_b],
        "peak_displacement_mm": float(np.linalg.norm(diff_mm)),
    }


# ══════════════════════════════════════════════════════════════════════════════
# ADEBAYO CASCADING PARAMETER RANDOMIZATION (FIXED ORIGINAL SUPPORT)
# ══════════════════════════════════════════════════════════════════════════════

def build_cascading_randomized_model_v2(
    trained_model: nn.Module,
    *,
    level: str = "full_model_cascade",
    seed: int = ADEBAYO_RANDOMIZATION_SEED_V2,
) -> Tuple[nn.Module, List[str]]:
    """
    Create a deep-copied model with deterministic Adebayo-style top-down
    cascading parameter randomization. Never mutates ``trained_model``.

    Supported levels:
      - ``"top_decoder_cascade"``: randomizes classification head ``model.2.conv``
        plus top decoder merge block ``model.1.merge.*``.
      - ``"full_model_cascade"``: cascades from ``model.2.conv`` through all
        ``Conv3d``, ``ConvTranspose3d``, ``PReLU``, and affine ``InstanceNorm3d``
        modules in reverse top-down order.
    """
    if level not in ("top_decoder_cascade", "full_model_cascade"):
        raise ValueError(f"Unsupported randomization level {level!r}.")

    rand_model = copy.deepcopy(trained_model).cpu()
    gen = torch.Generator(device="cpu").manual_seed(int(seed))

    top_prefixes = ("model.2", "model.1.merge")
    # Collect parameter-bearing modules in reverse named_modules order (top-down from head)
    named_mods = list(rand_model.named_modules())
    randomized_names: List[str] = []

    with torch.no_grad():
        for name, mod in reversed(named_mods):
            if not name:
                continue
            if level == "top_decoder_cascade" and not any(
                name == p or name.startswith(p + ".") for p in top_prefixes
            ):
                continue
            if isinstance(mod, (nn.Conv3d, nn.ConvTranspose3d)):
                fan_in = mod.weight.shape[1] * int(np.prod(mod.weight.shape[2:]))
                std = math.sqrt(2.0 / max(fan_in, 1))
                w_rand = torch.randn(mod.weight.shape, generator=gen, dtype=mod.weight.dtype) * std
                mod.weight.copy_(w_rand)
                if mod.bias is not None:
                    b_rand = torch.randn(mod.bias.shape, generator=gen, dtype=mod.bias.dtype) * 0.05
                    mod.bias.copy_(b_rand)
                randomized_names.append(name)
            elif isinstance(mod, nn.InstanceNorm3d) and getattr(mod, "affine", False):
                if mod.weight is not None:
                    w_rand = 1.0 + 0.1 * torch.randn(mod.weight.shape, generator=gen, dtype=mod.weight.dtype)
                    mod.weight.copy_(w_rand)
                if mod.bias is not None:
                    b_rand = 0.1 * torch.randn(mod.bias.shape, generator=gen, dtype=mod.bias.dtype)
                    mod.bias.copy_(b_rand)
                randomized_names.append(name)
            elif isinstance(mod, nn.PReLU):
                w_rand = 0.05 + 0.45 * torch.rand(mod.weight.shape, generator=gen, dtype=mod.weight.dtype)
                mod.weight.copy_(w_rand)
                randomized_names.append(name)

    rand_model.eval()
    return rand_model, randomized_names


# ══════════════════════════════════════════════════════════════════════════════
# PERTURBATION DELETION SENSITIVITY (FIXED ORIGINAL SUPPORT + 3-SEED RANDOM BASELINE)
# ══════════════════════════════════════════════════════════════════════════════

def _eval_active_windows_support_scores_v2(
    model: nn.Module,
    image_pp: np.ndarray,
    *,
    target_class: int,
    fixed_support_pp: np.ndarray,
    active_windows: Sequence[Sequence[int]],
    sw_config: SlidingWindowConfigV2,
    device: torch.device,
) -> Dict[str, float]:
    """
    Evaluate mean target-class logit and mean target-class softmax probability
    strictly over ``fixed_support_pp`` by running ``no_grad()`` FP32 forward
    passes over ``active_windows`` and Gaussian-blending logits identically to
    ``sliding_window_infer_v2``.
    """
    arr = torch.from_numpy(np.ascontiguousarray(image_pp, dtype=np.float32)).unsqueeze(0)
    orig_spatial = tuple(int(s) for s in arr.shape[2:])
    roi = tuple(int(s) for s in sw_config.roi_size)
    vol, pad_before, _ = _pad_volume_for_roi_v2(arr, roi)
    work_spatial = tuple(int(s) for s in vol.shape[2:])

    blend_w = make_blend_weight_3d(
        roi,
        blend_mode=sw_config.blend_mode,
        sigma_scale=sw_config.sigma_scale,
        device=device,
    )
    acc_logits = torch.zeros((1, NUM_CLASSES_V2, *work_spatial), dtype=torch.float32, device=device)
    acc_weights = torch.zeros((1, 1, *work_spatial), dtype=torch.float32, device=device)

    was_training = model.training
    model.eval()
    try:
        with torch.no_grad():
            for sx, sy, sz in active_windows:
                patch = vol[:, :, sx : sx + roi[0], sy : sy + roi[1], sz : sz + roi[2]].to(device)
                out = model(patch).float()
                acc_logits[:, :, sx : sx + roi[0], sy : sy + roi[1], sz : sz + roi[2]] += out * blend_w
                acc_weights[:, :, sx : sx + roi[0], sy : sy + roi[1], sz : sz + roi[2]] += blend_w
                del patch, out
    finally:
        if was_training:
            model.train()

    sl_unpad = (
        slice(pad_before[0], pad_before[0] + orig_spatial[0]),
        slice(pad_before[1], pad_before[1] + orig_spatial[1]),
        slice(pad_before[2], pad_before[2] + orig_spatial[2]),
    )
    acc_logits_u = acc_logits[:, :, sl_unpad[0], sl_unpad[1], sl_unpad[2]]
    acc_weights_u = acc_weights[:, :, sl_unpad[0], sl_unpad[1], sl_unpad[2]]

    sup_t = torch.from_numpy(np.ascontiguousarray(fixed_support_pp, dtype=bool)).to(device)
    sup_weights = acc_weights_u[0, 0][sup_t]
    if float(sup_weights.min().item()) <= 0.0:
        raise RuntimeError("Fixed support voxel not covered by active_windows.")
    # Gather (5, N_sup) blended logits strictly at fixed_support_pp voxels
    sup_logits = acc_logits_u[0, :, sup_t] / sup_weights.unsqueeze(0)  # (5, N_sup)
    sup_probs = torch.softmax(sup_logits, dim=0)
    mean_logit = float(sup_logits[target_class].mean().item())
    sum_logit = float(sup_logits[target_class].sum().item())
    mean_prob = float(sup_probs[target_class].mean().item())
    del acc_logits, acc_weights, acc_logits_u, acc_weights_u, sup_logits, sup_probs, sup_t
    return {
        "mean_prob": mean_prob,
        "mean_logit": mean_logit,
        "sum_logit": sum_logit,
    }


def run_perturbation_deletion_check_v2(
    model: nn.Module,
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
    device: torch.device = torch.device("cpu"),
) -> Dict[str, Any]:
    """
    Perturbation deletion sensitivity check holding the ORIGINAL predicted
    support ``fixed_support_pp`` and active-window objective fixed.

    Compares progressive top-Grad-CAM voxel zeroing (all 4 z-scored channels -> 0.0)
    against a random-voxel deletion baseline averaged over ``random_seeds``,
    strictly within the identical ``active_brain_fg_pp`` pool.
    """
    t0 = time.perf_counter()
    pool_flat_idx = np.flatnonzero(active_brain_fg_pp.ravel())
    n_pool = int(pool_flat_idx.size)
    if n_pool == 0 or not np.any(fixed_support_pp):
        raise ValueError("Empty active brain foreground or empty fixed support for deletion check.")

    baseline = _eval_active_windows_support_scores_v2(
        model,
        image_pp,
        target_class=target_class,
        fixed_support_pp=fixed_support_pp,
        active_windows=active_windows,
        sw_config=sw_config,
        device=device,
    )
    base_prob = float(baseline["mean_prob"])
    base_logit = float(baseline["mean_logit"])

    def _run_curve(order_in_pool: np.ndarray) -> Dict[str, Any]:
        perturbed = np.array(image_pp, dtype=np.float32, copy=True)
        flat_view = perturbed.reshape(perturbed.shape[0], -1)
        prob_vals: List[float] = []
        prob_rel_drops: List[float] = []
        logit_vals: List[float] = []
        logit_drops: List[float] = []
        n_done = 0
        for frac in fractions:
            n_target = int(round(float(frac) * n_pool))
            n_target = max(1, min(n_pool, n_target))
            step_idx = pool_flat_idx[order_in_pool[n_done:n_target]]
            flat_view[:, step_idx] = 0.0
            n_done = n_target

            sc = _eval_active_windows_support_scores_v2(
                model,
                perturbed,
                target_class=target_class,
                fixed_support_pp=fixed_support_pp,
                active_windows=active_windows,
                sw_config=sw_config,
                device=device,
            )
            p_cur = float(sc["mean_prob"])
            l_cur = float(sc["mean_logit"])
            prob_vals.append(p_cur)
            prob_rel_drops.append(
                (base_prob - p_cur) / base_prob if base_prob > 1e-8 else float("nan")
            )
            logit_vals.append(l_cur)
            logit_drops.append(base_logit - l_cur)

        return {
            "mean_prob_curve": [round(x, 6) for x in prob_vals],
            "prob_rel_drop_curve": [round(x, 6) for x in prob_rel_drops],
            "aopc_prob": float(np.mean(prob_rel_drops)),
            "mean_logit_curve": [round(x, 6) for x in logit_vals],
            "logit_drop_curve": [round(x, 6) for x in logit_drops],
            "aopc_logit": float(np.mean(logit_drops)),
        }

    # 1. Top-Grad-CAM deletion (stable descending sort for deterministic tie-breaking)
    pool_scores = heatmap_pp.ravel()[pool_flat_idx]
    gradcam_order = np.argsort(-pool_scores, kind="mergesort")
    gc_curve = _run_curve(gradcam_order)

    # 2. Random-voxel deletion baseline across fixed seeds in the EXACT same pool
    rand_curves: Dict[str, Dict[str, Any]] = {}
    for seed in random_seeds:
        rng = np.random.default_rng(int(seed))
        rand_order = rng.permutation(n_pool)
        rand_curves[str(int(seed))] = _run_curve(rand_order)

    rand_aopc_probs = [rand_curves[str(int(s))]["aopc_prob"] for s in random_seeds]
    rand_aopc_logits = [rand_curves[str(int(s))]["aopc_logit"] for s in random_seeds]
    rand_prob_mean = float(np.mean(rand_aopc_probs))
    rand_prob_std = float(np.std(rand_aopc_probs))
    rand_logit_mean = float(np.mean(rand_aopc_logits))
    rand_logit_std = float(np.std(rand_aopc_logits))

    # Mean random drop curve per fraction (for plotting)
    rand_mean_prob_drop_curve = [
        round(
            float(np.mean([rand_curves[str(int(s))]["prob_rel_drop_curve"][i] for s in random_seeds])),
            6,
        )
        for i in range(len(fractions))
    ]
    rand_mean_logit_drop_curve = [
        round(
            float(np.mean([rand_curves[str(int(s))]["logit_drop_curve"][i] for s in random_seeds])),
            6,
        )
        for i in range(len(fractions))
    ]

    return {
        "fractions": [float(f) for f in fractions],
        "random_seeds": [int(s) for s in random_seeds],
        "perturbation_pool": "active_patch_brain_foreground",
        "perturbation_operator": "zero_all_4_zscored_mri_channels",
        "n_pool_voxels": n_pool,
        "n_fixed_support_voxels": int(np.count_nonzero(fixed_support_pp)),
        "eval_device": str(device),
        "baseline_mean_prob": round(base_prob, 6),
        "baseline_mean_logit": round(base_logit, 6),
        "gradcam": gc_curve,
        "random_baseline_by_seed": rand_curves,
        "random_baseline_summary": {
            "aopc_prob_mean": round(rand_prob_mean, 6),
            "aopc_prob_std": round(rand_prob_std, 6),
            "aopc_logit_mean": round(rand_logit_mean, 6),
            "aopc_logit_std": round(rand_logit_std, 6),
            "mean_prob_rel_drop_curve": rand_mean_prob_drop_curve,
            "mean_logit_drop_curve": rand_mean_logit_drop_curve,
        },
        "delta_aopc_prob": round(float(gc_curve["aopc_prob"]) - rand_prob_mean, 6),
        "delta_aopc_logit": round(float(gc_curve["aopc_logit"]) - rand_logit_mean, 6),
        "gradcam_beats_random_prob": bool(float(gc_curve["aopc_prob"]) > rand_prob_mean),
        "gradcam_beats_random_logit": bool(float(gc_curve["aopc_logit"]) > rand_logit_mean),
        "runtime_seconds": round(time.perf_counter() - t0, 2),
    }


# ══════════════════════════════════════════════════════════════════════════════
# OVERLAY VISUALIZATIONS (NATIVE SPACE)
# ══════════════════════════════════════════════════════════════════════════════

def _window_slice(sl: np.ndarray) -> np.ndarray:
    nz = sl[sl > 0]
    if nz.size == 0:
        return np.zeros_like(sl, dtype=np.float32)
    lo, hi = np.percentile(nz, [1.0, 99.5])
    if hi <= lo:
        return np.zeros_like(sl, dtype=np.float32)
    return np.clip((sl - lo) / (hi - lo), 0.0, 1.0).astype(np.float32)


def save_native_gradcam_overlay_png_v2(
    *,
    t1c_native: np.ndarray,
    t2f_native: np.ndarray,
    pred_native: np.ndarray,
    heatmap_native: np.ndarray,
    case_id: str,
    target_class: int,
    status: str,
    target_layer_name: str,
    metrics_note: str,
    output_path: Path,
) -> Path:
    """Render an axial/coronal/sagittal native-space Grad-CAM overlay panel."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    cls_code = CLASS_CODES_V2[target_class]
    cls_mask = (pred_native == target_class)

    if status == "ok" and float(np.max(heatmap_native)) > 0.0:
        cx, cy, cz = [int(i) for i in np.unravel_index(int(np.argmax(heatmap_native)), heatmap_native.shape)]
    elif np.any(cls_mask):
        coords = np.argwhere(cls_mask)
        cx, cy, cz = [int(round(v)) for v in coords.mean(axis=0)]
    elif np.any(pred_native > 0):
        coords = np.argwhere(pred_native > 0)
        cx, cy, cz = [int(round(v)) for v in coords.mean(axis=0)]
    else:
        cx, cy, cz = [s // 2 for s in t1c_native.shape]

    fig, axes = plt.subplots(2, 3, figsize=(13.5, 8.6), dpi=140)
    views = [
        ("Axial (z=%d)" % cz, np.rot90(t1c_native[:, :, cz]), np.rot90(t2f_native[:, :, cz]), np.rot90(cls_mask[:, :, cz]), np.rot90(heatmap_native[:, :, cz])),
        ("Coronal (y=%d)" % cy, np.rot90(t1c_native[:, cy, :]), np.rot90(t2f_native[:, cy, :]), np.rot90(cls_mask[:, cy, :]), np.rot90(heatmap_native[:, cy, :])),
        ("Sagittal (x=%d)" % cx, np.rot90(t1c_native[cx, :, :]), np.rot90(t2f_native[cx, :, :]), np.rot90(cls_mask[cx, :, :]), np.rot90(heatmap_native[cx, :, :])),
    ]

    for col, (title, t1_sl, fl_sl, m_sl, hm_sl) in enumerate(views):
        ax_top = axes[0, col]
        ax_top.imshow(_window_slice(t1_sl), cmap="gray")
        if np.any(m_sl):
            ax_top.contour(m_sl.astype(float), levels=[0.5], colors=["#00E5FF"], linewidths=1.1)
        ax_top.set_title(f"{title} — T1c + Pred {cls_code}", fontsize=10)
        ax_top.axis("off")

        ax_bot = axes[1, col]
        ax_bot.imshow(_window_slice(fl_sl if target_class == 2 else t1_sl), cmap="gray")
        if status == "ok" and float(np.max(hm_sl)) > 0.0:
            masked_hm = np.ma.masked_where(hm_sl <= 0.05, hm_sl)
            ax_bot.imshow(masked_hm, cmap="inferno", alpha=0.62, vmin=0.0, vmax=1.0)
        if np.any(m_sl):
            ax_bot.contour(m_sl.astype(float), levels=[0.5], colors=["#00E5FF"], linewidths=0.9)
        ax_bot.set_title(
            f"{title} — Grad-CAM ({'ABSENT/ZERO' if status != 'ok' else target_layer_name})",
            fontsize=9.5,
        )
        ax_bot.axis("off")

    fig.suptitle(
        f"{case_id} | Target: {target_class} ({cls_code}) | Status: {status.upper()} | Layer: {target_layer_name}\n"
        f"{metrics_note}",
        fontsize=10.5,
        fontweight="bold",
    )
    plt.tight_layout(rect=[0, 0.01, 1, 0.93])
    fig.savefig(str(output_path), bbox_inches="tight")
    plt.close(fig)
    return output_path


def save_deletion_summary_png_v2(
    present_rows: Sequence[Mapping[str, Any]],
    output_path: Path,
) -> Path:
    """Plot Grad-CAM deletion vs. 3-seed random deletion curves across all present tests."""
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
        ax.plot(fracs, gc_drop, marker="o", linewidth=2.0, color="#DC2626", label=f"Grad-CAM (AOPC={del_info['gradcam']['aopc_prob']:.3f})")
        ax.plot(fracs, rnd_drop, marker="s", linestyle="--", linewidth=1.6, color="#4B5563", label=f"Random 3-seed (AOPC={del_info['random_baseline_summary']['aopc_prob_mean']:.3f})")
        ax.set_title(f"{row['case_id']}\n{row['target_class_code']} (ΔAOPC={del_info['delta_aopc_prob']:+.3f})", fontsize=8.8)
        ax.set_xlabel("% Active Brain Voxels Zeroed", fontsize=8)
        ax.set_ylabel("Rel. Target Prob Drop", fontsize=8)
        ax.set_ylim(-0.05, 1.05)
        ax.grid(alpha=0.25)
        ax.legend(fontsize=7.2, loc="lower right")

    for idx in range(n, nrows * ncols):
        axes[idx // ncols, idx % ncols].axis("off")

    fig.suptitle(
        "Attention U-Net M3E Grad-CAM Perturbation Deletion Sensitivity vs. 3-Seed Random Baseline\n"
        "(Fixed Original Predicted Support Ω_c; Active-Patch Brain Foreground; 4-Channel Zeroing)",
        fontsize=10.5,
        fontweight="bold",
    )
    plt.tight_layout(rect=[0, 0.01, 1, 0.94])
    fig.savefig(str(output_path), bbox_inches="tight")
    plt.close(fig)
    return output_path


# ══════════════════════════════════════════════════════════════════════════════
# FULL FEASIBILITY STUDY RUNNER
# ══════════════════════════════════════════════════════════════════════════════

def run_gradcam_m3e_feasibility_study_v2(
    *,
    checkpoint_path: Path = DEFAULT_M3E_CHECKPOINT_PATH,
    raw_data_dir: Path = DEFAULT_RAW_DATA_DIR,
    saved_predictions_dir: Optional[Path] = DEFAULT_M3E_PREDICTIONS_DIR,
    manifest_path: Path = DEFAULT_MANIFEST_PATH,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    target_layer_name: str = DEFAULT_TARGET_LAYER_V2,
    case_specs: Sequence[Mapping[str, Any]] = FEASIBILITY_CASE_SPECS_V2,
    perturbation_device: str = "auto",
    save_niftis: bool = True,
    save_overlays: bool = True,
    reuse_dry_run_path: Optional[Path] = None,
    resume: bool = False,
) -> Dict[str, Any]:
    """
    Execute the complete bounded Fold 0 inner-validation Grad-CAM feasibility
    study for frozen Attention U-Net M3E and write JSON + NIfTI + PNG artifacts
    strictly under ``output_dir``.
    """
    study_t0 = time.perf_counter()
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    heatmaps_dir = output_dir / "heatmaps"
    overlays_dir = output_dir / "overlays"
    heatmaps_dir.mkdir(parents=True, exist_ok=True)
    overlays_dir.mkdir(parents=True, exist_ok=True)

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

    # 2. Load frozen M3E model on CPU (and verify SHA-256 + manifest SHA-256)
    cpu_device = torch.device("cpu")
    if perturbation_device == "auto":
        aux_device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
    else:
        aux_device = torch.device(perturbation_device)

    print(f"[feasibility] Loading frozen M3E checkpoint on CPU (aux_device={aux_device})...", flush=True)
    model_cpu, model_prov = load_frozen_m3e_model_v2(
        checkpoint_path,
        preset_name="baseline_full_instancenorm",
        manifest_path=manifest_path,
        expected_checkpoint_sha256=M3E_EXPECTED_CHECKPOINT_SHA256,
        device=cpu_device,
    )
    # Snapshot initial weight checksum to prove strict immutability at end of study
    initial_param_hash = hashlib.sha256(
        b"".join(p.detach().cpu().numpy().tobytes() for p in model_cpu.parameters())
    ).hexdigest()

    # 3. Dry run on real Fold 0 inner-val 128^3 patch (first case)
    dry_report_path = output_dir / "dry_run_report.json"
    if reuse_dry_run_path is not None and Path(reuse_dry_run_path).is_file():
        print(f"[feasibility] Reusing verified dry-run report from {reuse_dry_run_path}...", flush=True)
        dry_report = json.loads(Path(reuse_dry_run_path).read_text(encoding="utf-8"))
        if Path(reuse_dry_run_path).resolve() != dry_report_path.resolve():
            dry_report_path.write_text(json.dumps(dry_report, indent=2), encoding="utf-8")
    else:
        dry_cid = selected_cids[0]
        print(f"[feasibility] Running Task 1 dry run on 128^3 patch from {dry_cid}...", flush=True)
        dry_paths = resolve_case_paths_v2(Path(raw_data_dir) / dry_cid, dry_cid, require_label=False)
        dry_loaded = load_case_v2(dry_paths, case_id=dry_cid, include_label=False)
        dry_pp = preprocess_loaded_case(dry_loaded, include_label=False)
        dry_patch = torch.from_numpy(dry_pp.image[:, 0:128, 0:128, 0:128].copy()).unsqueeze(0)
        del dry_loaded, dry_pp
        gc.collect()
        with torch.no_grad():
            dry_pred = model_cpu(dry_patch).argmax(dim=1)[0]
        orig_threads = torch.get_num_threads()
        torch.set_num_threads(min(2, orig_threads))
        try:
            dry_report = dry_run_target_layers_v2(
                model_cpu,
                candidate_layers=DRY_RUN_CANDIDATE_LAYERS_V2,
                target_class=2,
                input_patch=dry_patch,
                support_mask=(dry_pred == 2),
                device=cpu_device,
            )
        finally:
            torch.set_num_threads(orig_threads)
        dry_report["dry_run_case_id"] = dry_cid
        dry_report["patch_predicted_class_counts"] = {
            CLASS_CODES_V2[c]: int((dry_pred == c).sum().item()) for c in range(NUM_CLASSES_V2)
        }
        dry_report["selected_target_layer"] = target_layer_name
        dry_report["selection_rationale"] = (
            "Pre-InstanceNorm *.merge.conv layers suffer exact mathematical zero-mean gradient "
            "cancellation (sum dS/dA_k == 0 -> |GAP(grad)| ~ 1e-8) due to MONAI's InstanceNorm3d "
            "in merge.adn.N. Deeper post-ADN model.1.submodule.1.merge (64^3) collapses on focal "
            "ET/NETC classes (SBR=0.00). Post-ADN model.1.merge (128^3, 32 channels) yields finite, "
            "non-degenerate, class-specific maps across all 4 foreground classes and fits local CPU RAM/latency."
        )
        dry_report_path.write_text(json.dumps(dry_report, indent=2), encoding="utf-8")
        del dry_patch, dry_pred
        gc.collect()
    for c_rec in dry_report["candidates"]:
        if c_rec.get("present"):
            print(
                f"  [dry-run] {c_rec['layer_name']:68s} act={c_rec['activation_shape']} "
                f"gap/g={c_rec['gap_to_grad_ratio']:.2e} raw_max={c_rec['patch_raw_max']:.3e} "
                f"collapsed={c_rec['instancenorm_gap_collapsed']}",
                flush=True,
            )

    # Pre-build deterministic Adebayo randomized models (CPU copies, moved to aux_device when used)
    print(f"[feasibility] Building Adebayo randomized models (seed={ADEBAYO_RANDOMIZATION_SEED_V2})...", flush=True)
    rand_top_model, rand_top_layers = build_cascading_randomized_model_v2(
        model_cpu, level="top_decoder_cascade", seed=ADEBAYO_RANDOMIZATION_SEED_V2
    )
    rand_full_model, rand_full_layers = build_cascading_randomized_model_v2(
        model_cpu, level="full_model_cascade", seed=ADEBAYO_RANDOMIZATION_SEED_V2
    )

    sw_cfg = SlidingWindowConfigV2(
        roi_size=(128, 128, 128),
        overlap=0.5,
        blend_mode="gaussian",
        sigma_scale=0.125,
        sw_batch_size=1,
        use_amp=False,
    )
    gc_cfg = GradCAMConfigV2(
        target_layer_name=target_layer_name,
        sw_config=sw_cfg,
        min_raw_max=1e-8,
        use_downstream_only_grad=True,
    )

    case_results: List[Dict[str, Any]] = []
    all_eval_rows: List[Dict[str, Any]] = []
    present_rows_for_plot: List[Dict[str, Any]] = []
    cases_ckpt_dir = output_dir / "cases"
    class_ckpt_dir = output_dir / "class_ckpts"
    cases_ckpt_dir.mkdir(parents=True, exist_ok=True)
    class_ckpt_dir.mkdir(parents=True, exist_ok=True)

    for spec in case_specs:
        cid = str(spec["case_id"])
        pid = str(spec["patient_id"])
        tclasses = [int(c) for c in spec["target_classes"]]
        ckpt_file = cases_ckpt_dir / f"{cid}.json"
        if resume and ckpt_file.is_file():
            print(f"\n[feasibility] === Resuming completed case {cid} from {ckpt_file.name} ===", flush=True)
            cached_case = json.loads(ckpt_file.read_text(encoding="utf-8"))
            case_results.append(cached_case)
            for row in cached_case["class_evaluations"]:
                all_eval_rows.append(row)
                if row["status"] == "ok":
                    present_rows_for_plot.append(row)
            continue
        print(f"\n[feasibility] === Case {cid} (patient={pid}, classes={tclasses}) ===", flush=True)

        # Image-only load & preprocess (seg NEVER read)
        cpaths = resolve_case_paths_v2(Path(raw_data_dir) / cid, cid, require_label=False)
        loaded = load_case_v2(cpaths, case_id=cid, include_label=False)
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

        # Exact local CPU prediction pass (one-time per scan, cached on --resume)
        pred_cache_file = cases_ckpt_dir / f"{cid}_pred_cache.npz"
        if resume and pred_cache_file.is_file():
            pcache = np.load(str(pred_cache_file))
            pred_labels_pp = pcache["pred_labels_pp"].astype(LABEL_DTYPE_V2)
            pred_cpu_s = float(pcache["pred_cpu_s"])
            pcache.close()
            pred_native_nii = restore_label_to_native_nifti(
                pred_labels_pp[None], pp.record, reference_header=ref_header
            )
            pred_native = np.asarray(pred_native_nii.dataobj, dtype=LABEL_DTYPE_V2)
            del pred_native_nii
            print(f"  Resumed cached CPU prediction ({pred_cpu_s:.2f}s)", flush=True)
        else:
            t_pred0 = time.perf_counter()
            pred_res = sliding_window_infer_v2(model_cpu, pp.image, config=sw_cfg, device=cpu_device)
            pred_cpu_s = round(time.perf_counter() - t_pred0, 3)
            pred_labels_pp = pred_res["pred_labels_pp"][0]
            pred_native_nii = restore_label_to_native_nifti(
                pred_res["pred_labels_pp"], pp.record, reference_header=ref_header
            )
            pred_native = np.asarray(pred_native_nii.dataobj, dtype=LABEL_DTYPE_V2)
            del pred_res, pred_native_nii
            np.savez_compressed(
                str(pred_cache_file),
                pred_labels_pp=pred_labels_pp,
                pred_cpu_s=np.float64(pred_cpu_s),
            )
            gc.collect()

        # Optional cross-check against saved M3E recovered native prediction
        saved_pred_match: Optional[bool] = None
        saved_pred_diff_voxels: Optional[int] = None
        if saved_predictions_dir is not None:
            sp_file = Path(saved_predictions_dir) / f"{cid}_pred_native.nii.gz"
            if sp_file.is_file():
                sp_arr = np.asarray(nib.load(str(sp_file)).dataobj, dtype=LABEL_DTYPE_V2)
                diff_v = int(np.count_nonzero(sp_arr != pred_native))
                saved_pred_diff_voxels = diff_v
                saved_pred_match = bool(diff_v == 0)
                del sp_arr

        pred_counts_native = {
            CLASS_CODES_V2[c]: int(np.count_nonzero(pred_native == c)) for c in range(NUM_CLASSES_V2)
        }
        print(
            f"  CPU prediction: {pred_cpu_s:.2f}s | counts={pred_counts_native} | "
            f"saved_pred_diff_vox={saved_pred_diff_voxels}",
            flush=True,
        )

        # Per-class Grad-CAM + checks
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
                    class_native_maps[cls] = np.asarray(
                        nib.load(str(nifti_out)).dataobj, dtype=np.float32
                    )
                    present_rows_for_plot.append(cached_row)
                class_rows.append(cached_row)
                all_eval_rows.append(cached_row)
                continue

            print(f"  -- Class {cls} ({cls_code}): CPU Run 1...", flush=True)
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
            total_cold_cpu_s = round(pred_cpu_s + gc_cpu_s, 3)

            row: Dict[str, Any] = {
                "case_id": cid,
                "patient_id": pid,
                "target_class": cls,
                "target_class_code": cls_code,
                "target_layer_name": target_layer_name,
                "status": status,
                "status_reason": gc1["status_reason"],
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
                    "prediction_cpu_seconds": pred_cpu_s,
                    "gradcam_only_cpu_seconds": gc_cpu_s,
                    "cold_total_cpu_seconds": total_cold_cpu_s,
                    "interactive_limit_seconds": INTERACTIVE_CPU_LIMIT_SECONDS_V2,
                    "within_60s_gradcam_only": bool(gc_cpu_s <= INTERACTIVE_CPU_LIMIT_SECONDS_V2),
                    "within_60s_cold_with_pred": bool(total_cold_cpu_s <= INTERACTIVE_CPU_LIMIT_SECONDS_V2),
                },
            }

            if status == "ok":
                class_native_maps[cls] = hm_native
                # Spatial descriptors
                sbr = compute_signal_background_ratio_v2(hm_native, pred_native == cls, brain_mask_native)
                conc = compute_concentration_ratio_v2(hm_native, pred_native == cls, brain_mask_native)
                row["spatial_descriptors"] = {
                    "signal_to_background_ratio": None if sbr is None else round(sbr, 4),
                    "concentration_ratio": None if conc is None else round(conc, 4),
                }

                # Repeatability: 2nd independent CPU run
                print(f"     CPU Repeatability Run 2...", flush=True)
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
                    "exact_match": bool(rep_max_diff <= 1e-6),
                }
                del gc2, rest2, hm2_native

                # Adebayo cascading parameter randomization (holding ORIGINAL fixed_target_support_pp fixed!)
                fixed_sup = gc1["target_support_pp"]
                print(f"     Adebayo cascading randomization ({aux_device})...", flush=True)
                rand_checks: Dict[str, Any] = {}
                for lvl, r_mdl, r_layers in (
                    ("top_decoder_cascade", rand_top_model, rand_top_layers),
                    ("full_model_cascade", rand_full_model, rand_full_layers),
                ):
                    r_mdl_dev = r_mdl.to(aux_device)
                    gc_r = compute_gradcam_for_preprocessed_volume_v2(
                        r_mdl_dev,
                        pp.image,
                        pp.foreground_mask,
                        target_class=cls,
                        config=gc_cfg,
                        fixed_target_support_pp=fixed_sup,
                        device=aux_device,
                    )
                    r_mdl_dev.to("cpu")
                    if aux_device.type == "cuda":
                        torch.cuda.empty_cache()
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
                        "n_randomized_modules": len(r_layers),
                        "status": gc_r["status"],
                        "raw_max": float(gc_r["raw_max"]),
                        "pearson_r": None if rcorr["pearson_r"] is None else round(rcorr["pearson_r"], 4),
                        "spearman_rho": None if rcorr["spearman_rho"] is None else round(rcorr["spearman_rho"], 4),
                    }
                    del gc_r
                row["parameter_randomization"] = rand_checks

                # Perturbation deletion sensitivity (holding ORIGINAL fixed_target_support_pp fixed!)
                print(f"     Perturbation deletion AOPC vs 3-seed random baseline ({aux_device})...", flush=True)
                active_brain_fg = pp.foreground_mask & gc1["active_window_mask_pp"]
                model_aux = model_cpu.to(aux_device)
                del_res = run_perturbation_deletion_check_v2(
                    model_aux,
                    pp.image,
                    gc1["heatmap_pp"],
                    target_class=cls,
                    fixed_support_pp=fixed_sup,
                    active_brain_fg_pp=active_brain_fg,
                    active_windows=gc1["active_windows"],
                    sw_config=sw_cfg,
                    fractions=DELETION_FRACTIONS_V2,
                    random_seeds=RANDOM_DELETION_SEEDS_V2,
                    device=aux_device,
                )
                model_cpu.to(cpu_device)
                if aux_device.type == "cuda":
                    torch.cuda.empty_cache()
                row["deletion_sensitivity"] = del_res

                metrics_note = (
                    f"CPU={gc_cpu_s:.1f}s (cold={total_cold_cpu_s:.1f}s) | "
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

        # Pairwise target-class sensitivity on all present classes within this case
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
            "prediction_cpu_seconds": pred_cpu_s,
            "predicted_counts_native": pred_counts_native,
            "saved_m3e_prediction_exact_match": saved_pred_match,
            "saved_m3e_prediction_diff_voxels": saved_pred_diff_voxels,
            "class_evaluations": class_rows,
            "class_sensitivity_pairs": class_sensitivity_pairs,
        }
        ckpt_file.write_text(json.dumps(case_entry, indent=2), encoding="utf-8")
        case_results.append(case_entry)
        del t1c_native, t2f_native, brain_mask_native, pred_native, pred_labels_pp, pp, class_native_maps
        gc.collect()

    # Verify strict model weight immutability across entire study
    final_param_hash = hashlib.sha256(
        b"".join(p.detach().cpu().numpy().tobytes() for p in model_cpu.parameters())
    ).hexdigest()
    weights_unchanged = bool(initial_param_hash == final_param_hash)
    if not weights_unchanged:
        raise RuntimeError("CRITICAL: Model weights mutated during Grad-CAM feasibility study!")

    summary_del_png: Optional[str] = None
    if save_overlays and present_rows_for_plot:
        summary_del_png = str(
            save_deletion_summary_png_v2(
                present_rows_for_plot, overlays_dir / "summary_deletion_curves.png"
            )
        )

    # Aggregate summary metrics
    present_evals = [r for r in all_eval_rows if r["status"] == "ok"]
    absent_evals = [r for r in all_eval_rows if r["status"] == "target_absent"]
    all_pairs = [p for c in case_results for p in c["class_sensitivity_pairs"]]

    agg = {
        "n_cases": len(case_results),
        "n_unique_patients": len({c["patient_id"] for c in case_results}),
        "n_present_class_evals": len(present_evals),
        "n_absent_class_evals": len(absent_evals),
        "n_uninformative_evals": len([r for r in all_eval_rows if r["status"] == "uninformative"]),
        "all_present_finite_0_1": all(
            r["all_finite"] and 0.0 <= r["native_min"] and r["native_max"] <= 1.0
            for r in present_evals
        ),
        "all_absent_clean_zero": all(
            r["status"] == "target_absent" and r["native_max"] == 0.0 and r["all_finite"]
            for r in absent_evals
        ),
        "all_native_geometry_verified": all(
            r["native_geometry"]["matches_native_shape"]
            and r["native_geometry"]["matches_native_axcodes"]
            and r["native_geometry"]["affine_max_diff"] <= 1e-5
            and r["native_geometry"]["outside_brain_mass"] == 0.0
            for r in all_eval_rows
        ),
        "all_repeatability_exact": all(
            r["repeatability"]["exact_match"] for r in present_evals
        ),
        "max_repeatability_abs_diff": max(
            (r["repeatability"]["max_abs_diff"] for r in present_evals), default=0.0
        ),
        "mean_class_pair_pearson_r": round(
            float(np.mean([p["pearson_r"] for p in all_pairs if p["pearson_r"] is not None])), 4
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
            "interactive_limit_seconds": INTERACTIVE_CPU_LIMIT_SECONDS_V2,
            "mean_prediction_cpu_seconds": round(
                float(np.mean([c["prediction_cpu_seconds"] for c in case_results])), 2
            ),
            "mean_gradcam_only_cpu_seconds": round(
                float(np.mean([r["runtime_cpu"]["gradcam_only_cpu_seconds"] for r in present_evals])), 2
            ) if present_evals else None,
            "max_gradcam_only_cpu_seconds": round(
                float(max(r["runtime_cpu"]["gradcam_only_cpu_seconds"] for r in present_evals)), 2
            ) if present_evals else None,
            "n_present_within_60s_gradcam_only": int(
                sum(1 for r in present_evals if r["runtime_cpu"]["within_60s_gradcam_only"])
            ),
            "mean_cold_total_cpu_seconds": round(
                float(np.mean([r["runtime_cpu"]["cold_total_cpu_seconds"] for r in present_evals])), 2
            ) if present_evals else None,
            "n_present_within_60s_cold_with_pred": int(
                sum(1 for r in present_evals if r["runtime_cpu"]["within_60s_cold_with_pred"])
            ),
        },
        "model_weights_strictly_immutable": weights_unchanged,
        "model_param_sha256": final_param_hash,
    }

    report = {
        "feasibility_version": GRADCAM_FEASIBILITY_V2_VERSION,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "outer_test_locked": True,
        "partition": "fold0_inner_val_only",
        "model_provenance": model_prov,
        "gradcam_config": gc_cfg.to_dict(),
        "perturbation_eval_device": str(aux_device),
        "deletion_fractions": list(DELETION_FRACTIONS_V2),
        "random_deletion_seeds": list(RANDOM_DELETION_SEEDS_V2),
        "adebayo_randomization_seed": ADEBAYO_RANDOMIZATION_SEED_V2,
        "scientific_framing_disclaimer": (
            "These metrics evaluate technical sanity and sensitivity checks ONLY "
            "(finiteness, geometry alignment, repeatability, class sensitivity, parameter-randomization "
            "sensitivity, and input-deletion sensitivity vs. random baseline). They do NOT establish "
            "clinical validity, radiologist agreement, diagnostic faithfulness, or external generalization."
        ),
        "dry_run_report_path": str(dry_report_path),
        "summary_deletion_png_path": summary_del_png,
        "aggregate_summary": agg,
        "cases": case_results,
        "total_study_wall_seconds": round(time.perf_counter() - study_t0, 2),
    }

    out_json = output_dir / "gradcam_feasibility_results.json"
    out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\n[feasibility] Completed in {report['total_study_wall_seconds']:.1f}s -> {out_json}", flush=True)
    return report


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_M3E_CHECKPOINT_PATH)
    parser.add_argument("--raw-data-dir", type=Path, default=DEFAULT_RAW_DATA_DIR)
    parser.add_argument("--saved-predictions-dir", type=Path, default=DEFAULT_M3E_PREDICTIONS_DIR)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST_PATH)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--target-layer", type=str, default=DEFAULT_TARGET_LAYER_V2)
    parser.add_argument("--perturbation-device", type=str, default="auto", choices=("auto", "cpu", "cuda"))
    parser.add_argument("--no-niftis", action="store_true")
    parser.add_argument("--no-overlays", action="store_true")
    parser.add_argument("--reuse-dry-run", type=Path, default=None)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args(argv)

    run_gradcam_m3e_feasibility_study_v2(
        checkpoint_path=args.checkpoint,
        raw_data_dir=args.raw_data_dir,
        saved_predictions_dir=args.saved_predictions_dir,
        manifest_path=args.manifest,
        output_dir=args.output_dir,
        target_layer_name=args.target_layer,
        perturbation_device=args.perturbation_device,
        save_niftis=not args.no_niftis,
        save_overlays=not args.no_overlays,
        reuse_dry_run_path=args.reuse_dry_run,
        resume=args.resume,
    )


if __name__ == "__main__":
    main()
