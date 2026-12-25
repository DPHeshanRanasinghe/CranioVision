"""
CranioVision — Bounded Fold 0 Inner-Validation Feasibility Study for Corrected
5-Class nnU-Net v2 Grad-CAM (50-Epoch Fold 0 Pilot, ``3d_fullres``).

Scope & Scientific Boundaries
-----------------------------
- Target model ONLY: frozen 50-epoch Fold 0 nnU-Net v2 pilot
  (``nnUNetTrainer_50epochs_SaveEveryEpoch__nnUNetPlans__3d_fullres``,
  ``fold_0/checkpoint_best.pth``, ``nnunetv2==2.6.4``).
- Partition lock: strictly the 5 predeclared Fold 0 inner-validation scans
  (5 distinct patients; 12 predicted-present + 3 predicted-absent = 15
  case-class evaluations) from ``GRADCAM_MULTIMODEL_ACCEPTANCE_CRITERIA.md``.
  The 41-scan / 8-patient outer-test partition is strictly locked and rejected
  by an explicit guard.
- Target support source: nnU-Net v2's OWN saved Fold 0 validation predictions
  (NEVER ground-truth reference labels), aligned onto nnU-Net's exact
  preprocessed grid.
- Evaluates predeclared acceptance criteria C1–C8 strictly and outputs an
  unambiguous per-model verdict (``CONDITIONAL GO`` vs. ``NO-GO``).
- Epistemic boundary: passing C1–C8 confirms technical sanity and sensitivity
  checks ONLY; clinical validity, diagnostic utility, and external
  generalization remain open.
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
from acvl_utils.cropping_and_padding.padding import pad_nd_image

from ..data.labels_v2 import CLASS_CODES_V2, NUM_CLASSES_V2
from ..data.patient_splits import DEFAULT_MANIFEST_PATH
from ..data.preprocessing_v2 import load_verified_manifest_v2, resolve_case_paths_v2
from ..inference.gradcam_nnunet_v2 import (
    DEFAULT_NNUNET_TARGET_LAYER_V2,
    NNUNET_DRY_RUN_CANDIDATE_LAYERS_V2,
    NNUNET_POST_IN_CANDIDATE_LAYERS_V2,
    NNUNetGradCAMConfigV2,
    compute_gradcam_for_preprocessed_volume_nnunet_v2,
    compute_nnunet_gaussian_weight_v2,
    dry_run_nnunet_target_layers_v2,
    load_frozen_nnunet_model_v2,
    preprocess_case_and_align_prediction_nnunet_v2,
    restore_float_volume_to_native_nnunet_v2,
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

GRADCAM_NNUNET_FEASIBILITY_V2_VERSION = "cranovision_gradcam_nnunet_feasibility_v2.0.0"

# C8 predeclared asynchronous workstation CPU practicality thresholds
C8_MEDIAN_CPU_LIMIT_SECONDS = 120.0
C8_MAX_CPU_LIMIT_SECONDS = 180.0

_REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_RAW_DATA_DIR = Path(
    os.getenv("CRANIOVISION_DATA_DIR", str(_REPO_ROOT / "data" / "raw" / "BraTS2024_small_dataset"))
)
DEFAULT_NNUNET_MODEL_FOLDER = Path(
    os.getenv(
        "CRANIOVISION_NNUNET_FOLDER",
        str(
            _REPO_ROOT
            / "outputs"
            / "nnunet_fold0_kaggle_recovered"
            / "outputs"
            / "nnunet_v2_fold0_pilot"
            / "nnUNet_results"
            / "Dataset501_CranioVisionBraTSF0"
            / "nnUNetTrainer_50epochs_SaveEveryEpoch__nnUNetPlans__3d_fullres"
        ),
    )
)
DEFAULT_NNUNET_VAL_PREDICTIONS_DIR = DEFAULT_NNUNET_MODEL_FOLDER / "fold_0" / "validation"
DEFAULT_OUTPUT_DIR = _REPO_ROOT / "outputs" / "gradcam_nnunet_feasibility"


def _param_sha256(model: nn.Module) -> str:
    return hashlib.sha256(
        b"".join(p.detach().cpu().numpy().tobytes() for p in model.parameters())
    ).hexdigest()


def _resolve_saved_prediction_file(predictions_dir: Path, case_id: str) -> Path:
    for ext in (".nii", ".nii.gz"):
        cand = Path(predictions_dir) / f"{case_id}{ext}"
        if cand.is_file():
            return cand
    raise FileNotFoundError(
        f"Saved nnU-Net prediction file not found for {case_id} under {predictions_dir}."
    )


# ══════════════════════════════════════════════════════════════════════════════
# ADEBAYO CASCADING PARAMETER RANDOMIZATION FOR NNU-NET V2 (FIXED SUPPORT)
# ══════════════════════════════════════════════════════════════════════════════

def build_cascading_randomized_nnunet_v2(
    trained_model: nn.Module,
    *,
    level: str = "full_model_cascade",
    seed: int = ADEBAYO_RANDOMIZATION_SEED_V2,
) -> Tuple[nn.Module, List[str]]:
    """
    Create a deep-copied nnU-Net ``PlainConvUNet`` with deterministic
    Adebayo-style top-down cascading parameter randomization. Never mutates
    ``trained_model``.

    Supported levels:
      - ``"top_decoder_cascade"``: randomizes full-res segmentation head
        ``decoder.seg_layers.4`` plus penultimate full-res decoder stage
        ``decoder.stages.4.*``.
      - ``"full_model_cascade"``: cascades top-down across all ``Conv3d``,
        ``ConvTranspose3d``, and affine ``InstanceNorm3d`` modules in reverse
        ``named_modules()`` order.
    """
    if level not in ("top_decoder_cascade", "full_model_cascade"):
        raise ValueError(f"Unsupported randomization level {level!r}.")

    rand_model = copy.deepcopy(trained_model).cpu()
    gen = torch.Generator(device="cpu").manual_seed(int(seed))

    top_prefixes = ("decoder.seg_layers.4", "decoder.stages.4")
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
    if hasattr(rand_model, "decoder") and hasattr(rand_model.decoder, "deep_supervision"):
        rand_model.decoder.deep_supervision = False
    return rand_model, randomized_names


# ══════════════════════════════════════════════════════════════════════════════
# PERTURBATION DELETION SENSITIVITY (FIXED ORIGINAL SUPPORT + 3-SEED RANDOM)
# ══════════════════════════════════════════════════════════════════════════════

def _eval_active_windows_support_scores_nnunet_v2(
    model: nn.Module,
    image_pp: np.ndarray,
    *,
    target_class: int,
    fixed_support_pp: np.ndarray,
    active_windows: Sequence[Sequence[int]],
    config: NNUNetGradCAMConfigV2,
    device: torch.device,
    use_amp: bool = False,
) -> Dict[str, Any]:
    """
    Evaluate mean target-class logit and mean target-class softmax probability
    strictly over ``fixed_support_pp`` using nnU-Net v2's exact padding,
    ``active_windows``, and Gaussian patch weights.

    Accumulation tensors stay on CPU so GPU peak VRAM stays < 1.8 GB on a 4 GB
    GTX 1650. Automatically falls back to CPU FP32 if CUDA raises an OOM error.
    """
    patch_size = tuple(int(s) for s in config.patch_size)
    data_t = torch.from_numpy(np.ascontiguousarray(image_pp, dtype=np.float32))
    data_pad, slicer_revert = pad_nd_image(
        data_t, patch_size, "constant", {"value": 0}, True, None
    )
    work_spatial = tuple(int(s) for s in data_pad.shape[1:])

    gauss_w = compute_nnunet_gaussian_weight_v2(
        patch_size, sigma_scale=config.gaussian_sigma_scale, device=torch.device("cpu")
    )[None, None]  # (1, 1, pD, pH, pW)

    def _run_on_device(run_dev: torch.device, run_amp: bool) -> Tuple[torch.Tensor, torch.Tensor]:
        acc_logits = torch.zeros((1, NUM_CLASSES_V2, *work_spatial), dtype=torch.float32)
        acc_weights = torch.zeros((1, 1, *work_spatial), dtype=torch.float32)
        was_training = model.training
        orig_dev = next(model.parameters()).device
        if orig_dev != run_dev:
            model.to(run_dev)
        model.eval()
        try:
            with torch.no_grad():
                for sx, sy, sz in active_windows:
                    sl = (
                        slice(sx, sx + patch_size[0]),
                        slice(sy, sy + patch_size[1]),
                        slice(sz, sz + patch_size[2]),
                    )
                    patch = data_pad[:, sl[0], sl[1], sl[2]].unsqueeze(0).to(run_dev)
                    if run_amp and run_dev.type == "cuda":
                        with torch.amp.autocast("cuda", dtype=torch.float16):
                            out = model(patch)
                    else:
                        out = model(patch)
                    if isinstance(out, (list, tuple)):
                        out = out[0]
                    out_cpu = out.float().cpu()
                    acc_logits[:, :, sl[0], sl[1], sl[2]] += out_cpu * gauss_w
                    acc_weights[:, :, sl[0], sl[1], sl[2]] += gauss_w
                    del patch, out, out_cpu
        finally:
            if was_training:
                model.train()
            if run_dev.type == "cuda":
                torch.cuda.empty_cache()
        return acc_logits, acc_weights

    actual_device = device
    actual_amp = bool(use_amp and device.type == "cuda")
    try:
        acc_logits, acc_weights = _run_on_device(actual_device, actual_amp)
    except RuntimeError as exc:
        if actual_device.type == "cuda" and "out of memory" in str(exc).lower():
            model.to("cpu")
            torch.cuda.empty_cache()
            gc.collect()
            actual_device = torch.device("cpu")
            actual_amp = False
            acc_logits, acc_weights = _run_on_device(actual_device, False)
        else:
            raise

    sl_unpad = tuple(slicer_revert[1:])
    acc_logits_u = acc_logits[:, :, sl_unpad[0], sl_unpad[1], sl_unpad[2]]
    acc_weights_u = acc_weights[:, :, sl_unpad[0], sl_unpad[1], sl_unpad[2]]

    sup_t = torch.from_numpy(np.ascontiguousarray(fixed_support_pp, dtype=bool))
    sup_weights = acc_weights_u[0, 0][sup_t]
    if float(sup_weights.min().item()) <= 0.0:
        raise RuntimeError("Fixed support voxel not covered by active_windows.")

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
        "actual_device": str(actual_device),
        "actual_amp": actual_amp,
    }


def run_perturbation_deletion_check_nnunet_v2(
    model: nn.Module,
    image_pp: np.ndarray,
    heatmap_pp: np.ndarray,
    *,
    target_class: int,
    fixed_support_pp: np.ndarray,
    active_brain_fg_pp: np.ndarray,
    active_windows: Sequence[Sequence[int]],
    config: NNUNetGradCAMConfigV2,
    fractions: Sequence[float] = DELETION_FRACTIONS_V2,
    random_seeds: Sequence[int] = RANDOM_DELETION_SEEDS_V2,
    device: torch.device = torch.device("cpu"),
    use_amp: bool = False,
) -> Dict[str, Any]:
    """
    Perturbation deletion sensitivity check holding the ORIGINAL nnU-Net v2
    predicted support ``fixed_support_pp`` and active-window objective fixed.

    Zeroes all 4 z-scored MRI channels inside ``active_brain_fg_pp`` in
    descending Grad-CAM order vs. 3-seed random-voxel deletion order.
    """
    t0 = time.perf_counter()
    pool_flat_idx = np.flatnonzero(active_brain_fg_pp.ravel())
    n_pool = int(pool_flat_idx.size)
    if n_pool == 0 or not np.any(fixed_support_pp):
        raise ValueError("Empty active brain foreground or empty fixed support for deletion check.")

    cur_dev = device
    cur_amp = bool(use_amp and device.type == "cuda")

    baseline = _eval_active_windows_support_scores_nnunet_v2(
        model,
        image_pp,
        target_class=target_class,
        fixed_support_pp=fixed_support_pp,
        active_windows=active_windows,
        config=config,
        device=cur_dev,
        use_amp=cur_amp,
    )
    if baseline["actual_device"] == "cpu" and cur_dev.type == "cuda":
        cur_dev = torch.device("cpu")
        cur_amp = False

    base_prob = float(baseline["mean_prob"])
    base_logit = float(baseline["mean_logit"])

    def _run_curve(order_in_pool: np.ndarray) -> Dict[str, Any]:
        nonlocal cur_dev, cur_amp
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

            sc = _eval_active_windows_support_scores_nnunet_v2(
                model,
                perturbed,
                target_class=target_class,
                fixed_support_pp=fixed_support_pp,
                active_windows=active_windows,
                config=config,
                device=cur_dev,
                use_amp=cur_amp,
            )
            if sc["actual_device"] == "cpu" and cur_dev.type == "cuda":
                cur_dev = torch.device("cpu")
                cur_amp = False
            p_cur = float(sc["mean_prob"])
            l_cur = float(sc["mean_logit"])
            prob_vals.append(p_cur)
            prob_rel_drops.append(
                (base_prob - p_cur) / base_prob if base_prob > 1e-8 else float("nan")
            )
            logit_vals.append(l_cur)
            logit_drops.append(base_logit - l_cur)

        del perturbed
        gc.collect()
        return {
            "mean_prob_curve": [round(x, 6) for x in prob_vals],
            "prob_rel_drop_curve": [round(x, 6) for x in prob_rel_drops],
            "aopc_prob": float(np.mean(prob_rel_drops)),
            "mean_logit_curve": [round(x, 6) for x in logit_vals],
            "logit_drop_curve": [round(x, 6) for x in logit_drops],
            "aopc_logit": float(np.mean(logit_drops)),
        }

    pool_scores = heatmap_pp.ravel()[pool_flat_idx]
    gradcam_order = np.argsort(-pool_scores, kind="mergesort")
    gc_curve = _run_curve(gradcam_order)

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
        "eval_device": str(cur_dev),
        "eval_amp_fp16": bool(cur_amp),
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


def save_nnunet_deletion_summary_png_v2(
    present_rows: Sequence[Mapping[str, Any]],
    output_path: Path,
) -> Path:
    """Plot nnU-Net v2 Grad-CAM deletion vs. 3-seed random deletion curves."""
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
        "nnU-Net v2 (50-Epoch Fold 0 Pilot) Grad-CAM Perturbation Deletion vs. 3-Seed Random Baseline\n"
        "(Fixed Original Saved nnU-Net Support Ω_c; Active-Patch Brain Foreground; 4-Channel Zeroing)",
        fontsize=10.5,
        fontweight="bold",
    )
    plt.tight_layout(rect=[0, 0.01, 1, 0.94])
    fig.savefig(str(output_path), bbox_inches="tight")
    plt.close(fig)
    return output_path


# ══════════════════════════════════════════════════════════════════════════════
# PREDECLARED C1–C8 ACCEPTANCE GATE EVALUATION
# ══════════════════════════════════════════════════════════════════════════════

def evaluate_c1_to_c8_criteria_nnunet_v2(
    *,
    dry_report: Mapping[str, Any],
    selected_layer: str,
    all_eval_rows: Sequence[Mapping[str, Any]],
    case_results: Sequence[Mapping[str, Any]],
    weights_unchanged: bool,
    hooks_clean: bool,
    eval_mode_restored: bool,
) -> Dict[str, Any]:
    """
    Evaluate all 8 predeclared acceptance criteria (C1–C8) from
    ``research/training/GRADCAM_MULTIMODEL_ACCEPTANCE_CRITERIA.md``.
    """
    present_evals = [r for r in all_eval_rows if r["status"] == "ok"]
    absent_evals = [r for r in all_eval_rows if r["status"] == "target_absent"]
    all_pairs = [p for c in case_results for p in c["class_sensitivity_pairs"]]

    # C1: Decoder layer dry-run verification
    sel_multiclass = [
        r for r in dry_report.get("multiclass_focal_check", [])
        if r.get("layer_name") == selected_layer and r.get("present")
    ]
    c1_pass = bool(
        len(sel_multiclass) == 4
        and all(
            r.get("activations_finite")
            and r.get("gradients_finite")
            and not r.get("instancenorm_gap_collapsed")
            and float(r.get("patch_raw_max", 0.0)) > 1e-8
            and len(r.get("activation_shape", [])) == 5
            for r in sel_multiclass
        )
    )

    # C2: Native-space geometry & finiteness (15/15 finite [0,1], LAS, (182,218,182), 0 outside-brain; 12/12 present ok)
    c2_all_geom = all(
        r["all_finite"]
        and 0.0 <= r["native_min"] <= r["native_max"] <= 1.0
        and r["native_geometry"]["native_shape"] == [182, 218, 182]
        and r["native_geometry"]["matches_native_shape"]
        and r["native_geometry"]["native_axcodes"] == "LAS"
        and r["native_geometry"]["matches_native_axcodes"]
        and r["native_geometry"]["affine_max_diff"] <= 1e-5
        and r["native_geometry"]["outside_brain_mass"] == 0.0
        for r in all_eval_rows
    )
    c2_present_ok = (
        len(present_evals) == 12
        and all(r["status"] == "ok" and float(r["raw_max"]) > 1e-8 for r in present_evals)
    )
    c2_pass = bool(len(all_eval_rows) == 15 and c2_all_geom and c2_present_ok)

    # C3: Strict absent-target & uninformative guards (3/3 absent clean zero; 0 uninformative on present)
    c3_pass = bool(
        len(absent_evals) == 3
        and all(
            r["status"] == "target_absent"
            and r["n_support_voxels_pp"] == 0
            and r["native_max"] == 0.0
            and r["all_finite"]
            and bool(r.get("status_reason"))
            for r in absent_evals
        )
        and len([r for r in all_eval_rows if r["status"] == "uninformative"]) == 0
    )

    # C4: Repeatability (12/12 max_abs_diff <= 1e-5, r >= 0.9999) & Weight Immutability
    c4_rep_pass = (
        len(present_evals) == 12
        and all(
            r["repeatability"]["max_abs_diff"] <= 1e-5
            and (r["repeatability"]["pearson_r"] is not None and r["repeatability"]["pearson_r"] >= 0.9999)
            for r in present_evals
        )
    )
    c4_pass = bool(c4_rep_pass and weights_unchanged and hooks_clean and eval_mode_restored)

    # C5: Target-class sensitivity (11 pairs; mean r < 0.70; ET vs RC & SNFH vs RC r < 0.50 & disp > 5.0 mm)
    pair_rs = [p["pearson_r"] for p in all_pairs if p["pearson_r"] is not None]
    mean_pair_r = float(np.mean(pair_rs)) if pair_rs else float("nan")
    separated_labels = {"ET_vs_RC", "RC_vs_ET", "SNFH_vs_RC", "RC_vs_SNFH"}
    sep_pairs = [p for p in all_pairs if p["pair_label"] in separated_labels]
    sep_ok = bool(
        len(sep_pairs) > 0
        and all(
            p["pearson_r"] is not None
            and p["pearson_r"] < 0.50
            and p["peak_displacement_mm"] > 5.0
            for p in sep_pairs
        )
    )
    c5_pass = bool(len(all_pairs) == 11 and math.isfinite(mean_pair_r) and mean_pair_r < 0.70 and sep_ok)

    # C6: Parameter randomization (Adebayo full cascade, seed 20260511, fixed Omega_c): mean r < 0.50 & every r < 0.65
    adeb_full_rs = [
        r["parameter_randomization"]["full_model_cascade"]["pearson_r"]
        for r in present_evals
        if r["parameter_randomization"]["full_model_cascade"]["pearson_r"] is not None
    ]
    mean_adeb_r = float(np.mean(adeb_full_rs)) if adeb_full_rs else float("nan")
    max_adeb_r = float(max(adeb_full_rs)) if adeb_full_rs else float("nan")
    c6_pass = bool(
        len(adeb_full_rs) == 12
        and mean_adeb_r < 0.50
        and max_adeb_r < 0.65
    )

    # C7: Perturbation deletion vs 3-seed random: >= 11/12 beat random in BOTH prob & logit AND mean delta_aopc_prob >= +0.10
    n_beat_prob = sum(1 for r in present_evals if r["deletion_sensitivity"]["gradcam_beats_random_prob"])
    n_beat_logit = sum(1 for r in present_evals if r["deletion_sensitivity"]["gradcam_beats_random_logit"])
    mean_delta_prob = (
        float(np.mean([r["deletion_sensitivity"]["delta_aopc_prob"] for r in present_evals]))
        if present_evals
        else float("nan")
    )
    c7_pass = bool(
        len(present_evals) == 12
        and n_beat_prob >= 11
        and n_beat_logit >= 11
        and mean_delta_prob >= 0.10
    )

    # C8: Asynchronous workstation practicality (warm CPU Grad-CAM median <= 120s & max <= 180s)
    cpu_times = [float(r["runtime_cpu"]["gradcam_only_cpu_seconds"]) for r in present_evals]
    median_cpu_s = float(np.median(cpu_times)) if cpu_times else float("nan")
    max_cpu_s = float(max(cpu_times)) if cpu_times else float("nan")
    c8_pass = bool(
        len(cpu_times) == 12
        and median_cpu_s <= C8_MEDIAN_CPU_LIMIT_SECONDS
        and max_cpu_s <= C8_MAX_CPU_LIMIT_SECONDS
    )

    criteria = {
        "C1_decoder_layer_dry_run": {
            "pass": c1_pass,
            "selected_layer": selected_layer,
            "n_foreground_classes_verified": len(sel_multiclass),
        },
        "C2_native_geometry_and_finiteness": {
            "pass": c2_pass,
            "n_total_evals": len(all_eval_rows),
            "n_present_ok": len(present_evals),
            "all_geometry_verified": c2_all_geom,
        },
        "C3_absent_and_uninformative_guards": {
            "pass": c3_pass,
            "n_absent_clean_zero": len(absent_evals),
        },
        "C4_repeatability_and_immutability": {
            "pass": c4_pass,
            "repeatability_pass": c4_rep_pass,
            "weights_unchanged": weights_unchanged,
            "hooks_clean": hooks_clean,
            "eval_mode_restored": eval_mode_restored,
        },
        "C5_target_class_sensitivity": {
            "pass": c5_pass,
            "n_pairs": len(all_pairs),
            "mean_pearson_r": round(mean_pair_r, 4) if math.isfinite(mean_pair_r) else None,
            "n_anatomically_separated_pairs": len(sep_pairs),
            "separated_pairs_pass": sep_ok,
        },
        "C6_adebayo_parameter_randomization": {
            "pass": c6_pass,
            "mean_full_cascade_pearson_r": round(mean_adeb_r, 4) if math.isfinite(mean_adeb_r) else None,
            "max_full_cascade_pearson_r": round(max_adeb_r, 4) if math.isfinite(max_adeb_r) else None,
        },
        "C7_perturbation_deletion_sensitivity": {
            "pass": c7_pass,
            "n_beat_random_prob": n_beat_prob,
            "n_beat_random_logit": n_beat_logit,
            "mean_delta_aopc_prob": round(mean_delta_prob, 4) if math.isfinite(mean_delta_prob) else None,
        },
        "C8_async_cpu_practicality": {
            "pass": c8_pass,
            "median_warm_cpu_seconds": round(median_cpu_s, 2) if math.isfinite(median_cpu_s) else None,
            "max_warm_cpu_seconds": round(max_cpu_s, 2) if math.isfinite(max_cpu_s) else None,
            "median_limit_seconds": C8_MEDIAN_CPU_LIMIT_SECONDS,
            "max_limit_seconds": C8_MAX_CPU_LIMIT_SECONDS,
        },
    }
    all_pass = all(v["pass"] for v in criteria.values())
    return {
        "all_criteria_passed": all_pass,
        "verdict": "CONDITIONAL GO" if all_pass else "NO-GO (withhold from UI)",
        "criteria": criteria,
    }


# ══════════════════════════════════════════════════════════════════════════════
# FULL FEASIBILITY STUDY RUNNER
# ══════════════════════════════════════════════════════════════════════════════

def run_gradcam_nnunet_feasibility_study_v2(
    *,
    model_folder: Path = DEFAULT_NNUNET_MODEL_FOLDER,
    raw_data_dir: Path = DEFAULT_RAW_DATA_DIR,
    saved_predictions_dir: Path = DEFAULT_NNUNET_VAL_PREDICTIONS_DIR,
    manifest_path: Path = DEFAULT_MANIFEST_PATH,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    target_layer_name: str = DEFAULT_NNUNET_TARGET_LAYER_V2,
    case_specs: Sequence[Mapping[str, Any]] = FEASIBILITY_CASE_SPECS_V2,
    aux_device_mode: str = "auto",
    torch_threads: int = 4,
    save_niftis: bool = True,
    save_overlays: bool = True,
    reuse_dry_run_path: Optional[Path] = None,
    resume: bool = False,
) -> Dict[str, Any]:
    """
    Execute the complete bounded Fold 0 inner-validation Grad-CAM feasibility
    study for the frozen 50-epoch nnU-Net v2 pilot and save JSON + NIfTI + PNG
    artifacts strictly under ``output_dir``.
    """
    study_t0 = time.perf_counter()
    torch.set_num_threads(int(torch_threads))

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

    # 2. Load frozen nnU-Net v2 predictor & network on CPU (verifying SHA-256 + nnunetv2==2.6.4)
    cpu_device = torch.device("cpu")
    if aux_device_mode == "auto":
        aux_device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
    else:
        aux_device = torch.device(aux_device_mode)
    aux_use_amp = aux_device.type == "cuda"

    print(
        f"[nnunet-feasibility] Loading frozen nnU-Net v2 pilot on CPU "
        f"(threads={torch_threads}, aux_device={aux_device}, aux_amp={aux_use_amp})...",
        flush=True,
    )
    predictor, model_prov = load_frozen_nnunet_model_v2(
        model_folder,
        fold=0,
        checkpoint_name="checkpoint_best.pth",
        verify_sha256=True,
        device=cpu_device,
    )
    model_cpu = predictor.network
    model_cpu.eval()
    initial_param_hash = _param_sha256(model_cpu)

    patch_size = tuple(int(x) for x in predictor.configuration_manager.patch_size)
    gc_cfg = NNUNetGradCAMConfigV2(
        target_layer_name=target_layer_name,
        patch_size=patch_size,
        tile_step_size=0.5,
        gaussian_sigma_scale=0.125,
        min_raw_max=1e-8,
        use_downstream_only_grad=True,
        single_view_unflipped=True,
    )

    # 3. Task 1 (C1) Decoder Layer Dry Run on real [160, 160, 128] patch of BraTS-GLI-02194-103
    dry_report_path = output_dir / "dry_run_report.json"
    if reuse_dry_run_path is not None and Path(reuse_dry_run_path).is_file():
        print(f"[nnunet-feasibility] Reusing dry-run report from {reuse_dry_run_path}...", flush=True)
        dry_report = json.loads(Path(reuse_dry_run_path).read_text(encoding="utf-8"))
        if Path(reuse_dry_run_path).resolve() != dry_report_path.resolve():
            dry_report_path.write_text(json.dumps(dry_report, indent=2), encoding="utf-8")
    elif resume and dry_report_path.is_file():
        print(f"[nnunet-feasibility] Resuming existing dry-run report {dry_report_path.name}...", flush=True)
        dry_report = json.loads(dry_report_path.read_text(encoding="utf-8"))
    else:
        dry_cid = selected_cids[0]
        print(f"[nnunet-feasibility] Running Task 1 dry run on [160,160,128] patch of {dry_cid}...", flush=True)
        dry_paths = resolve_case_paths_v2(Path(raw_data_dir) / dry_cid, dry_cid, require_label=False)
        dry_pred_file = _resolve_saved_prediction_file(saved_predictions_dir, dry_cid)
        dry_pp = preprocess_case_and_align_prediction_nnunet_v2(
            predictor, dry_paths, dry_pred_file, case_id=dry_cid
        )
        data_pad, _ = pad_nd_image(
            torch.from_numpy(dry_pp["image_pp"]), patch_size, "constant", {"value": 0}, True, None
        )
        pred_pad, _ = pad_nd_image(
            torch.from_numpy(dry_pp["pred_labels_pp"][None]), patch_size, "constant", {"value": 0}, True, None
        )
        fg_pad, _ = pad_nd_image(
            torch.from_numpy(dry_pp["foreground_mask_pp"][None].astype(np.uint8)),
            patch_size,
            "constant",
            {"value": 0},
            True,
            None,
        )
        slicers = predictor._internal_get_sliding_window_slicers(data_pad.shape[1:])
        best_idx, best_sc = 0, -1
        for idx, sl in enumerate(slicers):
            p_sl = pred_pad[sl][0].numpy()
            sc = sum(1 for c in (1, 2, 3, 4) if np.any(p_sl == c)) * 1_000_000 + int(np.count_nonzero(p_sl > 0))
            if sc > best_sc:
                best_sc = sc
                best_idx = idx
        sl = slicers[best_idx]
        dry_patch = data_pad[sl].unsqueeze(0).float()
        dry_pred_patch = pred_pad[sl][0].numpy()
        dry_fg_patch = fg_pad[sl][0].numpy().astype(bool)
        del dry_pp, data_pad, pred_pad, fg_pad
        gc.collect()

        dry_report = dry_run_nnunet_target_layers_v2(
            model_cpu,
            input_patch=dry_patch,
            pred_patch=dry_pred_patch,
            fg_patch=dry_fg_patch,
            candidate_layers=NNUNET_DRY_RUN_CANDIDATE_LAYERS_V2,
            post_in_multiclass_layers=NNUNET_POST_IN_CANDIDATE_LAYERS_V2,
            primary_class=2,
            multiclass_targets=(3, 1, 2, 4),
            device=cpu_device,
        )
        dry_report["dry_run_case_id"] = dry_cid
        dry_report["selected_slicer_index"] = best_idx
        dry_report["selected_target_layer"] = target_layer_name
        dry_report["selection_rationale"] = (
            "Pre-InstanceNorm decoder.stages.{2,3,4}.convs.1.conv layers suffer exact mathematical "
            "zero-mean GAP gradient collapse (|GAP(grad)| / |grad| = 7.37e-7 to 1.11e-3) because "
            "InstanceNorm3d is invariant to additive channel constants. Deeper post-IN+LeakyReLU "
            "decoder.stages.3 ([80,80,64]) collapses/inverts on SNFH, NETC, and RC (SBR < 1.0), "
            "and decoder.stages.2 ([40,40,32]) collapses on RC (SBR < 1.0) and is highly diffuse "
            "on NETC. Full-resolution post-IN+LeakyReLU decoder.stages.4 ([160,160,128], 32 ch) "
            "feeds directly into the 1x1x1 head decoder.seg_layers.4, yielding finite, non-collapsed, "
            "localized positive class-evidence maps across all 4 BraTS-GLI foreground classes "
            "(ET, NETC, SNFH, RC) with the lowest CPU latency and RAM footprint."
        )
        dry_report_path.write_text(json.dumps(dry_report, indent=2), encoding="utf-8")
        del dry_patch, dry_pred_patch, dry_fg_patch
        gc.collect()

    for c_rec in dry_report["candidates"]:
        if c_rec.get("present"):
            print(
                f"  [dry-run] {c_rec['layer_name']:32s} act={c_rec['activation_shape']} "
                f"gap/g={c_rec['gap_to_grad_ratio']:.2e} raw_max={c_rec['patch_raw_max']:.3e} "
                f"collapsed={c_rec['instancenorm_gap_collapsed']} SBR={c_rec['sbr_patch']:.2f}",
                flush=True,
            )

    # 4. Pre-build deterministic Adebayo randomized nnU-Net models on CPU
    print(f"[nnunet-feasibility] Building Adebayo randomized models (seed={ADEBAYO_RANDOMIZATION_SEED_V2})...", flush=True)
    rand_top_model, rand_top_layers = build_cascading_randomized_nnunet_v2(
        model_cpu, level="top_decoder_cascade", seed=ADEBAYO_RANDOMIZATION_SEED_V2
    )
    rand_full_model, rand_full_layers = build_cascading_randomized_nnunet_v2(
        model_cpu, level="full_model_cascade", seed=ADEBAYO_RANDOMIZATION_SEED_V2
    )

    case_results: List[Dict[str, Any]] = []
    all_eval_rows: List[Dict[str, Any]] = []
    present_rows_for_plot: List[Dict[str, Any]] = []

    for spec in case_specs:
        cid = str(spec["case_id"])
        pid = str(spec["patient_id"])
        tclasses = [int(c) for c in spec["target_classes"]]
        ckpt_file = cases_ckpt_dir / f"{cid}.json"
        if resume and ckpt_file.is_file():
            print(f"\n[nnunet-feasibility] === Resuming completed case {cid} from {ckpt_file.name} ===", flush=True)
            cached_case = json.loads(ckpt_file.read_text(encoding="utf-8"))
            case_results.append(cached_case)
            for row in cached_case["class_evaluations"]:
                all_eval_rows.append(row)
                if row["status"] == "ok":
                    present_rows_for_plot.append(row)
            continue

        print(f"\n[nnunet-feasibility] === Case {cid} (patient={pid}, classes={tclasses}) ===", flush=True)
        cpaths = resolve_case_paths_v2(Path(raw_data_dir) / cid, cid, require_label=False)
        saved_pred_path = _resolve_saved_prediction_file(saved_predictions_dir, cid)
        t_pp0 = time.perf_counter()
        pp = preprocess_case_and_align_prediction_nnunet_v2(
            predictor, cpaths, saved_pred_path, case_id=cid
        )
        pp_s = round(time.perf_counter() - t_pp0, 3)
        print(
            f"  Preprocessed in {pp_s:.2f}s | pp_shape={pp['image_pp'].shape} | "
            f"pred_counts_native={pp['pred_counts_native']}",
            flush=True,
        )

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

            # Official CPU FP32 Grad-CAM Run 1 (timed for C8)
            print(f"  -- Class {cls} ({cls_code}): CPU Run 1...", flush=True)
            gc1 = compute_gradcam_for_preprocessed_volume_nnunet_v2(
                model_cpu,
                pp["image_pp"],
                pp["foreground_mask_pp"],
                target_class=cls,
                config=gc_cfg,
                pred_labels_pp=pp["pred_labels_pp"],
                device=cpu_device,
                use_amp=False,
            )

            rest1 = restore_float_volume_to_native_nnunet_v2(
                gc1["heatmap_pp"],
                pp["properties_pp"],
                transpose_backward=pp["transpose_backward"],
                native_shape=pp["native_shape"],
                native_affine=pp["native_affine"],
                reference_header=pp["reference_header"],
                clip_range=(0.0, 1.0),
                brain_mask_native=pp["brain_mask_native"],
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
                "n_support_voxels_pp": int(gc1["n_support_voxels"]),
                "n_support_voxels_native": int(np.count_nonzero(pp["pred_native"] == cls)),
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
                    "preprocess_cpu_seconds": pp_s,
                    "gradcam_only_cpu_seconds": gc_cpu_s,
                    "warm_total_with_preprocess_cpu_seconds": round(pp_s + gc_cpu_s, 3),
                    "c8_median_limit_seconds": C8_MEDIAN_CPU_LIMIT_SECONDS,
                    "c8_max_limit_seconds": C8_MAX_CPU_LIMIT_SECONDS,
                    "within_120s": bool(gc_cpu_s <= C8_MEDIAN_CPU_LIMIT_SECONDS),
                    "within_180s": bool(gc_cpu_s <= C8_MAX_CPU_LIMIT_SECONDS),
                },
            }

            if status == "ok":
                class_native_maps[cls] = hm_native
                sbr = compute_signal_background_ratio_v2(
                    hm_native, pp["pred_native"] == cls, pp["brain_mask_native"]
                )
                conc = compute_concentration_ratio_v2(
                    hm_native, pp["pred_native"] == cls, pp["brain_mask_native"]
                )
                row["spatial_descriptors"] = {
                    "signal_to_background_ratio": None if sbr is None else round(sbr, 4),
                    "concentration_ratio": None if conc is None else round(conc, 4),
                }

                # C4 Repeatability: 2nd independent CPU FP32 run
                print("     CPU Repeatability Run 2...", flush=True)
                gc2 = compute_gradcam_for_preprocessed_volume_nnunet_v2(
                    model_cpu,
                    pp["image_pp"],
                    pp["foreground_mask_pp"],
                    target_class=cls,
                    config=gc_cfg,
                    pred_labels_pp=pp["pred_labels_pp"],
                    device=cpu_device,
                    use_amp=False,
                )
                rest2 = restore_float_volume_to_native_nnunet_v2(
                    gc2["heatmap_pp"],
                    pp["properties_pp"],
                    transpose_backward=pp["transpose_backward"],
                    native_shape=pp["native_shape"],
                    native_affine=pp["native_affine"],
                    reference_header=pp["reference_header"],
                    clip_range=(0.0, 1.0),
                    brain_mask_native=pp["brain_mask_native"],
                )
                hm2_native = rest2["heatmap_native"]
                rep_max_diff = float(np.max(np.abs(hm_native - hm2_native)))
                rep_corr = compute_map_correlations_v2(
                    hm_native, hm2_native, pp["brain_mask_native"], compute_spearman=False
                )
                row["repeatability"] = {
                    "run2_cpu_seconds": float(gc2["gradcam_only_runtime_seconds"]),
                    "max_abs_diff": rep_max_diff,
                    "pearson_r": rep_corr["pearson_r"],
                    "exact_match": bool(rep_max_diff <= 1e-6),
                }
                del gc2, rest2, hm2_native
                gc.collect()

                # C6 Adebayo cascading parameter randomization (holding ORIGINAL fixed_support fixed!)
                fixed_sup = gc1["target_support_pp"]
                print(f"     Adebayo cascading randomization ({aux_device}, amp={aux_use_amp})...", flush=True)
                rand_checks: Dict[str, Any] = {}
                for lvl, r_mdl, r_layers in (
                    ("top_decoder_cascade", rand_top_model, rand_top_layers),
                    ("full_model_cascade", rand_full_model, rand_full_layers),
                ):
                    used_dev = aux_device
                    used_amp = aux_use_amp
                    try:
                        r_mdl_dev = r_mdl.to(used_dev)
                        gc_r = compute_gradcam_for_preprocessed_volume_nnunet_v2(
                            r_mdl_dev,
                            pp["image_pp"],
                            pp["foreground_mask_pp"],
                            target_class=cls,
                            config=gc_cfg,
                            fixed_target_support_pp=fixed_sup,
                            device=used_dev,
                            use_amp=used_amp,
                        )
                    except RuntimeError as exc:
                        if used_dev.type == "cuda" and "out of memory" in str(exc).lower():
                            r_mdl.to("cpu")
                            torch.cuda.empty_cache()
                            gc.collect()
                            used_dev = cpu_device
                            used_amp = False
                            gc_r = compute_gradcam_for_preprocessed_volume_nnunet_v2(
                                r_mdl,
                                pp["image_pp"],
                                pp["foreground_mask_pp"],
                                target_class=cls,
                                config=gc_cfg,
                                fixed_target_support_pp=fixed_sup,
                                device=cpu_device,
                                use_amp=False,
                            )
                        else:
                            raise
                    finally:
                        r_mdl.to("cpu")
                        if aux_device.type == "cuda":
                            torch.cuda.empty_cache()

                    if gc_r["status"] == "ok":
                        hm_r_nat = restore_float_volume_to_native_nnunet_v2(
                            gc_r["heatmap_pp"],
                            pp["properties_pp"],
                            transpose_backward=pp["transpose_backward"],
                            native_shape=pp["native_shape"],
                            native_affine=pp["native_affine"],
                            reference_header=pp["reference_header"],
                            clip_range=(0.0, 1.0),
                            brain_mask_native=pp["brain_mask_native"],
                        )["heatmap_native"]
                        rcorr = compute_map_correlations_v2(
                            hm_native, hm_r_nat, pp["brain_mask_native"], compute_spearman=True
                        )
                        del hm_r_nat
                    else:
                        rcorr = {"pearson_r": None, "spearman_rho": None}
                    rand_checks[lvl] = {
                        "seed": ADEBAYO_RANDOMIZATION_SEED_V2,
                        "n_randomized_modules": len(r_layers),
                        "eval_device": str(used_dev),
                        "eval_amp_fp16": bool(used_amp),
                        "status": gc_r["status"],
                        "raw_max": float(gc_r["raw_max"]),
                        "pearson_r": None if rcorr["pearson_r"] is None else round(rcorr["pearson_r"], 4),
                        "spearman_rho": None if rcorr["spearman_rho"] is None else round(rcorr["spearman_rho"], 4),
                    }
                    del gc_r
                    gc.collect()
                row["parameter_randomization"] = rand_checks

                # C7 Perturbation deletion sensitivity (holding ORIGINAL fixed_support fixed!)
                print(
                    f"     Perturbation deletion AOPC vs 3-seed random ({aux_device}, amp={aux_use_amp})...",
                    flush=True,
                )
                active_brain_fg = pp["foreground_mask_pp"] & gc1["active_window_mask_pp"]
                del_res = run_perturbation_deletion_check_nnunet_v2(
                    model_cpu,
                    pp["image_pp"],
                    gc1["heatmap_pp"],
                    target_class=cls,
                    fixed_support_pp=fixed_sup,
                    active_brain_fg_pp=active_brain_fg,
                    active_windows=gc1["active_windows"],
                    config=gc_cfg,
                    fractions=DELETION_FRACTIONS_V2,
                    random_seeds=RANDOM_DELETION_SEEDS_V2,
                    device=aux_device,
                    use_amp=aux_use_amp,
                )
                model_cpu.to(cpu_device)
                if aux_device.type == "cuda":
                    torch.cuda.empty_cache()
                row["deletion_sensitivity"] = del_res

                metrics_note = (
                    f"nnU-Net CPU={gc_cpu_s:.1f}s (R2={row['repeatability']['run2_cpu_seconds']:.1f}s) | "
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
                    t1c_native=pp["t1c_native"],
                    t2f_native=pp["t2f_native"],
                    pred_native=pp["pred_native"],
                    heatmap_native=hm_native,
                    case_id=f"{cid} [nnU-Net v2]",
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

        # C5: Pairwise target-class sensitivity across all present classes within this scan
        present_cls_ids = sorted(class_native_maps.keys())
        class_sensitivity_pairs: List[Dict[str, Any]] = []
        for i in range(len(present_cls_ids)):
            for j in range(i + 1, len(present_cls_ids)):
                ca, cb = present_cls_ids[i], present_cls_ids[j]
                corr = compute_map_correlations_v2(
                    class_native_maps[ca],
                    class_native_maps[cb],
                    pp["brain_mask_native"],
                    compute_spearman=True,
                )
                disp = compute_peak_displacement_mm_v2(
                    class_native_maps[ca], class_native_maps[cb], pp["spacing_mm"]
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
            "native_shape": list(pp["native_shape"]),
            "spacing_mm": pp["spacing_mm"],
            "preprocess_cpu_seconds": pp_s,
            "preprocessed_shape": list(pp["image_pp"].shape),
            "saved_prediction_path": str(saved_pred_path),
            "predicted_counts_native": pp["pred_counts_native"],
            "predicted_counts_pp": pp["pred_counts_pp"],
            "class_evaluations": class_rows,
            "class_sensitivity_pairs": class_sensitivity_pairs,
        }
        ckpt_file.write_text(json.dumps(case_entry, indent=2), encoding="utf-8")
        case_results.append(case_entry)
        del pp, class_native_maps
        gc.collect()

    # 5. Verify strict weight immutability, hook cleanup, and eval() mode
    model_cpu.to(cpu_device)
    final_param_hash = _param_sha256(model_cpu)
    weights_unchanged = bool(initial_param_hash == final_param_hash)
    hooks_clean = all(
        len(m._forward_hooks) == 0
        and len(m._backward_hooks) == 0
        and len(m._backward_pre_hooks) == 0
        for m in model_cpu.modules()
    )
    eval_mode_restored = all(not m.training for m in model_cpu.modules())
    if not weights_unchanged:
        raise RuntimeError("CRITICAL: nnU-Net v2 weights mutated during Grad-CAM feasibility study!")

    summary_del_png: Optional[str] = None
    if save_overlays and present_rows_for_plot:
        summary_del_png = str(
            save_nnunet_deletion_summary_png_v2(
                present_rows_for_plot, overlays_dir / "summary_deletion_curves.png"
            )
        )

    present_evals = [r for r in all_eval_rows if r["status"] == "ok"]
    absent_evals = [r for r in all_eval_rows if r["status"] == "target_absent"]
    all_pairs = [p for c in case_results for p in c["class_sensitivity_pairs"]]
    cpu_times = [float(r["runtime_cpu"]["gradcam_only_cpu_seconds"]) for r in present_evals]
    cpu_times_r2 = [float(r["repeatability"]["run2_cpu_seconds"]) for r in present_evals]

    gate = evaluate_c1_to_c8_criteria_nnunet_v2(
        dry_report=dry_report,
        selected_layer=target_layer_name,
        all_eval_rows=all_eval_rows,
        case_results=case_results,
        weights_unchanged=weights_unchanged,
        hooks_clean=hooks_clean,
        eval_mode_restored=eval_mode_restored,
    )

    agg = {
        "n_cases": len(case_results),
        "n_unique_patients": len({c["patient_id"] for c in case_results}),
        "n_present_class_evals": len(present_evals),
        "n_absent_class_evals": len(absent_evals),
        "n_uninformative_evals": len([r for r in all_eval_rows if r["status"] == "uninformative"]),
        "all_present_finite_0_1": all(
            r["all_finite"] and 0.0 <= r["native_min"] <= r["native_max"] <= 1.0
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
        "min_repeatability_pearson_r": min(
            (r["repeatability"]["pearson_r"] for r in present_evals if r["repeatability"]["pearson_r"] is not None),
            default=None,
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
            "torch_threads": int(torch_threads),
            "c8_median_limit_seconds": C8_MEDIAN_CPU_LIMIT_SECONDS,
            "c8_max_limit_seconds": C8_MAX_CPU_LIMIT_SECONDS,
            "mean_gradcam_only_cpu_seconds": round(float(np.mean(cpu_times)), 2) if cpu_times else None,
            "median_gradcam_only_cpu_seconds": round(float(np.median(cpu_times)), 2) if cpu_times else None,
            "min_gradcam_only_cpu_seconds": round(float(min(cpu_times)), 2) if cpu_times else None,
            "max_gradcam_only_cpu_seconds": round(float(max(cpu_times)), 2) if cpu_times else None,
            "median_run2_cpu_seconds": round(float(np.median(cpu_times_r2)), 2) if cpu_times_r2 else None,
            "max_run2_cpu_seconds": round(float(max(cpu_times_r2)), 2) if cpu_times_r2 else None,
            "n_present_within_120s": int(sum(1 for t in cpu_times if t <= C8_MEDIAN_CPU_LIMIT_SECONDS)),
            "n_present_within_180s": int(sum(1 for t in cpu_times if t <= C8_MAX_CPU_LIMIT_SECONDS)),
        },
        "model_weights_strictly_immutable": weights_unchanged,
        "hooks_clean": hooks_clean,
        "eval_mode_restored": eval_mode_restored,
        "model_param_sha256": final_param_hash,
    }

    report = {
        "feasibility_version": GRADCAM_NNUNET_FEASIBILITY_V2_VERSION,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "outer_test_locked": True,
        "partition": "fold0_inner_val_only",
        "model_provenance": model_prov,
        "gradcam_config": gc_cfg.to_dict(),
        "aux_eval_device": str(aux_device),
        "aux_eval_amp_fp16": bool(aux_use_amp),
        "deletion_fractions": list(DELETION_FRACTIONS_V2),
        "random_deletion_seeds": list(RANDOM_DELETION_SEEDS_V2),
        "adebayo_randomization_seed": ADEBAYO_RANDOMIZATION_SEED_V2,
        "scientific_framing_disclaimer": (
            "These metrics evaluate technical sanity and sensitivity checks ONLY "
            "(C1–C8: dry-run layer audit, finiteness, native geometry alignment, absent-target "
            "suppression, repeatability, class sensitivity, parameter-randomization sensitivity, "
            "input-deletion sensitivity vs. 3-seed random baseline, and CPU practicality). "
            "Passing does NOT establish clinical validity, diagnostic faithfulness, or external generalization."
        ),
        "dry_run_report_path": str(dry_report_path),
        "summary_deletion_png_path": summary_del_png,
        "acceptance_gate_c1_to_c8": gate,
        "aggregate_summary": agg,
        "cases": case_results,
        "total_study_wall_seconds": round(time.perf_counter() - study_t0, 2),
    }

    out_json = output_dir / "gradcam_nnunet_feasibility_results.json"
    out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(
        f"\n[nnunet-feasibility] Completed in {report['total_study_wall_seconds']:.1f}s "
        f"| VERDICT: {gate['verdict']} -> {out_json}",
        flush=True,
    )
    return report


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-folder", type=Path, default=DEFAULT_NNUNET_MODEL_FOLDER)
    parser.add_argument("--raw-data-dir", type=Path, default=DEFAULT_RAW_DATA_DIR)
    parser.add_argument("--saved-predictions-dir", type=Path, default=DEFAULT_NNUNET_VAL_PREDICTIONS_DIR)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST_PATH)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--target-layer", type=str, default=DEFAULT_NNUNET_TARGET_LAYER_V2)
    parser.add_argument("--aux-device", type=str, default="auto", choices=("auto", "cpu", "cuda"))
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--no-niftis", action="store_true")
    parser.add_argument("--no-overlays", action="store_true")
    parser.add_argument("--reuse-dry-run", type=Path, default=None)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args(argv)

    run_gradcam_nnunet_feasibility_study_v2(
        model_folder=args.model_folder,
        raw_data_dir=args.raw_data_dir,
        saved_predictions_dir=args.saved_predictions_dir,
        manifest_path=args.manifest,
        output_dir=args.output_dir,
        target_layer_name=args.target_layer,
        aux_device_mode=args.aux_device,
        torch_threads=args.threads,
        save_niftis=not args.no_niftis,
        save_overlays=not args.no_overlays,
        reuse_dry_run_path=args.reuse_dry_run,
        resume=args.resume,
    )


if __name__ == "__main__":
    main()
