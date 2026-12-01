"""
CranioVision Milestone 3C — Controlled Fold 0 Normalization Experiment:
BatchNorm3d (Milestone 3A Reference) vs. InstanceNorm3d (affine=True,
track_running_stats=False).

Design guarantees:
  1. Preserves the existing BatchNorm3d ``baseline_full`` architecture and
     Milestone 3A recovered artifacts completely unchanged.
  2. Trains the separately identified ``baseline_full_instancenorm`` variant
     from fresh weights under the identical 10-epoch Milestone 3A recipe (same
     seed, manifest, 128^3 patches, batch_size=1, AdamW lr=1e-4, cosine LR
     schedule, Dice+CE loss, patient-balanced sampling, augmentation, and
     sliding-window inference settings).
  3. Verifies initial convolution/norm-affine parameter parity and 10-epoch
     sampling-plan SHA-256 parity against Milestone 3A, explicitly documenting
     every replaced normalization layer (encoder, bottleneck, attention gates,
     decoder upconv) and unavoidable buffer differences (absence of 78
     BatchNorm3d running buffers).
  4. Enforces separate run identity & output directory; rejects cross-norm
     checkpoint resumes.
  5. Predeclares the inner-validation comparison (reporting BOTH final epoch-10
     and best-checkpoint metrics separately; macro-4 all-state & present-ref
     Dice; per-region metrics especially NETC; ET/RC empty-ref FPs; all-four-zero
     MRI foreground counts across all 41 validation scans; and pure-zero 128^3
     probe explicitly labeled as a diagnostic, NOT a clinical metric).
  6. Keeps outer-test predictions strictly locked; applies zero threshold
     tuning and zero prediction masking; treats results strictly as a
     single-seed exploratory Fold 0 comparison.
"""
from __future__ import annotations

import hashlib
import json
import math
import statistics
from dataclasses import replace
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import nibabel as nib
import numpy as np
import torch
import torch.nn as nn

from ..analysis.dataset_audit_viz import (
    BRATS_LABELS,
    _compose_5class_overlay,
    _draw_contours,
    _window_mri_volume,
    select_focus_slice_coords,
)
from ..data.labels_v2 import CLASS_CODES_V2, REGION_COLORS_V2
from ..data.loaders_v2 import (
    PatientBalancedSamplerConfigV2,
    PatientBalancedScanSamplerV2,
    build_manifest_case_dicts_v2,
)
from ..data.patient_splits import DEFAULT_MANIFEST_PATH
from ..data.preprocessing_v2 import load_verified_manifest_v2
from .losses_v2 import DiceCELossConfigV2
from .metrics_v2 import AUXILIARY_REGIONS_V2, PRIMARY_REGIONS_V2
from .pilot_review_v2 import (
    MODALITY_DISPLAY_NAMES_V2,
    audit_all_four_zero_predictions_v2,
    inspect_checkpoint_batchnorm_and_zero_probe_v2,
    reproduce_inner_validation_review_v2,
)
from .pilot_train_v2 import (
    Fold0PilotConfigV2,
    canonicalize_early_stopping_config_v2,
    hash_sampling_plan_v2,
)
from .smoke_test_v2 import (
    ATTENTION_UNET_PRESETS_V2,
    AttentionUNetV2Config,
    build_attention_unet_v2,
    canonicalize_model_architecture_v2,
    count_model_parameters_v2,
    inspect_model_normalization_v2,
    replace_batchnorm3d_with_instancenorm3d_v2,
)

NORM_ABLATION_V2_VERSION = "cranovision_norm_ablation_v2.0.0"
M3C_DEFAULT_RUN_ID = "m3c_fold0_instancenorm_ablation"
M3C_DEFAULT_LABEL = (
    "Milestone 3C Fold 0 Controlled Normalization Experiment: "
    "InstanceNorm3d vs BatchNorm3d (Single-Seed Exploratory Comparison — NOT Final Benchmark)"
)
M3A_VERIFIED_KAGGLE_DATA_DIR = (
    "/kaggle/input/datasets/nguyenthanhkhanh/brats2024-small-dataset/BraTS2024_small_dataset"
)
M3D_DEFAULT_RUN_ID = "m3d_fold0_instancenorm_50ep"
M3D_DEFAULT_MAX_EPOCHS = 50
M3D_DEFAULT_EARLY_STOPPING_PATIENCE = 10
M3D_DEFAULT_EARLY_STOPPING_MIN_DELTA = 0.002
M3D_DEFAULT_LABEL = (
    "Milestone 3D Fold 0 InstanceNorm3d Max-50-Epoch Training-Budget & Cosine-Horizon Experiment "
    "(Max 5,900 Updates, T_max=50, Pragmatic Dev Early Stopping patience=10/min_delta=0.002; "
    "Single-Seed Exploratory — NOT Final Benchmark)"
)
M3E_DEFAULT_RUN_ID = "m3e_fold0_instancenorm_cew5_50ep"
M3E_DEFAULT_CE_CLASS_WEIGHTS: Tuple[float, float, float, float, float] = (1.0, 5.0, 1.0, 1.0, 1.0)
M3E_DEFAULT_LABEL = (
    "Milestone 3E Fold 0 InstanceNorm3d Single-Variable CE-Weighting Experiment "
    "(Exploratory ce_class_weights=(1,5,1,1,1) on NETC only, Unweighted Dice, "
    "Max 50 Epochs / T_max=50, Pragmatic Dev Early Stopping patience=10/min_delta=0.002; "
    "Single-Seed Exploratory — NOT Final Benchmark)"
)
M3F_DEFAULT_RUN_ID = "m3f_fold0_instancenorm_cew10_50ep"
M3F_DEFAULT_CE_CLASS_WEIGHTS: Tuple[float, float, float, float, float] = (1.0, 10.0, 1.0, 1.0, 1.0)
M3F_DEFAULT_LABEL = (
    "Milestone 3F Fold 0 InstanceNorm3d Single-Variable NETC CE-Weight Sensitivity Experiment "
    "(Exploratory ce_class_weights=(1,10,1,1,1) vs M3E (1,5,1,1,1), Unweighted Dice, "
    "Max 50 Epochs / T_max=50, Pragmatic Dev Early Stopping patience=10/min_delta=0.002; "
    "Single-Seed Exploratory — NOT Final Benchmark)"
)
# Verified empirical timings measured during Milestone 3C on Kaggle Tesla T4 (commit 27bff8e2)
M3C_EMPIRICAL_KAGGLE_T4_TIMINGS_V2: Dict[str, Any] = {
    "source": "outputs/m3c_kaggle_recovered/m3c_fold0_instancenorm_ablation (Kaggle Tesla T4, commit 27bff8e2)",
    "gpu_name": "Tesla T4 (14.56 GB VRAM)",
    "steps_per_epoch": 118,
    "n_val_scans": 41,
    "cold_epoch1_train_seconds": 317.50,
    "cold_epoch1_val_seconds": 723.22,
    "warm_epochs_count": 9,
    "warm_train_mean_seconds": 57.89,
    "warm_train_median_seconds": 53.50,
    "warm_val_mean_seconds": 460.82,
    "warm_val_median_seconds": 453.93,
    "post_eval_41scan_seconds_per_checkpoint": 560.90,
    "m3c_10ep_total_wall_seconds": 5716.04,
    "avg_cache_entry_mb": 84.38,
    "single_checkpoint_mb": 270.4,
}


# ══════════════════════════════════════════════════════════════════════════════
# 1. CONTROLLED EXPERIMENT CONFIGURATION & SEPARATE-OUTPUT GUARD
# ══════════════════════════════════════════════════════════════════════════════

def build_fold0_instancenorm_config_v2(
    *,
    run_training: bool = False,
    max_epochs: int = 10,
    num_workers: int = 2,
    pin_memory: bool = True,
    cache_mode: str = "disk",
    val_n_bootstrap: int = 500,
    run_id: str = M3C_DEFAULT_RUN_ID,
    model_preset: str = "baseline_full_instancenorm",
) -> Fold0PilotConfigV2:
    """
    Construct the Milestone 3C InstanceNorm3d ``Fold0PilotConfigV2`` keeping
    the entire 10-epoch Milestone 3A recipe identical except the explicit
    ``InstanceNorm3d(affine=True, track_running_stats=False)`` model preset,
    run identity, and label. Defaults strictly to ``run_training=False``.
    """
    if model_preset not in ATTENTION_UNET_PRESETS_V2:
        raise ValueError(f"Unknown model_preset={model_preset!r}.")
    if ATTENTION_UNET_PRESETS_V2[model_preset].normalization != "instance":
        raise ValueError(
            f"build_fold0_instancenorm_config_v2 requires an InstanceNorm3d preset, got {model_preset!r}."
        )
    return Fold0PilotConfigV2(
        run_id=run_id,
        pilot_label=M3C_DEFAULT_LABEL,
        is_development_pilot=True,
        fold=0,
        outer_test_locked=True,
        run_training=bool(run_training),
        model_preset=model_preset,
        patch_size=(128, 128, 128),
        batch_size=1,
        grad_accum_steps=1,
        max_epochs=int(max_epochs),
        samples_per_epoch=None,
        val_every_n_epochs=1,
        optimizer_name="AdamW",
        lr=1e-4,
        weight_decay=1e-4,
        grad_clip_norm=1.0,
        scheduler_name="CosineAnnealingLR",
        eta_min=1e-6,
        use_amp=True,
        seed=20260401,
        num_workers=int(num_workers),
        pin_memory=bool(pin_memory),
        cache_mode=str(cache_mode),
        sw_roi_size=(128, 128, 128),
        sw_overlap=0.5,
        sw_blend_mode="gaussian",
        sw_batch_size=1,
        val_n_bootstrap=int(val_n_bootstrap),
    )


def assert_distinct_run_directories_v2(
    candidate_run_dir: Path,
    baseline_run_dir: Optional[Path] = None,
    *,
    extra_protected_dirs: Optional[Sequence[Optional[Path]]] = None,
) -> None:
    """Refuse any output path that collides with or nests inside any protected prior-run directory."""
    cand = Path(candidate_run_dir).resolve()
    protected: List[Path] = []
    if baseline_run_dir is not None:
        protected.append(Path(baseline_run_dir).resolve())
    for p in extra_protected_dirs or ():
        if p is not None:
            protected.append(Path(p).resolve())
    for base in protected:
        if cand == base or base in cand.parents or cand in base.parents:
            raise ValueError(
                f"Candidate run_dir ({cand}) must be strictly separate from protected "
                f"prior run directory ({base}) so original artifacts are never overwritten."
            )


# ══════════════════════════════════════════════════════════════════════════════
# 2. INITIALIZATION, LAYER-REPLACEMENT & SAMPLING-PLAN PARITY VERIFICATION
# ══════════════════════════════════════════════════════════════════════════════

def verify_normalization_experiment_parity_v2(
    *,
    baseline_preset: str = "baseline_full",
    candidate_preset: str = "baseline_full_instancenorm",
    seed: int = 20260401,
    manifest_path: Path = DEFAULT_MANIFEST_PATH,
    data_dir: Optional[Path] = None,
    m3a_epoch_history_path: Optional[Path] = None,
    m3a_run_metadata_path: Optional[Path] = None,
    max_epochs: int = 10,
) -> Dict[str, Any]:
    """
    Verify exact controlled-experiment parity between the BatchNorm3d baseline
    and the InstanceNorm3d candidate BEFORE launching training:
      1. Builds both models freshly under identical ``seed`` and verifies:
         - identical trainable parameter count,
         - bit-for-bit matching initial Conv3d/ConvTranspose3d weights & biases,
         - bit-for-bit matching initial affine ``weight``/``bias`` on all replaced
           normalization layers,
         - zero remaining ``BatchNorm3d`` layers in the InstanceNorm3d variant,
         - full inventory of every replaced layer (encoder, bottleneck, attention
           gates, decoder upconv) and every pre-existing MONAI merge layer,
         - explicit documentation of unavoidable state_dict buffer differences.
      2. Verifies non-normalization training hyperparameters match M3A identically.
      3. Verifies 10-epoch ``PatientBalancedScanSamplerV2`` sampling plans match
         Milestone 3A's recorded ``epoch_history.json`` SHA-256s (when supplied).
    """
    bn_cfg = ATTENTION_UNET_PRESETS_V2[baseline_preset]
    in_cfg = ATTENTION_UNET_PRESETS_V2[candidate_preset]

    bn_model = build_attention_unet_v2(bn_cfg, seed=seed)
    in_model = build_attention_unet_v2(in_cfg, seed=seed)

    # Capture explicit replacement list by running the replacement helper on a freshly seeded clone
    clone_for_log = build_attention_unet_v2(bn_cfg, seed=seed)
    replaced_layers = replace_batchnorm3d_with_instancenorm3d_v2(
        clone_for_log,
        affine=bool(in_cfg.norm_affine),
        track_running_stats=bool(in_cfg.norm_track_running_stats),
    )
    del clone_for_log

    bn_params = count_model_parameters_v2(bn_model)
    in_params = count_model_parameters_v2(in_model)
    bn_inv = inspect_model_normalization_v2(bn_model)
    in_inv = inspect_model_normalization_v2(in_model)

    bn_named = dict(bn_model.named_parameters())
    in_named = dict(in_model.named_parameters())
    param_keys_match = (list(bn_named.keys()) == list(in_named.keys()))

    max_conv_diff = 0.0
    max_norm_affine_diff = 0.0
    n_conv_tensors = 0
    n_norm_affine_tensors = 0
    replaced_prefixes = {r["name"] for r in replaced_layers}
    for pname in bn_named:
        if pname not in in_named:
            continue
        diff = float((bn_named[pname].detach().float() - in_named[pname].detach().float()).abs().max().item())
        parent_mod = pname.rsplit(".", 1)[0]
        if parent_mod in replaced_prefixes:
            n_norm_affine_tensors += 1
            max_norm_affine_diff = max(max_norm_affine_diff, diff)
        else:
            n_conv_tensors += 1
            max_conv_diff = max(max_conv_diff, diff)

    bn_sd = bn_model.state_dict()
    in_sd = in_model.state_dict()
    bn_only_buffers = sorted(set(bn_sd.keys()) - set(in_sd.keys()))
    in_only_buffers = sorted(set(in_sd.keys()) - set(bn_sd.keys()))
    bn_only_elements = int(sum(int(bn_sd[k].numel()) for k in bn_only_buffers))

    # Config diff against Milestone 3A baseline recipe
    bn_pilot_cfg = Fold0PilotConfigV2(model_preset=baseline_preset, seed=seed, max_epochs=max_epochs).to_dict()
    in_pilot_cfg = build_fold0_instancenorm_config_v2(
        model_preset=candidate_preset, max_epochs=max_epochs
    ).to_dict()
    if m3a_run_metadata_path is not None and Path(m3a_run_metadata_path).is_file():
        m3a_meta = json.loads(Path(m3a_run_metadata_path).read_text(encoding="utf-8"))
        ref_cfg = dict(m3a_meta.get("config", bn_pilot_cfg))
    else:
        ref_cfg = bn_pilot_cfg

    expected_diff_keys = {
        "run_id",
        "pilot_label",
        "run_training",
        "model_preset",
        "model_architecture",
        "normalization",
        "normalization_options",
    }
    unexpected_config_diffs: Dict[str, Any] = {}
    recorded_intended_diffs: Dict[str, Any] = {}
    for k in sorted(set(ref_cfg.keys()) | set(in_pilot_cfg.keys())):
        rv = ref_cfg.get(k)
        iv = in_pilot_cfg.get(k)
        if k == "model_architecture" and isinstance(rv, Mapping) and isinstance(iv, Mapping):
            rv_c = canonicalize_model_architecture_v2(rv)
            iv_c = canonicalize_model_architecture_v2(iv)
            if rv_c != iv_c:
                recorded_intended_diffs[k] = {"baseline": rv_c, "candidate": iv_c}
        elif k == "early_stopping":
            if canonicalize_early_stopping_config_v2(rv) != canonicalize_early_stopping_config_v2(iv):
                unexpected_config_diffs[k] = {
                    "baseline": canonicalize_early_stopping_config_v2(rv),
                    "candidate": canonicalize_early_stopping_config_v2(iv),
                }
        elif rv != iv:
            if k in expected_diff_keys:
                recorded_intended_diffs[k] = {"baseline": rv, "candidate": iv}
            else:
                unexpected_config_diffs[k] = {"baseline": rv, "candidate": iv}

    # Sampling-plan parity check against approved manifest + M3A epoch_history.json
    sampling_check: Dict[str, Any] = {"checked": False, "epochs_checked": 0, "all_matched_m3a": None}
    if manifest_path is not None and Path(manifest_path).is_file():
        manifest = load_verified_manifest_v2(manifest_path)
        fold0_cases = manifest["folds"][0]["train_cases"]
        # Build lightweight case dicts containing only case_id & patient_id for exact sampler parity
        case_dicts = [
            {"case_id": cid, "patient_id": cid.rsplit("-", 1)[0], "fold": 0, "partition": "train"}
            for cid in fold0_cases
        ]
        sampler = PatientBalancedScanSamplerV2(
            case_dicts,
            config=PatientBalancedSamplerConfigV2(samples_per_epoch=None, base_seed=seed),
        )
        live_plan_shas = [hash_sampling_plan_v2(sampler.plan_epoch(ep)) for ep in range(int(max_epochs))]
        sampling_check["checked"] = True
        sampling_check["epochs_checked"] = len(live_plan_shas)
        sampling_check["epoch_sampling_plan_sha256s"] = live_plan_shas
        if m3a_epoch_history_path is not None and Path(m3a_epoch_history_path).is_file():
            m3a_hist = json.loads(Path(m3a_epoch_history_path).read_text(encoding="utf-8")).get("history", [])
            m3a_shas = [str(h["sampling_plan_sha256"]) for h in m3a_hist[: int(max_epochs)]]
            matches = [a == b for a, b in zip(live_plan_shas, m3a_shas)]
            sampling_check["m3a_history_compared"] = True
            sampling_check["n_epochs_matched_m3a"] = int(sum(matches))
            sampling_check["all_matched_m3a"] = bool(len(m3a_shas) == len(live_plan_shas) and all(matches))

    # Count replaced layers by architectural block
    replaced_by_role: Dict[str, int] = {}
    for r in replaced_layers:
        replaced_by_role[r["role"]] = replaced_by_role.get(r["role"], 0) + 1

    all_passed = bool(
        bn_params["total"] == in_params["total"]
        and param_keys_match
        and max_conv_diff == 0.0
        and max_norm_affine_diff == 0.0
        and in_inv["n_batchnorm3d"] == 0
        and len(replaced_layers) == bn_inv["n_batchnorm3d"]
        and len(in_only_buffers) == 0
        and len(unexpected_config_diffs) == 0
        and (sampling_check.get("all_matched_m3a") in (None, True))
    )

    return {
        "ablation_version": NORM_ABLATION_V2_VERSION,
        "all_parity_checks_passed": all_passed,
        "seed": int(seed),
        "baseline_preset": baseline_preset,
        "candidate_preset": candidate_preset,
        "parameter_parity": {
            "baseline_params": bn_params,
            "candidate_params": in_params,
            "exact_param_count_match": (bn_params["total"] == in_params["total"]),
            "exact_param_key_order_match": param_keys_match,
            "n_conv_and_other_tensors_checked": n_conv_tensors,
            "max_abs_diff_initial_conv_weights": max_conv_diff,
            "n_norm_affine_tensors_checked": n_norm_affine_tensors,
            "max_abs_diff_initial_norm_affine": max_norm_affine_diff,
        },
        "normalization_coverage": {
            "baseline_inventory": {k: v for k, v in bn_inv.items() if k != "layers"},
            "candidate_inventory": {k: v for k, v in in_inv.items() if k != "layers"},
            "n_layers_replaced": len(replaced_layers),
            "replaced_by_role": replaced_by_role,
            "replaced_layers": replaced_layers,
            "preexisting_monai_merge_layers_preserved": [
                lyr for lyr in in_inv["layers"] if lyr["role"] == "decoder_merge_preexisting"
            ],
        },
        "unavoidable_differences": {
            "n_batchnorm_running_buffers_removed": len(bn_only_buffers),
            "n_batchnorm_running_buffer_elements_removed": bn_only_elements,
            "candidate_extra_buffers": in_only_buffers,
            "explanation": (
                "BatchNorm3d maintains 3 buffers per replaced layer (running_mean, running_var, "
                "num_batches_tracked; 26 x 3 = 78 buffers / 5,922 elements in baseline_full). "
                "InstanceNorm3d(affine=True, track_running_stats=False) computes per-instance, "
                "per-channel spatial statistics dynamically at both train and eval time and stores "
                "zero running buffers. In addition, MONAI's 4 decoder merge.adn.N blocks already "
                "use InstanceNorm3d(affine=False, track_running_stats=False) in both variants and "
                "are preserved identically so trainable parameter counts match (23,628,677)."
            ),
        },
        "config_parity": {
            "intended_differences": recorded_intended_diffs,
            "unexpected_differences": unexpected_config_diffs,
        },
        "sampling_plan_parity": sampling_check,
    }


# ══════════════════════════════════════════════════════════════════════════════
# 3. PREDECLARED COMPARISON EVALUATOR (BEST & FINAL EPOCH SEPARATELY)
# ══════════════════════════════════════════════════════════════════════════════

def compute_netc_spatial_overlap_summary_v2(
    case_diagnostics: Sequence[Mapping[str, Any]],
) -> Dict[str, Any]:
    """
    Compute spatial-overlap diagnostics for Label 1 (NETC) across all evaluated scans.

    Explicitly separates:
      - ``n_present_ref_scans``: scans with NETC reference voxels > 0.
      - ``n_nonzero_spatial_overlap_scans``: scans with ref > 0 AND overlap TP > 0.
      - ``n_missed_empty_pred_scans``: scans with ref > 0 AND pred == 0.
      - ``n_disjoint_both_present_scans``: scans with ref > 0 AND pred > 0 AND TP == 0.
      - ``n_zero_overlap_present_ref_scans``: total ref > 0 scans with TP == 0
        (sum of missed-empty-pred and disjoint both-present scans).
      - ``total_overlap_tp_voxels``: total true-positive NETC overlap voxels.

    Never equates nonempty NETC prediction presence with lesion detection.
    """
    n_present_ref = 0
    n_absent_ref = 0
    n_nonzero_overlap = 0
    n_missed_empty_pred = 0
    n_disjoint_both_present = 0
    n_empty_ref_fp_scans = 0
    total_overlap_tp = 0
    total_ref_vox = 0
    total_pred_vox_on_present = 0
    total_fp_vox_on_empty_ref = 0

    present_dices: List[float] = []
    per_patient_present_dices: Dict[str, List[float]] = {}
    per_present_scan: List[Dict[str, Any]] = []

    for c in case_diagnostics:
        cid = str(c["case_id"])
        pid = str(c["patient_id"])
        netc = c["regions"]["NETC"]
        ref_v = int(netc["ref_voxels"])
        pred_v = int(netc["pred_voxels"])
        dice_v = float(netc["dice"])
        cm = c.get("confusion_5x5")
        if cm is not None:
            tp = int(cm[1][1])
        else:
            # Fallback derived from Dice = 2*TP / (ref + pred) only if confusion_5x5 omitted
            tp = int(round(0.5 * dice_v * (ref_v + pred_v))) if (ref_v > 0 and pred_v > 0) else 0

        if ref_v > 0:
            n_present_ref += 1
            total_ref_vox += ref_v
            total_pred_vox_on_present += pred_v
            total_overlap_tp += tp
            present_dices.append(dice_v)
            per_patient_present_dices.setdefault(pid, []).append(dice_v)
            if tp > 0:
                n_nonzero_overlap += 1
                status = "nonzero_spatial_overlap"
            elif pred_v == 0:
                n_missed_empty_pred += 1
                status = "missed_empty_pred"
            else:
                n_disjoint_both_present += 1
                status = "disjoint_both_present_zero_overlap"
            per_present_scan.append(
                {
                    "case_id": cid,
                    "patient_id": pid,
                    "ref_voxels": ref_v,
                    "pred_voxels": pred_v,
                    "overlap_tp_voxels": tp,
                    "dice": round(dice_v, 6),
                    "status": status,
                }
            )
        else:
            n_absent_ref += 1
            if pred_v > 0:
                n_empty_ref_fp_scans += 1
                total_fp_vox_on_empty_ref += pred_v

    patient_avg_pres = (
        float(np.mean([float(np.mean(vals)) for vals in per_patient_present_dices.values()]))
        if per_patient_present_dices
        else None
    )
    scan_level_pres = float(np.mean(present_dices)) if present_dices else None

    return {
        "terminology_note": (
            "Nonempty NETC prediction presence (both_present) is NOT lesion detection because "
            "predicted and reference masks can be spatially disjoint (overlap TP = 0, Dice = 0.0). "
            "Evaluate NETC using present-reference Dice, spatial overlap TP voxels, missed-reference "
            "scans, and scans with nonzero spatial overlap."
        ),
        "n_scans_total": len(case_diagnostics),
        "n_present_ref_scans": n_present_ref,
        "n_absent_ref_scans": n_absent_ref,
        "n_nonzero_spatial_overlap_scans": n_nonzero_overlap,
        "n_zero_overlap_present_ref_scans": n_missed_empty_pred + n_disjoint_both_present,
        "n_missed_empty_pred_scans": n_missed_empty_pred,
        "n_disjoint_both_present_scans": n_disjoint_both_present,
        "total_overlap_tp_voxels": total_overlap_tp,
        "total_ref_voxels": total_ref_vox,
        "total_pred_voxels_on_present_ref": total_pred_vox_on_present,
        "n_empty_ref_fp_scans": n_empty_ref_fp_scans,
        "total_fp_voxels_on_empty_ref": total_fp_vox_on_empty_ref,
        "patient_avg_dice_present_ref": None if patient_avg_pres is None else round(patient_avg_pres, 6),
        "scan_level_dice_present_ref": None if scan_level_pres is None else round(scan_level_pres, 6),
        "per_present_ref_scan": per_present_scan,
    }


def _extract_predeclared_checkpoint_metrics(
    repro: Mapping[str, Any],
    zero4_audit: Mapping[str, Any],
    zero_probe: Mapping[str, Any],
    *,
    checkpoint_role: str,
    epoch_index: int,
) -> Dict[str, Any]:
    """Assemble the predeclared Milestone 3C/3D metric block for one checkpoint (best or final/latest)."""
    pm4 = repro["primary_macro_4"]
    prs = repro["per_region_summary"]
    probe_key = "amp" if "amp" in zero_probe["pure_zero_input_probes"] else "fp32"
    zp = zero_probe["pure_zero_input_probes"][probe_key]
    netc_overlap = (
        compute_netc_spatial_overlap_summary_v2(repro["case_diagnostics"])
        if repro.get("case_diagnostics")
        else None
    )

    return {
        "checkpoint_role": checkpoint_role,
        "epoch_index": int(epoch_index),
        "n_patients": int(repro["n_patients"]),
        "n_scans": int(repro["n_scans"]),
        "primary_macro_4": {
            "patient_avg_dice_all": float(pm4["dice_all"]["patient_averaged"]["mean"]),
            "scan_level_dice_all": float(pm4["dice_all"]["scan_level"]["mean"]),
            "patient_avg_dice_present_ref": float(pm4["dice_present_ref"]["patient_averaged"]["mean"]),
            "scan_level_dice_present_ref": float(pm4["dice_present_ref"]["scan_level"]["mean"]),
            "patient_avg_hd95_defined_mm": pm4["hd95_defined_mm"]["patient_averaged"]["mean"],
            "patient_avg_hd95_penalized_mm": pm4["hd95_penalized_mm"]["patient_averaged"]["mean"],
        },
        "per_region": {
            rname: {
                "group": prs[rname]["group"],
                "patient_avg_dice_all": float(prs[rname]["patient_avg_dice_all"]),
                "scan_level_dice_all": float(prs[rname]["scan_level_dice_all"]),
                "patient_avg_dice_present_ref": prs[rname]["patient_avg_dice_present_ref"],
                "patient_avg_hd95_defined_mm": prs[rname]["patient_avg_hd95_defined_mm"],
                "empty_reference_strata": dict(prs[rname]["empty_reference_strata"]),
            }
            for rname in PRIMARY_REGIONS_V2 + AUXILIARY_REGIONS_V2
        },
        "patient_rows": list(repro.get("patient_rows", [])),
        "netc_spatial_overlap": netc_overlap,
        "empty_ref_false_positives": {
            "ET_fp_scans": int(prs["ET"]["empty_reference_strata"]["false_positive_empty_ref"]),
            "ET_absent_total_scans": int(
                prs["ET"]["empty_reference_strata"]["both_empty"]
                + prs["ET"]["empty_reference_strata"]["false_positive_empty_ref"]
            ),
            "ET_fp_voxels": int(prs["ET"]["empty_reference_strata"]["total_fp_voxels_on_empty_ref"]),
            "ET_empty_ref_specificity": prs["ET"]["empty_reference_strata"]["empty_ref_specificity"],
            "RC_fp_scans": int(prs["RC"]["empty_reference_strata"]["false_positive_empty_ref"]),
            "RC_absent_total_scans": int(
                prs["RC"]["empty_reference_strata"]["both_empty"]
                + prs["RC"]["empty_reference_strata"]["false_positive_empty_ref"]
            ),
            "RC_fp_voxels": int(prs["RC"]["empty_reference_strata"]["total_fp_voxels_on_empty_ref"]),
            "RC_empty_ref_specificity": prs["RC"]["empty_reference_strata"]["empty_ref_specificity"],
        },
        "all_four_zero_mri_audit": {
            "mask_definition": zero4_audit["mask_definition"],
            "n_scans_with_all_four_zero_pred": int(zero4_audit["n_scans_with_all_four_zero_pred"]),
            "n_scans_unaffected_zero_pred": int(zero4_audit["n_scans_unaffected_zero_pred"]),
            "n_scans_with_outside_crop_pred": int(zero4_audit["n_scans_with_outside_crop_pred"]),
            "total_all_four_zero_pred_voxels": int(zero4_audit["total_all_four_zero_pred_voxels"]),
            "max_scan_all_four_zero_pred_voxels": int(
                zero4_audit["per_scan"][0]["all_four_zero_pred_voxels"]
            ) if zero4_audit["per_scan"] else 0,
            "max_scan_case_id": zero4_audit["per_scan"][0]["case_id"] if zero4_audit["per_scan"] else None,
        },
        "pure_zero_diagnostic_probe": {
            "disclaimer": (
                "Diagnostic sanity probe on a synthetic all-zero input tensor ONLY — "
                "NOT a clinical performance metric."
            ),
            "precision_mode": probe_key,
            "predicted_fg_voxels": int(zp["predicted_fg_voxels"]),
            "predicted_fg_fraction": float(zp["predicted_fg_fraction"]),
            "predicted_counts_by_class": dict(zp["predicted_counts_by_class"]),
            "all_logits_finite": bool(zp["all_logits_finite"]),
        },
    }


def evaluate_ablation_run_diagnostics_v2(
    *,
    run_dir: Path,
    data_dir: Path,
    eval_output_dir: Path,
    device: torch.device,
    manifest_path: Path = DEFAULT_MANIFEST_PATH,
    cache_dir: Optional[Path] = None,
    save_predictions: bool = True,
    case_dicts_override: Optional[Sequence[Mapping[str, Any]]] = None,
    allow_synthetic_override: bool = False,
) -> Dict[str, Any]:
    """
    Evaluate a completed Fold 0 run's ``best.pt`` AND ``last.pt`` (final epoch)
    separately on Fold 0 inner validation (outer test locked; image-only
    inference; zero threshold tuning or prediction masking) and compute all
    predeclared Milestone 3C metrics, all-four-zero MRI counts, and the
    pure-zero diagnostic probe.
    """
    run_dir = Path(run_dir)
    eval_output_dir = Path(eval_output_dir)
    eval_output_dir.mkdir(parents=True, exist_ok=True)
    run_meta = json.loads((run_dir / "run_metadata.json").read_text(encoding="utf-8"))
    cfg = run_meta["config"]
    preset_name = str(cfg["model_preset"])
    patch_size = tuple(int(x) for x in cfg["patch_size"])
    use_amp = bool(cfg.get("use_amp", True))

    best_ckpt = run_dir / "checkpoints" / "best.pt"
    last_ckpt = run_dir / "checkpoints" / "last.pt"
    if not best_ckpt.is_file() or not last_ckpt.is_file():
        raise FileNotFoundError(f"Expected both best.pt and last.pt inside {run_dir / 'checkpoints'}.")

    ck_best = torch.load(best_ckpt, map_location="cpu", weights_only=False)
    ck_last = torch.load(last_ckpt, map_location="cpu", weights_only=False)
    best_ep = int(ck_best.get("epoch", run_meta.get("best_epoch", -1)))
    final_ep = int(ck_last.get("epoch", int(run_meta.get("epochs_completed", 1)) - 1))
    planned_max_epochs = int(cfg.get("max_epochs", run_meta.get("planned_max_epochs", final_ep + 1)))
    epochs_completed = int(run_meta.get("epochs_completed", final_ep + 1))
    es_state = run_meta.get("early_stopping_state") or ck_last.get("extra", {}).get("early_stopping_state")
    reached_max = bool(epochs_completed >= planned_max_epochs)
    stopped_early = bool(
        run_meta.get("stopped_early", bool(es_state and es_state.get("stopped"))) and not reached_max
    )
    is_partial_run = bool(not reached_max and not stopped_early)
    if reached_max:
        run_status = "completed"
        stop_reason = str(run_meta.get("stop_reason") or "reached_max_epochs")
        latest_role = "final_epoch"
    elif stopped_early:
        run_status = "completed_early_stopped"
        stop_reason = str(
            run_meta.get("stop_reason")
            or (es_state.get("stop_reason") if es_state else None)
            or "early_stopping_patience_reached"
        )
        latest_role = "last_completed_checkpoint"
    else:
        run_status = "interrupted_partial"
        stop_reason = str(
            run_meta.get("stop_reason")
            or f"interrupted_partial (completed {epochs_completed}/{planned_max_epochs} epochs)"
        )
        latest_role = "interrupted_partial_last_completed_checkpoint"

    # Check if best.pt and last.pt have identical weights
    same_keys = (set(ck_best["model_state_dict"].keys()) == set(ck_last["model_state_dict"].keys()))
    max_w_diff = (
        max(
            float((ck_best["model_state_dict"][k].float() - ck_last["model_state_dict"][k].float()).abs().max().item())
            for k in ck_best["model_state_dict"]
        )
        if same_keys
        else float("inf")
    )
    weights_identical = bool(same_keys and max_w_diff == 0.0)

    def _eval_one(ckpt_path: Path, ck_obj: Mapping[str, Any], role: str, ep_idx: int) -> Tuple[Dict[str, Any], Dict[str, Any], Dict[str, Any], Dict[str, Any]]:
        sub_out = eval_output_dir / role
        repro = reproduce_inner_validation_review_v2(
            checkpoint_path=ckpt_path,
            run_metadata=run_meta,
            data_dir=data_dir,
            output_dir=sub_out,
            device=device,
            manifest_path=manifest_path,
            cache_dir=cache_dir,
            partition="val",
            save_predictions=save_predictions,
            case_dicts_override=case_dicts_override,
            allow_synthetic_override=allow_synthetic_override,
        )
        z4 = audit_all_four_zero_predictions_v2(repro["case_diagnostics"], data_dir)
        mdl = build_attention_unet_v2(ATTENTION_UNET_PRESETS_V2[preset_name]).to(device)
        mdl.load_state_dict(ck_obj["model_state_dict"], strict=True)
        mdl.eval()
        zp = inspect_checkpoint_batchnorm_and_zero_probe_v2(
            mdl, device, patch_size=patch_size, use_amp=use_amp
        )
        del mdl
        if device.type == "cuda" and torch.cuda.is_available():
            torch.cuda.empty_cache()
        summary = _extract_predeclared_checkpoint_metrics(
            repro, z4, zp, checkpoint_role=role, epoch_index=ep_idx
        )
        return summary, repro, z4, zp

    best_summary, best_repro, best_z4, best_zp = _eval_one(best_ckpt, ck_best, "best_checkpoint", best_ep)
    if weights_identical:
        final_summary = _extract_predeclared_checkpoint_metrics(
            best_repro, best_z4, best_zp, checkpoint_role=latest_role, epoch_index=final_ep
        )
        final_repro = best_repro
        final_z4 = best_z4
    else:
        final_summary, final_repro, final_z4, _ = _eval_one(last_ckpt, ck_last, latest_role, final_ep)

    arch = canonicalize_model_architecture_v2(cfg.get("model_architecture") or {})
    return {
        "ablation_version": NORM_ABLATION_V2_VERSION,
        "run_id": run_meta.get("run_id", preset_name),
        "model_preset": preset_name,
        "normalization": arch["normalization"],
        "normalization_options": {
            "affine": bool(arch["norm_affine"]),
            "track_running_stats": bool(arch["norm_track_running_stats"]),
        },
        "outer_test_locked": True,
        "run_status": run_status,
        "stop_reason": stop_reason,
        "stopped_early": stopped_early,
        "is_partial_run": is_partial_run,
        "planned_max_epochs": planned_max_epochs,
        "epochs_completed": epochs_completed,
        "latest_checkpoint_role": latest_role,
        "early_stopping_state": es_state,
        "best_epoch": best_ep,
        "final_epoch": final_ep,
        "best_and_final_weights_identical": weights_identical,
        "best_vs_final_max_abs_weight_diff": max_w_diff,
        "best_checkpoint": best_summary,
        "final_epoch_checkpoint": final_summary,
        "best_case_diagnostics": best_repro["case_diagnostics"],
        "final_case_diagnostics": final_repro["case_diagnostics"],
        "best_all_four_zero_per_scan": best_z4["per_scan"],
        "final_all_four_zero_per_scan": final_z4["per_scan"],
    }


def build_predeclared_norm_comparison_v2(
    baseline_diag: Mapping[str, Any],
    candidate_diag: Mapping[str, Any],
) -> Dict[str, Any]:
    """
    Build the predeclared side-by-side comparison between BatchNorm3d (M3A)
    and InstanceNorm3d (M3C), reporting BOTH best-checkpoint and final-epoch
    metrics separately. Framed explicitly as a single-seed exploratory Fold 0
    comparison — NOT proof that one normalization is universally superior.
    """
    def _delta(cand_v: Optional[float], base_v: Optional[float]) -> Optional[float]:
        if cand_v is None or base_v is None:
            return None
        return round(float(cand_v) - float(base_v), 6)

    def _compare_block(b_blk: Mapping[str, Any], c_blk: Mapping[str, Any]) -> Dict[str, Any]:
        rows: List[Dict[str, Any]] = []
        rows.append(
            {
                "metric": "Primary Macro-4 Dice (Patient-Avg, All)",
                "category": "primary_macro",
                "batchnorm3d": round(b_blk["primary_macro_4"]["patient_avg_dice_all"], 4),
                "instancenorm3d": round(c_blk["primary_macro_4"]["patient_avg_dice_all"], 4),
                "delta_in_minus_bn": _delta(
                    c_blk["primary_macro_4"]["patient_avg_dice_all"],
                    b_blk["primary_macro_4"]["patient_avg_dice_all"],
                ),
            }
        )
        rows.append(
            {
                "metric": "Primary Macro-4 Dice (Patient-Avg, Present Ref)",
                "category": "primary_macro",
                "batchnorm3d": round(b_blk["primary_macro_4"]["patient_avg_dice_present_ref"], 4),
                "instancenorm3d": round(c_blk["primary_macro_4"]["patient_avg_dice_present_ref"], 4),
                "delta_in_minus_bn": _delta(
                    c_blk["primary_macro_4"]["patient_avg_dice_present_ref"],
                    b_blk["primary_macro_4"]["patient_avg_dice_present_ref"],
                ),
            }
        )
        for rname in PRIMARY_REGIONS_V2 + AUXILIARY_REGIONS_V2:
            br = b_blk["per_region"][rname]
            cr = c_blk["per_region"][rname]
            rows.append(
                {
                    "metric": f"{rname} Pt-Avg Dice (All)",
                    "category": f"region_{br['group']}",
                    "batchnorm3d": round(br["patient_avg_dice_all"], 4),
                    "instancenorm3d": round(cr["patient_avg_dice_all"], 4),
                    "delta_in_minus_bn": _delta(cr["patient_avg_dice_all"], br["patient_avg_dice_all"]),
                }
            )
            rows.append(
                {
                    "metric": f"{rname} Pt-Avg Dice (Present Ref)",
                    "category": f"region_{br['group']}",
                    "batchnorm3d": None if br["patient_avg_dice_present_ref"] is None else round(br["patient_avg_dice_present_ref"], 4),
                    "instancenorm3d": None if cr["patient_avg_dice_present_ref"] is None else round(cr["patient_avg_dice_present_ref"], 4),
                    "delta_in_minus_bn": _delta(cr["patient_avg_dice_present_ref"], br["patient_avg_dice_present_ref"]),
                }
            )
        # Empty-reference false positives (ET and RC)
        bfp = b_blk["empty_ref_false_positives"]
        cfp = c_blk["empty_ref_false_positives"]
        for key, label in (
            ("ET_fp_scans", "ET Empty-Ref FP Scans"),
            ("ET_fp_voxels", "ET Empty-Ref Total FP Voxels"),
            ("RC_fp_scans", "RC Empty-Ref FP Scans"),
            ("RC_fp_voxels", "RC Empty-Ref Total FP Voxels"),
        ):
            rows.append(
                {
                    "metric": label,
                    "category": "empty_ref_fp",
                    "batchnorm3d": bfp[key],
                    "instancenorm3d": cfp[key],
                    "delta_in_minus_bn": int(cfp[key]) - int(bfp[key]),
                }
            )
        # All-four-zero MRI counts across all 41 inner-val scans
        bz4 = b_blk["all_four_zero_mri_audit"]
        cz4 = c_blk["all_four_zero_mri_audit"]
        for key, label in (
            ("n_scans_with_all_four_zero_pred", "All-Four-Zero MRI: Affected Scans (>0 FG vox)"),
            ("total_all_four_zero_pred_voxels", "All-Four-Zero MRI: Total FG Voxels (41 scans)"),
            ("max_scan_all_four_zero_pred_voxels", "All-Four-Zero MRI: Worst-Scan FG Voxels"),
        ):
            rows.append(
                {
                    "metric": label,
                    "category": "all_four_zero_diagnostic",
                    "batchnorm3d": bz4[key],
                    "instancenorm3d": cz4[key],
                    "delta_in_minus_bn": int(cz4[key]) - int(bz4[key]),
                }
            )
        # Pure-zero diagnostic probe (explicitly NOT a clinical metric)
        bzp = b_blk["pure_zero_diagnostic_probe"]
        czp = c_blk["pure_zero_diagnostic_probe"]
        rows.append(
            {
                "metric": "Pure-Zero 128^3 Diagnostic Probe FG Voxels (NOT Clinical Metric)",
                "category": "pure_zero_diagnostic",
                "batchnorm3d": bzp["predicted_fg_voxels"],
                "instancenorm3d": czp["predicted_fg_voxels"],
                "delta_in_minus_bn": int(czp["predicted_fg_voxels"]) - int(bzp["predicted_fg_voxels"]),
            }
        )
        return {
            "baseline_epoch_index": b_blk["epoch_index"],
            "candidate_epoch_index": c_blk["epoch_index"],
            "comparison_rows": rows,
        }

    return {
        "ablation_version": NORM_ABLATION_V2_VERSION,
        "interpretation_disclaimer": (
            "Single-seed exploratory Fold 0 inner-validation comparison (BatchNorm3d vs. "
            "InstanceNorm3d under an identical 10-epoch recipe; outer-test locked). "
            "Dice measures voxel overlap, not clinical diagnostic accuracy. Pure-zero "
            "probe outputs are numerical diagnostics, not clinical performance metrics. "
            "Results do NOT prove universal superiority of one normalization scheme."
        ),
        "outer_test_locked": True,
        "baseline_run_id": baseline_diag["run_id"],
        "candidate_run_id": candidate_diag["run_id"],
        "best_checkpoint_comparison": _compare_block(
            baseline_diag["best_checkpoint"], candidate_diag["best_checkpoint"]
        ),
        "final_epoch_comparison": _compare_block(
            baseline_diag["final_epoch_checkpoint"], candidate_diag["final_epoch_checkpoint"]
        ),
    }


# ══════════════════════════════════════════════════════════════════════════════
# 4. SIDE-BY-SIDE COMPARISON CURVES & MATCHED-CASE TRIPLANAR OVERLAYS
# ══════════════════════════════════════════════════════════════════════════════

def plot_norm_comparison_curves_v2(
    bn_history: Sequence[Mapping[str, Any]],
    in_history: Sequence[Mapping[str, Any]],
    output_path: Path,
    *,
    baseline_short_label: str = "BN",
    candidate_short_label: str = "IN",
    baseline_legend_label: str = "BatchNorm3d",
    candidate_legend_label: str = "InstanceNorm3d",
    loss_panel_subtitle: str = "(BatchNorm3d Dashed vs InstanceNorm3d Solid)",
    loss_panel_note: Optional[str] = None,
    suptitle: str = (
        "Milestone 3C — Controlled Fold 0 Normalization Comparison: "
        "BatchNorm3d vs InstanceNorm3d (Single-Seed Exploratory; Outer Test Locked)"
    ),
    subtitle: Optional[str] = None,
) -> str:
    """
    Render 3-panel side-by-side learning-curve comparison between a baseline
    run and candidate run (defaults preserve Milestone 3C BatchNorm3d vs.
    InstanceNorm3d reporting unchanged):
      A. Training total, soft-Dice, and CE loss.
      B. Inner-validation patient-averaged Primary Macro-4 Dice (best markers).
      C. Inner-validation per-region Dice (WT, RC, ET, NETC all-state*).
    """
    if not bn_history or not in_history:
        raise ValueError("Both baseline and candidate histories must be non-empty.")
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ep_bn = [int(h["epoch"]) + 1 for h in bn_history]
    ep_in = [int(h["epoch"]) + 1 for h in in_history]

    fig, axes = plt.subplots(1, 3, figsize=(18.4, 6.1 if loss_panel_note else (5.7 if subtitle else 5.4)), dpi=170)
    fig.subplots_adjust(
        left=0.055,
        right=0.975,
        top=0.75 if subtitle else 0.79,
        bottom=0.22 if loss_panel_note else 0.14,
        wspace=0.27,
    )

    # Panel A: Training Loss (Total, Dice, CE)
    ax = axes[0]
    ax.plot(ep_bn, [float(h["train_loss"]) for h in bn_history], "--o", color="#1D4ED8", lw=1.9, ms=4.0, label=f"{baseline_short_label} Total")
    ax.plot(ep_in, [float(h["train_loss"]) for h in in_history], "-o", color="#DC2626", lw=2.2, ms=4.5, label=f"{candidate_short_label} Total")
    ax.plot(ep_bn, [float(h["train_dice_loss"]) for h in bn_history], ":^", color="#60A5FA", lw=1.5, ms=3.5, label=f"{baseline_short_label} Soft-Dice")
    ax.plot(ep_in, [float(h["train_dice_loss"]) for h in in_history], "-^", color="#F97316", lw=1.8, ms=4.0, label=f"{candidate_short_label} Soft-Dice")
    ax.plot(ep_bn, [float(h["train_ce_loss"]) for h in bn_history], ":s", color="#93C5FD", lw=1.5, ms=3.5, label=f"{baseline_short_label} CE")
    ax.plot(ep_in, [float(h["train_ce_loss"]) for h in in_history], "-s", color="#10B981", lw=1.8, ms=4.0, label=f"{candidate_short_label} CE")
    ax.set_xlabel("Epoch (1-indexed)")
    ax.set_ylabel("Mean Training Loss")
    ax.set_title(f"A. Training Loss Decomposition\n{loss_panel_subtitle}", fontweight="bold", fontsize=9.6)
    ax.grid(alpha=0.35, ls="--")
    ax.legend(fontsize=7.3, ncol=2, loc="upper right")
    if loss_panel_note:
        ax.text(
            0.5,
            -0.27,
            loss_panel_note,
            transform=ax.transAxes,
            fontsize=7.3,
            va="top",
            ha="center",
            color="#7C2D12",
            bbox={"boxstyle": "round,pad=0.32", "facecolor": "#FEF3C7", "edgecolor": "#D97706", "alpha": 0.95},
        )

    # Panel B: Inner-val Macro-4 Dice
    ax = axes[1]
    bn_m4 = [float(h["val_selection_score"]) for h in bn_history]
    in_m4 = [float(h["val_selection_score"]) for h in in_history]
    ax.plot(ep_bn, bn_m4, "--s", color="#1D4ED8", lw=2.0, ms=4.8, label=f"{baseline_legend_label} (best={max(bn_m4):.4f}, last={bn_m4[-1]:.4f})")
    ax.plot(ep_in, in_m4, "-o", color="#DC2626", lw=2.4, ms=5.2, label=f"{candidate_legend_label} (best={max(in_m4):.4f}, last={in_m4[-1]:.4f})")
    b_bi = int(np.argmax(bn_m4))
    i_bi = int(np.argmax(in_m4))
    ax.scatter([ep_bn[b_bi]], [bn_m4[b_bi]], s=130, marker="*", color="#3B82F6", edgecolor="#0F172A", zorder=5)
    ax.scatter([ep_in[i_bi]], [in_m4[i_bi]], s=150, marker="*", color="#F59E0B", edgecolor="#0F172A", zorder=6)
    ax.set_ylim(0.0, 0.90)
    ax.set_xlabel("Epoch (1-indexed)")
    ax.set_ylabel("Patient-Avg Inner-Val Macro-4 Dice (All)")
    ax.set_title("B. Inner-Validation Macro-4 Trajectory\n(Best & Last Epoch Reported Separately)", fontweight="bold", fontsize=9.6)
    ax.grid(alpha=0.35, ls="--")
    ax.legend(fontsize=7.4, loc="lower right")

    # Panel C: Per-region trajectories
    ax = axes[2]
    for rname in ("WT", "RC", "ET", "NETC"):
        col = REGION_COLORS_V2[rname]
        b_v = [float(h["val_per_region_patient_avg_dice_all"][rname]) for h in bn_history]
        i_v = [float(h["val_per_region_patient_avg_dice_all"][rname]) for h in in_history]
        ax.plot(ep_bn, b_v, "--", color=col, lw=1.4, alpha=0.75, label=f"{baseline_short_label} {rname}")
        ax.plot(ep_in, i_v, "-o", color=col, lw=2.0, ms=3.5, label=f"{candidate_short_label} {rname}")
    ax.set_ylim(-0.02, 0.90)
    ax.set_xlabel("Epoch (1-indexed)")
    ax.set_ylabel("Patient-Avg Inner-Val Dice (All Scans)")
    ax.set_title(
        f"C. Per-Region Trajectories (Dashed={baseline_short_label}, Solid={candidate_short_label})\n(Check Present-Ref Table for NETC)",
        fontweight="bold",
        fontsize=9.6,
    )
    ax.grid(alpha=0.35, ls="--")
    ax.legend(fontsize=7.2, ncol=2, loc="upper left")

    fig.suptitle(suptitle, fontsize=11.3, fontweight="bold", y=0.965)
    if subtitle:
        fig.text(0.5, 0.905, subtitle, ha="center", va="top", fontsize=9.0, color="#334155")
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=170)
    plt.close(fig)
    return str(output_path)


def plot_norm_matched_case_overlay_v2(
    mri_3d: np.ndarray,
    ref_labels_3d: np.ndarray,
    bn_pred_3d: np.ndarray,
    in_pred_3d: np.ndarray,
    output_path: Path,
    *,
    case_id: str,
    patient_id: str,
    role_label: str,
    mri_sequence: str = "t1c",
    native_shape: Optional[Sequence[int]] = None,
    spacing_mm: Sequence[float] = (1.0, 1.0, 1.0),
    axcodes: str = "LAS",
    focus_source: str = "reference",
    focus_label: Optional[int] = None,
    bn_summary_line: str = "",
    in_summary_line: str = "",
    bn_row_title: Optional[str] = None,
    in_row_title: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Render a 3-row x 3-column matched-case native-space triplanar MRI overlay:
      - Row 1: Reference Annotation (*-seg.nii)
      - Row 2: BatchNorm3d Baseline Prediction (Milestone 3A)
      - Row 3: InstanceNorm3d Candidate Prediction (Milestone 3C)
    at identical native slice coordinates [x, y, z].
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.patches as mpatches
    import matplotlib.pyplot as plt

    bg = _window_mri_volume(mri_3d)
    guide_mask = ref_labels_3d if focus_source == "reference" else bn_pred_3d
    eff_focus = focus_label if (focus_label is not None and np.any(guide_mask == int(focus_label))) else None
    x, y, z = select_focus_slice_coords(guide_mask, focus_label=eff_focus)

    shape_use = tuple(int(s) for s in (native_shape or mri_3d.shape))
    sp = tuple(float(s) for s in spacing_mm)
    seq_name = MODALITY_DISPLAY_NAMES_V2.get(mri_sequence.lower(), mri_sequence.upper())

    fig, axes = plt.subplots(3, 3, figsize=(15.0, 14.2), dpi=165, facecolor="#0F172A")
    fig.subplots_adjust(left=0.035, right=0.985, top=0.86, bottom=0.085, wspace=0.06, hspace=0.28)

    views_bg = [bg[:, :, z].T, bg[:, y, :].T, bg[x, :, :].T]
    views_ref = [ref_labels_3d[:, :, z].T, ref_labels_3d[:, y, :].T, ref_labels_3d[x, :, :].T]
    views_bn = [bn_pred_3d[:, :, z].T, bn_pred_3d[:, y, :].T, bn_pred_3d[x, :, :].T]
    views_in = [in_pred_3d[:, :, z].T, in_pred_3d[:, y, :].T, in_pred_3d[x, :, :].T]
    vnames = (f"Axial (z={z})", f"Coronal (y={y})", f"Sagittal (x={x})")

    bn_base = bn_row_title or "ROW 2: BATCHNORM3D (M3A BASELINE)"
    in_base = in_row_title or "ROW 3: INSTANCENORM3D (M3C CANDIDATE)"
    row_specs = (
        ("ROW 1: REFERENCE ANNOTATION (*-seg.nii)", views_ref, "#38BDF8"),
        (
            f"{bn_base}{'  |  ' + bn_summary_line if bn_summary_line else ''}",
            views_bn,
            "#FB7185",
        ),
        (
            f"{in_base}{'  |  ' + in_summary_line if in_summary_line else ''}",
            views_in,
            "#34D399",
        ),
    )

    for r, (rlabel, masks, rcol) in enumerate(row_specs):
        for c in range(3):
            ax = axes[r, c]
            ax.set_facecolor("#000000")
            ax.imshow(
                _compose_5class_overlay(views_bg[c], masks[c], alpha=0.48),
                origin="lower",
                interpolation="nearest",
            )
            _draw_contours(ax, masks[c], linewidth=0.88)
            ax.set_xticks([])
            ax.set_yticks([])
            for spn in ax.spines.values():
                spn.set_edgecolor("#475569")
                spn.set_linewidth(0.85)
            ax.set_title(vnames[c], color="#E2E8F0", fontsize=9.4, fontweight="bold", pad=4)
        fig.text(
            0.5,
            axes[r, 0].get_position().y1 + 0.018,
            rlabel,
            ha="center",
            va="bottom",
            color=rcol,
            fontsize=9.6,
            fontweight="bold",
        )

    fig.text(
        0.5,
        0.978,
        f"Matched-Case Comparison ({role_label}) — {case_id} (Patient {patient_id})",
        ha="center",
        va="top",
        color="#FFFFFF",
        fontsize=12.2,
        fontweight="bold",
    )
    fig.text(
        0.5,
        0.949,
        f"MRI Underlay: {seq_name}  |  Native: {shape_use[0]}x{shape_use[1]}x{shape_use[2]} @ {sp[0]:.2f}x{sp[1]:.2f}x{sp[2]:.2f} mm ({axcodes})  |  Slice [x={x}, y={y}, z={z}] (Review-Only; Single-Seed Exploratory)",
        ha="center",
        va="top",
        color="#CBD5E1",
        fontsize=8.9,
    )

    handles = [
        mpatches.Patch(facecolor=BRATS_LABELS[i]["hex"], edgecolor="#FFFFFF", label=BRATS_LABELS[i]["full"])
        for i in (1, 2, 3, 4)
    ]
    leg = fig.legend(
        handles=handles,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.012),
        ncol=2,
        frameon=True,
        facecolor="#1E293B",
        edgecolor="#475569",
        fontsize=8.3,
    )
    for t in leg.get_texts():
        t.set_color("#F8FAFC")

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=165, facecolor="#0F172A")
    plt.close(fig)

    return {
        "output_path": str(output_path),
        "case_id": case_id,
        "patient_id": patient_id,
        "role_label": role_label,
        "mri_sequence": mri_sequence,
        "slice_xyz": [int(x), int(y), int(z)],
        "native_shape": list(shape_use),
        "spacing_mm": list(sp),
        "axcodes": axcodes,
    }


# ══════════════════════════════════════════════════════════════════════════════
# 5. SAVED-ARTIFACT REVIEW, LOCAL PATH RESOLUTION & TRAIN-EQUIVALENCE HELPERS
# ══════════════════════════════════════════════════════════════════════════════

def _sha256_file_v2(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def resolve_local_prediction_path_v2(
    case_id: str,
    search_roots: Sequence[Path],
    *,
    embedded_path: Optional[str] = None,
) -> Path:
    """
    Resolve a locally saved native-space prediction NIfTI for ``case_id``
    strictly within ``search_roots``. Remote paths embedded inside Kaggle JSON
    reports (e.g. ``/kaggle/working/...``) are NEVER trusted directly; only a
    safe basename is considered as a fallback hint inside ``search_roots``.
    """
    roots = [Path(r).resolve() for r in search_roots]
    candidate_names: List[str] = [
        f"{case_id}_pred_native.nii.gz",
        f"{case_id}_pred_native.nii",
    ]
    if embedded_path:
        raw_name = str(embedded_path).replace("\\", "/").rsplit("/", 1)[-1]
        if raw_name and raw_name not in (".", "..") and raw_name not in candidate_names:
            candidate_names.append(raw_name)

    rel_subdirs = (
        Path("."),
        Path("predictions"),
        Path("post_eval") / "best_checkpoint" / "predictions",
        Path("post_eval") / "final_epoch" / "predictions",
    )
    for root in roots:
        for sub in rel_subdirs:
            for fname in candidate_names:
                cand = (root / sub / fname).resolve()
                # Ensure resolved path remains strictly inside root
                if root not in cand.parents and cand != root:
                    continue
                if cand.is_file():
                    return cand

    searched = ", ".join(str(r) for r in roots)
    raise FileNotFoundError(
        f"Could not resolve local prediction NIfTI for case_id={case_id!r} "
        f"within local search_roots=[{searched}] (embedded_path={embedded_path!r} ignored as remote)."
    )


def demonstrate_batch_size_1_norm_equivalence_v2(
    *,
    seed: int = 20260401,
    channels: int = 8,
    spatial_shape: Tuple[int, int, int] = (16, 16, 16),
    eps: float = 1e-5,
    n_train_steps: int = 3,
) -> Dict[str, Any]:
    """
    Mechanistic verification of why ``BatchNorm3d(eps=1e-5, affine=True)`` and
    ``InstanceNorm3d(eps=1e-5, affine=True, track_running_stats=False)`` produce
    identical ``train()`` forward/backward/AdamW trajectories at ``batch_size=1``
    while diverging at ``eval()`` time.
    """
    g = torch.Generator().manual_seed(int(seed))
    # Channel-specific offsets (both positive and negative) mirror heterogeneous MRI feature stats
    ch_offsets = torch.linspace(-1.5, 1.5, steps=int(channels), dtype=torch.float32).view(1, int(channels), 1, 1, 1)
    x_train_steps = [
        torch.randn((1, channels, *spatial_shape), generator=g, dtype=torch.float32) * 1.5 + ch_offsets
        for _ in range(int(n_train_steps))
    ]
    targets = [
        torch.randn((1, channels, *spatial_shape), generator=g, dtype=torch.float32)
        for _ in range(int(n_train_steps))
    ]

    torch.manual_seed(int(seed))
    bn_block = nn.Sequential(
        nn.Conv3d(channels, channels, kernel_size=3, padding=1, bias=True),
        nn.BatchNorm3d(channels, eps=eps, affine=True, track_running_stats=True),
        nn.ReLU(inplace=False),
        nn.Conv3d(channels, channels, kernel_size=3, padding=1, bias=True),
        nn.BatchNorm3d(channels, eps=eps, affine=True, track_running_stats=True),
    )
    torch.manual_seed(int(seed))
    in_block = nn.Sequential(
        nn.Conv3d(channels, channels, kernel_size=3, padding=1, bias=True),
        nn.InstanceNorm3d(channels, eps=eps, affine=True, track_running_stats=False),
        nn.ReLU(inplace=False),
        nn.Conv3d(channels, channels, kernel_size=3, padding=1, bias=True),
        nn.InstanceNorm3d(channels, eps=eps, affine=True, track_running_stats=False),
    )

    opt_bn = torch.optim.AdamW(bn_block.parameters(), lr=1e-4, weight_decay=1e-4)
    opt_in = torch.optim.AdamW(in_block.parameters(), lr=1e-4, weight_decay=1e-4)

    max_train_out_diff = 0.0
    max_train_grad_diff = 0.0
    bn_block.train()
    in_block.train()
    for x_step, tgt in zip(x_train_steps, targets):
        opt_bn.zero_grad(set_to_none=True)
        opt_in.zero_grad(set_to_none=True)
        out_bn = bn_block(x_step)
        out_in = in_block(x_step)
        max_train_out_diff = max(max_train_out_diff, float((out_bn - out_in).abs().max().item()))
        loss_bn = torch.nn.functional.mse_loss(out_bn, tgt)
        loss_in = torch.nn.functional.mse_loss(out_in, tgt)
        loss_bn.backward()
        loss_in.backward()
        for (_, pb), (_, pi) in zip(bn_block.named_parameters(), in_block.named_parameters()):
            assert pb.grad is not None and pi.grad is not None
            max_train_grad_diff = max(max_train_grad_diff, float((pb.grad - pi.grad).abs().max().item()))
        opt_bn.step()
        opt_in.step()

    max_post_step_param_diff = max(
        float((pb.detach() - pi.detach()).abs().max().item())
        for (_, pb), (_, pi) in zip(bn_block.named_parameters(), in_block.named_parameters())
    )

    # Eval-time divergence on (a) shifted/sparse eval patch and (b) pure-zero input
    bn_block.eval()
    in_block.eval()
    with torch.no_grad():
        x_eval_shifted = torch.randn((1, channels, *spatial_shape), generator=g, dtype=torch.float32) * 0.25 - 0.8
        x_eval_zero = torch.zeros((1, channels, *spatial_shape), dtype=torch.float32)
        eval_shifted_diff = float((bn_block(x_eval_shifted) - in_block(x_eval_shifted)).abs().max().item())
        eval_zero_diff = float((bn_block(x_eval_zero) - in_block(x_eval_zero)).abs().max().item())

    return {
        "batch_size": 1,
        "eps": float(eps),
        "n_train_steps": int(n_train_steps),
        "train_forward_max_abs_diff": max_train_out_diff,
        "train_grad_max_abs_diff": max_train_grad_diff,
        "post_step_weight_max_abs_diff": max_post_step_param_diff,
        "eval_shifted_input_max_abs_diff": eval_shifted_diff,
        "eval_zero_input_max_abs_diff": eval_zero_diff,
        "train_equivalent_within_1e6": bool(
            max_train_out_diff <= 1e-6 and max_train_grad_diff <= 1e-6 and max_post_step_param_diff <= 1e-6
        ),
        "eval_diverges": bool(eval_shifted_diff > 1e-3 and eval_zero_diff > 1e-3),
        "mechanism": (
            "At batch_size=1, for input shape (1, C, D, H, W), BatchNorm3d.train() reduces "
            "each channel over (N, D, H, W) = (1, D, H, W) with biased variance and eps=1e-5, "
            "which is mathematically identical to InstanceNorm3d(affine=True, track_running_stats=False) "
            "reducing over (D, H, W) with identical initial affine (gamma=1, beta=0) and eps=1e-5. "
            "Under identical seed, data order, and optimizer state, every training update matches "
            "exactly. At eval() time, BatchNorm3d switches to its training running_mean/running_var "
            "buffers (accumulated across foreground-biased 128^3 training crops), whereas "
            "InstanceNorm3d continues normalizing each 128^3 sliding window by its own spatial mean "
            "and variance — producing all observed validation differences from identical learned weights."
        ),
    }


def _verify_download_verification_manifest(
    run_dir: Path,
    dv_path: Path,
) -> Dict[str, Any]:
    """Verify every file recorded in a download_verification.json against disk byte size and SHA-256."""
    run_dir = Path(run_dir)
    dv_path = Path(dv_path)
    dv = json.loads(dv_path.read_text(encoding="utf-8"))
    entries = dv.get("files", [])
    mismatches: List[Dict[str, Any]] = []
    for entry in entries:
        rel = str(entry["path"])
        fpath = run_dir / rel
        if not fpath.is_file():
            mismatches.append({"path": rel, "issue": "missing"})
            continue
        actual_bytes = int(fpath.stat().st_size)
        expected_bytes = int(entry["bytes"])
        actual_sha = _sha256_file_v2(fpath)
        expected_sha = str(entry["sha256"])
        if actual_bytes != expected_bytes or actual_sha != expected_sha:
            mismatches.append(
                {
                    "path": rel,
                    "issue": "hash_or_size_mismatch",
                    "expected_bytes": expected_bytes,
                    "actual_bytes": actual_bytes,
                    "expected_sha256": expected_sha,
                    "actual_sha256": actual_sha,
                }
            )
    return {
        "run_dir": str(run_dir),
        "download_verification_path": str(dv_path),
        "n_files_checked": len(entries),
        "n_mismatches": len(mismatches),
        "all_verified": len(mismatches) == 0 and len(entries) > 0,
        "mismatches": mismatches,
    }


def verify_recovered_m3a_m3c_identity_v2(
    *,
    m3a_run_dir: Path,
    m3a_download_verification_path: Path,
    m3c_run_dir: Path,
    m3c_download_verification_path: Path,
    manifest_path: Path = DEFAULT_MANIFEST_PATH,
) -> Dict[str, Any]:
    """
    Read-only verification of recovered Milestone 3A (BatchNorm3d) and
    Milestone 3C (InstanceNorm3d) artifacts, checkpoints, training histories,
    manifest locks, and mechanistic batch_size=1 training-equivalence vs
    evaluation-divergence proof.
    """
    m3a_run_dir = Path(m3a_run_dir)
    m3c_run_dir = Path(m3c_run_dir)
    m3a_dv = _verify_download_verification_manifest(m3a_run_dir, m3a_download_verification_path)
    m3c_dv = _verify_download_verification_manifest(m3c_run_dir, m3c_download_verification_path)

    manifest = load_verified_manifest_v2(manifest_path)
    manifest_sha = str(manifest["manifest_structure_sha256"])
    m3a_meta = json.loads((m3a_run_dir / "run_metadata.json").read_text(encoding="utf-8"))
    m3c_meta = json.loads((m3c_run_dir / "run_metadata.json").read_text(encoding="utf-8"))

    manifest_locks_match = bool(
        m3a_meta.get("manifest_structure_sha256") == manifest_sha
        and m3c_meta.get("manifest_structure_sha256") == manifest_sha
        and m3a_meta.get("outer_test_locked") is True
        and m3c_meta.get("outer_test_locked") is True
    )

    def _compare_state_dicts(sd_a: Mapping[str, torch.Tensor], sd_b: Mapping[str, torch.Tensor]) -> Dict[str, Any]:
        keys_a = set(sd_a.keys())
        keys_b = set(sd_b.keys())
        shared = sorted(keys_a & keys_b)
        only_a = sorted(keys_a - keys_b)
        only_b = sorted(keys_b - keys_a)
        max_abs_diff = 0.0
        n_bit_identical = 0
        for k in shared:
            ta = sd_a[k].detach().cpu()
            tb = sd_b[k].detach().cpu()
            if ta.shape != tb.shape:
                max_abs_diff = float("inf")
                continue
            d = float((ta.float() - tb.float()).abs().max().item())
            max_abs_diff = max(max_abs_diff, d)
            if torch.equal(ta, tb):
                n_bit_identical += 1
        return {
            "n_shared_tensors": len(shared),
            "n_bit_identical_shared": n_bit_identical,
            "all_shared_bit_identical": bool(len(shared) > 0 and n_bit_identical == len(shared) and max_abs_diff == 0.0),
            "max_abs_diff": max_abs_diff,
            "only_in_first": only_a,
            "only_in_second": only_b,
            "n_only_in_first": len(only_a),
            "n_only_in_second": len(only_b),
        }

    m3a_best = torch.load(m3a_run_dir / "checkpoints" / "best.pt", map_location="cpu", weights_only=False)
    m3a_last = torch.load(m3a_run_dir / "checkpoints" / "last.pt", map_location="cpu", weights_only=False)
    m3c_best = torch.load(m3c_run_dir / "checkpoints" / "best.pt", map_location="cpu", weights_only=False)
    m3c_last = torch.load(m3c_run_dir / "checkpoints" / "last.pt", map_location="cpu", weights_only=False)

    m3a_best_vs_last = _compare_state_dicts(m3a_best["model_state_dict"], m3a_last["model_state_dict"])
    m3c_best_vs_last = _compare_state_dicts(m3c_best["model_state_dict"], m3c_last["model_state_dict"])
    m3a_vs_m3c_best = _compare_state_dicts(m3a_best["model_state_dict"], m3c_best["model_state_dict"])
    m3a_vs_m3c_last = _compare_state_dicts(m3a_last["model_state_dict"], m3c_last["model_state_dict"])

    # Training-history equivalence vs eval divergence
    m3a_hist = json.loads((m3a_run_dir / "epoch_history.json").read_text(encoding="utf-8")).get("history", [])
    m3c_hist = json.loads((m3c_run_dir / "epoch_history.json").read_text(encoding="utf-8")).get("history", [])
    n_ep = min(len(m3a_hist), len(m3c_hist))
    train_loss_max_diff = max(
        abs(float(m3a_hist[i]["train_loss"]) - float(m3c_hist[i]["train_loss"])) for i in range(n_ep)
    ) if n_ep else float("inf")
    train_dice_max_diff = max(
        abs(float(m3a_hist[i]["train_dice_loss"]) - float(m3c_hist[i]["train_dice_loss"])) for i in range(n_ep)
    ) if n_ep else float("inf")
    train_ce_max_diff = max(
        abs(float(m3a_hist[i]["train_ce_loss"]) - float(m3c_hist[i]["train_ce_loss"])) for i in range(n_ep)
    ) if n_ep else float("inf")
    sampling_matches = [
        str(m3a_hist[i]["sampling_plan_sha256"]) == str(m3c_hist[i]["sampling_plan_sha256"])
        for i in range(n_ep)
    ]
    val_score_diffs = [
        round(float(m3c_hist[i]["val_selection_score"]) - float(m3a_hist[i]["val_selection_score"]), 6)
        for i in range(n_ep)
    ]

    mechanistic_proof = demonstrate_batch_size_1_norm_equivalence_v2()

    all_passed = bool(
        m3a_dv["all_verified"]
        and m3c_dv["all_verified"]
        and manifest_locks_match
        and m3a_best_vs_last["all_shared_bit_identical"]
        and m3c_best_vs_last["all_shared_bit_identical"]
        and m3a_vs_m3c_best["all_shared_bit_identical"]
        and m3a_vs_m3c_last["all_shared_bit_identical"]
        and m3a_vs_m3c_best["n_only_in_first"] == 78
        and m3a_vs_m3c_best["n_only_in_second"] == 0
        and n_ep == 10
        and train_loss_max_diff == 0.0
        and all(sampling_matches)
        and mechanistic_proof["train_equivalent_within_1e6"]
        and mechanistic_proof["eval_diverges"]
    )

    return {
        "ablation_version": NORM_ABLATION_V2_VERSION,
        "all_identity_checks_passed": all_passed,
        "manifest_locks_match": manifest_locks_match,
        "manifest_structure_sha256": manifest_sha,
        "m3a_download_verification": m3a_dv,
        "m3c_download_verification": m3c_dv,
        "m3a_code_commit": m3a_meta.get("code_provenance", {}).get("git_commit"),
        "m3c_code_commit": m3c_meta.get("code_provenance", {}).get("git_commit"),
        "checkpoint_epochs": {
            "m3a_best_epoch": int(m3a_best.get("epoch", -1)),
            "m3a_final_epoch": int(m3a_last.get("epoch", -1)),
            "m3c_best_epoch": int(m3c_best.get("epoch", -1)),
            "m3c_final_epoch": int(m3c_last.get("epoch", -1)),
            "m3a_step": int(m3a_best.get("step", -1)),
            "m3c_step": int(m3c_best.get("step", -1)),
        },
        "within_run_best_vs_last": {
            "m3a": {k: v for k, v in m3a_best_vs_last.items() if k not in ("only_in_first", "only_in_second")},
            "m3c": {k: v for k, v in m3c_best_vs_last.items() if k not in ("only_in_first", "only_in_second")},
        },
        "cross_run_m3a_vs_m3c_best": {
            "n_shared_tensors": m3a_vs_m3c_best["n_shared_tensors"],
            "n_bit_identical_shared": m3a_vs_m3c_best["n_bit_identical_shared"],
            "all_shared_bit_identical": m3a_vs_m3c_best["all_shared_bit_identical"],
            "max_abs_diff": m3a_vs_m3c_best["max_abs_diff"],
            "n_batchnorm_only_buffers": m3a_vs_m3c_best["n_only_in_first"],
            "n_instancenorm_only_keys": m3a_vs_m3c_best["n_only_in_second"],
        },
        "cross_run_m3a_vs_m3c_last": {
            "n_shared_tensors": m3a_vs_m3c_last["n_shared_tensors"],
            "n_bit_identical_shared": m3a_vs_m3c_last["n_bit_identical_shared"],
            "all_shared_bit_identical": m3a_vs_m3c_last["all_shared_bit_identical"],
            "max_abs_diff": m3a_vs_m3c_last["max_abs_diff"],
            "n_batchnorm_only_buffers": m3a_vs_m3c_last["n_only_in_first"],
            "n_instancenorm_only_keys": m3a_vs_m3c_last["n_only_in_second"],
        },
        "training_history_equivalence": {
            "n_epochs_compared": n_ep,
            "train_loss_max_abs_diff": train_loss_max_diff,
            "train_dice_loss_max_abs_diff": train_dice_max_diff,
            "train_ce_loss_max_abs_diff": train_ce_max_diff,
            "all_sampling_plan_sha256_matched": bool(n_ep > 0 and all(sampling_matches)),
            "val_selection_score_deltas_in_minus_bn": val_score_diffs,
            "all_epochs_val_diverged": bool(n_ep > 0 and all(abs(d) > 0.0 for d in val_score_diffs)),
        },
        "mechanistic_batch_size_1_proof": mechanistic_proof,
    }


def load_saved_norm_comparison_v2(
    *,
    m3a_run_dir: Path,
    m3b_review_dir: Path,
    m3c_run_dir: Path,
) -> Dict[str, Any]:
    """
    Assemble the complete Milestone 3C review comparison strictly from saved
    Kaggle M3A reports, saved M3B local-reproduction/diagnostic reports, and
    saved Kaggle M3C reports — WITHOUT rerunning 41-scan GPU inference.

    Preserves exact provenance boundaries:
      - Primary M3A vs M3C validation metrics come directly from the Kaggle
        ``best_val_summary.json`` / ``final_val_summary.json`` outputs.
      - M3A voxel-level overlays, all-four-zero MRI counts, and pure-zero probe
        come from the close M3B local reproduction (because Kaggle M3A did not
        save prediction NIfTI volumes), with quantified M3B-vs-M3A Kaggle diffs
        preserved explicitly.
      - M3C prediction NIfTI volumes, all-four-zero MRI counts, and pure-zero
        probe came directly from Kaggle M3C outputs.
    """
    m3a_run_dir = Path(m3a_run_dir)
    m3b_review_dir = Path(m3b_review_dir)
    m3c_run_dir = Path(m3c_run_dir)

    m3a_best = json.loads((m3a_run_dir / "best_val_summary.json").read_text(encoding="utf-8"))
    m3a_hist = json.loads((m3a_run_dir / "epoch_history.json").read_text(encoding="utf-8")).get("history", [])
    m3a_meta = json.loads((m3a_run_dir / "run_metadata.json").read_text(encoding="utf-8"))

    m3b_repro = json.loads((m3b_review_dir / "reproduced_val_review.json").read_text(encoding="utf-8"))
    m3b_comp = json.loads((m3b_review_dir / "reproduction_comparison.json").read_text(encoding="utf-8"))
    m3b_z4 = json.loads((m3b_review_dir / "zero_background_audit.json").read_text(encoding="utf-8"))
    m3b_probe = json.loads((m3b_review_dir / "batchnorm_and_zero_probe.json").read_text(encoding="utf-8"))

    m3c_best = json.loads((m3c_run_dir / "best_val_summary.json").read_text(encoding="utf-8"))
    m3c_final = json.loads((m3c_run_dir / "final_val_summary.json").read_text(encoding="utf-8"))
    m3c_hist = json.loads((m3c_run_dir / "epoch_history.json").read_text(encoding="utf-8")).get("history", [])
    m3c_meta = json.loads((m3c_run_dir / "run_metadata.json").read_text(encoding="utf-8"))
    m3c_diag = json.loads((m3c_run_dir / "m3c_instancenorm_diagnostics.json").read_text(encoding="utf-8"))

    # Build canonical predeclared comparison using Kaggle M3A best_val_summary (which equals final epoch 9)
    # paired with M3B local zero4/probe, against Kaggle M3C diagnostics
    m3a_best_ep = int(m3a_best.get("best_epoch", m3a_meta.get("best_epoch", 9)))
    m3a_final_ep = int(m3a_meta.get("epochs_completed", 10)) - 1
    m3a_block_best = _extract_predeclared_checkpoint_metrics(
        m3a_best, m3b_z4, m3b_probe, checkpoint_role="best_checkpoint", epoch_index=m3a_best_ep
    )
    m3a_block_final = _extract_predeclared_checkpoint_metrics(
        m3a_best, m3b_z4, m3b_probe, checkpoint_role="final_epoch", epoch_index=m3a_final_ep
    )
    m3a_diag_like = {
        "run_id": m3a_meta.get("run_id", "m3a_fold0_pilot"),
        "best_epoch": m3a_best_ep,
        "final_epoch": m3a_final_ep,
        "best_checkpoint": m3a_block_best,
        "final_epoch_checkpoint": m3a_block_final,
    }
    predeclared_comp = build_predeclared_norm_comparison_v2(m3a_diag_like, m3c_diag)

    # Check Kaggle M3C best_val_summary vs final_val_summary numerical difference
    m3c_best_vs_final_score_diff = abs(
        float(m3c_best["selection_score"]) - float(m3c_final["selection_score"])
    )

    # Patient-level changes (Kaggle M3A vs Kaggle M3C, plus M3B local for audit)
    m3a_pt_map = {r["patient_id"]: r for r in m3a_best["patient_rows"]}
    m3b_pt_map = {r["patient_id"]: r for r in m3b_repro["patient_rows"]}
    m3c_pt_map = {r["patient_id"]: r for r in m3c_best["patient_rows"]}

    # Per-patient present-reference Macro-4 Dice computed from case_diagnostics
    m3b_pres_by_pt: Dict[str, List[float]] = {}
    for c in m3b_repro["case_diagnostics"]:
        v = c.get("primary_macro_4_dice_present_ref")
        if v is not None:
            m3b_pres_by_pt.setdefault(str(c["patient_id"]), []).append(float(v))
    m3c_pres_by_pt: Dict[str, List[float]] = {}
    for c in m3c_diag["best_case_diagnostics"]:
        v = c.get("primary_macro_4_dice_present_ref")
        if v is not None:
            m3c_pres_by_pt.setdefault(str(c["patient_id"]), []).append(float(v))

    patient_rows: List[Dict[str, Any]] = []
    for pid in sorted(m3a_pt_map.keys()):
        pa = m3a_pt_map[pid]
        pb = m3b_pt_map[pid]
        pc = m3c_pt_map[pid]
        bn_all = float(pa["primary_macro_4_dice_all"])
        in_all = float(pc["primary_macro_4_dice_all"])
        bn_pres = (
            float(pa["primary_macro_4_dice_present_ref"])
            if "primary_macro_4_dice_present_ref" in pa
            else float(np.mean(m3b_pres_by_pt[pid]))
        )
        in_pres = (
            float(pc["primary_macro_4_dice_present_ref"])
            if "primary_macro_4_dice_present_ref" in pc
            else float(np.mean(m3c_pres_by_pt[pid]))
        )
        n_visits = int(pa["n_visits"] if "n_visits" in pa else pa["n_scans"])
        patient_rows.append(
            {
                "patient_id": pid,
                "n_scans": n_visits,
                "bn_kaggle_macro4_all": bn_all,
                "bn_local_macro4_all": float(pb["primary_macro_4_dice_all"]),
                "in_kaggle_macro4_all": in_all,
                "delta_macro4_all": round(in_all - bn_all, 6),
                "bn_local_macro4_present_ref": round(bn_pres, 6),
                "in_kaggle_macro4_present_ref": round(in_pres, 6),
                "delta_macro4_present_ref": round(in_pres - bn_pres, 6),
                "improved": bool(in_all > bn_all),
            }
        )
    patient_rows.sort(key=lambda r: (-r["delta_macro4_all"], r["patient_id"]))

    # Case-level comparison across all 41 scans
    m3a_case_map = {c["case_id"]: c for c in m3a_best["case_scores"]}
    m3b_case_map = {c["case_id"]: c for c in m3b_repro["case_diagnostics"]}
    m3c_case_map = {c["case_id"]: c for c in m3c_diag["best_case_diagnostics"]}
    m3b_z4_map = {s["case_id"]: s for s in m3b_z4["per_scan"]}
    m3c_z4_map = {s["case_id"]: s for s in m3c_diag["best_all_four_zero_per_scan"]}

    case_rows: List[Dict[str, Any]] = []
    for cid in sorted(m3b_case_map.keys()):
        ca = m3a_case_map[cid]
        cb = m3b_case_map[cid]
        cc = m3c_case_map[cid]
        zb = m3b_z4_map[cid]
        zc = m3c_z4_map[cid]
        bn_kag = float(ca["primary_macro_4_dice_all"])
        bn_loc = float(cb["primary_macro_4_dice_all"])
        in_kag = float(cc["primary_macro_4_dice_all"])
        per_reg_case: Dict[str, Any] = {}
        for rname in PRIMARY_REGIONS_V2 + AUXILIARY_REGIONS_V2:
            rb = cb["regions"][rname]
            rc = cc["regions"][rname]
            per_reg_case[rname] = {
                "ref_voxels": int(rb["ref_voxels"]),
                "bn_local_pred_voxels": int(rb["pred_voxels"]),
                "in_kaggle_pred_voxels": int(rc["pred_voxels"]),
                "bn_local_dice": float(rb["dice"]),
                "in_kaggle_dice": float(rc["dice"]),
                "delta_dice": round(float(rc["dice"]) - float(rb["dice"]), 6),
            }
        case_rows.append(
            {
                "case_id": cid,
                "patient_id": str(cb["patient_id"]),
                "bn_kaggle_macro4_all": bn_kag,
                "bn_local_macro4_all": bn_loc,
                "in_kaggle_macro4_all": in_kag,
                "delta_macro4_all_kaggle": round(in_kag - bn_kag, 6),
                "delta_macro4_all_vs_local": round(in_kag - bn_loc, 6),
                "bn_local_zero4_voxels": int(zb["all_four_zero_pred_voxels"]),
                "in_kaggle_zero4_voxels": int(zc["all_four_zero_pred_voxels"]),
                "delta_zero4_voxels": int(zc["all_four_zero_pred_voxels"]) - int(zb["all_four_zero_pred_voxels"]),
                "regions": per_reg_case,
            }
        )

    # Deterministic selection of worst-regressed case (argmin IN - BN on Kaggle macro4_all, tie-break case_id)
    worst_regressed = min(case_rows, key=lambda r: (r["delta_macro4_all_kaggle"], r["case_id"]))
    best_improved = max(case_rows, key=lambda r: (r["delta_macro4_all_kaggle"], r["case_id"]))

    # Zero4 affected-scan status flips (explaining 35/41 -> 36/41 despite -97.0% volume)
    zero4_status_flips = [
        {
            "case_id": r["case_id"],
            "bn_local_zero4_voxels": r["bn_local_zero4_voxels"],
            "in_kaggle_zero4_voxels": r["in_kaggle_zero4_voxels"],
            "direction": "unaffected_to_affected" if r["bn_local_zero4_voxels"] == 0 else "affected_to_unaffected",
        }
        for r in case_rows
        if (r["bn_local_zero4_voxels"] == 0) != (r["in_kaggle_zero4_voxels"] == 0)
    ]

    # Empty-reference FP scan-level breakdown for ET and RC
    empty_ref_fp_breakdown: Dict[str, List[Dict[str, Any]]] = {}
    for reg in ("ET", "RC", "NETC"):
        rows_reg = []
        for r in case_rows:
            if r["regions"][reg]["ref_voxels"] == 0:
                bv = r["regions"][reg]["bn_local_pred_voxels"]
                iv = r["regions"][reg]["in_kaggle_pred_voxels"]
                rows_reg.append(
                    {
                        "case_id": r["case_id"],
                        "patient_id": r["patient_id"],
                        "bn_local_fp_voxels": bv,
                        "in_kaggle_fp_voxels": iv,
                        "delta_fp_voxels": iv - bv,
                    }
                )
        rows_reg.sort(key=lambda x: (-x["delta_fp_voxels"], x["case_id"]))
        empty_ref_fp_breakdown[reg] = rows_reg

    # Quantified M3A local-reproduction vs Kaggle limitation block
    repro_fp_diffs = {
        rname: {
            "m3a_kaggle_saved": int(m3b_comp["per_region_diffs"][rname]["empty_reference_strata_diffs"]["total_fp_voxels_on_empty_ref"]["saved"]),
            "m3b_local_reproduced": int(m3b_comp["per_region_diffs"][rname]["empty_reference_strata_diffs"]["total_fp_voxels_on_empty_ref"]["reproduced"]),
            "signed_diff_local_minus_kaggle": int(m3b_comp["per_region_diffs"][rname]["empty_reference_strata_diffs"]["total_fp_voxels_on_empty_ref"]["diff"]),
        }
        for rname in PRIMARY_REGIONS_V2 + AUXILIARY_REGIONS_V2
    }
    m3a_repro_limitation = {
        "statement": (
            "Original Milestone 3A Kaggle runs did not save native prediction NIfTI volumes; "
            "therefore, all M3A matched MRI overlays, voxelwise all-four-zero counts, and "
            "per-scan voxel breakdowns use the verified Milestone 3B local reproduction "
            "(outputs/m3b_fold0_review/predictions/). By contrast, all Milestone 3C prediction "
            "NIfTI volumes and voxel counts came directly from the Kaggle run "
            "(outputs/m3c_kaggle_recovered/m3c_fold0_instancenorm_ablation/post_eval/best_checkpoint/predictions/). "
            "Primary summary metrics compare Kaggle M3A vs. Kaggle M3C directly; small "
            "floating-point/GPU-reduction differences between M3B local and M3A Kaggle are "
            "quantified below and preserved as an explicit limitation."
        ),
        "selection_score_signed_diff_local_minus_kaggle": float(m3b_comp["selection_score_diff"]["signed_diff"]),
        "selection_score_abs_diff": float(m3b_comp["selection_score_diff"]["abs_diff"]),
        "max_case_abs_diff": float(m3b_comp["case_level_summary"]["max_abs_diff"]),
        "mean_case_abs_diff": float(m3b_comp["case_level_summary"]["mean_abs_diff"]),
        "state_count_mismatches": m3b_comp.get("state_count_mismatches", {}),
        "empty_ref_fp_voxel_diffs_local_minus_kaggle": repro_fp_diffs,
    }

    # Pre-selected 6 matched MRI overlay specs
    recommended_overlays = [
        {
            "case_id": "BraTS-GLI-02199-101",
            "role_label": "Severe Original Zero-Bg Overflow #1",
            "focus_source": "reference",
            "focus_label": None,
        },
        {
            "case_id": "BraTS-GLI-02199-102",
            "role_label": "Severe Original Zero-Bg Overflow #2",
            "focus_source": "reference",
            "focus_label": None,
        },
        {
            "case_id": "BraTS-GLI-02609-102",
            "role_label": "Original Median & RC FP (Zero4 Flip 0->281)",
            "focus_source": "reference",
            "focus_label": None,
        },
        {
            "case_id": "BraTS-GLI-02609-104",
            "role_label": "NETC Failure & RC Absent-Ref FP",
            "focus_source": "reference",
            "focus_label": 1,
        },
        {
            "case_id": "BraTS-GLI-02608-102",
            "role_label": "Strong Reference Example",
            "focus_source": "reference",
            "focus_label": None,
        },
        {
            "case_id": worst_regressed["case_id"],
            "role_label": f"Worst Regressed Case (IN-BN {worst_regressed['delta_macro4_all_kaggle']:+.4f})",
            "focus_source": "reference",
            "focus_label": 3,
        },
    ]

    return {
        "ablation_version": NORM_ABLATION_V2_VERSION,
        "outer_test_locked": True,
        "interpretation_disclaimer": predeclared_comp["interpretation_disclaimer"],
        "best_vs_final_note": {
            "m3a_best_epoch": m3a_best_ep,
            "m3a_final_epoch": m3a_final_ep,
            "m3c_best_epoch": int(m3c_diag["best_epoch"]),
            "m3c_final_epoch": int(m3c_diag["final_epoch"]),
            "m3c_best_and_final_weights_identical": bool(m3c_diag["best_and_final_weights_identical"]),
            "m3c_best_vs_final_selection_score_abs_diff": m3c_best_vs_final_score_diff,
            "summary": (
                "Both M3A (BatchNorm3d) and M3C (InstanceNorm3d) attained their best inner-validation "
                "checkpoint at the final epoch (epoch index 9 / 10th epoch, step 1,180), with "
                "max_abs_weight_diff == 0.0 between best.pt and last.pt in each run. Best and final "
                "comparisons are nevertheless reported separately per protocol."
            ),
        },
        "predeclared_comparison": predeclared_comp,
        "m3a_local_reproduction_limitation": m3a_repro_limitation,
        "patient_level_summary": {
            "n_patients": len(patient_rows),
            "n_improved": int(sum(1 for r in patient_rows if r["improved"])),
            "n_worsened": int(sum(1 for r in patient_rows if not r["improved"])),
            "rows": patient_rows,
        },
        "case_level_summary": {
            "n_scans": len(case_rows),
            "n_improved": int(sum(1 for r in case_rows if r["delta_macro4_all_kaggle"] > 0)),
            "n_worsened": int(sum(1 for r in case_rows if r["delta_macro4_all_kaggle"] < 0)),
            "n_unchanged": int(sum(1 for r in case_rows if r["delta_macro4_all_kaggle"] == 0)),
            "worst_regressed_case": worst_regressed,
            "best_improved_case": best_improved,
            "rows": case_rows,
        },
        "zero4_status_flips": zero4_status_flips,
        "empty_ref_fp_breakdown": empty_ref_fp_breakdown,
        "recommended_matched_overlay_cases": recommended_overlays,
        "m3a_epoch_history": m3a_hist,
        "m3c_epoch_history": m3c_hist,
    }


def plot_m3c_patient_and_fp_deltas_v2(
    comparison: Mapping[str, Any],
    output_path: Path,
) -> str:
    """
    Render a clean 3-panel summary figure for the Milestone 3C results review:
      A. Per-patient Macro-4 Dice change (IN - BN) across all 8 Fold 0 patients.
      B. Per-region Patient-Avg Dice (Present Ref) for BN vs IN (highlighting NETC = 0.0).
      C. Operational all-four-zero MRI FG volume & empty-ref FP voxel trade-offs
         (with affected scan counts annotated explicitly).
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    pt_rows = comparison["patient_level_summary"]["rows"]
    best_rows = {
        r["metric"]: r
        for r in comparison["predeclared_comparison"]["best_checkpoint_comparison"]["comparison_rows"]
    }

    fig, axes = plt.subplots(1, 3, figsize=(19.0, 5.8), dpi=170)
    fig.subplots_adjust(left=0.07, right=0.975, top=0.79, bottom=0.16, wspace=0.33)

    # Panel A: Patient-level deltas (IN - BN)
    ax = axes[0]
    pids = [r["patient_id"].replace("BraTS-GLI-", "") for r in pt_rows]
    deltas = [float(r["delta_macro4_all"]) for r in pt_rows]
    colors = ["#059669" if d >= 0 else "#DC2626" for d in deltas]
    ypos = np.arange(len(pids))
    bars = ax.barh(ypos, deltas, color=colors, edgecolor="#1E293B", linewidth=0.7, height=0.62)
    ax.axvline(0.0, color="#0F172A", lw=1.0)
    ax.set_yticks(ypos)
    ax.set_yticklabels(pids, fontsize=8.8)
    ax.invert_yaxis()
    xmin = min(min(deltas) - 0.025, -0.025)
    xmax = max(max(deltas) + 0.028, 0.105)
    ax.set_xlim(xmin, xmax)
    for bar, d in zip(bars, deltas):
        offset = 0.002 if d >= 0 else -0.002
        ha = "left" if d >= 0 else "right"
        ax.text(
            d + offset,
            bar.get_y() + bar.get_height() / 2.0,
            f"{d:+.4f}",
            va="center",
            ha=ha,
            fontsize=8.0,
            fontweight="bold",
            color="#0F172A",
        )
    n_imp = comparison["patient_level_summary"]["n_improved"]
    n_wor = comparison["patient_level_summary"]["n_worsened"]
    ax.set_xlabel("Delta Patient-Avg Macro-4 Dice (IN - BN)")
    ax.set_title(
        f"A. Patient-Level Macro-4 Changes\n({n_imp} Improved, {n_wor} Worsened; Fold 0 Val)",
        fontweight="bold",
        fontsize=9.8,
    )
    ax.grid(axis="x", alpha=0.35, ls="--")

    # Panel B: Per-region Present-Ref Dice (BN vs IN)
    ax = axes[1]
    regions = ["WT", "SNFH", "RC", "TC", "ET", "NETC"]
    bn_vals = [float(best_rows[f"{r} Pt-Avg Dice (Present Ref)"]["batchnorm3d"] or 0.0) for r in regions]
    in_vals = [float(best_rows[f"{r} Pt-Avg Dice (Present Ref)"]["instancenorm3d"] or 0.0) for r in regions]
    x = np.arange(len(regions))
    w = 0.36
    ax.bar(x - w / 2, bn_vals, width=w, color="#2563EB", edgecolor="#1E293B", lw=0.6, label="BatchNorm3d (M3A)")
    ax.bar(x + w / 2, in_vals, width=w, color="#DC2626", edgecolor="#1E293B", lw=0.6, label="InstanceNorm3d (M3C)")
    for xi, bv, iv in zip(x, bn_vals, in_vals):
        ax.text(xi - w / 2 - 0.03, bv + 0.016, f"{bv:.3f}", ha="center", va="bottom", fontsize=6.6, rotation=30)
        ax.text(xi + w / 2 + 0.03, iv + 0.016, f"{iv:.3f}", ha="center", va="bottom", fontsize=6.6, rotation=30)
    ax.set_xticks(x)
    ax.set_xticklabels(regions, fontsize=8.8, fontweight="bold")
    ax.set_ylim(0.0, 0.86)
    ax.set_ylabel("Patient-Avg Dice (Present-Ref Scans)")
    ax.set_title(
        "B. Per-Region Present-Ref Dice\n(NETC Remains 0.000 in Both Variants)",
        fontweight="bold",
        fontsize=9.8,
    )
    ax.grid(axis="y", alpha=0.35, ls="--")
    ax.legend(fontsize=8.0, loc="upper right")

    # Panel C: Log-scale volume trade-off (All-4-Zero, ET FP, RC FP, NETC FP)
    ax = axes[2]
    netc_bn_fp = sum(r["bn_local_fp_voxels"] for r in comparison["empty_ref_fp_breakdown"]["NETC"])
    netc_in_fp = sum(r["in_kaggle_fp_voxels"] for r in comparison["empty_ref_fp_breakdown"]["NETC"])
    z4_bn_scans = int(best_rows["All-Four-Zero MRI: Affected Scans (>0 FG vox)"]["batchnorm3d"])
    z4_in_scans = int(best_rows["All-Four-Zero MRI: Affected Scans (>0 FG vox)"]["instancenorm3d"])
    et_bn_scans = int(best_rows["ET Empty-Ref FP Scans"]["batchnorm3d"])
    et_in_scans = int(best_rows["ET Empty-Ref FP Scans"]["instancenorm3d"])
    rc_bn_scans = int(best_rows["RC Empty-Ref FP Scans"]["batchnorm3d"])
    rc_in_scans = int(best_rows["RC Empty-Ref FP Scans"]["instancenorm3d"])

    cat_labels = [
        f"All-4-Zero FG*\n({z4_bn_scans}->{z4_in_scans}/41 scans)",
        f"RC Empty-Ref FP\n({rc_bn_scans}->{rc_in_scans}/5 scans)",
        f"ET Empty-Ref FP\n({et_bn_scans}->{et_in_scans}/9 scans)",
        f"NETC Empty-Ref FP\n(4->5/24 scans)",
    ]
    bn_vox = [
        int(best_rows["All-Four-Zero MRI: Total FG Voxels (41 scans)"]["batchnorm3d"]),
        int(best_rows["RC Empty-Ref Total FP Voxels"]["batchnorm3d"]),
        int(best_rows["ET Empty-Ref Total FP Voxels"]["batchnorm3d"]),
        int(netc_bn_fp),
    ]
    in_vox = [
        int(best_rows["All-Four-Zero MRI: Total FG Voxels (41 scans)"]["instancenorm3d"]),
        int(best_rows["RC Empty-Ref Total FP Voxels"]["instancenorm3d"]),
        int(best_rows["ET Empty-Ref Total FP Voxels"]["instancenorm3d"]),
        int(netc_in_fp),
    ]
    xc = np.arange(len(cat_labels))
    ax.bar(xc - w / 2, bn_vox, width=w, color="#2563EB", edgecolor="#1E293B", lw=0.6, label="BatchNorm3d (M3A)")
    ax.bar(xc + w / 2, in_vox, width=w, color="#DC2626", edgecolor="#1E293B", lw=0.6, label="InstanceNorm3d (M3C)")
    ax.set_yscale("log")
    ax.set_ylim(500, 4_500_000)
    for xi, bv, iv in zip(xc, bn_vox, in_vox):
        ax.text(xi - w / 2, bv * 1.15, f"{bv:,}", ha="center", va="bottom", fontsize=6.6, rotation=20)
        ax.text(xi + w / 2, iv * 1.15, f"{iv:,}", ha="center", va="bottom", fontsize=6.6, rotation=20)
    ax.set_xticks(xc)
    ax.set_xticklabels(cat_labels, fontsize=7.6)
    ax.set_ylabel("Total Voxels Across 41 Val Scans (Log Scale)")
    ax.set_title(
        "C. Diagnostic & Empty-Ref FP Trade-Off\n(*Operational Zero4 Mask; Not Clinical Brain Mask)",
        fontweight="bold",
        fontsize=9.6,
    )
    ax.grid(axis="y", which="both", alpha=0.30, ls="--")
    ax.legend(fontsize=7.8, loc="upper right")

    fig.suptitle(
        "Milestone 3C Results Review — Identical Weights (118/118), Eval-Time Norm Differences Only (Fold 0 Val; Single-Seed Exploratory)",
        fontsize=11.4,
        fontweight="bold",
        y=0.96,
    )
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=170)
    plt.close(fig)
    return str(output_path)


# ══════════════════════════════════════════════════════════════════════════════
# 6. MILESTONE 3D — 50-EPOCH TRAINING-BUDGET & COSINE-HORIZON HELPERS
# ══════════════════════════════════════════════════════════════════════════════

def build_fold0_instancenorm_50ep_config_v2(
    *,
    run_training: bool = False,
    max_epochs: int = M3D_DEFAULT_MAX_EPOCHS,
    early_stopping_enabled: bool = True,
    early_stopping_patience: Optional[int] = M3D_DEFAULT_EARLY_STOPPING_PATIENCE,
    early_stopping_min_delta: float = M3D_DEFAULT_EARLY_STOPPING_MIN_DELTA,
    num_workers: int = 2,
    pin_memory: bool = True,
    cache_mode: str = "disk",
    val_n_bootstrap: int = 500,
    run_id: str = M3D_DEFAULT_RUN_ID,
    model_preset: str = "baseline_full_instancenorm",
) -> Fold0PilotConfigV2:
    """
    Construct the Milestone 3D max-50-epoch (max 5,900-update) InstanceNorm3d
    ``Fold0PilotConfigV2`` from fresh weights in a separate run directory.

    Preserves the entire M3C architecture, seed, manifest, preprocessing,
    sampling, augmentation, optimizer (AdamW), initial LR (1e-4), eta_min
    (1e-6), loss, and sliding-window inference settings unchanged while
    extending the training budget and cosine-decay horizon (``T_max=50``) and
    enabling pragmatic development early stopping on patient-averaged
    validation macro-4 Dice (``patience=10`` checks, ``min_delta=0.002`` —
    pragmatic development settings, NOT validated optimal values).
    Defaults strictly to ``run_training=False``.
    """
    if model_preset not in ATTENTION_UNET_PRESETS_V2:
        raise ValueError(f"Unknown model_preset={model_preset!r}.")
    if ATTENTION_UNET_PRESETS_V2[model_preset].normalization != "instance":
        raise ValueError(
            f"build_fold0_instancenorm_50ep_config_v2 requires an InstanceNorm3d preset, got {model_preset!r}."
        )
    if int(max_epochs) < 1:
        raise ValueError(f"max_epochs must be >= 1, got {max_epochs}.")
    return Fold0PilotConfigV2(
        run_id=run_id,
        pilot_label=M3D_DEFAULT_LABEL,
        is_development_pilot=True,
        fold=0,
        outer_test_locked=True,
        run_training=bool(run_training),
        model_preset=model_preset,
        patch_size=(128, 128, 128),
        batch_size=1,
        grad_accum_steps=1,
        max_epochs=int(max_epochs),
        samples_per_epoch=None,
        val_every_n_epochs=1,
        optimizer_name="AdamW",
        lr=1e-4,
        weight_decay=1e-4,
        grad_clip_norm=1.0,
        scheduler_name="CosineAnnealingLR",
        eta_min=1e-6,
        use_amp=True,
        seed=20260401,
        num_workers=int(num_workers),
        pin_memory=bool(pin_memory),
        cache_mode=str(cache_mode),
        early_stopping_enabled=bool(early_stopping_enabled),
        early_stopping_patience=early_stopping_patience if early_stopping_enabled else None,
        early_stopping_min_delta=float(early_stopping_min_delta) if early_stopping_enabled else 0.0,
        sw_roi_size=(128, 128, 128),
        sw_overlap=0.5,
        sw_blend_mode="gaussian",
        sw_batch_size=1,
        val_n_bootstrap=int(val_n_bootstrap),
    )


def _cosine_lr_at_epoch_v2(lr0: float, eta_min: float, epoch_idx: int, t_max: int) -> float:
    """Exact PyTorch CosineAnnealingLR learning rate before stepping epoch ``epoch_idx`` (0-indexed)."""
    return float(eta_min + 0.5 * (lr0 - eta_min) * (1.0 + math.cos(math.pi * float(epoch_idx) / float(t_max))))


def verify_50ep_budget_parity_v2(
    *,
    m3c_run_metadata_path: Optional[Path] = None,
    m3c_epoch_history_path: Optional[Path] = None,
    manifest_path: Path = DEFAULT_MANIFEST_PATH,
    max_epochs: int = M3D_DEFAULT_MAX_EPOCHS,
    seed: int = 20260401,
    model_preset: str = "baseline_full_instancenorm",
) -> Dict[str, Any]:
    """
    Verify exact pre-training parity between Milestone 3C (10 epochs, T_max=10)
    and Milestone 3D (50 epochs / 5,900 updates, T_max=50), explicitly
    documenting the coupled training-budget + cosine-decay horizon change:
      1. Fresh ``baseline_full_instancenorm`` weights match M3C initialization
         identically (23,628,677 params, 0 BatchNorm3d, 30 InstanceNorm3d).
      2. All non-budget/non-schedule config fields match M3C identically.
      3. Explicitly tabulates the coupled learning-rate trajectory difference
         across epochs 1..10 (``T_max=10`` vs ``T_max=50``) so this experiment
         is accurately framed as a longer training-budget + longer cosine-decay
         horizon comparison, NOT a pure duration-only comparison.
      4. Verifies 10/10 sampling-plan SHA-256 parity with M3C for epochs 0..9
         and records all 50 deterministic epoch sampling-plan SHA-256 hashes.
    """
    cfg_m3d = build_fold0_instancenorm_50ep_config_v2(
        run_training=False, max_epochs=int(max_epochs), model_preset=model_preset
    ).to_dict()
    if m3c_run_metadata_path is not None and Path(m3c_run_metadata_path).is_file():
        m3c_meta = json.loads(Path(m3c_run_metadata_path).read_text(encoding="utf-8"))
        ref_cfg = dict(m3c_meta["config"])
    else:
        ref_cfg = build_fold0_instancenorm_config_v2(
            run_training=False, max_epochs=10, model_preset=model_preset
        ).to_dict()

    # Check fresh model initialization & normalization inventory
    model = build_attention_unet_v2(ATTENTION_UNET_PRESETS_V2[model_preset], seed=seed)
    param_stats = count_model_parameters_v2(model)
    norm_inv = inspect_model_normalization_v2(model)
    del model

    intended_diff_keys = {"run_id", "pilot_label", "run_training", "max_epochs", "scheduler", "early_stopping"}
    recorded_intended: Dict[str, Any] = {}
    unexpected_diffs: Dict[str, Any] = {}
    for k in sorted(set(ref_cfg.keys()) | set(cfg_m3d.keys())):
        rv = ref_cfg.get(k)
        mv = cfg_m3d.get(k)
        if k == "model_architecture" and isinstance(rv, Mapping) and isinstance(mv, Mapping):
            if canonicalize_model_architecture_v2(rv) != canonicalize_model_architecture_v2(mv):
                unexpected_diffs[k] = {"m3c": rv, "m3d": mv}
        elif k == "early_stopping":
            c_rv = canonicalize_early_stopping_config_v2(rv)
            c_mv = canonicalize_early_stopping_config_v2(mv)
            if c_rv != c_mv:
                recorded_intended[k] = {"m3c": c_rv, "m3d": c_mv}
        elif rv != mv:
            if k in intended_diff_keys:
                recorded_intended[k] = {"m3c": rv, "m3d": mv}
            else:
                unexpected_diffs[k] = {"m3c": rv, "m3d": mv}

    # Explicit LR trajectory comparison for epochs 1..10 (T_max=10 vs T_max=50)
    lr0 = float(cfg_m3d["optimizer"]["lr"])
    eta_min = float(cfg_m3d["scheduler"]["eta_min"])
    m3c_tmax = int(ref_cfg["scheduler"]["T_max"])
    m3d_tmax = int(cfg_m3d["scheduler"]["T_max"])
    lr_trajectory_ep1_10 = [
        {
            "epoch_1idx": ep + 1,
            "m3c_lr_tmax10": round(_cosine_lr_at_epoch_v2(lr0, eta_min, ep, m3c_tmax), 9),
            "m3d_lr_tmax50": round(_cosine_lr_at_epoch_v2(lr0, eta_min, ep, m3d_tmax), 9),
            "ratio_m3d_over_m3c": round(
                _cosine_lr_at_epoch_v2(lr0, eta_min, ep, m3d_tmax)
                / max(_cosine_lr_at_epoch_v2(lr0, eta_min, ep, m3c_tmax), 1e-12),
                4,
            ),
        }
        for ep in range(min(m3c_tmax, m3d_tmax))
    ]

    # Sampling-plan parity for epochs 0..9 against M3C + full 50-epoch deterministic hashes
    sampling_check: Dict[str, Any] = {"checked": False, "epochs_planned": 0, "first_10_matched_m3c": None}
    n_train_scans = 118
    if manifest_path is not None and Path(manifest_path).is_file():
        manifest = load_verified_manifest_v2(manifest_path)
        fold0_cases = manifest["folds"][0]["train_cases"]
        n_train_scans = len(fold0_cases)
        case_dicts = [
            {"case_id": cid, "patient_id": cid.rsplit("-", 1)[0], "fold": 0, "partition": "train"}
            for cid in fold0_cases
        ]
        sampler = PatientBalancedScanSamplerV2(
            case_dicts,
            config=PatientBalancedSamplerConfigV2(samples_per_epoch=None, base_seed=seed),
        )
        plan_shas = [hash_sampling_plan_v2(sampler.plan_epoch(ep)) for ep in range(int(max_epochs))]
        sampling_check["checked"] = True
        sampling_check["epochs_planned"] = len(plan_shas)
        sampling_check["epoch_sampling_plan_sha256s"] = plan_shas
        if m3c_epoch_history_path is not None and Path(m3c_epoch_history_path).is_file():
            m3c_hist = json.loads(Path(m3c_epoch_history_path).read_text(encoding="utf-8")).get("history", [])
            m3c_shas = [str(h["sampling_plan_sha256"]) for h in m3c_hist[:m3c_tmax]]
            matches = [a == b for a, b in zip(plan_shas[: len(m3c_shas)], m3c_shas)]
            sampling_check["m3c_history_compared"] = True
            sampling_check["n_first_epochs_matched_m3c"] = int(sum(matches))
            sampling_check["first_10_matched_m3c"] = bool(len(m3c_shas) == m3c_tmax and all(matches))

    all_passed = bool(
        param_stats["total"] == 23_628_677
        and norm_inv["n_batchnorm3d"] == 0
        and len(unexpected_diffs) == 0
        and m3d_tmax == int(max_epochs)
        and sampling_check.get("first_10_matched_m3c") in (None, True)
    )

    return {
        "ablation_version": NORM_ABLATION_V2_VERSION,
        "all_parity_checks_passed": all_passed,
        "experiment_framing": (
            "Longer training-budget experiment with a longer cosine-decay horizon "
            f"(max_epochs: {m3c_tmax} -> {m3d_tmax}; updates: {m3c_tmax * n_train_scans:,} -> "
            f"{m3d_tmax * n_train_scans:,}; CosineAnnealingLR T_max: {m3c_tmax} -> {m3d_tmax}). "
            "Because changing T_max from 10 to 50 also changes the learning-rate trajectory "
            "(slower decay across epochs 1-10), this is NOT a pure duration-only comparison."
        ),
        "seed": int(seed),
        "model_preset": model_preset,
        "planned_max_epochs": int(max_epochs),
        "planned_total_updates": int(max_epochs) * n_train_scans,
        "model_parameters": param_stats,
        "normalization_inventory": {k: v for k, v in norm_inv.items() if k != "layers"},
        "config_parity": {
            "intended_differences": recorded_intended,
            "unexpected_differences": unexpected_diffs,
        },
        "cosine_lr_trajectory_comparison_ep1_10": lr_trajectory_ep1_10,
        "sampling_plan_parity": sampling_check,
    }


def estimate_training_budget_runtime_v2(
    *,
    max_epochs: int = M3D_DEFAULT_MAX_EPOCHS,
    steps_per_epoch: int = 118,
    n_val_scans: int = 41,
    val_every_n_epochs: int = 1,
    m3c_epoch_history: Optional[Sequence[Mapping[str, Any]]] = None,
    m3c_diagnostics: Optional[Mapping[str, Any]] = None,
    preflight_benchmark: Optional[Mapping[str, Any]] = None,
    kaggle_interactive_limit_hours: float = 9.0,
    kaggle_commit_limit_hours: float = 12.0,
) -> Dict[str, Any]:
    """
    Estimate total wall-clock runtime and storage for a longer training-budget
    run (e.g., 50 epochs / 5,900 updates) using BOTH:
      1. Actual Milestone 3C warm-epoch Kaggle Tesla T4 timings (from live
         ``m3c_epoch_history`` if supplied, else verified
         ``M3C_EMPIRICAL_KAGGLE_T4_TIMINGS_V2``), including cold epoch-1 cache
         build, per-epoch inner validation, and post-training diagnostics
         (both 1x when best==final and 2x when best!=final).
      2. Live GPU preflight measurements (when ``preflight_benchmark`` is
         provided), explicitly flagging cold-probe warmup bias vs. warm epochs.
    """
    n_val_epochs = sum(
        1 for ep in range(int(max_epochs))
        if ((ep + 1) % int(val_every_n_epochs) == 0) or ((ep + 1) == int(max_epochs))
    )

    if m3c_epoch_history and len(m3c_epoch_history) >= 2:
        cold_tr = float(m3c_epoch_history[0]["train_seconds"])
        cold_val = float(m3c_epoch_history[0]["val_seconds"])
        warm_tr_list = [float(h["train_seconds"]) for h in m3c_epoch_history[1:]]
        warm_val_list = [float(h["val_seconds"]) for h in m3c_epoch_history[1:]]
        warm_tr_mean = statistics.mean(warm_tr_list)
        warm_tr_med = statistics.median(warm_tr_list)
        warm_val_mean = statistics.mean(warm_val_list)
        warm_val_med = statistics.median(warm_val_list)
        timing_source = f"live m3c_epoch_history ({len(warm_tr_list)} warm epochs)"
    else:
        t_ref = M3C_EMPIRICAL_KAGGLE_T4_TIMINGS_V2
        cold_tr = float(t_ref["cold_epoch1_train_seconds"])
        cold_val = float(t_ref["cold_epoch1_val_seconds"])
        warm_tr_mean = float(t_ref["warm_train_mean_seconds"])
        warm_tr_med = float(t_ref["warm_train_median_seconds"])
        warm_val_mean = float(t_ref["warm_val_mean_seconds"])
        warm_val_med = float(t_ref["warm_val_median_seconds"])
        timing_source = str(t_ref["source"])

    if m3c_diagnostics and m3c_diagnostics.get("best_case_diagnostics"):
        post_eval_1x_s = float(sum(float(c.get("case_seconds", 0.0)) for c in m3c_diagnostics["best_case_diagnostics"]))
    else:
        post_eval_1x_s = float(M3C_EMPIRICAL_KAGGLE_T4_TIMINGS_V2["post_eval_41scan_seconds_per_checkpoint"])
    # Add ~45s overhead for zero4 audit, pure-zero probe, JSON/plot rendering
    post_eval_1x_total_s = post_eval_1x_s + 45.0
    post_eval_2x_total_s = 2.0 * post_eval_1x_s + 75.0
    setup_preflight_overhead_s = 240.0  # ~4 min for git/deps/200-scan checksum check + preflight

    warm_train_epochs = max(0, int(max_epochs) - 1)
    warm_val_epochs = max(0, n_val_epochs - 1)

    train_val_mean_s = cold_tr + cold_val + warm_train_epochs * warm_tr_mean + warm_val_epochs * warm_val_mean
    train_val_med_s = cold_tr + cold_val + warm_train_epochs * warm_tr_med + warm_val_epochs * warm_val_med

    total_mean_1x_h = (train_val_mean_s + post_eval_1x_total_s + setup_preflight_overhead_s) / 3600.0
    total_mean_2x_h = (train_val_mean_s + post_eval_2x_total_s + setup_preflight_overhead_s) / 3600.0
    total_med_2x_h = (train_val_med_s + post_eval_2x_total_s + setup_preflight_overhead_s) / 3600.0

    # Two-session split recommendation (e.g., 25 + 25 epochs via epoch-boundary resume)
    ep_s1 = int(max_epochs) // 2
    ep_s2 = int(max_epochs) - ep_s1
    # Session 2 on a fresh Kaggle container rebuilds /kaggle/temp cache on its first epoch
    s1_h = (cold_tr + cold_val + max(0, ep_s1 - 1) * (warm_tr_mean + warm_val_mean) + setup_preflight_overhead_s) / 3600.0
    s2_h = (cold_tr + cold_val + max(0, ep_s2 - 1) * (warm_tr_mean + warm_val_mean) + post_eval_2x_total_s + setup_preflight_overhead_s) / 3600.0

    empirical_block: Dict[str, Any] = {
        "timing_source": timing_source,
        "reference_gpu": M3C_EMPIRICAL_KAGGLE_T4_TIMINGS_V2["gpu_name"],
        "max_epochs": int(max_epochs),
        "planned_total_updates": int(max_epochs) * int(steps_per_epoch),
        "n_val_epochs": int(n_val_epochs),
        "cold_epoch1_seconds": round(cold_tr + cold_val, 2),
        "warm_epoch_mean_seconds": round(warm_tr_mean + warm_val_mean, 2),
        "warm_epoch_median_seconds": round(warm_tr_med + warm_val_med, 2),
        "warm_train_mean_seconds": round(warm_tr_mean, 2),
        "warm_val_mean_seconds": round(warm_val_mean, 2),
        "train_plus_val_mean_hours": round(train_val_mean_s / 3600.0, 2),
        "train_plus_val_median_hours": round(train_val_med_s / 3600.0, 2),
        "post_eval_1x_minutes_best_eq_final": round(post_eval_1x_total_s / 60.0, 1),
        "post_eval_2x_minutes_best_ne_final": round(post_eval_2x_total_s / 60.0, 1),
        "setup_and_preflight_minutes": round(setup_preflight_overhead_s / 60.0, 1),
        "est_total_hours_mean_best_eq_final": round(total_mean_1x_h, 2),
        "est_total_hours_mean_best_ne_final": round(total_mean_2x_h, 2),
        "est_total_hours_median_best_ne_final": round(total_med_2x_h, 2),
        "fits_kaggle_commit_12h": bool(total_mean_2x_h < float(kaggle_commit_limit_hours)),
        "fits_kaggle_interactive_9h": bool(total_mean_2x_h < float(kaggle_interactive_limit_hours)),
        "recommended_two_session_resume_split": {
            "session_1_epochs": ep_s1,
            "session_1_est_hours": round(s1_h, 2),
            "session_2_epochs": ep_s2,
            "session_2_est_hours_incl_post_eval_2x": round(s2_h, 2),
            "note": (
                "Single Kaggle Save & Run All (12h commit limit) fits the full 50-epoch ceiling "
                "(~7.75h on Tesla T4 incl. 2x post-eval); early stopping (patience=10, min_delta=0.002) "
                "may finish earlier if macro-4 plateaus. If interactive timeouts or slower hardware occur, "
                "set MAX_EPOCHS_THIS_SESSION=25 and resume from checkpoints/last.pt with fixed T_max=50."
            ),
        },
        "early_stopping_wall_time_scenarios": [
            {
                "stopped_at_epochs_completed": ep_k,
                "updates_completed": ep_k * int(steps_per_epoch),
                "est_total_hours_mean_incl_2x_post_eval": round(
                    (
                        cold_tr
                        + cold_val
                        + max(0, ep_k - 1) * (warm_tr_mean + warm_val_mean)
                        + post_eval_2x_total_s
                        + setup_preflight_overhead_s
                    )
                    / 3600.0,
                    2,
                ),
                "est_total_hours_median_incl_2x_post_eval": round(
                    (
                        cold_tr
                        + cold_val
                        + max(0, ep_k - 1) * (warm_tr_med + warm_val_med)
                        + post_eval_2x_total_s
                        + setup_preflight_overhead_s
                    )
                    / 3600.0,
                    2,
                ),
            }
            for ep_k in (20, 25, 30, 35, 40, int(max_epochs))
            if ep_k <= int(max_epochs)
        ],
        "storage_estimate_gb": {
            "local_ssd_preproc_cache_gb": round(159 * float(M3C_EMPIRICAL_KAGGLE_T4_TIMINGS_V2["avg_cache_entry_mb"]) / 1024.0, 2),
            "persistent_checkpoints_2x_gb": round(2 * float(M3C_EMPIRICAL_KAGGLE_T4_TIMINGS_V2["single_checkpoint_mb"]) / 1024.0, 2),
            "persistent_predictions_and_reports_gb": 0.08,
            "est_total_persistent_output_gb": 0.65,
        },
    }

    preflight_block: Optional[Dict[str, Any]] = None
    if preflight_benchmark is not None:
        meas = preflight_benchmark.get("measured", preflight_benchmark)
        cold_ldr = float(meas.get("cold_loader_sec_per_step", 0.0))
        warm_ldr = float(meas.get("warm_loader_sec_per_step", 0.0))
        tr_step = float(meas.get("train_step_sec", 0.0))
        val_scan = float(meas.get("val_sec_per_scan", 0.0))
        cold_cache_s = (118 + 41) * cold_ldr
        pf_train_ep_s = int(steps_per_epoch) * (warm_ldr + tr_step)
        pf_val_ep_s = int(n_val_scans) * val_scan
        pf_post_2x_s = 2.0 * pf_val_ep_s + 75.0
        pf_total_2x_h = (cold_cache_s + int(max_epochs) * pf_train_ep_s + int(n_val_epochs) * pf_val_ep_s + pf_post_2x_s) / 3600.0
        # Also compute a warmup-adjusted live estimate scaling M3C's warm train ratio by live val_sec_per_scan
        m3c_val_per_scan = warm_val_mean / float(n_val_scans)
        gpu_speed_ratio = val_scan / max(m3c_val_per_scan, 1e-6)
        pf_scaled_warm_2x_h = total_mean_2x_h * gpu_speed_ratio
        preflight_block = {
            "measured_train_step_sec_cold_probe": round(tr_step, 3),
            "measured_val_sec_per_scan": round(val_scan, 3),
            "measured_train_peak_allocated_mb": meas.get("train_peak_allocated_mb"),
            "measured_train_peak_reserved_mb": meas.get("train_peak_reserved_mb"),
            "measured_val_peak_reserved_mb": meas.get("val_peak_reserved_mb"),
            "raw_preflight_est_total_hours_incl_2x_post_eval": round(pf_total_2x_h, 2),
            "val_scaled_warm_est_total_hours_incl_2x_post_eval": round(pf_scaled_warm_2x_h, 2),
            "gpu_speed_ratio_vs_m3c_t4": round(gpu_speed_ratio, 3),
            "caveat": (
                "Raw 2-step GPU preflight includes cold CUDA/cuDNN kernel warmup in train_step_sec "
                "(e.g., M3C raw 2-step preflight projected 2.69h for 10 epochs vs 1.59h actual on T4). "
                "Use the M3C warm-epoch empirical estimate (and val_scaled_warm estimate on non-T4 GPUs) "
                "for realistic wall-clock planning, and live preflight for VRAM & hardware verification."
            ),
        }

    return {
        "ablation_version": NORM_ABLATION_V2_VERSION,
        "empirical_m3c_warm_epoch_estimate": empirical_block,
        "live_gpu_preflight_estimate": preflight_block,
    }


def build_m3d_vs_m3c_comparison_v2(
    m3c_diag: Mapping[str, Any],
    m3d_diag: Mapping[str, Any],
) -> Dict[str, Any]:
    """
    Build the predeclared Milestone 3D (50-epoch InstanceNorm3d, T_max=50) vs.
    Milestone 3C (10-epoch InstanceNorm3d, T_max=10) continuous comparison &
    trade-off report.

    Protocol guarantees:
      - Reports best and final (or explicitly labeled interrupted/partial latest)
        checkpoints separately.
      - Replaces ``NETC both_present`` counts with spatial-overlap metrics
        (present-reference Dice, overlap TP voxels, missed-reference scans,
        disjoint both-present scans, and nonzero spatial overlap scans).
      - Treats numeric targets (e.g., Macro-4 0.58, NETC Dice 0.10) strictly as
        exploratory goals, NOT validated clinical standards.
      - Enforces scoped interpretation if NETC remains poor (does NOT claim
        under-training is ruled out).
    """
    def _delta(cand_v: Optional[float], base_v: Optional[float]) -> Optional[float]:
        if cand_v is None or base_v is None:
            return None
        return round(float(cand_v) - float(base_v), 6)

    def _netc_block(diag: Mapping[str, Any], ckpt_blk: Mapping[str, Any], is_best: bool) -> Dict[str, Any]:
        if ckpt_blk.get("netc_spatial_overlap") is not None:
            return dict(ckpt_blk["netc_spatial_overlap"])
        cases = diag.get("best_case_diagnostics") if is_best else (diag.get("final_case_diagnostics") or diag.get("best_case_diagnostics"))
        if cases:
            return compute_netc_spatial_overlap_summary_v2(cases)
        return {}

    def _compare_pair(
        c_blk: Mapping[str, Any],
        d_blk: Mapping[str, Any],
        c_netc: Mapping[str, Any],
        d_netc: Mapping[str, Any],
    ) -> Dict[str, Any]:
        rows: List[Dict[str, Any]] = [
            {
                "metric": "Primary Macro-4 Dice (Patient-Avg, All)",
                "category": "primary_macro",
                "m3c_10ep": round(c_blk["primary_macro_4"]["patient_avg_dice_all"], 4),
                "m3d_50ep": round(d_blk["primary_macro_4"]["patient_avg_dice_all"], 4),
                "delta_m3d_minus_m3c": _delta(
                    d_blk["primary_macro_4"]["patient_avg_dice_all"],
                    c_blk["primary_macro_4"]["patient_avg_dice_all"],
                ),
            },
            {
                "metric": "Primary Macro-4 Dice (Patient-Avg, Present Ref)",
                "category": "primary_macro",
                "m3c_10ep": round(c_blk["primary_macro_4"]["patient_avg_dice_present_ref"], 4),
                "m3d_50ep": round(d_blk["primary_macro_4"]["patient_avg_dice_present_ref"], 4),
                "delta_m3d_minus_m3c": _delta(
                    d_blk["primary_macro_4"]["patient_avg_dice_present_ref"],
                    c_blk["primary_macro_4"]["patient_avg_dice_present_ref"],
                ),
            },
            {
                "metric": "Primary Macro-4 HD95 Defined (Patient-Avg, mm)",
                "category": "primary_macro",
                "m3c_10ep": None if c_blk["primary_macro_4"]["patient_avg_hd95_defined_mm"] is None else round(c_blk["primary_macro_4"]["patient_avg_hd95_defined_mm"], 2),
                "m3d_50ep": None if d_blk["primary_macro_4"]["patient_avg_hd95_defined_mm"] is None else round(d_blk["primary_macro_4"]["patient_avg_hd95_defined_mm"], 2),
                "delta_m3d_minus_m3c": _delta(
                    d_blk["primary_macro_4"]["patient_avg_hd95_defined_mm"],
                    c_blk["primary_macro_4"]["patient_avg_hd95_defined_mm"],
                ),
            },
        ]
        for rname in PRIMARY_REGIONS_V2 + AUXILIARY_REGIONS_V2:
            cr = c_blk["per_region"][rname]
            dr = d_blk["per_region"][rname]
            rows.append(
                {
                    "metric": f"{rname} Pt-Avg Dice (All)",
                    "category": f"region_{cr['group']}",
                    "m3c_10ep": round(cr["patient_avg_dice_all"], 4),
                    "m3d_50ep": round(dr["patient_avg_dice_all"], 4),
                    "delta_m3d_minus_m3c": _delta(dr["patient_avg_dice_all"], cr["patient_avg_dice_all"]),
                }
            )
            rows.append(
                {
                    "metric": f"{rname} Pt-Avg Dice (Present Ref)",
                    "category": f"region_{cr['group']}",
                    "m3c_10ep": None if cr["patient_avg_dice_present_ref"] is None else round(cr["patient_avg_dice_present_ref"], 4),
                    "m3d_50ep": None if dr["patient_avg_dice_present_ref"] is None else round(dr["patient_avg_dice_present_ref"], 4),
                    "delta_m3d_minus_m3c": _delta(dr["patient_avg_dice_present_ref"], cr["patient_avg_dice_present_ref"]),
                }
            )
        # NETC spatial overlap rows (replacing both_present presence count)
        if c_netc and d_netc:
            for key, label in (
                ("n_nonzero_spatial_overlap_scans", "NETC Scans with Nonzero Spatial Overlap (TP > 0)"),
                ("total_overlap_tp_voxels", "NETC Total Spatial Overlap TP Voxels"),
                ("n_missed_empty_pred_scans", "NETC Missed-Reference Scans (Empty Pred)"),
                ("n_disjoint_both_present_scans", "NETC Disjoint Both-Present Scans (Zero Overlap)"),
                ("n_zero_overlap_present_ref_scans", "NETC Total Present-Ref Scans with Zero Overlap"),
                ("total_fp_voxels_on_empty_ref", "NETC Empty-Ref Total FP Voxels"),
            ):
                rows.append(
                    {
                        "metric": label,
                        "category": "netc_spatial_overlap",
                        "m3c_10ep": int(c_netc[key]),
                        "m3d_50ep": int(d_netc[key]),
                        "delta_m3d_minus_m3c": int(d_netc[key]) - int(c_netc[key]),
                    }
                )
        # ET & RC empty-ref false positives
        cfp = c_blk["empty_ref_false_positives"]
        dfp = d_blk["empty_ref_false_positives"]
        for key, label in (
            ("ET_fp_scans", "ET Empty-Ref FP Scans"),
            ("ET_fp_voxels", "ET Empty-Ref Total FP Voxels"),
            ("RC_fp_scans", "RC Empty-Ref FP Scans"),
            ("RC_fp_voxels", "RC Empty-Ref Total FP Voxels"),
        ):
            rows.append(
                {
                    "metric": label,
                    "category": "empty_ref_fp",
                    "m3c_10ep": int(cfp[key]),
                    "m3d_50ep": int(dfp[key]),
                    "delta_m3d_minus_m3c": int(dfp[key]) - int(cfp[key]),
                }
            )
        # Operational all-four-zero MRI diagnostics
        cz4 = c_blk["all_four_zero_mri_audit"]
        dz4 = d_blk["all_four_zero_mri_audit"]
        for key, label in (
            ("n_scans_with_all_four_zero_pred", "Operational All-Four-Zero MRI: Affected Scans (>0 FG)"),
            ("total_all_four_zero_pred_voxels", "Operational All-Four-Zero MRI: Total FG Voxels"),
            ("max_scan_all_four_zero_pred_voxels", "Operational All-Four-Zero MRI: Worst-Scan FG Voxels"),
        ):
            rows.append(
                {
                    "metric": label,
                    "category": "all_four_zero_diagnostic",
                    "m3c_10ep": int(cz4[key]),
                    "m3d_50ep": int(dz4[key]),
                    "delta_m3d_minus_m3c": int(dz4[key]) - int(cz4[key]),
                }
            )
        # Pure-zero diagnostic probe (non-clinical)
        czp = c_blk["pure_zero_diagnostic_probe"]
        dzp = d_blk["pure_zero_diagnostic_probe"]
        rows.append(
            {
                "metric": "Pure-Zero 128^3 Diagnostic Probe FG Voxels (NOT Clinical Metric)",
                "category": "pure_zero_diagnostic",
                "m3c_10ep": int(czp["predicted_fg_voxels"]),
                "m3d_50ep": int(dzp["predicted_fg_voxels"]),
                "delta_m3d_minus_m3c": int(dzp["predicted_fg_voxels"]) - int(czp["predicted_fg_voxels"]),
            }
        )
        return {
            "m3c_epoch_index": c_blk["epoch_index"],
            "m3d_epoch_index": d_blk["epoch_index"],
            "m3d_checkpoint_role": d_blk.get("checkpoint_role", "unknown"),
            "comparison_rows": rows,
        }

    m3d_status = str(m3d_diag.get("run_status", "completed"))
    m3d_stop_reason = str(m3d_diag.get("stop_reason") or ("reached_max_epochs" if m3d_status == "completed" else m3d_status))
    m3d_stopped_early = bool(m3d_diag.get("stopped_early", m3d_status == "completed_early_stopped"))
    m3d_is_partial = bool(m3d_diag.get("is_partial_run", False))
    m3d_planned = int(m3d_diag.get("planned_max_epochs", M3D_DEFAULT_MAX_EPOCHS))
    m3d_completed = int(m3d_diag.get("epochs_completed", int(m3d_diag.get("final_epoch", 0)) + 1))
    m3d_latest_role = str(m3d_diag.get("latest_checkpoint_role") or ("final_epoch" if m3d_completed >= m3d_planned else "last_completed_checkpoint"))
    m3d_es_state = m3d_diag.get("early_stopping_state")

    # Patient-level comparison on best checkpoint when patient_rows are available
    patient_deltas: List[Dict[str, Any]] = []
    c_pts = {r["patient_id"]: r for r in m3c_diag["best_checkpoint"].get("patient_rows", [])}
    d_pts = {r["patient_id"]: r for r in m3d_diag["best_checkpoint"].get("patient_rows", [])}
    if not c_pts and m3c_diag.get("best_case_diagnostics"):
        by_pt: Dict[str, List[float]] = {}
        for c in m3c_diag["best_case_diagnostics"]:
            by_pt.setdefault(str(c["patient_id"]), []).append(float(c["primary_macro_4_dice_all"]))
        c_pts = {pid: {"patient_id": pid, "n_visits": len(vs), "primary_macro_4_dice_all": float(np.mean(vs))} for pid, vs in by_pt.items()}
    if not d_pts and m3d_diag.get("best_case_diagnostics"):
        by_pt_d: Dict[str, List[float]] = {}
        for c in m3d_diag["best_case_diagnostics"]:
            by_pt_d.setdefault(str(c["patient_id"]), []).append(float(c["primary_macro_4_dice_all"]))
        d_pts = {pid: {"patient_id": pid, "n_visits": len(vs), "primary_macro_4_dice_all": float(np.mean(vs))} for pid, vs in by_pt_d.items()}
    for pid in sorted(set(c_pts.keys()) & set(d_pts.keys())):
        cv = float(c_pts[pid]["primary_macro_4_dice_all"])
        dv = float(d_pts[pid]["primary_macro_4_dice_all"])
        patient_deltas.append(
            {
                "patient_id": pid,
                "n_visits": int(d_pts[pid].get("n_visits", d_pts[pid].get("n_scans", 0))),
                "m3c_10ep_macro4_all": round(cv, 4),
                "m3d_50ep_macro4_all": round(dv, 4),
                "delta_m3d_minus_m3c": round(dv - cv, 6),
                "improved": bool(dv > cv),
            }
        )
    patient_deltas.sort(key=lambda r: (-r["delta_m3d_minus_m3c"], r["patient_id"]))

    best_c_netc = _netc_block(m3c_diag, m3c_diag["best_checkpoint"], is_best=True)
    best_d_netc = _netc_block(m3d_diag, m3d_diag["best_checkpoint"], is_best=True)
    final_c_netc = _netc_block(m3c_diag, m3c_diag["final_epoch_checkpoint"], is_best=False)
    final_d_netc = _netc_block(m3d_diag, m3d_diag["final_epoch_checkpoint"], is_best=False)

    return {
        "ablation_version": NORM_ABLATION_V2_VERSION,
        "outer_test_locked": True,
        "m3d_run_status": m3d_status,
        "m3d_stop_reason": m3d_stop_reason,
        "m3d_stopped_early": m3d_stopped_early,
        "m3d_is_partial_run": m3d_is_partial,
        "m3d_epochs_completed": m3d_completed,
        "m3d_planned_max_epochs": m3d_planned,
        "m3d_latest_checkpoint_role": m3d_latest_role,
        "m3d_early_stopping_state": m3d_es_state,
        "partial_run_warning": (
            f"INTERRUPTED / PARTIAL RUN: completed {m3d_completed}/{m3d_planned} epochs only. "
            "last.pt is an interrupted partial checkpoint, NOT a completed final checkpoint."
            if m3d_is_partial
            else (
                f"EARLY-STOPPED RUN: completed {m3d_completed}/{m3d_planned} epochs ({m3d_stop_reason}). "
                "last.pt is labeled last_completed_checkpoint (stopped before epoch 50)."
                if m3d_stopped_early
                else None
            )
        ),
        "protocol_framing": {
            "coupled_budget_and_schedule_note": (
                "Milestone 3D extends both maximum training budget (10 -> max 50 epochs / 1,180 -> max 5,900 updates) "
                "and the CosineAnnealingLR decay horizon (T_max: 10 -> 50), changing the LR trajectory. "
                "This is NOT a pure duration-only comparison."
            ),
            "early_stopping_pragmatic_note": (
                "Early stopping (patience=10 validation checks, min_delta=0.002 on patient-averaged Macro-4 Dice; "
                "rule: val_score > reference_score + min_delta, decoupled from highest-score best.pt saving) "
                "uses pragmatic development settings, NOT validated optimal values."
            ),
            "macro_score_caution": (
                "Do NOT treat an improved patient-averaged Macro-4 Dice as resolution of all failures: "
                "always inspect NETC present-reference spatial overlap, ET/RC empty-reference false positives, "
                "patient-level regressions, and operational all-four-zero MRI diagnostics."
            ),
            "exploratory_goals_note": (
                "Numeric benchmarks such as patient-averaged Macro-4 Dice 0.58 and NETC present-reference "
                "Dice 0.10 are exploratory goals ONLY, NOT validated clinical or benchmark standards. "
                "Interpret results via the continuous comparisons and trade-offs against M3C."
            ),
            "netc_terminology_note": (
                "Do NOT equate nonempty NETC prediction presence (both_present) with lesion detection; "
                "both-present masks can be spatially disjoint (zero overlap TP voxels, Dice = 0.0)."
            ),
            "scoped_negative_outcome_rule": (
                "If NETC spatial overlap remains poor after 50 epochs, conclude ONLY that this tested "
                "50-epoch budget and recipe did not resolve NETC. Do NOT claim under-training is ruled out."
            ),
        },
        "exploratory_goals_reference": {
            "macro4_patient_avg_all_exploratory_goal": 0.58,
            "netc_patient_avg_present_ref_exploratory_goal": 0.10,
            "note": "Exploratory goals only — not validated clinical thresholds.",
        },
        "best_checkpoint_comparison": _compare_pair(
            m3c_diag["best_checkpoint"], m3d_diag["best_checkpoint"], best_c_netc, best_d_netc
        ),
        "final_or_latest_checkpoint_comparison": _compare_pair(
            m3c_diag["final_epoch_checkpoint"], m3d_diag["final_epoch_checkpoint"], final_c_netc, final_d_netc
        ),
        "patient_level_best_comparison": {
            "n_patients": len(patient_deltas),
            "n_improved": int(sum(1 for r in patient_deltas if r["improved"])),
            "n_worsened": int(sum(1 for r in patient_deltas if not r["improved"])),
            "rows": patient_deltas,
        },
        "m3d_best_netc_spatial_overlap": best_d_netc,
        "m3d_final_or_latest_netc_spatial_overlap": final_d_netc,
    }


# ══════════════════════════════════════════════════════════════════════════════
# 7. MILESTONE 3E — SINGLE-VARIABLE CE CLASS WEIGHTING (ce_class_weights=(1,5,1,1,1))
# ══════════════════════════════════════════════════════════════════════════════

def build_fold0_m3e_ce_weighted_config_v2(
    *,
    run_training: bool = False,
    ce_class_weights: Sequence[float] = M3E_DEFAULT_CE_CLASS_WEIGHTS,
    max_epochs: int = M3D_DEFAULT_MAX_EPOCHS,
    early_stopping_enabled: bool = True,
    early_stopping_patience: Optional[int] = M3D_DEFAULT_EARLY_STOPPING_PATIENCE,
    early_stopping_min_delta: float = M3D_DEFAULT_EARLY_STOPPING_MIN_DELTA,
    num_workers: int = 2,
    pin_memory: bool = True,
    cache_mode: str = "disk",
    val_n_bootstrap: int = 500,
    run_id: str = M3E_DEFAULT_RUN_ID,
    model_preset: str = "baseline_full_instancenorm",
) -> Fold0PilotConfigV2:
    """
    Construct the Milestone 3E Fold 0 ``Fold0PilotConfigV2`` by cloning the exact
    Milestone 3D configuration and changing ONLY ``loss_config.ce_class_weights``
    (default ``(1.0, 5.0, 1.0, 1.0, 1.0)`` — exploratory starting weight on
    ``1:NETC`` only; does NOT guarantee improvement).

    Dice loss remains strictly unweighted (``dice_class_weights=None``) and the
    existing voxel-mean CE reduction (``F.cross_entropy(..., reduction='none').mean()``)
    is preserved unchanged. All other M3D settings (fresh weights, seed 20260401,
    manifest, preprocessing, sampling, augmentation, AdamW, LR, T_max=50,
    early stopping, and sliding-window inference) remain identical to M3D.
    """
    weights_tuple = tuple(float(w) for w in ce_class_weights)
    if len(weights_tuple) != 5:
        raise ValueError(f"M3E ce_class_weights must have 5 class weights (BG, NETC, SNFH, ET, RC), got {weights_tuple}.")
    base_m3d = build_fold0_instancenorm_50ep_config_v2(
        run_training=run_training,
        max_epochs=max_epochs,
        early_stopping_enabled=early_stopping_enabled,
        early_stopping_patience=early_stopping_patience,
        early_stopping_min_delta=early_stopping_min_delta,
        num_workers=num_workers,
        pin_memory=pin_memory,
        cache_mode=cache_mode,
        val_n_bootstrap=val_n_bootstrap,
        run_id=run_id,
        model_preset=model_preset,
    )
    m3e_loss_cfg = replace(base_m3d.loss_config, ce_class_weights=weights_tuple)
    assert m3e_loss_cfg.dice_class_weights is None, "M3E must keep soft-Dice strictly unweighted."
    return replace(
        base_m3d,
        run_id=run_id,
        pilot_label=M3E_DEFAULT_LABEL,
        loss_config=m3e_loss_cfg,
    )


def verify_m3e_vs_m3d_parity_v2(
    *,
    m3d_run_metadata_path: Optional[Path] = None,
    m3d_epoch_history_path: Optional[Path] = None,
    manifest_path: Path = DEFAULT_MANIFEST_PATH,
    ce_class_weights: Sequence[float] = M3E_DEFAULT_CE_CLASS_WEIGHTS,
    max_epochs: int = M3D_DEFAULT_MAX_EPOCHS,
    seed: int = 20260401,
    model_preset: str = "baseline_full_instancenorm",
) -> Dict[str, Any]:
    """
    Verify strict single-variable experimental parity between Milestone 3D
    (comparator, ``ce_class_weights=None``) and Milestone 3E
    (``ce_class_weights=(1,5,1,1,1)``):
      1. The ONLY experimental config diff is ``loss_config.ce_class_weights``
         (plus run metadata identifiers ``run_id``, ``pilot_label``, ``run_training``).
      2. Soft-Dice remains 100% unweighted (``dice_class_weights=None``) and all
         other loss, model, optimizer, scheduler, early-stopping, preprocessing,
         sampling, augmentation, and inference settings match M3D identically.
      3. Fresh model initialization matches M3D identically (23,628,677 params,
         0 BatchNorm3d, 30 InstanceNorm3d).
      4. Reconstructed patient-balanced sampling plans match M3D's recovered
         ``epoch_history.json`` SHA-256 hashes across all 26 completed epochs
         (lightweight hash verification; does NOT replay preprocessing or patches).
    """
    cfg_m3e = build_fold0_m3e_ce_weighted_config_v2(
        run_training=False,
        ce_class_weights=ce_class_weights,
        max_epochs=int(max_epochs),
        model_preset=model_preset,
    ).to_dict()

    if m3d_run_metadata_path is not None and Path(m3d_run_metadata_path).is_file():
        m3d_meta = json.loads(Path(m3d_run_metadata_path).read_text(encoding="utf-8"))
        ref_cfg = dict(m3d_meta["config"])
        comparator_source = str(m3d_run_metadata_path)
    else:
        ref_cfg = build_fold0_instancenorm_50ep_config_v2(
            run_training=False, max_epochs=int(max_epochs), model_preset=model_preset
        ).to_dict()
        comparator_source = "build_fold0_instancenorm_50ep_config_v2()"

    # Fresh model initialization & normalization check
    model = build_attention_unet_v2(ATTENTION_UNET_PRESETS_V2[model_preset], seed=seed)
    param_stats = count_model_parameters_v2(model)
    norm_inv = inspect_model_normalization_v2(model)
    del model

    # Strict single-variable diff check: ONLY run identifiers + loss_config.ce_class_weights may differ
    intended_top_keys = {"run_id", "pilot_label", "run_training"}
    recorded_intended: Dict[str, Any] = {}
    unexpected_diffs: Dict[str, Any] = {}

    for k in sorted(set(ref_cfg.keys()) | set(cfg_m3e.keys())):
        rv = ref_cfg.get(k)
        mv = cfg_m3e.get(k)
        if k == "loss_config" and isinstance(rv, Mapping) and isinstance(mv, Mapping):
            loss_intended: Dict[str, Any] = {}
            loss_unexpected: Dict[str, Any] = {}
            for lk in sorted(set(rv.keys()) | set(mv.keys())):
                if rv.get(lk) != mv.get(lk):
                    if lk == "ce_class_weights":
                        loss_intended[lk] = {"m3d": rv.get(lk), "m3e": mv.get(lk)}
                    else:
                        loss_unexpected[lk] = {"m3d": rv.get(lk), "m3e": mv.get(lk)}
            if loss_intended:
                recorded_intended["loss_config"] = loss_intended
            if loss_unexpected:
                unexpected_diffs["loss_config"] = loss_unexpected
        elif k == "model_architecture" and isinstance(rv, Mapping) and isinstance(mv, Mapping):
            if canonicalize_model_architecture_v2(rv) != canonicalize_model_architecture_v2(mv):
                unexpected_diffs[k] = {"m3d": rv, "m3e": mv}
        elif k == "early_stopping":
            if canonicalize_early_stopping_config_v2(rv) != canonicalize_early_stopping_config_v2(mv):
                unexpected_diffs[k] = {"m3d": rv, "m3e": mv}
        elif rv != mv:
            if k in intended_top_keys:
                recorded_intended[k] = {"m3d": rv, "m3e": mv}
            else:
                unexpected_diffs[k] = {"m3d": rv, "m3e": mv}

    # Lightweight sampling-plan SHA-256 parity check against M3D's 26 completed epochs
    sampling_check: Dict[str, Any] = {"checked": False, "epochs_planned": 0, "matched_m3d_epochs": None}
    if manifest_path is not None and Path(manifest_path).is_file():
        manifest = load_verified_manifest_v2(manifest_path)
        fold0_cases = manifest["folds"][0]["train_cases"]
        case_dicts = [
            {"case_id": cid, "patient_id": cid.rsplit("-", 1)[0], "fold": 0, "partition": "train"}
            for cid in fold0_cases
        ]
        sampler = PatientBalancedScanSamplerV2(
            case_dicts,
            config=PatientBalancedSamplerConfigV2(samples_per_epoch=None, base_seed=seed),
        )
        plan_shas = [hash_sampling_plan_v2(sampler.plan_epoch(ep)) for ep in range(int(max_epochs))]
        sampling_check["checked"] = True
        sampling_check["epochs_planned"] = len(plan_shas)
        if m3d_epoch_history_path is not None and Path(m3d_epoch_history_path).is_file():
            m3d_hist = json.loads(Path(m3d_epoch_history_path).read_text(encoding="utf-8")).get("history", [])
            m3d_shas = [str(h["sampling_plan_sha256"]) for h in m3d_hist]
            matches = [a == b for a, b in zip(plan_shas[: len(m3d_shas)], m3d_shas)]
            sampling_check["m3d_history_epochs_compared"] = len(m3d_shas)
            sampling_check["n_epochs_matched_m3d"] = int(sum(matches))
            sampling_check["matched_m3d_epochs"] = bool(len(m3d_shas) > 0 and all(matches))

    expected_w = [float(w) for w in ce_class_weights]
    all_passed = bool(
        param_stats["total"] == 23_628_677
        and norm_inv["n_batchnorm3d"] == 0
        and len(unexpected_diffs) == 0
        and cfg_m3e["loss_config"]["ce_class_weights"] == expected_w
        and cfg_m3e["loss_config"]["dice_class_weights"] is None
        and cfg_m3e["outer_test_locked"] is True
        and sampling_check.get("matched_m3d_epochs") in (None, True)
    )

    return {
        "ablation_version": NORM_ABLATION_V2_VERSION,
        "experiment_id": cfg_m3e["run_id"],
        "comparator_source": comparator_source,
        "all_parity_checks_passed": all_passed,
        "only_experimental_change": {
            "parameter": "loss_config.ce_class_weights",
            "m3d_value": None,
            "m3e_value": expected_w,
            "class_mapping": {CLASS_CODES_V2[i]: expected_w[i] for i in range(len(expected_w))},
            "dice_class_weights": None,
            "ce_reduction": "voxel_mean: F.cross_entropy(..., weight=ce_w, reduction='none').mean()",
            "exploratory_disclaimer": (
                "Weight 5.0 on class 1 (NETC) is an exploratory starting value motivated by the M3D "
                "Fold 0 training-only gradient audit; it is NOT a tuned optimum and does NOT guarantee improvement."
            ),
        },
        "seed": int(seed),
        "model_preset": model_preset,
        "planned_max_epochs": int(max_epochs),
        "model_parameters": param_stats,
        "normalization_inventory": {k: v for k, v in norm_inv.items() if k != "layers"},
        "config_parity": {
            "intended_differences": recorded_intended,
            "unexpected_differences": unexpected_diffs,
        },
        "sampling_plan_parity": sampling_check,
    }


def build_m3e_vs_m3d_comparison_v2(
    m3d_diag: Mapping[str, Any],
    m3e_diag: Mapping[str, Any],
) -> Dict[str, Any]:
    """
    Build the Milestone 3E (NETC-weighted CE ``(1,5,1,1,1)``) vs. Milestone 3D
    (unweighted CE) continuous comparison JSON.

    Both runs use ``InstanceNorm3d``, ``T_max=50``, identical maximum 50-epoch
    budget, unweighted 4-class soft-Dice, and pragmatic dev early stopping
    (``patience=10, min_delta=0.002``). Reuses metric extraction from
    ``build_m3d_vs_m3c_comparison_v2`` while preserving M3C/M3D reporting
    unchanged and replacing all labels and protocol framing cleanly for M3E vs. M3D.
    """
    raw = build_m3d_vs_m3c_comparison_v2(m3d_diag, m3e_diag)

    def _remap_pair(blk: Mapping[str, Any]) -> Dict[str, Any]:
        remapped_rows = [
            {
                "metric": r["metric"],
                "category": r["category"],
                "m3d_unweighted_ce": r["m3c_10ep"],
                "m3e_netc_weighted_ce": r["m3d_50ep"],
                "delta_m3e_minus_m3d": r["delta_m3d_minus_m3c"],
            }
            for r in blk["comparison_rows"]
        ]
        return {
            "m3d_epoch_index": blk["m3c_epoch_index"],
            "m3e_epoch_index": blk["m3d_epoch_index"],
            "m3e_checkpoint_role": blk["m3d_checkpoint_role"],
            "comparison_rows": remapped_rows,
        }

    remapped_patients = [
        {
            "patient_id": r["patient_id"],
            "n_visits": r["n_visits"],
            "m3d_unweighted_ce_macro4_all": r["m3c_10ep_macro4_all"],
            "m3e_netc_weighted_ce_macro4_all": r["m3d_50ep_macro4_all"],
            "delta_m3e_minus_m3d": r["delta_m3d_minus_m3c"],
            "improved": r["improved"],
        }
        for r in raw["patient_level_best_comparison"]["rows"]
    ]

    return {
        "ablation_version": NORM_ABLATION_V2_VERSION,
        "comparison_id": "m3e_vs_m3d_ce_weighting",
        "outer_test_locked": True,
        "baseline_label": "M3D: unweighted CE (InstanceNorm, T_max=50, max 50 epochs)",
        "candidate_label": "M3E: NETC-weighted CE (1,5,1,1,1) (InstanceNorm, T_max=50, max 50 epochs)",
        "m3e_run_status": raw["m3d_run_status"],
        "m3e_stop_reason": raw["m3d_stop_reason"],
        "m3e_stopped_early": raw["m3d_stopped_early"],
        "m3e_is_partial_run": raw["m3d_is_partial_run"],
        "m3e_epochs_completed": raw["m3d_epochs_completed"],
        "m3e_planned_max_epochs": raw["m3d_planned_max_epochs"],
        "m3e_latest_checkpoint_role": raw["m3d_latest_checkpoint_role"],
        "m3e_early_stopping_state": raw["m3d_early_stopping_state"],
        "partial_run_warning": raw["partial_run_warning"],
        "protocol_framing": {
            "single_variable_change_note": (
                "Milestone 3E compares M3E (NETC-weighted CE (1,5,1,1,1), voxel-mean reduction) "
                "against M3D (unweighted CE). Both runs use InstanceNorm3d, T_max=50, identical "
                "maximum 50-epoch budget (5,900 updates), fresh weights (seed=20260401), unweighted "
                "4-class soft-Dice, and pragmatic dev early stopping (patience=10, min_delta=0.002)."
            ),
            "training_loss_comparability_note": (
                "Weighted CE (1,5,1,1,1) and unweighted CE optimize different training objectives; "
                "therefore absolute training total and CE loss values are NOT directly comparable "
                "between M3D and M3E. Evaluate performance via inner-validation metrics."
            ),
            "exploratory_weight_note": (
                "Weight 5.0 on class 1 (NETC) is an exploratory starting value motivated by the M3D "
                "training-only gradient audit; it is NOT a validated optimum and does NOT guarantee improvement."
            ),
            "macro_score_caution": (
                "Do NOT treat an improved patient-averaged Macro-4 Dice or high all-state NETC Dice "
                "from empty-reference scans as successful NETC segmentation: inspect NETC present-reference "
                "Dice, spatial overlap TP voxels, and NETC/ET/RC empty-reference false positives."
            ),
            "netc_terminology_note": (
                "Do NOT equate nonempty NETC prediction presence (both_present) with lesion detection; "
                "both-present masks can be spatially disjoint (zero overlap TP voxels, Dice = 0.0)."
            ),
        },
        "best_checkpoint_comparison": _remap_pair(raw["best_checkpoint_comparison"]),
        "final_or_latest_checkpoint_comparison": _remap_pair(raw["final_or_latest_checkpoint_comparison"]),
        "patient_level_best_comparison": {
            "n_patients": len(remapped_patients),
            "n_improved": raw["patient_level_best_comparison"]["n_improved"],
            "n_worsened": raw["patient_level_best_comparison"]["n_worsened"],
            "rows": remapped_patients,
        },
        "m3e_best_netc_spatial_overlap": raw["m3d_best_netc_spatial_overlap"],
        "m3e_final_or_latest_netc_spatial_overlap": raw["m3d_final_or_latest_netc_spatial_overlap"],
    }


def plot_m3e_vs_m3d_comparison_curves_v2(
    m3d_history: Sequence[Mapping[str, Any]],
    m3e_history: Sequence[Mapping[str, Any]],
    output_path: Path,
) -> str:
    """
    Render 3-panel learning-curve comparison for Milestone 3E vs. Milestone 3D
    with accurate CE-weighting labels and an explicit warning that weighted and
    unweighted training losses have different objectives and are not directly
    comparable in absolute value.
    """
    return plot_norm_comparison_curves_v2(
        m3d_history,
        m3e_history,
        output_path,
        baseline_short_label="M3D",
        candidate_short_label="M3E",
        baseline_legend_label="M3D: unweighted CE",
        candidate_legend_label="M3E: NETC-weighted CE (1,5,1,1,1)",
        loss_panel_subtitle="(Dashed=M3D Unweighted CE | Solid=M3E Weighted CE)",
        loss_panel_note=(
            "Different objectives: weighted (1,5,1,1,1) vs unweighted\n"
            "training losses are NOT directly comparable in absolute value."
        ),
        suptitle="Milestone 3E vs. M3D — Fold 0 Single-Variable CE-Weighting Comparison (Outer Test Locked)",
        subtitle=(
            "M3D: unweighted CE  |  M3E: NETC-weighted CE (1,5,1,1,1)  |  "
            "Both: InstanceNorm, T_max=50, identical max 50-epoch budget"
        ),
    )


# ══════════════════════════════════════════════════════════════════════════════
# 8. MILESTONE 3F — SINGLE-VARIABLE NETC WEIGHT SENSITIVITY ((1,10,1,1,1) vs M3E)
# ══════════════════════════════════════════════════════════════════════════════

def build_fold0_m3f_cew10_config_v2(
    *,
    run_training: bool = False,
    ce_class_weights: Sequence[float] = M3F_DEFAULT_CE_CLASS_WEIGHTS,
    max_epochs: int = M3D_DEFAULT_MAX_EPOCHS,
    early_stopping_enabled: bool = True,
    early_stopping_patience: Optional[int] = M3D_DEFAULT_EARLY_STOPPING_PATIENCE,
    early_stopping_min_delta: float = M3D_DEFAULT_EARLY_STOPPING_MIN_DELTA,
    num_workers: int = 2,
    pin_memory: bool = True,
    cache_mode: str = "disk",
    val_n_bootstrap: int = 500,
    run_id: str = M3F_DEFAULT_RUN_ID,
    model_preset: str = "baseline_full_instancenorm",
) -> Fold0PilotConfigV2:
    """
    Construct the Milestone 3F Fold 0 ``Fold0PilotConfigV2`` by reusing M3E
    and changing ONLY ``loss_config.ce_class_weights`` from ``(1,5,1,1,1)`` to
    ``(1,10,1,1,1)`` (exploratory sensitivity test; may worsen precision,
    empty-reference false positives, or other-region scores).
    """
    cfg_m3e_base = build_fold0_m3e_ce_weighted_config_v2(
        run_training=run_training,
        ce_class_weights=ce_class_weights,
        max_epochs=max_epochs,
        early_stopping_enabled=early_stopping_enabled,
        early_stopping_patience=early_stopping_patience,
        early_stopping_min_delta=early_stopping_min_delta,
        num_workers=num_workers,
        pin_memory=pin_memory,
        cache_mode=cache_mode,
        val_n_bootstrap=val_n_bootstrap,
        run_id=run_id,
        model_preset=model_preset,
    )
    return replace(cfg_m3e_base, run_id=run_id, pilot_label=M3F_DEFAULT_LABEL)


def verify_m3f_vs_m3e_parity_v2(
    *,
    m3e_run_metadata_path: Optional[Path] = None,
    m3e_epoch_history_path: Optional[Path] = None,
    manifest_path: Path = DEFAULT_MANIFEST_PATH,
    ce_class_weights: Sequence[float] = M3F_DEFAULT_CE_CLASS_WEIGHTS,
    max_epochs: int = M3D_DEFAULT_MAX_EPOCHS,
    seed: int = 20260401,
    model_preset: str = "baseline_full_instancenorm",
) -> Dict[str, Any]:
    """
    Verify strict single-variable experimental parity between Milestone 3E
    (comparator, ``ce_class_weights=(1,5,1,1,1)``) and Milestone 3F
    (``ce_class_weights=(1,10,1,1,1)``):
      - ONLY ``loss_config.ce_class_weights`` (plus run identifiers) may differ.
      - Soft-Dice remains unweighted, fresh weights match M3E identically, and
        reconstructed patient-balanced sampling plans match M3E's recovered
        epoch hashes (lightweight hash check; no preprocessing replay).
    """
    cfg_m3f = build_fold0_m3f_cew10_config_v2(
        run_training=False,
        ce_class_weights=ce_class_weights,
        max_epochs=int(max_epochs),
        model_preset=model_preset,
    ).to_dict()

    if m3e_run_metadata_path is not None and Path(m3e_run_metadata_path).is_file():
        m3e_meta = json.loads(Path(m3e_run_metadata_path).read_text(encoding="utf-8"))
        ref_cfg = dict(m3e_meta["config"])
        comparator_source = str(m3e_run_metadata_path)
    else:
        ref_cfg = build_fold0_m3e_ce_weighted_config_v2(
            run_training=False, max_epochs=int(max_epochs), model_preset=model_preset
        ).to_dict()
        comparator_source = "build_fold0_m3e_ce_weighted_config_v2()"

    model = build_attention_unet_v2(ATTENTION_UNET_PRESETS_V2[model_preset], seed=seed)
    param_stats = count_model_parameters_v2(model)
    norm_inv = inspect_model_normalization_v2(model)
    del model

    intended_top_keys = {"run_id", "pilot_label", "run_training"}
    recorded_intended: Dict[str, Any] = {}
    unexpected_diffs: Dict[str, Any] = {}

    for k in sorted(set(ref_cfg.keys()) | set(cfg_m3f.keys())):
        rv = ref_cfg.get(k)
        mv = cfg_m3f.get(k)
        if k == "loss_config" and isinstance(rv, Mapping) and isinstance(mv, Mapping):
            loss_intended: Dict[str, Any] = {}
            loss_unexpected: Dict[str, Any] = {}
            for lk in sorted(set(rv.keys()) | set(mv.keys())):
                if rv.get(lk) != mv.get(lk):
                    if lk == "ce_class_weights":
                        loss_intended[lk] = {"m3e": rv.get(lk), "m3f": mv.get(lk)}
                    else:
                        loss_unexpected[lk] = {"m3e": rv.get(lk), "m3f": mv.get(lk)}
            if loss_intended:
                recorded_intended["loss_config"] = loss_intended
            if loss_unexpected:
                unexpected_diffs["loss_config"] = loss_unexpected
        elif k == "model_architecture" and isinstance(rv, Mapping) and isinstance(mv, Mapping):
            if canonicalize_model_architecture_v2(rv) != canonicalize_model_architecture_v2(mv):
                unexpected_diffs[k] = {"m3e": rv, "m3f": mv}
        elif k == "early_stopping":
            if canonicalize_early_stopping_config_v2(rv) != canonicalize_early_stopping_config_v2(mv):
                unexpected_diffs[k] = {"m3e": rv, "m3f": mv}
        elif rv != mv:
            if k in intended_top_keys:
                recorded_intended[k] = {"m3e": rv, "m3f": mv}
            else:
                unexpected_diffs[k] = {"m3e": rv, "m3f": mv}

    sampling_check: Dict[str, Any] = {"checked": False, "epochs_planned": 0, "matched_m3e_epochs": None}
    if manifest_path is not None and Path(manifest_path).is_file():
        manifest = load_verified_manifest_v2(manifest_path)
        fold0_cases = manifest["folds"][0]["train_cases"]
        case_dicts = [
            {"case_id": cid, "patient_id": cid.rsplit("-", 1)[0], "fold": 0, "partition": "train"}
            for cid in fold0_cases
        ]
        sampler = PatientBalancedScanSamplerV2(
            case_dicts,
            config=PatientBalancedSamplerConfigV2(samples_per_epoch=None, base_seed=seed),
        )
        plan_shas = [hash_sampling_plan_v2(sampler.plan_epoch(ep)) for ep in range(int(max_epochs))]
        sampling_check["checked"] = True
        sampling_check["epochs_planned"] = len(plan_shas)
        if m3e_epoch_history_path is not None and Path(m3e_epoch_history_path).is_file():
            m3e_hist = json.loads(Path(m3e_epoch_history_path).read_text(encoding="utf-8")).get("history", [])
            m3e_shas = [str(h["sampling_plan_sha256"]) for h in m3e_hist]
            matches = [a == b for a, b in zip(plan_shas[: len(m3e_shas)], m3e_shas)]
            sampling_check["m3e_history_epochs_compared"] = len(m3e_shas)
            sampling_check["n_epochs_matched_m3e"] = int(sum(matches))
            sampling_check["matched_m3e_epochs"] = bool(len(m3e_shas) > 0 and all(matches))

    expected_w = [float(w) for w in ce_class_weights]
    all_passed = bool(
        param_stats["total"] == 23_628_677
        and norm_inv["n_batchnorm3d"] == 0
        and len(unexpected_diffs) == 0
        and cfg_m3f["loss_config"]["ce_class_weights"] == expected_w
        and cfg_m3f["loss_config"]["dice_class_weights"] is None
        and cfg_m3f["outer_test_locked"] is True
        and sampling_check.get("matched_m3e_epochs") in (None, True)
    )

    return {
        "ablation_version": NORM_ABLATION_V2_VERSION,
        "experiment_id": cfg_m3f["run_id"],
        "comparator_source": comparator_source,
        "all_parity_checks_passed": all_passed,
        "only_experimental_change": {
            "parameter": "loss_config.ce_class_weights",
            "m3e_value": list(M3E_DEFAULT_CE_CLASS_WEIGHTS),
            "m3f_value": expected_w,
            "class_mapping": {CLASS_CODES_V2[i]: expected_w[i] for i in range(len(expected_w))},
            "dice_class_weights": None,
            "ce_reduction": "voxel_mean: F.cross_entropy(..., weight=ce_w, reduction='none').mean()",
            "exploratory_disclaimer": (
                "Weight 10.0 on class 1 (NETC) is a bounded exploratory sensitivity check against M3E (5.0); "
                "it is NOT guaranteed to improve results and may increase empty-reference false positives "
                "or degrade other-region / patient-level performance."
            ),
        },
        "seed": int(seed),
        "model_preset": model_preset,
        "planned_max_epochs": int(max_epochs),
        "model_parameters": param_stats,
        "normalization_inventory": {k: v for k, v in norm_inv.items() if k != "layers"},
        "config_parity": {
            "intended_differences": recorded_intended,
            "unexpected_differences": unexpected_diffs,
        },
        "sampling_plan_parity": sampling_check,
    }


def build_m3f_vs_m3e_comparison_v2(
    m3e_diag: Mapping[str, Any],
    m3f_diag: Mapping[str, Any],
) -> Dict[str, Any]:
    """
    Build the Milestone 3F (NETC-weighted CE ``(1,10,1,1,1)``) vs. Milestone 3E
    (NETC-weighted CE ``(1,5,1,1,1)``) continuous comparison JSON.

    Both runs use ``InstanceNorm3d``, ``T_max=50``, identical max 50-epoch budget,
    unweighted 4-class soft-Dice, and identical early-stopping / checkpoint-selection
    rules. Preserves M3C/M3D/M3E reporting unchanged.
    """
    raw = build_m3d_vs_m3c_comparison_v2(m3e_diag, m3f_diag)

    def _remap_pair(blk: Mapping[str, Any]) -> Dict[str, Any]:
        remapped_rows = [
            {
                "metric": r["metric"],
                "category": r["category"],
                "m3e_cew5": r["m3c_10ep"],
                "m3f_cew10": r["m3d_50ep"],
                "delta_m3f_minus_m3e": r["delta_m3d_minus_m3c"],
            }
            for r in blk["comparison_rows"]
        ]
        return {
            "m3e_epoch_index": blk["m3c_epoch_index"],
            "m3f_epoch_index": blk["m3d_epoch_index"],
            "m3f_checkpoint_role": blk["m3d_checkpoint_role"],
            "comparison_rows": remapped_rows,
        }

    remapped_patients = [
        {
            "patient_id": r["patient_id"],
            "n_visits": r["n_visits"],
            "m3e_cew5_macro4_all": r["m3c_10ep_macro4_all"],
            "m3f_cew10_macro4_all": r["m3d_50ep_macro4_all"],
            "delta_m3f_minus_m3e": r["delta_m3d_minus_m3c"],
            "improved": r["improved"],
        }
        for r in raw["patient_level_best_comparison"]["rows"]
    ]

    return {
        "ablation_version": NORM_ABLATION_V2_VERSION,
        "comparison_id": "m3f_vs_m3e_netc_weight_sensitivity",
        "outer_test_locked": True,
        "baseline_label": "M3E: NETC-weighted CE (1,5,1,1,1) (InstanceNorm, T_max=50, max 50 epochs)",
        "candidate_label": "M3F: NETC-weighted CE (1,10,1,1,1) (InstanceNorm, T_max=50, max 50 epochs)",
        "m3f_run_status": raw["m3d_run_status"],
        "m3f_stop_reason": raw["m3d_stop_reason"],
        "m3f_stopped_early": raw["m3d_stopped_early"],
        "m3f_is_partial_run": raw["m3d_is_partial_run"],
        "m3f_epochs_completed": raw["m3d_epochs_completed"],
        "m3f_planned_max_epochs": raw["m3d_planned_max_epochs"],
        "m3f_latest_checkpoint_role": raw["m3d_latest_checkpoint_role"],
        "m3f_early_stopping_state": raw["m3d_early_stopping_state"],
        "partial_run_warning": raw["partial_run_warning"],
        "protocol_framing": {
            "single_variable_change_note": (
                "Milestone 3F compares M3F (NETC-weighted CE (1,10,1,1,1), voxel-mean reduction) "
                "against M3E (NETC-weighted CE (1,5,1,1,1)). Both runs share identical InstanceNorm3d, "
                "fresh weights (seed=20260401), Fold 0 splits, sampling, augmentation, AdamW(lr=1e-4), "
                "T_max=50, max 50-epoch budget, unweighted 4-class soft-Dice, early stopping "
                "(patience=10, min_delta=0.002), and predeclared checkpoint-selection rule."
            ),
            "training_loss_comparability_note": (
                "M3F (1,10,1,1,1) and M3E (1,5,1,1,1) optimize different CE loss objectives; "
                "therefore absolute training total and CE loss values are NOT directly comparable "
                "between M3E and M3F. Compare runs via inner-validation metrics."
            ),
            "exploratory_weight_note": (
                "Weight 10.0 on class 1 (NETC) is exploratory and may worsen results (e.g., higher "
                "empty-reference NETC/ET/RC false positives, degraded other-region Dice, or patient-level regressions)."
            ),
            "predeclared_evaluation_criteria": (
                "Evaluate best.pt and last.pt separately on NETC present-reference Dice, actual spatial "
                "overlap TP voxels and nonzero-overlap scan count (never all-state empty-case Dice or "
                "disjoint both_present counts), NETC/ET/RC empty-reference false positives, other-region "
                "performance (WT/SNFH/ET/TC/RC), operational all-four-zero MRI FG, and patient-level regressions."
            ),
        },
        "best_checkpoint_comparison": _remap_pair(raw["best_checkpoint_comparison"]),
        "final_or_latest_checkpoint_comparison": _remap_pair(raw["final_or_latest_checkpoint_comparison"]),
        "patient_level_best_comparison": {
            "n_patients": len(remapped_patients),
            "n_improved": raw["patient_level_best_comparison"]["n_improved"],
            "n_worsened": raw["patient_level_best_comparison"]["n_worsened"],
            "rows": remapped_patients,
        },
        "m3f_best_netc_spatial_overlap": raw["m3d_best_netc_spatial_overlap"],
        "m3f_final_or_latest_netc_spatial_overlap": raw["m3d_final_or_latest_netc_spatial_overlap"],
    }


def plot_m3f_vs_m3e_comparison_curves_v2(
    m3e_history: Sequence[Mapping[str, Any]],
    m3f_history: Sequence[Mapping[str, Any]],
    output_path: Path,
) -> str:
    """
    Render 3-panel learning-curve comparison for Milestone 3F ((1,10,1,1,1)) vs.
    Milestone 3E ((1,5,1,1,1)) with accurate labels and explicit non-comparability
    note for different training loss objectives.
    """
    return plot_norm_comparison_curves_v2(
        m3e_history,
        m3f_history,
        output_path,
        baseline_short_label="M3E",
        candidate_short_label="M3F",
        baseline_legend_label="M3E: NETC CE (1,5,1,1,1)",
        candidate_legend_label="M3F: NETC CE (1,10,1,1,1)",
        loss_panel_subtitle="(Dashed=M3E CE x5 | Solid=M3F CE x10)",
        loss_panel_note=(
            "Different objectives: CE (1,5,1,1,1) vs (1,10,1,1,1)\n"
            "training losses are NOT directly comparable in absolute value."
        ),
        suptitle="Milestone 3F vs. M3E — Fold 0 Single-Variable NETC CE-Weight Sensitivity (Outer Test Locked)",
        subtitle=(
            "M3E: NETC CE (1,5,1,1,1)  |  M3F: NETC CE (1,10,1,1,1)  |  "
            "Both: InstanceNorm, T_max=50, identical max 50-epoch budget"
        ),
    )


__all__ = [
    "M3A_VERIFIED_KAGGLE_DATA_DIR",
    "M3C_DEFAULT_LABEL",
    "M3C_DEFAULT_RUN_ID",
    "M3C_EMPIRICAL_KAGGLE_T4_TIMINGS_V2",
    "M3D_DEFAULT_EARLY_STOPPING_MIN_DELTA",
    "M3D_DEFAULT_EARLY_STOPPING_PATIENCE",
    "M3D_DEFAULT_LABEL",
    "M3D_DEFAULT_MAX_EPOCHS",
    "M3D_DEFAULT_RUN_ID",
    "M3E_DEFAULT_CE_CLASS_WEIGHTS",
    "M3E_DEFAULT_LABEL",
    "M3E_DEFAULT_RUN_ID",
    "M3F_DEFAULT_CE_CLASS_WEIGHTS",
    "M3F_DEFAULT_LABEL",
    "M3F_DEFAULT_RUN_ID",
    "NORM_ABLATION_V2_VERSION",
    "assert_distinct_run_directories_v2",
    "build_fold0_instancenorm_50ep_config_v2",
    "build_fold0_instancenorm_config_v2",
    "build_fold0_m3e_ce_weighted_config_v2",
    "build_fold0_m3f_cew10_config_v2",
    "build_m3d_vs_m3c_comparison_v2",
    "build_m3e_vs_m3d_comparison_v2",
    "build_m3f_vs_m3e_comparison_v2",
    "build_predeclared_norm_comparison_v2",
    "compute_netc_spatial_overlap_summary_v2",
    "demonstrate_batch_size_1_norm_equivalence_v2",
    "estimate_training_budget_runtime_v2",
    "evaluate_ablation_run_diagnostics_v2",
    "load_saved_norm_comparison_v2",
    "plot_m3c_patient_and_fp_deltas_v2",
    "plot_m3e_vs_m3d_comparison_curves_v2",
    "plot_m3f_vs_m3e_comparison_curves_v2",
    "plot_norm_comparison_curves_v2",
    "plot_norm_matched_case_overlay_v2",
    "resolve_local_prediction_path_v2",
    "verify_50ep_budget_parity_v2",
    "verify_m3e_vs_m3d_parity_v2",
    "verify_m3f_vs_m3e_parity_v2",
    "verify_normalization_experiment_parity_v2",
    "verify_recovered_m3a_m3c_identity_v2",
]
