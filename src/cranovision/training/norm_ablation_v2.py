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
from .metrics_v2 import AUXILIARY_REGIONS_V2, PRIMARY_REGIONS_V2
from .pilot_review_v2 import (
    MODALITY_DISPLAY_NAMES_V2,
    audit_all_four_zero_predictions_v2,
    inspect_checkpoint_batchnorm_and_zero_probe_v2,
    reproduce_inner_validation_review_v2,
)
from .pilot_train_v2 import (
    Fold0PilotConfigV2,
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
) -> None:
    """Refuse any output path that collides with or nests inside the original M3A baseline directory."""
    cand = Path(candidate_run_dir).resolve()
    if baseline_run_dir is not None:
        base = Path(baseline_run_dir).resolve()
        if cand == base or base in cand.parents or cand in base.parents:
            raise ValueError(
                f"Candidate run_dir ({cand}) must be strictly separate from original M3A "
                f"baseline directory ({base}) so original artifacts are never overwritten."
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

def _extract_predeclared_checkpoint_metrics(
    repro: Mapping[str, Any],
    zero4_audit: Mapping[str, Any],
    zero_probe: Mapping[str, Any],
    *,
    checkpoint_role: str,
    epoch_index: int,
) -> Dict[str, Any]:
    """Assemble the predeclared Milestone 3C metric block for one checkpoint (best or final)."""
    pm4 = repro["primary_macro_4"]
    prs = repro["per_region_summary"]
    probe_key = "amp" if "amp" in zero_probe["pure_zero_input_probes"] else "fp32"
    zp = zero_probe["pure_zero_input_probes"][probe_key]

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
            best_repro, best_z4, best_zp, checkpoint_role="final_epoch", epoch_index=final_ep
        )
        final_repro = best_repro
        final_z4 = best_z4
    else:
        final_summary, final_repro, final_z4, _ = _eval_one(last_ckpt, ck_last, "final_epoch", final_ep)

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
        "best_epoch": best_ep,
        "final_epoch": final_ep,
        "best_and_final_weights_identical": weights_identical,
        "best_vs_final_max_abs_weight_diff": max_w_diff,
        "best_checkpoint": best_summary,
        "final_epoch_checkpoint": final_summary,
        "best_case_diagnostics": best_repro["case_diagnostics"],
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
) -> str:
    """
    Render 3-panel side-by-side learning-curve comparison between Milestone 3A
    (BatchNorm3d) and Milestone 3C (InstanceNorm3d):
      A. Training total, soft-Dice, and CE loss.
      B. Inner-validation patient-averaged Primary Macro-4 Dice (best markers).
      C. Inner-validation per-region Dice (WT, RC, ET, NETC all-state*).
    """
    if not bn_history or not in_history:
        raise ValueError("Both bn_history and in_history must be non-empty.")
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ep_bn = [int(h["epoch"]) + 1 for h in bn_history]
    ep_in = [int(h["epoch"]) + 1 for h in in_history]

    fig, axes = plt.subplots(1, 3, figsize=(18.0, 5.4), dpi=170)
    fig.subplots_adjust(left=0.055, right=0.975, top=0.79, bottom=0.14, wspace=0.27)

    # Panel A: Training Loss (Total, Dice, CE)
    ax = axes[0]
    ax.plot(ep_bn, [float(h["train_loss"]) for h in bn_history], "--o", color="#1D4ED8", lw=1.9, ms=4.0, label="BN Total")
    ax.plot(ep_in, [float(h["train_loss"]) for h in in_history], "-o", color="#DC2626", lw=2.2, ms=4.5, label="IN Total")
    ax.plot(ep_bn, [float(h["train_dice_loss"]) for h in bn_history], ":^", color="#60A5FA", lw=1.5, ms=3.5, label="BN Soft-Dice")
    ax.plot(ep_in, [float(h["train_dice_loss"]) for h in in_history], "-^", color="#F97316", lw=1.8, ms=4.0, label="IN Soft-Dice")
    ax.plot(ep_bn, [float(h["train_ce_loss"]) for h in bn_history], ":s", color="#93C5FD", lw=1.5, ms=3.5, label="BN CE")
    ax.plot(ep_in, [float(h["train_ce_loss"]) for h in in_history], "-s", color="#10B981", lw=1.8, ms=4.0, label="IN CE")
    ax.set_xlabel("Epoch (1-indexed)")
    ax.set_ylabel("Mean Training Loss")
    ax.set_title("A. Training Loss Decomposition\n(BatchNorm3d Dashed vs InstanceNorm3d Solid)", fontweight="bold", fontsize=9.8)
    ax.grid(alpha=0.35, ls="--")
    ax.legend(fontsize=7.4, ncol=2)

    # Panel B: Inner-val Macro-4 Dice
    ax = axes[1]
    bn_m4 = [float(h["val_selection_score"]) for h in bn_history]
    in_m4 = [float(h["val_selection_score"]) for h in in_history]
    ax.plot(ep_bn, bn_m4, "--s", color="#1D4ED8", lw=2.0, ms=4.8, label=f"BatchNorm3d (best={max(bn_m4):.4f}, final={bn_m4[-1]:.4f})")
    ax.plot(ep_in, in_m4, "-o", color="#DC2626", lw=2.4, ms=5.2, label=f"InstanceNorm3d (best={max(in_m4):.4f}, final={in_m4[-1]:.4f})")
    b_bi = int(np.argmax(bn_m4))
    i_bi = int(np.argmax(in_m4))
    ax.scatter([ep_bn[b_bi]], [bn_m4[b_bi]], s=130, marker="*", color="#3B82F6", edgecolor="#0F172A", zorder=5)
    ax.scatter([ep_in[i_bi]], [in_m4[i_bi]], s=150, marker="*", color="#F59E0B", edgecolor="#0F172A", zorder=6)
    ax.set_ylim(0.0, 0.90)
    ax.set_xlabel("Epoch (1-indexed)")
    ax.set_ylabel("Patient-Avg Inner-Val Macro-4 Dice (All)")
    ax.set_title("B. Inner-Validation Macro-4 Trajectory\n(Best & Final Epoch Reported Separately)", fontweight="bold", fontsize=9.8)
    ax.grid(alpha=0.35, ls="--")
    ax.legend(fontsize=7.8, loc="lower right")

    # Panel C: Per-region trajectories
    ax = axes[2]
    for rname in ("WT", "RC", "ET", "NETC"):
        col = REGION_COLORS_V2[rname]
        b_v = [float(h["val_per_region_patient_avg_dice_all"][rname]) for h in bn_history]
        i_v = [float(h["val_per_region_patient_avg_dice_all"][rname]) for h in in_history]
        ax.plot(ep_bn, b_v, "--", color=col, lw=1.4, alpha=0.75, label=f"BN {rname}")
        ax.plot(ep_in, i_v, "-o", color=col, lw=2.0, ms=3.5, label=f"IN {rname}")
    ax.set_ylim(-0.02, 0.90)
    ax.set_xlabel("Epoch (1-indexed)")
    ax.set_ylabel("Patient-Avg Inner-Val Dice (All Scans)")
    ax.set_title("C. Per-Region Trajectories (Dashed=BN, Solid=IN)\n(Check Present-Ref Table for NETC)", fontweight="bold", fontsize=9.8)
    ax.grid(alpha=0.35, ls="--")
    ax.legend(fontsize=7.2, ncol=2, loc="upper left")

    fig.suptitle(
        "Milestone 3C — Controlled Fold 0 Normalization Comparison: BatchNorm3d vs InstanceNorm3d (Single-Seed Exploratory; Outer Test Locked)",
        fontsize=11.4,
        fontweight="bold",
        y=0.96,
    )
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


__all__ = [
    "M3A_VERIFIED_KAGGLE_DATA_DIR",
    "M3C_DEFAULT_LABEL",
    "M3C_DEFAULT_RUN_ID",
    "NORM_ABLATION_V2_VERSION",
    "assert_distinct_run_directories_v2",
    "build_fold0_instancenorm_config_v2",
    "build_predeclared_norm_comparison_v2",
    "demonstrate_batch_size_1_norm_equivalence_v2",
    "evaluate_ablation_run_diagnostics_v2",
    "load_saved_norm_comparison_v2",
    "plot_m3c_patient_and_fp_deltas_v2",
    "plot_norm_comparison_curves_v2",
    "plot_norm_matched_case_overlay_v2",
    "resolve_local_prediction_path_v2",
    "verify_normalization_experiment_parity_v2",
    "verify_recovered_m3a_m3c_identity_v2",
]
