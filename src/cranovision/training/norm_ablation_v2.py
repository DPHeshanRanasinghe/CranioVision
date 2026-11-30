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

import json
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import nibabel as nib
import numpy as np
import torch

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

    row_specs = (
        ("ROW 1: REFERENCE ANNOTATION (*-seg.nii)", views_ref, "#38BDF8"),
        (
            f"ROW 2: BATCHNORM3D (M3A BASELINE){'  |  ' + bn_summary_line if bn_summary_line else ''}",
            views_bn,
            "#FB7185",
        ),
        (
            f"ROW 3: INSTANCENORM3D (M3C CANDIDATE){'  |  ' + in_summary_line if in_summary_line else ''}",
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


__all__ = [
    "M3A_VERIFIED_KAGGLE_DATA_DIR",
    "M3C_DEFAULT_LABEL",
    "M3C_DEFAULT_RUN_ID",
    "NORM_ABLATION_V2_VERSION",
    "assert_distinct_run_directories_v2",
    "build_fold0_instancenorm_config_v2",
    "build_predeclared_norm_comparison_v2",
    "evaluate_ablation_run_diagnostics_v2",
    "plot_norm_comparison_curves_v2",
    "plot_norm_matched_case_overlay_v2",
    "verify_normalization_experiment_parity_v2",
]
