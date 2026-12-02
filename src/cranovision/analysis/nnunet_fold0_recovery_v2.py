"""
CranioVision — Evaluation-Only Recovery & Review Helpers for nnU-Net v2 Fold 0 Pilot.

Strictly evaluation-only (ZERO training, ZERO optimizer updates, ZERO extra inference
when ``checkpoint_best.pth`` and ``checkpoint_final.pth`` have identical weights):
  - Verifies recovered Kaggle artifacts under ``outputs/nnunet_fold0_kaggle_recovered/``
    (SHA-256 recovery manifest, frozen train-only plan hashes, Fold 0 ``splits_final.json``,
    and outer-test lock).
  - Verifies whether ``checkpoint_best.pth`` and ``checkpoint_final.pth`` have identical
    model weights tensor-by-tensor before deciding if additional inference is required.
  - Evaluates the 41 saved native-space predictions with CranioVision's exact
    ``evaluate_nnunet_native_predictions_v2`` (``metrics_v2``) and builds a transparent
    pipeline comparison against the current Attention U-Net development reference (M3E).
  - Renders training trajectories, region/NETC comparisons, patient-level bars, and
    deterministically selected 3-row matched native-space MRI overlays.
"""
from __future__ import annotations

import hashlib
import json
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
import torch

from ..data.labels_v2 import LABEL_DEFINITIONS_V2
from ..data.preprocessing_v2 import LABEL_DTYPE_V2
from ..training.nnunet_v2_fold0_pilot import (
    NNUNET_DATASET_NAME,
    NNUNET_PILOT_CONFIG,
    NNUNET_PILOT_TRAINER,
    build_nnunet_fold0_pilot_spec_v2,
    evaluate_nnunet_native_predictions_v2,
    load_fold0_manifest_partition_v2,
    verify_frozen_nnunet_plan_hashes_v2,
)
from .dataset_audit_viz import (
    BRATS_LABELS,
    _compose_5class_overlay,
    _draw_contours,
    _window_mri_volume,
    select_focus_slice_coords,
)

NNUNET_RECOVERY_REVIEW_VERSION = "cranovision_nnunet_fold0_recovery_v1.0.0"


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# ══════════════════════════════════════════════════════════════════════════════
# 1. RECOVERED ARTIFACT INTEGRITY & BEST-VS-FINAL WEIGHT IDENTITY CHECK
# ══════════════════════════════════════════════════════════════════════════════


def verify_nnunet_best_vs_final_weights_v2(fold0_results_dir: Path) -> Dict[str, Any]:
    """
    Compare ``checkpoint_best.pth`` and ``checkpoint_final.pth`` weights tensor-by-tensor
    to determine whether additional inference is needed.
    """
    fold0_results_dir = Path(fold0_results_dir)
    ck_best_p = fold0_results_dir / "checkpoint_best.pth"
    ck_final_p = fold0_results_dir / "checkpoint_final.pth"
    if not ck_best_p.is_file() or not ck_final_p.is_file():
        raise FileNotFoundError(f"Expected both checkpoint_best.pth and checkpoint_final.pth under {fold0_results_dir}")

    ck_b = torch.load(str(ck_best_p), map_location="cpu", weights_only=False)
    ck_f = torch.load(str(ck_final_p), map_location="cpu", weights_only=False)
    wb = ck_b["network_weights"]
    wf = ck_f["network_weights"]

    same_keys = list(wb.keys()) == list(wf.keys())
    n_diff = 0
    max_abs_diff = 0.0
    all_finite = True

    for k in wb:
        tb = wb[k]
        if not bool(torch.isfinite(tb).all().item()):
            all_finite = False
        if k not in wf:
            n_diff += 1
            continue
        tf = wf[k]
        if not bool(torch.isfinite(tf).all().item()):
            all_finite = False
        if not torch.equal(tb, tf):
            n_diff += 1
            d = float((tb.float() - tf.float()).abs().max().item())
            max_abs_diff = max(max_abs_diff, d)

    weights_identical = bool(same_keys and n_diff == 0 and all_finite)
    if not all_finite:
        raise RuntimeError("Non-finite weights detected in nnU-Net checkpoint!")

    return {
        "checkpoint_best_path": str(ck_best_p),
        "checkpoint_final_path": str(ck_final_p),
        "checkpoint_best_sha256": _sha256_file(ck_best_p),
        "checkpoint_final_sha256": _sha256_file(ck_final_p),
        "best_current_epoch": int(ck_b.get("current_epoch", -1)),
        "final_current_epoch": int(ck_f.get("current_epoch", -1)),
        "best_ema_fg_dice": float(ck_b.get("_best_ema", float("nan"))),
        "final_ema_fg_dice": float(ck_f.get("_best_ema", float("nan"))),
        "n_weight_tensors": len(wb),
        "same_weight_keys": same_keys,
        "n_differing_tensors": n_diff,
        "max_abs_weight_diff": max_abs_diff,
        "all_weights_finite": all_finite,
        "weights_identical": weights_identical,
        "additional_inference_required": not weights_identical,
        "decision_note": (
            "checkpoint_best.pth and checkpoint_final.pth have bit-identical network weights "
            "(epoch 50 achieved best EMA pseudo-Dice); the 41 saved native validation predictions "
            "represent BOTH best and final checkpoints — zero additional inference required."
            if weights_identical
            else "checkpoint_best.pth and checkpoint_final.pth weights differ; separate inference on checkpoint_best.pth is required."
        ),
    }


def extract_nnunet_training_history_v2(checkpoint_path: Path) -> Dict[str, Any]:
    """Extract exact epoch-by-epoch training history from nnU-Net's saved checkpoint logging dict."""
    ck = torch.load(str(checkpoint_path), map_location="cpu", weights_only=False)
    log = ck["logging"]
    n_ep = len(log["train_losses"])
    durations = [
        round(float(e - s), 2)
        for s, e in zip(log["epoch_start_timestamps"], log["epoch_end_timestamps"])
    ]
    rows: List[Dict[str, Any]] = []
    for i in range(n_ep):
        dpc = log["dice_per_class_or_region"][i]
        rows.append(
            {
                "epoch": i,
                "train_loss": float(log["train_losses"][i]),
                "val_loss": float(log["val_losses"][i]),
                "mean_fg_pseudo_dice": float(log["mean_fg_dice"][i]),
                "ema_fg_pseudo_dice": float(log["ema_fg_dice"][i]),
                "lr": float(log["lrs"][i]),
                "epoch_seconds": durations[i],
                "pseudo_dice_NETC": float(dpc[0]),
                "pseudo_dice_SNFH": float(dpc[1]),
                "pseudo_dice_ET": float(dpc[2]),
                "pseudo_dice_RC": float(dpc[3]),
            }
        )
    return {
        "n_epochs_completed": n_ep,
        "total_training_wall_seconds": round(float(sum(durations)), 2),
        "total_training_wall_hours": round(float(sum(durations)) / 3600.0, 3),
        "median_epoch_seconds": round(float(np.median(durations)), 2) if durations else 0.0,
        "best_ema_fg_pseudo_dice": float(ck.get("_best_ema", max(r["ema_fg_pseudo_dice"] for r in rows))),
        "best_ema_epoch_index": int(np.argmax([r["ema_fg_pseudo_dice"] for r in rows])),
        "epochs": rows,
    }


def verify_nnunet_recovered_artifacts_v2(
    *,
    recovered_root: Path,
    manifest_path: Path,
) -> Dict[str, Any]:
    """
    Verify all SHA-256 hashes in ``recovery_verification.json``, frozen train-only
    plan hashes, exact Fold 0 ``splits_final.json``, checkpoint weight identity,
    and outer-test lock. Strictly read-only.
    """
    recovered_root = Path(recovered_root)
    rv_path = recovered_root / "recovery_verification.json"
    rv = json.loads(rv_path.read_text(encoding="utf-8"))

    n_verified = 0
    for entry in rv["files"]:
        fp = recovered_root / entry["path"].replace("\\", "/")
        if not fp.is_file():
            raise FileNotFoundError(f"Missing recovered file: {fp}")
        if fp.stat().st_size != int(entry["bytes"]):
            raise RuntimeError(f"Byte mismatch on {fp}: {fp.stat().st_size} != {entry['bytes']}")
        actual_sha = _sha256_file(fp)
        if actual_sha != entry["sha256"]:
            raise RuntimeError(f"SHA-256 mismatch on {fp}: {actual_sha} != {entry['sha256']}")
        n_verified += 1

    pilot_root = recovered_root / "outputs" / "nnunet_v2_fold0_pilot"
    pp_ds = pilot_root / "nnUNet_preprocessed" / NNUNET_DATASET_NAME
    res_fold0 = (
        pilot_root
        / "nnUNet_results"
        / NNUNET_DATASET_NAME
        / f"{NNUNET_PILOT_TRAINER}__nnUNetPlans__{NNUNET_PILOT_CONFIG}"
        / "fold_0"
    )

    # Verify frozen train-only plan hashes (resolving Kaggle paths to local recovered paths)
    frozen_raw = json.loads((pp_ds / "cranovision_frozen_train_plan_hashes.json").read_text(encoding="utf-8"))
    frozen_local = {
        **frozen_raw,
        "dataset_fingerprint_path": str(pp_ds / "dataset_fingerprint.json"),
        "plans_path": str(pp_ds / "nnUNetPlans.json"),
    }
    frozen_check = verify_frozen_nnunet_plan_hashes_v2(frozen_local)

    # Verify splits_final.json matches Fold 0 manifest exactly with 0 outer-test overlap
    fold0 = load_fold0_manifest_partition_v2(manifest_path)
    splits_obj = json.loads((pp_ds / "splits_final.json").read_text(encoding="utf-8"))
    assert len(splits_obj) == 1
    assert sorted(splits_obj[0]["train"]) == sorted(fold0["train_cases"])
    assert sorted(splits_obj[0]["val"]) == sorted(fold0["val_cases"])
    assert len((set(splits_obj[0]["train"]) | set(splits_obj[0]["val"])) & set(fold0["test_cases_locked"])) == 0

    # Verify checkpoint best vs final weight identity
    weight_check = verify_nnunet_best_vs_final_weights_v2(res_fold0)

    # Verify 41 saved validation predictions match Fold 0 inner val exactly
    val_pred_dir = res_fold0 / "validation"
    pred_ids = sorted(p.stem for p in val_pred_dir.glob("*.nii"))
    assert pred_ids == sorted(fold0["val_cases"])

    return {
        "review_version": NNUNET_RECOVERY_REVIEW_VERSION,
        "source_kernel": rv["kernel"],
        "n_recovered_files_verified": n_verified,
        "n_recovered_files_expected": len(rv["files"]),
        "frozen_plan_check": frozen_check,
        "n_fingerprinted_train_cases": int(frozen_raw["n_fingerprinted_shapes"]),
        "splits_final_exact_fold0_match": True,
        "outer_test_locked": True,
        "n_saved_val_predictions": len(pred_ids),
        "weight_identity_check": weight_check,
        "all_checks_passed": True,
    }


# ══════════════════════════════════════════════════════════════════════════════
# 2. EVALUATION-ONLY RECOVERY & PIPELINE COMPARISON VS. M3E REFERENCE
# ══════════════════════════════════════════════════════════════════════════════


def build_nnunet_vs_m3e_recovery_summary_v2(
    *,
    recovered_root: Path,
    m3e_run_dir: Path,
    raw_data_dir: Path,
    manifest_path: Path,
    n_bootstrap: int = 2000,
) -> Dict[str, Any]:
    """
    Run strict evaluation-only ``metrics_v2`` scoring on the 41 saved native
    nnU-Net v2 predictions and build a transparent pipeline comparison against
    the current Attention U-Net development reference (M3E best).
    """
    recovered_root = Path(recovered_root)
    m3e_run_dir = Path(m3e_run_dir)
    pilot_root = recovered_root / "outputs" / "nnunet_v2_fold0_pilot"
    res_fold0 = (
        pilot_root
        / "nnUNet_results"
        / NNUNET_DATASET_NAME
        / f"{NNUNET_PILOT_TRAINER}__nnUNetPlans__{NNUNET_PILOT_CONFIG}"
        / "fold_0"
    )
    pred_dir = res_fold0 / "validation"

    fold0 = load_fold0_manifest_partition_v2(manifest_path)
    weight_check = verify_nnunet_best_vs_final_weights_v2(res_fold0)
    history = extract_nnunet_training_history_v2(res_fold0 / "checkpoint_final.pth")
    preflight = json.loads((pilot_root / "t4_preflight_probe.json").read_text(encoding="utf-8"))
    pilot_spec = build_nnunet_fold0_pilot_spec_v2(fold0=fold0)

    ck_label = (
        "nnunetv2_3d_fullres_50ep_best_eq_final"
        if weight_check["weights_identical"]
        else "nnunetv2_3d_fullres_50ep_final"
    )
    nnunet_eval = evaluate_nnunet_native_predictions_v2(
        pred_dir=pred_dir,
        raw_data_dir=raw_data_dir,
        fold0=fold0,
        checkpoint_label=ck_label,
        n_bootstrap=n_bootstrap,
    )

    # Load M3E best diagnostics for side-by-side pipeline comparison
    m3e_diag = json.loads((m3e_run_dir / "m3e_instancenorm_cew5_50ep_diagnostics.json").read_text(encoding="utf-8"))
    m3e_best_blk = m3e_diag["best_checkpoint"]
    m3e_best_cases = {c["case_id"]: c for c in m3e_diag["best_case_diagnostics"]}
    m3e_best_z4 = {r["case_id"]: int(r["all_four_zero_pred_voxels"]) for r in m3e_diag["best_all_four_zero_per_scan"]}

    # Index per-scan comparison (all 41 inner-validation scans)
    nnu_cases_by_id = {c["case_id"]: c for c in nnunet_eval["per_case_results"]}
    scan_index: Dict[str, Dict[str, Any]] = {}
    pt_m3e_all: Dict[str, List[float]] = defaultdict(list)
    pt_m3e_pres: Dict[str, List[float]] = defaultdict(list)
    pt_nnu_all: Dict[str, List[float]] = defaultdict(list)
    pt_nnu_pres: Dict[str, List[float]] = defaultdict(list)

    for cid in sorted(fold0["val_cases"]):
        mc = m3e_best_cases[cid]
        nc = nnu_cases_by_id[cid]
        pid = fold0["case_to_patient"][cid]

        # Resolve M3E local prediction path
        m3e_pred_p = m3e_run_dir / "post_eval" / "best_checkpoint" / "predictions" / f"{cid}_pred_native.nii.gz"
        assert m3e_pred_p.is_file(), f"Missing M3E local pred: {m3e_pred_p}"
        nnu_pred_p = pred_dir / f"{cid}.nii"
        assert nnu_pred_p.is_file(), f"Missing nnU-Net pred: {nnu_pred_p}"

        nnu_regions = {**nc["primary_regions"], **nc["auxiliary_regions"]}
        nnu_m4_all = float(nc["primary_macro_4"]["dice_all"])
        nnu_m4_pres = float(nc["primary_macro_4"]["dice_present_ref"])
        m3e_m4_all = float(mc["primary_macro_4_dice_all"])
        m3e_m4_pres = float(mc["primary_macro_4_dice_present_ref"])

        pt_m3e_all[pid].append(m3e_m4_all)
        pt_m3e_pres[pid].append(m3e_m4_pres)
        pt_nnu_all[pid].append(nnu_m4_all)
        pt_nnu_pres[pid].append(nnu_m4_pres)

        scan_index[cid] = {
            "case_id": cid,
            "patient_id": pid,
            "native_shape": mc["native_shape"],
            "spacing_mm": mc["spacing_mm"],
            "axcodes": mc["axcodes"],
            "m3e_best": {
                "local_pred_nifti_path": str(m3e_pred_p),
                "macro_4_dice_all": m3e_m4_all,
                "macro_4_dice_present_ref": m3e_m4_pres,
                "all_four_zero_fg_voxels": m3e_best_z4[cid],
                "regions": {
                    r: {
                        "state": mc["regions"][r]["state"],
                        "dice": float(mc["regions"][r]["dice"]),
                        "ref_voxels": int(mc["regions"][r]["ref_voxels"]),
                        "pred_voxels": int(mc["regions"][r]["pred_voxels"]),
                        "intersection_voxels": int(mc["regions"][r]["intersection_voxels"]),
                        "fp_voxels": int(mc["regions"][r]["fp_voxels"]),
                        "fn_voxels": int(mc["regions"][r]["fn_voxels"]),
                    }
                    for r in ("ET", "TC", "WT", "RC", "NETC", "SNFH")
                },
            },
            "nnunet_50ep": {
                "local_pred_nifti_path": str(nnu_pred_p),
                "macro_4_dice_all": nnu_m4_all,
                "macro_4_dice_present_ref": nnu_m4_pres,
                "regions": {
                    r: {
                        "state": nnu_regions[r]["state"],
                        "dice": float(nnu_regions[r]["dice"]),
                        "ref_voxels": int(nnu_regions[r]["ref_voxels"]),
                        "pred_voxels": int(nnu_regions[r]["pred_voxels"]),
                        "intersection_voxels": int(nnu_regions[r]["intersection_voxels"]),
                        "fp_voxels": int(nnu_regions[r]["fp_voxels"]),
                        "fn_voxels": int(nnu_regions[r]["fn_voxels"]),
                    }
                    for r in ("ET", "TC", "WT", "RC", "NETC", "SNFH")
                },
            },
        }

    patient_comparison: List[Dict[str, Any]] = []
    for pid in sorted(fold0["val_patients"]):
        e_all = float(np.mean(pt_m3e_all[pid]))
        e_pres = float(np.mean(pt_m3e_pres[pid]))
        n_all = float(np.mean(pt_nnu_all[pid]))
        n_pres = float(np.mean(pt_nnu_pres[pid]))
        patient_comparison.append(
            {
                "patient_id": pid,
                "n_scans": len(pt_nnu_all[pid]),
                "m3e_best_macro4_all": round(e_all, 6),
                "nnunet_50ep_macro4_all": round(n_all, 6),
                "delta_macro4_all": round(n_all - e_all, 6),
                "m3e_best_macro4_pres": round(e_pres, 6),
                "nnunet_50ep_macro4_pres": round(n_pres, 6),
                "delta_macro4_pres": round(n_pres - e_pres, 6),
            }
        )

    # Region-level comparison rows (shared metrics_v2) — including defined-only HD95 counts + penalized HD95
    m3e_per_reg = m3e_best_blk["per_region"]
    nnu_cm = nnunet_eval["cohort_metrics_v2"]
    nnu_cases = nnunet_eval["per_case_results"]
    m3e_cases = m3e_diag["best_case_diagnostics"]
    region_comparison: List[Dict[str, Any]] = []
    for grp, rlist in (("primary_regions", ("ET", "TC", "WT", "RC")), ("auxiliary_regions", ("NETC", "SNFH"))):
        for r in rlist:
            m_pres = float(m3e_per_reg[r]["patient_avg_dice_present_ref"])
            n_pres = float(nnu_cm[grp][r]["dice_present_ref"]["patient_averaged"]["mean"])
            m_all = float(m3e_per_reg[r]["patient_avg_dice_all"])
            n_all = float(nnu_cm[grp][r]["dice_all"]["patient_averaged"]["mean"])
            m_hd = m3e_per_reg[r]["patient_avg_hd95_defined_mm"]
            n_hd = nnu_cm[grp][r]["hd95_defined_mm"]["patient_averaged"]["mean"]

            m_def_scans = [c for c in m3e_cases if c["regions"][r]["hd95_defined"]]
            m_def_pts = {c["patient_id"] for c in m_def_scans}
            n_def_scans = [c for c in nnu_cases if c[grp][r]["hd95_defined"]]
            n_def_pts = {c["patient_id"] for c in n_def_scans}

            m_pen_by_pt: Dict[str, List[float]] = defaultdict(list)
            for c in m3e_cases:
                m_pen_by_pt[c["patient_id"]].append(float(c["regions"][r]["hd95_penalized_mm"]))
            m_hd_pen = float(np.mean([np.mean(v) for v in m_pen_by_pt.values()]))
            n_hd_pen = float(nnu_cm[grp][r]["hd95_penalized_mm"]["patient_averaged"]["mean"])

            m_st = m3e_per_reg[r]["empty_reference_strata"]
            n_st = nnu_cm[grp][r]["state_counts"]
            region_comparison.append(
                {
                    "region": r,
                    "group": "primary" if grp == "primary_regions" else "auxiliary",
                    "m3e_best_present_dice": round(m_pres, 4),
                    "nnunet_50ep_present_dice": round(n_pres, 4),
                    "delta_present_dice": round(n_pres - m_pres, 4),
                    "m3e_best_all_dice": round(m_all, 4),
                    "nnunet_50ep_all_dice": round(n_all, 4),
                    "delta_all_dice": round(n_all - m_all, 4),
                    "m3e_best_hd95_defined_mm": round(float(m_hd), 2) if m_hd is not None else None,
                    "m3e_best_hd95_defined_n_scans": len(m_def_scans),
                    "m3e_best_hd95_defined_n_patients": len(m_def_pts),
                    "m3e_best_hd95_penalized_mm": round(m_hd_pen, 2),
                    "m3e_best_empty_pred_fn_scans": int(m_st["false_negative_empty_pred"]),
                    "m3e_best_empty_ref_fp_scans": int(m_st["false_positive_empty_ref"]),
                    "nnunet_50ep_hd95_defined_mm": round(float(n_hd), 2) if n_hd is not None else None,
                    "nnunet_50ep_hd95_defined_n_scans": len(n_def_scans),
                    "nnunet_50ep_hd95_defined_n_patients": len(n_def_pts),
                    "nnunet_50ep_hd95_penalized_mm": round(n_hd_pen, 2),
                    "nnunet_50ep_empty_pred_fn_scans": int(n_st["false_negative_empty_pred"]),
                    "nnunet_50ep_empty_ref_fp_scans": int(n_st["false_positive_empty_ref"]),
                }
            )

    # M3E within-scan NETC FP & overlap (computed cleanly across all 17 NETC-present scans)
    m3e_netc_present = [s for s in scan_index.values() if s["m3e_best"]["regions"]["NETC"]["ref_voxels"] > 0]
    m3e_netc_overlap_scans = sum(1 for s in m3e_netc_present if s["m3e_best"]["regions"]["NETC"]["intersection_voxels"] > 0)
    m3e_netc_disjoint_scans = sum(
        1 for s in m3e_netc_present
        if s["m3e_best"]["regions"]["NETC"]["intersection_voxels"] == 0 and s["m3e_best"]["regions"]["NETC"]["pred_voxels"] > 0
    )
    m3e_netc_missed_scans = sum(1 for s in m3e_netc_present if s["m3e_best"]["regions"]["NETC"]["pred_voxels"] == 0)
    m3e_netc_within_fp = sum(s["m3e_best"]["regions"]["NETC"]["fp_voxels"] for s in m3e_netc_present)
    m3e_netc_tp = sum(s["m3e_best"]["regions"]["NETC"]["intersection_voxels"] for s in m3e_netc_present)
    m3e_netc_absent_fp_scans = sum(
        1 for s in scan_index.values()
        if s["m3e_best"]["regions"]["NETC"]["ref_voxels"] == 0 and s["m3e_best"]["regions"]["NETC"]["pred_voxels"] > 0
    )
    m3e_netc_absent_fp = sum(
        s["m3e_best"]["regions"]["NETC"]["pred_voxels"]
        for s in scan_index.values()
        if s["m3e_best"]["regions"]["NETC"]["ref_voxels"] == 0
    )

    m3e_m4_all_mean = float(m3e_best_blk["primary_macro_4"]["patient_avg_dice_all"])
    m3e_m4_pres_mean = float(m3e_best_blk["primary_macro_4"]["patient_avg_dice_present_ref"])
    nnu_m4_all_mean = float(nnu_cm["primary_macro_4"]["dice_all"]["patient_averaged"]["mean"])
    nnu_m4_pres_mean = float(nnu_cm["primary_macro_4"]["dice_present_ref"]["patient_averaged"]["mean"])

    return {
        "review_version": NNUNET_RECOVERY_REVIEW_VERSION,
        "comparison_framing": "PIPELINE_COMPARISON_REDUCED_BUDGET_DEVELOPMENT_PILOT",
        "outer_test_locked": True,
        "no_training_or_optimizer_updates": True,
        "weight_identity_check": weight_check,
        "t4_preflight": preflight,
        "training_history": history,
        "pipeline_disclosures": pilot_spec["pipeline_comparison_disclosures"],
        "headline_comparison": {
            "m3e_best_epoch_1based": int(m3e_diag["best_epoch"]) + 1,
            "m3e_best_optimizer_updates": (int(m3e_diag["best_epoch"]) + 1) * len(fold0["train_cases"]),
            "m3e_completed_epochs": int(m3e_diag["epochs_completed"]),
            "m3e_completed_optimizer_updates": int(m3e_diag["epochs_completed"]) * len(fold0["train_cases"]),
            "nnunet_50ep_optimizer_updates": int(history["n_epochs_completed"]) * 250,
            "m3e_best_macro4_all": round(m3e_m4_all_mean, 6),
            "nnunet_50ep_macro4_all": round(nnu_m4_all_mean, 6),
            "delta_macro4_all": round(nnu_m4_all_mean - m3e_m4_all_mean, 6),
            "nnunet_50ep_macro4_all_ci95": [
                round(float(nnu_cm["primary_macro_4"]["dice_all"]["patient_averaged"]["ci_low"]), 4),
                round(float(nnu_cm["primary_macro_4"]["dice_all"]["patient_averaged"]["ci_high"]), 4),
            ],
            "m3e_best_macro4_present_ref": round(m3e_m4_pres_mean, 6),
            "nnunet_50ep_macro4_present_ref": round(nnu_m4_pres_mean, 6),
            "delta_macro4_present_ref": round(nnu_m4_pres_mean - m3e_m4_pres_mean, 6),
            "nnunet_50ep_macro4_present_ref_ci95": [
                round(float(nnu_cm["primary_macro_4"]["dice_present_ref"]["patient_averaged"]["ci_low"]), 4),
                round(float(nnu_cm["primary_macro_4"]["dice_present_ref"]["patient_averaged"]["ci_high"]), 4),
            ],
            "m3e_best_macro4_hd95_defined_mm": round(float(m3e_best_blk["primary_macro_4"]["patient_avg_hd95_defined_mm"]), 2),
            "nnunet_50ep_macro4_hd95_defined_mm": round(float(nnu_cm["primary_macro_4"]["hd95_defined_mm"]["patient_averaged"]["mean"]), 2),
            "m3e_best_macro4_hd95_penalized_mm": round(float(m3e_best_blk["primary_macro_4"]["patient_avg_hd95_penalized_mm"]), 2),
            "nnunet_50ep_macro4_hd95_penalized_mm": round(float(nnu_cm["primary_macro_4"]["hd95_penalized_mm"]["patient_averaged"]["mean"]), 2),
            "patients_improved": sum(1 for p in patient_comparison if p["delta_macro4_all"] > 0),
            "patients_total": len(patient_comparison),
        },
        "region_comparison": region_comparison,
        "netc_comparison": {
            "m3e_best": {
                "present_ref_dice": round(float(m3e_per_reg["NETC"]["patient_avg_dice_present_ref"]), 4),
                "n_present_ref_scans": len(m3e_netc_present),
                "n_nonzero_spatial_overlap_scans": int(m3e_netc_overlap_scans),
                "n_disjoint_both_present_scans": int(m3e_netc_disjoint_scans),
                "n_missed_empty_pred_scans": int(m3e_netc_missed_scans),
                "total_overlap_tp_voxels": int(m3e_netc_tp),
                "total_within_scan_fp_voxels": int(m3e_netc_within_fp),
                "n_absent_ref_fp_scans": int(m3e_netc_absent_fp_scans),
                "total_absent_ref_fp_voxels": int(m3e_netc_absent_fp),
            },
            "nnunet_50ep": {
                "present_ref_dice": round(float(nnu_cm["auxiliary_regions"]["NETC"]["dice_present_ref"]["patient_averaged"]["mean"]), 4),
                **nnunet_eval["netc_overlap_and_fp_diagnostics"],
            },
        },
        "empty_ref_fp_comparison": {
            "m3e_best": {
                "NETC": int(m3e_netc_absent_fp),
                "ET": int(m3e_per_reg["ET"]["empty_reference_strata"]["total_fp_voxels_on_empty_ref"]),
                "RC": int(m3e_per_reg["RC"]["empty_reference_strata"]["total_fp_voxels_on_empty_ref"]),
                "all_four_zero_mri_fg": int(sum(m3e_best_z4.values())),
            },
            "nnunet_50ep": {
                "NETC": int(nnunet_eval["netc_overlap_and_fp_diagnostics"]["total_absent_ref_fp_voxels"]),
                **nnunet_eval["other_empty_ref_fp_voxels"],
            },
        },
        "patient_comparison": patient_comparison,
        "nnunet_metrics_v2": nnunet_eval,
        "scan_index": scan_index,
    }


# ══════════════════════════════════════════════════════════════════════════════
# 3. DETERMINISTIC EXAMPLE SELECTION & VISUALIZATIONS
# ══════════════════════════════════════════════════════════════════════════════


def select_nnunet_review_examples_v2(summary: Mapping[str, Any]) -> List[Dict[str, Any]]:
    """Deterministically select 4 Fold 0 inner-validation cases for matched 3-row MRI overlays."""
    scans = list(summary["scan_index"].values())
    patients = list(summary["patient_comparison"])

    # 1. Largest NETC gain (NETC-present scan with largest nnU-Net - M3E NETC Dice gain)
    netc_pres = [s for s in scans if s["nnunet_50ep"]["regions"]["NETC"]["ref_voxels"] > 0]
    ex_netc_gain = sorted(
        netc_pres,
        key=lambda s: (
            -(s["nnunet_50ep"]["regions"]["NETC"]["dice"] - s["m3e_best"]["regions"]["NETC"]["dice"]),
            -s["nnunet_50ep"]["regions"]["NETC"]["intersection_voxels"],
            s["case_id"],
        ),
    )[0]

    # 2. Remaining NETC challenge (NETC-present scan with lowest nnU-Net NETC Dice, tie-break largest ref NETC)
    ex_netc_hard = sorted(
        [s for s in netc_pres if s["case_id"] != ex_netc_gain["case_id"]],
        key=lambda s: (
            s["nnunet_50ep"]["regions"]["NETC"]["dice"],
            -s["nnunet_50ep"]["regions"]["NETC"]["ref_voxels"],
            s["case_id"],
        ),
    )[0]

    # 3. Largest patient gain (best-improved scan inside most-improved patient)
    best_pt = sorted(patients, key=lambda p: (-p["delta_macro4_all"], p["patient_id"]))[0]
    ex_pt_gain = sorted(
        [s for s in scans if s["patient_id"] == best_pt["patient_id"]],
        key=lambda s: (
            -(s["nnunet_50ep"]["macro_4_dice_all"] - s["m3e_best"]["macro_4_dice_all"]),
            s["case_id"],
        ),
    )[0]

    # 4. Worst scan delta (most negative or smallest nnU-Net - M3E Macro-4 All delta)
    ex_worst = sorted(
        [s for s in scans if s["case_id"] not in {ex_netc_gain["case_id"], ex_netc_hard["case_id"], ex_pt_gain["case_id"]}],
        key=lambda s: (
            s["nnunet_50ep"]["macro_4_dice_all"] - s["m3e_best"]["macro_4_dice_all"],
            s["case_id"],
        ),
    )[0]

    def _nr(s: Mapping[str, Any], key: str) -> Mapping[str, Any]:
        return s[key]["regions"]["NETC"]

    return [
        {
            "category": "largest_netc_gain",
            "case_id": ex_netc_gain["case_id"],
            "patient_id": ex_netc_gain["patient_id"],
            "focus_label": 1,
            "selection_rule": "Largest nnU-Net 50ep minus M3E best NETC Dice gain among NETC-present validation scans.",
            "plain_language_summary": (
                f"NETC ref={_nr(ex_netc_gain, 'nnunet_50ep')['ref_voxels']:,}v: M3E best had Dice "
                f"{_nr(ex_netc_gain, 'm3e_best')['dice']:.3f} ({_nr(ex_netc_gain, 'm3e_best')['intersection_voxels']:,} TP), "
                f"whereas nnU-Net 50ep reached Dice {_nr(ex_netc_gain, 'nnunet_50ep')['dice']:.3f} "
                f"({_nr(ex_netc_gain, 'nnunet_50ep')['intersection_voxels']:,} TP)."
            ),
        },
        {
            "category": "remaining_netc_challenge",
            "case_id": ex_netc_hard["case_id"],
            "patient_id": ex_netc_hard["patient_id"],
            "focus_label": 1,
            "selection_rule": "Lowest nnU-Net 50ep NETC Dice among remaining NETC-present scans (tie-break: largest NETC ref).",
            "plain_language_summary": (
                f"Challenging NETC ref={_nr(ex_netc_hard, 'nnunet_50ep')['ref_voxels']:,}v: "
                f"nnU-Net 50ep scored Dice {_nr(ex_netc_hard, 'nnunet_50ep')['dice']:.3f} "
                f"({_nr(ex_netc_hard, 'nnunet_50ep')['intersection_voxels']:,} TP / {_nr(ex_netc_hard, 'nnunet_50ep')['pred_voxels']:,} pred) "
                f"vs M3E best Dice {_nr(ex_netc_hard, 'm3e_best')['dice']:.3f}."
            ),
        },
        {
            "category": "largest_patient_gain",
            "case_id": ex_pt_gain["case_id"],
            "patient_id": ex_pt_gain["patient_id"],
            "focus_label": None,
            "selection_rule": f"Best-improved scan inside most-improved patient ({best_pt['patient_id']}: {best_pt['delta_macro4_all']:+.4f} Macro-4 All).",
            "plain_language_summary": (
                f"Patient {best_pt['patient_id']} gained {best_pt['delta_macro4_all']:+.4f} Macro-4 All; "
                f"on this scan Macro-4 All rose from {ex_pt_gain['m3e_best']['macro_4_dice_all']:.3f} (M3E best) "
                f"to {ex_pt_gain['nnunet_50ep']['macro_4_dice_all']:.3f} (nnU-Net 50ep)."
            ),
        },
        {
            "category": "worst_scan_delta",
            "case_id": ex_worst["case_id"],
            "patient_id": ex_worst["patient_id"],
            "focus_label": None,
            "selection_rule": "Most negative (or smallest) nnU-Net 50ep minus M3E best Macro-4 All delta among remaining validation scans.",
            "plain_language_summary": (
                f"Macro-4 All moved from {ex_worst['m3e_best']['macro_4_dice_all']:.3f} (M3E best) to "
                f"{ex_worst['nnunet_50ep']['macro_4_dice_all']:.3f} (nnU-Net 50ep; "
                f"delta={ex_worst['nnunet_50ep']['macro_4_dice_all'] - ex_worst['m3e_best']['macro_4_dice_all']:+.3f})."
            ),
        },
    ]


def plot_nnunet_50ep_training_curves_v2(summary: Mapping[str, Any], *, output_path: Path) -> str:
    """Render 3-panel training trajectory for the recovered 50-epoch nnU-Net v2 Fold 0 pilot."""
    hist = summary["training_history"]["epochs"]
    ep = [r["epoch"] + 1 for r in hist]

    fig, axes = plt.subplots(1, 3, figsize=(16.8, 5.2), dpi=160, facecolor="#0F172A")
    fig.subplots_adjust(left=0.055, right=0.935, top=0.79, bottom=0.14, wspace=0.25)

    # Panel A: Train & Val Loss
    ax = axes[0]
    ax.set_facecolor("#1E293B")
    ax.plot(ep, [r["train_loss"] for r in hist], color="#38BDF8", linewidth=1.8, label="Train Dice+CE loss")
    ax.plot(ep, [r["val_loss"] for r in hist], color="#FB7185", linewidth=1.6, label="Online Val patch loss")
    ax.set_title("A. nnU-Net 50-Epoch Loss Trajectory", color="#F8FAFC", fontsize=10.0, fontweight="bold", pad=8)
    ax.set_xlabel("Epoch (1..50; 250 iter/ep = 12,500 updates)", color="#CBD5E1", fontsize=8.6)
    ax.set_ylabel("Deep-Supervision Dice+CE Loss", color="#CBD5E1", fontsize=8.8)
    ax.tick_params(colors="#CBD5E1", labelsize=8.2)
    ax.grid(True, color="#334155", alpha=0.55)
    leg = ax.legend(loc="upper right", frameon=True, facecolor="#0F172A", edgecolor="#475569", fontsize=8.0)
    for t in leg.get_texts():
        t.set_color("#F8FAFC")
    for sp in ax.spines.values():
        sp.set_edgecolor("#475569")

    # Panel B: Online EMA & Per-Class Pseudo-Dice
    ax2 = axes[1]
    ax2.set_facecolor("#1E293B")
    ax2.plot(ep, [r["ema_fg_pseudo_dice"] for r in hist], color="#34D399", linewidth=2.2, label=f"EMA FG Pseudo-Dice (max={summary['training_history']['best_ema_fg_pseudo_dice']:.3f})")
    ax2.plot(ep, [r["pseudo_dice_NETC"] for r in hist], color=BRATS_LABELS[1]["hex"], linewidth=1.0, alpha=0.75, label="NETC (online patch)")
    ax2.plot(ep, [r["pseudo_dice_SNFH"] for r in hist], color=BRATS_LABELS[2]["hex"], linewidth=1.0, alpha=0.75, label="SNFH (online patch)")
    ax2.plot(ep, [r["pseudo_dice_ET"] for r in hist], color=BRATS_LABELS[3]["hex"], linewidth=1.0, alpha=0.75, label="ET (online patch)")
    ax2.plot(ep, [r["pseudo_dice_RC"] for r in hist], color=BRATS_LABELS[4]["hex"], linewidth=1.0, alpha=0.75, label="RC (online patch)")
    ax2.set_title("B. Online Patch Pseudo-Dice (Best == Final @ Ep 50)", color="#F8FAFC", fontsize=10.0, fontweight="bold", pad=8)
    ax2.set_xlabel("Epoch (1..50)", color="#CBD5E1", fontsize=8.6)
    ax2.set_ylabel("Online Patch Pseudo-Dice", color="#CBD5E1", fontsize=8.8)
    ax2.set_ylim(0.0, 1.0)
    ax2.tick_params(colors="#CBD5E1", labelsize=8.2)
    ax2.grid(True, color="#334155", alpha=0.55)
    leg2 = ax2.legend(loc="lower right", frameon=True, facecolor="#0F172A", edgecolor="#475569", fontsize=7.5)
    for t in leg2.get_texts():
        t.set_color("#F8FAFC")
    for sp in ax2.spines.values():
        sp.set_edgecolor("#475569")

    # Panel C: PolyLR & Epoch Duration
    ax3 = axes[2]
    ax3.set_facecolor("#1E293B")
    l1 = ax3.plot(ep, [r["epoch_seconds"] for r in hist], color="#F59E0B", linewidth=1.6, label=f"Epoch time (med={summary['training_history']['median_epoch_seconds']:.0f}s)")
    ax3.set_xlabel("Epoch (1..50)", color="#CBD5E1", fontsize=8.6)
    ax3.set_ylabel("Epoch Duration (s)", color="#F59E0B", fontsize=8.8)
    ax3.tick_params(axis="x", colors="#CBD5E1", labelsize=8.2)
    ax3.tick_params(axis="y", colors="#F59E0B", labelsize=8.2)
    ax3.grid(True, color="#334155", alpha=0.55)
    ax3_r = ax3.twinx()
    l2 = ax3_r.plot(ep, [r["lr"] for r in hist], color="#A855F7", linestyle="--", linewidth=1.6, label="PolyLR (0.01 -> ~0)")
    ax3_r.set_ylabel("Learning Rate", color="#C084FC", fontsize=8.8)
    ax3_r.tick_params(axis="y", colors="#C084FC", labelsize=8.2)
    ax3.set_title(f"C. T4 Timing ({summary['training_history']['total_training_wall_hours']:.2f} h Total) & PolyLR", color="#F8FAFC", fontsize=10.0, fontweight="bold", pad=8)
    lines = l1 + l2
    leg3 = ax3.legend(lines, [l.get_label() for l in lines], loc="center right", frameon=True, facecolor="#0F172A", edgecolor="#475569", fontsize=7.8)
    for t in leg3.get_texts():
        t.set_color("#F8FAFC")
    for sp in ax3.spines.values():
        sp.set_edgecolor("#475569")
    for sp in ax3_r.spines.values():
        sp.set_edgecolor("#475569")

    fig.text(
        0.5,
        0.955,
        "nnU-Net v2 Fold 0 (3d_fullres, 50-Epoch Reduced-Budget Pilot) — Recovered Kaggle T4 Trajectory",
        ha="center",
        va="top",
        color="#FFFFFF",
        fontsize=11.8,
        fontweight="bold",
    )
    fig.text(
        0.5,
        0.892,
        "Note: Online EMA pseudo-Dice climbed monotonically to epoch 50 (best == final weights); standard nnU-Net runs 1,000 epochs.",
        ha="center",
        va="top",
        color="#CBD5E1",
        fontsize=8.6,
    )
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=160, facecolor="#0F172A")
    plt.close(fig)
    return str(output_path)


def plot_nnunet_vs_m3e_region_and_netc_v2(summary: Mapping[str, Any], *, output_path: Path) -> str:
    """Render 2-panel pipeline comparison: Per-Region Present-Ref Dice and NETC TP/FP decomposition."""
    rc = summary["region_comparison"]
    nc = summary["netc_comparison"]

    fig, axes = plt.subplots(1, 2, figsize=(15.6, 5.8), dpi=160, facecolor="#0F172A")
    fig.subplots_adjust(left=0.055, right=0.975, top=0.79, bottom=0.15, wspace=0.22)

    # Panel A: Per-region Present-Ref Dice
    ax = axes[0]
    ax.set_facecolor("#1E293B")
    regs = [r["region"] for r in rc]
    x = np.arange(len(regs))
    w = 0.34
    v_m3e = [r["m3e_best_present_dice"] for r in rc]
    v_nnu = [r["nnunet_50ep_present_dice"] for r in rc]
    ax.bar(x - w / 2, v_m3e, width=w, color="#64748B", label="M3E best (Attn U-Net, CE x5, ep 17 / 2,006 upd)")
    ax.bar(x + w / 2, v_nnu, width=w, color="#34D399", label="nnU-Net v2 50ep (3d_fullres, best==final, 12,500 upd)")
    for i, r in enumerate(rc):
        top = max(v_m3e[i], v_nnu[i])
        d = r["delta_present_dice"]
        col = "#34D399" if d >= 0 else "#FB7185"
        ax.text(x[i], top + 0.02, f"{d:+.3f}", ha="center", va="bottom", color=col, fontsize=8.0, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(regs, color="#CBD5E1", fontsize=9.0, fontweight="bold")
    ax.set_ylabel("Patient-Averaged Present-Ref Dice", color="#CBD5E1", fontsize=9.0)
    ax.set_ylim(0.0, 1.18)
    ax.set_title("A. Per-Region Present-Ref Dice (Shared metrics_v2)", color="#F8FAFC", fontsize=10.2, fontweight="bold", pad=8)
    leg_a = ax.legend(loc="upper left", frameon=True, facecolor="#0F172A", edgecolor="#475569", fontsize=7.6)
    for t in leg_a.get_texts():
        t.set_color("#F8FAFC")
    ax.tick_params(colors="#CBD5E1", labelsize=8.4)
    ax.grid(True, axis="y", color="#334155", alpha=0.55)
    for sp in ax.spines.values():
        sp.set_edgecolor("#475569")

    # Panel B: NETC Voxel Split (TP vs Within-Scan FP vs Absent-Scan FP)
    ax2 = axes[1]
    ax2.set_facecolor("#1E293B")
    bx = np.arange(2)
    bw = 0.24
    tps = [nc["m3e_best"]["total_overlap_tp_voxels"], nc["nnunet_50ep"]["total_overlap_tp_voxels"]]
    wfps = [nc["m3e_best"]["total_within_scan_fp_voxels"], nc["nnunet_50ep"]["total_within_scan_fp_voxels"]]
    afps = [nc["m3e_best"]["total_absent_ref_fp_voxels"], nc["nnunet_50ep"]["total_absent_ref_fp_voxels"]]
    ax2.bar(bx - bw, tps, width=bw, color="#38BDF8", label="NETC TP (17 present scans)")
    ax2.bar(bx, wfps, width=bw, color="#FB7185", label="Within-scan FP (17 present scans)")
    ax2.bar(bx + bw, afps, width=bw, color="#A78BFA", label="Absent-scan FP (24 empty scans)")
    ymax = max(tps + wfps + afps + [100])
    for i in range(2):
        ax2.text(bx[i] - bw, tps[i] + ymax * 0.02, f"{tps[i]:,}", ha="center", va="bottom", color="#38BDF8", fontsize=8.0, fontweight="bold")
        ax2.text(bx[i], wfps[i] + ymax * 0.02, f"{wfps[i]:,}", ha="center", va="bottom", color="#FB7185", fontsize=8.0, fontweight="bold")
        ax2.text(bx[i] + bw, afps[i] + ymax * 0.02, f"{afps[i]:,}", ha="center", va="bottom", color="#C4B5FD", fontsize=8.0, fontweight="bold")
    ax2.set_xticks(bx)
    ax2.set_xticklabels(
        [
            f"M3E best\n({nc['m3e_best']['n_nonzero_spatial_overlap_scans']}/17 overlap, D={nc['m3e_best']['present_ref_dice']:.3f})",
            f"nnU-Net 50ep\n({nc['nnunet_50ep']['n_nonzero_spatial_overlap_scans']}/17 overlap, D={nc['nnunet_50ep']['present_ref_dice']:.3f})",
        ],
        color="#CBD5E1",
        fontsize=8.5,
    )
    ax2.set_ylabel("Total NETC Voxels (41 Fold 0 Val Scans)", color="#CBD5E1", fontsize=9.0)
    ax2.set_ylim(0, ymax * 1.28)
    ax2.set_title("B. NETC Spatial Overlap vs. Within-Scan & Absent-Scan FP", color="#F8FAFC", fontsize=10.2, fontweight="bold", pad=8)
    leg_b = ax2.legend(loc="upper right", frameon=True, facecolor="#0F172A", edgecolor="#475569", fontsize=7.8)
    for t in leg_b.get_texts():
        t.set_color("#F8FAFC")
    ax2.tick_params(colors="#CBD5E1", labelsize=8.4)
    ax2.grid(True, axis="y", color="#334155", alpha=0.55)
    for sp in ax2.spines.values():
        sp.set_edgecolor("#475569")

    fig.text(
        0.5,
        0.955,
        "Pipeline Comparison (Fold 0 Inner Val): nnU-Net v2 50-Epoch Pilot vs. M3E Attention U-Net",
        ha="center",
        va="top",
        color="#FFFFFF",
        fontsize=11.8,
        fontweight="bold",
    )
    fig.text(
        0.5,
        0.892,
        "Full pipeline comparison (different architecture, optimizer, DA, deep supervision, loss, updates & selection); evaluated on identical native metrics_v2.",
        ha="center",
        va="top",
        color="#CBD5E1",
        fontsize=8.5,
    )
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=160, facecolor="#0F172A")
    plt.close(fig)
    return str(output_path)


def plot_nnunet_vs_m3e_patient_comparison_v2(summary: Mapping[str, Any], *, output_path: Path) -> str:
    """Render 2-panel patient-level Macro-4 bar chart across all 8 Fold 0 validation patients."""
    prows = summary["patient_comparison"]
    pids = [f"{r['patient_id'].replace('BraTS-GLI-', '')}\n(n={r['n_scans']})" for r in prows]
    x = np.arange(len(prows))
    w = 0.34

    fig, axes = plt.subplots(1, 2, figsize=(15.5, 5.8), dpi=160, facecolor="#0F172A")
    fig.subplots_adjust(left=0.055, right=0.975, top=0.77, bottom=0.15, wspace=0.18)

    handles = None
    for idx, (e_k, n_k, title) in enumerate(
        [
            ("m3e_best_macro4_all", "nnunet_50ep_macro4_all", "A. Patient-Level Macro-4 Dice (All-State)"),
            ("m3e_best_macro4_pres", "nnunet_50ep_macro4_pres", "B. Patient-Level Macro-4 Dice (Present-Reference Only)"),
        ]
    ):
        ax = axes[idx]
        ax.set_facecolor("#1E293B")
        ve = [r[e_k] for r in prows]
        vn = [r[n_k] for r in prows]
        b1 = ax.bar(x - w / 2, ve, width=w, color="#64748B", label="M3E best (Attention U-Net, CE x5)")
        b2 = ax.bar(x + w / 2, vn, width=w, color="#34D399", label="nnU-Net v2 50ep (3d_fullres, best==final)")
        if handles is None:
            handles = [b1, b2]
        for i in range(len(prows)):
            d = vn[i] - ve[i]
            top = max(ve[i], vn[i])
            col = "#34D399" if d >= 0 else "#FB7185"
            ax.text(x[i], top + 0.02, f"{d:+.3f}", ha="center", va="bottom", color=col, fontsize=7.8, fontweight="bold")
        ax.set_title(title, color="#F8FAFC", fontsize=10.3, fontweight="bold", pad=8)
        ax.set_xticks(x)
        ax.set_xticklabels(pids, color="#CBD5E1", fontsize=8.3)
        ax.set_ylabel("Macro-4 Dice", color="#CBD5E1", fontsize=9.0)
        ax.set_ylim(0.0, 1.09)
        ax.tick_params(colors="#CBD5E1", labelsize=8.4)
        ax.grid(True, axis="y", color="#334155", alpha=0.55)
        for sp in ax.spines.values():
            sp.set_edgecolor("#475569")

    fig.text(
        0.5,
        0.958,
        "nnU-Net v2 50ep vs. M3E Best — Fold 0 Patient-Level Macro-4 Comparison (Outer Test Locked)",
        ha="center",
        va="top",
        color="#FFFFFF",
        fontsize=11.8,
        fontweight="bold",
    )
    leg = fig.legend(
        handles,
        ["M3E best (Attn U-Net, CE x5, ep 17 / 2,006 upd)", "nnU-Net v2 50ep (3d_fullres, best==final, 12,500 upd)"],
        loc="upper center",
        bbox_to_anchor=(0.5, 0.902),
        ncol=2,
        frameon=True,
        facecolor="#1E293B",
        edgecolor="#475569",
        fontsize=8.5,
    )
    for t in leg.get_texts():
        t.set_color("#F8FAFC")

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=160, facecolor="#0F172A")
    plt.close(fig)
    return str(output_path)


def plot_nnunet_vs_m3e_matched_triplanar_v2(
    *,
    case_dir: Path,
    case_record: Mapping[str, Any],
    example_meta: Mapping[str, Any],
    output_path: Path,
) -> Dict[str, Any]:
    """
    Render matched 3-row native-space triplanar MRI overlay over T1c using identical
    slices, orientation, BraTS-GLI 2024 colors, and legend:
      Row 1: Reference (*-seg.nii)
      Row 2: M3E best (Attention U-Net, NETC CE x5, ep 17)
      Row 3: nnU-Net v2 3d_fullres 50ep (best == final @ ep 50)
    """
    cid = str(case_record["case_id"])
    pid = str(case_record["patient_id"])
    case_dir = Path(case_dir)

    def _load_mod(suffix: str) -> np.ndarray:
        for ext in (".nii", ".nii.gz"):
            p = case_dir / f"{cid}-{suffix}{ext}"
            if p.is_file():
                return np.asarray(nib.load(str(p)).dataobj, dtype=np.float32)
        raise FileNotFoundError(f"Missing {cid}-{suffix} under {case_dir}")

    t1c = _load_mod("t1c")
    ref = np.rint(_load_mod("seg")).astype(LABEL_DTYPE_V2)
    p_m3e = np.rint(np.asarray(nib.load(case_record["m3e_best"]["local_pred_nifti_path"]).dataobj)).astype(LABEL_DTYPE_V2)
    p_nnu = np.rint(np.asarray(nib.load(case_record["nnunet_50ep"]["local_pred_nifti_path"]).dataobj)).astype(LABEL_DTYPE_V2)

    focus_lbl = example_meta.get("focus_label")
    if focus_lbl is not None and np.any(ref == int(focus_lbl)):
        x, y, z = select_focus_slice_coords(ref, focus_label=int(focus_lbl))
        focus_desc = f"Ref class {focus_lbl} ({LABEL_DEFINITIONS_V2[int(focus_lbl)].code})"
    else:
        x, y, z = select_focus_slice_coords(ref, focus_label=None)
        focus_desc = "Ref FG centroid"

    bg = _window_mri_volume(t1c)
    vnames = (f"Axial (z={z})", f"Coronal (y={y})", f"Sagittal (x={x})")
    views_bg = [bg[:, :, z].T, bg[:, y, :].T, bg[x, :, :].T]

    def _views(m: np.ndarray) -> List[np.ndarray]:
        return [m[:, :, z].T, m[:, y, :].T, m[x, :, :].T]

    def _row_line(key: str, prefix: str) -> str:
        rec = case_record[key]
        r = rec["regions"]
        return (
            f"{prefix} | M4={rec['macro_4_dice_all']:.3f} | "
            f"NETC={r['NETC']['pred_voxels']:,}v (TP={r['NETC']['intersection_voxels']:,}, D={r['NETC']['dice']:.2f}) | "
            f"ET={r['ET']['pred_voxels']:,}v (D={r['ET']['dice']:.2f}) | "
            f"RC={r['RC']['pred_voxels']:,}v (D={r['RC']['dice']:.2f})"
        )

    ref_r = case_record["nnunet_50ep"]["regions"]
    rows = (
        (
            f"ROW 1: REFERENCE | NETC={ref_r['NETC']['ref_voxels']:,}v | "
            f"ET={ref_r['ET']['ref_voxels']:,}v | RC={ref_r['RC']['ref_voxels']:,}v | WT={ref_r['WT']['ref_voxels']:,}v",
            _views(ref),
            "#38BDF8",
        ),
        (_row_line("m3e_best", "ROW 2: M3E BEST (Attention U-Net, CE x5)"), _views(p_m3e), "#94A3B8"),
        (_row_line("nnunet_50ep", "ROW 3: nnU-Net v2 50ep (3d_fullres, best==final)"), _views(p_nnu), "#34D399"),
    )

    fig, axes = plt.subplots(3, 3, figsize=(15.2, 14.2), dpi=160, facecolor="#0F172A")
    fig.subplots_adjust(left=0.035, right=0.965, top=0.865, bottom=0.085, wspace=0.06, hspace=0.30)

    for r_idx, (rlabel, masks, rcol) in enumerate(rows):
        for c_idx in range(3):
            ax = axes[r_idx, c_idx]
            ax.set_facecolor("#000000")
            ax.imshow(_compose_5class_overlay(views_bg[c_idx], masks[c_idx], alpha=0.48), origin="lower", interpolation="nearest")
            _draw_contours(ax, masks[c_idx], linewidth=0.85)
            ax.set_xticks([])
            ax.set_yticks([])
            for spn in ax.spines.values():
                spn.set_edgecolor("#475569")
                spn.set_linewidth(0.8)
            ax.set_title(vnames[c_idx], color="#E2E8F0", fontsize=9.2, fontweight="bold", pad=4)
        fig.text(0.50, axes[r_idx, 0].get_position().y1 + 0.017, rlabel, ha="center", va="bottom", color=rcol, fontsize=8.9, fontweight="bold")

    sp = case_record["spacing_mm"]
    sh = case_record["native_shape"]
    fig.text(
        0.50,
        0.978,
        f"nnU-Net v2 50ep vs. M3E Best — Matched MRI Overlay: {cid} (Patient {pid})",
        ha="center",
        va="top",
        color="#FFFFFF",
        fontsize=12.0,
        fontweight="bold",
    )
    fig.text(
        0.50,
        0.946,
        f"Category: [{example_meta['category']}] | Focus: {focus_desc} @ [x={x}, y={y}, z={z}] | Native {sh[0]}x{sh[1]}x{sh[2]} @ {sp[0]:.1f}mm ({case_record['axcodes']})",
        ha="center",
        va="top",
        color="#CBD5E1",
        fontsize=8.6,
    )
    handles = [mpatches.Patch(facecolor=BRATS_LABELS[i]["hex"], edgecolor="#FFFFFF", label=BRATS_LABELS[i]["full"]) for i in (1, 2, 3, 4)]
    leg = fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.50, 0.012), ncol=2, frameon=True, facecolor="#1E293B", edgecolor="#475569", fontsize=8.3)
    for t in leg.get_texts():
        t.set_color("#F8FAFC")

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=160, facecolor="#0F172A")
    plt.close(fig)

    return {
        "case_id": cid,
        "category": example_meta["category"],
        "slice_xyz": [int(x), int(y), int(z)],
        "focus_rule": focus_desc,
        "output_path": str(output_path),
    }


# ══════════════════════════════════════════════════════════════════════════════
# 4. MULTI-SEED REPRODUCIBILITY COMPARISON (SHARED metrics_v2, NO WINNING SEED)
# ══════════════════════════════════════════════════════════════════════════════

# Compact verified cohort & patient-level summary of the original completed 50-epoch
# pilot (dpheshanranasinghe/notebook3348ff2a06, reviewed at commit 3a52e0de0ac38ae230fbc11791c297908d9338e8)
# so Kaggle runs with ONLY BraTS raw data attached can still print a complete side-by-side
# seed comparison without needing private local recovery artifacts.
NNUNET_ORIGINAL_FOLD0_PILOT_REFERENCE_SUMMARY_V2: Dict[str, Any] = {
    "run_label": "original_pilot_unseeded_best_eq_final",
    "source_kaggle_kernel": "dpheshanranasinghe/notebook3348ff2a06",
    "reviewed_commit_sha": "3a52e0de0ac38ae230fbc11791c297908d9338e8",
    "explicit_seed": None,
    "outer_test_locked": True,
    "macro_4": {
        "dice_all": 0.746137,
        "dice_all_ci95": [0.6533, 0.8295],
        "dice_present_ref": 0.761980,
        "dice_present_ref_ci95": [0.6686, 0.8529],
        "hd95_defined_mm": 3.56,
        "hd95_penalized_mm": 58.31,
    },
    "regions": {
        "ET": {"present_dice": 0.4074, "all_dice": 0.6699, "hd95_defined_mm": 4.23, "hd95_defined_n_scans": 23, "hd95_defined_n_patients": 4, "hd95_penalized_mm": 87.98, "empty_pred_fn_scans": 9, "empty_ref_fp_scans": 0},
        "TC": {"present_dice": 0.4052, "all_dice": 0.6677, "hd95_defined_mm": 4.40, "hd95_defined_n_scans": 23, "hd95_defined_n_patients": 4, "hd95_penalized_mm": 88.07, "empty_pred_fn_scans": 9, "empty_ref_fp_scans": 0},
        "WT": {"present_dice": 0.9124, "all_dice": 0.9124, "hd95_defined_mm": 3.72, "hd95_defined_n_scans": 41, "hd95_defined_n_patients": 8, "hd95_penalized_mm": 3.72, "empty_pred_fn_scans": 0, "empty_ref_fp_scans": 0},
        "RC": {"present_dice": 0.8038, "all_dice": 0.7346, "hd95_defined_mm": 6.38, "hd95_defined_n_scans": 34, "hd95_defined_n_patients": 7, "hd95_penalized_mm": 53.48, "empty_pred_fn_scans": 2, "empty_ref_fp_scans": 4},
        "NETC": {"present_dice": 0.3111, "all_dice": 0.7521, "hd95_defined_mm": 12.69, "hd95_defined_n_scans": 11, "hd95_defined_n_patients": 4, "hd95_penalized_mm": 35.79, "empty_pred_fn_scans": 6, "empty_ref_fp_scans": 0},
        "SNFH": {"present_dice": 0.9032, "all_dice": 0.9032, "hd95_defined_mm": 3.53, "hd95_defined_n_scans": 41, "hd95_defined_n_patients": 8, "hd95_penalized_mm": 3.53, "empty_pred_fn_scans": 0, "empty_ref_fp_scans": 0},
    },
    "et_and_netc_misses": {
        "ET_empty_pred_fn_scans": 9,
        "NETC_n_present_ref_scans": 17,
        "NETC_n_nonzero_spatial_overlap_scans": 11,
        "NETC_n_disjoint_both_present_scans": 0,
        "NETC_n_missed_empty_pred_scans": 6,
        "NETC_total_overlap_tp_voxels": 1405,
        "NETC_total_within_scan_fp_voxels": 837,
    },
    "empty_ref_fp_voxels": {
        "NETC": 0,
        "ET": 0,
        "RC": 2945,
        "all_four_zero_mri_fg": 2227,
    },
    "per_patient": {
        "BraTS-GLI-02092": {"n_scans": 5, "macro4_all": 0.779142, "macro4_present_ref": 0.768790},
        "BraTS-GLI-02103": {"n_scans": 7, "macro4_all": 0.516326, "macro4_present_ref": 0.539993},
        "BraTS-GLI-02194": {"n_scans": 8, "macro4_all": 0.835786, "macro4_present_ref": 0.835786},
        "BraTS-GLI-02199": {"n_scans": 4, "macro4_all": 0.827228, "macro4_present_ref": 0.797485},
        "BraTS-GLI-02244": {"n_scans": 4, "macro4_all": 0.601546, "macro4_present_ref": 0.595372},
        "BraTS-GLI-02247": {"n_scans": 4, "macro4_all": 0.714103, "macro4_present_ref": 0.692917},
        "BraTS-GLI-02608": {"n_scans": 5, "macro4_all": 0.933388, "macro4_present_ref": 0.933388},
        "BraTS-GLI-02609": {"n_scans": 4, "macro4_all": 0.761579, "macro4_present_ref": 0.932106},
    },
}


def summarize_nnunet_eval_for_seed_comparison_v2(
    eval_out: Mapping[str, Any],
    *,
    run_label: str,
    explicit_seed: Optional[int],
) -> Dict[str, Any]:
    """Convert ``evaluate_nnunet_native_predictions_v2`` output into the canonical seed-comparison schema."""
    cm = eval_out["cohort_metrics_v2"]
    cases = eval_out["per_case_results"]
    netc_diag = eval_out["netc_overlap_and_fp_diagnostics"]
    other_fp = eval_out["other_empty_ref_fp_voxels"]

    regions: Dict[str, Dict[str, Any]] = {}
    for grp, rlist in (("primary_regions", ("ET", "TC", "WT", "RC")), ("auxiliary_regions", ("NETC", "SNFH"))):
        for r in rlist:
            blk = cm[grp][r]
            def_scans = [c for c in cases if c[grp][r]["hd95_defined"]]
            def_pts = {c["patient_id"] for c in def_scans}
            hd_def = blk["hd95_defined_mm"]["patient_averaged"]["mean"]
            hd_pen = blk["hd95_penalized_mm"]["patient_averaged"]["mean"]
            st = blk["state_counts"]
            regions[r] = {
                "present_dice": round(float(blk["dice_present_ref"]["patient_averaged"]["mean"]), 4),
                "all_dice": round(float(blk["dice_all"]["patient_averaged"]["mean"]), 4),
                "hd95_defined_mm": round(float(hd_def), 2) if hd_def is not None else None,
                "hd95_defined_n_scans": len(def_scans),
                "hd95_defined_n_patients": len(def_pts),
                "hd95_penalized_mm": round(float(hd_pen), 2) if hd_pen is not None else None,
                "empty_pred_fn_scans": int(st["false_negative_empty_pred"]),
                "empty_ref_fp_scans": int(st["false_positive_empty_ref"]),
            }

    pt_all: Dict[str, List[float]] = defaultdict(list)
    pt_pres: Dict[str, List[float]] = defaultdict(list)
    for c in cases:
        pid = str(c["patient_id"])
        pt_all[pid].append(float(c["primary_macro_4"]["dice_all"]))
        pt_pres[pid].append(float(c["primary_macro_4"]["dice_present_ref"]))
    per_patient = {
        pid: {
            "n_scans": len(pt_all[pid]),
            "macro4_all": round(float(np.mean(pt_all[pid])), 6),
            "macro4_present_ref": round(float(np.mean(pt_pres[pid])), 6),
        }
        for pid in sorted(pt_all.keys())
    }

    m4 = cm["primary_macro_4"]
    m4_hd_def = m4["hd95_defined_mm"]["patient_averaged"]["mean"]
    m4_hd_pen = m4["hd95_penalized_mm"]["patient_averaged"]["mean"]
    return {
        "run_label": run_label,
        "explicit_seed": explicit_seed,
        "outer_test_locked": bool(eval_out.get("outer_test_locked", True)),
        "macro_4": {
            "dice_all": round(float(m4["dice_all"]["patient_averaged"]["mean"]), 6),
            "dice_all_ci95": [
                round(float(m4["dice_all"]["patient_averaged"]["ci_low"]), 4),
                round(float(m4["dice_all"]["patient_averaged"]["ci_high"]), 4),
            ],
            "dice_present_ref": round(float(m4["dice_present_ref"]["patient_averaged"]["mean"]), 6),
            "dice_present_ref_ci95": [
                round(float(m4["dice_present_ref"]["patient_averaged"]["ci_low"]), 4),
                round(float(m4["dice_present_ref"]["patient_averaged"]["ci_high"]), 4),
            ],
            "hd95_defined_mm": round(float(m4_hd_def), 2) if m4_hd_def is not None else None,
            "hd95_penalized_mm": round(float(m4_hd_pen), 2) if m4_hd_pen is not None else None,
        },
        "regions": regions,
        "et_and_netc_misses": {
            "ET_empty_pred_fn_scans": int(regions["ET"]["empty_pred_fn_scans"]),
            "NETC_n_present_ref_scans": int(netc_diag["n_present_ref_scans"]),
            "NETC_n_nonzero_spatial_overlap_scans": int(netc_diag["n_nonzero_spatial_overlap_scans"]),
            "NETC_n_disjoint_both_present_scans": int(netc_diag["n_disjoint_both_present_scans"]),
            "NETC_n_missed_empty_pred_scans": int(netc_diag["n_missed_empty_pred_scans"]),
            "NETC_total_overlap_tp_voxels": int(netc_diag["total_overlap_tp_voxels"]),
            "NETC_total_within_scan_fp_voxels": int(netc_diag["total_within_scan_fp_voxels"]),
        },
        "empty_ref_fp_voxels": {
            "NETC": int(netc_diag["total_absent_ref_fp_voxels"]),
            "ET": int(other_fp["ET"]),
            "RC": int(other_fp["RC"]),
            "all_four_zero_mri_fg": int(other_fp["all_four_zero_mri_fg"]),
        },
        "per_patient": per_patient,
    }


def compare_nnunet_fold0_seeds_v2(
    *,
    seed_a: Mapping[str, Any],
    seed_b: Mapping[str, Any],
    seed_a_label: Optional[str] = None,
    seed_b_label: Optional[str] = None,
    seed_a_explicit_seed: Optional[int] = None,
    seed_b_explicit_seed: Optional[int] = None,
) -> Dict[str, Any]:
    """
    Compare two Fold 0 nnU-Net v2 runs evaluated with shared ``metrics_v2`` across:
      - Patient-averaged Macro-4 All-State & Present-Ref (both runs, delta, mean, spread)
      - Per-region Present-Ref & All-State Dice
      - Defined-only HD95 (with exact scan/patient counts & FN/FP strata) and Penalized HD95
      - ET & NETC misses and NETC spatial overlap
      - Empty-reference false positives (NETC, ET, RC, all-4-zero-MRI foreground)
      - Patient-level changes across all Fold 0 inner-validation patients

    Explicitly reports BOTH runs and NEVER selects a "winning seed" as an unbiased benchmark.
    """
    sa = (
        summarize_nnunet_eval_for_seed_comparison_v2(
            seed_a,
            run_label=seed_a_label or str(seed_a.get("checkpoint_label", "seed_a")),
            explicit_seed=seed_a_explicit_seed,
        )
        if "cohort_metrics_v2" in seed_a
        else dict(seed_a)
    )
    sb = (
        summarize_nnunet_eval_for_seed_comparison_v2(
            seed_b,
            run_label=seed_b_label or str(seed_b.get("checkpoint_label", "seed_b")),
            explicit_seed=seed_b_explicit_seed,
        )
        if "cohort_metrics_v2" in seed_b
        else dict(seed_b)
    )

    ma, mb = sa["macro_4"], sb["macro_4"]
    region_rows: List[Dict[str, Any]] = []
    for r in ("ET", "TC", "WT", "RC", "NETC", "SNFH"):
        ra, rb = sa["regions"][r], sb["regions"][r]
        region_rows.append(
            {
                "region": r,
                "seed_a_present_dice": ra["present_dice"],
                "seed_b_present_dice": rb["present_dice"],
                "delta_present_dice": round(rb["present_dice"] - ra["present_dice"], 4),
                "seed_a_all_dice": ra["all_dice"],
                "seed_b_all_dice": rb["all_dice"],
                "delta_all_dice": round(rb["all_dice"] - ra["all_dice"], 4),
                "seed_a_hd95_defined_mm": ra["hd95_defined_mm"],
                "seed_a_hd95_defined_n_scans": ra["hd95_defined_n_scans"],
                "seed_a_hd95_defined_n_patients": ra["hd95_defined_n_patients"],
                "seed_a_hd95_penalized_mm": ra["hd95_penalized_mm"],
                "seed_a_empty_pred_fn_scans": ra["empty_pred_fn_scans"],
                "seed_a_empty_ref_fp_scans": ra["empty_ref_fp_scans"],
                "seed_b_hd95_defined_mm": rb["hd95_defined_mm"],
                "seed_b_hd95_defined_n_scans": rb["hd95_defined_n_scans"],
                "seed_b_hd95_defined_n_patients": rb["hd95_defined_n_patients"],
                "seed_b_hd95_penalized_mm": rb["hd95_penalized_mm"],
                "seed_b_empty_pred_fn_scans": rb["empty_pred_fn_scans"],
                "seed_b_empty_ref_fp_scans": rb["empty_ref_fp_scans"],
            }
        )

    shared_pids = sorted(set(sa["per_patient"].keys()) & set(sb["per_patient"].keys()))
    patient_rows = [
        {
            "patient_id": pid,
            "n_scans": sa["per_patient"][pid]["n_scans"],
            "seed_a_macro4_all": sa["per_patient"][pid]["macro4_all"],
            "seed_b_macro4_all": sb["per_patient"][pid]["macro4_all"],
            "delta_macro4_all": round(sb["per_patient"][pid]["macro4_all"] - sa["per_patient"][pid]["macro4_all"], 6),
            "seed_a_macro4_present_ref": sa["per_patient"][pid]["macro4_present_ref"],
            "seed_b_macro4_present_ref": sb["per_patient"][pid]["macro4_present_ref"],
            "delta_macro4_present_ref": round(
                sb["per_patient"][pid]["macro4_present_ref"] - sa["per_patient"][pid]["macro4_present_ref"], 6
            ),
        }
        for pid in shared_pids
    ]

    return {
        "comparison_version": "cranovision_nnunet_fold0_seed_comparison_v1.0.0",
        "reproducibility_policy": "REPORT_BOTH_SEEDS_DO_NOT_SELECT_WINNING_SEED_AS_UNBIASED_BENCHMARK",
        "selected_winning_seed": None,
        "outer_test_locked": bool(sa.get("outer_test_locked", True) and sb.get("outer_test_locked", True)),
        "seed_a_label": seed_a_label or sa["run_label"],
        "seed_b_label": seed_b_label or sb["run_label"],
        "seed_a_explicit_seed": sa.get("explicit_seed"),
        "seed_b_explicit_seed": sb.get("explicit_seed"),
        "macro_4_comparison": {
            "seed_a_dice_all": ma["dice_all"],
            "seed_b_dice_all": mb["dice_all"],
            "delta_dice_all": round(mb["dice_all"] - ma["dice_all"], 6),
            "two_seed_mean_dice_all": round(0.5 * (ma["dice_all"] + mb["dice_all"]), 6),
            "two_seed_abs_spread_dice_all": round(abs(mb["dice_all"] - ma["dice_all"]), 6),
            "seed_a_dice_present_ref": ma["dice_present_ref"],
            "seed_b_dice_present_ref": mb["dice_present_ref"],
            "delta_dice_present_ref": round(mb["dice_present_ref"] - ma["dice_present_ref"], 6),
            "two_seed_mean_dice_present_ref": round(0.5 * (ma["dice_present_ref"] + mb["dice_present_ref"]), 6),
            "two_seed_abs_spread_dice_present_ref": round(abs(mb["dice_present_ref"] - ma["dice_present_ref"]), 6),
            "seed_a_hd95_defined_mm": ma["hd95_defined_mm"],
            "seed_b_hd95_defined_mm": mb["hd95_defined_mm"],
            "seed_a_hd95_penalized_mm": ma["hd95_penalized_mm"],
            "seed_b_hd95_penalized_mm": mb["hd95_penalized_mm"],
        },
        "region_comparison": region_rows,
        "et_and_netc_misses": {
            "seed_a": sa["et_and_netc_misses"],
            "seed_b": sb["et_and_netc_misses"],
        },
        "empty_ref_fp_voxels": {
            "seed_a": sa["empty_ref_fp_voxels"],
            "seed_b": sb["empty_ref_fp_voxels"],
        },
        "patient_comparison": patient_rows,
    }


__all__ = [
    "NNUNET_ORIGINAL_FOLD0_PILOT_REFERENCE_SUMMARY_V2",
    "NNUNET_RECOVERY_REVIEW_VERSION",
    "build_nnunet_vs_m3e_recovery_summary_v2",
    "compare_nnunet_fold0_seeds_v2",
    "extract_nnunet_training_history_v2",
    "plot_nnunet_50ep_training_curves_v2",
    "plot_nnunet_vs_m3e_matched_triplanar_v2",
    "plot_nnunet_vs_m3e_patient_comparison_v2",
    "plot_nnunet_vs_m3e_region_and_netc_v2",
    "select_nnunet_review_examples_v2",
    "summarize_nnunet_eval_for_seed_comparison_v2",
    "verify_nnunet_best_vs_final_weights_v2",
    "verify_nnunet_recovered_artifacts_v2",
]
