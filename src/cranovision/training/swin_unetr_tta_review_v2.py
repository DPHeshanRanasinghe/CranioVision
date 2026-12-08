"""
CranioVision — Read-Only Results Review for Controlled SwinUNETR Fold 0
8-View Mirror Test-Time Augmentation (TTA) vs. Frozen Ep-28 Baseline (v2).

Strict read-only guarantees:
  - Zero training, zero optimizer updates, zero inference reruns.
  - Zero access to the locked Fold 0 outer test partition (8 groups / 41 scans).
  - Preserves ordinary 1-view inference (Macro-4 All-State 0.6581058633) as the
    current SwinUNETR Fold 0 reference under the predeclared primary metric.
  - No postprocessing, threshold tuning, checkpoint reselection, or clinical
    causal claims.
"""
from __future__ import annotations

import json
import os
import threading
import uuid
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np

from ..analysis.dataset_audit import compute_file_sha256
from ..analysis.dataset_audit_viz import (
    BRATS_LABELS,
    _compose_5class_overlay,
    _draw_contours,
    _window_mri_volume,
)
from ..data.preprocessing_v2 import resolve_case_paths_v2
from .metrics_v2 import ALL_REPORTED_REGIONS_V2, PRIMARY_REGIONS_V2

SWIN_TTA_REVIEW_V2_VERSION = "cranovision_swin_unetr_tta_review_v2.0.0"

# Frozen SwinUNETR Fold 0 best.pt identity constants (matching swin_unetr_mirror_tta_v2.py,
# defined locally to keep this read-only review module pure NumPy/Nibabel/Matplotlib with
# zero PyTorch/MONAI/Ignite import overhead or stderr warnings).
SWIN_TTA_FIXED_EPOCH_ZERO_BASED = 27
SWIN_TTA_FIXED_EPOCH_ONE_BASED = 28
SWIN_TTA_FIXED_UPDATES = 3304
SWIN_TTA_EXPECTED_BEST_CKPT_SHA256 = "f9f694f131babd529e9e8d2feec1c73ace9a7b31797fb4fa2440de16fac72692"
SWIN_TTA_EXPECTED_BEST_WEIGHTS_SHA256 = "c145aca0c3daac80aa7fc747cf5cadd5ac28fb87af4c519bc56ae44130feeade"
SWIN_TTA_BASELINE_MACRO4_ALL_DICE = 0.6581058632934799

LABEL_NAMES_V2: Dict[int, str] = {0: "BG", 1: "NETC", 2: "SNFH", 3: "ET", 4: "RC"}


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


def _load_json(path: Path) -> Dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def default_swin_unetr_tta_review_paths_v2(repo_root: Path) -> Dict[str, Path]:
    """Return canonical local paths for read-only SwinUNETR mirror-TTA review."""
    root = Path(repo_root).resolve()
    tta_recovered_root = root / "outputs" / "swin_unetr_tta_full_kaggle_recovered"
    tta_run_dir = tta_recovered_root / "outputs" / "swin_unetr_fold0_mirror_tta"
    base_run_dir = root / "outputs" / "swin_unetr_latest_review" / "outputs" / "swin_unetr_fold0_baseline"
    return {
        "repo_root": root,
        "raw_data_dir": root / "data" / "raw" / "BraTS2024_small_dataset",
        "tta_recovered_root": tta_recovered_root,
        "tta_run_dir": tta_run_dir,
        "base_run_dir": base_run_dir,
        "review_out_dir": root / "outputs" / "swin_unetr_tta_results_review",
    }


def _binary_dice_from_masks(pred_b: np.ndarray, ref_b: np.ndarray) -> float:
    pv = int(np.count_nonzero(pred_b))
    rv = int(np.count_nonzero(ref_b))
    if rv == 0 and pv == 0:
        return 1.0
    if rv == 0 or pv == 0:
        return 0.0
    inter = int(np.count_nonzero(pred_b & ref_b))
    return float((2.0 * inter) / float(pv + rv))


def verify_tta_recovered_artifacts_v2(repo_root: Path) -> Dict[str, Any]:
    """
    Verify recovered TTA reports, prediction hashes, Kaggle metadata, native
    geometry, 5-class integer labels, checkpoint identity, and exact per-case
    Macro-4 Dice against native_val_eval_best_mirror_tta8.json (read-only).
    """
    paths = default_swin_unetr_tta_review_paths_v2(repo_root)
    troot = paths["tta_recovered_root"]
    tdir = paths["tta_run_dir"]
    raw_dir = paths["raw_data_dir"]

    report_hashes = _load_json(troot / "report_hashes.json")
    pred_hashes = _load_json(troot / "prediction_hashes.json")
    k_meta = _load_json(troot / "kaggle_kernel_metadata.json")
    k_status = _load_json(troot / "kaggle_status.json")
    tta_eval = _load_json(tdir / "native_val_eval_best_mirror_tta8.json")

    bad_reports = [
        f["path"]
        for f in report_hashes["files"]
        if not (troot / f["path"]).is_file() or compute_file_sha256(troot / f["path"]) != f["sha256"]
    ]
    bad_preds = [
        f["path"]
        for f in pred_hashes["files"]
        if not (troot / f["path"]).is_file() or compute_file_sha256(troot / f["path"]) != f["sha256"]
    ]
    if bad_reports or bad_preds:
        raise RuntimeError(f"TTA hash verification failed: bad_reports={bad_reports}, bad_preds={bad_preds}")

    # Verify checkpoint identity matches frozen best.pt (ep 27/28, 3,304 updates)
    ck = tta_eval["checkpoint_metadata"]
    if (
        int(ck["epoch_zero_based"]) != SWIN_TTA_FIXED_EPOCH_ZERO_BASED
        or int(ck["epoch_one_based"]) != SWIN_TTA_FIXED_EPOCH_ONE_BASED
        or str(ck["file_sha256"]) != SWIN_TTA_EXPECTED_BEST_CKPT_SHA256
        or str(ck["weights_sha256"]) != SWIN_TTA_EXPECTED_BEST_WEIGHTS_SHA256
        or not bool(tta_eval["weights_unchanged_verified"])
    ):
        raise ValueError(f"Frozen checkpoint identity verification failed: {ck}")

    # Verify all 41 saved native TTA predictions: shape, affine, integer labels 0-4, and recomputed Macro-4 Dice
    preds_dir = tdir / "native_preds_tta8"
    bad_geom: List[str] = []
    bad_labels: List[str] = []
    max_case_dice_diff = 0.0
    n_verified = 0

    for cr in tta_eval["case_results"]:
        cid = str(cr["case_id"])
        pred_nii = nib.load(str(preds_dir / f"{cid}_pred.nii.gz"))
        cpaths = resolve_case_paths_v2(raw_dir / cid, cid, require_label=True)
        ref_nii = nib.load(str(cpaths["seg"]))
        t1c_nii = nib.load(str(cpaths["t1c"]))

        p_raw = np.asarray(pred_nii.dataobj)
        if not np.isfinite(p_raw).all() or not np.all(p_raw == np.floor(p_raw)):
            bad_labels.append(cid)
        if not set(np.unique(p_raw).tolist()).issubset({0, 1, 2, 3, 4}):
            bad_labels.append(cid)
        if (
            pred_nii.shape != t1c_nii.shape
            or pred_nii.shape != ref_nii.shape
            or not np.allclose(pred_nii.affine, t1c_nii.affine, rtol=0.0, atol=1e-4)
            or not np.allclose(pred_nii.affine, ref_nii.affine, rtol=0.0, atol=1e-4)
        ):
            bad_geom.append(cid)

        p_u8 = p_raw.astype(np.uint8, copy=False)
        r_u8 = np.asarray(ref_nii.dataobj).astype(np.uint8, copy=False)
        dices = [
            _binary_dice_from_masks(p_u8 == 3, r_u8 == 3),
            _binary_dice_from_masks((p_u8 == 1) | (p_u8 == 3), (r_u8 == 1) | (r_u8 == 3)),
            _binary_dice_from_masks((p_u8 == 1) | (p_u8 == 2) | (p_u8 == 3), (r_u8 == 1) | (r_u8 == 2) | (r_u8 == 3)),
            _binary_dice_from_masks(p_u8 == 4, r_u8 == 4),
        ]
        m4_recomp = float(np.mean(dices))
        max_case_dice_diff = max(max_case_dice_diff, abs(m4_recomp - float(cr["primary_macro_4"]["dice_all"])))
        n_verified += 1

    if bad_geom or bad_labels or n_verified != 41 or max_case_dice_diff > 1e-10:
        raise RuntimeError(
            f"Prediction verification failed: n={n_verified}, bad_geom={bad_geom}, "
            f"bad_labels={bad_labels}, max_dice_diff={max_case_dice_diff}"
        )

    id_rows = list(tta_eval.get("identity_path_verification", []))
    return {
        "verified": True,
        "training_or_inference_executed": False,
        "outer_test_locked": True,
        "kaggle_kernel_ref": k_meta.get("ref"),
        "kaggle_kernel_id": k_meta.get("id"),
        "kaggle_version_number": k_meta.get("currentVersionNumber"),
        "kaggle_status": k_status.get("status"),
        "kaggle_machine_shape": k_meta.get("machineShape"),
        "kaggle_dataset_sources": list(k_meta.get("datasetDataSources", [])),
        "kaggle_kernel_sources": list(k_meta.get("kernelDataSources", [])),
        "source_commit_sha": tta_eval["code_provenance"]["git_commit"],
        "n_json_reports_sha256_verified": len(report_hashes["files"]),
        "n_predictions_sha256_and_geometry_verified": n_verified,
        "max_recomputed_case_macro4_dice_diff": max_case_dice_diff,
        "checkpoint_identity": {
            "epoch_zero_based": int(ck["epoch_zero_based"]),
            "epoch_one_based": int(ck["epoch_one_based"]),
            "optimizer_updates": SWIN_TTA_FIXED_UPDATES,
            "file_sha256": ck["file_sha256"],
            "weights_sha256": ck["weights_sha256"],
            "weights_unchanged_verified": bool(tta_eval["weights_unchanged_verified"]),
        },
        "identity_only_check": {
            "n_scans_checked": len(id_rows),
            "checked_case_ids": [r["case_id"] for r in id_rows],
            "all_exact_voxel_match": all(bool(r["exact_voxel_match"]) for r in id_rows) if id_rows else False,
            "max_abs_macro4_dice_diff": max(float(r["abs_macro4_dice_diff"]) for r in id_rows) if id_rows else None,
            "scope_note": (
                f"Identity-only parity against saved baseline predictions was verified on ONLY "
                f"{len(id_rows)}/41 scans ({[r['case_id'] for r in id_rows]}); do not imply all 41 were identity-checked."
            ),
        },
    }


def investigate_02092_105_regression_v2(
    *,
    base_eval: Mapping[str, Any],
    tta_eval: Mapping[str, Any],
    paths: Mapping[str, Path],
) -> Dict[str, Any]:
    """
    Quantify the exact voxel-level cause and mathematical cohort-level impact of
    the largest TTA regression (BraTS-GLI-02092-105), distinguishing empty-reference
    FP voxel burden from scan-level empty-reference specificity.
    """
    cid = "BraTS-GLI-02092-105"
    p_base = np.asarray(nib.load(str(paths["base_run_dir"] / "native_preds_best" / f"{cid}_pred.nii.gz")).dataobj)
    p_tta = np.asarray(nib.load(str(paths["tta_run_dir"] / "native_preds_tta8" / f"{cid}_pred.nii.gz")).dataobj)
    cpaths = resolve_case_paths_v2(paths["raw_data_dir"] / cid, cid, require_label=True)
    ref = np.asarray(nib.load(str(cpaths["seg"])).dataobj)
    t1c = np.asarray(nib.load(str(cpaths["t1c"])).dataobj)

    et_coords = np.argwhere(p_tta == 3)
    t1n = np.asarray(nib.load(str(cpaths["t1n"])).dataobj)
    t2w = np.asarray(nib.load(str(cpaths["t2w"])).dataobj)
    t2f = np.asarray(nib.load(str(cpaths["t2f"])).dataobj)
    voxel_details: List[Dict[str, Any]] = []
    for xyz in et_coords:
        x, y, z = int(xyz[0]), int(xyz[1]), int(xyz[2])
        all4_zero = bool(t1c[x, y, z] == 0 and t1n[x, y, z] == 0 and t2w[x, y, z] == 0 and t2f[x, y, z] == 0)
        voxel_details.append(
            {
                "coord_xyz": [x, y, z],
                "ref_label": LABEL_NAMES_V2[int(ref[x, y, z])],
                "baseline_pred_label": LABEL_NAMES_V2[int(p_base[x, y, z])],
                "tta_pred_label": LABEL_NAMES_V2[int(p_tta[x, y, z])],
                "native_t1c_intensity": round(float(t1c[x, y, z]), 2),
                "native_t2f_intensity": round(float(t2f[x, y, z]), 2),
                "all_four_mri_zero": all4_zero,
            }
        )

    b_cr = next(c for c in base_eval["case_results"] if c["case_id"] == cid)
    t_cr = next(c for c in tta_eval["case_results"] if c["case_id"] == cid)

    n_scans_in_patient = 5
    n_patients_in_val = 8
    denom = float(n_scans_in_patient * n_patients_in_val)  # 40

    delta_case_m4 = float(t_cr["primary_macro_4"]["dice_all"]) - float(b_cr["primary_macro_4"]["dice_all"])
    delta_cohort_m4 = float(tta_eval["selection_score"]) - float(base_eval["selection_score"])
    case_contrib_cohort_m4 = delta_case_m4 / denom
    pure_et_tc_flip_contrib_m4 = -0.5 / denom  # ET (1->0) and TC (1->0) out of 4 regions = -0.50 on scan

    b_pen_case = float(b_cr["primary_macro_4"]["hd95_penalized_mm"])
    t_pen_case = float(t_cr["primary_macro_4"]["hd95_penalized_mm"])
    delta_cohort_pen_hd95 = (
        float(tta_eval["primary_macro_4"]["hd95_penalized_mm"]["patient_averaged"]["mean"])
        - float(base_eval["primary_macro_4"]["hd95_penalized_mm"]["patient_averaged"]["mean"])
    )
    case_contrib_pen_hd95 = (t_pen_case - b_pen_case) / denom

    # Distinguish voxel burden vs scan-level specificity across all empty-ref regions
    fp_burden_vs_specificity: Dict[str, Any] = {}
    for rname in ("ET", "TC", "RC", "NETC"):
        b_aud = base_eval["empty_reference_fp_audit"][rname]
        t_aud = tta_eval["empty_reference_fp_audit"][rname]
        fp_burden_vs_specificity[rname] = {
            "n_empty_ref_scans": int(b_aud["n_empty_ref_scans"]),
            "baseline_fp_voxels": int(b_aud["total_fp_voxels_on_empty_ref"]),
            "tta8_fp_voxels": int(t_aud["total_fp_voxels_on_empty_ref"]),
            "delta_fp_voxels": int(t_aud["total_fp_voxels_on_empty_ref"]) - int(b_aud["total_fp_voxels_on_empty_ref"]),
            "baseline_fp_scans": int(b_aud["n_fp_empty_ref_scans"]),
            "tta8_fp_scans": int(t_aud["n_fp_empty_ref_scans"]),
            "baseline_specificity": b_aud["empty_ref_specificity"],
            "tta8_specificity": t_aud["empty_ref_specificity"],
        }

    return {
        "case_id": cid,
        "patient_id": "BraTS-GLI-02092",
        "n_scans_in_patient": n_scans_in_patient,
        "n_patients_in_val": n_patients_in_val,
        "ref_et_voxels": int(np.count_nonzero(ref == 3)),
        "baseline_et_pred_voxels": int(np.count_nonzero(p_base == 3)),
        "tta8_et_pred_voxels": int(np.count_nonzero(p_tta == 3)),
        "tta8_et_voxel_details": voxel_details,
        "baseline_region_dices": {
            r: {
                "state": b_cr["primary_regions"][r]["state"],
                "dice": round(float(b_cr["primary_regions"][r]["dice"]), 6),
            }
            for r in PRIMARY_REGIONS_V2
        },
        "tta8_region_dices": {
            r: {
                "state": t_cr["primary_regions"][r]["state"],
                "dice": round(float(t_cr["primary_regions"][r]["dice"]), 6),
            }
            for r in PRIMARY_REGIONS_V2
        },
        "macro4_all_decomposition": {
            "case_baseline": round(float(b_cr["primary_macro_4"]["dice_all"]), 6),
            "case_tta8": round(float(t_cr["primary_macro_4"]["dice_all"]), 6),
            "case_delta": round(delta_case_m4, 6),
            "patient_02092_contribution": round(delta_case_m4 / n_scans_in_patient, 6),
            "cohort_total_delta": round(delta_cohort_m4, 6),
            "case_contribution_to_cohort_delta": round(case_contrib_cohort_m4, 6),
            "case_share_of_cohort_delta_pct": round(100.0 * case_contrib_cohort_m4 / delta_cohort_m4, 2),
            "pure_et_tc_flip_contribution_to_cohort_delta": round(pure_et_tc_flip_contrib_m4, 6),
            "pure_et_tc_flip_share_of_cohort_delta_pct": round(100.0 * pure_et_tc_flip_contrib_m4 / delta_cohort_m4, 2),
            "remaining_40_scans_net_cohort_delta": round(delta_cohort_m4 - case_contrib_cohort_m4, 6),
        },
        "penalized_hd95_decomposition": {
            "case_baseline_mm": round(b_pen_case, 3),
            "case_tta8_mm": round(t_pen_case, 3),
            "case_delta_mm": round(t_pen_case - b_pen_case, 3),
            "cohort_total_delta_mm": round(delta_cohort_pen_hd95, 3),
            "case_contribution_to_cohort_delta_mm": round(case_contrib_pen_hd95, 3),
            "case_share_of_cohort_delta_pct": round(100.0 * case_contrib_pen_hd95 / delta_cohort_pen_hd95, 2),
        },
        "fp_voxel_burden_vs_scan_specificity": fp_burden_vs_specificity,
    }


def select_tta_overlay_cases_v2(
    *,
    base_eval: Mapping[str, Any],
    tta_eval: Mapping[str, Any],
    comp: Mapping[str, Any],
) -> List[Dict[str, Any]]:
    """Deterministically select 4 matched native overlay cases covering regressions & improvements."""
    top_reg = comp["scan_level_extremes"]["top_5_regressions"]
    top_imp = comp["scan_level_extremes"]["top_5_improvements"]

    # 1. Largest regression overall (BraTS-GLI-02092-105, empty-ref 2-voxel ET flip)
    reg_empty = top_reg[0]
    # 2. Largest present-ref regression (2nd regression: BraTS-GLI-02103-102)
    reg_pres = top_reg[1]
    # 3. Largest scan-level Macro-4 improvement (BraTS-GLI-02103-100)
    imp_top = top_imp[0]

    # 4. Largest RC empty-reference FP voxel reduction across the 5 empty-RC scans
    b_rc_fp = {c["case_id"]: int(c["fp_voxels"]) for c in base_eval["empty_reference_fp_audit"]["RC"]["fp_cases"]}
    t_rc_fp = {c["case_id"]: int(c["fp_voxels"]) for c in tta_eval["empty_reference_fp_audit"]["RC"]["fp_cases"]}
    rc_red_cid = max(sorted(b_rc_fp.keys()), key=lambda cid: (b_rc_fp[cid] - t_rc_fp.get(cid, 0), cid))

    return [
        {
            "role": "largest_regression_empty_et_fp",
            "title": "Largest Regression: 2-Voxel ET Flip on ET-Empty Reference",
            "case_id": str(reg_empty["case_id"]),
            "patient_id": str(reg_empty["patient_id"]),
            "focus_region": "ET_FP_2VOX",
            "delta_macro4_all": float(reg_empty["delta"]),
            "selection_rule": "Top-1 scan regression on Macro-4 All-State Dice (baseline vs TTA)",
        },
        {
            "role": "present_ref_regression",
            "title": "Largest Present-Reference Regression",
            "case_id": str(reg_pres["case_id"]),
            "patient_id": str(reg_pres["patient_id"]),
            "focus_region": "ET",
            "delta_macro4_all": float(reg_pres["delta"]),
            "selection_rule": "Top-2 scan regression (largest regression among present-reference scans)",
        },
        {
            "role": "largest_improvement",
            "title": "Largest Scan-Level Macro-4 Improvement Under Mirror TTA",
            "case_id": str(imp_top["case_id"]),
            "patient_id": str(imp_top["patient_id"]),
            "focus_region": "RC",
            "delta_macro4_all": float(imp_top["delta"]),
            "selection_rule": "Top-1 scan improvement on Macro-4 All-State Dice (baseline vs TTA)",
        },
        {
            "role": "largest_rc_empty_ref_fp_reduction",
            "title": "Largest RC Empty-Reference FP Voxel Reduction Under Mirror TTA",
            "case_id": rc_red_cid,
            "patient_id": rc_red_cid.rsplit("-", 1)[0],
            "focus_region": "RC_FP",
            "baseline_rc_fp_voxels": b_rc_fp[rc_red_cid],
            "tta8_rc_fp_voxels": t_rc_fp.get(rc_red_cid, 0),
            "selection_rule": "Argmax empty-reference RC FP voxel reduction across the 5 empty-RC scans",
        },
    ]


def build_swin_unetr_tta_review_summary_v2(repo_root: Path) -> Dict[str, Any]:
    """Build complete verified read-only review summary for SwinUNETR 8-view mirror TTA."""
    paths = default_swin_unetr_tta_review_paths_v2(repo_root)
    artifact_ver = verify_tta_recovered_artifacts_v2(repo_root)

    base_eval = _load_json(paths["base_run_dir"] / "native_val_eval_best.json")
    tta_eval = _load_json(paths["tta_run_dir"] / "native_val_eval_best_mirror_tta8.json")
    comp = _load_json(paths["tta_run_dir"] / "baseline_vs_tta8_comparison.json")

    inv_02092 = investigate_02092_105_regression_v2(base_eval=base_eval, tta_eval=tta_eval, paths=paths)
    overlays = select_tta_overlay_cases_v2(base_eval=base_eval, tta_eval=tta_eval, comp=comp)

    # Verify exact headline numbers from full-precision JSONs
    base_m4_all = float(base_eval["selection_score"])
    tta_m4_all = float(tta_eval["selection_score"])
    base_m4_pres = float(base_eval["primary_macro_4"]["dice_present_ref"]["patient_averaged"]["mean"])
    tta_m4_pres = float(tta_eval["primary_macro_4"]["dice_present_ref"]["patient_averaged"]["mean"])
    base_rc_pres = float(base_eval["per_region_metrics"]["RC"]["dice_present_ref_patient_avg"]["mean"])
    tta_rc_pres = float(tta_eval["per_region_metrics"]["RC"]["dice_present_ref_patient_avg"]["mean"])

    return {
        "review_version": SWIN_TTA_REVIEW_V2_VERSION,
        "read_only_analysis": True,
        "outer_test_locked": True,
        "reference_decision": (
            "Preserve ordinary 1-view inference (Macro-4 All-State Dice 0.6581058633) as the current "
            "SwinUNETR Fold 0 reference under the predeclared primary metric. Mirror TTA produced mixed "
            "results with no overall improvement in this single-seed Fold 0 development experiment."
        ),
        "artifact_verification": artifact_ver,
        "verified_headline_exact": {
            "baseline_macro4_all_dice": base_m4_all,
            "tta8_macro4_all_dice": tta_m4_all,
            "delta_macro4_all_dice": tta_m4_all - base_m4_all,
            "baseline_macro4_pres_dice": base_m4_pres,
            "tta8_macro4_pres_dice": tta_m4_pres,
            "delta_macro4_pres_dice": tta_m4_pres - base_m4_pres,
            "baseline_rc_pres_dice": base_rc_pres,
            "tta8_rc_pres_dice": tta_rc_pres,
            "delta_rc_pres_dice": tta_rc_pres - base_rc_pres,
            "baseline_penalized_macro4_hd95_mm": float(base_eval["primary_macro_4"]["hd95_penalized_mm"]["patient_averaged"]["mean"]),
            "tta8_penalized_macro4_hd95_mm": float(tta_eval["primary_macro_4"]["hd95_penalized_mm"]["patient_averaged"]["mean"]),
            "tta8_eval_seconds": float(tta_eval["eval_seconds"]),
            "tta8_eval_minutes": round(float(tta_eval["eval_seconds"]) / 60.0, 2),
            "baseline_eval_seconds": float(base_eval["eval_seconds"]),
            "baseline_peak_allocated_mb": float(base_eval["peak_allocated_mb"]),
            "tta8_peak_allocated_mb": float(tta_eval["peak_allocated_mb"]),
            "tta8_peak_reserved_mb": float(tta_eval["peak_reserved_mb"]),
        },
        "baseline_vs_tta8_comparison": comp,
        "regression_02092_105_investigation": inv_02092,
        "selected_overlay_cases": overlays,
        "dataset_provenance_disclosure": tta_eval["tta_config"]["dataset_provenance"],
    }


# ══════════════════════════════════════════════════════════════════════════════
# CONCISE COMPARISON PLOTS & MATCHED NATIVE-SPACE OVERLAYS (PRIVATE outputs/)
# ══════════════════════════════════════════════════════════════════════════════

def _plot_region_and_patient_deltas(summary: Mapping[str, Any], out_path: Path) -> Path:
    comp = summary["baseline_vs_tta8_comparison"]
    regs = ["Macro-4", "ET", "TC", "WT", "RC", "NETC", "SNFH"]

    base_all = [comp["headline_macro_4"]["dice_all_baseline"]] + [
        comp["per_region_comparison"][r]["dice_all_baseline"] for r in regs[1:]
    ]
    tta_all = [comp["headline_macro_4"]["dice_all_tta8"]] + [
        comp["per_region_comparison"][r]["dice_all_tta8"] for r in regs[1:]
    ]
    base_pres = [comp["headline_macro_4"]["dice_present_ref_baseline"]] + [
        comp["per_region_comparison"][r]["dice_present_ref_baseline"] for r in regs[1:]
    ]
    tta_pres = [comp["headline_macro_4"]["dice_present_ref_tta8"]] + [
        comp["per_region_comparison"][r]["dice_present_ref_tta8"] for r in regs[1:]
    ]

    fig, axes = plt.subplots(1, 2, figsize=(16.0, 5.6), dpi=160)

    # Panel A: Regional Baseline vs TTA (Bars = All-State, Diamonds = Present-Ref)
    ax0 = axes[0]
    x = np.arange(len(regs))
    w = 0.34
    b1 = ax0.bar(x - w / 2, base_all, width=w, color="#1f77b4", edgecolor="#222", lw=0.6, label="Baseline 1-View (All-State)")
    b2 = ax0.bar(x + w / 2, tta_all, width=w, color="#ff7f0e", edgecolor="#222", lw=0.6, label="Mirror TTA 8-View (All-State)")
    ax0.scatter(x - w / 2, base_pres, color="#0b2e59", marker="D", s=26, zorder=5, label="Present-Ref (Baseline)")
    ax0.scatter(x + w / 2, tta_pres, color="#8c2d04", marker="o", s=26, zorder=5, label="Present-Ref (TTA)")
    for idx, (ba, ta) in enumerate(zip(base_all, tta_all)):
        d = ta - ba
        col = "#1b7837" if d > 0 else "#b2182b"
        ax0.text(idx, max(ba, ta, base_pres[idx], tta_pres[idx]) + 0.025, f"{d:+.3f}", ha="center", va="bottom", fontsize=8.0, fontweight="bold", color=col)
    ax0.set_title("A. Regional & Macro-4 Dice: Baseline vs. 8-View Mirror TTA\n(Top labels = All-State Delta; Markers = Present-Ref)", fontsize=10.8, fontweight="bold")
    ax0.set_xticks(x)
    ax0.set_xticklabels(regs, fontweight="bold")
    ax0.set_ylabel("Patient-Averaged Dice")
    ax0.set_ylim(0.0, 1.08)
    ax0.grid(True, axis="y", alpha=0.25)
    ax0.legend(loc="lower right", fontsize=7.8, framealpha=0.92)

    # Panel B: Patient-Level Deltas (4 Improved vs 4 Regressed)
    ax1 = axes[1]
    pt_rows = comp["patient_level_comparison"]["rows"]
    pids = [r["patient_id"].replace("BraTS-GLI-", "") for r in pt_rows]
    d_all = [float(r["macro4_all_delta"]) for r in pt_rows]
    d_pres = [float(r["macro4_pres_delta"]) for r in pt_rows]
    xp = np.arange(len(pids))
    cols = ["#1b7837" if v > 0 else "#b2182b" for v in d_all]
    bars = ax1.bar(xp - 0.17, d_all, width=0.33, color=cols, alpha=0.88, edgecolor="#222", lw=0.6, label="Delta Macro-4 All-State")
    ax1.bar(xp + 0.17, d_pres, width=0.33, color="#636363", alpha=0.65, edgecolor="#222", lw=0.6, label="Delta Macro-4 Present-Ref")
    ax1.axhline(0.0, color="#222222", lw=1.0)
    for b, v in zip(bars, d_all):
        va = "bottom" if v >= 0 else "top"
        yoff = 0.003 if v >= 0 else -0.003
        ax1.text(b.get_x() + b.get_width() / 2.0, v + yoff, f"{v:+.4f}", ha="center", va=va, fontsize=7.6, fontweight="bold")
    ax1.annotate(
        "02092-105:\n2 ET vox -> -0.1000\npatient shift",
        xy=(0 - 0.17, d_all[0]),
        xytext=(1.1, -0.085),
        fontsize=8.0,
        bbox=dict(boxstyle="round,pad=0.3", fc="#fff3cd", ec="#b2182b", lw=0.8),
        arrowprops=dict(arrowstyle="->", color="#b2182b", lw=1.1),
    )
    ax1.set_title("B. Patient-Level Macro-4 Deltas (TTA - Baseline)\n(4 Improved, 4 Regressed; Mixed Results)", fontsize=10.8, fontweight="bold")
    ax1.set_xticks(xp)
    ax1.set_xticklabels(pids, fontsize=9.0, fontweight="bold")
    ax1.set_ylabel("Dice Delta (TTA - Baseline)")
    ax1.set_ylim(-0.125, 0.032)
    ax1.grid(True, axis="y", alpha=0.25)
    ax1.legend(loc="lower right", fontsize=8.0, framealpha=0.92)

    fig.suptitle(
        "Controlled SwinUNETR Ep-28 Mirror TTA vs. Baseline (Fold 0 Inner Val: 8 Groups / 41 Scans; Outer Test Locked)",
        fontsize=12.0,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(out_path), bbox_inches="tight")
    plt.close(fig)
    return out_path


def _plot_hd95_fp_and_decomposition(summary: Mapping[str, Any], out_path: Path) -> Path:
    comp = summary["baseline_vs_tta8_comparison"]
    inv = summary["regression_02092_105_investigation"]

    fig, axes = plt.subplots(1, 3, figsize=(17.2, 5.2), dpi=160)
    regs = ["ET", "TC", "WT", "RC", "NETC"]
    x = np.arange(len(regs))
    w = 0.34

    # Panel A: Defined-Only HD95 (with contributing scan counts) & Penalized HD95
    ax0 = axes[0]
    b_def = [float(comp["per_region_comparison"][r]["defined_only_hd95_baseline_mm"]) for r in regs]
    t_def = [float(comp["per_region_comparison"][r]["defined_only_hd95_tta8_mm"]) for r in regs]
    b_cnt = [int(comp["per_region_comparison"][r]["defined_only_hd95_baseline_counts"]["n_scans"]) for r in regs]
    t_cnt = [int(comp["per_region_comparison"][r]["defined_only_hd95_tta8_counts"]["n_scans"]) for r in regs]
    bars1 = ax0.bar(x - w / 2, b_def, width=w, color="#1f77b4", edgecolor="#222", lw=0.5, label="Baseline Def-HD95")
    bars2 = ax0.bar(x + w / 2, t_def, width=w, color="#ff7f0e", edgecolor="#222", lw=0.5, label="TTA-8 Def-HD95")
    for b, v, cnt in zip(bars1, b_def, b_cnt):
        ax0.text(b.get_x() + b.get_width() / 2, v + 0.4, f"{cnt}", ha="center", va="bottom", fontsize=7.0)
    for b, v, cnt in zip(bars2, t_def, t_cnt):
        ax0.text(b.get_x() + b.get_width() / 2, v + 0.4, f"{cnt}", ha="center", va="bottom", fontsize=7.0)
    ax0.set_title("A. Defined-Only HD95 (mm)\n(Numbers = contributing scans; excludes FN/FP)", fontsize=10.0, fontweight="bold")
    ax0.set_xticks(x)
    ax0.set_xticklabels(regs, fontweight="bold")
    ax0.set_ylabel("Defined-Only HD95 (mm)")
    ax0.set_ylim(0, 27.5)
    ax0.grid(True, axis="y", alpha=0.25)
    ax0.legend(loc="upper right", fontsize=7.8)

    # Panel B: Penalized HD95 (337 mm penalty)
    ax1 = axes[1]
    b_pen = [float(comp["per_region_comparison"][r]["penalized_hd95_baseline_mm"]) for r in regs]
    t_pen = [float(comp["per_region_comparison"][r]["penalized_hd95_tta8_mm"]) for r in regs]
    ax1.bar(x - w / 2, b_pen, width=w, color="#1f77b4", edgecolor="#222", lw=0.5, label="Baseline Pen-HD95")
    ax1.bar(x + w / 2, t_pen, width=w, color="#ff7f0e", edgecolor="#222", lw=0.5, label="TTA-8 Pen-HD95")
    for i, (bv, tv) in enumerate(zip(b_pen, t_pen)):
        d = tv - bv
        col = "#1b7837" if d < 0 else "#b2182b"
        ax1.text(i, max(bv, tv) + 1.5, f"{d:+.1f}", ha="center", va="bottom", fontsize=7.6, fontweight="bold", color=col)
    ax1.set_title("B. Penalized HD95 (mm, 337 mm cap)\n(Macro-4: 56.32 -> 60.82 mm; +4.50 mm)", fontsize=10.0, fontweight="bold")
    ax1.set_xticks(x)
    ax1.set_xticklabels(regs, fontweight="bold")
    ax1.set_ylabel("Penalized HD95 (mm)")
    ax1.set_ylim(0, 108)
    ax1.grid(True, axis="y", alpha=0.25)
    ax1.legend(loc="upper right", fontsize=7.8)

    # Panel C: Empty-Ref FP Voxel Burden Change (%) vs Scan-Level FP Count + 02092-105 Decomposition
    ax2 = axes[2]
    fp_map = inv["fp_voxel_burden_vs_scan_specificity"]
    z4 = comp["all_four_zero_mri_fg"]
    et_b, et_t = fp_map["ET"]["baseline_fp_voxels"], fp_map["ET"]["tta8_fp_voxels"]
    rc_b, rc_t = fp_map["RC"]["baseline_fp_voxels"], fp_map["RC"]["tta8_fp_voxels"]
    nc_b, nc_t = fp_map["NETC"]["baseline_fp_voxels"], fp_map["NETC"]["tta8_fp_voxels"]
    z4_b, z4_t = int(z4["baseline_voxels"]), int(z4["tta8_voxels"])
    cats = [
        f"ET\n({fp_map['ET']['baseline_fp_scans']}->{fp_map['ET']['tta8_fp_scans']} sc)",
        f"RC\n({fp_map['RC']['baseline_fp_scans']}->{fp_map['RC']['tta8_fp_scans']} sc)",
        f"NETC\n({fp_map['NETC']['baseline_fp_scans']}->{fp_map['NETC']['tta8_fp_scans']} sc)",
        "All-4-Zero\nMRI FG",
    ]
    pct_deltas = [
        100.0 * (et_t - et_b) / float(et_b),
        100.0 * (rc_t - rc_b) / float(rc_b),
        100.0 * (nc_t - nc_b) / float(nc_b),
        100.0 * (z4_t - z4_b) / float(z4_b),
    ]
    abs_labels = [
        f"{et_t - et_b:+d}v\n({et_b}->{et_t})",
        f"{rc_t - rc_b:+,d}v\n({rc_b / 1000.0:.1f}k->{rc_t / 1000.0:.1f}k)",
        f"{nc_t - nc_b:+d}v\n({nc_b}->{nc_t})",
        f"{z4_t - z4_b:+d}v\n({z4_b}->{z4_t})",
    ]
    c2 = ["#1b7837" if v < 0 else "#b2182b" for v in pct_deltas]
    xb = np.arange(len(cats))
    b3 = ax2.bar(xb, pct_deltas, width=0.52, color=c2, alpha=0.85, edgecolor="#222", lw=0.6)
    ax2.axhline(0.0, color="#222", lw=1.0)
    for b, v, lbl in zip(b3, pct_deltas, abs_labels):
        va = "bottom" if v >= 0 else "top"
        yoff = 1.8 if v >= 0 else -1.8
        ax2.text(b.get_x() + b.get_width() / 2, v + yoff, lbl, ha="center", va=va, fontsize=7.5, fontweight="bold")
    ax2.set_title("C. Empty-Ref FP Voxel Burden Change (%)\n(Note: Voxel Burden != Scan-Level Specificity)", fontsize=10.0, fontweight="bold")
    ax2.set_xticks(xb)
    ax2.set_xticklabels(cats, fontsize=8.5, fontweight="bold")
    ax2.set_ylabel("Voxel Burden Change (%)")
    ax2.set_ylim(-42, 65)
    ax2.grid(True, axis="y", alpha=0.25)

    m4d = inv["macro4_all_decomposition"]
    fig.suptitle(
        f"HD95, Empty-Reference FP Burden vs. Specificity & 02092-105 Impact "
        f"(2 ET voxels = {m4d['pure_et_tc_flip_contribution_to_cohort_delta']:+.4f} / {m4d['cohort_total_delta']:+.4f} = "
        f"{m4d['pure_et_tc_flip_share_of_cohort_delta_pct']:.1f}% of Cohort Macro-4 Drop)",
        fontsize=11.4,
        fontweight="bold",
        y=1.03,
    )
    fig.tight_layout()
    fig.savefig(str(out_path), bbox_inches="tight")
    plt.close(fig)
    return out_path


def _plot_tta_matched_overlay(
    case_spec: Mapping[str, Any],
    paths: Mapping[str, Path],
    out_path: Path,
) -> Path:
    """Render a matched 4-panel native overlay (MRI, GT, Baseline 1-View, Mirror TTA 8-View)."""
    cid = str(case_spec["case_id"])
    focus = str(case_spec["focus_region"])

    cpaths = resolve_case_paths_v2(paths["raw_data_dir"] / cid, cid, require_label=True)
    t1c = np.asarray(nib.load(str(cpaths["t1c"])).dataobj, dtype=np.float32)
    t2f = np.asarray(nib.load(str(cpaths["t2f"])).dataobj, dtype=np.float32)
    ref = np.asarray(nib.load(str(cpaths["seg"])).dataobj, dtype=np.uint8)
    p_base = np.asarray(nib.load(str(paths["base_run_dir"] / "native_preds_best" / f"{cid}_pred.nii.gz")).dataobj, dtype=np.uint8)
    p_tta = np.asarray(nib.load(str(paths["tta_run_dir"] / "native_preds_tta8" / f"{cid}_pred.nii.gz")).dataobj, dtype=np.uint8)

    if focus == "ET_FP_2VOX" and (p_tta == 3).any():
        focus_mask = p_tta == 3
        bg_vol, bg_name = t1c, "T1c"
    elif focus == "ET" and (ref == 3).any():
        focus_mask = ref == 3
        bg_vol, bg_name = t1c, "T1c"
    elif focus == "RC" and (ref == 4).any():
        focus_mask = ref == 4
        bg_vol, bg_name = t2f, "T2-FLAIR"
    elif focus == "RC_FP" and (p_base == 4).any():
        focus_mask = p_base == 4
        bg_vol, bg_name = t2f, "T2-FLAIR"
    else:
        focus_mask = ref > 0
        bg_vol, bg_name = t1c, "T1c"

    z_idx = int(np.argmax(focus_mask.sum(axis=(0, 1))))
    brain_2d = (t1c[:, :, z_idx] != 0) | (t2f[:, :, z_idx] != 0)
    ys, xs = np.where(brain_2d)
    pad = 8
    y0, y1 = max(0, int(ys.min()) - pad), min(ref.shape[0], int(ys.max()) + pad + 1)
    x0, x1 = max(0, int(xs.min()) - pad), min(ref.shape[1], int(xs.max()) + pad + 1)
    bg_2d = _window_mri_volume(bg_vol)[y0:y1, x0:x1, z_idx]

    # For ET_FP_2VOX, add a 5th zoomed panel centered tightly on the exact 2 ET voxels!
    has_zoom = focus == "ET_FP_2VOX" and (p_tta[:, :, z_idx] == 3).any()
    n_cols = 5 if has_zoom else 4
    fig, axes = plt.subplots(1, n_cols, figsize=(3.9 * n_cols, 4.1), dpi=160)

    panels = [
        (f"Native {bg_name}\n(z={z_idx})", None, bg_2d),
        ("Reference GT\n(Labels 1-4)", ref[y0:y1, x0:x1, z_idx], bg_2d),
        ("Baseline 1-View\n(Ep 28 Frozen)", p_base[y0:y1, x0:x1, z_idx], bg_2d),
        ("Mirror TTA 8-View\n(Ep 28 Frozen)", p_tta[y0:y1, x0:x1, z_idx], bg_2d),
    ]

    for ax, (ptitle, seg_2d, img_2d) in zip(axes[:4], panels):
        if seg_2d is None:
            ax.imshow(np.rot90(img_2d), cmap="gray", vmin=0.0, vmax=1.0)
        else:
            rgb = _compose_5class_overlay(np.rot90(img_2d), np.rot90(seg_2d), alpha=0.52)
            ax.imshow(rgb)
            _draw_contours(ax, np.rot90(seg_2d), linewidth=0.9)
            if focus in ("ET_FP_2VOX", "ET"):
                lbl_txt = f"slice ET={int((seg_2d == 3).sum())}v"
            else:
                lbl_txt = f"slice RC={int((seg_2d == 4).sum())}v"
            ax.text(
                0.03, 0.04, lbl_txt, transform=ax.transAxes, color="white", fontsize=8.0,
                bbox=dict(facecolor="black", alpha=0.68, pad=1.5, edgecolor="none"),
            )
        ax.set_title(ptitle, fontsize=9.4, fontweight="bold")
        ax.axis("off")

    if has_zoom:
        # Zoom +/- 20 pixels around the 2 ET voxels in rotated coordinates
        rot_img = np.rot90(bg_2d)
        rot_seg = np.rot90(p_tta[y0:y1, x0:x1, z_idx])
        ey, ex = np.where(rot_seg == 3)
        cy, cx = int(np.round(ey.mean())), int(np.round(ex.mean()))
        r = 22
        zy0, zy1 = max(0, cy - r), min(rot_img.shape[0], cy + r + 1)
        zx0, zx1 = max(0, cx - r), min(rot_img.shape[1], cx + r + 1)
        axz = axes[4]
        axz.imshow(_compose_5class_overlay(rot_img[zy0:zy1, zx0:zx1], rot_seg[zy0:zy1, zx0:zx1], alpha=0.65))
        _draw_contours(axz, rot_seg[zy0:zy1, zx0:zx1], linewidth=1.2)
        axz.set_title("TTA Zoom on 2 ET Voxels\n(45x45 px crop)", fontsize=9.4, fontweight="bold", color="#b2182b")
        axz.axis("off")

    legend_handles = [
        plt.Line2D(
            [0], [0], marker="s", color="w", label=BRATS_LABELS[lbl]["short"],
            markerfacecolor=BRATS_LABELS[lbl]["hex"], markeredgecolor=BRATS_LABELS[lbl]["edge"], markersize=8,
        )
        for lbl in (1, 2, 3, 4)
    ]
    fig.legend(handles=legend_handles, loc="lower center", ncol=4, fontsize=8.5, frameon=True, bbox_to_anchor=(0.5, -0.02))
    fig.suptitle(
        f"{case_spec['title']} — {cid} (Native Axial Slice z={z_idx}; Saved Predictions Only, Outer Test Locked)",
        fontsize=11.0,
        fontweight="bold",
        y=1.03,
    )
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(out_path), bbox_inches="tight")
    plt.close(fig)
    return out_path


def generate_swin_unetr_tta_review_figures_v2(
    summary: Mapping[str, Any],
    repo_root: Path,
    *,
    out_dir: Optional[Path] = None,
) -> Dict[str, str]:
    """Generate all 6 TTA review figures into private ignored outputs/."""
    paths = default_swin_unetr_tta_review_paths_v2(repo_root)
    fig_dir = (Path(out_dir) if out_dir is not None else paths["review_out_dir"]) / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    figs: Dict[str, str] = {
        "01_region_and_patient_deltas": str(
            _plot_region_and_patient_deltas(summary, fig_dir / "01_tta_vs_baseline_region_and_patient.png")
        ),
        "02_hd95_fp_and_decomposition": str(
            _plot_hd95_fp_and_decomposition(summary, fig_dir / "02_tta_hd95_fp_burden_and_decomposition.png")
        ),
    }
    for idx, spec in enumerate(summary["selected_overlay_cases"], start=3):
        fname = f"{idx:02d}_overlay_{spec['role']}_{spec['case_id']}.png"
        figs[f"{idx:02d}_{spec['role']}"] = str(_plot_tta_matched_overlay(spec, paths, fig_dir / fname))
    return figs


def run_swin_unetr_tta_results_review_v2(
    repo_root: Path,
    *,
    out_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    """Run complete read-only SwinUNETR mirror-TTA review and write private summary + figures."""
    paths = default_swin_unetr_tta_review_paths_v2(repo_root)
    target = Path(out_dir) if out_dir is not None else paths["review_out_dir"]
    target.mkdir(parents=True, exist_ok=True)

    summary = build_swin_unetr_tta_review_summary_v2(repo_root)
    summary["figures"] = generate_swin_unetr_tta_review_figures_v2(summary, repo_root, out_dir=target)
    _write_json_atomic(target / "swin_unetr_tta_results_review_summary.json", summary)
    return summary


__all__ = [
    "SWIN_TTA_REVIEW_V2_VERSION",
    "build_swin_unetr_tta_review_summary_v2",
    "default_swin_unetr_tta_review_paths_v2",
    "generate_swin_unetr_tta_review_figures_v2",
    "investigate_02092_105_regression_v2",
    "run_swin_unetr_tta_results_review_v2",
    "select_tta_overlay_cases_v2",
    "verify_tta_recovered_artifacts_v2",
]
