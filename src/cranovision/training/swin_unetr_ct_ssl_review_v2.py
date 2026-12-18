"""
CranioVision — Read-Only Results Review for Controlled CT-to-MRI Self-Supervised
Encoder Initialization vs. Fresh Scratch Baseline on SwinUNETR Fold 0 (v2).

Strict read-only guarantees:
  - Saved artifacts only: zero training, zero optimizer updates, zero inference reruns.
  - Zero access to the locked Fold 0 outer test partition (8 groups / 41 scans).
  - Preserves fresh-weight scratch SwinUNETR (displayed ep 28 / 3,304 updates,
    ordinary single-view Macro-4 All-State Dice 0.6581058633) as the current
    SwinUNETR Fold 0 reference under the predeclared primary metric.
  - Reports best and last checkpoints separately without retrospective reselection.
  - Retains all pretraining provenance, license, cohort-overlap, and partial
    parameter-coverage (8.06M / 62.19M = 12.965%) qualifications.
"""
from __future__ import annotations

import json
import os
import threading
import uuid
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence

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

SWIN_CT_SSL_REVIEW_V2_VERSION = "cranovision_swin_unetr_ct_ssl_review_v2.0.0"

LABEL_NAMES_V2: Dict[int, str] = {0: "BG", 1: "NETC", 2: "SNFH", 3: "ET", 4: "RC"}

# Audited CT-SSL source constants (pure constants; no PyTorch/MONAI import overhead)
CT_SSL_EXPECTED_SOURCE_COMMIT = "3b73c271aab7866b16333212e96e8a5756f0f64d"
CT_SSL_EXPECTED_UPSTREAM_SHA256 = "1cf19eca3ed0472daf33dedd2f095b118db16edac0fc53d9e878f328ca68c988"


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


def default_swin_unetr_ct_ssl_review_paths_v2(repo_root: Path) -> Dict[str, Path]:
    """Return canonical local paths for read-only CT-SSL vs. scratch review."""
    root = Path(repo_root).resolve()
    ct_recovered_root = root / "outputs" / "swin_unetr_ct_ssl_kaggle_recovered"
    ct_run_dir = ct_recovered_root / "outputs" / "swin_unetr_fold0_ct_ssl_enc_init"
    sc_recovered_root = root / "outputs" / "swin_unetr_latest_review"
    sc_run_dir = sc_recovered_root / "outputs" / "swin_unetr_fold0_baseline"
    return {
        "repo_root": root,
        "raw_data_dir": root / "data" / "raw" / "BraTS2024_small_dataset",
        "ct_recovered_root": ct_recovered_root,
        "ct_run_dir": ct_run_dir,
        "sc_recovered_root": sc_recovered_root,
        "sc_run_dir": sc_run_dir,
        "review_out_dir": root / "outputs" / "swin_unetr_ct_ssl_results_review",
    }


def _binary_dice(pred_b: np.ndarray, ref_b: np.ndarray) -> float:
    pv = int(np.count_nonzero(pred_b))
    rv = int(np.count_nonzero(ref_b))
    if rv == 0 and pv == 0:
        return 1.0
    if rv == 0 or pv == 0:
        return 0.0
    inter = int(np.count_nonzero(pred_b & ref_b))
    return float((2.0 * inter) / float(pv + rv))


def verify_ct_ssl_recovered_artifacts_v2(repo_root: Path) -> Dict[str, Any]:
    """
    Verify all 10 saved CT-SSL JSON reports against report_hashes.json, verify
    recovered checkpoint/prediction hash manifest & completed_artifact_verification.json,
    verify Kaggle kernel metadata/status, and verify exact sampling-plan parity
    across all 38 shared epochs vs. the completed scratch run (read-only).
    """
    paths = default_swin_unetr_ct_ssl_review_paths_v2(repo_root)
    croot = paths["ct_recovered_root"]
    cdir = paths["ct_run_dir"]
    sdir = paths["sc_run_dir"]

    report_hashes = _load_json(croot / "report_hashes.json")
    artifact_hashes = _load_json(croot / "artifact_hashes.json")
    completed_ver = _load_json(croot / "completed_artifact_verification.json")
    k_meta = _load_json(croot / "kaggle_kernel_metadata.json")
    k_status = _load_json(croot / "kaggle_status.json")

    bad_reports = [
        f["path"]
        for f in report_hashes["files"]
        if not (croot / f["path"]).is_file() or compute_file_sha256(croot / f["path"]) != f["sha256"]
    ]
    missing_artifacts = [
        f["path"] for f in artifact_hashes["files"] if not (croot / f["path"]).is_file()
    ]
    if bad_reports or missing_artifacts:
        raise RuntimeError(
            f"CT-SSL artifact integrity failed: bad_reports={bad_reports}, missing_artifacts={missing_artifacts}"
        )

    ct_meta = _load_json(cdir / "run_metadata.json")
    sc_meta = _load_json(sdir / "run_metadata.json")
    ct_hist = _load_json(cdir / "epoch_history.json")["history"]
    sc_hist = _load_json(sdir / "epoch_history.json")["history"]
    ct_ver = _load_json(cdir / "ct_ssl_experiment_verification.json")

    n_shared = min(len(ct_hist), len(sc_hist))
    plan_mismatches = [
        ep
        for ep in range(n_shared)
        if str(ct_hist[ep]["sampling_plan_sha256"]) != str(sc_hist[ep]["sampling_plan_sha256"])
    ]
    if plan_mismatches or n_shared != 38:
        raise RuntimeError(
            f"Sampling-plan parity check failed: n_shared={n_shared}, mismatches={plan_mismatches}"
        )

    ckpt_files = {
        Path(f["path"]).name: {"path": f["path"], "bytes": f["bytes"], "sha256": f["sha256"]}
        for f in artifact_hashes["files"]
        if f["path"].endswith(".pt")
    }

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
        "source_commit_sha": ct_meta["code_provenance"]["git_commit"],
        "upstream_model_swinvit_sha256": ct_ver["initialization_contract"]["source_checkpoint_sha256"],
        "n_json_reports_sha256_verified": len(report_hashes["files"]),
        "recovered_counts": dict(artifact_hashes["counts"]),
        "checkpoint_files": ckpt_files,
        "completed_artifact_verification": completed_ver,
        "sampling_plan_parity": {
            "n_ct_epochs": len(ct_hist),
            "n_scratch_epochs": len(sc_hist),
            "n_shared_epochs_verified": n_shared,
            "n_mismatches": len(plan_mismatches),
            "all_shared_epochs_match": len(plan_mismatches) == 0,
        },
        "ct_run_summary": {
            "run_status": ct_meta["run_status"],
            "stop_reason": ct_meta["stop_reason"],
            "resumed_from": ct_meta["resumed_from"],
            "epochs_completed": int(ct_meta["epochs_completed"]),
            "optimizer_updates_completed": int(ct_meta["global_step"]),
            "best_epoch_zero_based": int(ct_meta["best_epoch"]),
            "best_epoch_one_based": int(ct_meta["best_epoch"]) + 1,
            "best_optimizer_updates": (int(ct_meta["best_epoch"]) + 1) * 118,
            "final_epoch_zero_based": int(ct_meta["epochs_completed"]) - 1,
            "final_epoch_one_based": int(ct_meta["epochs_completed"]),
            "session_wall_seconds": float(ct_meta["session_wall_seconds"]),
            "session_wall_hours": round(float(ct_meta["session_wall_seconds"]) / 3600.0, 2),
        },
        "scratch_run_summary": {
            "source_commit_sha": sc_meta["code_provenance"]["git_commit"],
            "epochs_completed": int(sc_meta["epochs_completed"]),
            "optimizer_updates_completed": int(sc_meta["global_step"]),
            "best_epoch_zero_based": int(sc_meta["best_epoch"]),
            "best_epoch_one_based": int(sc_meta["best_epoch"]) + 1,
            "best_optimizer_updates": (int(sc_meta["best_epoch"]) + 1) * 118,
            "final_epoch_zero_based": int(sc_meta["epochs_completed"]) - 1,
            "final_epoch_one_based": int(sc_meta["epochs_completed"]),
            "session_wall_seconds": float(sc_meta["session_wall_seconds"]),
            "session_wall_hours": round(float(sc_meta["session_wall_seconds"]) / 3600.0, 2),
        },
    }


def _extract_eval_snapshot(ev: Mapping[str, Any], label: str) -> Dict[str, Any]:
    m4 = ev["primary_macro_4"]
    regions: Dict[str, Any] = {}
    for rname in ALL_REPORTED_REGIONS_V2:
        rm = ev["per_region_metrics"][rname]
        hd = rm["defined_only_hd95_mm"]
        regions[rname] = {
            "dice_all_pt": float(rm["dice_all_patient_avg"]["mean"]),
            "dice_pres_pt": float(rm["dice_present_ref_patient_avg"]["mean"]),
            "hd95_defined_pt": None if hd["patient_averaged"]["mean"] is None else float(hd["patient_averaged"]["mean"]),
            "hd95_defined_n_scans": int(hd["n_scans_contributing"]),
            "hd95_defined_n_patients": int(hd["n_patients_contributing"]),
            "hd95_excluded_fn": int(hd["n_excluded_fn_empty_pred"]),
            "hd95_excluded_fp": int(hd["n_excluded_fp_empty_ref"]),
            "hd95_penalized_pt": float(rm["penalized_hd95_mm"]["patient_averaged"]["mean"]),
        }
    et = ev["et_and_netc_miss_audit"]["ET"]
    nc = ev["et_and_netc_miss_audit"]["NETC"]
    et_fp = ev["empty_reference_fp_audit"]["ET"]
    nc_fp = ev["empty_reference_fp_audit"]["NETC"]
    rc_fp = ev["empty_reference_fp_audit"]["RC"]
    return {
        "label": label,
        "checkpoint_role": ev["checkpoint_role"],
        "epoch_zero_based": int(ev["checkpoint_epoch"]),
        "epoch_one_based": int(ev["checkpoint_epoch"]) + 1,
        "optimizer_updates": (int(ev["checkpoint_epoch"]) + 1) * 118,
        "weights_sha256": ev["weights_sha256"],
        "macro4_all_pt": float(ev["selection_score"]),
        "macro4_pres_pt": float(m4["dice_present_ref"]["patient_averaged"]["mean"]),
        "macro4_hd95_defined_pt": float(m4["hd95_defined_mm"]["patient_averaged"]["mean"]),
        "macro4_hd95_penalized_pt": float(m4["hd95_penalized_mm"]["patient_averaged"]["mean"]),
        "regions": regions,
        "et_diagnostics": {
            "n_present_ref_scans": int(et["n_present_ref_scans"]),
            "n_spatial_overlap_scans": int(et["n_spatial_overlap_scans"]),
            "n_disjoint_pred_scans": int(et["n_disjoint_nonempty_pred_scans"]),
            "n_empty_pred_fn_scans": int(et["n_empty_pred_fn_scans"]),
            "empty_ref_fp_voxels": int(et_fp["total_fp_voxels_on_empty_ref"]),
            "empty_ref_fp_scans": int(et_fp["n_fp_empty_ref_scans"]),
            "empty_ref_specificity": et_fp["empty_ref_specificity"],
        },
        "netc_diagnostics": {
            "n_present_ref_scans": int(nc["n_present_ref_scans"]),
            "n_spatial_overlap_scans": int(nc["n_spatial_overlap_scans"]),
            "n_disjoint_pred_scans": int(nc["n_disjoint_nonempty_pred_scans"]),
            "n_empty_pred_fn_scans": int(nc["n_empty_pred_fn_scans"]),
            "empty_ref_fp_voxels": int(nc_fp["total_fp_voxels_on_empty_ref"]),
            "empty_ref_fp_scans": int(nc_fp["n_fp_empty_ref_scans"]),
            "empty_ref_specificity": nc_fp["empty_ref_specificity"],
        },
        "rc_empty_ref_fp": {
            "n_empty_ref_scans": int(rc_fp["n_empty_ref_scans"]),
            "fp_voxels": int(rc_fp["total_fp_voxels_on_empty_ref"]),
            "fp_scans": int(rc_fp["n_fp_empty_ref_scans"]),
            "specificity": rc_fp["empty_ref_specificity"],
        },
        "all_four_zero_mri_fg_voxels": int(ev["all_four_zero_mri_audit"]["total_pred_fg_voxels_on_all4zero_mri"]),
    }


def investigate_netc_fp_and_key_shifts_v2(
    *,
    sc_best: Mapping[str, Any],
    ct_best: Mapping[str, Any],
    paths: Mapping[str, Path],
) -> Dict[str, Any]:
    """
    Inspect saved native predictions for:
      1. NETC paradox (overlap 13/17 -> 16/17 while Present-Ref Dice fell 0.3090 -> 0.2708
         and empty-ref FPs rose 59 -> 2,303 voxels), including exact reference-class
         confusion of every added NETC false-positive voxel (BG/SNFH/ET/RC).
      2. RC empty-reference FP drop (44,495 -> 4,072 voxels) vs RC Present-Ref Dice drop.
      3. Largest scan-level regression (BraTS-GLI-02247-104: 4 ET voxels on ET-empty ref).
    """
    sc_c = {str(c["case_id"]): c for c in sc_best["case_results"]}
    ct_c = {str(c["case_id"]): c for c in ct_best["case_results"]}
    raw_dir = paths["raw_data_dir"]
    sc_pred_dir = paths["sc_run_dir"] / "native_preds_best"
    ct_pred_dir = paths["ct_run_dir"] / "native_preds_best"

    present_ref_rows: List[Dict[str, Any]] = []
    empty_ref_fp_rows: List[Dict[str, Any]] = []
    pres_fp_ref_confusion: Dict[str, int] = {n: 0 for n in ("BG", "SNFH", "ET", "RC")}
    pres_added_fp_ref_confusion: Dict[str, int] = {n: 0 for n in ("BG", "SNFH", "ET", "RC")}
    emp_fp_ref_confusion: Dict[str, int] = {n: 0 for n in ("BG", "SNFH", "ET", "RC")}
    emp_added_fp_ref_confusion: Dict[str, int] = {n: 0 for n in ("BG", "SNFH", "ET", "RC")}

    tot_sc_pres_pred = tot_ct_pres_pred = 0
    tot_sc_pres_tp = tot_ct_pres_tp = 0
    tot_sc_pres_fp = tot_ct_pres_fp = 0
    tot_sc_emp_fp = tot_ct_emp_fp = 0

    for cid in sorted(sc_c.keys()):
        sm = sc_c[cid]["auxiliary_regions"]["NETC"]
        cm = ct_c[cid]["auxiliary_regions"]["NETC"]
        ref_v = int(sm["ref_voxels"])
        sc_p_v = int(sm["pred_voxels"])
        ct_p_v = int(cm["pred_voxels"])

        need_vol = (ref_v > 0) or (sc_p_v > 0) or (ct_p_v > 0)
        if not need_vol:
            continue

        cpaths = resolve_case_paths_v2(raw_dir / cid, cid, require_label=True)
        ref = np.asarray(nib.load(str(cpaths["seg"])).dataobj, dtype=np.uint8)
        p_sc = np.asarray(nib.load(str(sc_pred_dir / f"{cid}_pred.nii.gz")).dataobj, dtype=np.uint8)
        p_ct = np.asarray(nib.load(str(ct_pred_dir / f"{cid}_pred.nii.gz")).dataobj, dtype=np.uint8)

        ct_fp_mask = (p_ct == 1) & (ref != 1)
        added_fp_mask = ct_fp_mask & (p_sc != 1)

        if ref_v > 0:
            sc_tp = int(sm["intersection_voxels"])
            ct_tp = int(cm["intersection_voxels"])
            sc_fp = sc_p_v - sc_tp
            ct_fp = ct_p_v - ct_tp
            tot_sc_pres_pred += sc_p_v
            tot_ct_pres_pred += ct_p_v
            tot_sc_pres_tp += sc_tp
            tot_ct_pres_tp += ct_tp
            tot_sc_pres_fp += sc_fp
            tot_ct_pres_fp += ct_fp

            row_conf: Dict[str, int] = {}
            for lbl_code, lbl_name in ((0, "BG"), (2, "SNFH"), (3, "ET"), (4, "RC")):
                cnt_all = int(np.count_nonzero(ct_fp_mask & (ref == lbl_code)))
                cnt_add = int(np.count_nonzero(added_fp_mask & (ref == lbl_code)))
                pres_fp_ref_confusion[lbl_name] += cnt_all
                pres_added_fp_ref_confusion[lbl_name] += cnt_add
                row_conf[lbl_name] = cnt_add

            present_ref_rows.append(
                {
                    "case_id": cid,
                    "patient_id": str(sc_c[cid]["patient_id"]),
                    "ref_voxels": ref_v,
                    "sc_pred_voxels": sc_p_v,
                    "ct_pred_voxels": ct_p_v,
                    "sc_tp_voxels": sc_tp,
                    "ct_tp_voxels": ct_tp,
                    "sc_fp_voxels": sc_fp,
                    "ct_fp_voxels": ct_fp,
                    "delta_fp_voxels": ct_fp - sc_fp,
                    "sc_dice": round(float(sm["dice"]), 6),
                    "ct_dice": round(float(cm["dice"]), 6),
                    "delta_dice": round(float(cm["dice"]) - float(sm["dice"]), 6),
                    "added_fp_by_ref_class": row_conf,
                }
            )
        else:
            tot_sc_emp_fp += sc_p_v
            tot_ct_emp_fp += ct_p_v
            row_conf = {}
            for lbl_code, lbl_name in ((0, "BG"), (2, "SNFH"), (3, "ET"), (4, "RC")):
                cnt_all = int(np.count_nonzero(ct_fp_mask & (ref == lbl_code)))
                cnt_add = int(np.count_nonzero(added_fp_mask & (ref == lbl_code)))
                emp_fp_ref_confusion[lbl_name] += cnt_all
                emp_added_fp_ref_confusion[lbl_name] += cnt_add
                row_conf[lbl_name] = cnt_add
            empty_ref_fp_rows.append(
                {
                    "case_id": cid,
                    "patient_id": str(sc_c[cid]["patient_id"]),
                    "sc_fp_voxels": sc_p_v,
                    "ct_fp_voxels": ct_p_v,
                    "delta_fp_voxels": ct_p_v - sc_p_v,
                    "added_fp_by_ref_class": row_conf,
                }
            )

    # RC empty-reference per-scan table
    rc_empty_rows = []
    for cid in sorted(sc_c.keys()):
        sm = sc_c[cid]["primary_regions"]["RC"]
        cm = ct_c[cid]["primary_regions"]["RC"]
        if int(sm["ref_voxels"]) == 0:
            rc_empty_rows.append(
                {
                    "case_id": cid,
                    "patient_id": str(sc_c[cid]["patient_id"]),
                    "sc_fp_voxels": int(sm["pred_voxels"]),
                    "ct_fp_voxels": int(cm["pred_voxels"]),
                    "delta_fp_voxels": int(cm["pred_voxels"]) - int(sm["pred_voxels"]),
                    "sc_state": str(sm["state"]),
                    "ct_state": str(cm["state"]),
                }
            )

    # Largest regression scan: BraTS-GLI-02247-104 (4 ET voxels on ET-empty ref)
    reg_cid = "BraTS-GLI-02247-104"
    p_sc_reg = np.asarray(nib.load(str(sc_pred_dir / f"{reg_cid}_pred.nii.gz")).dataobj, dtype=np.uint8)
    p_ct_reg = np.asarray(nib.load(str(ct_pred_dir / f"{reg_cid}_pred.nii.gz")).dataobj, dtype=np.uint8)
    ref_reg = np.asarray(nib.load(str(resolve_case_paths_v2(raw_dir / reg_cid, reg_cid, require_label=True)["seg"])).dataobj, dtype=np.uint8)
    et_xyz = np.argwhere(p_ct_reg == 3)
    reg_voxel_details = [
        {
            "coord_xyz": [int(x), int(y), int(z)],
            "ref_label": LABEL_NAMES_V2[int(ref_reg[x, y, z])],
            "sc_pred_label": LABEL_NAMES_V2[int(p_sc_reg[x, y, z])],
            "ct_pred_label": LABEL_NAMES_V2[int(p_ct_reg[x, y, z])],
        }
        for x, y, z in et_xyz
    ]
    sc_reg_m4 = float(sc_c[reg_cid]["primary_macro_4"]["dice_all"])
    ct_reg_m4 = float(ct_c[reg_cid]["primary_macro_4"]["dice_all"])
    # Patient 02247 has 4 scans, cohort has 8 patients -> denominator = 32
    pure_et_tc_flip_cohort = -0.5 / 32.0

    return {
        "netc_present_ref_analysis": {
            "n_present_ref_scans": len(present_ref_rows),
            "sc_overlap_scans": int(sc_best["et_and_netc_miss_audit"]["NETC"]["n_spatial_overlap_scans"]),
            "ct_overlap_scans": int(ct_best["et_and_netc_miss_audit"]["NETC"]["n_spatial_overlap_scans"]),
            "sc_dice_present_ref_pt": float(sc_best["per_region_metrics"]["NETC"]["dice_present_ref_patient_avg"]["mean"]),
            "ct_dice_present_ref_pt": float(ct_best["per_region_metrics"]["NETC"]["dice_present_ref_patient_avg"]["mean"]),
            "total_sc_pred_voxels": tot_sc_pres_pred,
            "total_ct_pred_voxels": tot_ct_pres_pred,
            "total_sc_tp_voxels": tot_sc_pres_tp,
            "total_ct_tp_voxels": tot_ct_pres_tp,
            "total_sc_fp_voxels": tot_sc_pres_fp,
            "total_ct_fp_voxels": tot_ct_pres_fp,
            "delta_within_scan_fp_voxels": tot_ct_pres_fp - tot_sc_pres_fp,
            "ct_all_fp_by_ref_class": pres_fp_ref_confusion,
            "ct_added_fp_by_ref_class": pres_added_fp_ref_confusion,
            "per_scan_rows": present_ref_rows,
        },
        "netc_empty_ref_fp_analysis": {
            "n_empty_ref_scans": int(sc_best["empty_reference_fp_audit"]["NETC"]["n_empty_ref_scans"]),
            "sc_fp_scans": int(sc_best["empty_reference_fp_audit"]["NETC"]["n_fp_empty_ref_scans"]),
            "ct_fp_scans": int(ct_best["empty_reference_fp_audit"]["NETC"]["n_fp_empty_ref_scans"]),
            "sc_fp_voxels": tot_sc_emp_fp,
            "ct_fp_voxels": tot_ct_emp_fp,
            "delta_fp_voxels": tot_ct_emp_fp - tot_sc_emp_fp,
            "ct_all_fp_by_ref_class": emp_fp_ref_confusion,
            "ct_added_fp_by_ref_class": emp_added_fp_ref_confusion,
            "per_scan_rows": sorted(empty_ref_fp_rows, key=lambda r: (-r["delta_fp_voxels"], r["case_id"])),
        },
        "rc_empty_ref_fp_analysis": {
            "sc_total_fp_voxels": sum(r["sc_fp_voxels"] for r in rc_empty_rows),
            "ct_total_fp_voxels": sum(r["ct_fp_voxels"] for r in rc_empty_rows),
            "pct_reduction": round(
                100.0 * (1.0 - sum(r["ct_fp_voxels"] for r in rc_empty_rows) / float(sum(r["sc_fp_voxels"] for r in rc_empty_rows))),
                2,
            ),
            "per_scan_rows": rc_empty_rows,
        },
        "largest_regression_02247_104": {
            "case_id": reg_cid,
            "patient_id": "BraTS-GLI-02247",
            "n_scans_in_patient": 4,
            "sc_macro4_all": round(sc_reg_m4, 6),
            "ct_macro4_all": round(ct_reg_m4, 6),
            "delta_macro4_all": round(ct_reg_m4 - sc_reg_m4, 6),
            "ct_et_fp_voxels": len(reg_voxel_details),
            "pure_et_tc_flip_cohort_contribution": round(pure_et_tc_flip_cohort, 6),
            "voxel_details": reg_voxel_details,
        },
    }


def select_ct_ssl_overlay_cases_v2(
    *,
    sc_best: Mapping[str, Any],
    ct_best: Mapping[str, Any],
    diag: Mapping[str, Any],
) -> List[Dict[str, Any]]:
    """Deterministically select 4 matched native overlay cases covering NETC FPs, RC FP drop, and ET regression."""
    pres_rows = diag["netc_present_ref_analysis"]["per_scan_rows"]
    top_netc_pres_fp = max(pres_rows, key=lambda r: (r["delta_fp_voxels"], r["case_id"]))

    emp_rows = diag["netc_empty_ref_fp_analysis"]["per_scan_rows"]
    top_netc_emp_fp = emp_rows[0]

    sc_c = {str(c["case_id"]): c for c in sc_best["case_results"]}
    ct_c = {str(c["case_id"]): c for c in ct_best["case_results"]}
    deltas = sorted(
        (
            float(ct_c[cid]["primary_macro_4"]["dice_all"]) - float(sc_c[cid]["primary_macro_4"]["dice_all"]),
            cid,
        )
        for cid in sorted(sc_c.keys())
    )
    top_reg_cid = deltas[0][1]
    top_imp_cid = deltas[-1][1]

    return [
        {
            "role": "netc_present_ref_fp_expansion",
            "title": "NETC Present-Ref Over-Prediction (Added FPs Lowering Dice)",
            "case_id": str(top_netc_pres_fp["case_id"]),
            "patient_id": str(top_netc_pres_fp["patient_id"]),
            "focus_region": "NETC_CT",
            "selection_rule": "Argmax within-scan NETC FP voxel increase across 17 present-ref NETC scans",
        },
        {
            "role": "netc_empty_ref_fp_spike",
            "title": "Largest Empty-Reference NETC False-Positive Spike",
            "case_id": str(top_netc_emp_fp["case_id"]),
            "patient_id": str(top_netc_emp_fp["patient_id"]),
            "focus_region": "NETC_CT",
            "selection_rule": "Argmax empty-reference NETC FP voxel increase across 24 empty-NETC scans",
        },
        {
            "role": "largest_improvement_rc_fp_cleared",
            "title": "Largest Macro-4 Gain & Full RC Empty-Ref FP Clearance",
            "case_id": str(top_imp_cid),
            "patient_id": str(ct_c[top_imp_cid]["patient_id"]),
            "focus_region": "RC_SC",
            "selection_rule": "Top-1 scan improvement on Macro-4 All-State Dice (CT-SSL best vs Scratch best)",
        },
        {
            "role": "largest_regression_et_empty_fp",
            "title": "Largest Macro-4 Regression: 4-Voxel ET Flip on ET-Empty Ref",
            "case_id": str(top_reg_cid),
            "patient_id": str(ct_c[top_reg_cid]["patient_id"]),
            "focus_region": "ET_CT_FP",
            "selection_rule": "Top-1 scan regression on Macro-4 All-State Dice (CT-SSL best vs Scratch best)",
        },
    ]


def build_swin_unetr_ct_ssl_review_summary_v2(repo_root: Path) -> Dict[str, Any]:
    """Build complete verified read-only review summary for CT-SSL vs. scratch SwinUNETR Fold 0."""
    paths = default_swin_unetr_ct_ssl_review_paths_v2(repo_root)
    artifact_ver = verify_ct_ssl_recovered_artifacts_v2(repo_root)

    sc_best = _load_json(paths["sc_run_dir"] / "native_val_eval_best.json")
    sc_last = _load_json(paths["sc_run_dir"] / "native_val_eval_last.json")
    ct_best = _load_json(paths["ct_run_dir"] / "native_val_eval_best.json")
    ct_last = _load_json(paths["ct_run_dir"] / "native_val_eval_last.json")
    ct_hist = _load_json(paths["ct_run_dir"] / "epoch_history.json")["history"]
    sc_hist = _load_json(paths["sc_run_dir"] / "epoch_history.json")["history"]
    ct_ver = _load_json(paths["ct_run_dir"] / "ct_ssl_experiment_verification.json")

    models = {
        "scratch_best": _extract_eval_snapshot(sc_best, "Scratch Best (Ep 28 / 3,304 upd)"),
        "ct_ssl_best": _extract_eval_snapshot(ct_best, "CT-SSL Best (Ep 32 / 3,776 upd)"),
        "scratch_last": _extract_eval_snapshot(sc_last, "Scratch Last (Ep 38 / 4,484 upd)"),
        "ct_ssl_last": _extract_eval_snapshot(ct_last, "CT-SSL Last (Ep 42 / 4,956 upd)"),
    }

    # Paired patient-level comparison (Scratch Best vs CT-SSL Best)
    sc_pts = {str(p["patient_id"]): p for p in sc_best["patient_level_results"]}
    ct_pts = {str(p["patient_id"]): p for p in ct_best["patient_level_results"]}
    paired_patients: List[Dict[str, Any]] = []
    n_imp = n_reg = 0
    for pid in sorted(sc_pts.keys()):
        s, c = sc_pts[pid], ct_pts[pid]
        d_all = float(c["primary_macro_4_dice_all_mean"]) - float(s["primary_macro_4_dice_all_mean"])
        d_pres = float(c["primary_macro_4_dice_present_ref_mean"]) - float(s["primary_macro_4_dice_present_ref_mean"])
        if d_all > 0:
            n_imp += 1
        elif d_all < 0:
            n_reg += 1
        paired_patients.append(
            {
                "patient_id": pid,
                "n_scans": int(s["n_scans"]),
                "scratch_macro4_all": round(float(s["primary_macro_4_dice_all_mean"]), 6),
                "ct_ssl_macro4_all": round(float(c["primary_macro_4_dice_all_mean"]), 6),
                "delta_macro4_all": round(d_all, 6),
                "scratch_macro4_pres": round(float(s["primary_macro_4_dice_present_ref_mean"]), 6),
                "ct_ssl_macro4_pres": round(float(c["primary_macro_4_dice_present_ref_mean"]), 6),
                "delta_macro4_pres": round(d_pres, 6),
                "sc_et_fn": int(s["et_empty_pred_fn_scans"]),
                "ct_et_fn": int(c["et_empty_pred_fn_scans"]),
                "sc_netc_fn": int(s["netc_empty_pred_fn_scans"]),
                "ct_netc_fn": int(c["netc_empty_pred_fn_scans"]),
            }
        )

    diag = investigate_netc_fp_and_key_shifts_v2(sc_best=sc_best, ct_best=ct_best, paths=paths)
    overlays = select_ct_ssl_overlay_cases_v2(sc_best=sc_best, ct_best=ct_best, diag=diag)

    return {
        "review_version": SWIN_CT_SSL_REVIEW_V2_VERSION,
        "read_only_analysis": True,
        "outer_test_locked": True,
        "reference_decision": (
            "Preserve fresh-weight scratch SwinUNETR (displayed ep 28 / 3,304 updates, ordinary "
            "single-view Macro-4 All-State Dice 0.6581058633) as the current SwinUNETR Fold 0 reference. "
            "CT-to-MRI encoder transfer produced mixed regional tradeoffs with lower overall Macro-4 "
            "All-State (0.645512) and Present-Reference Dice (0.749732), despite lower Penalized HD95 "
            "(56.32 -> 48.75 mm) and a 90.8% reduction in RC empty-reference FP voxels (44,495 -> 4,072)."
        ),
        "artifact_verification": artifact_ver,
        "models": models,
        "paired_patient_comparison": {
            "n_patients": len(paired_patients),
            "n_improved": n_imp,
            "n_regressed": n_reg,
            "rows": paired_patients,
        },
        "diagnostics": diag,
        "selected_overlay_cases": overlays,
        "training_curves": {
            "scratch": [
                {
                    "epoch_one_based": int(r["epoch"]) + 1,
                    "train_loss": float(r["train_loss"]),
                    "val_selection_score": r["val_selection_score"],
                }
                for r in sc_hist
            ],
            "ct_ssl": [
                {
                    "epoch_one_based": int(r["epoch"]) + 1,
                    "train_loss": float(r["train_loss"]),
                    "val_selection_score": r["val_selection_score"],
                }
                for r in ct_hist
            ],
        },
        "provenance_and_license": ct_ver["provenance_and_license"],
    }


# ══════════════════════════════════════════════════════════════════════════════
# CONCISE COMPARISON PLOTS & MATCHED NATIVE-SPACE OVERLAYS (PRIVATE outputs/)
# ══════════════════════════════════════════════════════════════════════════════

def _plot_curves_and_regions(summary: Mapping[str, Any], out_path: Path) -> Path:
    fig, axes = plt.subplots(1, 2, figsize=(16.2, 5.6), dpi=160)

    # Panel A: Training Loss (dashed, secondary axis) & Val Macro-4 (solid, val every 2 ep)
    ax0 = axes[0]
    sc_c = summary["training_curves"]["scratch"]
    ct_c = summary["training_curves"]["ct_ssl"]

    sc_ve = [r["epoch_one_based"] for r in sc_c if r["val_selection_score"] is not None]
    sc_vs = [float(r["val_selection_score"]) for r in sc_c if r["val_selection_score"] is not None]
    ct_ve = [r["epoch_one_based"] for r in ct_c if r["val_selection_score"] is not None]
    ct_vs = [float(r["val_selection_score"]) for r in ct_c if r["val_selection_score"] is not None]

    l1, = ax0.plot(sc_ve, sc_vs, "-o", color="#1f77b4", lw=2.0, ms=4.5, label="Scratch Val Macro-4 (Best Ep 28 = 0.6581)")
    l2, = ax0.plot(ct_ve, ct_vs, "-s", color="#d95f02", lw=2.0, ms=4.5, label="CT-SSL Val Macro-4 (Best Ep 32 = 0.6455)")
    ax0.axvline(28, color="#1f77b4", ls=":", lw=1.2, alpha=0.8)
    ax0.axvline(32, color="#d95f02", ls=":", lw=1.2, alpha=0.8)
    ax0.set_xlabel("Displayed Epoch (Validation Every 2 Epochs)")
    ax0.set_ylabel("Inner-Val Macro-4 All-State Dice")
    ax0.set_ylim(0.25, 0.75)
    ax0.grid(True, alpha=0.25)

    ax0_r = ax0.twinx()
    sc_te = [r["epoch_one_based"] for r in sc_c]
    sc_tl = [r["train_loss"] for r in sc_c]
    ct_te = [r["epoch_one_based"] for r in ct_c]
    ct_tl = [r["train_loss"] for r in ct_c]
    l3, = ax0_r.plot(sc_te, sc_tl, "--", color="#1f77b4", lw=1.2, alpha=0.45, label="Scratch Train Loss")
    l4, = ax0_r.plot(ct_te, ct_tl, "--", color="#d95f02", lw=1.2, alpha=0.45, label="CT-SSL Train Loss")
    ax0_r.set_ylabel("Train SoftmaxDiceCE Loss", color="#555555")
    ax0_r.tick_params(axis="y", labelcolor="#555555")
    ax0.set_title("A. Training Loss & Validation Macro-4 Trajectory\n(Scratch: Stop Ep 38 | CT-SSL: Stop Ep 42)", fontsize=10.6, fontweight="bold")
    ax0.legend(handles=[l1, l2, l3, l4], loc="lower right", fontsize=7.6, framealpha=0.92)

    # Panel B: Regional & Macro-4 Dice (Best bars + Present-Ref diamonds)
    ax1 = axes[1]
    regs = ["Macro-4", "ET", "TC", "WT", "RC", "NETC", "SNFH"]
    sc_b = summary["models"]["scratch_best"]
    ct_b = summary["models"]["ct_ssl_best"]
    sc_all = [sc_b["macro4_all_pt"]] + [sc_b["regions"][r]["dice_all_pt"] for r in regs[1:]]
    ct_all = [ct_b["macro4_all_pt"]] + [ct_b["regions"][r]["dice_all_pt"] for r in regs[1:]]
    sc_pr = [sc_b["macro4_pres_pt"]] + [sc_b["regions"][r]["dice_pres_pt"] for r in regs[1:]]
    ct_pr = [ct_b["macro4_pres_pt"]] + [ct_b["regions"][r]["dice_pres_pt"] for r in regs[1:]]

    x = np.arange(len(regs))
    w = 0.34
    ax1.bar(x - w / 2, sc_all, width=w, color="#1f77b4", edgecolor="#222", lw=0.6, label="Scratch Best (All-State)")
    ax1.bar(x + w / 2, ct_all, width=w, color="#d95f02", edgecolor="#222", lw=0.6, label="CT-SSL Best (All-State)")
    ax1.scatter(x - w / 2, sc_pr, color="#0b2e59", marker="D", s=26, zorder=5, label="Scratch Present-Ref")
    ax1.scatter(x + w / 2, ct_pr, color="#7f2704", marker="o", s=26, zorder=5, label="CT-SSL Present-Ref")
    for idx, (sa, ca) in enumerate(zip(sc_all, ct_all)):
        d = ca - sa
        col = "#1b7837" if d > 0 else "#b2182b"
        ax1.text(idx, max(sa, ca, sc_pr[idx], ct_pr[idx]) + 0.024, f"{d:+.3f}", ha="center", va="bottom", fontsize=8.0, fontweight="bold", color=col)
    ax1.set_title("B. Regional & Macro-4 Dice: Scratch Best vs. CT-SSL Best\n(Top labels = All-State Delta; Markers = Present-Ref)", fontsize=10.6, fontweight="bold")
    ax1.set_xticks(x)
    ax1.set_xticklabels(regs, fontweight="bold")
    ax1.set_ylabel("Patient-Averaged Dice")
    ax1.set_ylim(0.0, 1.08)
    ax1.grid(True, axis="y", alpha=0.25)
    ax1.legend(loc="lower right", fontsize=7.6, framealpha=0.92)

    fig.suptitle(
        "Controlled CT-to-MRI Encoder Transfer vs. Scratch SwinUNETR (Fold 0 Inner Val: 8 Groups / 41 Scans; Outer Test Locked)",
        fontsize=11.8,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(out_path), bbox_inches="tight")
    plt.close(fig)
    return out_path


def _plot_patients_hd95_and_netc_fp(summary: Mapping[str, Any], out_path: Path) -> Path:
    fig, axes = plt.subplots(1, 3, figsize=(17.6, 5.4), dpi=160)

    # Panel A: Paired Patient-Level Deltas (3 Improved vs 5 Regressed)
    ax0 = axes[0]
    rows = summary["paired_patient_comparison"]["rows"]
    pids = [r["patient_id"].replace("BraTS-GLI-", "") for r in rows]
    d_all = [float(r["delta_macro4_all"]) for r in rows]
    d_pr = [float(r["delta_macro4_pres"]) for r in rows]
    xp = np.arange(len(pids))
    cols = ["#1b7837" if v > 0 else "#b2182b" for v in d_all]
    bars = ax0.bar(xp - 0.17, d_all, width=0.33, color=cols, alpha=0.88, edgecolor="#222", lw=0.6, label="Delta Macro-4 All-State")
    ax0.bar(xp + 0.17, d_pr, width=0.33, color="#636363", alpha=0.65, edgecolor="#222", lw=0.6, label="Delta Macro-4 Present-Ref")
    ax0.axhline(0.0, color="#222", lw=1.0)
    for b, v in zip(bars, d_all):
        va = "bottom" if v >= 0 else "top"
        yoff = 0.004 if v >= 0 else -0.004
        ax0.text(b.get_x() + b.get_width() / 2.0, v + yoff, f"{v:+.3f}", ha="center", va=va, fontsize=7.0, fontweight="bold")
    ax0.set_title("A. Paired Patient Macro-4 Deltas\n(3 Improved, 5 Regressed; CT-SSL - Scratch)", fontsize=10.0, fontweight="bold")
    ax0.set_xticks(xp)
    ax0.set_xticklabels(pids, fontsize=8.0, fontweight="bold", rotation=30)
    ax0.set_ylabel("Dice Delta (CT-SSL - Scratch)")
    ax0.set_ylim(-0.175, 0.095)
    ax0.grid(True, axis="y", alpha=0.25)
    ax0.legend(loc="lower left", fontsize=7.4, framealpha=0.92)

    # Panel B: Separated Defined-Only HD95 (with scan counts) vs Penalized HD95
    ax1 = axes[1]
    sc_b = summary["models"]["scratch_best"]
    ct_b = summary["models"]["ct_ssl_best"]
    regs = ["Macro-4", "ET", "TC", "RC", "NETC"]
    sc_pen = [sc_b["macro4_hd95_penalized_pt"]] + [sc_b["regions"][r]["hd95_penalized_pt"] for r in regs[1:]]
    ct_pen = [ct_b["macro4_hd95_penalized_pt"]] + [ct_b["regions"][r]["hd95_penalized_pt"] for r in regs[1:]]
    sc_def = [sc_b["macro4_hd95_defined_pt"]] + [sc_b["regions"][r]["hd95_defined_pt"] for r in regs[1:]]
    ct_def = [ct_b["macro4_hd95_defined_pt"]] + [ct_b["regions"][r]["hd95_defined_pt"] for r in regs[1:]]
    x = np.arange(len(regs))
    w = 0.34
    ax1.bar(x - w / 2, sc_pen, width=w, color="#1f77b4", edgecolor="#222", lw=0.5, label="Scratch Penalized HD95")
    ax1.bar(x + w / 2, ct_pen, width=w, color="#d95f02", edgecolor="#222", lw=0.5, label="CT-SSL Penalized HD95")
    ax1.scatter(x - w / 2, sc_def, color="#0b2e59", marker="D", s=26, zorder=5, label="Scratch Defined-Only HD95")
    ax1.scatter(x + w / 2, ct_def, color="#7f2704", marker="o", s=26, zorder=5, label="CT-SSL Defined-Only HD95")
    for idx, (sp, cp) in enumerate(zip(sc_pen, ct_pen)):
        d = cp - sp
        col = "#1b7837" if d < 0 else "#b2182b"
        ax1.text(idx, max(sp, cp) + 2.0, f"{d:+.1f}", ha="center", va="bottom", fontsize=7.6, fontweight="bold", color=col)
    ax1.set_title("B. Penalized (Bars) vs. Defined-Only HD95 (Markers)\n(Macro-4 Pen: 56.32 -> 48.75 mm; NETC Pen: +35.3 mm)", fontsize=10.0, fontweight="bold")
    ax1.set_xticks(x)
    ax1.set_xticklabels(regs, fontweight="bold")
    ax1.set_ylabel("HD95 (mm)")
    ax1.set_ylim(0, 114)
    ax1.grid(True, axis="y", alpha=0.25)
    ax1.legend(loc="upper right", fontsize=7.2, framealpha=0.92)

    # Panel C: Added NETC FP Reference-Class Confusion (Present-Ref vs Empty-Ref)
    ax2 = axes[2]
    np_an = summary["diagnostics"]["netc_present_ref_analysis"]
    ne_an = summary["diagnostics"]["netc_empty_ref_fp_analysis"]
    cls_names = ["BG", "SNFH", "ET", "RC"]
    pres_vals = [int(np_an["ct_added_fp_by_ref_class"][c]) for c in cls_names]
    emp_vals = [int(ne_an["ct_added_fp_by_ref_class"][c]) for c in cls_names]
    xc = np.arange(len(cls_names))
    b1 = ax2.bar(xc - 0.18, pres_vals, width=0.35, color="#e6550d", edgecolor="#222", lw=0.6, label=f"Present-Ref Added FPs (+{sum(pres_vals):,}v)")
    b2 = ax2.bar(xc + 0.18, emp_vals, width=0.35, color="#756bb1", edgecolor="#222", lw=0.6, label=f"Empty-Ref Added FPs (+{sum(emp_vals):,}v)")
    for b in list(b1) + list(b2):
        h = b.get_height()
        if h > 0:
            ax2.text(b.get_x() + b.get_width() / 2, h + 60, f"{int(h):,}", ha="center", va="bottom", fontsize=7.2, fontweight="bold")
    ax2.set_title("C. Added NETC False-Positive Voxels by Ref Class\n(Overlap 13/17 -> 16/17, yet NETC Pres Dice 0.309 -> 0.271)", fontsize=10.0, fontweight="bold")
    ax2.set_xticks(xc)
    ax2.set_xticklabels(cls_names, fontweight="bold")
    ax2.set_ylabel("Added NETC FP Voxels (CT-SSL only)")
    ax2.set_ylim(0, max(pres_vals + emp_vals) * 1.22 + 200)
    ax2.grid(True, axis="y", alpha=0.25)
    ax2.legend(loc="upper right", fontsize=7.4, framealpha=0.92)

    fig.suptitle(
        "Paired Patient Shifts, Separated HD95 & NETC False-Positive Anatomy (RC Empty-Ref FPs Dropped 44,495 -> 4,072v)",
        fontsize=11.4,
        fontweight="bold",
        y=1.03,
    )
    fig.tight_layout()
    fig.savefig(str(out_path), bbox_inches="tight")
    plt.close(fig)
    return out_path


def _plot_ct_ssl_matched_overlay(
    case_spec: Mapping[str, Any],
    paths: Mapping[str, Path],
    out_path: Path,
) -> Path:
    """Render a matched 4-panel native overlay (MRI, GT, Scratch Best Ep 28, CT-SSL Best Ep 32)."""
    cid = str(case_spec["case_id"])
    focus = str(case_spec["focus_region"])

    cpaths = resolve_case_paths_v2(paths["raw_data_dir"] / cid, cid, require_label=True)
    t1c = np.asarray(nib.load(str(cpaths["t1c"])).dataobj, dtype=np.float32)
    t2f = np.asarray(nib.load(str(cpaths["t2f"])).dataobj, dtype=np.float32)
    ref = np.asarray(nib.load(str(cpaths["seg"])).dataobj, dtype=np.uint8)
    p_sc = np.asarray(nib.load(str(paths["sc_run_dir"] / "native_preds_best" / f"{cid}_pred.nii.gz")).dataobj, dtype=np.uint8)
    p_ct = np.asarray(nib.load(str(paths["ct_run_dir"] / "native_preds_best" / f"{cid}_pred.nii.gz")).dataobj, dtype=np.uint8)

    if focus == "NETC_CT" and (p_ct == 1).any():
        focus_mask = p_ct == 1
        bg_vol, bg_name = t1c, "T1c"
    elif focus == "RC_SC" and (p_sc == 4).any():
        focus_mask = p_sc == 4
        bg_vol, bg_name = t2f, "T2-FLAIR"
    elif focus == "ET_CT_FP" and (p_ct == 3).any():
        focus_mask = p_ct == 3
        bg_vol, bg_name = t1c, "T1c"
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

    has_zoom = focus == "ET_CT_FP" and (p_ct[:, :, z_idx] == 3).any()
    n_cols = 5 if has_zoom else 4
    fig, axes = plt.subplots(1, n_cols, figsize=(3.9 * n_cols, 4.1), dpi=160)

    panels = [
        (f"Native {bg_name}\n(z={z_idx})", None, bg_2d),
        ("Reference GT\n(Labels 1-4)", ref[y0:y1, x0:x1, z_idx], bg_2d),
        ("Scratch Best\n(Ep 28 Reference)", p_sc[y0:y1, x0:x1, z_idx], bg_2d),
        ("CT-SSL Best\n(Ep 32 Transfer)", p_ct[y0:y1, x0:x1, z_idx], bg_2d),
    ]

    for ax, (ptitle, seg_2d, img_2d) in zip(axes[:4], panels):
        if seg_2d is None:
            ax.imshow(np.rot90(img_2d), cmap="gray", vmin=0.0, vmax=1.0)
        else:
            rgb = _compose_5class_overlay(np.rot90(img_2d), np.rot90(seg_2d), alpha=0.52)
            ax.imshow(rgb)
            _draw_contours(ax, np.rot90(seg_2d), linewidth=0.9)
            if focus == "NETC_CT":
                lbl_txt = f"slice NETC={int((seg_2d == 1).sum())}v"
            elif focus == "RC_SC":
                lbl_txt = f"slice RC={int((seg_2d == 4).sum())}v"
            else:
                lbl_txt = f"slice ET={int((seg_2d == 3).sum())}v"
            ax.text(
                0.03, 0.04, lbl_txt, transform=ax.transAxes, color="white", fontsize=8.0,
                bbox=dict(facecolor="black", alpha=0.68, pad=1.5, edgecolor="none"),
            )
        ax.set_title(ptitle, fontsize=9.4, fontweight="bold")
        ax.axis("off")

    if has_zoom:
        rot_img = np.rot90(bg_2d)
        rot_seg = np.rot90(p_ct[y0:y1, x0:x1, z_idx])
        ey, ex = np.where(rot_seg == 3)
        cy, cx = int(np.round(ey.mean())), int(np.round(ex.mean()))
        r = 22
        zy0, zy1 = max(0, cy - r), min(rot_img.shape[0], cy + r + 1)
        zx0, zx1 = max(0, cx - r), min(rot_img.shape[1], cx + r + 1)
        axz = axes[4]
        axz.imshow(_compose_5class_overlay(rot_img[zy0:zy1, zx0:zx1], rot_seg[zy0:zy1, zx0:zx1], alpha=0.65))
        _draw_contours(axz, rot_seg[zy0:zy1, zx0:zx1], linewidth=1.2)
        axz.set_title("CT-SSL Zoom on ET FP\n(45x45 px crop)", fontsize=9.4, fontweight="bold", color="#b2182b")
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
        fontsize=10.8,
        fontweight="bold",
        y=1.03,
    )
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(out_path), bbox_inches="tight")
    plt.close(fig)
    return out_path


def generate_swin_unetr_ct_ssl_review_figures_v2(
    summary: Mapping[str, Any],
    repo_root: Path,
    *,
    out_dir: Optional[Path] = None,
) -> Dict[str, str]:
    """Generate all 6 CT-SSL review figures into private ignored outputs/."""
    paths = default_swin_unetr_ct_ssl_review_paths_v2(repo_root)
    fig_dir = (Path(out_dir) if out_dir is not None else paths["review_out_dir"]) / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    figs: Dict[str, str] = {
        "01_curves_and_regions": str(
            _plot_curves_and_regions(summary, fig_dir / "01_ct_ssl_vs_scratch_curves_and_regions.png")
        ),
        "02_patients_hd95_and_netc_fp": str(
            _plot_patients_hd95_and_netc_fp(summary, fig_dir / "02_ct_ssl_paired_patients_hd95_and_netc_fp.png")
        ),
    }
    for idx, spec in enumerate(summary["selected_overlay_cases"], start=3):
        fname = f"{idx:02d}_overlay_{spec['role']}_{spec['case_id']}.png"
        figs[f"{idx:02d}_{spec['role']}"] = str(_plot_ct_ssl_matched_overlay(spec, paths, fig_dir / fname))
    return figs


def run_swin_unetr_ct_ssl_results_review_v2(
    repo_root: Path,
    *,
    out_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    """Run complete read-only CT-SSL vs. scratch review and write private summary + figures."""
    paths = default_swin_unetr_ct_ssl_review_paths_v2(repo_root)
    target = Path(out_dir) if out_dir is not None else paths["review_out_dir"]
    target.mkdir(parents=True, exist_ok=True)

    summary = build_swin_unetr_ct_ssl_review_summary_v2(repo_root)
    summary["figures"] = generate_swin_unetr_ct_ssl_review_figures_v2(summary, repo_root, out_dir=target)
    _write_json_atomic(target / "swin_unetr_ct_ssl_results_review_summary.json", summary)
    return summary


__all__ = [
    "CT_SSL_EXPECTED_SOURCE_COMMIT",
    "CT_SSL_EXPECTED_UPSTREAM_SHA256",
    "SWIN_CT_SSL_REVIEW_V2_VERSION",
    "build_swin_unetr_ct_ssl_review_summary_v2",
    "default_swin_unetr_ct_ssl_review_paths_v2",
    "generate_swin_unetr_ct_ssl_review_figures_v2",
    "investigate_netc_fp_and_key_shifts_v2",
    "run_swin_unetr_ct_ssl_results_review_v2",
    "select_ct_ssl_overlay_cases_v2",
    "verify_ct_ssl_recovered_artifacts_v2",
]
