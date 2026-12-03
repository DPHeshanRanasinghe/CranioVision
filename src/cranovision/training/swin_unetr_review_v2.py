"""
CranioVision — Read-Only Results Review & Cross-Model Analysis for the
Corrected Five-Class SwinUNETR Fold 0 Development Baseline (v2).

Strict read-only guarantees:
  - Zero training, zero optimizer updates, zero inference reruns.
  - Zero access to the locked Fold 0 outer test partition (8 groups / 41 scans).
  - Preserves each model's original checkpoint-selection policy and reports
    final checkpoints separately alongside selected best checkpoints.
  - Preserves dataset provenance distinction: 200/200 case IDs match official
    BraTS-GLI 2024 training metadata (syn64735496), while MRI/segmentation
    content equivalence to the corrected official v2 archive remains unverified.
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
from scipy import ndimage

from ..analysis.dataset_audit import compute_file_sha256
from ..analysis.dataset_audit_viz import (
    BRATS_LABELS,
    _compose_5class_overlay,
    _draw_contours,
    _window_mri_volume,
)
from ..data.preprocessing_v2 import resolve_case_paths_v2
from .metrics_v2 import (
    ALL_REPORTED_REGIONS_V2,
    AUXILIARY_REGIONS_V2,
    CASE_STATE_BOTH_EMPTY,
    CASE_STATE_BOTH_PRESENT,
    CASE_STATE_FN_EMPTY_PRED,
    CASE_STATE_FP_EMPTY_REF,
    DEFAULT_HD95_PENALTY_MM,
    PRIMARY_REGIONS_V2,
)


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

SWIN_UNETR_REVIEW_V2_VERSION = "cranovision_swin_unetr_review_v2.0.0"

LABEL_CODE_NAMES_V2: Dict[int, str] = {
    0: "BG",
    1: "NETC",
    2: "SNFH",
    3: "ET",
    4: "RC",
}


def default_swin_unetr_review_paths_v2(repo_root: Path) -> Dict[str, Path]:
    """Return canonical local paths for read-only SwinUNETR Fold 0 review."""
    root = Path(repo_root).resolve()
    swin_review_root = root / "outputs" / "swin_unetr_latest_review"
    swin_run_dir = swin_review_root / "outputs" / "swin_unetr_fold0_baseline"
    m3e_run_dir = root / "outputs" / "m3e_kaggle_recovered" / "m3e_fold0_instancenorm_cew5_50ep"
    nnu_orig_val_dir = (
        root
        / "outputs"
        / "nnunet_fold0_kaggle_recovered"
        / "outputs"
        / "nnunet_v2_fold0_pilot"
        / "nnUNet_results"
        / "Dataset501_CranioVisionBraTSF0"
        / "nnUNetTrainer_50epochs_SaveEveryEpoch__nnUNetPlans__3d_fullres"
        / "fold_0"
        / "validation"
    )
    nnu_s26_val_dir = (
        root
        / "outputs"
        / "nnunet_seed2026_kaggle_recovered"
        / "outputs"
        / "nnunet_v2_fold0_pilot_seed2026"
        / "nnUNet_results"
        / "Dataset501_CranioVisionBraTSF0"
        / "nnUNetTrainer_50epochs_SaveEveryEpoch_Seed2026__nnUNetPlans__3d_fullres"
        / "fold_0"
        / "validation"
    )
    return {
        "repo_root": root,
        "raw_data_dir": root / "data" / "raw" / "BraTS2024_small_dataset",
        "swin_review_root": swin_review_root,
        "swin_run_dir": swin_run_dir,
        "swin_failed_v1_dir": root / "outputs" / "swin_unetr_kaggle_recovered",
        "m3e_run_dir": m3e_run_dir,
        "m3e_review_summary": root / "outputs" / "m3e_results_review" / "m3e_results_review_summary.json",
        "nnu_orig_summary": root / "outputs" / "nnunet_fold0_results_review" / "nnunet_fold0_recovery_summary.json",
        "nnu_orig_val_dir": nnu_orig_val_dir,
        "nnu_s26_eval": (
            root
            / "outputs"
            / "nnunet_seed2026_kaggle_recovered"
            / "outputs"
            / "nnunet_v2_fold0_pilot_seed2026"
            / "native_val_eval_seed2026.json"
        ),
        "nnu_s26_summary": root / "outputs" / "nnunet_seed2026_stability_review" / "nnunet_seed2026_stability_summary.json",
        "nnu_s26_val_dir": nnu_s26_val_dir,
        "review_out_dir": root / "outputs" / "swin_unetr_results_review",
    }


def _load_json(path: Path) -> Dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def verify_swin_unetr_recovered_reports_v2(swin_review_root: Path) -> Dict[str, Any]:
    """
    Verify recovered SwinUNETR JSON reports, artifact hashes, checkpoint
    identities, and Kaggle kernel metadata without re-downloading or training.
    """
    root = Path(swin_review_root)
    report_hashes = _load_json(root / "report_hashes.json")
    artifact_hashes = _load_json(root / "artifact_hashes.json")
    completed_ver = _load_json(root / "completed_artifact_verification.json")
    kernel_meta = _load_json(root / "kaggle_kernel_metadata.json")
    kernel_status = _load_json(root / "kaggle_status.json")

    report_mismatches: List[str] = []
    for entry in report_hashes["files"]:
        fp = root / entry["path"]
        if not fp.is_file() or compute_file_sha256(fp) != entry["sha256"]:
            report_mismatches.append(entry["path"])

    ckpt_records: Dict[str, Dict[str, Any]] = {}
    pred_counts = {"best": 0, "last": 0}
    missing_artifacts: List[str] = []
    for entry in artifact_hashes["files"]:
        rel = entry["path"]
        fp = root / rel
        if not fp.is_file():
            missing_artifacts.append(rel)
            continue
        if rel.endswith("best.pt"):
            ckpt_records["best.pt"] = {"path": rel, "bytes": entry["bytes"], "sha256": entry["sha256"]}
        elif rel.endswith("last.pt"):
            ckpt_records["last.pt"] = {"path": rel, "bytes": entry["bytes"], "sha256": entry["sha256"]}
        elif "native_preds_best" in rel and rel.endswith(".nii.gz"):
            pred_counts["best"] += 1
        elif "native_preds_last" in rel and rel.endswith(".nii.gz"):
            pred_counts["last"] += 1

    if report_mismatches or missing_artifacts:
        raise RuntimeError(
            f"SwinUNETR artifact verification failed: report_mismatches={report_mismatches}, "
            f"missing_artifacts={missing_artifacts}."
        )

    return {
        "verified": True,
        "training_or_inference_executed": False,
        "kaggle_kernel_ref": kernel_meta["ref"],
        "kaggle_kernel_id": int(kernel_meta["id"]),
        "kaggle_version_number": int(kernel_meta["currentVersionNumber"]),
        "kaggle_status": kernel_status["status"],
        "kaggle_machine_shape": kernel_meta.get("machineShape"),
        "kaggle_dataset_sources": list(kernel_meta.get("datasetDataSources", [])),
        "n_json_reports_sha256_verified": len(report_hashes["files"]),
        "n_artifacts_recorded": len(artifact_hashes["files"]),
        "prediction_counts": pred_counts,
        "checkpoint_files": ckpt_records,
        "completed_artifact_verification": completed_ver,
    }


def _extract_swin_checkpoint_summary(eval_doc: Mapping[str, Any], *, label: str, updates: int) -> Dict[str, Any]:
    """Normalize SwinUNETR native_val_eval_{best,last}.json into canonical comparison schema."""
    ep0 = int(eval_doc["checkpoint_epoch"])
    m4_all = eval_doc["primary_macro_4"]["dice_all"]["patient_averaged"]
    m4_pres = eval_doc["primary_macro_4"]["dice_present_ref"]["patient_averaged"]
    m4_hd_def = eval_doc["primary_macro_4"]["hd95_defined_mm"]["patient_averaged"]
    m4_hd_pen = eval_doc["primary_macro_4"]["hd95_penalized_mm"]["patient_averaged"]

    regions: Dict[str, Dict[str, Any]] = {}
    for rname in ALL_REPORTED_REGIONS_V2:
        rm = eval_doc["per_region_metrics"][rname]
        st = rm["state_counts"]
        hd_def = rm["defined_only_hd95_mm"]
        hd_pen = rm["penalized_hd95_mm"]
        regions[rname] = {
            "group": rm["group"],
            "dice_all_pt": float(rm["dice_all_patient_avg"]["mean"]),
            "dice_all_ci": [rm["dice_all_patient_avg"]["ci_low"], rm["dice_all_patient_avg"]["ci_high"]],
            "dice_pres_pt": float(rm["dice_present_ref_patient_avg"]["mean"]),
            "dice_pres_ci": [rm["dice_present_ref_patient_avg"]["ci_low"], rm["dice_present_ref_patient_avg"]["ci_high"]],
            "hd95_defined_pt": hd_def["patient_averaged"]["mean"],
            "hd95_defined_n_scans": int(hd_def["n_scans_contributing"]),
            "hd95_defined_n_patients": int(hd_def["n_patients_contributing"]),
            "hd95_excluded_fn": int(hd_def["n_excluded_fn_empty_pred"]),
            "hd95_excluded_fp": int(hd_def["n_excluded_fp_empty_ref"]),
            "hd95_excluded_both_empty": int(hd_def["n_excluded_both_empty"]),
            "hd95_penalized_pt": float(hd_pen["patient_averaged"]["mean"]),
            "state_counts": dict(st),
            "empty_ref_fp_voxels": int(eval_doc["empty_reference_fp_audit"][rname]["total_fp_voxels_on_empty_ref"]),
            "empty_ref_fp_scans": int(eval_doc["empty_reference_fp_audit"][rname]["n_fp_empty_ref_scans"]),
        }

    # Exact ET & NETC overlap/disjoint/FN & TP/within-scan FP voxels
    et_audit = eval_doc["et_and_netc_miss_audit"]["ET"]
    netc_audit = eval_doc["et_and_netc_miss_audit"]["NETC"]
    netc_tp_vox = sum(int(c["intersection_voxels"]) for c in netc_audit["spatial_overlap_cases"])
    netc_pred_on_pres = sum(
        int(cr["auxiliary_regions"]["NETC"]["pred_voxels"])
        for cr in eval_doc["case_results"]
        if int(cr["auxiliary_regions"]["NETC"]["ref_voxels"]) > 0
    )
    netc_within_fp_vox = int(netc_pred_on_pres - netc_tp_vox)

    return {
        "label": label,
        "epoch_zero_based": ep0,
        "epoch_one_based": ep0 + 1,
        "optimizer_updates": int(updates),
        "weights_sha256": eval_doc["weights_sha256"],
        "selection_policy": "patient_averaged primary_macro_4.dice_all (native 41-scan inner val every 2 epochs)",
        "macro4_all_pt": float(m4_all["mean"]),
        "macro4_all_ci": [float(m4_all["ci_low"]), float(m4_all["ci_high"])],
        "macro4_pres_pt": float(m4_pres["mean"]),
        "macro4_pres_ci": [float(m4_pres["ci_low"]), float(m4_pres["ci_high"])],
        "macro4_hd95_defined_pt": float(m4_hd_def["mean"]),
        "macro4_hd95_penalized_pt": float(m4_hd_pen["mean"]),
        "regions": regions,
        "et_diagnostics": {
            "n_present_ref_scans": int(et_audit["n_present_ref_scans"]),
            "n_spatial_overlap_scans": int(et_audit["n_spatial_overlap_scans"]),
            "n_disjoint_pred_scans": int(et_audit["n_disjoint_nonempty_pred_scans"]),
            "n_empty_pred_fn_scans": int(et_audit["n_empty_pred_fn_scans"]),
            "n_empty_pred_fn_groups": int(et_audit["n_empty_pred_fn_patient_groups"]),
            "empty_ref_fp_scans": int(eval_doc["empty_reference_fp_audit"]["ET"]["n_fp_empty_ref_scans"]),
            "empty_ref_fp_voxels": int(eval_doc["empty_reference_fp_audit"]["ET"]["total_fp_voxels_on_empty_ref"]),
        },
        "netc_diagnostics": {
            "n_present_ref_scans": int(netc_audit["n_present_ref_scans"]),
            "n_spatial_overlap_scans": int(netc_audit["n_spatial_overlap_scans"]),
            "n_disjoint_pred_scans": int(netc_audit["n_disjoint_nonempty_pred_scans"]),
            "n_empty_pred_fn_scans": int(netc_audit["n_empty_pred_fn_scans"]),
            "n_empty_pred_fn_groups": int(netc_audit["n_empty_pred_fn_patient_groups"]),
            "overlap_tp_voxels": int(netc_tp_vox),
            "within_scan_fp_voxels": int(netc_within_fp_vox),
            "empty_ref_fp_scans": int(eval_doc["empty_reference_fp_audit"]["NETC"]["n_fp_empty_ref_scans"]),
            "empty_ref_fp_voxels": int(eval_doc["empty_reference_fp_audit"]["NETC"]["total_fp_voxels_on_empty_ref"]),
        },
        "rc_empty_ref_fp_scans": int(eval_doc["empty_reference_fp_audit"]["RC"]["n_fp_empty_ref_scans"]),
        "rc_empty_ref_fp_voxels": int(eval_doc["empty_reference_fp_audit"]["RC"]["total_fp_voxels_on_empty_ref"]),
        "all_four_zero_mri_fg_voxels": int(eval_doc["all_four_zero_mri_audit"]["total_pred_fg_voxels_on_all4zero_mri"]),
        "all_four_zero_mri_fg_scans": int(eval_doc["all_four_zero_mri_audit"]["n_scans_with_nonzero_fg_on_all4zero_mri"]),
        "patient_macro4_all": {
            r["patient_id"]: float(r["primary_macro_4_dice_all_mean"]) for r in eval_doc["patient_level_results"]
        },
        "patient_macro4_pres": {
            r["patient_id"]: float(r["primary_macro_4_dice_present_ref_mean"]) for r in eval_doc["patient_level_results"]
        },
    }


def _extract_nnunet_checkpoint_summary(
    metrics_doc: Mapping[str, Any],
    *,
    label: str,
    seed_desc: str,
    updates: int = 12500,
) -> Dict[str, Any]:
    """Normalize nnU-Net native_val_eval / recovery JSON into the same comparison schema."""
    cm = metrics_doc["cohort_metrics_v2"]
    cases = metrics_doc["per_case_results"]
    m4_all = cm["primary_macro_4"]["dice_all"]["patient_averaged"]
    m4_pres = cm["primary_macro_4"]["dice_present_ref"]["patient_averaged"]
    m4_hd_def = cm["primary_macro_4"]["hd95_defined_mm"]["patient_averaged"]
    m4_hd_pen = cm["primary_macro_4"]["hd95_penalized_mm"]["patient_averaged"]

    regions: Dict[str, Dict[str, Any]] = {}
    for grp_key, rnames in (("primary_regions", PRIMARY_REGIONS_V2), ("auxiliary_regions", AUXILIARY_REGIONS_V2)):
        for rname in rnames:
            ra = cm[grp_key][rname]
            st = ra["state_counts"]
            regions[rname] = {
                "group": "primary" if grp_key == "primary_regions" else "auxiliary",
                "dice_all_pt": float(ra["dice_all"]["patient_averaged"]["mean"]),
                "dice_all_ci": [ra["dice_all"]["patient_averaged"]["ci_low"], ra["dice_all"]["patient_averaged"]["ci_high"]],
                "dice_pres_pt": float(ra["dice_present_ref"]["patient_averaged"]["mean"]),
                "dice_pres_ci": [ra["dice_present_ref"]["patient_averaged"]["ci_low"], ra["dice_present_ref"]["patient_averaged"]["ci_high"]],
                "hd95_defined_pt": ra["hd95_defined_mm"]["patient_averaged"]["mean"],
                "hd95_defined_n_scans": int(st[CASE_STATE_BOTH_PRESENT]),
                "hd95_defined_n_patients": int(ra["hd95_defined_mm"]["patient_averaged"]["n_patients_contributing"]),
                "hd95_excluded_fn": int(st[CASE_STATE_FN_EMPTY_PRED]),
                "hd95_excluded_fp": int(st[CASE_STATE_FP_EMPTY_REF]),
                "hd95_excluded_both_empty": int(st[CASE_STATE_BOTH_EMPTY]),
                "hd95_penalized_pt": float(ra["hd95_penalized_mm"]["patient_averaged"]["mean"]),
                "state_counts": dict(st),
                "empty_ref_fp_voxels": int(st["total_fp_voxels_on_empty_ref"]),
                "empty_ref_fp_scans": int(st[CASE_STATE_FP_EMPTY_REF]),
            }

    et_overlap = sum(
        1 for c in cases if c["primary_regions"]["ET"]["ref_voxels"] > 0 and c["primary_regions"]["ET"]["intersection_voxels"] > 0
    )
    et_disj = sum(
        1
        for c in cases
        if c["primary_regions"]["ET"]["ref_voxels"] > 0
        and c["primary_regions"]["ET"]["pred_voxels"] > 0
        and c["primary_regions"]["ET"]["intersection_voxels"] == 0
    )
    et_fn_cases = [c for c in cases if c["primary_regions"]["ET"]["state"] == CASE_STATE_FN_EMPTY_PRED]
    netc_diag = metrics_doc["netc_overlap_and_fp_diagnostics"]
    netc_fn_groups = len(
        {c["patient_id"] for c in cases if c["auxiliary_regions"]["NETC"]["state"] == CASE_STATE_FN_EMPTY_PRED}
    )
    other_fp = metrics_doc["other_empty_ref_fp_voxels"]

    by_pt: Dict[str, List[Mapping[str, Any]]] = {}
    for c in cases:
        by_pt.setdefault(str(c["patient_id"]), []).append(c)

    return {
        "label": label,
        "epoch_zero_based": 49,
        "epoch_one_based": 50,
        "optimizer_updates": int(updates),
        "seed_description": seed_desc,
        "best_equals_final_weights": True,
        "selection_policy": "nnU-Net online patch-level validation foreground EMA pseudo-Dice (best == final at ep 50)",
        "macro4_all_pt": float(m4_all["mean"]),
        "macro4_all_ci": [float(m4_all["ci_low"]), float(m4_all["ci_high"])],
        "macro4_pres_pt": float(m4_pres["mean"]),
        "macro4_pres_ci": [float(m4_pres["ci_low"]), float(m4_pres["ci_high"])],
        "macro4_hd95_defined_pt": float(m4_hd_def["mean"]),
        "macro4_hd95_penalized_pt": float(m4_hd_pen["mean"]),
        "regions": regions,
        "et_diagnostics": {
            "n_present_ref_scans": 32,
            "n_spatial_overlap_scans": int(et_overlap),
            "n_disjoint_pred_scans": int(et_disj),
            "n_empty_pred_fn_scans": len(et_fn_cases),
            "n_empty_pred_fn_groups": len({c["patient_id"] for c in et_fn_cases}),
            "empty_ref_fp_scans": int(regions["ET"]["empty_ref_fp_scans"]),
            "empty_ref_fp_voxels": int(other_fp["ET"]),
        },
        "netc_diagnostics": {
            "n_present_ref_scans": int(netc_diag["n_present_ref_scans"]),
            "n_spatial_overlap_scans": int(netc_diag["n_nonzero_spatial_overlap_scans"]),
            "n_disjoint_pred_scans": int(netc_diag["n_disjoint_both_present_scans"]),
            "n_empty_pred_fn_scans": int(netc_diag["n_missed_empty_pred_scans"]),
            "n_empty_pred_fn_groups": int(netc_fn_groups),
            "overlap_tp_voxels": int(netc_diag["total_overlap_tp_voxels"]),
            "within_scan_fp_voxels": int(netc_diag["total_within_scan_fp_voxels"]),
            "empty_ref_fp_scans": int(netc_diag["n_absent_ref_fp_scans"]),
            "empty_ref_fp_voxels": int(netc_diag["total_absent_ref_fp_voxels"]),
        },
        "rc_empty_ref_fp_scans": int(regions["RC"]["empty_ref_fp_scans"]),
        "rc_empty_ref_fp_voxels": int(other_fp["RC"]),
        "all_four_zero_mri_fg_voxels": int(other_fp["all_four_zero_mri_fg"]),
        "patient_macro4_all": {
            pid: float(np.mean([c["primary_macro_4"]["dice_all"] for c in rows])) for pid, rows in sorted(by_pt.items())
        },
        "patient_macro4_pres": {
            pid: float(np.mean([c["primary_macro_4"]["dice_present_ref"] for c in rows if c["primary_macro_4"]["dice_present_ref"] is not None]))
            for pid, rows in sorted(by_pt.items())
        },
    }


def _extract_m3e_checkpoint_summary(
    val_summary_doc: Mapping[str, Any],
    netc_diag_doc: Mapping[str, Any],
    preds_dir: Path,
    raw_data_dir: Path,
    *,
    label: str,
    epoch_zero_based: int,
    updates: int,
    all_four_zero_override: Optional[int] = None,
) -> Dict[str, Any]:
    """Normalize M3E best / final summaries + compute exact ET overlap/disjoint & patient HD95 counts from saved preds."""
    m4_all = val_summary_doc["primary_macro_4"]["dice_all"]["patient_averaged"]
    m4_pres = val_summary_doc["primary_macro_4"]["dice_present_ref"]["patient_averaged"]
    m4_hd_def = val_summary_doc["primary_macro_4"]["hd95_defined_mm"]["patient_averaged"]
    m4_hd_pen = val_summary_doc["primary_macro_4"]["hd95_penalized_mm"]["patient_averaged"]

    # Compute exact ET spatial overlap vs disjoint & per-region contributing patient counts directly from saved native preds
    et_overlap = 0
    et_disj = 0
    et_fn_groups: set[str] = set()
    netc_fn_groups: set[str] = set()
    contrib_pts_by_region: Dict[str, set[str]] = {r: set() for r in ALL_REPORTED_REGIONS_V2}
    pt_pres_scores: Dict[str, List[float]] = {}
    all4zero_fg_total = 0

    for cs in val_summary_doc["case_scores"]:
        cid = str(cs["case_id"])
        pid = str(cs["patient_id"])
        pred = np.asarray(nib.load(str(preds_dir / f"{cid}_pred_native.nii.gz")).dataobj)
        cpaths = resolve_case_paths_v2(raw_data_dir / cid, cid, require_label=True)
        ref = np.asarray(nib.load(str(cpaths["seg"])).dataobj)

        et_p = pred == 3
        et_r = ref == 3
        if et_r.any():
            if not et_p.any():
                et_fn_groups.add(pid)
            elif (et_p & et_r).any():
                et_overlap += 1
            else:
                et_disj += 1
        if (ref == 1).any() and not (pred == 1).any():
            netc_fn_groups.add(pid)

        region_defs = {
            "ET": (pred == 3, ref == 3),
            "TC": (np.isin(pred, (1, 3)), np.isin(ref, (1, 3))),
            "WT": (np.isin(pred, (1, 2, 3)), np.isin(ref, (1, 2, 3))),
            "RC": (pred == 4, ref == 4),
            "NETC": (pred == 1, ref == 1),
            "SNFH": (pred == 2, ref == 2),
        }
        prim_pres_dices: List[float] = []
        for rname, (pm, rm) in region_defs.items():
            if pm.any() and rm.any():
                contrib_pts_by_region[rname].add(pid)
            if rname in PRIMARY_REGIONS_V2 and rm.any():
                inter = int(np.count_nonzero(pm & rm))
                denom = int(np.count_nonzero(pm)) + int(np.count_nonzero(rm))
                prim_pres_dices.append((2.0 * inter) / float(denom))
        if prim_pres_dices:
            pt_pres_scores.setdefault(pid, []).append(float(np.mean(prim_pres_dices)))

        if all_four_zero_override is None:
            nonzero_any = np.zeros(pred.shape, dtype=np.bool_)
            for mod in ("t1n", "t1c", "t2w", "t2f"):
                nonzero_any |= np.asarray(nib.load(str(cpaths[mod])).dataobj) != 0
            all4zero_fg_total += int(np.count_nonzero((pred > 0) & (~nonzero_any)))

    regions: Dict[str, Dict[str, Any]] = {}
    for rname in ALL_REPORTED_REGIONS_V2:
        pr = val_summary_doc["per_region_summary"][rname]
        st = pr["empty_reference_strata"]
        regions[rname] = {
            "group": pr["group"],
            "dice_all_pt": float(pr["patient_avg_dice_all"]),
            "dice_all_ci": None,
            "dice_pres_pt": float(pr["patient_avg_dice_present_ref"]),
            "dice_pres_ci": None,
            "hd95_defined_pt": pr["patient_avg_hd95_defined_mm"],
            "hd95_defined_n_scans": int(st[CASE_STATE_BOTH_PRESENT]),
            "hd95_defined_n_patients": len(contrib_pts_by_region[rname]),
            "hd95_excluded_fn": int(st[CASE_STATE_FN_EMPTY_PRED]),
            "hd95_excluded_fp": int(st[CASE_STATE_FP_EMPTY_REF]),
            "hd95_excluded_both_empty": int(st[CASE_STATE_BOTH_EMPTY]),
            "hd95_penalized_pt": float(pr["patient_avg_hd95_penalized_mm"]),
            "state_counts": dict(st),
            "empty_ref_fp_voxels": int(st["total_fp_voxels_on_empty_ref"]),
            "empty_ref_fp_scans": int(st[CASE_STATE_FP_EMPTY_REF]),
        }

    return {
        "label": label,
        "epoch_zero_based": int(epoch_zero_based),
        "epoch_one_based": int(epoch_zero_based) + 1,
        "optimizer_updates": int(updates),
        "selection_policy": "patient_averaged primary_macro_4.dice_all (native 41-scan inner val every 1 epoch)",
        "macro4_all_pt": float(m4_all["mean"]),
        "macro4_all_ci": [float(m4_all["ci_low"]), float(m4_all["ci_high"])],
        "macro4_pres_pt": float(m4_pres["mean"]),
        "macro4_pres_ci": [float(m4_pres["ci_low"]), float(m4_pres["ci_high"])],
        "macro4_hd95_defined_pt": float(m4_hd_def["mean"]),
        "macro4_hd95_penalized_pt": float(m4_hd_pen["mean"]),
        "regions": regions,
        "et_diagnostics": {
            "n_present_ref_scans": 32,
            "n_spatial_overlap_scans": int(et_overlap),
            "n_disjoint_pred_scans": int(et_disj),
            "n_empty_pred_fn_scans": int(regions["ET"]["hd95_excluded_fn"]),
            "n_empty_pred_fn_groups": len(et_fn_groups),
            "empty_ref_fp_scans": int(regions["ET"]["empty_ref_fp_scans"]),
            "empty_ref_fp_voxels": int(regions["ET"]["empty_ref_fp_voxels"]),
        },
        "netc_diagnostics": {
            "n_present_ref_scans": int(netc_diag_doc["n_present_ref_scans"]),
            "n_spatial_overlap_scans": int(netc_diag_doc["n_nonzero_spatial_overlap_scans"]),
            "n_disjoint_pred_scans": int(netc_diag_doc["n_disjoint_both_present_scans"]),
            "n_empty_pred_fn_scans": int(netc_diag_doc["n_missed_empty_pred_scans"]),
            "n_empty_pred_fn_groups": len(netc_fn_groups),
            "overlap_tp_voxels": int(netc_diag_doc["total_overlap_tp_voxels"]),
            "within_scan_fp_voxels": int(
                int(netc_diag_doc["total_pred_voxels_on_present_ref"]) - int(netc_diag_doc["total_overlap_tp_voxels"])
            ),
            "empty_ref_fp_scans": int(netc_diag_doc["n_empty_ref_fp_scans"]),
            "empty_ref_fp_voxels": int(netc_diag_doc["total_fp_voxels_on_empty_ref"]),
        },
        "rc_empty_ref_fp_scans": int(regions["RC"]["empty_ref_fp_scans"]),
        "rc_empty_ref_fp_voxels": int(regions["RC"]["empty_ref_fp_voxels"]),
        "all_four_zero_mri_fg_voxels": int(all_four_zero_override if all_four_zero_override is not None else all4zero_fg_total),
        "patient_macro4_all": {
            str(r["patient_id"]): float(r["primary_macro_4_dice_all"]) for r in val_summary_doc["patient_rows"]
        },
        "patient_macro4_pres": {
            pid: float(np.mean(vals)) for pid, vals in sorted(pt_pres_scores.items())
        },
    }


def investigate_rc_empty_ref_false_positives_v2(
    *,
    swin_best_eval: Mapping[str, Any],
    swin_last_eval: Mapping[str, Any],
    paths: Mapping[str, Path],
) -> Dict[str, Any]:
    """
    Investigate the exact RC empty-reference false-positive drop from 44,495 voxels
    at SwinUNETR best (epoch 28) to 5,239 voxels at final (epoch 38) across all 5
    empty-RC inner-validation scans, without retrospectively changing checkpoint selection.
    """
    swin_run = paths["swin_run_dir"]
    m3e_run = paths["m3e_run_dir"]
    raw_dir = paths["raw_data_dir"]
    nnu_orig_dir = paths["nnu_orig_val_dir"]
    nnu_s26_dir = paths["nnu_s26_val_dir"]

    empty_rc_ids = sorted(
        str(cr["case_id"])
        for cr in swin_best_eval["case_results"]
        if int(cr["primary_regions"]["RC"]["ref_voxels"]) == 0
    )

    per_scan: List[Dict[str, Any]] = []
    agg_ref_under_best_rc: Dict[str, int] = {name: 0 for name in LABEL_CODE_NAMES_V2.values()}
    agg_last_on_best_rc: Dict[str, int] = {name: 0 for name in LABEL_CODE_NAMES_V2.values()}

    for cid in empty_rc_ids:
        p_best = np.asarray(nib.load(str(swin_run / "native_preds_best" / f"{cid}_pred.nii.gz")).dataobj)
        p_last = np.asarray(nib.load(str(swin_run / "native_preds_last" / f"{cid}_pred.nii.gz")).dataobj)
        p_m3e_b = np.asarray(
            nib.load(str(m3e_run / "post_eval" / "best_checkpoint" / "predictions" / f"{cid}_pred_native.nii.gz")).dataobj
        )
        p_m3e_l = np.asarray(
            nib.load(
                str(m3e_run / "post_eval" / "last_completed_checkpoint" / "predictions" / f"{cid}_pred_native.nii.gz")
            ).dataobj
        )
        p_nnu1 = np.asarray(nib.load(str(nnu_orig_dir / f"{cid}.nii")).dataobj)
        p_nnu2 = np.asarray(nib.load(str(nnu_s26_dir / f"{cid}.nii")).dataobj)

        cpaths = resolve_case_paths_v2(raw_dir / cid, cid, require_label=True)
        ref = np.asarray(nib.load(str(cpaths["seg"])).dataobj)
        nonzero_mri = np.zeros(ref.shape, dtype=np.bool_)
        for mod in ("t1n", "t1c", "t2w", "t2f"):
            nonzero_mri |= np.asarray(nib.load(str(cpaths[mod])).dataobj) != 0

        rc_b = p_best == 4
        rc_l = p_last == 4
        _, n_cc_b = ndimage.label(rc_b)
        _, n_cc_l = ndimage.label(rc_l)

        ref_counts = {
            LABEL_CODE_NAMES_V2[int(k)]: int(v) for k, v in zip(*np.unique(ref[rc_b], return_counts=True))
        } if rc_b.any() else {}
        last_counts = {
            LABEL_CODE_NAMES_V2[int(k)]: int(v) for k, v in zip(*np.unique(p_last[rc_b], return_counts=True))
        } if rc_b.any() else {}

        for k, v in ref_counts.items():
            agg_ref_under_best_rc[k] += v
        for k, v in last_counts.items():
            agg_last_on_best_rc[k] += v

        per_scan.append(
            {
                "case_id": cid,
                "patient_id": cid.rsplit("-", 1)[0],
                "swin_best_rc_fp_voxels": int(rc_b.sum()),
                "swin_best_rc_cc_count": int(n_cc_b),
                "swin_last_rc_fp_voxels": int(rc_l.sum()),
                "swin_last_rc_cc_count": int(n_cc_l),
                "delta_voxels_last_minus_best": int(rc_l.sum()) - int(rc_b.sum()),
                "swin_best_rc_fp_outside_nonzero_mri": int(np.count_nonzero(rc_b & (~nonzero_mri))),
                "m3e_best_rc_fp_voxels": int((p_m3e_b == 4).sum()),
                "m3e_last_rc_fp_voxels": int((p_m3e_l == 4).sum()),
                "nnunet_orig_rc_fp_voxels": int((p_nnu1 == 4).sum()),
                "nnunet_s26_rc_fp_voxels": int((p_nnu2 == 4).sum()),
                "ref_labels_under_swin_best_rc_fp": ref_counts,
                "swin_last_labels_on_swin_best_rc_fp": last_counts,
            }
        )

    # Also summarize why best (ep 28) still beat last (ep 38) on the frozen selection metric
    sw_b_by_id = {c["case_id"]: c for c in swin_best_eval["case_results"]}
    sw_l_by_id = {c["case_id"]: c for c in swin_last_eval["case_results"]}
    major_shifts: List[Dict[str, Any]] = []
    for cid in sorted(sw_b_by_id):
        d = float(sw_l_by_id[cid]["primary_macro_4"]["dice_all"]) - float(sw_b_by_id[cid]["primary_macro_4"]["dice_all"])
        if abs(d) >= 0.05:
            major_shifts.append(
                {
                    "case_id": cid,
                    "patient_id": str(sw_b_by_id[cid]["patient_id"]),
                    "best_macro4_all": round(float(sw_b_by_id[cid]["primary_macro_4"]["dice_all"]), 4),
                    "last_macro4_all": round(float(sw_l_by_id[cid]["primary_macro_4"]["dice_all"]), 4),
                    "delta_last_minus_best": round(d, 4),
                    "best_rc_dice": round(float(sw_b_by_id[cid]["primary_regions"]["RC"]["dice"]), 4),
                    "last_rc_dice": round(float(sw_l_by_id[cid]["primary_regions"]["RC"]["dice"]), 4),
                    "best_et_state": sw_b_by_id[cid]["primary_regions"]["ET"]["state"],
                    "last_et_state": sw_l_by_id[cid]["primary_regions"]["ET"]["state"],
                }
            )

    total_best = sum(r["swin_best_rc_fp_voxels"] for r in per_scan)
    total_last = sum(r["swin_last_rc_fp_voxels"] for r in per_scan)
    p02609_best = sum(r["swin_best_rc_fp_voxels"] for r in per_scan if r["patient_id"] == "BraTS-GLI-02609")
    p02609_last = sum(r["swin_last_rc_fp_voxels"] for r in per_scan if r["patient_id"] == "BraTS-GLI-02609")

    return {
        "n_empty_rc_scans": len(per_scan),
        "n_empty_rc_patient_groups": len({r["patient_id"] for r in per_scan}),
        "total_swin_best_rc_fp_voxels": int(total_best),
        "total_swin_last_rc_fp_voxels": int(total_last),
        "relative_reduction_pct": round(100.0 * (total_best - total_last) / max(total_best, 1), 2),
        "patient_02609_share_of_best_fp_pct": round(100.0 * p02609_best / max(total_best, 1), 2),
        "patient_02609_best_to_last_voxels": [int(p02609_best), int(p02609_last)],
        "aggregate_ref_labels_under_swin_best_rc_fp": agg_ref_under_best_rc,
        "aggregate_swin_last_labels_on_swin_best_rc_fp": agg_last_on_best_rc,
        "per_scan": per_scan,
        "major_macro4_case_shifts_best_to_last": sorted(major_shifts, key=lambda x: x["delta_last_minus_best"]),
        "selection_policy_preserved": (
            "Original pre-declared checkpoint selection (best.pt at epoch 28 / 0-based 27, "
            "Macro-4 All-State 0.658106 vs final epoch 38 / 0-based 37 at 0.649192) is preserved "
            "unchanged. Epoch 38 reduced empty-reference RC FP voxels by 88.2% (44,495 -> 5,239), "
            "chiefly by relabeling background-overlapping RC predictions in BraTS-GLI-02609 back to BG, "
            "but simultaneously reduced RC Present-Ref Dice (0.8374 -> 0.8074, including 1 new RC FN on "
            "BraTS-GLI-02103-106) and introduced an empty-reference ET/TC FP on BraTS-GLI-02247-104 "
            "(Macro-4 drop -0.4955)."
        ),
    }


def select_deterministic_overlay_cases_v2(
    *,
    swin_best_eval: Mapping[str, Any],
    swin_last_eval: Mapping[str, Any],
    nnu_orig_eval: Mapping[str, Any],
    nnu_s26_eval: Mapping[str, Any],
    rc_fp_audit: Mapping[str, Any],
) -> List[Dict[str, Any]]:
    """
    Deterministically select 4 representative native-space overlay cases from saved
    predictions covering improvements, failures, and the RC empty-ref FP contrast.
    """
    sw_b = {c["case_id"]: c for c in swin_best_eval["case_results"]}
    sw_l = {c["case_id"]: c for c in swin_last_eval["case_results"]}
    n1 = {c["case_id"]: c for c in nnu_orig_eval["per_case_results"]}
    n2 = {c["case_id"]: c for c in nnu_s26_eval["per_case_results"]}

    # 1. Best ET recovery among nnU-Net's 9 recurring empty-prediction ET misses
    nnu_rec_et_fn = sorted(
        cid
        for cid in n1
        if n1[cid]["primary_regions"]["ET"]["state"] == CASE_STATE_FN_EMPTY_PRED
        and n2[cid]["primary_regions"]["ET"]["state"] == CASE_STATE_FN_EMPTY_PRED
    )
    et_rec_cid = max(
        nnu_rec_et_fn,
        key=lambda cid: (float(sw_b[cid]["primary_regions"]["ET"]["dice"]), -ord(cid[-1])),
    )

    # 2. Best NETC recovery where BOTH nnU-Net runs missed NETC (empty pred FN)
    nnu_both_netc_fn = sorted(
        cid
        for cid in n1
        if n1[cid]["auxiliary_regions"]["NETC"]["state"] == CASE_STATE_FN_EMPTY_PRED
        and n2[cid]["auxiliary_regions"]["NETC"]["state"] == CASE_STATE_FN_EMPTY_PRED
    )
    netc_rec_cid = max(
        nnu_both_netc_fn,
        key=lambda cid: (float(sw_b[cid]["auxiliary_regions"]["NETC"]["dice"]), -ord(cid[-1])),
    )

    # 3. Failure case: SwinUNETR-best ET empty-prediction FN with largest reference ET volume
    sw_et_fn = sorted(
        cid for cid, c in sw_b.items() if c["primary_regions"]["ET"]["state"] == CASE_STATE_FN_EMPTY_PRED
    )
    et_fail_cid = max(
        sw_et_fn,
        key=lambda cid: (int(sw_b[cid]["primary_regions"]["ET"]["ref_voxels"]), cid),
    )

    # 4. Largest RC empty-reference FP contrast between SwinUNETR best (ep 28) and final (ep 38)
    rc_fp_row = max(
        rc_fp_audit["per_scan"],
        key=lambda r: (int(r["swin_best_rc_fp_voxels"]), r["case_id"]),
    )

    return [
        {
            "role": "et_recovery_over_nnunet",
            "title": "ET Recovery on Recurring nnU-Net Miss",
            "case_id": et_rec_cid,
            "patient_id": str(sw_b[et_rec_cid]["patient_id"]),
            "focus_region": "ET",
            "selection_rule": "Argmax SwinUNETR-best ET Dice among nnU-Net's 9 recurring ET empty-prediction misses",
            "swin_best_et_dice": round(float(sw_b[et_rec_cid]["primary_regions"]["ET"]["dice"]), 4),
            "swin_last_et_dice": round(float(sw_l[et_rec_cid]["primary_regions"]["ET"]["dice"]), 4),
            "ref_et_voxels": int(sw_b[et_rec_cid]["primary_regions"]["ET"]["ref_voxels"]),
        },
        {
            "role": "netc_recovery_over_nnunet_and_m3e",
            "title": "Small NETC Recovery Missed by Both nnU-Net Runs",
            "case_id": netc_rec_cid,
            "patient_id": str(sw_b[netc_rec_cid]["patient_id"]),
            "focus_region": "NETC",
            "selection_rule": "Argmax SwinUNETR-best NETC Dice among scans missed by both nnU-Net runs",
            "swin_best_netc_dice": round(float(sw_b[netc_rec_cid]["auxiliary_regions"]["NETC"]["dice"]), 4),
            "swin_last_netc_dice": round(float(sw_l[netc_rec_cid]["auxiliary_regions"]["NETC"]["dice"]), 4),
            "ref_netc_voxels": int(sw_b[netc_rec_cid]["auxiliary_regions"]["NETC"]["ref_voxels"]),
        },
        {
            "role": "failure_et_empty_pred_fn",
            "title": "ET Empty-Prediction Failure (Missed by SwinUNETR-Best & nnU-Net)",
            "case_id": et_fail_cid,
            "patient_id": str(sw_b[et_fail_cid]["patient_id"]),
            "focus_region": "ET",
            "selection_rule": "Largest reference ET volume among SwinUNETR-best empty-prediction ET misses",
            "swin_best_et_dice": round(float(sw_b[et_fail_cid]["primary_regions"]["ET"]["dice"]), 4),
            "swin_last_et_pred_voxels": int(sw_l[et_fail_cid]["primary_regions"]["ET"]["pred_voxels"]),
            "ref_et_voxels": int(sw_b[et_fail_cid]["primary_regions"]["ET"]["ref_voxels"]),
        },
        {
            "role": "rc_empty_ref_fp_best_vs_final",
            "title": "Largest RC Empty-Reference False Positive (Best Ep 28 vs Final Ep 38)",
            "case_id": str(rc_fp_row["case_id"]),
            "patient_id": str(rc_fp_row["patient_id"]),
            "focus_region": "RC_FP",
            "selection_rule": "Argmax SwinUNETR-best RC empty-reference FP voxels across the 5 empty-RC scans",
            "swin_best_rc_fp_voxels": int(rc_fp_row["swin_best_rc_fp_voxels"]),
            "swin_last_rc_fp_voxels": int(rc_fp_row["swin_last_rc_fp_voxels"]),
        },
    ]


def build_swin_unetr_review_summary_v2(repo_root: Path) -> Dict[str, Any]:
    """
    Build the complete verified read-only review summary comparing SwinUNETR
    Fold 0 (best & final) against M3E (best & final) and both nnU-Net v2 runs.
    """
    paths = default_swin_unetr_review_paths_v2(repo_root)
    artifact_ver = verify_swin_unetr_recovered_reports_v2(paths["swin_review_root"])

    sw_run = paths["swin_run_dir"]
    sw_meta = _load_json(sw_run / "run_metadata.json")
    sw_hist = _load_json(sw_run / "epoch_history.json")["history"]
    sw_preflight = _load_json(sw_run / "preflight_report.json")
    sw_best_eval = _load_json(sw_run / "native_val_eval_best.json")
    sw_last_eval = _load_json(sw_run / "native_val_eval_last.json")

    failed_v1_ver = _load_json(paths["swin_failed_v1_dir"] / "recovery_verification.json")
    failed_v1_meta = _load_json(
        paths["swin_failed_v1_dir"] / "outputs" / "swin_unetr_fold0_baseline" / "run_metadata.json"
    )

    m3e_rev = _load_json(paths["m3e_review_summary"])
    m3e_best_s = _load_json(paths["m3e_run_dir"] / "best_val_summary.json")
    m3e_last_s = _load_json(paths["m3e_run_dir"] / "last_completed_val_summary.json")

    nnu_orig_sum = _load_json(paths["nnu_orig_summary"])
    nnu_s26_eval = _load_json(paths["nnu_s26_eval"])

    # Establish fresh-rerun evidence explicitly
    fresh_rerun_evidence = {
        "resumed_from": sw_meta["resumed_from"],
        "resume_compatibility": sw_meta["resume_compatibility"],
        "resume_staging_verification": sw_meta["resume_staging_verification"],
        "kaggle_dataset_sources": artifact_ver["kaggle_dataset_sources"],
        "first_logged_epoch_zero_based": int(sw_hist[0]["epoch"]),
        "first_logged_epoch_one_based": int(sw_hist[0]["epoch"]) + 1,
        "first_epoch_wall_seconds_cold_cache": float(sw_hist[0]["epoch_wall_seconds"]),
        "session_wall_seconds": float(sw_meta["session_wall_seconds"]),
        "session_wall_hours": round(float(sw_meta["session_wall_seconds"]) / 3600.0, 2),
        "conclusion": (
            "Fresh rerun from scratch (NOT resumed from the failed Version 1 epoch-1 checkpoint): "
            "resumed_from=None, resume_staging_verification=None, only brats2024-small-dataset was "
            "attached on Kaggle Version 2, and training ran continuously from epoch 1 (0-based 0, "
            "cold-cache 446.5 s) through epoch 38 (0-based 37, 4,484 updates) in 5.60 h."
        ),
    }

    # Document failed Version 1 run & commit 9f86df40 correction separately
    v1_failure_record = {
        "kaggle_version_number": 1,
        "preserved_local_path": "outputs/swin_unetr_kaggle_recovered/",
        "source_commit_sha": failed_v1_meta["code_provenance"]["git_commit"],
        "epochs_completed_before_failure": int(failed_v1_meta["epochs_completed"]),
        "saved_checkpoint_epoch_zero_based": int(failed_v1_ver["checkpoint_epoch_zero_based"]),
        "saved_checkpoint_epoch_one_based": int(failed_v1_ver["checkpoint_epoch_zero_based"]) + 1,
        "saved_checkpoint_sha256": failed_v1_ver["checkpoint_sha256"],
        "failure_cause": (
            "Epoch 1 (0-based 0) completed and saved last.pt cleanly, then epoch 2 (0-based 1) "
            "first native validation failed because evaluate_swin_unetr_native_val_v2 called "
            "resolve_case_paths_v2(Path(data_dir), cid, require_seg=False) instead of "
            "resolve_case_paths_v2(Path(data_dir) / cid, cid, require_label=False)."
        ),
        "fix_commit_sha": "9f86df4063b254976fb8322735f150cb7a31d699",
        "fix_scope": (
            "Fixed raw-MRI path and keyword argument in swin_unetr_fold0_v2.py and added "
            "test_native_validation_reads_nested_raw_modalities_for_zero_mri_audit. "
            "Changed no model, optimizer, loss, seed, split, or checkpoint-selection rule."
        ),
    }

    # Cross-model normalized checkpoints (preserving original selection policies; finals reported separately)
    swin_best_summary = _extract_swin_checkpoint_summary(
        sw_best_eval, label="SwinUNETR Best (ep 28 / 3,304 upd)", updates=28 * 118
    )
    swin_last_summary = _extract_swin_checkpoint_summary(
        sw_last_eval, label="SwinUNETR Final (ep 38 / 4,484 upd)", updates=int(sw_meta["global_step"])
    )
    m3e_best_summary = _extract_m3e_checkpoint_summary(
        m3e_best_s,
        m3e_rev["structured_comparison"]["m3e_best_netc_spatial_overlap"],
        paths["m3e_run_dir"] / "post_eval" / "best_checkpoint" / "predictions",
        paths["raw_data_dir"],
        label="M3E Best (ep 17 / 2,006 upd)",
        epoch_zero_based=16,
        updates=17 * 118,
        all_four_zero_override=8411,
    )
    m3e_last_summary = _extract_m3e_checkpoint_summary(
        m3e_last_s,
        m3e_rev["structured_comparison"]["m3e_final_or_latest_netc_spatial_overlap"],
        paths["m3e_run_dir"] / "post_eval" / "last_completed_checkpoint" / "predictions",
        paths["raw_data_dir"],
        label="M3E Final (ep 27 / 3,186 upd)",
        epoch_zero_based=26,
        updates=27 * 118,
    )
    nnu_orig_summary = _extract_nnunet_checkpoint_summary(
        nnu_orig_sum["nnunet_metrics_v2"],
        label="nnU-Net v2 Orig (ep 50 / 12,500 upd; best==final)",
        seed_desc="unseeded",
    )
    nnu_s26_summary = _extract_nnunet_checkpoint_summary(
        nnu_s26_eval["checkpoints"]["checkpoint_best"],
        label="nnU-Net v2 Seed2026 (ep 50 / 12,500 upd; best==final)",
        seed_desc="seed=2026",
    )

    rc_fp_audit = investigate_rc_empty_ref_false_positives_v2(
        swin_best_eval=sw_best_eval,
        swin_last_eval=sw_last_eval,
        paths=paths,
    )

    selected_overlays = select_deterministic_overlay_cases_v2(
        swin_best_eval=sw_best_eval,
        swin_last_eval=sw_last_eval,
        nnu_orig_eval=nnu_orig_sum["nnunet_metrics_v2"],
        nnu_s26_eval=nnu_s26_eval["checkpoints"]["checkpoint_best"],
        rc_fp_audit=rc_fp_audit,
    )

    # Cross-model ET breakdown on nnU-Net's 9 recurring misses
    sw_b_by_id = {c["case_id"]: c for c in sw_best_eval["case_results"]}
    sw_l_by_id = {c["case_id"]: c for c in sw_last_eval["case_results"]}
    n1_by_id = {c["case_id"]: c for c in nnu_orig_sum["nnunet_metrics_v2"]["per_case_results"]}
    n2_by_id = {c["case_id"]: c for c in nnu_s26_eval["checkpoints"]["checkpoint_best"]["per_case_results"]}
    nnu_rec_et_fn = sorted(
        cid
        for cid in n1_by_id
        if n1_by_id[cid]["primary_regions"]["ET"]["state"] == CASE_STATE_FN_EMPTY_PRED
        and n2_by_id[cid]["primary_regions"]["ET"]["state"] == CASE_STATE_FN_EMPTY_PRED
    )
    et_on_nnu_recurring = [
        {
            "case_id": cid,
            "patient_id": str(sw_b_by_id[cid]["patient_id"]),
            "ref_et_voxels": int(sw_b_by_id[cid]["primary_regions"]["ET"]["ref_voxels"]),
            "swin_best_state": sw_b_by_id[cid]["primary_regions"]["ET"]["state"],
            "swin_best_pred_voxels": int(sw_b_by_id[cid]["primary_regions"]["ET"]["pred_voxels"]),
            "swin_best_overlap_voxels": int(sw_b_by_id[cid]["primary_regions"]["ET"]["intersection_voxels"]),
            "swin_best_dice": round(float(sw_b_by_id[cid]["primary_regions"]["ET"]["dice"]), 4),
            "swin_last_pred_voxels": int(sw_l_by_id[cid]["primary_regions"]["ET"]["pred_voxels"]),
            "swin_last_overlap_voxels": int(sw_l_by_id[cid]["primary_regions"]["ET"]["intersection_voxels"]),
            "swin_last_dice": round(float(sw_l_by_id[cid]["primary_regions"]["ET"]["dice"]), 4),
        }
        for cid in nnu_rec_et_fn
    ]

    # Confirm SwinUNETR-best overlapped on ALL 23 scans where nnU-Net overlapped ET
    nnu_detected_et = {
        cid for cid, c in n2_by_id.items() if c["primary_regions"]["ET"]["intersection_voxels"] > 0
    }
    swin_detected_et = {
        cid for cid, c in sw_b_by_id.items() if c["primary_regions"]["ET"]["intersection_voxels"] > 0
    }

    summary = {
        "review_version": SWIN_UNETR_REVIEW_V2_VERSION,
        "read_only_analysis": True,
        "outer_test_locked": True,
        "artifact_verification": artifact_ver,
        "run_record": {
            "run_id": sw_meta["run_id"],
            "source_commit_sha": sw_meta["code_provenance"]["git_commit"],
            "monai_version": sw_meta["model_metadata"]["monai_info"]["installed_version"],
            "parameter_count": int(sw_meta["model_metadata"]["parameter_counts"]["total"]),
            "explicit_seed": int(sw_meta["config"]["seed"]),
            "epochs_completed": int(sw_meta["epochs_completed"]),
            "planned_max_epochs": int(sw_meta["planned_max_epochs"]),
            "optimizer_updates_completed": int(sw_meta["global_step"]),
            "val_every_n_epochs": int(sw_meta["config"]["val_every_n_epochs"]),
            "run_status": sw_meta["run_status"],
            "stop_reason": sw_meta["stop_reason"],
            "early_stopping_state": sw_meta["early_stopping_state"],
            "best_epoch_zero_based": int(sw_meta["best_epoch"]),
            "best_epoch_one_based": int(sw_meta["best_epoch"]) + 1,
            "best_updates": (int(sw_meta["best_epoch"]) + 1) * 118,
            "final_epoch_zero_based": int(sw_last_eval["checkpoint_epoch"]),
            "final_epoch_one_based": int(sw_last_eval["checkpoint_epoch"]) + 1,
            "final_updates": int(sw_meta["global_step"]),
            "preflight_measured_step_sec": sw_preflight["measured_model_step"]["step_sec_mean"],
            "preflight_peak_alloc_mb": sw_preflight["measured_model_step"]["train_peak_allocated_mb"],
            "preflight_peak_reserved_mb": sw_preflight["measured_model_step"]["train_peak_reserved_mb"],
            "preflight_val_sec_per_scan": sw_preflight["measured_val_probe"]["val_sec_per_scan_mean"],
        },
        "fresh_rerun_evidence": fresh_rerun_evidence,
        "version1_validation_failure_record": v1_failure_record,
        "dataset_provenance_disclosure": sw_meta["config"]["dataset_provenance"],
        "models": {
            "swin_best": swin_best_summary,
            "swin_final": swin_last_summary,
            "m3e_best": m3e_best_summary,
            "m3e_final": m3e_last_summary,
            "nnunet_orig": nnu_orig_summary,
            "nnunet_seed2026": nnu_s26_summary,
        },
        "et_overlap_vs_nnunet": {
            "nnunet_detected_et_scans": len(nnu_detected_et),
            "swin_best_detected_et_scans": len(swin_detected_et),
            "swin_best_covers_all_nnunet_detected_et": nnu_detected_et.issubset(swin_detected_et),
            "swin_best_recovered_from_nnunet_9_misses": sum(1 for r in et_on_nnu_recurring if r["swin_best_overlap_voxels"] > 0),
            "swin_best_disjoint_on_nnunet_9_misses": sum(
                1 for r in et_on_nnu_recurring if r["swin_best_pred_voxels"] > 0 and r["swin_best_overlap_voxels"] == 0
            ),
            "swin_best_empty_fn_on_nnunet_9_misses": sum(1 for r in et_on_nnu_recurring if r["swin_best_pred_voxels"] == 0),
            "per_nnunet_recurring_miss": et_on_nnu_recurring,
        },
        "rc_empty_ref_fp_investigation": rc_fp_audit,
        "selected_overlay_cases": selected_overlays,
        "epoch_history": sw_hist,
    }
    return summary


# ══════════════════════════════════════════════════════════════════════════════
# PUBLICATION-QUALITY REVIEW FIGURES (STORED UNDER IGNORED outputs/)
# ══════════════════════════════════════════════════════════════════════════════

def _plot_training_and_val_curves(summary: Mapping[str, Any], out_path: Path) -> Path:
    hist = summary["epoch_history"]
    epochs = [int(h["epoch"]) + 1 for h in hist]
    tr_total = [float(h["train_loss"]) for h in hist]
    tr_dice = [float(h["train_dice_loss"]) for h in hist]
    tr_ce = [float(h["train_ce_loss"]) for h in hist]
    lrs = [float(h["lr"]) for h in hist]

    val_eps = [int(h["epoch"]) + 1 for h in hist if h["val_selection_score"] is not None]
    val_scores = [float(h["val_selection_score"]) for h in hist if h["val_selection_score"] is not None]

    best_ep1 = int(summary["run_record"]["best_epoch_one_based"])
    best_score = float(summary["models"]["swin_best"]["macro4_all_pt"])
    final_ep1 = int(summary["run_record"]["final_epoch_one_based"])
    final_score = float(summary["models"]["swin_final"]["macro4_all_pt"])

    fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.2), dpi=160)

    # Panel A: Training Loss & Cosine LR
    ax0 = axes[0]
    ax0.plot(epochs, tr_total, color="#1f77b4", lw=2.0, label="Total Loss (Dice + CE)")
    ax0.plot(epochs, tr_dice, color="#ff7f0e", lw=1.6, ls="--", label="Soft Dice Loss (fg 1-4)")
    ax0.plot(epochs, tr_ce, color="#2ca02c", lw=1.6, ls=":", label="Cross-Entropy Loss (0-4)")
    ax0.axvline(best_ep1, color="#d62728", ls="-.", lw=1.3, alpha=0.85, label=f"Best Ep {best_ep1} (3,304 upd)")
    ax0.set_title("A. SwinUNETR Fold 0 Training Loss & Cosine LR", fontsize=11.5, fontweight="bold")
    ax0.set_xlabel("Displayed Epoch (1-based; 118 updates/epoch)")
    ax0.set_ylabel("Training Loss")
    ax0.set_xlim(1, 39)
    ax0.grid(True, alpha=0.25)

    ax0_lr = ax0.twinx()
    ax0_lr.plot(epochs, [lr * 1e4 for lr in lrs], color="#7f7f7f", lw=1.3, alpha=0.65, label="LR (x1e-4)")
    ax0_lr.set_ylabel("Learning Rate (x1e-4)", color="#555555")
    ax0_lr.tick_params(axis="y", labelcolor="#555555")

    h1, l1 = ax0.get_legend_handles_labels()
    h2, l2 = ax0_lr.get_legend_handles_labels()
    ax0.legend(h1 + h2, l1 + l2, loc="upper right", fontsize=8.3, framealpha=0.92)

    # Panel B: Validation Macro-4 All-State (every 2 epochs) + Reference Lines
    ax1 = axes[1]
    ax1.axvspan(best_ep1, final_ep1, color="#fde0dd", alpha=0.45, label="Early-stop patience (5 val checks = 10 ep)")
    ax1.plot(
        val_eps,
        val_scores,
        color="#1f77b4",
        lw=2.1,
        marker="o",
        markersize=5.2,
        label="SwinUNETR Val Macro-4 All (every 2 ep)",
    )
    ax1.scatter([best_ep1], [best_score], color="#d62728", s=85, zorder=5, label=f"Best Ep {best_ep1}: {best_score:.4f}")
    ax1.scatter([final_ep1], [final_score], color="#9467bd", marker="s", s=70, zorder=5, label=f"Final Ep {final_ep1}: {final_score:.4f}")

    m3e_b = summary["models"]["m3e_best"]["macro4_all_pt"]
    nnu1_b = summary["models"]["nnunet_orig"]["macro4_all_pt"]
    nnu2_b = summary["models"]["nnunet_seed2026"]["macro4_all_pt"]
    ax1.axhline(m3e_b, color="#ff7f0e", ls="--", lw=1.4, label=f"M3E Best (ep 17 / 2,006 upd): {m3e_b:.4f}")
    ax1.axhline(nnu1_b, color="#2ca02c", ls="--", lw=1.4, label=f"nnU-Net Orig (12,500 upd): {nnu1_b:.4f}")
    ax1.axhline(nnu2_b, color="#17becf", ls=":", lw=1.5, label=f"nnU-Net Seed2026 (12,500 upd): {nnu2_b:.4f}")

    ax1.set_title("B. Inner-Val Macro-4 All-State Dice (Validated Every 2 Epochs)", fontsize=11.5, fontweight="bold")
    ax1.set_xlabel("Displayed Epoch (1-based; val checks at even epochs 2..38)")
    ax1.set_ylabel("Patient-Averaged Macro-4 All-State Dice")
    ax1.set_xlim(1, 39)
    ax1.set_ylim(0.40, 0.80)
    ax1.set_xticks(val_eps)
    ax1.tick_params(axis="x", labelsize=8)
    ax1.grid(True, alpha=0.25)
    ax1.legend(loc="lower right", fontsize=8.0, framealpha=0.92)

    fig.suptitle(
        "SwinUNETR Fold 0 Baseline (Fresh Rerun, Seed 20260501, Commit 9f86df40) — Learning Dynamics (Inner Val Only)",
        fontsize=12.5,
        fontweight="bold",
        y=1.01,
    )
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(out_path), bbox_inches="tight")
    plt.close(fig)
    return out_path


def _plot_region_and_patient_comparison(summary: Mapping[str, Any], out_path: Path) -> Path:
    models_order = [
        ("m3e_best", "M3E Best\n(ep17 / 2,006 upd)", "#ff7f0e"),
        ("swin_best", "SwinUNETR Best\n(ep28 / 3,304 upd)", "#1f77b4"),
        ("swin_final", "SwinUNETR Final\n(ep38 / 4,484 upd)", "#6baed6"),
        ("nnunet_orig", "nnU-Net Orig\n(ep50 / 12,500 upd)", "#2ca02c"),
        ("nnunet_seed2026", "nnU-Net Seed2026\n(ep50 / 12,500 upd)", "#17becf"),
    ]
    regions = ["Macro-4", "ET", "TC", "WT", "RC", "NETC", "SNFH"]

    fig, axes = plt.subplots(2, 1, figsize=(15.0, 9.6), dpi=160)

    # Panel A: Per-Region Present-Ref (solid) vs All-State (hatched)
    ax0 = axes[0]
    x = np.arange(len(regions))
    width = 0.155
    for idx, (mkey, mlabel, color) in enumerate(models_order):
        m = summary["models"][mkey]
        vals_pres = [m["macro4_pres_pt"]] + [m["regions"][r]["dice_pres_pt"] for r in regions[1:]]
        vals_all = [m["macro4_all_pt"]] + [m["regions"][r]["dice_all_pt"] for r in regions[1:]]
        offset = (idx - 2.0) * width
        bars = ax0.bar(x + offset, vals_all, width=width * 0.92, color=color, alpha=0.88, edgecolor="#222222", lw=0.6, label=mlabel.replace("\n", " "))
        ax0.scatter(
            x + offset,
            vals_pres,
            color="#111111",
            marker="D",
            s=18,
            zorder=5,
            label="Present-Ref Dice (diamond)" if idx == 0 else None,
        )
        for b, v in zip(bars, vals_all):
            ax0.text(b.get_x() + b.get_width() / 2.0, v + 0.012, f"{v:.2f}", ha="center", va="bottom", fontsize=6.8, rotation=90)

    ax0.set_title(
        "A. Patient-Averaged Dice Across Pipelines (Bars = All-State Dice; Black Diamonds = Present-Ref Dice)",
        fontsize=11.5,
        fontweight="bold",
    )
    ax0.set_xticks(x)
    ax0.set_xticklabels(regions, fontsize=10, fontweight="bold")
    ax0.set_ylabel("Patient-Averaged Dice")
    ax0.set_ylim(0.0, 1.08)
    ax0.grid(True, axis="y", alpha=0.25)
    ax0.legend(loc="upper center", bbox_to_anchor=(0.5, -0.10), ncol=3, fontsize=8.3, framealpha=0.92)

    # Panel B: All 8 Fold 0 Inner-Validation Base-ID Groups
    ax1 = axes[1]
    pids = sorted(summary["models"]["swin_best"]["patient_macro4_all"].keys())
    xp = np.arange(len(pids))
    for idx, (mkey, mlabel, color) in enumerate(models_order):
        m = summary["models"][mkey]
        vals = [m["patient_macro4_all"][pid] for pid in pids]
        offset = (idx - 2.0) * width
        bars = ax1.bar(xp + offset, vals, width=width * 0.92, color=color, alpha=0.88, edgecolor="#222222", lw=0.6)
        for b, v in zip(bars, vals):
            ax1.text(b.get_x() + b.get_width() / 2.0, v + 0.012, f"{v:.2f}", ha="center", va="bottom", fontsize=6.6, rotation=90)

    ax1.set_title(
        "B. Patient-Level Macro-4 All-State Dice Across All 8 Fold 0 Inner-Validation Groups",
        fontsize=11.5,
        fontweight="bold",
    )
    ax1.set_xticks(xp)
    ax1.set_xticklabels(pids, fontsize=9, rotation=15, ha="right")
    ax1.set_ylabel("Macro-4 All-State Dice")
    ax1.set_ylim(0.0, 1.08)
    ax1.grid(True, axis="y", alpha=0.25)

    fig.suptitle(
        "Cross-Pipeline Fold 0 Inner-Validation Comparison (Different Pipelines, Budgets & Selection Rules; Outer Test Locked)",
        fontsize=12.5,
        fontweight="bold",
        y=1.01,
    )
    fig.tight_layout()
    fig.savefig(str(out_path), bbox_inches="tight")
    plt.close(fig)
    return out_path


def _plot_hd95_and_diagnostics(summary: Mapping[str, Any], out_path: Path) -> Path:
    fig, axes = plt.subplots(1, 3, figsize=(17.0, 5.4), dpi=160)
    models = [
        ("m3e_best", "M3E Best", "#ff7f0e"),
        ("swin_best", "Swin Best", "#1f77b4"),
        ("swin_final", "Swin Final", "#6baed6"),
        ("nnunet_orig", "nnU-Net Orig", "#2ca02c"),
        ("nnunet_seed2026", "nnU-Net S26", "#17becf"),
    ]
    regs = ["ET", "TC", "WT", "RC", "NETC"]
    x = np.arange(len(regs))
    w = 0.16

    # Panel A: Defined-Only HD95 (with contributing scan counts annotated!)
    ax0 = axes[0]
    for i, (mk, ml, col) in enumerate(models):
        m = summary["models"][mk]
        vals = [float(m["regions"][r]["hd95_defined_pt"]) for r in regs]
        counts = [int(m["regions"][r]["hd95_defined_n_scans"]) for r in regs]
        off = (i - 2.0) * w
        bars = ax0.bar(x + off, vals, width=w * 0.9, color=col, edgecolor="#222", lw=0.5, label=ml)
        for b, v, cnt in zip(bars, vals, counts):
            ax0.text(b.get_x() + b.get_width() / 2.0, v + 0.5, f"{cnt}", ha="center", va="bottom", fontsize=6.5, color="#333333")
    ax0.set_title("A. Defined-Only HD95 (mm)\n(Numbers = contributing scans; excludes FN/FP)", fontsize=10.2, fontweight="bold")
    ax0.set_xticks(x)
    ax0.set_xticklabels(regs, fontweight="bold")
    ax0.set_ylabel("Defined-Only HD95 (mm)")
    ax0.set_ylim(0, 31)
    ax0.grid(True, axis="y", alpha=0.25)
    ax0.legend(loc="upper right", fontsize=7.5)

    # Panel B: Penalized HD95 (337 mm penalty for empty-case FN/FP)
    ax1 = axes[1]
    for i, (mk, ml, col) in enumerate(models):
        m = summary["models"][mk]
        vals = [float(m["regions"][r]["hd95_penalized_pt"]) for r in regs]
        off = (i - 2.0) * w
        ax1.bar(x + off, vals, width=w * 0.9, color=col, edgecolor="#222", lw=0.5, label=ml)
    ax1.set_title("B. Penalized HD95 (mm)\n(337 mm penalty on FN/FP; 0 mm both-empty)", fontsize=10.2, fontweight="bold")
    ax1.set_xticks(x)
    ax1.set_xticklabels(regs, fontweight="bold")
    ax1.set_ylabel("Penalized HD95 (mm)")
    ax1.set_ylim(0, 110)
    ax1.grid(True, axis="y", alpha=0.25)

    # Panel C: RC Empty-Reference FP Voxels Across All 5 Empty-RC Scans
    ax2 = axes[2]
    rc_rows = summary["rc_empty_ref_fp_investigation"]["per_scan"]
    cids = [r["case_id"].replace("BraTS-GLI-", "") for r in rc_rows]
    xc = np.arange(len(cids))
    w2 = 0.19
    series = [
        ("Swin Best (44,495v)", [r["swin_best_rc_fp_voxels"] for r in rc_rows], "#1f77b4"),
        ("Swin Final (5,239v)", [r["swin_last_rc_fp_voxels"] for r in rc_rows], "#6baed6"),
        ("M3E Best (13,254v)", [r["m3e_best_rc_fp_voxels"] for r in rc_rows], "#ff7f0e"),
        ("nnU-Net S26 (2,231v)", [r["nnunet_s26_rc_fp_voxels"] for r in rc_rows], "#17becf"),
    ]
    for i, (lbl, vals, col) in enumerate(series):
        off = (i - 1.5) * w2
        ax2.bar(xc + off, vals, width=w2 * 0.9, color=col, edgecolor="#222", lw=0.5, label=lbl)
    ax2.set_title("C. RC Empty-Reference FP Voxels\n(All 5 Empty-RC Scans: 4 in 02609, 1 in 02103)", fontsize=10.2, fontweight="bold")
    ax2.set_xticks(xc)
    ax2.set_xticklabels(cids, fontsize=8.5, rotation=20, ha="right")
    ax2.set_ylabel("False-Positive RC Voxels")
    ax2.grid(True, axis="y", alpha=0.25)
    ax2.legend(loc="upper left", fontsize=7.5)

    fig.suptitle(
        "Boundary Error (Defined-Only vs Penalized HD95) & RC Empty-Reference False-Positive Investigation",
        fontsize=12.2,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    fig.savefig(str(out_path), bbox_inches="tight")
    plt.close(fig)
    return out_path


def _plot_matched_native_overlay(
    case_spec: Mapping[str, Any],
    paths: Mapping[str, Path],
    out_path: Path,
) -> Path:
    """
    Render a matched 5-panel native-space axial overlay (MRI T1c + FLAIR context,
    Reference, SwinUNETR Best ep 28, SwinUNETR Final ep 38, M3E Best, nnU-Net Seed2026)
    at the exact same native slice for transparent side-by-side comparison.
    """
    cid = str(case_spec["case_id"])
    focus_region = str(case_spec["focus_region"])

    cpaths = resolve_case_paths_v2(paths["raw_data_dir"] / cid, cid, require_label=True)
    t1c = np.asarray(nib.load(str(cpaths["t1c"])).dataobj, dtype=np.float32)
    t2f = np.asarray(nib.load(str(cpaths["t2f"])).dataobj, dtype=np.float32)
    ref = np.asarray(nib.load(str(cpaths["seg"])).dataobj, dtype=np.uint8)

    pred_swin_b = np.asarray(nib.load(str(paths["swin_run_dir"] / "native_preds_best" / f"{cid}_pred.nii.gz")).dataobj, dtype=np.uint8)
    pred_swin_l = np.asarray(nib.load(str(paths["swin_run_dir"] / "native_preds_last" / f"{cid}_pred.nii.gz")).dataobj, dtype=np.uint8)
    pred_m3e_b = np.asarray(
        nib.load(str(paths["m3e_run_dir"] / "post_eval" / "best_checkpoint" / "predictions" / f"{cid}_pred_native.nii.gz")).dataobj,
        dtype=np.uint8,
    )
    pred_nnu_s26 = np.asarray(nib.load(str(paths["nnu_s26_val_dir"] / f"{cid}.nii")).dataobj, dtype=np.uint8)

    # Choose deterministic focus axial slice z based on the target lesion or RC FP mask
    if focus_region == "ET" and (ref == 3).any():
        focus_mask = ref == 3
        bg_vol = t1c
        bg_name = "T1c"
    elif focus_region == "NETC" and (ref == 1).any():
        focus_mask = ref == 1
        bg_vol = t1c
        bg_name = "T1c"
    elif focus_region == "RC_FP" and (pred_swin_b == 4).any():
        focus_mask = pred_swin_b == 4
        bg_vol = t2f
        bg_name = "T2-FLAIR"
    else:
        focus_mask = ref > 0
        bg_vol = t1c
        bg_name = "T1c"

    # Axial slice maximizing target voxel count (ties broken deterministically by argmax)
    z_counts = focus_mask.sum(axis=(0, 1))
    z_idx = int(np.argmax(z_counts))

    # Compute tight brain bounding box on slice z for legible zoom
    brain_2d = (t1c[:, :, z_idx] != 0) | (t2f[:, :, z_idx] != 0)
    ys, xs = np.where(brain_2d)
    if ys.size > 0:
        pad = 8
        y0, y1 = max(0, int(ys.min()) - pad), min(ref.shape[0], int(ys.max()) + pad + 1)
        x0, x1 = max(0, int(xs.min()) - pad), min(ref.shape[1], int(xs.max()) + pad + 1)
    else:
        y0, y1, x0, x1 = 0, ref.shape[0], 0, ref.shape[1]

    bg_win = _window_mri_volume(bg_vol)[y0:y1, x0:x1, z_idx]
    t1c_win = _window_mri_volume(t1c)[y0:y1, x0:x1, z_idx]

    panels = [
        (f"Native {bg_name}\n(z={z_idx})", None, bg_win),
        ("Reference GT\n(Labels 1-4)", ref[y0:y1, x0:x1, z_idx], bg_win),
        ("SwinUNETR Best\n(Ep 28 / 3,304 upd)", pred_swin_b[y0:y1, x0:x1, z_idx], bg_win),
        ("SwinUNETR Final\n(Ep 38 / 4,484 upd)", pred_swin_l[y0:y1, x0:x1, z_idx], bg_win),
        ("M3E Best\n(Ep 17 / 2,006 upd)", pred_m3e_b[y0:y1, x0:x1, z_idx], bg_win),
        ("nnU-Net Seed2026\n(Ep 50 / 12,500 upd)", pred_nnu_s26[y0:y1, x0:x1, z_idx], bg_win),
    ]

    fig, axes = plt.subplots(1, 6, figsize=(18.6, 3.8), dpi=160)
    for ax, (ptitle, seg_2d, img_2d) in zip(axes, panels):
        if seg_2d is None:
            ax.imshow(np.rot90(img_2d), cmap="gray", vmin=0.0, vmax=1.0)
        else:
            rgb = _compose_5class_overlay(np.rot90(img_2d), np.rot90(seg_2d), alpha=0.52)
            ax.imshow(rgb)
            _draw_contours(ax, np.rot90(seg_2d), linewidth=0.9)
            # Annotate voxel counts for the focus class on this full 3D scan
            if focus_region == "ET":
                vox = int((seg_2d == 3).sum())
                ax.text(0.03, 0.04, f"slice ET={vox}v", transform=ax.transAxes, color="white", fontsize=7.5,
                        bbox=dict(facecolor="black", alpha=0.65, pad=1.5, edgecolor="none"))
            elif focus_region == "NETC":
                vox = int((seg_2d == 1).sum())
                ax.text(0.03, 0.04, f"slice NETC={vox}v", transform=ax.transAxes, color="white", fontsize=7.5,
                        bbox=dict(facecolor="black", alpha=0.65, pad=1.5, edgecolor="none"))
            elif focus_region == "RC_FP":
                vox = int((seg_2d == 4).sum())
                ax.text(0.03, 0.04, f"slice RC={vox}v", transform=ax.transAxes, color="white", fontsize=7.5,
                        bbox=dict(facecolor="black", alpha=0.65, pad=1.5, edgecolor="none"))
        ax.set_title(ptitle, fontsize=9.2, fontweight="bold")
        ax.axis("off")

    # Compact color legend strip across bottom (exact canonical BRATS_LABELS hex colors)
    legend_handles = [
        plt.Line2D(
            [0],
            [0],
            marker="s",
            color="w",
            label=BRATS_LABELS[lbl]["short"],
            markerfacecolor=BRATS_LABELS[lbl]["hex"],
            markeredgecolor=BRATS_LABELS[lbl]["edge"],
            markersize=8,
        )
        for lbl in (1, 2, 3, 4)
    ]
    fig.legend(handles=legend_handles, loc="lower center", ncol=4, fontsize=8.5, frameon=True, bbox_to_anchor=(0.5, -0.02))
    fig.suptitle(
        f"{case_spec['title']} — {cid} (Native Axial Slice z={z_idx}; Saved Predictions Only, Outer Test Locked)",
        fontsize=11.5,
        fontweight="bold",
        y=1.03,
    )
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(out_path), bbox_inches="tight")
    plt.close(fig)
    return out_path


def generate_swin_unetr_review_figures_v2(
    summary: Mapping[str, Any],
    repo_root: Path,
    *,
    out_dir: Optional[Path] = None,
) -> Dict[str, str]:
    """Generate all 7 read-only review figures into private outputs/ and return their paths."""
    paths = default_swin_unetr_review_paths_v2(repo_root)
    fig_dir = (Path(out_dir) if out_dir is not None else paths["review_out_dir"]) / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    generated: Dict[str, str] = {}
    generated["01_training_and_val_curves"] = str(
        _plot_training_and_val_curves(summary, fig_dir / "01_swin_training_and_val_curves.png")
    )
    generated["02_region_and_patient_comparison"] = str(
        _plot_region_and_patient_comparison(summary, fig_dir / "02_cross_model_region_and_patient_comparison.png")
    )
    generated["03_hd95_and_diagnostics"] = str(
        _plot_hd95_and_diagnostics(summary, fig_dir / "03_hd95_and_et_netc_rc_fp_diagnostics.png")
    )

    for idx, spec in enumerate(summary["selected_overlay_cases"], start=4):
        fname = f"{idx:02d}_overlay_{spec['role']}_{spec['case_id']}.png"
        generated[f"{idx:02d}_{spec['role']}"] = str(
            _plot_matched_native_overlay(spec, paths, fig_dir / fname)
        )

    return generated


def run_swin_unetr_results_review_v2(
    repo_root: Path,
    *,
    out_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    """
    Execute the complete read-only SwinUNETR Fold 0 results review:
      1. Verify recovered reports & artifacts,
      2. Compute cross-model metrics & RC FP investigation,
      3. Render all 7 figures into private ignored outputs/,
      4. Save machine-readable review summary JSON.
    """
    paths = default_swin_unetr_review_paths_v2(repo_root)
    target_dir = Path(out_dir) if out_dir is not None else paths["review_out_dir"]
    target_dir.mkdir(parents=True, exist_ok=True)

    summary = build_swin_unetr_review_summary_v2(repo_root)
    figures = generate_swin_unetr_review_figures_v2(summary, repo_root, out_dir=target_dir)
    summary["figures"] = figures
    _write_json_atomic(target_dir / "swin_unetr_results_review_summary.json", summary)
    return summary


__all__ = [
    "SWIN_UNETR_REVIEW_V2_VERSION",
    "build_swin_unetr_review_summary_v2",
    "default_swin_unetr_review_paths_v2",
    "generate_swin_unetr_review_figures_v2",
    "investigate_rc_empty_ref_false_positives_v2",
    "run_swin_unetr_results_review_v2",
    "select_deterministic_overlay_cases_v2",
    "verify_swin_unetr_recovered_reports_v2",
]
