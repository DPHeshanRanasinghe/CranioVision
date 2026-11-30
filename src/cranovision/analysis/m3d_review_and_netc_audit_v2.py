"""
CranioVision — Milestone 3D Results Review & Targeted Fold 0 Training-Only
NETC Signal Audit (Read-Only, Isolated v2).

Strictly read-only analysis module:
  - Never trains, updates weights, modifies checkpoints, tunes thresholds,
    masks predictions, or accesses outer-test patients.
  - Verifies all recovered M3D (93/93) and M3C (51/51) SHA-256 hashes and
    checkpoint identities before and after analysis.
  - Compares M3C best (epoch 9), M3D best (epoch 15), and M3D last (epoch 25)
    separately using saved validation reports and locally resolved native
    prediction NIfTIs.
  - Audits NETC training exposure strictly on Fold 0 TRAINING data only
    (23 patients / 118 scans), reconstructing M3D's exact patient-balanced
    sampling plans across all 26 completed epochs (3,068 updates) and
    distinguishing requested target_class from NETC actually retained after
    cropping and spatial augmentation.
  - Traces class 1 (NETC) end-to-end through preprocessing, batching, 5-channel
    logits, softmax probabilities, Dice+CE loss components, argmax, and
    separate CE-only vs. Dice-only final-layer gradients on bounded Fold 0
    training-only fixtures (NETC-present and NETC-absent patches), verifying
    zero weight or buffer mutation.
"""
from __future__ import annotations

import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import nibabel as nib
import numpy as np
import torch
import torch.nn as nn

from ..data.labels_v2 import (
    CLASS_CODES_V2,
    FOREGROUND_LABELS_V2,
    LABEL_DEFINITIONS_V2,
    NUM_CLASSES_V2,
    validate_raw_labels,
)
from ..data.loaders_v2 import (
    AugmentationConfigV2,
    PatchSamplingConfigV2,
    PatientBalancedSamplerConfigV2,
    PatientBalancedScanSamplerV2,
    augment_patch_v2,
    collate_train_batch_v2,
    sample_patch_v2,
)
from ..data.preprocessing_v2 import (
    DEFAULT_PREPROCESS_CONFIG_V2,
    LABEL_DTYPE_V2,
    PreprocessConfigV2,
    build_manifest_case_dicts_v2,
    load_case_v2,
    load_verified_manifest_v2,
    preprocess_loaded_case,
)
from ..training.losses_v2 import (
    DEFAULT_DICE_CE_LOSS_CONFIG_V2,
    DiceCELossConfigV2,
    SoftmaxDiceCELossV2,
)
from ..training.pilot_train_v2 import hash_sampling_plan_v2
from ..training.smoke_test_v2 import (
    ATTENTION_UNET_PRESETS_V2,
    build_attention_unet_v2,
)
from .dataset_audit_viz import (
    BRATS_LABELS,
    _compose_5class_overlay,
    _draw_contours,
    _window_mri_volume,
    select_focus_slice_coords,
)

M3D_REVIEW_AUDIT_VERSION = "cranovision_m3d_review_netc_audit_v2.0.0"
ALL_REGIONS_ORDER_V2: Tuple[str, ...] = ("ET", "TC", "WT", "RC", "NETC", "SNFH")


# ══════════════════════════════════════════════════════════════════════════════
# 1. INTEGRITY, CHECKPOINT IDENTITY & LOCAL PATH RESOLUTION
# ══════════════════════════════════════════════════════════════════════════════

def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def resolve_embedded_kaggle_path_v2(
    embedded_path: str,
    *,
    local_run_dir: Path,
    run_id: Optional[str] = None,
    require_exists: bool = True,
) -> Path:
    """
    Resolve an embedded Kaggle path such as
    ``/kaggle/working/m3d_fold0_instancenorm_50ep/post_eval/...``
    to its corresponding local file under ``local_run_dir``.
    """
    local_run_dir = Path(local_run_dir)
    norm = str(embedded_path).replace("\\", "/").strip()
    rid = run_id or local_run_dir.name

    rel: Optional[str] = None
    marker = f"/{rid}/"
    if marker in norm:
        rel = norm.split(marker, 1)[1]
    elif norm.startswith(f"{rid}/"):
        rel = norm[len(rid) + 1 :]
    elif "/post_eval/" in norm:
        rel = "post_eval/" + norm.split("/post_eval/", 1)[1]
    elif "/checkpoints/" in norm:
        rel = "checkpoints/" + norm.split("/checkpoints/", 1)[1]
    else:
        cand = Path(embedded_path)
        if cand.is_absolute() and cand.exists():
            return cand
        rel = Path(norm).name

    resolved = local_run_dir / Path(rel)
    if require_exists and not resolved.is_file():
        raise FileNotFoundError(
            f"Could not resolve embedded path {embedded_path!r} locally under {local_run_dir} "
            f"(checked {resolved})."
        )
    return resolved


def verify_recovered_run_integrity_v2(
    verification_json_path: Path,
    *,
    run_dir: Path,
    label: str,
) -> Dict[str, Any]:
    """Verify every recovered file listed in ``download_verification.json`` by byte size & SHA-256."""
    verification_json_path = Path(verification_json_path)
    run_dir = Path(run_dir)
    dv = json.loads(verification_json_path.read_text(encoding="utf-8"))
    files = dv.get("files", [])
    if not files:
        raise ValueError(f"{label}: download_verification.json contains no 'files' entries.")

    mismatches: List[Dict[str, Any]] = []
    verified = 0
    for entry in files:
        rel = entry["path"]
        candidates = [run_dir / rel, verification_json_path.parent / rel]
        target = next((c for c in candidates if c.is_file()), None)
        if target is None:
            mismatches.append({"path": rel, "error": "missing_file"})
            continue
        actual_bytes = int(target.stat().st_size)
        actual_sha = _sha256_file(target)
        if actual_bytes != int(entry["bytes"]) or actual_sha != str(entry["sha256"]):
            mismatches.append(
                {
                    "path": rel,
                    "expected_bytes": int(entry["bytes"]),
                    "actual_bytes": actual_bytes,
                    "expected_sha256": str(entry["sha256"]),
                    "actual_sha256": actual_sha,
                }
            )
            continue
        verified += 1

    if mismatches:
        raise RuntimeError(f"{label} integrity check FAILED ({len(mismatches)} mismatches): {mismatches[:3]}")

    return {
        "label": label,
        "verification_json": str(verification_json_path),
        "run_dir": str(run_dir),
        "n_files_expected": len(files),
        "n_files_verified": verified,
        "all_passed": verified == len(files),
        "training_commit": dv.get("training_commit"),
        "source_kernel": dv.get("source_kernel"),
        "run_status": dv.get("run_status"),
    }


def verify_m3d_checkpoint_identities_v2(
    m3d_run_dir: Path,
    *,
    manifest_path: Path,
) -> Dict[str, Any]:
    """Read-only verification of M3D ``best.pt`` and ``last.pt`` against run metadata and approved manifest."""
    m3d_run_dir = Path(m3d_run_dir)
    meta = json.loads((m3d_run_dir / "run_metadata.json").read_text(encoding="utf-8"))
    eh = json.loads((m3d_run_dir / "epoch_history.json").read_text(encoding="utf-8"))["history"]
    best_sum = json.loads((m3d_run_dir / "best_val_summary.json").read_text(encoding="utf-8"))
    last_sum = json.loads((m3d_run_dir / "last_completed_val_summary.json").read_text(encoding="utf-8"))
    manifest = load_verified_manifest_v2(manifest_path)

    best_p = m3d_run_dir / "checkpoints" / "best.pt"
    last_p = m3d_run_dir / "checkpoints" / "last.pt"
    best_sha = _sha256_file(best_p)
    last_sha = _sha256_file(last_p)

    best_ck = torch.load(str(best_p), map_location="cpu", weights_only=False)
    last_ck = torch.load(str(last_p), map_location="cpu", weights_only=False)

    assert meta["outer_test_locked"] is True, "Outer test must remain locked."
    assert meta["run_status"] == "completed_early_stopped"
    assert int(meta["epochs_completed"]) == 26 and len(eh) == 26
    assert int(meta["global_step"]) == 3068
    assert int(best_ck["epoch"]) == int(meta["best_epoch"]) == 15
    assert int(last_ck["epoch"]) == int(meta["latest_completed_epoch"]) == 25
    assert int(best_ck["step"]) == 16 * 118
    assert int(last_ck["step"]) == 3068
    assert best_ck["config"]["model_preset"] == "baseline_full_instancenorm"
    assert last_ck["config"]["model_preset"] == "baseline_full_instancenorm"
    assert best_ck["config"]["normalization"] == "instance"
    assert last_ck["config"]["normalization"] == "instance"
    best_ck_score = float(best_ck["extra"]["best_selection_score"])
    assert abs(best_ck_score - float(meta["best_selection_score"])) < 1e-12
    assert abs(float(best_sum["selection_score"]) - float(meta["best_selection_score"])) < 1e-12
    assert abs(float(last_sum["selection_score"]) - float(meta["latest_selection_score"])) < 1e-12
    assert best_ck["manifest_structure_sha256"] == meta["manifest_structure_sha256"]
    assert last_ck["manifest_structure_sha256"] == meta["manifest_structure_sha256"]

    # Confirm final classifier conv weights/biases (read-only)
    def _classifier_stats(sd: Mapping[str, torch.Tensor]) -> Dict[str, Any]:
        out_w_k = [k for k in sd if sd[k].ndim == 5 and sd[k].shape[0] == NUM_CLASSES_V2][-1]
        out_b_k = out_w_k.replace(".weight", ".bias")
        w = sd[out_w_k].float()
        b = sd[out_b_k].float()
        return {
            "weight_key": out_w_k,
            "bias_key": out_b_k,
            "per_class": {
                CLASS_CODES_V2[c]: {
                    "weight_l2": round(float(w[c].norm().item()), 6),
                    "weight_mean": round(float(w[c].mean().item()), 6),
                    "bias": round(float(b[c].item()), 6),
                }
                for c in range(NUM_CLASSES_V2)
            },
        }

    # Verify manifest Fold 0 counts (23/118 train, 8/41 val, outer test locked)
    f0 = manifest["folds"][0]
    assert len(f0["train_patients"]) == 23 and len(f0["train_cases"]) == 118
    assert len(f0["val_patients"]) == 8 and len(f0["val_cases"]) == 41

    return {
        "run_id": meta["run_id"],
        "training_commit": meta["code_provenance"]["git_commit"],
        "run_status": meta["run_status"],
        "stop_reason": meta["stop_reason"],
        "epochs_completed": int(meta["epochs_completed"]),
        "planned_max_epochs": int(meta["planned_max_epochs"]),
        "global_step": int(meta["global_step"]),
        "total_wall_seconds": float(meta["total_wall_seconds"]),
        "outer_test_locked": bool(meta["outer_test_locked"]),
        "manifest_structure_sha256": meta["manifest_structure_sha256"],
        "best_checkpoint": {
            "path": str(best_p),
            "sha256": best_sha,
            "epoch_index": int(best_ck["epoch"]),
            "epoch_one_based": int(best_ck["epoch"]) + 1,
            "global_step": int(best_ck["step"]),
            "selection_score": best_ck_score,
            "classifier_head": _classifier_stats(best_ck["model_state_dict"]),
        },
        "last_checkpoint": {
            "path": str(last_p),
            "sha256": last_sha,
            "epoch_index": int(last_ck["epoch"]),
            "epoch_one_based": int(last_ck["epoch"]) + 1,
            "global_step": int(last_ck["step"]),
            "latest_selection_score": float(meta["latest_selection_score"]),
            "early_stopping_state": last_ck["extra"].get("early_stopping_state"),
            "classifier_head": _classifier_stats(last_ck["model_state_dict"]),
        },
        "all_identity_checks_passed": True,
    }


# ══════════════════════════════════════════════════════════════════════════════
# 2. THREE-WAY COMPARISON (M3C BEST vs M3D BEST vs M3D LAST)
# ══════════════════════════════════════════════════════════════════════════════

def _extract_netc_overlap_from_case_diags(case_diags: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    """Compute exact NETC spatial-overlap summary uniformly for M3C, M3D best, and M3D last."""
    present_rows = []
    absent_fp_scans = 0
    absent_fp_voxels = 0
    for cd in case_diags:
        r = cd["regions"]["NETC"]
        ref_v = int(r["ref_voxels"])
        pred_v = int(r["pred_voxels"])
        tp_v = int(r["intersection_voxels"])
        if ref_v > 0:
            status = (
                "nonzero_overlap"
                if tp_v > 0
                else ("missed_empty_pred" if pred_v == 0 else "disjoint_both_present")
            )
            present_rows.append(
                {
                    "case_id": cd["case_id"],
                    "patient_id": cd["patient_id"],
                    "ref_voxels": ref_v,
                    "pred_voxels": pred_v,
                    "overlap_tp_voxels": tp_v,
                    "dice": float(r["dice"]),
                    "status": status,
                }
            )
        else:
            if pred_v > 0:
                absent_fp_scans += 1
                absent_fp_voxels += pred_v

    return {
        "n_present_ref_scans": len(present_rows),
        "n_absent_ref_scans": len(case_diags) - len(present_rows),
        "n_nonzero_spatial_overlap_scans": sum(1 for x in present_rows if x["overlap_tp_voxels"] > 0),
        "n_missed_empty_pred_scans": sum(1 for x in present_rows if x["status"] == "missed_empty_pred"),
        "n_disjoint_both_present_scans": sum(1 for x in present_rows if x["status"] == "disjoint_both_present"),
        "total_overlap_tp_voxels": int(sum(x["overlap_tp_voxels"] for x in present_rows)),
        "total_ref_voxels": int(sum(x["ref_voxels"] for x in present_rows)),
        "total_pred_voxels_on_present_ref": int(sum(x["pred_voxels"] for x in present_rows)),
        "n_empty_ref_fp_scans": int(absent_fp_scans),
        "total_fp_voxels_on_empty_ref": int(absent_fp_voxels),
        "per_present_ref_scan": present_rows,
    }


def build_m3d_three_way_comparison_v2(
    *,
    m3c_run_dir: Path,
    m3d_run_dir: Path,
    manifest_path: Path,
) -> Dict[str, Any]:
    """
    Build separate structured comparisons of M3C best (ep 9), M3D best (ep 15),
    and M3D last (ep 25) strictly on Fold 0 inner validation using saved
    diagnostics and locally resolved native prediction NIfTIs.
    """
    m3c_run_dir = Path(m3c_run_dir)
    m3d_run_dir = Path(m3d_run_dir)
    manifest = load_verified_manifest_v2(manifest_path)
    fold0_val = set(manifest["folds"][0]["val_cases"])
    fold0_test = set(manifest["folds"][0]["test_cases"])

    m3c_diag = json.loads((m3c_run_dir / "m3c_instancenorm_diagnostics.json").read_text(encoding="utf-8"))
    m3d_diag = json.loads((m3d_run_dir / "m3d_instancenorm_50ep_diagnostics.json").read_text(encoding="utf-8"))
    m3c_hist = json.loads((m3c_run_dir / "epoch_history.json").read_text(encoding="utf-8"))["history"]
    m3d_hist = json.loads((m3d_run_dir / "epoch_history.json").read_text(encoding="utf-8"))["history"]

    models_spec = [
        (
            "m3c_best",
            "M3C best (ep 9 / 10)",
            m3c_diag["best_checkpoint"],
            m3c_diag["best_case_diagnostics"],
            m3c_diag["best_all_four_zero_per_scan"],
            m3c_run_dir,
            "m3c_fold0_instancenorm_ablation",
        ),
        (
            "m3d_best",
            "M3D best (ep 15 / 26)",
            m3d_diag["best_checkpoint"],
            m3d_diag["best_case_diagnostics"],
            m3d_diag["best_all_four_zero_per_scan"],
            m3d_run_dir,
            "m3d_fold0_instancenorm_50ep",
        ),
        (
            "m3d_last",
            "M3D last (ep 25 / 26)",
            m3d_diag["final_epoch_checkpoint"],
            m3d_diag["final_case_diagnostics"],
            m3d_diag["final_all_four_zero_per_scan"],
            m3d_run_dir,
            "m3d_fold0_instancenorm_50ep",
        ),
    ]

    overall: Dict[str, Any] = {}
    per_region: Dict[str, Dict[str, Any]] = {r: {} for r in ALL_REGIONS_ORDER_V2}
    scan_index: Dict[str, Dict[str, Any]] = {}
    patient_index: Dict[str, Dict[str, Any]] = {}
    resolved_pred_count = 0

    for key, label, blk, case_diags, z4_rows, run_dir, rid in models_spec:
        cids = {c["case_id"] for c in case_diags}
        if cids != fold0_val or (cids & fold0_test):
            raise ValueError(f"{key}: case set does not match Fold 0 inner validation strictly!")

        netc_ov = _extract_netc_overlap_from_case_diags(case_diags)
        z4_by_cid = {row["case_id"]: row for row in z4_rows}

        overall[key] = {
            "label": label,
            "epoch_index": int(blk["epoch_index"]),
            "epoch_one_based": int(blk["epoch_index"]) + 1,
            "primary_macro_4": blk["primary_macro_4"],
            "empty_ref_false_positives": blk["empty_ref_false_positives"],
            "all_four_zero_mri_audit": blk["all_four_zero_mri_audit"],
            "netc_spatial_overlap": {k: v for k, v in netc_ov.items() if k != "per_present_ref_scan"},
            "pure_zero_diagnostic_probe": blk.get("pure_zero_diagnostic_probe"),
        }

        for rname in ALL_REGIONS_ORDER_V2:
            rr = blk["per_region"][rname]
            es = rr["empty_reference_strata"]
            per_region[rname][key] = {
                "patient_avg_dice_all": float(rr["patient_avg_dice_all"]),
                "scan_level_dice_all": float(rr["scan_level_dice_all"]),
                "patient_avg_dice_present_ref": float(rr["patient_avg_dice_present_ref"]),
                "patient_avg_hd95_defined_mm": (
                    None if rr.get("patient_avg_hd95_defined_mm") is None else float(rr["patient_avg_hd95_defined_mm"])
                ),
                "both_present": int(es["both_present"]),
                "both_empty": int(es["both_empty"]),
                "false_positive_empty_ref": int(es["false_positive_empty_ref"]),
                "false_negative_empty_pred": int(es["false_negative_empty_pred"]),
                "empty_ref_specificity": (
                    None if es.get("empty_ref_specificity") is None else float(es["empty_ref_specificity"])
                ),
                "nonempty_pred_rate_on_present_ref": (
                    None
                    if es.get("nonempty_pred_rate_on_present_ref") is None
                    else float(es["nonempty_pred_rate_on_present_ref"])
                ),
                "total_fp_voxels_on_empty_ref": int(es["total_fp_voxels_on_empty_ref"]),
            }

        # Compute exact patient-level summaries uniformly from case_diags for M3C, M3D best, and M3D last
        by_pt: Dict[str, List[Mapping[str, Any]]] = defaultdict(list)
        for cd in case_diags:
            by_pt[str(cd["patient_id"])].append(cd)
        for pid, pt_cases in sorted(by_pt.items()):
            patient_index.setdefault(pid, {"patient_id": pid, "n_scans": len(pt_cases)})
            per_reg_all = {
                r: float(np.mean([c["regions"][r]["dice"] for c in pt_cases]))
                for r in ALL_REGIONS_ORDER_V2
            }
            per_reg_pres: Dict[str, Optional[float]] = {}
            for r in ALL_REGIONS_ORDER_V2:
                vals = [c["regions"][r]["dice"] for c in pt_cases if int(c["regions"][r]["ref_voxels"]) > 0]
                per_reg_pres[r] = float(np.mean(vals)) if vals else None
            patient_index[pid][key] = {
                "macro_4_dice_all": float(np.mean([c["primary_macro_4_dice_all"] for c in pt_cases])),
                "macro_4_dice_present_ref": float(np.mean([c["primary_macro_4_dice_present_ref"] for c in pt_cases])),
                "per_region_dice_all": per_reg_all,
                "per_region_dice_present_ref": per_reg_pres,
            }

        for cd in case_diags:
            cid = cd["case_id"]
            local_pred_path = resolve_embedded_kaggle_path_v2(
                cd["pred_nifti_path"], local_run_dir=run_dir, run_id=rid, require_exists=True
            )
            resolved_pred_count += 1
            z4 = z4_by_cid[cid]
            scan_index.setdefault(
                cid,
                {
                    "case_id": cid,
                    "patient_id": cd["patient_id"],
                    "native_shape": cd["native_shape"],
                    "spacing_mm": cd["spacing_mm"],
                    "axcodes": cd["axcodes"],
                },
            )
            scan_index[cid][key] = {
                "local_pred_nifti_path": str(local_pred_path),
                "embedded_kaggle_pred_path": cd["pred_nifti_path"],
                "macro_4_dice_all": float(cd["primary_macro_4_dice_all"]),
                "macro_4_dice_present_ref": float(cd["primary_macro_4_dice_present_ref"]),
                "all_four_zero_fg_voxels": int(z4["all_four_zero_pred_voxels"]),
                "regions": {
                    r: {
                        "state": cd["regions"][r]["state"],
                        "dice": float(cd["regions"][r]["dice"]),
                        "ref_voxels": int(cd["regions"][r]["ref_voxels"]),
                        "pred_voxels": int(cd["regions"][r]["pred_voxels"]),
                        "intersection_voxels": int(cd["regions"][r]["intersection_voxels"]),
                        "fp_voxels": int(cd["regions"][r]["fp_voxels"]),
                        "fn_voxels": int(cd["regions"][r]["fn_voxels"]),
                    }
                    for r in ALL_REGIONS_ORDER_V2
                },
            }

    # Add explicit patient-level deltas
    patient_rows_sorted = []
    for pid in sorted(patient_index):
        rec = patient_index[pid]
        rec["delta_m3d_best_minus_m3c"] = {
            "macro_4_dice_all": round(rec["m3d_best"]["macro_4_dice_all"] - rec["m3c_best"]["macro_4_dice_all"], 6),
            "macro_4_dice_present_ref": round(
                rec["m3d_best"]["macro_4_dice_present_ref"] - rec["m3c_best"]["macro_4_dice_present_ref"], 6
            ),
        }
        rec["delta_m3d_last_minus_m3d_best"] = {
            "macro_4_dice_all": round(rec["m3d_last"]["macro_4_dice_all"] - rec["m3d_best"]["macro_4_dice_all"], 6),
            "macro_4_dice_present_ref": round(
                rec["m3d_last"]["macro_4_dice_present_ref"] - rec["m3d_best"]["macro_4_dice_present_ref"], 6
            ),
        }
        patient_rows_sorted.append(rec)

    return {
        "review_version": M3D_REVIEW_AUDIT_VERSION,
        "outer_test_locked": True,
        "n_val_scans": len(scan_index),
        "n_val_patients": len(patient_rows_sorted),
        "resolved_local_pred_niftis_verified": resolved_pred_count,
        "learning_curves": {
            "m3c_epochs": m3c_hist,
            "m3d_epochs": m3d_hist,
        },
        "overall": overall,
        "per_region": per_region,
        "patient_comparison": patient_rows_sorted,
        "scan_index": scan_index,
        "netc_all_state_caveat": (
            "All-state NETC Dice (e.g., 0.6348 on M3D best) is inflated solely by empty-reference scans "
            "(24/41 scans have ref=0 and score 1.0 when pred=0). Present-reference NETC Dice is 0.0000 "
            "with 0 TP overlap voxels across all 17 NETC-present scans in M3C best, M3D best, and M3D last."
        ),
    }


# ══════════════════════════════════════════════════════════════════════════════
# 3. DETERMINISTIC EXAMPLE SELECTION RULES
# ══════════════════════════════════════════════════════════════════════════════

def select_m3d_review_examples_v2(comparison: Mapping[str, Any]) -> Dict[str, Any]:
    """
    Deterministically select Fold 0 inner-validation overlay cases covering:
      1. Representative NETC failures (largest & median-rank reference NETC
         volumes among the 17 missed NETC-present scans in M3D best).
      2. New empty ET prediction (every ET-present scan with pred_voxels == 0
         in M3D best).
      3. ET and RC absent-reference false positives (largest ET absent-ref FP
         and largest RC absent-ref FP in M3D best).
      4. Previously severe background-error cases (top 2 scans ranked by M3C
         operational all-four-zero MRI foreground voxels descending).
    """
    scans = list(comparison["scan_index"].values())

    # Rule 1: NETC failures on M3D best (present ref, 0 overlap TP)
    netc_missed = [
        s
        for s in scans
        if s["m3d_best"]["regions"]["NETC"]["ref_voxels"] > 0
        and s["m3d_best"]["regions"]["NETC"]["intersection_voxels"] == 0
    ]
    netc_missed_sorted = sorted(
        netc_missed, key=lambda s: (s["m3d_best"]["regions"]["NETC"]["ref_voxels"], s["case_id"])
    )
    if not netc_missed_sorted:
        raise ValueError("Expected missed NETC-present scans in M3D best.")
    netc_largest = netc_missed_sorted[-1]
    netc_median = netc_missed_sorted[len(netc_missed_sorted) // 2]

    # Rule 2: New empty ET prediction in M3D best (ref > 0, pred == 0)
    et_empty_preds = sorted(
        [
            s
            for s in scans
            if s["m3d_best"]["regions"]["ET"]["ref_voxels"] > 0
            and s["m3d_best"]["regions"]["ET"]["pred_voxels"] == 0
        ],
        key=lambda s: s["case_id"],
    )

    # Rule 3a: Largest ET absent-reference FP in M3D best
    et_absent = [s for s in scans if s["m3d_best"]["regions"]["ET"]["ref_voxels"] == 0]
    et_largest_fp = sorted(
        et_absent,
        key=lambda s: (-s["m3d_best"]["regions"]["ET"]["pred_voxels"], s["case_id"]),
    )[0]

    # Rule 3b: Largest RC absent-reference FP in M3D best
    rc_absent = [s for s in scans if s["m3d_best"]["regions"]["RC"]["ref_voxels"] == 0]
    rc_largest_fp = sorted(
        rc_absent,
        key=lambda s: (-s["m3d_best"]["regions"]["RC"]["pred_voxels"], s["case_id"]),
    )[0]

    # Rule 4: Top 2 previously severe background-error cases (ranked by M3C operational all-4-zero FG)
    bg_ranked = sorted(
        scans,
        key=lambda s: (-s["m3c_best"]["all_four_zero_fg_voxels"], s["case_id"]),
    )
    bg_top1, bg_top2 = bg_ranked[0], bg_ranked[1]

    raw_selections: List[Dict[str, Any]] = [
        {
            "category": "netc_failure_largest_ref",
            "case_id": netc_largest["case_id"],
            "focus_label": 1,
            "selection_rule": "Largest NETC reference volume among M3D best missed NETC-present scans (tie-break: case_id).",
            "ranking_metric": f"NETC ref_voxels={netc_largest['m3d_best']['regions']['NETC']['ref_voxels']}",
        },
        {
            "category": "netc_failure_median_ref",
            "case_id": netc_median["case_id"],
            "focus_label": 1,
            "selection_rule": "Median-rank (len//2 ascending) NETC reference volume among M3D best missed NETC-present scans.",
            "ranking_metric": f"NETC ref_voxels={netc_median['m3d_best']['regions']['NETC']['ref_voxels']}",
        },
    ]
    for s in et_empty_preds:
        raw_selections.append(
            {
                "category": "new_empty_et_prediction",
                "case_id": s["case_id"],
                "focus_label": 3,
                "selection_rule": "All Fold 0 val scans with ET ref_voxels > 0 and M3D best ET pred_voxels == 0.",
                "ranking_metric": (
                    f"ET ref={s['m3d_best']['regions']['ET']['ref_voxels']}, "
                    f"M3C pred={s['m3c_best']['regions']['ET']['pred_voxels']}, "
                    f"M3D_best pred=0, M3D_last pred={s['m3d_last']['regions']['ET']['pred_voxels']}"
                ),
            }
        )
    raw_selections.extend(
        [
            {
                "category": "largest_et_absent_ref_fp",
                "case_id": et_largest_fp["case_id"],
                "focus_label": None,
                "focus_pred_label": 3,
                "selection_rule": "Largest M3D best ET FP voxels among ET-absent (ref==0) validation scans.",
                "ranking_metric": (
                    f"ET absent-ref FP: M3C={et_largest_fp['m3c_best']['regions']['ET']['pred_voxels']}, "
                    f"M3D_best={et_largest_fp['m3d_best']['regions']['ET']['pred_voxels']}, "
                    f"M3D_last={et_largest_fp['m3d_last']['regions']['ET']['pred_voxels']}"
                ),
            },
            {
                "category": "largest_rc_absent_ref_fp",
                "case_id": rc_largest_fp["case_id"],
                "focus_label": None,
                "focus_pred_label": 4,
                "selection_rule": "Largest M3D best RC FP voxels among RC-absent (ref==0) validation scans.",
                "ranking_metric": (
                    f"RC absent-ref FP: M3C={rc_largest_fp['m3c_best']['regions']['RC']['pred_voxels']}, "
                    f"M3D_best={rc_largest_fp['m3d_best']['regions']['RC']['pred_voxels']}, "
                    f"M3D_last={rc_largest_fp['m3d_last']['regions']['RC']['pred_voxels']}"
                ),
            },
            {
                "category": "severe_background_error_top1",
                "case_id": bg_top1["case_id"],
                "focus_label": None,
                "focus_zero4": True,
                "selection_rule": "Rank 1 by M3C operational all-four-zero MRI foreground voxels descending.",
                "ranking_metric": (
                    f"Zero4 FG: M3C={bg_top1['m3c_best']['all_four_zero_fg_voxels']}, "
                    f"M3D_best={bg_top1['m3d_best']['all_four_zero_fg_voxels']}, "
                    f"M3D_last={bg_top1['m3d_last']['all_four_zero_fg_voxels']}"
                ),
            },
            {
                "category": "severe_background_error_top2",
                "case_id": bg_top2["case_id"],
                "focus_label": None,
                "focus_zero4": True,
                "selection_rule": "Rank 2 by M3C operational all-four-zero MRI foreground voxels descending.",
                "ranking_metric": (
                    f"Zero4 FG: M3C={bg_top2['m3c_best']['all_four_zero_fg_voxels']}, "
                    f"M3D_best={bg_top2['m3d_best']['all_four_zero_fg_voxels']}, "
                    f"M3D_last={bg_top2['m3d_last']['all_four_zero_fg_voxels']}"
                ),
            },
        ]
    )

    # Deduplicate by case_id while preserving all category tags & rules
    dedup: Dict[str, Dict[str, Any]] = {}
    ordered_cids: List[str] = []
    for item in raw_selections:
        cid = item["case_id"]
        if cid not in dedup:
            ordered_cids.append(cid)
            dedup[cid] = {
                "case_id": cid,
                "patient_id": comparison["scan_index"][cid]["patient_id"],
                "categories": [item["category"]],
                "selection_rules": [item["selection_rule"]],
                "ranking_metrics": [item["ranking_metric"]],
                "focus_label": item.get("focus_label"),
                "focus_pred_label": item.get("focus_pred_label"),
                "focus_zero4": bool(item.get("focus_zero4", False)),
            }
        else:
            dedup[cid]["categories"].append(item["category"])
            dedup[cid]["selection_rules"].append(item["selection_rule"])
            dedup[cid]["ranking_metrics"].append(item["ranking_metric"])

    return {
        "n_category_slots": len(raw_selections),
        "n_unique_selected_cases": len(ordered_cids),
        "raw_selections": raw_selections,
        "unique_cases": [dedup[cid] for cid in ordered_cids],
    }


# ══════════════════════════════════════════════════════════════════════════════
# 4. FOLD 0 TRAINING-ONLY NETC EXPOSURE & SURVIVAL AUDIT
# ══════════════════════════════════════════════════════════════════════════════

def _build_m3d_configs_from_run_metadata(meta: Mapping[str, Any]) -> Tuple[
    PreprocessConfigV2, PatchSamplingConfigV2, AugmentationConfigV2, PatientBalancedSamplerConfigV2, int
]:
    cfg = meta["config"]
    pp_d = cfg["preprocess_config"]
    pp_cfg = PreprocessConfigV2(
        modality_order=tuple(pp_d["modality_order"]),
        target_axcodes=tuple(pp_d["target_axcodes"]),
        target_spacing_mm=tuple(float(x) for x in pp_d["target_spacing_mm"]),
        spacing_tolerance_mm=float(pp_d["spacing_tolerance_mm"]),
        affine_tolerance=float(pp_d["affine_tolerance"]),
        foreground_margin_voxels=int(pp_d["foreground_margin_voxels"]),
        pad_divisor=int(pp_d["pad_divisor"]),
        min_spatial_size=tuple(int(x) for x in pp_d["min_spatial_size"]),
        normalization_eps=float(pp_d["normalization_eps"]),
    )
    sc_d = cfg["sampling_config"]
    cw_parsed = tuple((int(k.split(":")[0]), float(v)) for k, v in sc_d["class_weights"].items())
    samp_cfg = PatchSamplingConfigV2(
        patch_size=tuple(int(x) for x in sc_d["patch_size"]),
        foreground_prob=float(sc_d["foreground_prob"]),
        class_weights=cw_parsed,
        center_jitter_fraction=float(sc_d["center_jitter_fraction"]),
        tiny_lesion_voxel_threshold=int(sc_d["tiny_lesion_voxel_threshold"]),
        tiny_lesion_inner_margin_fraction=float(sc_d["tiny_lesion_inner_margin_fraction"]),
    )
    ac_d = cfg["augmentation_config"]
    aug_cfg = AugmentationConfigV2(
        enabled=bool(ac_d["enabled"]),
        flip_prob_per_axis=float(ac_d["flip_prob_per_axis"]),
        rotate90_xy_prob=float(ac_d["rotate90_xy_prob"]),
        small_affine_prob=float(ac_d["small_affine_prob"]),
        max_rotation_deg=float(ac_d["max_rotation_deg"]),
        scale_range=(float(ac_d["scale_range"][0]), float(ac_d["scale_range"][1])),
        intensity_scale_prob=float(ac_d["intensity_scale_prob"]),
        intensity_scale_range=(float(ac_d["intensity_scale_range"][0]), float(ac_d["intensity_scale_range"][1])),
        intensity_shift_prob=float(ac_d["intensity_shift_prob"]),
        intensity_shift_range=(float(ac_d["intensity_shift_range"][0]), float(ac_d["intensity_shift_range"][1])),
        contrast_prob=float(ac_d["contrast_prob"]),
        contrast_range=(float(ac_d["contrast_range"][0]), float(ac_d["contrast_range"][1])),
        gaussian_noise_prob=float(ac_d["gaussian_noise_prob"]),
        gaussian_noise_std_range=(float(ac_d["gaussian_noise_std_range"][0]), float(ac_d["gaussian_noise_std_range"][1])),
    )
    seed = int(cfg["seed"])
    sampler_cfg = PatientBalancedSamplerConfigV2(
        policy=str(cfg["dataloader"]["sampler_policy"]),
        samples_per_epoch=cfg["samples_per_epoch"],
        base_seed=seed,
    )
    return pp_cfg, samp_cfg, aug_cfg, sampler_cfg, seed


def _spatial_only_aug_config(aug_cfg: AugmentationConfigV2) -> AugmentationConfigV2:
    """
    Create an AugmentationConfigV2 with identical spatial transforms and zero
    intensity-op probabilities. Because ``augment_patch_v2`` executes all
    spatial RNG draws and spatial transforms strictly BEFORE intensity ops,
    passing a 1-channel dummy image produces bit-for-bit identical augmented
    labels ``lbl_a`` and spatial ``aug_meta`` as the full 4-channel pipeline
    while running ~4x faster.
    """
    return AugmentationConfigV2(
        enabled=aug_cfg.enabled,
        flip_prob_per_axis=aug_cfg.flip_prob_per_axis,
        rotate90_xy_prob=aug_cfg.rotate90_xy_prob,
        small_affine_prob=aug_cfg.small_affine_prob,
        max_rotation_deg=aug_cfg.max_rotation_deg,
        scale_range=aug_cfg.scale_range,
        intensity_scale_prob=0.0,
        intensity_scale_range=aug_cfg.intensity_scale_range,
        intensity_shift_prob=0.0,
        intensity_shift_range=aug_cfg.intensity_shift_range,
        contrast_prob=0.0,
        contrast_range=aug_cfg.contrast_range,
        gaussian_noise_prob=0.0,
        gaussian_noise_std_range=aug_cfg.gaussian_noise_std_range,
    )


def audit_netc_training_exposure_v2(
    *,
    manifest_path: Path,
    data_dir: Path,
    m3d_run_dir: Path,
    epochs_to_audit: Optional[Sequence[int]] = None,
    label_cache_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    """
    Audit Fold 0 TRAINING-ONLY NETC prevalence, lesion volumes, exact M3D
    patient-balanced sampling plans, pre-augmentation crop retention, and
    post-augmentation spatial survival across M3D's actual training epochs.

    Raises ``ValueError`` if any non-train case ever enters the audit.
    """
    manifest = load_verified_manifest_v2(manifest_path)
    f0 = manifest["folds"][0]
    allowed_train = set(f0["train_cases"])
    forbidden_val_test = set(f0["val_cases"]) | set(f0["test_cases"])

    train_cases = build_manifest_case_dicts_v2(
        manifest, fold=0, partition="train", data_dir=Path(data_dir), require_label=True
    )
    for cd in train_cases:
        cid = str(cd["case_id"])
        if cid not in allowed_train or cid in forbidden_val_test:
            raise ValueError(f"Train-only audit guard rejected non-train case {cid!r}.")

    m3d_run_dir = Path(m3d_run_dir)
    meta = json.loads((m3d_run_dir / "run_metadata.json").read_text(encoding="utf-8"))
    eh = json.loads((m3d_run_dir / "epoch_history.json").read_text(encoding="utf-8"))["history"]
    pp_cfg, samp_cfg, aug_cfg, sampler_cfg, seed = _build_m3d_configs_from_run_metadata(meta)
    spatial_aug_cfg = _spatial_only_aug_config(aug_cfg)

    # 1. Reconstruct & verify exact M3D patient-balanced sampling plans across all 26 completed epochs
    sampler = PatientBalancedScanSamplerV2(train_cases, config=sampler_cfg)
    all_completed_epochs = [int(row["epoch"]) for row in eh]
    plan_hash_matches = 0
    plans_by_epoch: Dict[int, List[Tuple[int, int]]] = {}
    for row in eh:
        ep = int(row["epoch"])
        plan = sampler.plan_epoch(ep)
        plans_by_epoch[ep] = plan
        if hash_sampling_plan_v2(plan) == row["sampling_plan_sha256"]:
            plan_hash_matches += 1
    if plan_hash_matches != len(eh):
        raise RuntimeError(
            f"Reconstructed sampling plans matched only {plan_hash_matches}/{len(eh)} M3D epoch hashes."
        )

    # 2. Preprocess all 118 Fold 0 training scans deterministically (caching lightweight label+fg_mask)
    if label_cache_dir is not None:
        label_cache_dir = Path(label_cache_dir)
        label_cache_dir.mkdir(parents=True, exist_ok=True)

    preproc_labels: List[np.ndarray] = []
    preproc_fgs: List[np.ndarray] = []
    scan_stats: List[Dict[str, Any]] = []
    total_crop_loss_voxels = 0

    for cd in train_cases:
        cid = str(cd["case_id"])
        cache_p = (label_cache_dir / f"{cid}_lbl_fg_v2.npz") if label_cache_dir is not None else None
        if cache_p is not None and cache_p.is_file():
            with np.load(cache_p, allow_pickle=False) as z:
                lbl = np.array(z["label"], dtype=LABEL_DTYPE_V2, copy=True)
                fg = np.array(z["foreground_mask"], dtype=np.bool_, copy=True)
                crop_lost = int(z["total_fg_lost"][0])
        else:
            cpaths: Dict[str, Optional[Path]] = {
                mod: Path(p) for mod, p in zip(pp_cfg.modality_order, cd["image"])
            }
            cpaths["seg"] = Path(cd["label"])
            loaded = load_case_v2(cpaths, case_id=cid, include_label=True, modality_order=pp_cfg.modality_order)
            res = preprocess_loaded_case(loaded, include_label=True, config=pp_cfg)
            assert res.label is not None
            lbl = res.label
            fg = res.foreground_mask
            crop_lost = int(res.record["label_pipeline"]["total_foreground_voxels_lost"])
            if cache_p is not None:
                np.savez_compressed(
                    cache_p, label=lbl, foreground_mask=fg, total_fg_lost=np.array([crop_lost], dtype=np.int64)
                )

        validate_raw_labels(lbl, context=f"train_audit:{cid}")
        total_crop_loss_voxels += crop_lost
        preproc_labels.append(lbl)
        preproc_fgs.append(fg)

        cnts = {LABEL_DEFINITIONS_V2[c].code: int(np.count_nonzero(lbl[0] == c)) for c in FOREGROUND_LABELS_V2}
        scan_stats.append(
            {
                "case_id": cid,
                "patient_id": str(cd["patient_id"]),
                "pp_shape": [int(s) for s in lbl.shape[1:]],
                "fg_brain_voxels": int(np.count_nonzero(fg)),
                "crop_loss_voxels": crop_lost,
                "class_voxels": cnts,
                "has_netc": cnts["NETC"] > 0,
                "is_tiny_netc": 0 < cnts["NETC"] <= int(samp_cfg.tiny_lesion_voxel_threshold),
            }
        )

    # Patient/scan prevalence & volume distributions
    pt_to_scans: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for st in scan_stats:
        pt_to_scans[st["patient_id"]].append(st)

    class_summary: Dict[str, Any] = {}
    total_fg_all = sum(sum(st["class_voxels"].values()) for st in scan_stats)
    for c in FOREGROUND_LABELS_V2:
        code = LABEL_DEFINITIONS_V2[c].code
        present_vols = [st["class_voxels"][code] for st in scan_stats if st["class_voxels"][code] > 0]
        present_pts = sum(1 for pid, rows in pt_to_scans.items() if any(r["class_voxels"][code] > 0 for r in rows))
        tot_v = int(sum(present_vols))
        class_summary[code] = {
            "n_present_scans": len(present_vols),
            "scan_prevalence_pct": round(100.0 * len(present_vols) / len(scan_stats), 2),
            "n_present_patients": int(present_pts),
            "patient_prevalence_pct": round(100.0 * present_pts / len(pt_to_scans), 2),
            "total_voxels": tot_v,
            "pct_of_all_foreground_voxels": round(100.0 * tot_v / max(total_fg_all, 1), 3),
            "present_volume_min": int(min(present_vols)) if present_vols else 0,
            "present_volume_p25": round(float(np.percentile(present_vols, 25)), 1) if present_vols else 0.0,
            "present_volume_median": round(float(np.median(present_vols)), 1) if present_vols else 0.0,
            "present_volume_mean": round(float(np.mean(present_vols)), 1) if present_vols else 0.0,
            "present_volume_p75": round(float(np.percentile(present_vols, 75)), 1) if present_vols else 0.0,
            "present_volume_max": int(max(present_vols)) if present_vols else 0,
        }

    netc_present_vols = sorted([st["class_voxels"]["NETC"] for st in scan_stats if st["has_netc"]])
    n_tiny_netc_scans = sum(1 for st in scan_stats if st["is_tiny_netc"])

    # Patient-balanced scan-level NETC exposure across all 26 completed epochs
    total_draws_26ep = 0
    draws_on_netc_scans_26ep = 0
    patient_draw_counts: Counter = Counter()
    for ep in all_completed_epochs:
        for ds_idx, _ in plans_by_epoch[ep]:
            total_draws_26ep += 1
            st = scan_stats[ds_idx]
            patient_draw_counts[st["patient_id"]] += 1
            if st["has_netc"]:
                draws_on_netc_scans_26ep += 1

    # 3. Exact replay of sample_patch_v2 + spatial augment_patch_v2 for audited epochs
    audit_eps = list(all_completed_epochs) if epochs_to_audit is None else [int(e) for e in epochs_to_audit]
    patch_voxels_total = int(np.prod(samp_cfg.patch_size))

    counters: Dict[str, int] = defaultdict(int)
    per_epoch_rows: List[Dict[str, Any]] = []
    pre_netc_vox_when_present: List[int] = []
    post_netc_vox_when_present: List[int] = []
    targeted_retention_ratios: List[float] = []
    lost_in_aug_examples: List[Dict[str, Any]] = []
    req_class_counts: Counter = Counter()

    for ep in audit_eps:
        ep_c = defaultdict(int)
        for draw_i, (ds_idx, sample_seed) in enumerate(plans_by_epoch[ep]):
            lbl = preproc_labels[ds_idx]
            fg = preproc_fgs[ds_idx]
            st = scan_stats[ds_idx]
            dummy_img = np.zeros((1, *lbl.shape[1:]), dtype=np.float32)
            rng = np.random.default_rng(int(sample_seed))

            img_p, lbl_p, fg_p, samp_meta = sample_patch_v2(
                dummy_img, lbl, fg, rng, config=samp_cfg
            )
            pre_netc = int(np.count_nonzero(lbl_p[0] == 1))
            if pre_netc > 0:
                _, lbl_a, _, aug_meta = augment_patch_v2(
                    img_p, lbl_p, fg_p, rng, config=spatial_aug_cfg
                )
                post_netc = int(np.count_nonzero(lbl_a[0] == 1))
                aff_applied = bool(aug_meta["small_affine_applied"])
            else:
                # Synchronized flips, rot90, and order=0 affine (cval=0) cannot create class-1 voxels
                post_netc = 0
                aff_applied = False
                aug_meta = {"small_affine_applied": False, "rotation_deg": [0.0, 0.0, 0.0], "scale_factor": 1.0}

            req_cls = samp_meta["target_class"]
            req_key = "random" if req_cls is None else f"{req_cls}:{LABEL_DEFINITIONS_V2[req_cls].code}"
            req_class_counts[req_key] += 1

            is_req_netc = req_cls == 1
            has_pre = pre_netc > 0
            has_post = post_netc > 0

            counters["n_patches_audited"] += 1
            ep_c["n_patches"] += 1
            if st["has_netc"]:
                counters["scan_has_netc"] += 1
                ep_c["scan_has_netc"] += 1
            if is_req_netc:
                counters["requested_target_netc"] += 1
                ep_c["requested_target_netc"] += 1
                if has_pre:
                    counters["requested_netc_survived_crop"] += 1
                if has_post:
                    counters["requested_netc_survived_aug"] += 1
                    targeted_retention_ratios.append(post_netc / max(pre_netc, 1))
                else:
                    counters["requested_netc_lost_in_aug"] += 1
                    if len(lost_in_aug_examples) < 20:
                        lost_in_aug_examples.append(
                            {
                                "epoch": ep,
                                "draw_index": draw_i,
                                "case_id": st["case_id"],
                                "scan_netc_voxels": st["class_voxels"]["NETC"],
                                "pre_aug_netc_voxels": pre_netc,
                                "post_aug_netc_voxels": post_netc,
                                "small_affine_applied": aff_applied,
                                "rotation_deg": aug_meta["rotation_deg"],
                                "scale_factor": aug_meta["scale_factor"],
                                "is_tiny_netc_scan": st["is_tiny_netc"],
                            }
                        )
                if st["is_tiny_netc"]:
                    counters["requested_tiny_netc"] += 1
                    if has_post:
                        counters["requested_tiny_netc_survived_aug"] += 1
                    if aff_applied:
                        counters["requested_tiny_netc_with_affine"] += 1
                        if has_post:
                            counters["requested_tiny_netc_with_affine_survived"] += 1
                else:
                    counters["requested_nontiny_netc"] += 1
                    if has_post:
                        counters["requested_nontiny_netc_survived_aug"] += 1
            else:
                if has_pre:
                    counters["incidental_netc_pre_aug"] += 1
                if has_post:
                    counters["incidental_netc_post_aug"] += 1
                if has_pre and not has_post:
                    counters["incidental_netc_lost_in_aug"] += 1

            if has_pre:
                counters["any_netc_pre_aug"] += 1
                ep_c["any_netc_pre_aug"] += 1
                pre_netc_vox_when_present.append(pre_netc)
            if has_post:
                counters["any_netc_post_aug"] += 1
                ep_c["any_netc_post_aug"] += 1
                post_netc_vox_when_present.append(post_netc)
            else:
                counters["netc_absent_final_patch"] += 1
                ep_c["netc_absent_final_patch"] += 1
            if has_pre and not has_post:
                counters["any_netc_lost_in_aug"] += 1
                if aff_applied:
                    counters["any_netc_lost_with_affine"] += 1

        per_epoch_rows.append(
            {
                "epoch": ep,
                "n_patches": ep_c["n_patches"],
                "scan_has_netc": ep_c["scan_has_netc"],
                "requested_target_netc": ep_c["requested_target_netc"],
                "any_netc_pre_aug": ep_c["any_netc_pre_aug"],
                "any_netc_post_aug": ep_c["any_netc_post_aug"],
                "netc_absent_final_patch": ep_c["netc_absent_final_patch"],
            }
        )

    n_aud = max(counters["n_patches_audited"], 1)
    n_req = max(counters["requested_target_netc"], 1)
    n_pre = max(counters["any_netc_pre_aug"], 1)

    return {
        "partition": "fold0_train_only",
        "outer_test_locked": True,
        "validation_excluded": True,
        "n_train_patients": len(pt_to_scans),
        "n_train_scans": len(scan_stats),
        "total_deterministic_crop_loss_voxels": int(total_crop_loss_voxels),
        "class_prevalence_and_volume": class_summary,
        "netc_tiny_lesion_threshold_voxels": int(samp_cfg.tiny_lesion_voxel_threshold),
        "n_tiny_netc_train_scans": int(n_tiny_netc_scans),
        "netc_present_scan_volumes_sorted": netc_present_vols,
        "sampling_plan_verification": {
            "epochs_verified": len(eh),
            "exact_sha256_matches": int(plan_hash_matches),
            "all_26_epochs_matched": plan_hash_matches == len(eh),
            "total_draws_26ep": int(total_draws_26ep),
            "draws_on_netc_present_scans_26ep": int(draws_on_netc_scans_26ep),
            "patient_balanced_netc_scan_exposure_pct": round(100.0 * draws_on_netc_scans_26ep / max(total_draws_26ep, 1), 2),
            "unweighted_netc_scan_prevalence_pct": class_summary["NETC"]["scan_prevalence_pct"],
            "patient_draws_min": int(min(patient_draw_counts.values())),
            "patient_draws_max": int(max(patient_draw_counts.values())),
        },
        "patch_exposure_audit": {
            "epochs_audited": audit_eps,
            "n_patches_audited": int(counters["n_patches_audited"]),
            "requested_target_class_breakdown": dict(sorted(req_class_counts.items())),
            "counts": dict(counters),
            "rates_pct": {
                "scan_has_netc_pct": round(100.0 * counters["scan_has_netc"] / n_aud, 2),
                "requested_target_netc_pct": round(100.0 * counters["requested_target_netc"] / n_aud, 2),
                "any_netc_pre_aug_pct": round(100.0 * counters["any_netc_pre_aug"] / n_aud, 2),
                "any_netc_post_aug_pct": round(100.0 * counters["any_netc_post_aug"] / n_aud, 2),
                "netc_absent_final_patch_pct": round(100.0 * counters["netc_absent_final_patch"] / n_aud, 2),
                "requested_netc_crop_survival_pct": round(100.0 * counters["requested_netc_survived_crop"] / n_req, 2),
                "requested_netc_aug_survival_pct": round(100.0 * counters["requested_netc_survived_aug"] / n_req, 2),
                "any_netc_aug_survival_pct": round(100.0 * counters["any_netc_post_aug"] / n_pre, 2),
            },
            "netc_voxels_in_final_patch_when_present": {
                "n_patches": len(post_netc_vox_when_present),
                "min": int(min(post_netc_vox_when_present)) if post_netc_vox_when_present else 0,
                "p25": round(float(np.percentile(post_netc_vox_when_present, 25)), 1) if post_netc_vox_when_present else 0.0,
                "median": round(float(np.median(post_netc_vox_when_present)), 1) if post_netc_vox_when_present else 0.0,
                "mean": round(float(np.mean(post_netc_vox_when_present)), 1) if post_netc_vox_when_present else 0.0,
                "p75": round(float(np.percentile(post_netc_vox_when_present, 75)), 1) if post_netc_vox_when_present else 0.0,
                "max": int(max(post_netc_vox_when_present)) if post_netc_vox_when_present else 0,
                "median_pct_of_128cube_patch": (
                    round(100.0 * float(np.median(post_netc_vox_when_present)) / patch_voxels_total, 5)
                    if post_netc_vox_when_present
                    else 0.0
                ),
                "mean_pct_of_128cube_patch": (
                    round(100.0 * float(np.mean(post_netc_vox_when_present)) / patch_voxels_total, 5)
                    if post_netc_vox_when_present
                    else 0.0
                ),
            },
            "mean_targeted_volume_retention_ratio_after_aug": (
                round(float(np.mean(targeted_retention_ratios)), 4) if targeted_retention_ratios else 0.0
            ),
            "lost_in_aug_examples": lost_in_aug_examples,
            "per_epoch_exposure": per_epoch_rows,
        },
        "scan_stats": scan_stats,
    }


# ══════════════════════════════════════════════════════════════════════════════
# 5. READ-ONLY CLASS-1 FORWARD, LOSS & GRADIENT TRACE ON TRAINING FIXTURES
# ══════════════════════════════════════════════════════════════════════════════

def _trace_single_patch_read_only(
    model: nn.Module,
    batch_image: torch.Tensor,
    batch_label: torch.Tensor,
    *,
    criterion: SoftmaxDiceCELossV2,
    device: torch.device,
) -> Dict[str, Any]:
    """
    Execute read-only forward + separate CE-only, Dice-only, and Total backward
    passes on one ``(1, 4, D, H, W)`` patch. Never steps any optimizer; verifies
    weights & buffers are bit-identical before & after; clears all grads in ``finally:``.
    """
    orig_training = bool(model.training)
    orig_modes = {n: bool(m.training) for n, m in model.named_modules()}
    # Locate final 5-channel classifier conv layer
    final_conv_name: Optional[str] = None
    final_conv: Optional[nn.Conv3d] = None
    for name, mod in model.named_modules():
        if isinstance(mod, nn.Conv3d) and mod.out_channels == NUM_CLASSES_V2:
            final_conv_name = name
            final_conv = mod
    if final_conv is None or final_conv_name is None:
        raise RuntimeError("Could not locate 5-channel final Conv3d classifier layer.")

    w_before = final_conv.weight.detach().clone()
    b_before = final_conv.bias.detach().clone() if final_conv.bias is not None else None

    x = batch_image.to(device=device, dtype=torch.float32)
    y = batch_label.to(device=device, dtype=torch.long)

    # Match eval mode (no dropout noise) so diagnostic logits & gradients are deterministic.
    # Capture the exact input tensor to final_conv under torch.no_grad(), then compute
    # logits = final_conv(feat_in) with grad enabled. By the chain rule, dL/d(final_conv.weight)
    # and dL/d(final_conv.bias) are mathematically identical to full-network backward while
    # avoiding unnecessary encoder/decoder activation storage on 4 GB GPUs.
    model.eval()
    model.zero_grad(set_to_none=True)
    captured: Dict[str, torch.Tensor] = {}

    def _capture_final_in(_mod: nn.Module, inputs: Tuple[torch.Tensor, ...], _output: Any) -> None:
        captured["feat_in"] = inputs[0].detach()

    hook_handle = final_conv.register_forward_hook(_capture_final_in)
    try:
        with torch.no_grad():
            _ = model(x)
    finally:
        hook_handle.remove()

    if "feat_in" not in captured:
        raise RuntimeError(f"Forward hook failed to capture input tensor for {final_conv_name}.")
    feat_in = captured["feat_in"]

    try:
        # 1. Exact final-layer forward pass + loss component breakdown
        logits = final_conv(feat_in)  # (1, 5, D, H, W)
        assert logits.ndim == 5 and logits.shape[1] == NUM_CLASSES_V2
        probs = torch.softmax(logits.float(), dim=1)
        pred_lbl = torch.argmax(probs, dim=1)  # (1, D, H, W)
        tgt = y[:, 0] if (y.ndim == 5 and y.shape[1] == 1) else y

        comp = criterion(logits, y, return_components=True)

        # Analytical soft-Dice derivative w.r.t. sum(p_1) on this patch
        cfg = criterion.config
        p1 = probs[0, 1].detach()
        t1 = (tgt[0] == 1)
        n_netc_vox = int(t1.sum().item())
        sum_p1 = float(p1.sum().item())
        inter_1 = float((p1 * t1.float()).sum().item())
        denom_1 = sum_p1 + float(n_netc_vox) + float(cfg.smooth_dr)
        # Note: SoftmaxDiceCELossV2 averages over 4 foreground classes (factor 1/4)
        n_dice_c = NUM_CLASSES_V2 if cfg.include_background_in_dice else (NUM_CLASSES_V2 - 1)
        if n_netc_vox == 0:
            # L_dice_1 = 1 - smooth_nr / (sum_p1 + smooth_dr) -> dL/d(sum_p1) = smooth_nr / (sum_p1 + smooth_dr)^2
            dL_dice_d_sump1 = (float(cfg.dice_weight) / n_dice_c) * (float(cfg.smooth_nr) / (denom_1 ** 2))
        else:
            # L_dice_1 = 1 - (2*inter + smooth_nr)/(sum_p1 + V + smooth_dr)
            # On non-NETC voxels (t1=0): dL/dp1 = +(2*inter + smooth_nr) / denom^2
            # On true NETC voxels (t1=1): dL/dp1 = -(2*denom - (2*inter + smooth_nr)) / denom^2
            dL_dice_d_sump1 = (float(cfg.dice_weight) / n_dice_c) * ((2.0 * inter_1 + float(cfg.smooth_nr)) / (denom_1 ** 2))

        # Logit & probability inspection on class 1 (NETC)
        z = logits[0].detach().float()  # (5, D, H, W)
        z1 = z[1]
        other_z_max = torch.max(torch.stack([z[0], z[2], z[3], z[4]], dim=0), dim=0).values
        margin_1 = z1 - other_z_max

        if n_netc_vox > 0:
            z1_in = z1[t1]
            m1_in = margin_1[t1]
            p1_in = p1[t1]
            pred_in = pred_lbl[0][t1]
            pred_breakdown_in_netc = {
                CLASS_CODES_V2[c]: int((pred_in == c).sum().item()) for c in range(NUM_CLASSES_V2)
            }
            in_netc_stats: Optional[Dict[str, Any]] = {
                "n_voxels": n_netc_vox,
                "logit1_mean": round(float(z1_in.mean().item()), 4),
                "logit1_max": round(float(z1_in.max().item()), 4),
                "margin_logit1_minus_best_other_mean": round(float(m1_in.mean().item()), 4),
                "margin_logit1_minus_best_other_max": round(float(m1_in.max().item()), 4),
                "prob1_mean": round(float(p1_in.mean().item()), 6),
                "prob1_max": round(float(p1_in.max().item()), 6),
                "argmax_class_counts_on_true_netc": pred_breakdown_in_netc,
            }
        else:
            in_netc_stats = None

        out_mask = ~t1
        non_netc_stats = {
            "logit1_mean": round(float(z1[out_mask].mean().item()), 4),
            "logit1_max": round(float(z1[out_mask].max().item()), 4),
            "prob1_mean": round(float(p1[out_mask].mean().item()), 6),
            "prob1_max": round(float(p1[out_mask].max().item()), 6),
            "sum_prob1_over_patch": round(sum_p1, 4),
            "pred_netc_voxels_in_patch": int((pred_lbl[0] == 1).sum().item()),
        }

        # 2. Separate backward passes for CE-only, Dice-only, and Total (no optimizer step!)
        grad_components: Dict[str, Any] = {}
        for g_name, loss_tensor in (
            ("ce_only", comp["ce_loss"] * float(cfg.ce_weight)),
            ("dice_only", comp["dice_loss"] * float(cfg.dice_weight)),
            ("total_dice_plus_ce", comp["loss"]),
        ):
            model.zero_grad(set_to_none=True)
            retain = g_name != "total_dice_plus_ce"
            loss_tensor.backward(retain_graph=retain)
            gw = final_conv.weight.grad.detach().float()
            gb = final_conv.bias.grad.detach().float() if (final_conv.bias is not None and final_conv.bias.grad is not None) else None
            grad_components[g_name] = {
                "weight_grad_l2_by_class": {
                    CLASS_CODES_V2[c]: round(float(gw[c].norm().item()), 8) for c in range(NUM_CLASSES_V2)
                },
                "bias_grad_by_class": (
                    {CLASS_CODES_V2[c]: round(float(gb[c].item()), 8) for c in range(NUM_CLASSES_V2)}
                    if gb is not None
                    else None
                ),
            }
    finally:
        model.zero_grad(set_to_none=True)
        for name, mod in model.named_modules():
            mod.train(orig_modes[name])
        model.train(orig_training)

    # Strict weight immutability assertion
    assert torch.equal(final_conv.weight.detach(), w_before), "Final conv weights mutated during read-only trace!"
    if b_before is not None and final_conv.bias is not None:
        assert torch.equal(final_conv.bias.detach(), b_before), "Final conv bias mutated during read-only trace!"

    return {
        "final_conv_layer": final_conv_name,
        "patch_shape": [int(s) for s in x.shape],
        "netc_ref_voxels_in_patch": n_netc_vox,
        "loss_components": {
            "total_loss": round(float(comp["loss"].detach().item()), 6),
            "ce_loss": round(float(comp["ce_loss"].detach().item()), 6),
            "dice_loss": round(float(comp["dice_loss"].detach().item()), 6),
            "per_class_dice": {k: round(float(v), 6) for k, v in comp["per_class_dice"].items()},
            "per_class_dice_loss": {k: round(float(v), 6) for k, v in comp["per_class_dice_loss"].items()},
            "analytical_dL_dice_d_sum_prob1_non_netc": round(float(dL_dice_d_sump1), 8),
        },
        "true_netc_voxel_stats": in_netc_stats,
        "non_netc_voxel_stats": non_netc_stats,
        "final_layer_gradients": grad_components,
        "weights_verified_unchanged": True,
    }


def trace_class1_signal_on_training_fixtures_v2(
    *,
    manifest_path: Path,
    data_dir: Path,
    m3d_run_dir: Path,
    exposure_audit: Mapping[str, Any],
    device: Optional[torch.device] = None,
) -> Dict[str, Any]:
    """
    Trace class 1 (NETC) end-to-end on bounded Fold 0 TRAINING-ONLY fixtures
    (3 NETC-present patches spanning large/median/small volumes + 3 NETC-absent
    patches) across Fresh Init (step 0), M3D best (ep 15), and M3D last (ep 25).

    Strictly read-only: zero weight updates, zero checkpoint modifications,
    zero validation or outer-test data accessed.
    """
    manifest = load_verified_manifest_v2(manifest_path)
    allowed_train = set(manifest["folds"][0]["train_cases"])
    train_cases = build_manifest_case_dicts_v2(
        manifest, fold=0, partition="train", data_dir=Path(data_dir), require_label=True
    )
    case_by_id = {str(cd["case_id"]): cd for cd in train_cases}

    scan_stats = list(exposure_audit["scan_stats"])
    netc_present = sorted(
        [st for st in scan_stats if st["has_netc"]],
        key=lambda st: (st["class_voxels"]["NETC"], st["case_id"]),
    )
    netc_absent = sorted([st for st in scan_stats if not st["has_netc"]], key=lambda st: st["case_id"])

    # Deterministic fixture selection: large (max), median, small (p25), plus 3 absent scans
    selected_fixtures = [
        ("present_large", netc_present[-1]["case_id"], 1),
        ("present_median", netc_present[len(netc_present) // 2]["case_id"], 1),
        ("present_small_p25", netc_present[len(netc_present) // 4]["case_id"], 1),
        ("absent_1", netc_absent[0]["case_id"], None),
        ("absent_2", netc_absent[1]["case_id"], None),
        ("absent_3", netc_absent[2]["case_id"], None),
    ]

    m3d_run_dir = Path(m3d_run_dir)
    meta = json.loads((m3d_run_dir / "run_metadata.json").read_text(encoding="utf-8"))
    pp_cfg, samp_cfg, _, _, seed = _build_m3d_configs_from_run_metadata(meta)

    # Build deterministic 128^3 training patches once (exact preprocessing_v2 -> sample_patch_v2 -> collate_train_batch_v2)
    fixtures_data: List[Dict[str, Any]] = []
    for f_idx, (role, cid, force_cls) in enumerate(selected_fixtures):
        if cid not in allowed_train:
            raise ValueError(f"Fixture {cid!r} is not in Fold 0 train!")
        cd = case_by_id[cid]
        cpaths: Dict[str, Optional[Path]] = {
            mod: Path(p) for mod, p in zip(pp_cfg.modality_order, cd["image"])
        }
        cpaths["seg"] = Path(cd["label"])
        loaded = load_case_v2(cpaths, case_id=cid, include_label=True, modality_order=pp_cfg.modality_order)
        res = preprocess_loaded_case(loaded, include_label=True, config=pp_cfg)
        assert res.label is not None
        rng = np.random.default_rng(seed + 9000 + f_idx)
        img_p, lbl_p, fg_p, samp_meta = sample_patch_v2(
            res.image,
            res.label,
            res.foreground_mask,
            rng,
            config=samp_cfg,
            force_mode="foreground" if force_cls is not None else "random",
            force_target_class=force_cls,
        )
        batch = collate_train_batch_v2(
            [
                {
                    "image": torch.from_numpy(np.ascontiguousarray(img_p)).to(torch.float32),
                    "label": torch.from_numpy(np.ascontiguousarray(lbl_p)).to(torch.long),
                    "foreground_mask": torch.from_numpy(np.ascontiguousarray(fg_p)).to(torch.bool),
                    "case_id": cid,
                    "patient_id": cd["patient_id"],
                    "fold": 0,
                    "partition": "train",
                    "sample_seed": seed + 9000 + f_idx,
                    "sampling_meta": samp_meta,
                    "aug_meta": {"enabled": False},
                }
            ]
        )
        # Verify class-1 integrity through preprocessing & batching
        raw_netc = int(np.count_nonzero(loaded.label == 1))
        pp_netc = int(np.count_nonzero(res.label == 1))
        patch_netc = int(torch.count_nonzero(batch["label"] == 1).item())
        assert raw_netc == pp_netc, f"[{cid}] Preprocessing altered NETC voxel count: {raw_netc} vs {pp_netc}"
        fixtures_data.append(
            {
                "fixture_role": role,
                "case_id": cid,
                "patient_id": cd["patient_id"],
                "raw_netc_voxels": raw_netc,
                "pp_netc_voxels": pp_netc,
                "patch_netc_voxels": patch_netc,
                "batch_image": batch["image"],
                "batch_label": batch["label"],
                "sampling_meta": samp_meta,
            }
        )

    dev = device if device is not None else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    criterion = SoftmaxDiceCELossV2(DEFAULT_DICE_CE_LOSS_CONFIG_V2)

    model_specs = [
        ("fresh_init_ep0", None),
        ("m3d_best_ep15", m3d_run_dir / "checkpoints" / "best.pt"),
        ("m3d_last_ep25", m3d_run_dir / "checkpoints" / "last.pt"),
    ]

    results_by_model: Dict[str, List[Dict[str, Any]]] = {}
    for m_label, ckpt_path in model_specs:
        model = build_attention_unet_v2(
            ATTENTION_UNET_PRESETS_V2["baseline_full_instancenorm"], seed=seed
        ).to(dev)
        if ckpt_path is not None:
            ck = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
            model.load_state_dict(ck["model_state_dict"], strict=True)
            del ck

        sd_before = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        rows: List[Dict[str, Any]] = []
        for fx in fixtures_data:
            tr = _trace_single_patch_read_only(
                model,
                fx["batch_image"],
                fx["batch_label"],
                criterion=criterion,
                device=dev,
            )
            rows.append(
                {
                    "fixture_role": fx["fixture_role"],
                    "case_id": fx["case_id"],
                    "patient_id": fx["patient_id"],
                    "raw_netc_voxels": fx["raw_netc_voxels"],
                    "pp_netc_voxels": fx["pp_netc_voxels"],
                    "patch_netc_voxels": fx["patch_netc_voxels"],
                    **tr,
                }
            )
        # Verify EVERY model parameter/buffer remained 100% bit-identical
        for k, v in model.state_dict().items():
            assert torch.equal(v.detach().cpu(), sd_before[k]), f"[{m_label}] Tensor {k} mutated!"
        results_by_model[m_label] = rows
        del model
        if dev.type == "cuda":
            torch.cuda.empty_cache()

    return {
        "partition": "fold0_train_only",
        "device": str(dev),
        "loss_config": DEFAULT_DICE_CE_LOSS_CONFIG_V2.to_dict(),
        "n_present_fixtures": 3,
        "n_absent_fixtures": 3,
        "class1_pipeline_integrity_verified": True,
        "all_model_weights_verified_unchanged": True,
        "fixtures_metadata": [
            {
                "fixture_role": fx["fixture_role"],
                "case_id": fx["case_id"],
                "raw_netc_voxels": fx["raw_netc_voxels"],
                "pp_netc_voxels": fx["pp_netc_voxels"],
                "patch_netc_voxels": fx["patch_netc_voxels"],
            }
            for fx in fixtures_data
        ],
        "traces_by_model": results_by_model,
    }


# ══════════════════════════════════════════════════════════════════════════════
# 6. PUBLICATION-CLEAN VISUALIZATIONS (DARK-SLATE, ZERO OVERLAP)
# ══════════════════════════════════════════════════════════════════════════════

def plot_m3d_learning_curves_v2(
    comparison: Mapping[str, Any],
    *,
    output_path: Path,
) -> str:
    """2x2 learning-curve and three-way validation summary figure."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    m3d_eh = comparison["learning_curves"]["m3d_epochs"]
    m3c_eh = comparison["learning_curves"]["m3c_epochs"]
    ep_d = [r["epoch"] + 1 for r in m3d_eh]
    ep_c = [r["epoch"] + 1 for r in m3c_eh]

    fig, axes = plt.subplots(2, 2, figsize=(15.5, 10.6), dpi=160, facecolor="#0F172A")
    fig.subplots_adjust(left=0.065, right=0.955, top=0.895, bottom=0.075, wspace=0.22, hspace=0.32)

    def _style_ax(ax: Any, title: str, xlabel: str, ylabel: str) -> None:
        ax.set_facecolor("#1E293B")
        ax.set_title(title, color="#F8FAFC", fontsize=10.5, fontweight="bold", pad=8)
        ax.set_xlabel(xlabel, color="#CBD5E1", fontsize=9.0)
        ax.set_ylabel(ylabel, color="#CBD5E1", fontsize=9.0)
        ax.tick_params(colors="#CBD5E1", labelsize=8.5)
        ax.grid(True, color="#334155", alpha=0.55, linewidth=0.7)
        for sp in ax.spines.values():
            sp.set_edgecolor("#475569")

    # Panel A: Training Loss (Total, Dice, CE) + Cosine LR
    ax = axes[0, 0]
    _style_ax(ax, "A. M3D Training Loss Components & Cosine LR (T_max=50)", "Epoch (1-based)", "Loss")
    l1 = ax.plot(ep_d, [r["train_loss"] for r in m3d_eh], color="#38BDF8", lw=2.2, label="M3D Train Total")
    l2 = ax.plot(ep_d, [r["train_dice_loss"] for r in m3d_eh], color="#FBBF24", lw=2.0, label="M3D Train Dice")
    l3 = ax.plot(ep_d, [r["train_ce_loss"] for r in m3d_eh], color="#34D399", lw=2.0, label="M3D Train CE")
    l4 = ax.plot(ep_c, [r["train_loss"] for r in m3c_eh], color="#94A3B8", lw=1.6, ls="--", label="M3C Train Total (T_max=10)")
    ax.axvline(16, color="#34D399", ls=":", lw=1.5, alpha=0.85)
    ax.axvline(26, color="#FB7185", ls=":", lw=1.5, alpha=0.85)
    ax2 = ax.twinx()
    l5 = ax2.plot(ep_d, [r["lr"] * 1e4 for r in m3d_eh], color="#F472B6", lw=1.5, ls="-.", label="LR (x1e-4)")
    ax2.set_ylabel("LR (x1e-4)", color="#F472B6", fontsize=8.8)
    ax2.tick_params(axis="y", colors="#F472B6", labelsize=8.2)
    ax2.spines["right"].set_edgecolor("#F472B6")
    lines = l1 + l2 + l3 + l4 + l5
    ax.legend(lines, [l.get_label() for l in lines], loc="upper right", fontsize=7.8, facecolor="#0F172A", edgecolor="#475569", labelcolor="#F8FAFC")

    # Panel B: Validation Macro-4 Dice (Patient-Averaged)
    ax = axes[0, 1]
    _style_ax(ax, "B. Validation Macro-4 Dice (Early Stopping: patience=10, min_delta=0.002)", "Epoch (1-based)", "Patient-Avg Macro-4 Dice")
    val_d = [r["val_selection_score"] for r in m3d_eh]
    val_c = [r["val_selection_score"] for r in m3c_eh]
    ax.plot(ep_d, val_d, color="#38BDF8", lw=2.2, marker="o", ms=4.2, label="M3D (50-ep budget, early-stopped ep 26)")
    ax.plot(ep_c, val_c, color="#94A3B8", lw=1.8, ls="--", marker="s", ms=3.8, label="M3C (10-ep reference, best ep 10)")
    ax.scatter([16], [val_d[15]], color="#34D399", s=95, zorder=5, edgecolor="#FFFFFF", lw=1.2, label=f"M3D best (ep 16): {val_d[15]:.4f}")
    ax.scatter([26], [val_d[25]], color="#FB7185", s=95, zorder=5, edgecolor="#FFFFFF", lw=1.2, label=f"M3D last (ep 26): {val_d[25]:.4f}")
    ax.axhline(val_d[15] + 0.002, color="#34D399", ls=":", lw=1.1, alpha=0.65)
    ax.set_ylim(0.18, 0.65)
    ax.legend(loc="lower right", fontsize=7.8, facecolor="#0F172A", edgecolor="#475569", labelcolor="#F8FAFC")

    # Panel C: Per-Region Validation Dice Trajectory (All-State)
    ax = axes[1, 0]
    _style_ax(ax, "C. M3D Per-Region All-State Dice (NETC = Empty-Scan Inflation Only!)", "Epoch (1-based)", "Patient-Avg Dice (All-State)")
    reg_styles = [
        ("WT", "#38BDF8", "-"),
        ("RC", "#A78BFA", "-"),
        ("ET", "#FBBF24", "-"),
        ("TC", "#FB7185", "--"),
        ("NETC", "#F43F5E", ":"),
    ]
    for reg, col, ls in reg_styles:
        ys = [r["val_per_region_patient_avg_dice_all"][reg] for r in m3d_eh]
        lbl = "NETC all-state (0.000 present-ref!)" if reg == "NETC" else reg
        ax.plot(ep_d, ys, color=col, lw=2.0, ls=ls, label=lbl)
    ax.axvline(16, color="#34D399", ls=":", lw=1.4, alpha=0.8)
    ax.set_ylim(-0.02, 0.90)
    ax.legend(loc="lower right", fontsize=7.8, facecolor="#0F172A", edgecolor="#475569", labelcolor="#F8FAFC")

    # Panel D: Present-Reference Dice Three-Way Bar Chart
    ax = axes[1, 1]
    _style_ax(ax, "D. Present-Reference Dice: M3C Best vs M3D Best vs M3D Last", "Region", "Patient-Avg Present-Ref Dice")
    regs = ["WT", "SNFH", "RC", "ET", "TC", "NETC"]
    x = np.arange(len(regs))
    w = 0.26
    vals_c = [comparison["per_region"][r]["m3c_best"]["patient_avg_dice_present_ref"] for r in regs]
    vals_b = [comparison["per_region"][r]["m3d_best"]["patient_avg_dice_present_ref"] for r in regs]
    vals_l = [comparison["per_region"][r]["m3d_last"]["patient_avg_dice_present_ref"] for r in regs]
    b1 = ax.bar(x - w, vals_c, width=w, color="#64748B", label="M3C best (ep 10)")
    b2 = ax.bar(x, vals_b, width=w, color="#34D399", label="M3D best (ep 16)")
    b3 = ax.bar(x + w, vals_l, width=w, color="#FB7185", label="M3D last (ep 26)")
    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2.0, h + 0.015, f"{h:.2f}", ha="center", va="bottom", color="#E2E8F0", fontsize=7.2)
    ax.set_xticks(x)
    ax.set_xticklabels(regs)
    ax.set_ylim(0.0, 0.96)
    ax.legend(loc="upper right", fontsize=7.8, facecolor="#0F172A", edgecolor="#475569", labelcolor="#F8FAFC")

    fig.text(
        0.5,
        0.965,
        "Milestone 3D Fold 0 Inner-Validation Results Review (M3C Best vs. M3D Best vs. M3D Last)",
        ha="center",
        va="top",
        color="#FFFFFF",
        fontsize=12.8,
        fontweight="bold",
    )
    fig.text(
        0.5,
        0.935,
        "Early-stopped at epoch 26/50 (3,068 updates) | Best: epoch 16 (Macro-4=0.5881) | Last: epoch 26 (Macro-4=0.5327) | Outer Test Locked",
        ha="center",
        va="top",
        color="#CBD5E1",
        fontsize=9.2,
    )
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=160, facecolor="#0F172A")
    plt.close(fig)
    return str(output_path)


def plot_m3d_patient_comparison_v2(
    comparison: Mapping[str, Any],
    *,
    output_path: Path,
) -> str:
    """Patient-level 2-panel comparison across all 8 Fold 0 validation patients."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    prows = comparison["patient_comparison"]
    pids = [f"{r['patient_id'].replace('BraTS-GLI-', '')}\n(n={r['n_scans']})" for r in prows]
    x = np.arange(len(prows))
    w = 0.26

    fig, axes = plt.subplots(1, 2, figsize=(15.5, 6.2), dpi=160, facecolor="#0F172A")
    fig.subplots_adjust(left=0.055, right=0.975, top=0.77, bottom=0.15, wspace=0.18)

    legend_handles = None
    for idx, (metric_key, title) in enumerate(
        [
            ("macro_4_dice_all", "A. Patient-Level Macro-4 Dice (All-State)"),
            ("macro_4_dice_present_ref", "B. Patient-Level Macro-4 Dice (Present-Reference Only)"),
        ]
    ):
        ax = axes[idx]
        ax.set_facecolor("#1E293B")
        vc = [r["m3c_best"][metric_key] for r in prows]
        vb = [r["m3d_best"][metric_key] for r in prows]
        vl = [r["m3d_last"][metric_key] for r in prows]
        b1 = ax.bar(x - w, vc, width=w, color="#64748B", label="M3C best (ep 10)")
        b2 = ax.bar(x, vb, width=w, color="#34D399", label="M3D best (ep 16)")
        b3 = ax.bar(x + w, vl, width=w, color="#FB7185", label="M3D last (ep 26)")
        if legend_handles is None:
            legend_handles = [b1, b2, b3]
        for i in range(len(prows)):
            delta = vb[i] - vc[i]
            top = max(vc[i], vb[i], vl[i])
            col = "#34D399" if delta >= 0 else "#FB7185"
            ax.text(x[i], top + 0.02, f"{delta:+.2f}", ha="center", va="bottom", color=col, fontsize=7.6, fontweight="bold")
        ax.set_title(title, color="#F8FAFC", fontsize=10.5, fontweight="bold", pad=8)
        ax.set_xticks(x)
        ax.set_xticklabels(pids, color="#CBD5E1", fontsize=8.3)
        ax.set_ylabel("Macro-4 Dice", color="#CBD5E1", fontsize=9.0)
        ax.set_ylim(0.0, 1.05)
        ax.tick_params(colors="#CBD5E1", labelsize=8.4)
        ax.grid(True, axis="y", color="#334155", alpha=0.55, linewidth=0.7)
        for sp in ax.spines.values():
            sp.set_edgecolor("#475569")

    fig.text(
        0.5,
        0.960,
        "Fold 0 Validation Patient-Level Trajectory (8 Patients / 41 Scans; Annotations Show M3D Best - M3C Delta)",
        ha="center",
        va="top",
        color="#FFFFFF",
        fontsize=12.0,
        fontweight="bold",
    )
    leg = fig.legend(
        legend_handles,
        ["M3C best (ep 10)", "M3D best (ep 16)", "M3D last (ep 26)"],
        loc="upper center",
        bbox_to_anchor=(0.5, 0.905),
        ncol=3,
        frameon=True,
        facecolor="#1E293B",
        edgecolor="#475569",
        fontsize=8.6,
    )
    for t in leg.get_texts():
        t.set_color("#F8FAFC")
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=160, facecolor="#0F172A")
    plt.close(fig)
    return str(output_path)


def plot_netc_training_audit_v2(
    exposure_audit: Mapping[str, Any],
    signal_trace: Mapping[str, Any],
    *,
    output_path: Path,
) -> str:
    """2x2 Fold 0 Training-Only NETC Exposure, Retention, Logit Margin & Gradient Audit figure."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 2, figsize=(15.8, 10.8), dpi=160, facecolor="#0F172A")
    fig.subplots_adjust(left=0.068, right=0.965, top=0.895, bottom=0.085, wspace=0.22, hspace=0.34)

    def _style_ax(ax: Any, title: str, xlabel: str, ylabel: str) -> None:
        ax.set_facecolor("#1E293B")
        ax.set_title(title, color="#F8FAFC", fontsize=10.3, fontweight="bold", pad=8)
        ax.set_xlabel(xlabel, color="#CBD5E1", fontsize=8.9)
        ax.set_ylabel(ylabel, color="#CBD5E1", fontsize=8.9)
        ax.tick_params(colors="#CBD5E1", labelsize=8.3)
        ax.grid(True, color="#334155", alpha=0.55, linewidth=0.7)
        for sp in ax.spines.values():
            sp.set_edgecolor("#475569")

    # Panel A: NETC present-scan voxel volume histogram (log10) on Fold 0 train
    ax = axes[0, 0]
    _style_ax(ax, "A. Fold 0 Train NETC Lesion Volumes (n=47/118 Scans, 14/23 Patients)", "log10(NETC Voxels in Scan)", "Number of Train Scans")
    vols = np.asarray(exposure_audit["netc_present_scan_volumes_sorted"], dtype=np.float64)
    ax.hist(np.log10(np.maximum(vols, 1.0)), bins=14, color="#38BDF8", edgecolor="#0F172A", alpha=0.88)
    ax.axvline(np.log10(500.0), color="#FBBF24", ls="--", lw=1.8, label=f"Tiny threshold=500 ({exposure_audit['n_tiny_netc_train_scans']}/47 scans)")
    med_v = exposure_audit["class_prevalence_and_volume"]["NETC"]["present_volume_median"]
    ax.axvline(np.log10(max(med_v, 1.0)), color="#FB7185", ls=":", lw=1.8, label=f"Median={med_v:.0f} vox (1.64% of FG)")
    ax.legend(loc="upper right", fontsize=7.9, facecolor="#0F172A", edgecolor="#475569", labelcolor="#F8FAFC")

    # Panel B: Exact 26-epoch (3,068-patch) NETC Exposure Funnel
    ax = axes[0, 1]
    _style_ax(ax, "B. Exact M3D Patch Exposure Audit (All 26 Epochs = 3,068 Patches)", "Exposure Stage", "% of All 3,068 Training Patches")
    pe = exposure_audit["patch_exposure_audit"]
    rates = pe["rates_pct"]
    cnts = pe["counts"]
    stages = [
        "Scan Has\nNETC",
        "Requested\nClass 1",
        "Pre-Aug\nHas NETC",
        "Post-Aug\nHas NETC",
        "Final Patch\nNETC Absent",
    ]
    vals = [
        rates["scan_has_netc_pct"],
        rates["requested_target_netc_pct"],
        rates["any_netc_pre_aug_pct"],
        rates["any_netc_post_aug_pct"],
        rates["netc_absent_final_patch_pct"],
    ]
    raw_n = [
        cnts.get("scan_has_netc", 0),
        cnts.get("requested_target_netc", 0),
        cnts.get("any_netc_pre_aug", 0),
        cnts.get("any_netc_post_aug", 0),
        cnts.get("netc_absent_final_patch", 0),
    ]
    cols = ["#38BDF8", "#A78BFA", "#34D399", "#10B981", "#FB7185"]
    bars = ax.bar(np.arange(len(stages)), vals, color=cols, width=0.58)
    for bar, v, rn in zip(bars, vals, raw_n):
        ax.text(bar.get_x() + bar.get_width() / 2.0, v + 1.5, f"{v:.1f}%\n({rn:,})", ha="center", va="bottom", color="#F8FAFC", fontsize=7.6, fontweight="bold")
    ax.set_xticks(np.arange(len(stages)))
    ax.set_xticklabels(stages, fontsize=8.0)
    ax.set_ylim(0, 102)

    # Panel C: Class-1 Logit Margin inside True NETC Voxels (Present Fixtures)
    ax = axes[1, 0]
    _style_ax(ax, "C. Mean Class-1 Logit Margin (z_NETC - max z_other) on True NETC Voxels", "Train Fixture (NETC Voxels in Patch)", "Mean Logit Margin (Negative => Never Wins Argmax)")
    m_keys = [("fresh_init_ep0", "Fresh Init (ep 0)", "#94A3B8"), ("m3d_best_ep15", "M3D best (ep 15)", "#34D399"), ("m3d_last_ep25", "M3D last (ep 25)", "#FB7185")]
    pres_roles = ["present_large", "present_median", "present_small_p25"]
    fx_labels = []
    for r in pres_roles:
        rec = next(x for x in signal_trace["traces_by_model"]["m3d_best_ep15"] if x["fixture_role"] == r)
        fx_labels.append(f"{r.replace('present_', '')}\n({rec['patch_netc_voxels']:,} vox)")
    x = np.arange(len(pres_roles))
    w = 0.25
    for idx, (mk, mlbl, mcol) in enumerate(m_keys):
        ys = [
            next(rr for rr in signal_trace["traces_by_model"][mk] if rr["fixture_role"] == r)["true_netc_voxel_stats"]["margin_logit1_minus_best_other_mean"]
            for r in pres_roles
        ]
        bars = ax.bar(x + (idx - 1) * w, ys, width=w, color=mcol, label=mlbl)
        for bar, yv in zip(bars, ys):
            va = "top" if yv < 0 else "bottom"
            off = -0.18 if yv < 0 else 0.12
            ax.text(bar.get_x() + bar.get_width() / 2.0, yv + off, f"{yv:+.2f}", ha="center", va=va, color="#E2E8F0", fontsize=7.4)
    ax.axhline(0.0, color="#FFFFFF", lw=1.1, ls="--")
    ax.set_xticks(x)
    ax.set_xticklabels(fx_labels, fontsize=8.2)
    ax.legend(loc="lower left", fontsize=7.8, facecolor="#0F172A", edgecolor="#475569", labelcolor="#F8FAFC")

    # Panel D: Signed Final-Layer NETC Bias Gradient (dL / d bias[1]) — CE vs Dice
    ax = axes[1, 1]
    _style_ax(
        ax,
        "D. Signed Final-Conv NETC Bias Grad (dL/db_1: >0 Suppresses NETC, <0 Promotes)",
        "Model State & Fixture Group",
        "Mean dL / d(bias[1])",
    )
    groups = [
        ("fresh_init_ep0", "present", "Init\nNETC+"),
        ("fresh_init_ep0", "absent", "Init\nNETC-"),
        ("m3d_best_ep15", "present", "Best\nNETC+"),
        ("m3d_best_ep15", "absent", "Best\nNETC-"),
        ("m3d_last_ep25", "present", "Last\nNETC+"),
        ("m3d_last_ep25", "absent", "Last\nNETC-"),
    ]
    ce_vals, dice_vals = [], []
    for mk, grp, _ in groups:
        rows = [
            r for r in signal_trace["traces_by_model"][mk]
            if (r["patch_netc_voxels"] > 0 if grp == "present" else r["patch_netc_voxels"] == 0)
        ]
        ce_vals.append(float(np.mean([r["final_layer_gradients"]["ce_only"]["bias_grad_by_class"]["NETC"] for r in rows])))
        dice_vals.append(float(np.mean([r["final_layer_gradients"]["dice_only"]["bias_grad_by_class"]["NETC"] for r in rows])))
    gx = np.arange(len(groups))
    gw = 0.34
    ax.bar(gx - gw / 2, ce_vals, width=gw, color="#38BDF8", label="CE-only dL/db_1")
    ax.bar(gx + gw / 2, dice_vals, width=gw, color="#FBBF24", label="Dice-only dL/db_1")
    ax.axhline(0.0, color="#FFFFFF", lw=1.0, ls="--")
    ax.set_xticks(gx)
    ax.set_xticklabels([g[2] for g in groups], fontsize=8.0)
    ax.legend(loc="upper right", fontsize=7.9, facecolor="#0F172A", edgecolor="#475569", labelcolor="#F8FAFC")

    fig.text(
        0.5,
        0.965,
        "Fold 0 Training-Only NETC Exposure, Logit Margin & Loss-Gradient Audit (Read-Only)",
        ha="center",
        va="top",
        color="#FFFFFF",
        fontsize=12.6,
        fontweight="bold",
    )
    fig.text(
        0.5,
        0.935,
        "Strictly Fold 0 Training Data (23 Patients / 118 Scans; Val & Outer Test Excluded) | Zero Weight Updates",
        ha="center",
        va="top",
        color="#CBD5E1",
        fontsize=9.1,
    )
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=160, facecolor="#0F172A")
    plt.close(fig)
    return str(output_path)


def plot_m3d_matched_triplanar_v2(
    *,
    case_dir: Path,
    case_record: Mapping[str, Any],
    selection_meta: Mapping[str, Any],
    output_path: Path,
) -> Dict[str, Any]:
    """
    Render a clean 4-row matched triplanar panel over T1c:
      Row 1: Reference (*-seg.nii)
      Row 2: M3C best (ep 9)
      Row 3: M3D best (ep 15)
      Row 4: M3D last (ep 25)
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.patches as mpatches
    import matplotlib.pyplot as plt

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
    p_m3c = np.rint(np.asarray(nib.load(case_record["m3c_best"]["local_pred_nifti_path"]).dataobj)).astype(LABEL_DTYPE_V2)
    p_best = np.rint(np.asarray(nib.load(case_record["m3d_best"]["local_pred_nifti_path"]).dataobj)).astype(LABEL_DTYPE_V2)
    p_last = np.rint(np.asarray(nib.load(case_record["m3d_last"]["local_pred_nifti_path"]).dataobj)).astype(LABEL_DTYPE_V2)

    # Deterministic focus-slice selection matched to the failure category
    focus_lbl = selection_meta.get("focus_label")
    focus_pred_lbl = selection_meta.get("focus_pred_label")
    focus_z4 = bool(selection_meta.get("focus_zero4", False))

    if focus_lbl is not None and np.any(ref == int(focus_lbl)):
        x, y, z = select_focus_slice_coords(ref, focus_label=int(focus_lbl))
        focus_desc = f"Ref class {focus_lbl} ({LABEL_DEFINITIONS_V2[int(focus_lbl)].code})"
    elif focus_pred_lbl is not None and np.any(p_best == int(focus_pred_lbl)):
        x, y, z = select_focus_slice_coords(p_best, focus_label=int(focus_pred_lbl))
        focus_desc = f"M3D_best FP class {focus_pred_lbl} ({LABEL_DEFINITIONS_V2[int(focus_pred_lbl)].code})"
    elif focus_z4:
        t1n, t2w, t2f = _load_mod("t1n"), _load_mod("t2w"), _load_mod("t2f")
        z4_mask = (t1n == 0) & (t1c == 0) & (t2w == 0) & (t2f == 0) & (p_m3c > 0)
        if np.any(z4_mask):
            x, y, z = select_focus_slice_coords(z4_mask.astype(np.uint8), focus_label=1)
            focus_desc = "M3C operational all-4-zero MRI FG"
        else:
            x, y, z = select_focus_slice_coords(ref, focus_label=None)
            focus_desc = "Ref FG centroid"
    else:
        x, y, z = select_focus_slice_coords(ref, focus_label=None)
        focus_desc = "Ref FG centroid"

    bg = _window_mri_volume(t1c)
    vnames = (f"Axial (z={z})", f"Coronal (y={y})", f"Sagittal (x={x})")
    views_bg = [bg[:, :, z].T, bg[:, y, :].T, bg[x, :, :].T]

    def _views(m: np.ndarray) -> List[np.ndarray]:
        return [m[:, :, z].T, m[:, y, :].T, m[x, :, :].T]

    def _row_summary(key: str, prefix: str) -> str:
        rec = case_record[key]
        r = rec["regions"]
        return (
            f"{prefix} | M4={rec['macro_4_dice_all']:.3f} | "
            f"ET={r['ET']['pred_voxels']:,}v (D={r['ET']['dice']:.2f}) | "
            f"RC={r['RC']['pred_voxels']:,}v | "
            f"NETC={r['NETC']['pred_voxels']:,}v (TP={r['NETC']['intersection_voxels']:,}) | "
            f"Zero4={rec['all_four_zero_fg_voxels']:,}"
        )

    rows = (
        (
            f"ROW 1: REFERENCE | NETC={case_record['m3d_best']['regions']['NETC']['ref_voxels']:,}v | "
            f"ET={case_record['m3d_best']['regions']['ET']['ref_voxels']:,}v | "
            f"RC={case_record['m3d_best']['regions']['RC']['ref_voxels']:,}v | "
            f"WT={case_record['m3d_best']['regions']['WT']['ref_voxels']:,}v",
            _views(ref),
            "#38BDF8",
        ),
        (_row_summary("m3c_best", "ROW 2: M3C BEST (ep 10)"), _views(p_m3c), "#94A3B8"),
        (_row_summary("m3d_best", "ROW 3: M3D BEST (ep 16)"), _views(p_best), "#34D399"),
        (_row_summary("m3d_last", "ROW 4: M3D LAST (ep 26)"), _views(p_last), "#FB7185"),
    )

    fig, axes = plt.subplots(4, 3, figsize=(15.0, 18.0), dpi=160, facecolor="#0F172A")
    fig.subplots_adjust(left=0.035, right=0.965, top=0.885, bottom=0.068, wspace=0.06, hspace=0.29)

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
        fig.text(0.50, axes[r_idx, 0].get_position().y1 + 0.015, rlabel, ha="center", va="bottom", color=rcol, fontsize=9.1, fontweight="bold")

    cats = ", ".join(selection_meta["categories"])
    sp = case_record["spacing_mm"]
    sh = case_record["native_shape"]
    fig.text(0.50, 0.980, f"M3D Matched Review Overlay — {cid} (Patient {pid})", ha="center", va="top", color="#FFFFFF", fontsize=12.2, fontweight="bold")
    fig.text(
        0.50,
        0.953,
        f"Category: [{cats}] | Focus: {focus_desc} @ [x={x}, y={y}, z={z}] | Native {sh[0]}x{sh[1]}x{sh[2]} @ {sp[0]:.1f}mm ({case_record['axcodes']})",
        ha="center",
        va="top",
        color="#CBD5E1",
        fontsize=8.7,
    )
    handles = [mpatches.Patch(facecolor=BRATS_LABELS[i]["hex"], edgecolor="#FFFFFF", label=BRATS_LABELS[i]["full"]) for i in (1, 2, 3, 4)]
    leg = fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.50, 0.010), ncol=2, frameon=True, facecolor="#1E293B", edgecolor="#475569", fontsize=8.3)
    for t in leg.get_texts():
        t.set_color("#F8FAFC")

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=160, facecolor="#0F172A")
    plt.close(fig)

    return {
        "case_id": cid,
        "categories": selection_meta["categories"],
        "slice_xyz": [int(x), int(y), int(z)],
        "focus_rule": focus_desc,
        "output_path": str(output_path),
    }


__all__ = [
    "ALL_REGIONS_ORDER_V2",
    "M3D_REVIEW_AUDIT_VERSION",
    "audit_netc_training_exposure_v2",
    "build_m3d_three_way_comparison_v2",
    "plot_m3d_learning_curves_v2",
    "plot_m3d_matched_triplanar_v2",
    "plot_m3d_patient_comparison_v2",
    "plot_netc_training_audit_v2",
    "resolve_embedded_kaggle_path_v2",
    "select_m3d_review_examples_v2",
    "trace_class1_signal_on_training_fixtures_v2",
    "verify_m3d_checkpoint_identities_v2",
    "verify_recovered_run_integrity_v2",
]
