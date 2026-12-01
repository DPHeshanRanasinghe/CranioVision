"""
CranioVision — Focused Milestone 3F vs. Milestone 3E Results Review Helpers
(Read-Only, Reusing M3E Review Helpers, Saved Reports, and Saved Predictions).

Strictly read-only:
  - Zero training, zero validation inference reruns, zero threshold tuning,
    zero prediction masking, and outer-test predictions remain strictly locked.
  - Reuses shared verification, diagnostic indexing, patient plotting, and
    matched 4-row triplanar overlay helpers from ``m3e_results_review_v2``,
    plus ``verify_recovered_run_integrity_v2`` and ``build_m3f_vs_m3e_comparison_v2``.
  - Preserves checkpoint selection: M3E ``best.pt`` (ep 16) and M3F ``best.pt``
    (ep 12) remain the primary compared checkpoints under the predeclared
    ``primary_macro_4.dice_all.patient_averaged.mean`` rule, with ``last.pt``
    checkpoints (M3E ep 26, M3F ep 22) reported separately.
  - Framing guardrail: single-seed Fold 0 development evidence only — does NOT
    prove CE weight 5 is universally optimal, keeps M3E as the current
    development reference, and proposes no further CE weight increase.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional

import numpy as np

from ..data.preprocessing_v2 import load_verified_manifest_v2
from ..training.norm_ablation_v2 import build_m3f_vs_m3e_comparison_v2
from .m3d_review_and_netc_audit_v2 import verify_recovered_run_integrity_v2
from .m3e_results_review_v2 import (
    _index_paired_run_diagnostics_v2,
    _inspect_recovered_run_identity_v2,
    _plot_matched_4row_triplanar_v2,
    _plot_paired_patient_comparison_v2,
)

M3F_RESULTS_REVIEW_VERSION = "cranovision_m3f_results_review_v2.0.0"


def verify_m3f_and_m3e_review_inputs_v2(
    *,
    m3e_run_dir: Path,
    m3e_dv_path: Path,
    m3f_run_dir: Path,
    m3f_dv_path: Path,
    manifest_path: Path,
    initial_comparison_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """Verify M3E & M3F recovery SHA-256 hashes, checkpoint identities, and outer-test lock."""
    m3e_int = verify_recovered_run_integrity_v2(m3e_dv_path, run_dir=m3e_run_dir, label="M3E")
    m3f_int = verify_recovered_run_integrity_v2(m3f_dv_path, run_dir=m3f_run_dir, label="M3F")

    m3f_dv_raw = json.loads(Path(m3f_dv_path).read_text(encoding="utf-8"))
    assert m3f_dv_raw.get("sampling_hashes_matched_first_23") is True
    for ck_key in ("best", "last"):
        ck_ver = m3f_dv_raw["checkpoint_prediction_verification"][ck_key]
        assert ck_ver["finite_weights"] is True
        assert int(ck_ver["native_geometry_checks"]) == 41

    manifest = load_verified_manifest_v2(manifest_path)
    f0 = manifest["folds"][0]
    assert len(f0["val_patients"]) == 8 and len(f0["val_cases"]) == 41

    m3e_id = _inspect_recovered_run_identity_v2(Path(m3e_run_dir), expected_ce_weights=[1.0, 5.0, 1.0, 1.0, 1.0])
    m3f_id = _inspect_recovered_run_identity_v2(Path(m3f_run_dir), expected_ce_weights=[1.0, 10.0, 1.0, 1.0, 1.0])
    assert m3e_id["manifest_structure_sha256"] == m3f_id["manifest_structure_sha256"]
    assert m3f_dv_raw.get("training_commit") == m3f_id["training_commit"]

    initial_comp_checked = False
    if initial_comparison_path is not None and Path(initial_comparison_path).is_file():
        ic = json.loads(Path(initial_comparison_path).read_text(encoding="utf-8"))
        assert abs(float(ic["best_checkpoint"]["macro4_all"][0]) - m3e_id["best_selection_score"]) < 1e-10
        assert abs(float(ic["best_checkpoint"]["macro4_all"][1]) - m3f_id["best_selection_score"]) < 1e-10
        assert abs(float(ic["final_epoch_checkpoint"]["macro4_all"][0]) - m3e_id["last_selection_score"]) < 1e-10
        assert abs(float(ic["final_epoch_checkpoint"]["macro4_all"][1]) - m3f_id["last_selection_score"]) < 1e-10
        initial_comp_checked = True

    return {
        "review_version": M3F_RESULTS_REVIEW_VERSION,
        "integrity": {"m3e": m3e_int, "m3f": m3f_int},
        "identities": {"m3e": m3e_id, "m3f": m3f_id},
        "m3f_sampling_hashes_matched_first_23": bool(m3f_dv_raw["sampling_hashes_matched_first_23"]),
        "initial_comparison_verified": initial_comp_checked,
        "all_checks_passed": True,
    }


def compute_netc_fp_and_dice_decomposition_v2(
    scan_index: Mapping[str, Mapping[str, Any]],
) -> Dict[str, Any]:
    """
    Decompose NETC performance into:
      1. Overprediction within NETC-present scans (ref > 0, 17 scans): directly
         depresses present-reference NETC Dice via the FP term in
         Dice = 2*TP / (2*TP + FP + FN).
      2. False positives on NETC-absent scans (ref == 0, 24 scans): excluded
         from present-reference Dice, but drives empty-reference specificity
         loss and all-state Dice flips (1.0 -> 0.0).
    """
    scans = [scan_index[cid] for cid in sorted(scan_index)]
    ckpt_keys = ("m3e_best", "m3e_last", "m3f_best", "m3f_last")
    by_ckpt: Dict[str, Any] = {}

    for key in ckpt_keys:
        pres_rows: List[Dict[str, Any]] = []
        abs_fp_rows: List[Dict[str, Any]] = []
        n_overlap = 0
        n_disjoint = 0
        n_missed_empty = 0
        pres_ref = pres_pred = pres_tp = pres_fp = pres_fn = 0
        abs_total = abs_fp_scans = abs_fp_vox = 0
        pres_dices: List[float] = []

        for s in scans:
            r = s[key]["regions"]["NETC"]
            ref_v = int(r["ref_voxels"])
            pred_v = int(r["pred_voxels"])
            tp_v = int(r["intersection_voxels"])
            fp_v = int(r["fp_voxels"])
            fn_v = int(r["fn_voxels"])
            dice_v = float(r["dice"])

            if ref_v > 0:
                pres_ref += ref_v
                pres_pred += pred_v
                pres_tp += tp_v
                pres_fp += fp_v
                pres_fn += fn_v
                pres_dices.append(dice_v)
                if tp_v > 0:
                    n_overlap += 1
                elif pred_v > 0:
                    n_disjoint += 1
                else:
                    n_missed_empty += 1
                pres_rows.append(
                    {
                        "case_id": s["case_id"],
                        "patient_id": s["patient_id"],
                        "ref_voxels": ref_v,
                        "pred_voxels": pred_v,
                        "tp_voxels": tp_v,
                        "within_scan_fp_voxels": fp_v,
                        "fn_voxels": fn_v,
                        "dice": round(dice_v, 6),
                        "voxel_precision": round(tp_v / pred_v, 6) if pred_v > 0 else None,
                    }
                )
            else:
                abs_total += 1
                if pred_v > 0:
                    abs_fp_scans += 1
                    abs_fp_vox += pred_v
                    abs_fp_rows.append(
                        {
                            "case_id": s["case_id"],
                            "patient_id": s["patient_id"],
                            "absent_scan_fp_voxels": pred_v,
                            "all_four_zero_fg_voxels": int(s[key]["all_four_zero_fg_voxels"]),
                        }
                    )

        total_all_fp = pres_fp + abs_fp_vox
        by_ckpt[key] = {
            "present_ref_scans": {
                "n_scans": len(pres_rows),
                "n_nonzero_overlap_scans": n_overlap,
                "n_disjoint_both_present_scans": n_disjoint,
                "n_missed_empty_pred_scans": n_missed_empty,
                "mean_present_ref_dice": round(float(np.mean(pres_dices)), 6) if pres_dices else 0.0,
                "total_ref_voxels": pres_ref,
                "total_pred_voxels": pres_pred,
                "total_tp_voxels": pres_tp,
                "total_within_scan_fp_voxels": pres_fp,
                "total_fn_voxels": pres_fn,
                "aggregate_voxel_precision": round(pres_tp / pres_pred, 6) if pres_pred > 0 else 0.0,
                "aggregate_voxel_recall": round(pres_tp / pres_ref, 6) if pres_ref > 0 else 0.0,
                "per_scan": pres_rows,
            },
            "absent_ref_scans": {
                "n_scans": abs_total,
                "n_empty_ref_fp_scans": abs_fp_scans,
                "empty_ref_specificity": round((abs_total - abs_fp_scans) / abs_total, 6) if abs_total > 0 else 1.0,
                "total_absent_scan_fp_voxels": abs_fp_vox,
                "fp_scans": sorted(abs_fp_rows, key=lambda x: (-x["absent_scan_fp_voxels"], x["case_id"])),
            },
            "fp_source_split": {
                "total_all_scan_fp_voxels": total_all_fp,
                "within_present_scan_fp_voxels": pres_fp,
                "absent_scan_fp_voxels": abs_fp_vox,
                "within_present_scan_fp_share": round(pres_fp / total_all_fp, 6) if total_all_fp > 0 else 0.0,
                "absent_scan_fp_share": round(abs_fp_vox / total_all_fp, 6) if total_all_fp > 0 else 0.0,
            },
        }

    # Per-scan M3F-best vs M3E-best comparison on NETC-present scans
    present_comparison: List[Dict[str, Any]] = []
    newly_overlapped: List[str] = []
    overpred_dice_regressions: List[str] = []
    for s in scans:
        re = s["m3e_best"]["regions"]["NETC"]
        if int(re["ref_voxels"]) == 0:
            continue
        rf = s["m3f_best"]["regions"]["NETC"]
        rfl = s["m3f_last"]["regions"]["NETC"]
        d_dice = float(rf["dice"]) - float(re["dice"])
        d_fp = int(rf["fp_voxels"]) - int(re["fp_voxels"])
        if int(re["intersection_voxels"]) == 0 and int(rf["intersection_voxels"]) > 0:
            newly_overlapped.append(s["case_id"])
        if int(re["intersection_voxels"]) > 0 and d_dice < 0 and d_fp > 0:
            overpred_dice_regressions.append(s["case_id"])
        present_comparison.append(
            {
                "case_id": s["case_id"],
                "patient_id": s["patient_id"],
                "ref_voxels": int(re["ref_voxels"]),
                "m3e_best_pred": int(re["pred_voxels"]),
                "m3e_best_tp": int(re["intersection_voxels"]),
                "m3e_best_within_fp": int(re["fp_voxels"]),
                "m3e_best_dice": round(float(re["dice"]), 6),
                "m3f_best_pred": int(rf["pred_voxels"]),
                "m3f_best_tp": int(rf["intersection_voxels"]),
                "m3f_best_within_fp": int(rf["fp_voxels"]),
                "m3f_best_dice": round(float(rf["dice"]), 6),
                "m3f_last_pred": int(rfl["pred_voxels"]),
                "m3f_last_tp": int(rfl["intersection_voxels"]),
                "m3f_last_within_fp": int(rfl["fp_voxels"]),
                "m3f_last_dice": round(float(rfl["dice"]), 6),
                "delta_dice_m3f_best_minus_m3e_best": round(d_dice, 6),
                "delta_within_fp_m3f_best_minus_m3e_best": d_fp,
            }
        )

    eb_pres = by_ckpt["m3e_best"]["present_ref_scans"]
    fb_pres = by_ckpt["m3f_best"]["present_ref_scans"]
    fb_abs = by_ckpt["m3f_best"]["absent_ref_scans"]
    eb_abs = by_ckpt["m3e_best"]["absent_ref_scans"]

    return {
        "by_checkpoint": by_ckpt,
        "present_ref_scan_comparison": present_comparison,
        "newly_overlapped_in_m3f_best": newly_overlapped,
        "overpredicted_dice_regressions_in_m3f_best": overpred_dice_regressions,
        "mechanism_summary": (
            f"In best.pt, M3F increased NETC-present scans with nonzero overlap from "
            f"{eb_pres['n_nonzero_overlap_scans']}/{eb_pres['n_scans']} to "
            f"{fb_pres['n_nonzero_overlap_scans']}/{fb_pres['n_scans']} "
            f"(TP {eb_pres['total_tp_voxels']:,} -> {fb_pres['total_tp_voxels']:,}), "
            f"yet mean present-reference NETC Dice dropped from {eb_pres['mean_present_ref_dice']:.4f} "
            f"to {fb_pres['mean_present_ref_dice']:.4f}. The cause is severe overprediction INSIDE "
            f"NETC-present scans: predicted NETC voxels grew {eb_pres['total_pred_voxels']:,} -> "
            f"{fb_pres['total_pred_voxels']:,} and within-scan FP jumped "
            f"{eb_pres['total_within_scan_fp_voxels']:,} -> {fb_pres['total_within_scan_fp_voxels']:,} "
            f"(aggregate voxel precision {eb_pres['aggregate_voxel_precision']:.1%} -> "
            f"{fb_pres['aggregate_voxel_precision']:.1%}), eroding Dice on already-detected scans "
            f"({', '.join(overpred_dice_regressions)}) by more than the newly overlapped scans "
            f"({', '.join(newly_overlapped)}) contributed. Separately, NETC-absent-scan false positives "
            f"(ref == 0; outside present-reference Dice) surged from {eb_abs['total_absent_scan_fp_voxels']:,} "
            f"({eb_abs['n_empty_ref_fp_scans']}/{eb_abs['n_scans']} scans) to "
            f"{fb_abs['total_absent_scan_fp_voxels']:,} ({fb_abs['n_empty_ref_fp_scans']}/{fb_abs['n_scans']} scans)."
        ),
    }


def build_m3f_vs_m3e_review_summary_v2(
    *,
    m3e_run_dir: Path,
    m3f_run_dir: Path,
    manifest_path: Path,
) -> Dict[str, Any]:
    """
    Build structured M3F-vs-M3E review data directly from saved diagnostics
    and locally resolved native prediction NIfTIs (41 scans x 4 checkpoints).
    """
    m3e_run_dir = Path(m3e_run_dir)
    m3f_run_dir = Path(m3f_run_dir)
    manifest = load_verified_manifest_v2(manifest_path)
    fold0_val = set(manifest["folds"][0]["val_cases"])
    fold0_test = set(manifest["folds"][0]["test_cases"])

    m3e_diag = json.loads((m3e_run_dir / "m3e_instancenorm_cew5_50ep_diagnostics.json").read_text(encoding="utf-8"))
    m3f_diag = json.loads((m3f_run_dir / "m3f_instancenorm_cew10_50ep_diagnostics.json").read_text(encoding="utf-8"))
    m3e_hist = json.loads((m3e_run_dir / "epoch_history.json").read_text(encoding="utf-8"))["history"]
    m3f_hist = json.loads((m3f_run_dir / "epoch_history.json").read_text(encoding="utf-8"))["history"]

    structured_comp = build_m3f_vs_m3e_comparison_v2(m3e_diag, m3f_diag)

    specs = (
        (
            "m3e_best",
            "M3E best (NETC CE x5, ep 16)",
            m3e_diag["best_checkpoint"],
            m3e_diag["best_case_diagnostics"],
            m3e_diag["best_all_four_zero_per_scan"],
            m3e_run_dir,
            "m3e_fold0_instancenorm_cew5_50ep",
        ),
        (
            "m3e_last",
            "M3E last (NETC CE x5, ep 26)",
            m3e_diag["final_epoch_checkpoint"],
            m3e_diag["final_case_diagnostics"],
            m3e_diag["final_all_four_zero_per_scan"],
            m3e_run_dir,
            "m3e_fold0_instancenorm_cew5_50ep",
        ),
        (
            "m3f_best",
            "M3F best (NETC CE x10, ep 12)",
            m3f_diag["best_checkpoint"],
            m3f_diag["best_case_diagnostics"],
            m3f_diag["best_all_four_zero_per_scan"],
            m3f_run_dir,
            "m3f_fold0_instancenorm_cew10_50ep",
        ),
        (
            "m3f_last",
            "M3F last (NETC CE x10, ep 22)",
            m3f_diag["final_epoch_checkpoint"],
            m3f_diag["final_case_diagnostics"],
            m3f_diag["final_all_four_zero_per_scan"],
            m3f_run_dir,
            "m3f_fold0_instancenorm_cew10_50ep",
        ),
    )

    scan_index, patient_rows, resolved_count = _index_paired_run_diagnostics_v2(
        specs=specs,
        fold0_val=fold0_val,
        fold0_test=fold0_test,
        baseline_best_key="m3e_best",
        candidate_best_key="m3f_best",
        candidate_last_key="m3f_last",
        delta_all_key="delta_m3f_best_minus_m3e_best_all",
        delta_pres_key="delta_m3f_best_minus_m3e_best_pres",
        delta_last_vs_best_key="delta_m3f_last_minus_m3f_best_all",
    )

    netc_decomp = compute_netc_fp_and_dice_decomposition_v2(scan_index)

    return {
        "review_version": M3F_RESULTS_REVIEW_VERSION,
        "outer_test_locked": True,
        "checkpoint_selection_preserved": True,
        "evidence_scope": (
            "Single-seed Fold 0 inner-validation development evidence only; "
            "does NOT prove CE weight 5 is universally optimal."
        ),
        "current_development_reference": "M3E (m3e_fold0_instancenorm_cew5_50ep, ce_class_weights=(1,5,1,1,1))",
        "further_weight_increase_proposed": False,
        "resolved_local_pred_niftis_verified": resolved_count,
        "structured_comparison": structured_comp,
        "histories": {"m3e": m3e_hist, "m3f": m3f_hist},
        "m3e_diagnostics_summary": {
            "best": m3e_diag["best_checkpoint"],
            "last": m3e_diag["final_epoch_checkpoint"],
        },
        "m3f_diagnostics_summary": {
            "best": m3f_diag["best_checkpoint"],
            "last": m3f_diag["final_epoch_checkpoint"],
        },
        "patient_comparison": patient_rows,
        "netc_decomposition": netc_decomp,
        "scan_index": scan_index,
    }


def select_m3f_review_examples_v2(review: Mapping[str, Any]) -> Dict[str, Any]:
    """
    Deterministically select 3 Fold 0 inner-validation overlay cases for M3F vs. M3E:
      1. ``additional_netc_recovery``: highest M3F best NETC Dice among
         NETC-present scans that gained nonzero spatial overlap beyond M3E best
         (``m3e_best TP == 0`` and ``m3f_best TP > 0``; tie-break: M3F best TP
         desc, case_id asc).
      2. ``largest_netc_empty_ref_fp``: largest M3F best NETC FP voxels among
         NETC-absent (``ref == 0``) scans (tie-break: case_id asc).
      3. ``largest_patient_regression``: worst-delta scan (``M3F best - M3E best``
         Macro-4 All) within the patient having the most negative patient-level
         ``M3F best - M3E best`` Macro-4 All delta (tie-break: patient_id asc,
         case_id asc).
    """
    scans = list(review["scan_index"].values())
    patients = list(review["patient_comparison"])

    # 1. Additional NETC recovery beyond M3E best
    newly_recovered = [
        s
        for s in scans
        if s["m3f_best"]["regions"]["NETC"]["ref_voxels"] > 0
        and s["m3e_best"]["regions"]["NETC"]["intersection_voxels"] == 0
        and s["m3f_best"]["regions"]["NETC"]["intersection_voxels"] > 0
    ]
    if not newly_recovered:
        raise ValueError("No additional NETC recovery scans (M3E TP==0 -> M3F TP>0) found.")
    ex_recovery = sorted(
        newly_recovered,
        key=lambda s: (
            -s["m3f_best"]["regions"]["NETC"]["dice"],
            -s["m3f_best"]["regions"]["NETC"]["intersection_voxels"],
            s["case_id"],
        ),
    )[0]

    # 2. Largest NETC empty-reference false positive
    netc_absent = [s for s in scans if s["m3f_best"]["regions"]["NETC"]["ref_voxels"] == 0]
    ex_netc_fp = sorted(
        netc_absent,
        key=lambda s: (-s["m3f_best"]["regions"]["NETC"]["pred_voxels"], s["case_id"]),
    )[0]

    # 3. Largest patient-level regression (worst scan inside worst-delta patient)
    worst_pt = sorted(
        patients,
        key=lambda p: (p["delta_m3f_best_minus_m3e_best_all"], p["patient_id"]),
    )[0]
    pt_scans = [s for s in scans if s["patient_id"] == worst_pt["patient_id"]]
    ex_pt_reg = sorted(
        pt_scans,
        key=lambda s: (
            s["m3f_best"]["macro_4_dice_all"] - s["m3e_best"]["macro_4_dice_all"],
            s["case_id"],
        ),
    )[0]

    def _netc_r(scan: Mapping[str, Any], key: str) -> Mapping[str, Any]:
        return scan[key]["regions"]["NETC"]

    selections = [
        {
            "category": "additional_netc_recovery",
            "case_id": ex_recovery["case_id"],
            "patient_id": ex_recovery["patient_id"],
            "focus_label": 1,
            "focus_pred_label": None,
            "selection_rule": (
                "Highest M3F best NETC Dice among NETC-present scans with M3E best TP == 0 "
                "and M3F best TP > 0 (tie-break: M3F best TP desc, case_id asc)."
            ),
            "plain_language_summary": (
                f"Reference has {_netc_r(ex_recovery, 'm3f_best')['ref_voxels']:,} NETC voxels. "
                f"M3E best missed it completely (0 pred, 0 TP); M3F best established "
                f"{_netc_r(ex_recovery, 'm3f_best')['intersection_voxels']:,} TP voxels out of "
                f"{_netc_r(ex_recovery, 'm3f_best')['pred_voxels']:,} pred "
                f"(Dice {_netc_r(ex_recovery, 'm3f_best')['dice']:.3f}), growing to "
                f"{_netc_r(ex_recovery, 'm3f_last')['intersection_voxels']:,} TP "
                f"(Dice {_netc_r(ex_recovery, 'm3f_last')['dice']:.3f}) in M3F last."
            ),
        },
        {
            "category": "largest_netc_empty_ref_fp",
            "case_id": ex_netc_fp["case_id"],
            "patient_id": ex_netc_fp["patient_id"],
            "focus_label": None,
            "focus_pred_label": 1,
            "selection_rule": (
                "Largest M3F best NETC FP voxels among NETC-absent (ref == 0) validation scans "
                "(tie-break: case_id asc)."
            ),
            "plain_language_summary": (
                f"Reference has 0 NETC voxels. M3E best predicted "
                f"{_netc_r(ex_netc_fp, 'm3e_best')['pred_voxels']:,} NETC FP voxels, whereas "
                f"M3F best surged to {_netc_r(ex_netc_fp, 'm3f_best')['pred_voxels']:,} NETC FP voxels "
                f"(with {ex_netc_fp['m3f_best']['all_four_zero_fg_voxels']:,} all-four-zero background FG voxels), "
                f"contracting to {_netc_r(ex_netc_fp, 'm3f_last')['pred_voxels']:,} NETC FP in M3F last."
            ),
        },
        {
            "category": "largest_patient_regression",
            "case_id": ex_pt_reg["case_id"],
            "patient_id": ex_pt_reg["patient_id"],
            "focus_label": None,
            "focus_pred_label": None,
            "selection_rule": (
                f"Worst-delta scan inside the patient with the most negative M3F best - M3E best "
                f"Macro-4 All-State delta ({worst_pt['patient_id']}: {worst_pt['delta_m3f_best_minus_m3e_best_all']:+.4f})."
            ),
            "plain_language_summary": (
                f"Patient {worst_pt['patient_id']} had the largest patient-level regression "
                f"({worst_pt['delta_m3f_best_minus_m3e_best_all']:+.4f} Macro-4 All); on this scan "
                f"Macro-4 All dropped from {ex_pt_reg['m3e_best']['macro_4_dice_all']:.3f} (M3E best) "
                f"to {ex_pt_reg['m3f_best']['macro_4_dice_all']:.3f} (M3F best) and "
                f"{ex_pt_reg['m3f_last']['macro_4_dice_all']:.3f} (M3F last) due to "
                f"{ex_pt_reg['m3f_best']['regions']['ET']['pred_voxels']} empty-ref ET FP voxels "
                f"(flipping both ET and TC from 1.0 to 0.0) plus RC overprediction."
            ),
        },
    ]

    return {
        "n_selected": len(selections),
        "worst_patient_id": worst_pt["patient_id"],
        "worst_patient_delta_all": worst_pt["delta_m3f_best_minus_m3e_best_all"],
        "examples": selections,
    }


def plot_m3f_patient_comparison_v2(review: Mapping[str, Any], *, output_path: Path) -> str:
    """Clean 2-panel patient-level Macro-4 bar chart (M3E best, M3F best, M3F last)."""
    return _plot_paired_patient_comparison_v2(
        review,
        output_path=output_path,
        baseline_best_key="m3e_best",
        candidate_best_key="m3f_best",
        candidate_last_key="m3f_last",
        baseline_best_label="M3E best (NETC CE x5, ep 17)",
        candidate_best_label="M3F best (NETC CE x10, ep 13)",
        candidate_last_label="M3F last (NETC CE x10, ep 23)",
        title_text="Milestone 3F vs. M3E — Fold 0 Patient-Level Macro-4 Comparison (Annotations: M3F Best - M3E Best)",
        colors=("#34D399", "#F43F5E", "#F59E0B"),
    )


def plot_m3f_netc_fp_and_dice_decomposition_v2(review: Mapping[str, Any], *, output_path: Path) -> str:
    """
    2-panel diagnostic figure explaining why more overlapped NETC scans coexist
    with lower present-ref Dice in M3F best, separating within-scan overprediction
    (NETC-present scans) from NETC-absent-scan false positives.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    decomp = review["netc_decomposition"]
    active_pres = [
        r
        for r in decomp["present_ref_scan_comparison"]
        if r["m3e_best_pred"] > 0 or r["m3f_best_pred"] > 0
    ]
    # Order by M3F-best minus M3E-best Dice delta (regressions left, gains right)
    active_pres = sorted(active_pres, key=lambda r: (r["delta_dice_m3f_best_minus_m3e_best"], r["case_id"]))

    fig, axes = plt.subplots(1, 2, figsize=(16.0, 6.4), dpi=160, facecolor="#0F172A")
    fig.subplots_adjust(left=0.055, right=0.975, top=0.80, bottom=0.22, wspace=0.20)

    # Panel A: Per-scan NETC Dice on active NETC-present scans
    ax = axes[0]
    ax.set_facecolor("#1E293B")
    x = np.arange(len(active_pres))
    w = 0.26
    d_eb = [r["m3e_best_dice"] for r in active_pres]
    d_fb = [r["m3f_best_dice"] for r in active_pres]
    d_fl = [r["m3f_last_dice"] for r in active_pres]
    ax.bar(x - w, d_eb, width=w, color="#34D399", label="M3E best (CE x5)")
    ax.bar(x, d_fb, width=w, color="#F43F5E", label="M3F best (CE x10)")
    ax.bar(x + w, d_fl, width=w, color="#F59E0B", label="M3F last (CE x10)")
    for i, r in enumerate(active_pres):
        top = max(d_eb[i], d_fb[i], d_fl[i])
        delta = r["delta_dice_m3f_best_minus_m3e_best"]
        col = "#34D399" if delta > 0 else ("#FB7185" if delta < 0 else "#94A3B8")
        ax.text(x[i], top + 0.015, f"{delta:+.2f}", ha="center", va="bottom", color=col, fontsize=7.0, fontweight="bold")
    xlabels = [
        f"{r['case_id'].replace('BraTS-GLI-', '')}\n({r['m3e_best_pred']}->{r['m3f_best_pred']}v)"
        for r in active_pres
    ]
    ax.set_xticks(x)
    ax.set_xticklabels(xlabels, rotation=32, ha="right", color="#CBD5E1", fontsize=7.6)
    ax.set_ylabel("Per-Scan NETC Dice", color="#CBD5E1", fontsize=9.0)
    ax.set_ylim(0.0, 0.54)
    ax.set_title("A. Active NETC-Present Scans: Dice vs. Pred Volume (M3E -> M3F best)", color="#F8FAFC", fontsize=9.8, fontweight="bold", pad=8)
    ax.tick_params(colors="#CBD5E1", labelsize=8.2)
    ax.grid(True, axis="y", color="#334155", alpha=0.55, linewidth=0.7)
    leg_a = ax.legend(loc="upper left", frameon=True, facecolor="#0F172A", edgecolor="#475569", fontsize=8.0)
    for t in leg_a.get_texts():
        t.set_color("#F8FAFC")
    for sp in ax.spines.values():
        sp.set_edgecolor("#475569")

    # Panel B: NETC Voxel Source Decomposition (TP vs Within-Scan FP vs Absent-Scan FP)
    ax2 = axes[1]
    ax2.set_facecolor("#1E293B")
    ck_order = [
        ("m3e_best", "M3E best\n(CE x5, ep 17)"),
        ("m3f_best", "M3F best\n(CE x10, ep 13)"),
        ("m3f_last", "M3F last\n(CE x10, ep 23)"),
    ]
    bx = np.arange(len(ck_order))
    bw = 0.25
    tps = [decomp["by_checkpoint"][k]["present_ref_scans"]["total_tp_voxels"] for k, _ in ck_order]
    within_fps = [decomp["by_checkpoint"][k]["present_ref_scans"]["total_within_scan_fp_voxels"] for k, _ in ck_order]
    absent_fps = [decomp["by_checkpoint"][k]["absent_ref_scans"]["total_absent_scan_fp_voxels"] for k, _ in ck_order]

    ax2.bar(bx - bw, tps, width=bw, color="#38BDF8", label="TP (NETC-present scans)")
    ax2.bar(bx, within_fps, width=bw, color="#FB7185", label="Within-scan FP (NETC-present overpred)")
    ax2.bar(bx + bw, absent_fps, width=bw, color="#A78BFA", label="Absent-scan FP (NETC ref == 0)")

    for i in range(len(ck_order)):
        ax2.text(bx[i] - bw, tps[i] + 350, f"{tps[i]:,}", ha="center", va="bottom", color="#38BDF8", fontsize=7.6, fontweight="bold")
        ax2.text(bx[i], within_fps[i] + 350, f"{within_fps[i]:,}", ha="center", va="bottom", color="#FB7185", fontsize=7.6, fontweight="bold")
        ax2.text(bx[i] + bw, absent_fps[i] + 350, f"{absent_fps[i]:,}", ha="center", va="bottom", color="#C4B5FD", fontsize=7.6, fontweight="bold")

    ax2.set_xticks(bx)
    ax2.set_xticklabels([lbl for _, lbl in ck_order], color="#CBD5E1", fontsize=8.5)
    ax2.set_ylabel("Total Voxels Across Fold 0 Val (41 Scans)", color="#CBD5E1", fontsize=9.0)
    ax2.set_ylim(0, max(within_fps + absent_fps) * 1.18)
    ax2.set_title("B. NETC Voxel Split: TP vs. Within-Scan FP vs. Absent-Scan FP", color="#F8FAFC", fontsize=9.8, fontweight="bold", pad=8)
    ax2.tick_params(colors="#CBD5E1", labelsize=8.2)
    ax2.grid(True, axis="y", color="#334155", alpha=0.55, linewidth=0.7)
    leg_b = ax2.legend(loc="upper left", frameon=True, facecolor="#0F172A", edgecolor="#475569", fontsize=8.0)
    for t in leg_b.get_texts():
        t.set_color("#F8FAFC")
    for sp in ax2.spines.values():
        sp.set_edgecolor("#475569")

    fig.text(
        0.5,
        0.958,
        "Why More Overlapped NETC Scans Coexist With Lower Present-Ref Dice in M3F (Weight 10)",
        ha="center",
        va="top",
        color="#FFFFFF",
        fontsize=11.8,
        fontweight="bold",
    )
    fig.text(
        0.5,
        0.900,
        "Within-scan FP on NETC-present scans (2,133 -> 12,238v) directly depresses Present-Ref Dice (0.0887 -> 0.0630); Absent-scan FP (546 -> 10,819v) penalizes empty-ref specificity.",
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


def plot_m3f_matched_triplanar_v2(
    *,
    case_dir: Path,
    case_record: Mapping[str, Any],
    example_meta: Mapping[str, Any],
    output_path: Path,
) -> Dict[str, Any]:
    """
    Render matched 4-row native-space triplanar MRI overlay over T1c using
    identical slices, orientation, BraTS-GLI 2024 colors, and legend:
      Row 1: Reference (*-seg.nii)
      Row 2: M3E best (NETC CE x5, ep 17)
      Row 3: M3F best (NETC CE x10, ep 13)
      Row 4: M3F last (NETC CE x10, ep 23)
    """
    return _plot_matched_4row_triplanar_v2(
        case_dir=case_dir,
        case_record=case_record,
        example_meta=example_meta,
        output_path=output_path,
        baseline_best_key="m3e_best",
        candidate_best_key="m3f_best",
        candidate_last_key="m3f_last",
        baseline_row_prefix="ROW 2: M3E BEST (NETC CE x5, ep 17)",
        candidate_best_row_prefix="ROW 3: M3F BEST (NETC CE x10, ep 13)",
        candidate_last_row_prefix="ROW 4: M3F LAST (NETC CE x10, ep 23)",
        header_prefix="M3F vs. M3E",
        focus_pred_label_prefix="M3F_best",
        row_colors=("#38BDF8", "#34D399", "#FB7185", "#F59E0B"),
    )


__all__ = [
    "M3F_RESULTS_REVIEW_VERSION",
    "build_m3f_vs_m3e_review_summary_v2",
    "compute_netc_fp_and_dice_decomposition_v2",
    "plot_m3f_matched_triplanar_v2",
    "plot_m3f_netc_fp_and_dice_decomposition_v2",
    "plot_m3f_patient_comparison_v2",
    "select_m3f_review_examples_v2",
    "verify_m3f_and_m3e_review_inputs_v2",
]
