"""
CranioVision — Focused Milestone 3E vs. Milestone 3D Results Review Helpers
(Read-Only, Reusing Saved Reports and Predictions Only).

Strictly read-only:
  - Zero training, zero validation inference reruns, zero threshold tuning,
    zero prediction masking, and outer-test predictions remain strictly locked.
  - Reuses ``verify_recovered_run_integrity_v2``, ``resolve_embedded_kaggle_path_v2``,
    ``build_m3e_vs_m3d_comparison_v2``, ``plot_m3e_vs_m3d_comparison_curves_v2``,
    and ``dataset_audit_viz``.
  - Never changes checkpoint selection retrospectively: M3E ``best.pt`` (ep 16)
    and M3D ``best.pt`` (ep 15) remain the primary compared checkpoints under
    the predeclared ``primary_macro_4.dice_all.patient_averaged.mean`` rule,
    with ``last.pt`` checkpoints reported separately.
"""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence

import nibabel as nib
import numpy as np
import torch

from ..data.labels_v2 import LABEL_DEFINITIONS_V2
from ..data.preprocessing_v2 import LABEL_DTYPE_V2, load_verified_manifest_v2
from ..training.norm_ablation_v2 import build_m3e_vs_m3d_comparison_v2
from .dataset_audit_viz import (
    BRATS_LABELS,
    _compose_5class_overlay,
    _draw_contours,
    _window_mri_volume,
    select_focus_slice_coords,
)
from .m3d_review_and_netc_audit_v2 import (
    ALL_REGIONS_ORDER_V2,
    resolve_embedded_kaggle_path_v2,
    verify_recovered_run_integrity_v2,
)

M3E_RESULTS_REVIEW_VERSION = "cranovision_m3e_results_review_v2.0.0"


def _inspect_recovered_run_identity_v2(
    run_dir: Path,
    *,
    expected_ce_weights: Optional[List[float]],
) -> Dict[str, Any]:
    """Verify run metadata, best/last checkpoint consistency, and outer-test lock."""
    run_dir = Path(run_dir)
    meta = json.loads((run_dir / "run_metadata.json").read_text(encoding="utf-8"))
    best_sum = json.loads((run_dir / "best_val_summary.json").read_text(encoding="utf-8"))
    last_sum = json.loads((run_dir / "last_completed_val_summary.json").read_text(encoding="utf-8"))
    ck_best = torch.load(str(run_dir / "checkpoints" / "best.pt"), map_location="cpu", weights_only=False)
    ck_last = torch.load(str(run_dir / "checkpoints" / "last.pt"), map_location="cpu", weights_only=False)

    assert meta["outer_test_locked"] is True
    assert meta["config"]["loss_config"]["ce_class_weights"] == expected_ce_weights
    assert meta["config"]["loss_config"]["dice_class_weights"] is None
    assert meta["config"]["model_preset"] == "baseline_full_instancenorm"
    assert int(ck_best["epoch"]) == int(meta["best_epoch"])
    assert int(ck_last["epoch"]) == int(meta["latest_completed_epoch"])
    assert abs(float(ck_best["extra"]["best_selection_score"]) - float(meta["best_selection_score"])) < 1e-12
    assert abs(float(best_sum["selection_score"]) - float(meta["best_selection_score"])) < 1e-12
    assert abs(float(last_sum["selection_score"]) - float(meta["latest_selection_score"])) < 1e-12

    return {
        "run_id": meta["run_id"],
        "training_commit": meta["code_provenance"]["git_commit"],
        "run_status": meta["run_status"],
        "stop_reason": meta["stop_reason"],
        "epochs_completed": int(meta["epochs_completed"]),
        "planned_max_epochs": int(meta["planned_max_epochs"]),
        "global_step": int(meta["global_step"]),
        "total_wall_seconds": float(meta["total_wall_seconds"]),
        "ce_class_weights": meta["config"]["loss_config"]["ce_class_weights"],
        "dice_class_weights": meta["config"]["loss_config"]["dice_class_weights"],
        "best_epoch_index": int(meta["best_epoch"]),
        "best_selection_score": float(meta["best_selection_score"]),
        "last_epoch_index": int(meta["latest_completed_epoch"]),
        "last_selection_score": float(meta["latest_selection_score"]),
        "manifest_structure_sha256": meta["manifest_structure_sha256"],
        "outer_test_locked": True,
    }


def _index_paired_run_diagnostics_v2(
    *,
    specs: Sequence[tuple[str, str, Mapping[str, Any], Sequence[Mapping[str, Any]], Sequence[Mapping[str, Any]], Path, str]],
    fold0_val: set[str],
    fold0_test: set[str],
    baseline_best_key: str,
    candidate_best_key: str,
    candidate_last_key: str,
    delta_all_key: str,
    delta_pres_key: str,
    delta_last_vs_best_key: str,
) -> tuple[Dict[str, Dict[str, Any]], List[Dict[str, Any]], int]:
    """Index per-scan and per-patient diagnostics across 4 checkpoints with outer-test leak guards."""
    scan_index: Dict[str, Dict[str, Any]] = {}
    patient_index: Dict[str, Dict[str, Any]] = {}
    resolved_count = 0

    for key, _label, _blk, case_diags, z4_rows, run_dir, rid in specs:
        cids = {c["case_id"] for c in case_diags}
        if cids != fold0_val or (cids & fold0_test):
            raise ValueError(f"{key}: validation case set mismatch or outer-test leak!")
        z4_by_cid = {r["case_id"]: r for r in z4_rows}

        by_pt: Dict[str, List[Mapping[str, Any]]] = defaultdict(list)
        for cd in case_diags:
            cid = cd["case_id"]
            by_pt[str(cd["patient_id"])].append(cd)
            local_p = resolve_embedded_kaggle_path_v2(
                cd["pred_nifti_path"], local_run_dir=run_dir, run_id=rid, require_exists=True
            )
            resolved_count += 1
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
                "local_pred_nifti_path": str(local_p),
                "macro_4_dice_all": float(cd["primary_macro_4_dice_all"]),
                "macro_4_dice_present_ref": float(cd["primary_macro_4_dice_present_ref"]),
                "all_four_zero_fg_voxels": int(z4_by_cid[cid]["all_four_zero_pred_voxels"]),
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

        for pid, pt_cases in sorted(by_pt.items()):
            patient_index.setdefault(pid, {"patient_id": pid, "n_scans": len(pt_cases)})
            patient_index[pid][key] = {
                "macro_4_dice_all": float(np.mean([c["primary_macro_4_dice_all"] for c in pt_cases])),
                "macro_4_dice_present_ref": float(np.mean([c["primary_macro_4_dice_present_ref"] for c in pt_cases])),
            }

    patient_rows: List[Dict[str, Any]] = []
    for pid in sorted(patient_index):
        rec = patient_index[pid]
        rec[delta_all_key] = round(
            rec[candidate_best_key]["macro_4_dice_all"] - rec[baseline_best_key]["macro_4_dice_all"], 6
        )
        rec[delta_pres_key] = round(
            rec[candidate_best_key]["macro_4_dice_present_ref"] - rec[baseline_best_key]["macro_4_dice_present_ref"], 6
        )
        rec[delta_last_vs_best_key] = round(
            rec[candidate_last_key]["macro_4_dice_all"] - rec[candidate_best_key]["macro_4_dice_all"], 6
        )
        patient_rows.append(rec)

    return scan_index, patient_rows, resolved_count


def verify_m3e_and_m3d_review_inputs_v2(
    *,
    m3d_run_dir: Path,
    m3d_dv_path: Path,
    m3e_run_dir: Path,
    m3e_dv_path: Path,
    manifest_path: Path,
    initial_comparison_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """Verify M3D & M3E recovery SHA-256 hashes, checkpoint identities, and outer-test lock."""
    m3d_int = verify_recovered_run_integrity_v2(m3d_dv_path, run_dir=m3d_run_dir, label="M3D")
    m3e_int = verify_recovered_run_integrity_v2(m3e_dv_path, run_dir=m3e_run_dir, label="M3E")

    manifest = load_verified_manifest_v2(manifest_path)
    f0 = manifest["folds"][0]
    assert len(f0["val_patients"]) == 8 and len(f0["val_cases"]) == 41

    m3d_id = _inspect_recovered_run_identity_v2(Path(m3d_run_dir), expected_ce_weights=None)
    m3e_id = _inspect_recovered_run_identity_v2(Path(m3e_run_dir), expected_ce_weights=[1.0, 5.0, 1.0, 1.0, 1.0])
    assert m3d_id["manifest_structure_sha256"] == m3e_id["manifest_structure_sha256"]

    initial_comp_checked = False
    if initial_comparison_path is not None and Path(initial_comparison_path).is_file():
        ic = json.loads(Path(initial_comparison_path).read_text(encoding="utf-8"))
        assert abs(float(ic["best_checkpoint"]["macro4_all"][0]) - m3d_id["best_selection_score"]) < 1e-10
        assert abs(float(ic["best_checkpoint"]["macro4_all"][1]) - m3e_id["best_selection_score"]) < 1e-10
        assert abs(float(ic["final_epoch_checkpoint"]["macro4_all"][0]) - m3d_id["last_selection_score"]) < 1e-10
        assert abs(float(ic["final_epoch_checkpoint"]["macro4_all"][1]) - m3e_id["last_selection_score"]) < 1e-10
        initial_comp_checked = True

    return {
        "review_version": M3E_RESULTS_REVIEW_VERSION,
        "integrity": {"m3d": m3d_int, "m3e": m3e_int},
        "identities": {"m3d": m3d_id, "m3e": m3e_id},
        "initial_comparison_verified": initial_comp_checked,
        "all_checks_passed": True,
    }


def build_m3e_vs_m3d_review_summary_v2(
    *,
    m3d_run_dir: Path,
    m3e_run_dir: Path,
    manifest_path: Path,
) -> Dict[str, Any]:
    """
    Build structured M3E-vs-M3D review data directly from saved diagnostics
    and locally resolved native prediction NIfTIs (41 scans x 4 checkpoints).
    """
    m3d_run_dir = Path(m3d_run_dir)
    m3e_run_dir = Path(m3e_run_dir)
    manifest = load_verified_manifest_v2(manifest_path)
    fold0_val = set(manifest["folds"][0]["val_cases"])
    fold0_test = set(manifest["folds"][0]["test_cases"])

    m3d_diag = json.loads((m3d_run_dir / "m3d_instancenorm_50ep_diagnostics.json").read_text(encoding="utf-8"))
    m3e_diag = json.loads((m3e_run_dir / "m3e_instancenorm_cew5_50ep_diagnostics.json").read_text(encoding="utf-8"))
    m3d_hist = json.loads((m3d_run_dir / "epoch_history.json").read_text(encoding="utf-8"))["history"]
    m3e_hist = json.loads((m3e_run_dir / "epoch_history.json").read_text(encoding="utf-8"))["history"]

    structured_comp = build_m3e_vs_m3d_comparison_v2(m3d_diag, m3e_diag)

    specs = [
        (
            "m3d_best",
            "M3D best (unweighted CE, ep 15)",
            m3d_diag["best_checkpoint"],
            m3d_diag["best_case_diagnostics"],
            m3d_diag["best_all_four_zero_per_scan"],
            m3d_run_dir,
            "m3d_fold0_instancenorm_50ep",
        ),
        (
            "m3d_last",
            "M3D last (unweighted CE, ep 25)",
            m3d_diag["final_epoch_checkpoint"],
            m3d_diag["final_case_diagnostics"],
            m3d_diag["final_all_four_zero_per_scan"],
            m3d_run_dir,
            "m3d_fold0_instancenorm_50ep",
        ),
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
    ]

    scan_index, patient_rows, resolved_count = _index_paired_run_diagnostics_v2(
        specs=specs,
        fold0_val=fold0_val,
        fold0_test=fold0_test,
        baseline_best_key="m3d_best",
        candidate_best_key="m3e_best",
        candidate_last_key="m3e_last",
        delta_all_key="delta_m3e_best_minus_m3d_best_all",
        delta_pres_key="delta_m3e_best_minus_m3d_best_pres",
        delta_last_vs_best_key="delta_m3e_last_minus_m3e_best_all",
    )

    return {
        "review_version": M3E_RESULTS_REVIEW_VERSION,
        "outer_test_locked": True,
        "resolved_local_pred_niftis_verified": resolved_count,
        "structured_comparison": structured_comp,
        "histories": {"m3d": m3d_hist, "m3e": m3e_hist},
        "m3d_diagnostics_summary": {
            "best": m3d_diag["best_checkpoint"],
            "last": m3d_diag["final_epoch_checkpoint"],
        },
        "m3e_diagnostics_summary": {
            "best": m3e_diag["best_checkpoint"],
            "last": m3e_diag["final_epoch_checkpoint"],
        },
        "patient_comparison": patient_rows,
        "scan_index": scan_index,
    }


def select_m3e_review_examples_v2(review: Mapping[str, Any]) -> Dict[str, Any]:
    """
    Deterministically select 4 Fold 0 inner-validation overlay cases:
      1. ``netc_recovery``: highest M3E best NETC Dice among NETC-present scans
         with nonzero spatial overlap (tie-break: TP voxels desc, case_id asc).
      2. ``persistent_netc_failure``: largest NETC reference volume among
         NETC-present scans with 0 TP overlap in M3E best (tie-break: case_id).
      3. ``netc_empty_ref_fp``: largest M3E best NETC FP voxels among
         NETC-absent (ref == 0) scans (tie-break: case_id).
      4. ``largest_patient_regression``: worst-delta scan within the patient
         having the most negative ``M3E best - M3D best`` Macro-4 All-State delta.
    """
    scans = list(review["scan_index"].values())
    patients = list(review["patient_comparison"])

    # 1. NETC recovery
    netc_recovered = [
        s
        for s in scans
        if s["m3e_best"]["regions"]["NETC"]["ref_voxels"] > 0
        and s["m3e_best"]["regions"]["NETC"]["intersection_voxels"] > 0
    ]
    if not netc_recovered:
        raise ValueError("No nonzero-overlap NETC recovery scans found in M3E best.")
    ex_recovery = sorted(
        netc_recovered,
        key=lambda s: (
            -s["m3e_best"]["regions"]["NETC"]["dice"],
            -s["m3e_best"]["regions"]["NETC"]["intersection_voxels"],
            s["case_id"],
        ),
    )[0]

    # 2. Persistent NETC failure
    netc_failed = [
        s
        for s in scans
        if s["m3e_best"]["regions"]["NETC"]["ref_voxels"] > 0
        and s["m3e_best"]["regions"]["NETC"]["intersection_voxels"] == 0
    ]
    if not netc_failed:
        raise ValueError("No persistent zero-overlap NETC failure scans found in M3E best.")
    ex_failure = sorted(
        netc_failed,
        key=lambda s: (-s["m3e_best"]["regions"]["NETC"]["ref_voxels"], s["case_id"]),
    )[0]

    # 3. NETC empty-reference false positive
    netc_absent = [s for s in scans if s["m3e_best"]["regions"]["NETC"]["ref_voxels"] == 0]
    ex_netc_fp = sorted(
        netc_absent,
        key=lambda s: (-s["m3e_best"]["regions"]["NETC"]["pred_voxels"], s["case_id"]),
    )[0]

    # 4. Largest patient-level regression (worst scan inside worst-delta patient)
    worst_pt = sorted(
        patients,
        key=lambda p: (p["delta_m3e_best_minus_m3d_best_all"], p["patient_id"]),
    )[0]
    pt_scans = [s for s in scans if s["patient_id"] == worst_pt["patient_id"]]
    ex_pt_reg = sorted(
        pt_scans,
        key=lambda s: (
            s["m3e_best"]["macro_4_dice_all"] - s["m3d_best"]["macro_4_dice_all"],
            s["case_id"],
        ),
    )[0]

    def _netc_r(scan: Mapping[str, Any], key: str) -> Mapping[str, Any]:
        return scan[key]["regions"]["NETC"]

    raw_selections = [
        {
            "category": "netc_recovery",
            "case_id": ex_recovery["case_id"],
            "patient_id": ex_recovery["patient_id"],
            "focus_label": 1,
            "focus_pred_label": None,
            "selection_rule": "Highest M3E best NETC Dice among NETC-present scans with TP > 0 (tie-break: TP desc, case_id asc).",
            "plain_language_summary": (
                f"M3D best missed all {_netc_r(ex_recovery, 'm3d_best')['ref_voxels']:,} NETC voxels (0 TP); "
                f"M3E best recovered {_netc_r(ex_recovery, 'm3e_best')['intersection_voxels']:,} TP voxels "
                f"(Dice {_netc_r(ex_recovery, 'm3e_best')['dice']:.3f}), expanding to "
                f"{_netc_r(ex_recovery, 'm3e_last')['intersection_voxels']:,} TP voxels (Dice {_netc_r(ex_recovery, 'm3e_last')['dice']:.3f}) in M3E last."
            ),
        },
        {
            "category": "persistent_netc_failure",
            "case_id": ex_failure["case_id"],
            "patient_id": ex_failure["patient_id"],
            "focus_label": 1,
            "focus_pred_label": None,
            "selection_rule": "Largest NETC reference volume among NETC-present scans with 0 TP overlap in M3E best (tie-break: case_id).",
            "plain_language_summary": (
                f"Largest validation NETC lesion ({_netc_r(ex_failure, 'm3e_best')['ref_voxels']:,} ref voxels) "
                f"still receives 0 NETC overlap in both M3E best (0 pred) and M3E last "
                f"({_netc_r(ex_failure, 'm3e_last')['pred_voxels']} disjoint pred voxels, 0 TP); "
                f"the necrotic core remains labeled as RC/ET."
            ),
        },
        {
            "category": "netc_empty_ref_fp",
            "case_id": ex_netc_fp["case_id"],
            "patient_id": ex_netc_fp["patient_id"],
            "focus_label": None,
            "focus_pred_label": 1,
            "selection_rule": "Largest M3E best NETC FP voxels among NETC-absent (ref == 0) validation scans (tie-break: case_id).",
            "plain_language_summary": (
                f"Reference has 0 NETC voxels; M3D best predicted 0, whereas M3E best predicted "
                f"{_netc_r(ex_netc_fp, 'm3e_best')['pred_voxels']:,} false-positive NETC voxels "
                f"(shrinking to {_netc_r(ex_netc_fp, 'm3e_last')['pred_voxels']:,} in M3E last) — "
                f"illustrating the precision trade-off of 5x NETC CE weighting."
            ),
        },
        {
            "category": "largest_patient_regression",
            "case_id": ex_pt_reg["case_id"],
            "patient_id": ex_pt_reg["patient_id"],
            "focus_label": None,
            "focus_pred_label": None,
            "selection_rule": (
                f"Worst-delta scan inside the patient with the most negative M3E best - M3D best "
                f"Macro-4 All-State delta ({worst_pt['patient_id']}: {worst_pt['delta_m3e_best_minus_m3d_best_all']:+.4f})."
            ),
            "plain_language_summary": (
                f"Patient {worst_pt['patient_id']} had the largest (still minor) patient-level regression "
                f"({worst_pt['delta_m3e_best_minus_m3d_best_all']:+.4f} Macro-4); on this scan Macro-4 moved from "
                f"{ex_pt_reg['m3d_best']['macro_4_dice_all']:.3f} (M3D best) to "
                f"{ex_pt_reg['m3e_best']['macro_4_dice_all']:.3f} (M3E best) and "
                f"{ex_pt_reg['m3e_last']['macro_4_dice_all']:.3f} (M3E last)."
            ),
        },
    ]

    return {
        "n_selected": len(raw_selections),
        "worst_patient_id": worst_pt["patient_id"],
        "worst_patient_delta_all": worst_pt["delta_m3e_best_minus_m3d_best_all"],
        "examples": raw_selections,
    }


def _plot_paired_patient_comparison_v2(
    review: Mapping[str, Any],
    *,
    output_path: Path,
    baseline_best_key: str,
    candidate_best_key: str,
    candidate_last_key: str,
    baseline_best_label: str,
    candidate_best_label: str,
    candidate_last_label: str,
    title_text: str,
    colors: tuple[str, str, str] = ("#64748B", "#34D399", "#F59E0B"),
) -> str:
    """Shared 2-panel patient-level Macro-4 bar chart with shared top legend."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    prows = review["patient_comparison"]
    pids = [f"{r['patient_id'].replace('BraTS-GLI-', '')}\n(n={r['n_scans']})" for r in prows]
    x = np.arange(len(prows))
    w = 0.26

    fig, axes = plt.subplots(1, 2, figsize=(15.5, 6.2), dpi=160, facecolor="#0F172A")
    fig.subplots_adjust(left=0.055, right=0.975, top=0.77, bottom=0.15, wspace=0.18)

    legend_handles = None
    for idx, (m_key, title) in enumerate(
        [
            ("macro_4_dice_all", "A. Patient-Level Macro-4 Dice (All-State)"),
            ("macro_4_dice_present_ref", "B. Patient-Level Macro-4 Dice (Present-Reference Only)"),
        ]
    ):
        ax = axes[idx]
        ax.set_facecolor("#1E293B")
        vb = [r[baseline_best_key][m_key] for r in prows]
        vc_b = [r[candidate_best_key][m_key] for r in prows]
        vc_l = [r[candidate_last_key][m_key] for r in prows]
        b1 = ax.bar(x - w, vb, width=w, color=colors[0], label=baseline_best_label)
        b2 = ax.bar(x, vc_b, width=w, color=colors[1], label=candidate_best_label)
        b3 = ax.bar(x + w, vc_l, width=w, color=colors[2], label=candidate_last_label)
        if legend_handles is None:
            legend_handles = [b1, b2, b3]
        for i in range(len(prows)):
            delta = vc_b[i] - vb[i]
            top = max(vb[i], vc_b[i], vc_l[i])
            col = "#34D399" if delta >= 0 else "#FB7185"
            ax.text(x[i], top + 0.02, f"{delta:+.3f}", ha="center", va="bottom", color=col, fontsize=7.4, fontweight="bold")
        ax.set_title(title, color="#F8FAFC", fontsize=10.4, fontweight="bold", pad=8)
        ax.set_xticks(x)
        ax.set_xticklabels(pids, color="#CBD5E1", fontsize=8.3)
        ax.set_ylabel("Macro-4 Dice", color="#CBD5E1", fontsize=9.0)
        ax.set_ylim(0.0, 1.07)
        ax.tick_params(colors="#CBD5E1", labelsize=8.4)
        ax.grid(True, axis="y", color="#334155", alpha=0.55, linewidth=0.7)
        for sp in ax.spines.values():
            sp.set_edgecolor("#475569")

    fig.text(
        0.5,
        0.960,
        title_text,
        ha="center",
        va="top",
        color="#FFFFFF",
        fontsize=11.8,
        fontweight="bold",
    )
    leg = fig.legend(
        legend_handles,
        [baseline_best_label, candidate_best_label, candidate_last_label],
        loc="upper center",
        bbox_to_anchor=(0.5, 0.905),
        ncol=3,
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


def plot_m3e_patient_comparison_v2(review: Mapping[str, Any], *, output_path: Path) -> str:
    """Clean 2-panel patient-level Macro-4 bar chart (M3D best, M3E best, M3E last) with shared top legend."""
    return _plot_paired_patient_comparison_v2(
        review,
        output_path=output_path,
        baseline_best_key="m3d_best",
        candidate_best_key="m3e_best",
        candidate_last_key="m3e_last",
        baseline_best_label="M3D best (unweighted CE, ep 16)",
        candidate_best_label="M3E best (NETC CE x5, ep 17)",
        candidate_last_label="M3E last (NETC CE x5, ep 27)",
        title_text="Milestone 3E vs. M3D — Fold 0 Patient-Level Macro-4 Comparison (Annotations: M3E Best - M3D Best)",
    )


def _plot_matched_4row_triplanar_v2(
    *,
    case_dir: Path,
    case_record: Mapping[str, Any],
    example_meta: Mapping[str, Any],
    output_path: Path,
    baseline_best_key: str,
    candidate_best_key: str,
    candidate_last_key: str,
    baseline_row_prefix: str,
    candidate_best_row_prefix: str,
    candidate_last_row_prefix: str,
    header_prefix: str,
    focus_pred_label_prefix: str,
    row_colors: tuple[str, str, str, str] = ("#38BDF8", "#94A3B8", "#34D399", "#F59E0B"),
) -> Dict[str, Any]:
    """
    Shared 4-row native-space triplanar MRI overlay over T1c using identical
    slices, orientation, BraTS-GLI 2024 colors, and legend.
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
    p_base_b = np.rint(np.asarray(nib.load(case_record[baseline_best_key]["local_pred_nifti_path"]).dataobj)).astype(LABEL_DTYPE_V2)
    p_cand_b = np.rint(np.asarray(nib.load(case_record[candidate_best_key]["local_pred_nifti_path"]).dataobj)).astype(LABEL_DTYPE_V2)
    p_cand_l = np.rint(np.asarray(nib.load(case_record[candidate_last_key]["local_pred_nifti_path"]).dataobj)).astype(LABEL_DTYPE_V2)

    focus_lbl = example_meta.get("focus_label")
    focus_pred_lbl = example_meta.get("focus_pred_label")
    if focus_lbl is not None and np.any(ref == int(focus_lbl)):
        x, y, z = select_focus_slice_coords(ref, focus_label=int(focus_lbl))
        focus_desc = f"Ref class {focus_lbl} ({LABEL_DEFINITIONS_V2[int(focus_lbl)].code})"
    elif focus_pred_lbl is not None and np.any(p_cand_b == int(focus_pred_lbl)):
        x, y, z = select_focus_slice_coords(p_cand_b, focus_label=int(focus_pred_lbl))
        focus_desc = f"{focus_pred_label_prefix} FP class {focus_pred_lbl} ({LABEL_DEFINITIONS_V2[int(focus_pred_lbl)].code})"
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
            f"RC={r['RC']['pred_voxels']:,}v | Zero4={rec['all_four_zero_fg_voxels']:,}"
        )

    ref_r = case_record[candidate_best_key]["regions"]
    rows = (
        (
            f"ROW 1: REFERENCE | NETC={ref_r['NETC']['ref_voxels']:,}v | "
            f"ET={ref_r['ET']['ref_voxels']:,}v | RC={ref_r['RC']['ref_voxels']:,}v | WT={ref_r['WT']['ref_voxels']:,}v",
            _views(ref),
            row_colors[0],
        ),
        (_row_line(baseline_best_key, baseline_row_prefix), _views(p_base_b), row_colors[1]),
        (_row_line(candidate_best_key, candidate_best_row_prefix), _views(p_cand_b), row_colors[2]),
        (_row_line(candidate_last_key, candidate_last_row_prefix), _views(p_cand_l), row_colors[3]),
    )

    fig, axes = plt.subplots(4, 3, figsize=(15.2, 18.2), dpi=160, facecolor="#0F172A")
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
        fig.text(0.50, axes[r_idx, 0].get_position().y1 + 0.015, rlabel, ha="center", va="bottom", color=rcol, fontsize=8.9, fontweight="bold")

    sp = case_record["spacing_mm"]
    sh = case_record["native_shape"]
    fig.text(
        0.50,
        0.980,
        f"{header_prefix} Matched MRI Overlay — {cid} (Patient {pid})",
        ha="center",
        va="top",
        color="#FFFFFF",
        fontsize=12.2,
        fontweight="bold",
    )
    fig.text(
        0.50,
        0.953,
        f"Category: [{example_meta['category']}] | Focus: {focus_desc} @ [x={x}, y={y}, z={z}] | Native {sh[0]}x{sh[1]}x{sh[2]} @ {sp[0]:.1f}mm ({case_record['axcodes']})",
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
        "category": example_meta["category"],
        "slice_xyz": [int(x), int(y), int(z)],
        "focus_rule": focus_desc,
        "output_path": str(output_path),
    }


def plot_m3e_matched_triplanar_v2(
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
      Row 2: M3D best (unweighted CE, ep 16)
      Row 3: M3E best (NETC-weighted CE (1,5,1,1,1), ep 17)
      Row 4: M3E last (NETC-weighted CE (1,5,1,1,1), ep 27)
    """
    return _plot_matched_4row_triplanar_v2(
        case_dir=case_dir,
        case_record=case_record,
        example_meta=example_meta,
        output_path=output_path,
        baseline_best_key="m3d_best",
        candidate_best_key="m3e_best",
        candidate_last_key="m3e_last",
        baseline_row_prefix="ROW 2: M3D BEST (unweighted CE, ep 16)",
        candidate_best_row_prefix="ROW 3: M3E BEST (NETC CE x5, ep 17)",
        candidate_last_row_prefix="ROW 4: M3E LAST (NETC CE x5, ep 27)",
        header_prefix="M3E vs. M3D",
        focus_pred_label_prefix="M3E_best",
    )


__all__ = [
    "M3E_RESULTS_REVIEW_VERSION",
    "build_m3e_vs_m3d_review_summary_v2",
    "plot_m3e_matched_triplanar_v2",
    "plot_m3e_patient_comparison_v2",
    "select_m3e_review_examples_v2",
    "verify_m3e_and_m3d_review_inputs_v2",
]
