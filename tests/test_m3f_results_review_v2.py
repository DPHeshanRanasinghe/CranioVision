"""
CranioVision — Focused Tests for Milestone 3F vs. Milestone 3E Results Review.
"""
from __future__ import annotations

import ast
import json
from pathlib import Path
from typing import Any, Dict

import pytest

from src.cranovision.analysis.m3f_results_review_v2 import (
    build_m3f_vs_m3e_review_summary_v2,
    compute_netc_fp_and_dice_decomposition_v2,
    select_m3f_review_examples_v2,
    verify_m3f_and_m3e_review_inputs_v2,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
M3F_REVIEW_NB = REPO_ROOT / "research" / "training" / "milestone3f_results_review.ipynb"
M3E_RUN_DIR = REPO_ROOT / "outputs" / "m3e_kaggle_recovered" / "m3e_fold0_instancenorm_cew5_50ep"
M3E_DV_PATH = REPO_ROOT / "outputs" / "m3e_kaggle_recovered" / "download_verification.json"
M3F_RUN_DIR = REPO_ROOT / "outputs" / "m3f_kaggle_recovered" / "m3f_fold0_instancenorm_cew10_50ep"
M3F_DV_PATH = REPO_ROOT / "outputs" / "m3f_kaggle_recovered" / "download_verification.json"
M3F_INIT_COMP = REPO_ROOT / "outputs" / "m3f_kaggle_recovered" / "initial_comparison.json"
MANIFEST_PATH = REPO_ROOT / "data" / "splits" / "brats_gli_2024_5fold_patient_grouped_v1.json"


def _make_scan(
    cid: str,
    pid: str,
    *,
    netc_ref: int,
    e_b: tuple[int, int, float, float],
    f_b: tuple[int, int, float, float],
    f_l: tuple[int, int, float, float],
) -> Dict[str, Any]:
    def _blk(pred: int, tp: int, ndice: float, m4: float) -> Dict[str, Any]:
        return {
            "macro_4_dice_all": m4,
            "all_four_zero_fg_voxels": 0,
            "regions": {
                "NETC": {
                    "ref_voxels": netc_ref,
                    "pred_voxels": pred,
                    "intersection_voxels": tp,
                    "fp_voxels": pred - tp,
                    "fn_voxels": netc_ref - tp,
                    "dice": ndice,
                },
                "ET": {"pred_voxels": 0, "dice": 1.0},
            },
        }

    return {
        "case_id": cid,
        "patient_id": pid,
        "m3e_best": _blk(*e_b),
        "m3e_last": _blk(*e_b),
        "m3f_best": _blk(*f_b),
        "m3f_last": _blk(*f_l),
    }


def test_netc_fp_decomposition_separates_within_scan_and_absent_scan_fp() -> None:
    """Verify why more overlapped scans can coexist with lower present-ref Dice."""
    scan_index = {
        # Scan A: already overlapped in M3E, severely overpredicted in M3F -> Dice drops
        "P1-101": _make_scan(
            "P1-101",
            "P1",
            netc_ref=100,
            e_b=(100, 50, 0.50, 0.70),
            f_b=(900, 50, 0.10, 0.60),
            f_l=(800, 60, 0.133333, 0.61),
        ),
        # Scan B: newly overlapped in M3F with tiny overlap -> adds +1 overlapped scan, +0.04 Dice
        "P1-102": _make_scan(
            "P1-102",
            "P1",
            netc_ref=100,
            e_b=(0, 0, 0.0, 0.65),
            f_b=(50, 3, 0.04, 0.65),
            f_l=(60, 20, 0.25, 0.66),
        ),
        # Scan C: NETC-absent scan with massive FP -> does NOT enter present-ref Dice
        "P2-101": _make_scan(
            "P2-101",
            "P2",
            netc_ref=0,
            e_b=(10, 0, 0.0, 0.50),
            f_b=(5000, 0, 0.0, 0.40),
            f_l=(500, 0, 0.0, 0.45),
        ),
    }
    decomp = compute_netc_fp_and_dice_decomposition_v2(scan_index)
    eb = decomp["by_checkpoint"]["m3e_best"]
    fb = decomp["by_checkpoint"]["m3f_best"]

    # Overlap scans & TP went UP, yet mean present-ref Dice went DOWN
    assert eb["present_ref_scans"]["n_nonzero_overlap_scans"] == 1
    assert fb["present_ref_scans"]["n_nonzero_overlap_scans"] == 2
    assert fb["present_ref_scans"]["total_tp_voxels"] > eb["present_ref_scans"]["total_tp_voxels"]
    assert fb["present_ref_scans"]["mean_present_ref_dice"] < eb["present_ref_scans"]["mean_present_ref_dice"]

    # Within-scan FP (850 + 47 = 897) is cleanly separated from absent-scan FP (5,000)
    assert fb["present_ref_scans"]["total_within_scan_fp_voxels"] == 897
    assert fb["absent_ref_scans"]["total_absent_scan_fp_voxels"] == 5000
    assert fb["fp_source_split"]["total_all_scan_fp_voxels"] == 5897
    assert decomp["newly_overlapped_in_m3f_best"] == ["P1-102"]
    assert decomp["overpredicted_dice_regressions_in_m3f_best"] == ["P1-101"]


def test_select_m3f_review_examples_deterministic_rules() -> None:
    review = {
        "patient_comparison": [
            {"patient_id": "P1", "delta_m3f_best_minus_m3e_best_all": -0.01},
            {"patient_id": "P2", "delta_m3f_best_minus_m3e_best_all": -0.15},
        ],
        "scan_index": {
            "P1-101": _make_scan("P1-101", "P1", netc_ref=500, e_b=(0, 0, 0.0, 0.65), f_b=(40, 25, 0.092, 0.66), f_l=(200, 150, 0.43, 0.68)),
            "P1-102": _make_scan("P1-102", "P1", netc_ref=500, e_b=(0, 0, 0.0, 0.65), f_b=(2000, 1, 0.0008, 0.60), f_l=(1500, 20, 0.02, 0.60)),
            "P1-103": _make_scan("P1-103", "P1", netc_ref=0, e_b=(20, 0, 0.0, 0.40), f_b=(9000, 0, 0.0, 0.25), f_l=(900, 0, 0.0, 0.35)),
            "P2-101": _make_scan("P2-101", "P2", netc_ref=0, e_b=(0, 0, 1.0, 0.90), f_b=(0, 0, 1.0, 0.85), f_l=(0, 0, 1.0, 0.85)),
            "P2-102": _make_scan("P2-102", "P2", netc_ref=0, e_b=(0, 0, 1.0, 0.95), f_b=(0, 0, 1.0, 0.42), f_l=(0, 0, 1.0, 0.43)),
        },
    }
    sel = select_m3f_review_examples_v2(review)
    by_cat = {e["category"]: e["case_id"] for e in sel["examples"]}
    assert by_cat == {
        "additional_netc_recovery": "P1-101",
        "largest_netc_empty_ref_fp": "P1-103",
        "largest_patient_regression": "P2-102",
    }
    assert sel["worst_patient_id"] == "P2"


def test_m3f_review_notebook_is_clean_and_ast_valid() -> None:
    assert M3F_REVIEW_NB.is_file()
    nb = json.loads(M3F_REVIEW_NB.read_text(encoding="utf-8"))
    assert sum(len(c.get("outputs", [])) for c in nb["cells"]) == 0
    assert sum(1 for c in nb["cells"] if c.get("execution_count") is not None) == 0
    for i, c in enumerate(nb["cells"]):
        if c["cell_type"] == "code":
            ast.parse("".join(c["source"]), filename=f"cell_{i}")


def test_m3f_and_m3e_real_recovered_verification_when_present() -> None:
    if not (M3E_DV_PATH.is_file() and M3F_DV_PATH.is_file()):
        pytest.skip("Recovered M3E/M3F directories not present locally.")
    ver = verify_m3f_and_m3e_review_inputs_v2(
        m3e_run_dir=M3E_RUN_DIR,
        m3e_dv_path=M3E_DV_PATH,
        m3f_run_dir=M3F_RUN_DIR,
        m3f_dv_path=M3F_DV_PATH,
        manifest_path=MANIFEST_PATH,
        initial_comparison_path=M3F_INIT_COMP,
    )
    assert ver["all_checks_passed"] is True
    assert ver["initial_comparison_verified"] is True
    assert ver["m3f_sampling_hashes_matched_first_23"] is True
    assert ver["integrity"]["m3e"]["n_files_verified"] == 93
    assert ver["integrity"]["m3f"]["n_files_verified"] == 93

    review = build_m3f_vs_m3e_review_summary_v2(
        m3e_run_dir=M3E_RUN_DIR,
        m3f_run_dir=M3F_RUN_DIR,
        manifest_path=MANIFEST_PATH,
    )
    assert review["resolved_local_pred_niftis_verified"] == 164
    assert review["outer_test_locked"] is True
    assert review["checkpoint_selection_preserved"] is True
    assert review["further_weight_increase_proposed"] is False

    # Verify NETC decomposition exact empirical numbers
    fb_pres = review["netc_decomposition"]["by_checkpoint"]["m3f_best"]["present_ref_scans"]
    fb_abs = review["netc_decomposition"]["by_checkpoint"]["m3f_best"]["absent_ref_scans"]
    assert fb_pres["n_nonzero_overlap_scans"] == 9
    assert fb_pres["total_tp_voxels"] == 447
    assert fb_pres["total_within_scan_fp_voxels"] == 12238
    assert fb_abs["total_absent_scan_fp_voxels"] == 10819
    assert fb_abs["n_empty_ref_fp_scans"] == 4

    sel = select_m3f_review_examples_v2(review)
    by_cat = {e["category"]: e["case_id"] for e in sel["examples"]}
    assert by_cat == {
        "additional_netc_recovery": "BraTS-GLI-02609-104",
        "largest_netc_empty_ref_fp": "BraTS-GLI-02199-101",
        "largest_patient_regression": "BraTS-GLI-02092-105",
    }
    assert sel["worst_patient_id"] == "BraTS-GLI-02092"
