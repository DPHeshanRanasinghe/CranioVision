"""
CranioVision — Focused Tests for Milestone 3E Results Review & Backward-Compatible Plot Titles.
"""
from __future__ import annotations

import ast
import json
from pathlib import Path
from typing import Any, Dict

import pytest

from src.cranovision.analysis.m3e_results_review_v2 import (
    build_m3e_vs_m3d_review_summary_v2,
    select_m3e_review_examples_v2,
    verify_m3e_and_m3d_review_inputs_v2,
)
from src.cranovision.training.pilot_train_v2 import (
    plot_pilot_patient_summary_v2,
    plot_pilot_training_curves_v2,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
M3E_REVIEW_NB = REPO_ROOT / "research" / "training" / "milestone3e_results_review.ipynb"
M3D_RUN_DIR = REPO_ROOT / "outputs" / "m3d_kaggle_recovered" / "m3d_fold0_instancenorm_50ep"
M3D_DV_PATH = REPO_ROOT / "outputs" / "m3d_kaggle_recovered" / "download_verification.json"
M3E_RUN_DIR = REPO_ROOT / "outputs" / "m3e_kaggle_recovered" / "m3e_fold0_instancenorm_cew5_50ep"
M3E_DV_PATH = REPO_ROOT / "outputs" / "m3e_kaggle_recovered" / "download_verification.json"
M3E_INIT_COMP = REPO_ROOT / "outputs" / "m3e_kaggle_recovered" / "initial_comparison.json"
MANIFEST_PATH = REPO_ROOT / "data" / "splits" / "brats_gli_2024_5fold_patient_grouped_v1.json"


def test_plot_pilot_curves_backward_compatible_title_parameter(tmp_path: Path) -> None:
    hist = [
        {
            "epoch": 0,
            "train_loss": 2.1,
            "val_selection_score": 0.35,
            "val_per_region_patient_avg_dice_all": {"ET": 0.2, "TC": 0.2, "WT": 0.6, "RC": 0.4},
        },
        {
            "epoch": 1,
            "train_loss": 1.8,
            "val_selection_score": 0.45,
            "val_per_region_patient_avg_dice_all": {"ET": 0.3, "TC": 0.3, "WT": 0.7, "RC": 0.5},
        },
    ]
    # Default call (backward-compatible)
    p_def = plot_pilot_training_curves_v2(hist, tmp_path / "default_curves.png")
    assert Path(p_def).stat().st_size > 10_000
    # Custom title call (for M3E)
    p_custom = plot_pilot_training_curves_v2(
        hist,
        tmp_path / "m3e_curves.png",
        title="Milestone 3E Custom Title",
        train_loss_label="M3E Weighted Dice+CE",
    )
    assert Path(p_custom).stat().st_size > 10_000

    pt_rows = [{"patient_id": "BraTS-GLI-02092", "n_visits": 5, "primary_macro_4_dice_all": 0.71}]
    assert Path(plot_pilot_patient_summary_v2(pt_rows, tmp_path / "pt_def.png")).stat().st_size > 5_000
    assert Path(plot_pilot_patient_summary_v2(pt_rows, tmp_path / "pt_m3e.png", title="M3E Patients")).stat().st_size > 5_000


def test_select_m3e_review_examples_deterministic_rules() -> None:
    def _scan(cid: str, pid: str, *, netc_ref: int, netc_pred_b: int, netc_tp_b: int, netc_dice_b: float, m3d_m4: float, m3e_m4: float) -> Dict[str, Any]:
        def _blk(m4: float, npred: int, ntp: int, ndice: float) -> Dict[str, Any]:
            return {
                "macro_4_dice_all": m4,
                "regions": {
                    "NETC": {"ref_voxels": netc_ref, "pred_voxels": npred, "intersection_voxels": ntp, "dice": ndice},
                },
            }
        return {
            "case_id": cid,
            "patient_id": pid,
            "m3d_best": _blk(m3d_m4, 0, 0, 0.0),
            "m3e_best": _blk(m3e_m4, netc_pred_b, netc_tp_b, netc_dice_b),
            "m3e_last": _blk(m3e_m4 - 0.02, netc_pred_b, netc_tp_b, netc_dice_b),
        }

    review = {
        "patient_comparison": [
            {"patient_id": "P1", "delta_m3e_best_minus_m3d_best_all": +0.05},
            {"patient_id": "P2", "delta_m3e_best_minus_m3d_best_all": -0.02},
        ],
        "scan_index": {
            "P1-101": _scan("P1-101", "P1", netc_ref=400, netc_pred_b=300, netc_tp_b=120, netc_dice_b=0.34, m3d_m4=0.60, m3e_m4=0.65),
            "P1-102": _scan("P1-102", "P1", netc_ref=1000, netc_pred_b=0, netc_tp_b=0, netc_dice_b=0.0, m3d_m4=0.62, m3e_m4=0.64),
            "P1-103": _scan("P1-103", "P1", netc_ref=0, netc_pred_b=350, netc_tp_b=0, netc_dice_b=0.0, m3d_m4=0.55, m3e_m4=0.61),
            "P2-101": _scan("P2-101", "P2", netc_ref=100, netc_pred_b=10, netc_tp_b=5, netc_dice_b=0.09, m3d_m4=0.50, m3e_m4=0.44),
            "P2-102": _scan("P2-102", "P2", netc_ref=0, netc_pred_b=10, netc_tp_b=0, netc_dice_b=0.0, m3d_m4=0.50, m3e_m4=0.52),
        },
    }
    sel = select_m3e_review_examples_v2(review)
    by_cat = {e["category"]: e["case_id"] for e in sel["examples"]}
    assert by_cat == {
        "netc_recovery": "P1-101",
        "persistent_netc_failure": "P1-102",
        "netc_empty_ref_fp": "P1-103",
        "largest_patient_regression": "P2-101",
    }
    assert sel["worst_patient_id"] == "P2"


def test_m3e_review_notebook_is_clean_and_ast_valid() -> None:
    assert M3E_REVIEW_NB.is_file()
    nb = json.loads(M3E_REVIEW_NB.read_text(encoding="utf-8"))
    assert sum(len(c.get("outputs", [])) for c in nb["cells"]) == 0
    assert sum(1 for c in nb["cells"] if c.get("execution_count") is not None) == 0
    for i, c in enumerate(nb["cells"]):
        if c["cell_type"] == "code":
            ast.parse("".join(c["source"]), filename=f"cell_{i}")


def test_m3e_and_m3d_real_recovered_verification_when_present() -> None:
    if not (M3D_DV_PATH.is_file() and M3E_DV_PATH.is_file()):
        pytest.skip("Recovered M3D/M3E directories not present locally.")
    ver = verify_m3e_and_m3d_review_inputs_v2(
        m3d_run_dir=M3D_RUN_DIR,
        m3d_dv_path=M3D_DV_PATH,
        m3e_run_dir=M3E_RUN_DIR,
        m3e_dv_path=M3E_DV_PATH,
        manifest_path=MANIFEST_PATH,
        initial_comparison_path=M3E_INIT_COMP,
    )
    assert ver["all_checks_passed"] is True
    assert ver["initial_comparison_verified"] is True
    assert ver["integrity"]["m3d"]["n_files_verified"] == 93
    assert ver["integrity"]["m3e"]["n_files_verified"] == 93

    review = build_m3e_vs_m3d_review_summary_v2(
        m3d_run_dir=M3D_RUN_DIR,
        m3e_run_dir=M3E_RUN_DIR,
        manifest_path=MANIFEST_PATH,
    )
    assert review["resolved_local_pred_niftis_verified"] == 164
    sel = select_m3e_review_examples_v2(review)
    by_cat = {e["category"]: e["case_id"] for e in sel["examples"]}
    assert by_cat["netc_recovery"] == "BraTS-GLI-02608-102"
    assert by_cat["persistent_netc_failure"] == "BraTS-GLI-02609-104"
    assert by_cat["netc_empty_ref_fp"] == "BraTS-GLI-02608-105"
    assert sel["worst_patient_id"] == "BraTS-GLI-02103"
