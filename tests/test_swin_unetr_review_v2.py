"""Focused read-only verification tests for the SwinUNETR Fold 0 results review (v2)."""
from __future__ import annotations

import ast
import inspect
import json
from pathlib import Path
from typing import Any, Dict, List

import pytest

from src.cranovision.training import swin_unetr_review_v2
from src.cranovision.training.swin_unetr_review_v2 import (
    build_swin_unetr_review_summary_v2,
    default_swin_unetr_review_paths_v2,
    verify_swin_unetr_recovered_reports_v2,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
REVIEW_NOTEBOOK_PATH = REPO_ROOT / "research" / "training" / "swin_unetr_fold0_results_review.ipynb"
EXECUTED_NOTEBOOK_PATH = (
    REPO_ROOT / "outputs" / "swin_unetr_results_review" / "swin_unetr_fold0_results_review_executed.ipynb"
)
REVIEW_SUMMARY_PATH = (
    REPO_ROOT / "outputs" / "swin_unetr_results_review" / "swin_unetr_results_review_summary.json"
)


def test_review_notebook_hygiene_and_helper_signatures() -> None:
    assert REVIEW_NOTEBOOK_PATH.is_file(), f"Missing tracked review notebook: {REVIEW_NOTEBOOK_PATH}"
    nb = json.loads(REVIEW_NOTEBOOK_PATH.read_text(encoding="utf-8"))

    imported_callables: Dict[str, Any] = {}
    code_sources: List[str] = []
    for idx, cell in enumerate(nb["cells"]):
        if cell["cell_type"] != "code":
            continue
        assert cell.get("outputs") == [], f"Tracked review notebook cell {idx} must have 0 outputs."
        assert cell.get("execution_count") is None, f"Tracked review notebook cell {idx} must have execution_count=None."
        src = "".join(cell["source"])
        code_sources.append(src)
        tree = ast.parse(src, filename=f"review_cell_{idx}")
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module == "src.cranovision.training.swin_unetr_review_v2":
                for alias in node.names:
                    obj = getattr(swin_unetr_review_v2, alias.name)
                    if callable(obj):
                        imported_callables[alias.asname or alias.name] = obj

    verified_calls: List[str] = []
    for idx, src in enumerate(code_sources):
        tree = ast.parse(src, filename=f"review_cell_{idx}")
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
                fname = node.func.id
                if fname in imported_callables:
                    sig = inspect.signature(imported_callables[fname])
                    sig.bind(
                        *[object() for _ in node.args],
                        **{kw.arg: object() for kw in node.keywords if kw.arg is not None},
                    )
                    verified_calls.append(fname)

    assert "run_swin_unetr_results_review_v2" in verified_calls


def test_recovered_swin_unetr_artifacts_and_verified_metrics() -> None:
    paths = default_swin_unetr_review_paths_v2(REPO_ROOT)
    if not (paths["swin_review_root"] / "report_hashes.json").is_file():
        pytest.skip("Local private SwinUNETR recovered artifacts not present.")

    ver = verify_swin_unetr_recovered_reports_v2(paths["swin_review_root"])
    assert ver["verified"] is True
    assert ver["training_or_inference_executed"] is False
    assert ver["kaggle_version_number"] == 2
    assert ver["kaggle_status"] == "COMPLETE"
    assert ver["n_json_reports_sha256_verified"] == 9
    assert ver["prediction_counts"] == {"best": 41, "last": 41}

    summary = build_swin_unetr_review_summary_v2(REPO_ROOT)
    assert summary["read_only_analysis"] is True
    assert summary["outer_test_locked"] is True

    rr = summary["run_record"]
    assert rr["source_commit_sha"] == "9f86df4063b254976fb8322735f150cb7a31d699"
    assert rr["epochs_completed"] == 38
    assert rr["optimizer_updates_completed"] == 4484
    assert rr["best_epoch_zero_based"] == 27
    assert rr["best_epoch_one_based"] == 28
    assert rr["best_updates"] == 3304
    assert rr["final_epoch_zero_based"] == 37
    assert rr["final_epoch_one_based"] == 38
    assert rr["final_updates"] == 4484

    # Fresh rerun verified (not resumed) + Version 1 failure recorded separately
    assert summary["fresh_rerun_evidence"]["resumed_from"] is None
    assert summary["version1_validation_failure_record"]["kaggle_version_number"] == 1
    assert summary["version1_validation_failure_record"]["fix_commit_sha"] == "9f86df4063b254976fb8322735f150cb7a31d699"

    # Provenance distinction preserved
    prov = summary["dataset_provenance_disclosure"]
    assert prov["case_id_membership_verified"] is True
    assert prov["official_content_equivalence_verified"] is False

    # Exact headline metrics verified from artifacts
    sw_b = summary["models"]["swin_best"]
    sw_l = summary["models"]["swin_final"]
    assert abs(sw_b["macro4_all_pt"] - 0.6581058633) < 1e-8
    assert abs(sw_l["macro4_all_pt"] - 0.6491918075) < 1e-8
    assert abs(sw_b["macro4_pres_pt"] - 0.7564934224) < 1e-8
    assert abs(sw_b["regions"]["NETC"]["dice_pres_pt"] - 0.3090105411) < 1e-6
    assert sw_b["netc_diagnostics"]["n_spatial_overlap_scans"] == 13
    assert sw_b["netc_diagnostics"]["n_present_ref_scans"] == 17

    # Defined-only HD95 contributing counts reported separately from penalized HD95
    assert sw_b["regions"]["ET"]["hd95_defined_n_scans"] == 30
    assert sw_b["regions"]["ET"]["hd95_excluded_fn"] == 2
    assert summary["models"]["nnunet_orig"]["regions"]["ET"]["hd95_defined_n_scans"] == 23
    assert summary["models"]["nnunet_orig"]["regions"]["ET"]["hd95_excluded_fn"] == 9

    # RC empty-reference FP investigation verified (44,495 -> 5,239 across 5 scans)
    rc_inv = summary["rc_empty_ref_fp_investigation"]
    assert rc_inv["n_empty_rc_scans"] == 5
    assert rc_inv["total_swin_best_rc_fp_voxels"] == 44495
    assert rc_inv["total_swin_last_rc_fp_voxels"] == 5239
    assert len(summary["selected_overlay_cases"]) == 4


def test_executed_review_notebook_and_figures_clean() -> None:
    if not EXECUTED_NOTEBOOK_PATH.is_file():
        pytest.skip("Private executed review notebook not present.")
    nb = json.loads(EXECUTED_NOTEBOOK_PATH.read_text(encoding="utf-8"))
    for idx, cell in enumerate(nb["cells"]):
        if cell["cell_type"] != "code":
            continue
        assert cell.get("execution_count") is not None, f"Executed cell {idx} missing execution_count."
        for out in cell.get("outputs", []):
            assert out.get("output_type") != "error", f"Error output in executed cell {idx}: {out}"
            if out.get("output_type") == "stream":
                assert out.get("name") != "stderr", f"Unexpected stderr in executed cell {idx}: {out}"

    assert REVIEW_SUMMARY_PATH.is_file()
    summary = json.loads(REVIEW_SUMMARY_PATH.read_text(encoding="utf-8"))
    assert len(summary["figures"]) == 7
    for name, fpath in summary["figures"].items():
        p = Path(fpath)
        assert p.is_file() and p.stat().st_size > 10_000, f"Missing or empty figure {name}: {p}"
