"""Focused verification tests for the read-only CT-SSL SwinUNETR results review (v2)."""
from __future__ import annotations

import ast
import json
from pathlib import Path

import pytest

from src.cranovision.training.swin_unetr_ct_ssl_review_v2 import (
    CT_SSL_EXPECTED_SOURCE_COMMIT,
    CT_SSL_EXPECTED_UPSTREAM_SHA256,
    build_swin_unetr_ct_ssl_review_summary_v2,
    default_swin_unetr_ct_ssl_review_paths_v2,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
CLEAN_NB_PATH = REPO_ROOT / "research" / "training" / "swin_unetr_fold0_ct_ssl_init_results_review.ipynb"
DOC_PATH = REPO_ROOT / "research" / "training" / "SWIN_UNETR_FOLD0_CT_SSL_INIT_RESULTS_REVIEW.md"
EXEC_NB_PATH = (
    REPO_ROOT
    / "outputs"
    / "swin_unetr_ct_ssl_results_review"
    / "swin_unetr_fold0_ct_ssl_init_results_review_executed.ipynb"
)
SUMMARY_JSON_PATH = (
    REPO_ROOT
    / "outputs"
    / "swin_unetr_ct_ssl_results_review"
    / "swin_unetr_ct_ssl_results_review_summary.json"
)


def test_clean_tracked_ct_ssl_review_notebook_hygiene() -> None:
    assert CLEAN_NB_PATH.is_file()
    nb = json.loads(CLEAN_NB_PATH.read_text(encoding="utf-8"))
    assert nb["metadata"]["kernelspec"]["name"] == "ml_env_fixed"
    assert len(nb["cells"]) >= 4

    seen_ids = set()
    code_sources = []
    for cell in nb["cells"]:
        cid = cell.get("id")
        assert cid and cid not in seen_ids
        seen_ids.add(cid)
        if cell["cell_type"] == "code":
            assert cell.get("outputs", []) == [], f"Tracked cell {cid} must have 0 outputs"
            assert cell.get("execution_count") is None, f"Tracked cell {cid} must have execution_count=None"
            src = "".join(cell["source"])
            ast.parse(src)
            code_sources.append(src)

    combined = "\n".join(code_sources)
    assert "run_swin_unetr_ct_ssl_results_review_v2" in combined
    assert "kaggle.json" not in combined


def test_ct_ssl_results_review_markdown_preserves_reference_and_qualifications() -> None:
    assert DOC_PATH.is_file()
    text = DOC_PATH.read_text(encoding="utf-8")
    for required in (
        "0.6581058633",
        "0.645512",
        "0.756493",
        "0.749732",
        "56.322 mm",
        "48.748 mm",
        "44,495",
        "4,072",
        "13/17 → 16/17",
        "0.3090 → 0.2708",
        "4,956",
        "6.10 hours",
        "38/38",
        "0.649192",
        "0.634762",
        "8,063,154",
        "62,192,039",
        "Not fully pretrained",
        "Not certified leakage-free",
        "Preserve fresh-weight scratch SwinUNETR",
        "syn64735496",
        "STRICTLY LOCKED",
    ):
        assert required in text, f"Missing required verified statement in doc: {required!r}"


@pytest.mark.skipif(
    not (default_swin_unetr_ct_ssl_review_paths_v2(REPO_ROOT)["ct_recovered_root"] / "completed_artifact_verification.json").is_file(),
    reason="Private recovered CT-SSL artifacts not present in this checkout",
)
def test_verified_ct_ssl_summary_metrics_parity_and_netc_fp_breakdown() -> None:
    summary = build_swin_unetr_ct_ssl_review_summary_v2(REPO_ROOT)
    av = summary["artifact_verification"]
    assert av["verified"] is True
    assert av["training_or_inference_executed"] is False
    assert av["outer_test_locked"] is True
    assert av["source_commit_sha"] == CT_SSL_EXPECTED_SOURCE_COMMIT
    assert av["upstream_model_swinvit_sha256"] == CT_SSL_EXPECTED_UPSTREAM_SHA256
    assert av["n_json_reports_sha256_verified"] == 10
    assert av["recovered_counts"] == {"checkpoints": 2, "native_preds_best": 41, "native_preds_last": 41}
    assert av["sampling_plan_parity"]["n_shared_epochs_verified"] == 38
    assert av["sampling_plan_parity"]["n_mismatches"] == 0

    ct_r = av["ct_run_summary"]
    assert ct_r["epochs_completed"] == 42
    assert ct_r["optimizer_updates_completed"] == 4956
    assert ct_r["best_epoch_one_based"] == 32
    assert ct_r["session_wall_hours"] == pytest.approx(6.10, abs=0.05)

    sc_b = summary["models"]["scratch_best"]
    ct_b = summary["models"]["ct_ssl_best"]
    sc_l = summary["models"]["scratch_last"]
    ct_l = summary["models"]["ct_ssl_last"]

    assert sc_b["macro4_all_pt"] == pytest.approx(0.6581058633, abs=1e-6)
    assert ct_b["macro4_all_pt"] == pytest.approx(0.645512, abs=1e-5)
    assert sc_b["macro4_pres_pt"] == pytest.approx(0.756493, abs=1e-5)
    assert ct_b["macro4_pres_pt"] == pytest.approx(0.749732, abs=1e-5)
    assert sc_b["macro4_hd95_penalized_pt"] == pytest.approx(56.322, abs=0.02)
    assert ct_b["macro4_hd95_penalized_pt"] == pytest.approx(48.748, abs=0.02)
    assert sc_b["rc_empty_ref_fp"]["fp_voxels"] == 44495
    assert ct_b["rc_empty_ref_fp"]["fp_voxels"] == 4072
    assert sc_b["netc_diagnostics"]["n_spatial_overlap_scans"] == 13
    assert ct_b["netc_diagnostics"]["n_spatial_overlap_scans"] == 16
    assert sc_b["regions"]["NETC"]["dice_pres_pt"] == pytest.approx(0.309011, abs=1e-4)
    assert ct_b["regions"]["NETC"]["dice_pres_pt"] == pytest.approx(0.2708, abs=1e-3)

    # Last checkpoints reported separately
    assert sc_l["epoch_one_based"] == 38
    assert ct_l["epoch_one_based"] == 42
    assert sc_l["macro4_all_pt"] == pytest.approx(0.649192, abs=1e-5)
    assert ct_l["macro4_all_pt"] == pytest.approx(0.634762, abs=1e-5)

    # Paired patients & NETC FP anatomy
    pp = summary["paired_patient_comparison"]
    assert pp["n_patients"] == 8
    assert pp["n_improved"] == 3
    assert pp["n_regressed"] == 5

    diag = summary["diagnostics"]
    assert diag["netc_present_ref_analysis"]["delta_within_scan_fp_voxels"] == 3732
    assert diag["netc_present_ref_analysis"]["ct_added_fp_by_ref_class"]["SNFH"] == 3932
    assert diag["netc_empty_ref_fp_analysis"]["sc_fp_voxels"] == 59
    assert diag["netc_empty_ref_fp_analysis"]["ct_fp_voxels"] == 2303
    assert diag["netc_empty_ref_fp_analysis"]["ct_added_fp_by_ref_class"]["RC"] == 1526


@pytest.mark.skipif(
    not EXEC_NB_PATH.is_file(),
    reason="Private executed CT-SSL review notebook not present in this checkout",
)
def test_private_executed_ct_ssl_notebook_clean_and_all_six_figures_present() -> None:
    nb = json.loads(EXEC_NB_PATH.read_text(encoding="utf-8"))
    for cell in nb["cells"]:
        if cell["cell_type"] != "code":
            continue
        assert cell.get("execution_count") is not None
        for out in cell.get("outputs", []):
            assert out.get("output_type") != "error", f"Cell {cell.get('id')} raised error: {out}"
            if out.get("output_type") == "stream":
                assert out.get("name") != "stderr", f"Cell {cell.get('id')} emitted stderr: {out}"

    summary = json.loads(SUMMARY_JSON_PATH.read_text(encoding="utf-8"))
    assert len(summary["figures"]) == 6
    for key, fpath in summary["figures"].items():
        p = Path(fpath)
        assert p.is_file() and p.stat().st_size > 10_000, f"Figure {key} missing or empty: {p}"
