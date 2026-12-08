from __future__ import annotations

import ast
import json
from pathlib import Path

import pytest

from src.cranovision.training.swin_unetr_tta_review_v2 import (
    SWIN_TTA_EXPECTED_BEST_CKPT_SHA256,
    SWIN_TTA_EXPECTED_BEST_WEIGHTS_SHA256,
    SWIN_TTA_FIXED_EPOCH_ONE_BASED,
    SWIN_TTA_FIXED_EPOCH_ZERO_BASED,
    SWIN_TTA_FIXED_UPDATES,
    build_swin_unetr_tta_review_summary_v2,
    default_swin_unetr_tta_review_paths_v2,
    verify_tta_recovered_artifacts_v2,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
CLEAN_NB_PATH = REPO_ROOT / "research" / "training" / "swin_unetr_fold0_mirror_tta_results_review.ipynb"
DOC_PATH = REPO_ROOT / "research" / "training" / "SWIN_UNETR_FOLD0_MIRROR_TTA_RESULTS_REVIEW.md"
EXEC_NB_PATH = (
    REPO_ROOT
    / "outputs"
    / "swin_unetr_tta_results_review"
    / "swin_unetr_fold0_mirror_tta_results_review_executed.ipynb"
)
SUMMARY_JSON_PATH = (
    REPO_ROOT
    / "outputs"
    / "swin_unetr_tta_results_review"
    / "swin_unetr_tta_results_review_summary.json"
)


def test_clean_tracked_tta_review_notebook_hygiene() -> None:
    assert CLEAN_NB_PATH.is_file(), f"Missing tracked review notebook: {CLEAN_NB_PATH}"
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
    assert "run_swin_unetr_tta_results_review_v2" in combined
    assert "kaggle.json" not in combined


def test_results_review_markdown_preserves_reference_and_disclosures() -> None:
    assert DOC_PATH.is_file()
    text = DOC_PATH.read_text(encoding="utf-8")
    for required in (
        "0.6581058633",
        "0.6450937996",
        "0.756493",
        "0.756286",
        "56.322 mm",
        "60.820 mm",
        "0.837446",
        "0.845463",
        "2,496.39 s",
        "41.61 min",
        "0.8935 → 0.8925",
        "0.6780 → 0.6797",
        "0.9040 → 0.9063",
        "BraTS-GLI-02092-105",
        "(109, 155, 114)",
        "(109, 156, 114)",
        "ONLY `2/41` scans",
        "Preserve ordinary 1-view inference",
        "mixed results with no overall improvement",
        "syn64735496",
        "outer test",
    ):
        assert required in text, f"Missing required verified statement in doc: {required!r}"


@pytest.mark.skipif(
    not (default_swin_unetr_tta_review_paths_v2(REPO_ROOT)["tta_run_dir"] / "native_preds_tta8").is_dir(),
    reason="Private recovered TTA artifacts not present in this checkout",
)
def test_verified_tta_summary_and_02092_105_decomposition() -> None:
    summary = build_swin_unetr_tta_review_summary_v2(REPO_ROOT)
    av = summary["artifact_verification"]
    assert av["verified"] is True
    assert av["training_or_inference_executed"] is False
    assert av["outer_test_locked"] is True
    assert av["kaggle_version_number"] == 2
    assert av["n_json_reports_sha256_verified"] == 3
    assert av["n_predictions_sha256_and_geometry_verified"] == 41
    assert av["max_recomputed_case_macro4_dice_diff"] <= 1e-10
    assert av["checkpoint_identity"]["epoch_zero_based"] == SWIN_TTA_FIXED_EPOCH_ZERO_BASED
    assert av["checkpoint_identity"]["epoch_one_based"] == SWIN_TTA_FIXED_EPOCH_ONE_BASED
    assert av["checkpoint_identity"]["optimizer_updates"] == SWIN_TTA_FIXED_UPDATES
    assert av["checkpoint_identity"]["file_sha256"] == SWIN_TTA_EXPECTED_BEST_CKPT_SHA256
    assert av["checkpoint_identity"]["weights_sha256"] == SWIN_TTA_EXPECTED_BEST_WEIGHTS_SHA256
    assert av["checkpoint_identity"]["weights_unchanged_verified"] is True
    assert av["identity_only_check"]["n_scans_checked"] == 2
    assert av["identity_only_check"]["all_exact_voxel_match"] is True

    hl = summary["verified_headline_exact"]
    assert hl["baseline_macro4_all_dice"] == pytest.approx(0.6581058633, abs=1e-9)
    assert hl["tta8_macro4_all_dice"] == pytest.approx(0.6450937996, abs=1e-9)
    assert hl["baseline_macro4_pres_dice"] == pytest.approx(0.7564934, abs=1e-6)
    assert hl["tta8_macro4_pres_dice"] == pytest.approx(0.756286, abs=1e-5)
    assert hl["baseline_rc_pres_dice"] == pytest.approx(0.837446, abs=1e-5)
    assert hl["tta8_rc_pres_dice"] == pytest.approx(0.845463, abs=1e-5)
    assert hl["baseline_penalized_macro4_hd95_mm"] == pytest.approx(56.322, abs=1e-2)
    assert hl["tta8_penalized_macro4_hd95_mm"] == pytest.approx(60.820, abs=1e-2)
    assert hl["tta8_eval_seconds"] == pytest.approx(2496.39, abs=0.05)

    comp = summary["baseline_vs_tta8_comparison"]
    assert comp["patient_level_comparison"]["n_patients_improved_macro4_all"] == 4
    assert comp["patient_level_comparison"]["n_patients_regressed_macro4_all"] == 4
    assert comp["et_and_netc_overlap_and_misses"]["ET"]["baseline_overlap_disjoint_fn"] == [26, 4, 2]
    assert comp["et_and_netc_overlap_and_misses"]["ET"]["tta8_overlap_disjoint_fn"] == [26, 4, 2]
    assert comp["et_and_netc_overlap_and_misses"]["NETC"]["baseline_overlap_disjoint_fn"] == [13, 0, 4]
    assert comp["et_and_netc_overlap_and_misses"]["NETC"]["tta8_overlap_disjoint_fn"] == [13, 0, 4]

    inv = summary["regression_02092_105_investigation"]
    assert inv["ref_et_voxels"] == 0
    assert inv["baseline_et_pred_voxels"] == 0
    assert inv["tta8_et_pred_voxels"] == 2
    assert [v["coord_xyz"] for v in inv["tta8_et_voxel_details"]] == [[109, 155, 114], [109, 156, 114]]
    assert all(v["ref_label"] == "SNFH" and v["baseline_pred_label"] == "SNFH" for v in inv["tta8_et_voxel_details"])
    assert inv["macro4_all_decomposition"]["pure_et_tc_flip_contribution_to_cohort_delta"] == pytest.approx(-0.0125, abs=1e-6)
    assert inv["fp_voxel_burden_vs_scan_specificity"]["ET"]["delta_fp_voxels"] == -90
    assert inv["fp_voxel_burden_vs_scan_specificity"]["ET"]["tta8_fp_scans"] == 6
    assert inv["fp_voxel_burden_vs_scan_specificity"]["RC"]["delta_fp_voxels"] == -6341
    assert inv["fp_voxel_burden_vs_scan_specificity"]["RC"]["tta8_fp_scans"] == 5
    assert inv["fp_voxel_burden_vs_scan_specificity"]["NETC"]["delta_fp_voxels"] == 27
    assert inv["fp_voxel_burden_vs_scan_specificity"]["NETC"]["tta8_fp_scans"] == 2


@pytest.mark.skipif(
    not EXEC_NB_PATH.is_file(),
    reason="Private executed notebook not present in this checkout",
)
def test_private_executed_notebook_clean_and_all_six_figures_present() -> None:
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
