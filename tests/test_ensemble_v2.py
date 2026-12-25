"""
Unit tests for CranioVision v2 Hard-Mask Majority-Vote Ensemble and Fold 0 Benchmark.

Covers:
  - Deterministic 3-model hard-mask majority vote & exact 3-way tie resolution/accounting
  - Strict geometry/affine (rtol=0, atol=1e-5), orientation, label, and case-ID guards
  - Fold 0 inner-validation exact partition & strict outer-test lock enforcement
  - Unified metrics_v2 scoring (DEFAULT_HD95_PENALTY_MM = 337.0 mm)
  - Predeclared Ensemble UI Decision Rule (Pass & every individual Fail branch)
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pytest

from src.cranovision.analysis.ensemble_benchmark_v2 import (
    enforce_fold0_inner_val_only_v2,
    evaluate_ensemble_ui_gate_v2,
    load_fold0_inner_val_partition_v2,
)
from src.cranovision.inference.ensemble_v2 import (
    DEFAULT_AFFINE_ATOL_V2,
    DEFAULT_AFFINE_RTOL_V2,
    DEFAULT_TIE_BREAKER_MODEL_V2,
    PredictionVolumeV2,
    fuse_hard_masks_majority_v2,
    load_prediction_volume_v2,
    save_fused_mask_nifti_v2,
    validate_matched_prediction_triplet_v2,
)
from src.cranovision.training.metrics_v2 import (
    DEFAULT_HD95_PENALTY_MM,
    aggregate_cohort_metrics_v2,
    evaluate_case_v2,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
MANIFEST_PATH = REPO_ROOT / "data" / "splits" / "brats_gli_2024_5fold_patient_grouped_v1.json"


def _las_affine(tx: float = 90.0, ty: float = -126.0, tz: float = -72.0) -> np.ndarray:
    return np.array(
        [
            [-1.0, 0.0, 0.0, tx],
            [0.0, 1.0, 0.0, ty],
            [0.0, 0.0, 1.0, tz],
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )


def _make_triplet(
    shape=(6, 6, 6),
    case_id="BraTS-GLI-02092-101",
    affine=None,
    masks=None,
) -> Dict[str, PredictionVolumeV2]:
    aff = _las_affine() if affine is None else np.array(affine, dtype=np.float64)
    if masks is None:
        m = np.zeros(shape, dtype=np.uint8)
        m[1:3, 1:3, 1:3] = 2
        masks = {"attention_unet": m.copy(), "nnunet": m.copy(), "swin_unetr": m.copy()}
    return {
        name: PredictionVolumeV2(
            model_name=name,
            case_id=case_id,
            mask=masks[name],
            affine=aff.copy(),
        )
        for name in ("attention_unet", "nnunet", "swin_unetr")
    }


# ══════════════════════════════════════════════════════════════════════════════
# 1. MAJORITY VOTE & 3-WAY TIE RESOLUTION / ACCOUNTING
# ══════════════════════════════════════════════════════════════════════════════


def test_majority_vote_unanimous_pairs_and_three_way_ties() -> None:
    # Shape (1, 1, 9) -> 9 voxels covering every voting scenario
    # idx 0: (0,0,0) unanimous BG -> 0
    # idx 1: (3,3,3) unanimous ET -> 3
    # idx 2: (1,1,2) pair attn+nnu -> 1
    # idx 3: (2,4,2) pair attn+swin -> 2
    # idx 4: (0,3,3) pair nnu+swin -> 3
    # idx 5: (0,1,2) 3-way tie -> tie_breaker
    # idx 6: (1,3,4) 3-way tie -> tie_breaker
    # idx 7: (2,0,3) 3-way tie -> tie_breaker
    # idx 8: (4,2,1) 3-way tie -> tie_breaker
    a = np.array([[[0, 3, 1, 2, 0, 0, 1, 2, 4]]], dtype=np.uint8)
    n = np.array([[[0, 3, 1, 4, 3, 1, 3, 0, 2]]], dtype=np.uint8)
    s = np.array([[[0, 3, 2, 2, 3, 2, 4, 3, 1]]], dtype=np.uint8)

    res_nnu = fuse_hard_masks_majority_v2(a, n, s, tie_breaker="nnunet", case_id="SYN-001")
    assert res_nnu["tie_breaker"] == DEFAULT_TIE_BREAKER_MODEL_V2
    assert res_nnu["fusion_method"] == "hard_mask_majority_vote_v2"
    expected_nnu = np.array([[[0, 3, 1, 2, 3, 1, 3, 0, 2]]], dtype=np.uint8)
    np.testing.assert_array_equal(res_nnu["fused_mask"], expected_nnu)
    assert res_nnu["fused_mask"].dtype == np.uint8

    st = res_nnu["voting_stats"]
    assert st["total_voxels"] == 9
    assert st["unanimous_voxels"] == 2
    assert st["unanimous_background_voxels"] == 1
    assert st["unanimous_foreground_voxels"] == 1
    assert st["majority_2of3_voxels"] == 3
    assert st["majority_pair_breakdown"] == {
        "attention_unet_and_nnunet": 1,
        "attention_unet_and_swin_unetr": 1,
        "nnunet_and_swin_unetr": 1,
    }
    assert st["three_way_tie_voxels"] == 4
    assert st["unanimous_voxels"] + st["majority_2of3_voxels"] + st["three_way_tie_voxels"] == st["total_voxels"]

    # Foreground union excludes only idx 0 (0,0,0), so 8 voxels
    assert st["foreground_union_voxels"] == 8
    assert st["foreground_union_unanimous_voxels"] == 1
    assert st["foreground_union_majority_2of3_voxels"] == 3
    assert st["foreground_union_three_way_tie_voxels"] == 4
    assert st["foreground_union_three_way_tie_fraction"] == pytest.approx(0.5)

    # Alternative tie-breaker diffs: on every 3-way tie all 3 models differ
    assert st["voxels_changed_vs_alternative_tie_breaker"] == {
        "attention_unet": 4,
        "nnunet": 0,
        "swin_unetr": 4,
    }
    assert st["per_label_tie_resolution_by_tie_breaker"]["nnunet"] == {
        "BG": 1, "NETC": 1, "SNFH": 1, "ET": 1, "RC": 0
    }
    assert st["per_label_tie_resolution_by_tie_breaker"]["attention_unet"] == {
        "BG": 1, "NETC": 1, "SNFH": 1, "ET": 0, "RC": 1
    }
    assert st["per_label_tie_resolution_by_tie_breaker"]["swin_unetr"] == {
        "BG": 0, "NETC": 1, "SNFH": 1, "ET": 1, "RC": 1
    }
    assert st["three_way_tie_triplet_counts_attn_nnu_swin"] == {
        "BG|NETC|SNFH": 1,
        "NETC|ET|RC": 1,
        "SNFH|BG|ET": 1,
        "RC|SNFH|NETC": 1,
    }

    # Verify alternative fixed tie-breakers actually produce the alternative labels on ties
    res_attn = fuse_hard_masks_majority_v2(a, n, s, tie_breaker="attention_unet")
    expected_attn = np.array([[[0, 3, 1, 2, 3, 0, 1, 2, 4]]], dtype=np.uint8)
    np.testing.assert_array_equal(res_attn["fused_mask"], expected_attn)

    res_swin = fuse_hard_masks_majority_v2(a, n, s, tie_breaker="swin_unetr")
    expected_swin = np.array([[[0, 3, 1, 2, 3, 2, 4, 3, 1]]], dtype=np.uint8)
    np.testing.assert_array_equal(res_swin["fused_mask"], expected_swin)


def test_majority_vote_rejects_invalid_inputs() -> None:
    z = np.zeros((3, 3, 3), dtype=np.uint8)
    with pytest.raises(ValueError, match="tie_breaker"):
        fuse_hard_masks_majority_v2(z, z, z, tie_breaker="unknown_model")

    with pytest.raises(ValueError, match="identical shapes"):
        fuse_hard_masks_majority_v2(z, np.zeros((3, 3, 4), dtype=np.uint8), z)

    bad_lbl = z.copy()
    bad_lbl[0, 0, 0] = 5
    with pytest.raises(ValueError, match="Unexpected raw label"):
        fuse_hard_masks_majority_v2(bad_lbl, z, z)

    frac = z.astype(np.float32)
    frac[0, 0, 0] = 1.5
    with pytest.raises(ValueError, match="non-integer"):
        fuse_hard_masks_majority_v2(z, frac, z)


# ══════════════════════════════════════════════════════════════════════════════
# 2. GEOMETRY / AFFINE / ORIENTATION / LABEL / CASE-ID GUARDS
# ══════════════════════════════════════════════════════════════════════════════


def test_validate_triplet_passes_and_respects_affine_tolerance() -> None:
    ref_aff = _las_affine()
    triplet = _make_triplet(affine=ref_aff)
    # Perturb nnunet affine by 5e-6 (< atol=1e-5 with rtol=0)
    aff_close = ref_aff.copy()
    aff_close[0, 3] += 5e-6
    triplet["nnunet"] = PredictionVolumeV2(
        model_name="nnunet",
        case_id="BraTS-GLI-02092-101",
        mask=triplet["nnunet"].mask,
        affine=aff_close,
    )
    res = validate_matched_prediction_triplet_v2(
        triplet,
        expected_case_id="BraTS-GLI-02092-101",
        reference_shape=(6, 6, 6),
        reference_affine=ref_aff,
        rtol=DEFAULT_AFFINE_RTOL_V2,
        atol=DEFAULT_AFFINE_ATOL_V2,
    )
    assert res["valid"] is True
    assert res["axcodes"] == ["L", "A", "S"]
    assert res["max_triplet_affine_abs_diff"] == pytest.approx(5e-6, abs=1e-9)
    assert res["max_reference_affine_abs_diff"] == pytest.approx(5e-6, abs=1e-9)


def test_validate_triplet_rejects_affine_mismatch_beyond_atol() -> None:
    ref_aff = _las_affine(tx=100.0)
    triplet = _make_triplet(affine=ref_aff)
    # 2e-5 exceeds atol=1e-5 (and rtol=0 prevents relative slack on tx=100.0)
    aff_bad = ref_aff.copy()
    aff_bad[0, 3] += 2e-5
    triplet["swin_unetr"] = PredictionVolumeV2(
        model_name="swin_unetr",
        case_id="BraTS-GLI-02092-101",
        mask=triplet["swin_unetr"].mask,
        affine=aff_bad,
    )
    with pytest.raises(ValueError, match="Affine mismatch"):
        validate_matched_prediction_triplet_v2(triplet, reference_affine=ref_aff)


def test_validate_triplet_rejects_nonfinite_affine_and_orientation_mismatch() -> None:
    triplet = _make_triplet()
    nan_aff = _las_affine()
    nan_aff[1, 3] = np.nan
    triplet["attention_unet"] = PredictionVolumeV2(
        model_name="attention_unet",
        case_id="BraTS-GLI-02092-101",
        mask=triplet["attention_unet"].mask,
        affine=nan_aff,
    )
    with pytest.raises(ValueError, match="non-finite"):
        validate_matched_prediction_triplet_v2(triplet)

    # Orientation mismatch: flip X axis from L to R (RAS vs LAS)
    triplet_orient = _make_triplet()
    ras_aff = _las_affine()
    ras_aff[0, 0] = 1.0
    triplet_orient["nnunet"] = PredictionVolumeV2(
        model_name="nnunet",
        case_id="BraTS-GLI-02092-101",
        mask=triplet_orient["nnunet"].mask,
        affine=ras_aff,
    )
    with pytest.raises(ValueError, match="Orientation mismatch"):
        validate_matched_prediction_triplet_v2(triplet_orient)


def test_validate_triplet_rejects_shape_label_missing_model_and_case_id_errors() -> None:
    # Shape mismatch
    t_shape = _make_triplet()
    t_shape["swin_unetr"] = PredictionVolumeV2(
        model_name="swin_unetr",
        case_id="BraTS-GLI-02092-101",
        mask=np.zeros((6, 6, 7), dtype=np.uint8),
        affine=_las_affine(),
    )
    with pytest.raises(ValueError, match="Shape mismatch"):
        validate_matched_prediction_triplet_v2(t_shape)

    # Reference shape mismatch
    with pytest.raises(ValueError, match="reference shape"):
        validate_matched_prediction_triplet_v2(_make_triplet(), reference_shape=(5, 6, 6))

    # Missing model
    t_missing = _make_triplet()
    del t_missing["swin_unetr"]
    with pytest.raises(ValueError, match="missing"):
        validate_matched_prediction_triplet_v2(t_missing)

    # Mismatched case_id within triplet
    t_cid = _make_triplet()
    t_cid["nnunet"] = PredictionVolumeV2(
        model_name="nnunet",
        case_id="BraTS-GLI-02092-102",
        mask=t_cid["nnunet"].mask,
        affine=_las_affine(),
    )
    with pytest.raises(ValueError, match="Mismatched case_id"):
        validate_matched_prediction_triplet_v2(t_cid)

    # Mismatched expected_case_id
    with pytest.raises(ValueError, match="expected_case_id"):
        validate_matched_prediction_triplet_v2(_make_triplet(), expected_case_id="BraTS-GLI-02092-102")

    # Invalid raw label (e.g., 6)
    t_lbl = _make_triplet()
    bad = t_lbl["attention_unet"].mask.copy()
    bad[0, 0, 0] = 6
    t_lbl["attention_unet"] = PredictionVolumeV2(
        model_name="attention_unet",
        case_id="BraTS-GLI-02092-101",
        mask=bad,
        affine=_las_affine(),
    )
    with pytest.raises(ValueError, match="Unexpected raw label"):
        validate_matched_prediction_triplet_v2(t_lbl)


def test_save_and_reload_fused_nifti_roundtrip(tmp_path: Path) -> None:
    aff = _las_affine()
    mask = np.zeros((8, 8, 8), dtype=np.uint8)
    mask[1:3, 1:3, 1:3] = 1
    mask[3:5, 3:5, 3:5] = 2
    mask[5:6, 5:6, 5:6] = 3
    mask[6:7, 6:7, 6:7] = 4

    out_p = save_fused_mask_nifti_v2(
        mask,
        reference_affine=aff,
        output_path=tmp_path / "SYN-001_ensemble_pred.nii.gz",
        case_id="SYN-001",
    )
    loaded = load_prediction_volume_v2(out_p, model_name="ensemble", case_id="SYN-001")
    np.testing.assert_array_equal(loaded.mask, mask)
    np.testing.assert_allclose(loaded.affine, aff, rtol=0.0, atol=1e-6)


# ══════════════════════════════════════════════════════════════════════════════
# 3. OUTER-TEST LOCK ENFORCEMENT
# ══════════════════════════════════════════════════════════════════════════════


def test_fold0_inner_val_partition_and_outer_test_lock() -> None:
    fold0 = load_fold0_inner_val_partition_v2(MANIFEST_PATH)
    assert len(fold0["val_cases"]) == 41
    assert len(fold0["val_patients"]) == 8
    assert len(fold0["test_cases_locked"]) == 41
    assert set(fold0["val_cases"]).isdisjoint(set(fold0["test_cases_locked"]))

    # Exact 41 inner-val cases pass
    checked = enforce_fold0_inner_val_only_v2(fold0["val_cases"], fold0, context="unit_test")
    assert checked == fold0["val_cases"]

    # Swapping 1 case for an outer-test case raises OUTER-TEST LOCK VIOLATION
    leaked = list(fold0["val_cases"][:-1]) + [fold0["test_cases_locked"][0]]
    with pytest.raises(ValueError, match="OUTER-TEST LOCK VIOLATION"):
        enforce_fold0_inner_val_only_v2(leaked, fold0, context="leak_test")

    # Missing a val case raises
    with pytest.raises(ValueError, match="missing="):
        enforce_fold0_inner_val_only_v2(fold0["val_cases"][:-1], fold0, context="missing_test")

    # Duplicate case ID raises
    with pytest.raises(ValueError, match="Duplicate"):
        enforce_fold0_inner_val_only_v2(fold0["val_cases"] + [fold0["val_cases"][0]], fold0)


# ══════════════════════════════════════════════════════════════════════════════
# 4. METRICS_V2 UNIFIED 337.0 MM SCORING & PREDECLARED UI GATE RULE
# ══════════════════════════════════════════════════════════════════════════════


def test_metrics_v2_scoring_on_fused_mask_uses_337_penalty() -> None:
    assert DEFAULT_HD95_PENALTY_MM == 337.0
    ref = np.zeros((10, 10, 10), dtype=np.uint8)
    ref[2:6, 2:6, 2:6] = 2  # SNFH present; ET, NETC, RC empty

    # Two models match ref, third misses SNFH and hallucinates RC (excluded from WT) -> majority vote recovers exact ref!
    a = ref.copy()
    n = ref.copy()
    s = np.zeros_like(ref)
    s[7:9, 7:9, 7:9] = 4  # false positive RC (not in WT)

    fused = fuse_hard_masks_majority_v2(a, n, s, tie_breaker="nnunet")["fused_mask"]
    cr_swin = evaluate_case_v2(
        s, ref, case_id="P1-101", patient_id="P1", spacing_mm=(1.0, 1.0, 1.0), penalty_hd95_mm=DEFAULT_HD95_PENALTY_MM
    )
    cr_ens = evaluate_case_v2(
        fused, ref, case_id="P1-101", patient_id="P1", spacing_mm=(1.0, 1.0, 1.0), penalty_hd95_mm=DEFAULT_HD95_PENALTY_MM
    )

    # SwinUNETR suffers 337.0 mm penalty on RC (FP on empty ref) and WT (FN empty pred)
    assert cr_swin["primary_regions"]["RC"]["hd95_penalized_mm"] == 337.0
    assert cr_swin["primary_regions"]["WT"]["hd95_penalized_mm"] == 337.0
    # Ensemble recovers exact match: Dice=1.0 across all 4 primary regions, 0.0 penalized HD95
    assert cr_ens["primary_macro_4"]["dice_all"] == pytest.approx(1.0)
    assert cr_ens["primary_macro_4"]["hd95_penalized_mm"] == pytest.approx(0.0)

    # Cohort aggregation with 2 patients works cleanly
    cr_ens2 = evaluate_case_v2(
        fused, ref, case_id="P2-101", patient_id="P2", spacing_mm=(1.0, 1.0, 1.0), penalty_hd95_mm=DEFAULT_HD95_PENALTY_MM
    )
    agg = aggregate_cohort_metrics_v2([cr_ens, cr_ens2], n_bootstrap=50, seed=2024)
    assert agg["primary_macro_4"]["dice_all"]["patient_averaged"]["mean"] == pytest.approx(1.0)


def _mock_model_summary(
    *,
    m4_all: float,
    m4_pres: float,
    m4_hd95_pen: float,
    et_fn: int = 9,
    et_overlap: int = 23,
    et_fp_scans: int = 0,
    et_fp_vox: int = 0,
    netc_overlap: int = 11,
    netc_fp_scans: int = 0,
    netc_fp_vox: int = 0,
    rc_fp_vox: int = 2945,
) -> Dict[str, Any]:
    return {
        "primary_macro_4": {
            "dice_all_patient_avg": {"mean": m4_all},
            "dice_present_ref_patient_avg": {"mean": m4_pres},
            "hd95_penalized_mm_patient_avg": {"mean": m4_hd95_pen},
        },
        "per_region": {
            "ET": {
                "spatial_overlap_and_fp": {
                    "n_empty_pred_fn_scans": et_fn,
                    "n_spatial_overlap_scans": et_overlap,
                    "n_empty_ref_fp_scans": et_fp_scans,
                    "total_empty_ref_fp_voxels": et_fp_vox,
                }
            },
            "NETC": {
                "spatial_overlap_and_fp": {
                    "n_spatial_overlap_scans": netc_overlap,
                    "n_empty_ref_fp_scans": netc_fp_scans,
                    "total_empty_ref_fp_voxels": netc_fp_vox,
                }
            },
            "RC": {
                "spatial_overlap_and_fp": {
                    "total_empty_ref_fp_voxels": rc_fp_vox,
                }
            },
        },
    }


def _mock_paired_patients(n_improved: int, n_total: int = 8) -> List[Dict[str, Any]]:
    rows = []
    for i in range(n_total):
        rows.append({"patient_id": f"P{i}", "delta_macro4_all": 0.01 if i < n_improved else -0.01})
    return rows


def test_ui_gate_decision_rule_pass_and_individual_fail_branches() -> None:
    nnu = _mock_model_summary(m4_all=0.7461, m4_pres=0.7620, m4_hd95_pen=58.31)

    # 1. Clean PASS (improves All-State + Present-Ref, satisfies all guardrails)
    ens_pass = _mock_model_summary(m4_all=0.7510, m4_pres=0.7700, m4_hd95_pen=55.00, et_fn=8, et_overlap=24, netc_overlap=12)
    g = evaluate_ensemble_ui_gate_v2(
        ensemble_summary=ens_pass,
        nnunet_summary=nnu,
        paired_patient_vs_nnunet=_mock_paired_patients(5),
        n_integrity_or_baseline_errors=0,
    )
    assert g["passed"] is True
    assert g["verdict"] == "UI Gate: PASS (eligible for experimental UI exposure)"
    assert g["failing_reasons"] == []

    # 2. Rule (a) FAIL: non-zero integrity/baseline error
    g_a = evaluate_ensemble_ui_gate_v2(
        ensemble_summary=ens_pass,
        nnunet_summary=nnu,
        paired_patient_vs_nnunet=_mock_paired_patients(5),
        n_integrity_or_baseline_errors=1,
    )
    assert g_a["passed"] is False
    assert g_a["verdict"] == "UI Gate: FAIL (withhold from UI)"
    assert g_a["rules"]["a_integrity_and_baseline_consistency"]["passed"] is False

    # 3. Rule (b) FAIL: Macro-4 All-State drops by -0.006 (< -0.005)
    ens_b = _mock_model_summary(m4_all=0.7400, m4_pres=0.7650, m4_hd95_pen=58.00)
    g_b = evaluate_ensemble_ui_gate_v2(
        ensemble_summary=ens_b,
        nnunet_summary=nnu,
        paired_patient_vs_nnunet=_mock_paired_patients(5),
        n_integrity_or_baseline_errors=0,
    )
    assert g_b["passed"] is False
    assert g_b["rules"]["b_no_material_degradation_vs_nnunet"]["passed"] is False

    # 4. Rule (c) FAIL: ET empty-ref FP > 100 vox (or > 1 scan)
    ens_c_et = _mock_model_summary(m4_all=0.7500, m4_pres=0.7700, m4_hd95_pen=55.00, et_fp_scans=1, et_fp_vox=101)
    g_c_et = evaluate_ensemble_ui_gate_v2(
        ensemble_summary=ens_c_et,
        nnunet_summary=nnu,
        paired_patient_vs_nnunet=_mock_paired_patients(5),
        n_integrity_or_baseline_errors=0,
    )
    assert g_c_et["passed"] is False
    assert g_c_et["rules"]["c_et_netc_rc_guardrails"]["et_empty_ref_fp"]["passed"] is False

    # 5. Rule (c) FAIL: RC empty-ref FP > 1.20x nnU-Net
    ens_c_rc = _mock_model_summary(m4_all=0.7500, m4_pres=0.7700, m4_hd95_pen=55.00, rc_fp_vox=4000)
    g_c_rc = evaluate_ensemble_ui_gate_v2(
        ensemble_summary=ens_c_rc,
        nnunet_summary=nnu,
        paired_patient_vs_nnunet=_mock_paired_patients(5),
        n_integrity_or_baseline_errors=0,
    )
    assert g_c_rc["passed"] is False
    assert g_c_rc["rules"]["c_et_netc_rc_guardrails"]["rc_empty_ref_fp_voxels"]["passed"] is False

    # 6. Rule (d) FAIL: slight degradation within tolerance (-0.002) with NO metric improved and only 3/8 patients improved
    ens_d_fail = _mock_model_summary(m4_all=0.7441, m4_pres=0.7600, m4_hd95_pen=59.50, et_overlap=23, netc_overlap=11)
    g_d_fail = evaluate_ensemble_ui_gate_v2(
        ensemble_summary=ens_d_fail,
        nnunet_summary=nnu,
        paired_patient_vs_nnunet=_mock_paired_patients(3),
        n_integrity_or_baseline_errors=0,
    )
    assert g_d_fail["passed"] is False
    assert g_d_fail["rules"]["d_improvement_or_patient_majority_parity"]["passed"] is False

    # 7. Rule (d) PASS via parity within 0.005 + >= 4/8 patient groups improved
    g_d_pass = evaluate_ensemble_ui_gate_v2(
        ensemble_summary=ens_d_fail,
        nnunet_summary=nnu,
        paired_patient_vs_nnunet=_mock_paired_patients(4),
        n_integrity_or_baseline_errors=0,
    )
    assert g_d_pass["passed"] is True
