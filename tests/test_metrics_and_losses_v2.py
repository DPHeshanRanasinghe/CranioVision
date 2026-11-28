"""
Focused Milestone 2C.1 tests using hand-calculable masks and synthetic cohorts:
  - Isolation of metrics_v2.py & losses_v2.py from legacy training/config modules
  - Hand-calculable binary & multi-class Dice and HD95:
      perfect overlap, partial overlap, complete miss, false positive on empty
      reference, empty prediction (FN), both empty (TN), anisotropic spacing,
      and tiny lesions (1 voxel & 12 voxels)
  - Primary 4 regions (ET, TC, WT, RC) reported separately from auxiliary
    atomic compartments (NETC, SNFH), with RC strictly excluded from TC/WT
  - Patient-averaged primary summaries, scan-level secondary summaries, and
    deterministic patient-clustered bootstrap confidence intervals
  - Configurable 5-class softmax Dice + CE baseline loss: exact hand-calculable
    values, background inclusion toggle, per_sample vs batch Dice, valid_mask
    padding exclusion (zero loss/grad leakage), finite loss & gradients across
    edge cases, and strict logits/probabilities/integer-label separation.
"""
from __future__ import annotations

import ast
import inspect
import math

import numpy as np
import pytest
import torch

import src.cranovision.training.losses_v2 as losses_mod
import src.cranovision.training.metrics_v2 as metrics_mod
from src.cranovision.training.losses_v2 import (
    DiceCELossConfigV2,
    SoftmaxDiceCELossV2,
    logits_to_labels_v2,
    logits_to_probabilities_v2,
    probabilities_to_labels_v2,
)
from src.cranovision.training.metrics_v2 import (
    AUXILIARY_REGIONS_V2,
    CASE_STATE_BOTH_EMPTY,
    CASE_STATE_BOTH_PRESENT,
    CASE_STATE_FN_EMPTY_PRED,
    CASE_STATE_FP_EMPTY_REF,
    DEFAULT_HD95_PENALTY_MM,
    PRIMARY_REGIONS_V2,
    aggregate_cohort_metrics_v2,
    compute_binary_region_metrics,
    evaluate_case_v2,
    extract_binary_surface_3d,
    metrics_spec_v2,
    patient_clustered_bootstrap_ci,
)


# ══════════════════════════════════════════════════════════════════════════════
# 1. ISOLATION & SPEC
# ══════════════════════════════════════════════════════════════════════════════

def test_metrics_and_losses_v2_isolated_from_legacy_modules():
    for mod in (metrics_mod, losses_mod):
        tree = ast.parse(inspect.getsource(mod))
        imported = set()
        refs = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module:
                imported.add(node.module)
                for a in node.names:
                    refs.add(a.name)
            elif isinstance(node, ast.Import):
                for a in node.names:
                    imported.add(a.name)
            elif isinstance(node, ast.Name):
                refs.add(node.id)
        for bad_mod in ("config", "metrics", "trainer", "src.cranovision.config", "src.cranovision.training.metrics"):
            assert bad_mod not in imported, f"Legacy module '{bad_mod}' imported in {mod.__name__}"
        for bad_sym in ("LABEL_MAP", "NUM_CLASSES", "DiceMetric", "HausdorffDistanceMetric"):
            assert bad_sym not in refs, f"Legacy symbol '{bad_sym}' referenced in {mod.__name__}"

    spec = metrics_spec_v2()
    assert list(spec["primary_regions"].keys()) == list(PRIMARY_REGIONS_V2)
    assert list(spec["auxiliary_regions"].keys()) == list(AUXILIARY_REGIONS_V2)
    assert "lesion-wise" in spec["metric_scope"]


# ══════════════════════════════════════════════════════════════════════════════
# 2. HAND-CALCULABLE BINARY DICE & HD95 EDGE CASES
# ══════════════════════════════════════════════════════════════════════════════

def test_binary_metrics_perfect_partial_miss_and_empty_states():
    shape = (16, 16, 16)

    # 1. Perfect overlap: 4x4x4 cube (64 voxels)
    cube_a = np.zeros(shape, dtype=bool)
    cube_a[4:8, 4:8, 4:8] = True
    m_perf = compute_binary_region_metrics(cube_a, cube_a)
    assert m_perf["state"] == CASE_STATE_BOTH_PRESENT
    assert m_perf["dice"] == pytest.approx(1.0)
    assert m_perf["dice_present_ref"] == pytest.approx(1.0)
    assert m_perf["hd95_mm"] == pytest.approx(0.0)
    assert m_perf["hd95_defined"] is True
    assert m_perf["hd95_penalized_mm"] == pytest.approx(0.0)
    assert m_perf["intersection_voxels"] == 64

    # 2. Partial overlap: shifted by +2 along X -> overlap 2x4x4 = 32; Dice = 64/128 = 0.5; max surface dist = 2.0 mm
    cube_b = np.zeros(shape, dtype=bool)
    cube_b[6:10, 4:8, 4:8] = True
    m_part = compute_binary_region_metrics(cube_b, cube_a, spacing_mm=(1.0, 1.0, 1.0))
    assert m_part["state"] == CASE_STATE_BOTH_PRESENT
    assert m_part["intersection_voxels"] == 32
    assert m_part["dice"] == pytest.approx(0.5)
    assert m_part["hd95_defined"] is True
    # Every surface voxel on the shifted face x=9 is 2.0 mm from x=7 (and x=4 is 2.0 mm from x=6),
    # and >5% of symmetric surface voxels lie on those shifted faces -> exact HD95 == 2.0 mm!
    assert m_part["hd95_mm"] == pytest.approx(2.0)
    assert m_part["hd95_penalized_mm"] == pytest.approx(2.0)

    # 3. Complete spatial miss: disjoint single voxels separated by 5 voxels along X
    p_miss = np.zeros(shape, dtype=bool)
    r_miss = np.zeros(shape, dtype=bool)
    r_miss[2, 8, 8] = True
    p_miss[7, 8, 8] = True
    m_miss = compute_binary_region_metrics(p_miss, r_miss, spacing_mm=(1.0, 1.0, 1.0))
    assert m_miss["state"] == CASE_STATE_BOTH_PRESENT
    assert m_miss["dice"] == pytest.approx(0.0)
    assert m_miss["hd95_defined"] is True
    assert m_miss["hd95_mm"] == pytest.approx(5.0)
    assert m_miss["hd95_penalized_mm"] == pytest.approx(5.0)

    # 4. Both empty (TN): Dice=1.0, dice_present_ref=None, HD95 undefined (None), penalized=0.0
    empty = np.zeros(shape, dtype=bool)
    m_tn = compute_binary_region_metrics(empty, empty)
    assert m_tn["state"] == CASE_STATE_BOTH_EMPTY
    assert m_tn["dice"] == pytest.approx(1.0)
    assert m_tn["dice_present_ref"] is None
    assert m_tn["hd95_mm"] is None
    assert m_tn["hd95_defined"] is False
    assert m_tn["hd95_penalized_mm"] == pytest.approx(0.0)

    # 5. False positive on empty reference: Dice=0.0, dice_present_ref=None, HD95 undefined, penalized=374.0
    m_fp = compute_binary_region_metrics(cube_a, empty)
    assert m_fp["state"] == CASE_STATE_FP_EMPTY_REF
    assert m_fp["dice"] == pytest.approx(0.0)
    assert m_fp["dice_present_ref"] is None
    assert m_fp["hd95_mm"] is None
    assert m_fp["hd95_defined"] is False
    assert m_fp["hd95_penalized_mm"] == pytest.approx(DEFAULT_HD95_PENALTY_MM)
    assert m_fp["fp_voxels"] == 64
    assert m_fp["pred_volume_cm3"] == pytest.approx(0.064)

    # 6. Empty prediction on non-empty reference (FN): Dice=0.0, dice_present_ref=0.0, HD95 undefined, penalized=374.0
    m_fn = compute_binary_region_metrics(empty, cube_a)
    assert m_fn["state"] == CASE_STATE_FN_EMPTY_PRED
    assert m_fn["dice"] == pytest.approx(0.0)
    assert m_fn["dice_present_ref"] == pytest.approx(0.0)
    assert m_fn["hd95_mm"] is None
    assert m_fn["hd95_defined"] is False
    assert m_fn["hd95_penalized_mm"] == pytest.approx(DEFAULT_HD95_PENALTY_MM)
    assert m_fn["fn_voxels"] == 64


def test_anisotropic_spacing_and_tiny_lesions():
    shape = (16, 16, 16)
    spacing = (2.0, 1.5, 3.0)  # voxel volume = 9.0 mm^3 = 0.009 cm^3

    # Single-voxel tiny lesion at (3, 4, 5) vs shifted predictions along each axis & 3D diagonal
    ref = np.zeros(shape, dtype=bool)
    ref[3, 4, 5] = True
    assert int(extract_binary_surface_3d(ref).sum()) == 1

    # Shift +3 along X -> 3 * 2.0 = 6.0 mm
    px = np.zeros(shape, dtype=bool); px[6, 4, 5] = True
    mx = compute_binary_region_metrics(px, ref, spacing_mm=spacing)
    assert mx["dice"] == pytest.approx(0.0)
    assert mx["hd95_mm"] == pytest.approx(6.0)
    assert mx["ref_volume_cm3"] == pytest.approx(0.009)

    # Shift +2 along Y -> 2 * 1.5 = 3.0 mm
    py = np.zeros(shape, dtype=bool); py[3, 6, 5] = True
    assert compute_binary_region_metrics(py, ref, spacing_mm=spacing)["hd95_mm"] == pytest.approx(3.0)

    # Shift +4 along Z -> 4 * 3.0 = 12.0 mm
    pz = np.zeros(shape, dtype=bool); pz[3, 4, 9] = True
    assert compute_binary_region_metrics(pz, ref, spacing_mm=spacing)["hd95_mm"] == pytest.approx(12.0)

    # 3D diagonal shift (+1, +1, +1) -> sqrt(2^2 + 1.5^2 + 3^2) = sqrt(15.25) mm
    pd = np.zeros(shape, dtype=bool); pd[4, 5, 6] = True
    assert compute_binary_region_metrics(pd, ref, spacing_mm=spacing)["hd95_mm"] == pytest.approx(math.sqrt(15.25))

    # Tiny 12-voxel lesion (2x2x3 block): 6/12 overlap -> exact Dice = 0.5, surface distance <= 1.0 mm
    r12 = np.zeros(shape, dtype=bool); r12[5:7, 5:7, 5:8] = True
    p12 = np.zeros(shape, dtype=bool); p12[5:7, 5:7, 6:9] = True  # shifted +1 along Z (overlap 2x2x2=8 -> wait: z=6,7 -> 2x2x2=8!)
    m12 = compute_binary_region_metrics(p12, r12, spacing_mm=(1.0, 1.0, 1.0))
    assert m12["ref_voxels"] == 12 and m12["pred_voxels"] == 12 and m12["intersection_voxels"] == 8
    assert m12["dice"] == pytest.approx(16.0 / 24.0)
    assert m12["hd95_mm"] == pytest.approx(1.0)

    # Lesion touching volume edge x=0 still retains valid surface
    r_edge = np.zeros(shape, dtype=bool); r_edge[0:2, 0:2, 0:2] = True
    assert int(extract_binary_surface_3d(r_edge).sum()) == 8


# ══════════════════════════════════════════════════════════════════════════════
# 3. FIVE-CLASS REGION EVALUATION & RC EXCLUSION
# ══════════════════════════════════════════════════════════════════════════════

def test_evaluate_case_primary_vs_auxiliary_and_rc_excluded_from_tc_wt():
    shape = (12, 12, 12)
    ref = np.zeros(shape, dtype=np.uint8)
    ref[1:3, 1:3, 1:3] = 1   # 8 NETC
    ref[3:5, 1:3, 1:3] = 2   # 8 SNFH
    ref[5:7, 1:3, 1:3] = 3   # 8 ET
    ref[7:9, 1:3, 1:3] = 4   # 8 RC

    # Predict NETC, SNFH, ET perfectly, but MISS RC completely (set RC to 0)
    pred = ref.copy()
    pred[pred == 4] = 0

    res = evaluate_case_v2(pred, ref, case_id="case-1", patient_id="P1")
    assert set(res["primary_regions"].keys()) == {"ET", "TC", "WT", "RC"}
    assert set(res["auxiliary_regions"].keys()) == {"NETC", "SNFH"}

    # Missing RC MUST NOT degrade ET, TC, WT, NETC, or SNFH!
    for r in ("ET", "TC", "WT"):
        assert res["primary_regions"][r]["dice"] == pytest.approx(1.0)
        assert res["primary_regions"][r]["hd95_mm"] == pytest.approx(0.0)
    for r in ("NETC", "SNFH"):
        assert res["auxiliary_regions"][r]["dice"] == pytest.approx(1.0)
        assert res["auxiliary_regions"][r]["hd95_mm"] == pytest.approx(0.0)

    # RC is a false negative (empty prediction)
    rc = res["primary_regions"]["RC"]
    assert rc["state"] == CASE_STATE_FN_EMPTY_PRED
    assert rc["dice"] == pytest.approx(0.0)
    assert rc["hd95_mm"] is None and rc["hd95_defined"] is False
    assert rc["hd95_penalized_mm"] == pytest.approx(DEFAULT_HD95_PENALTY_MM)

    # Primary macro-4 averages ONLY ET, TC, WT, RC: (1 + 1 + 1 + 0) / 4 = 0.75
    assert res["primary_macro_4"]["dice_all"] == pytest.approx(0.75)
    assert res["primary_macro_4"]["n_primary_regions_hd95_defined"] == 3
    assert res["primary_macro_4"]["hd95_defined_mm"] == pytest.approx(0.0)
    assert res["primary_macro_4"]["hd95_penalized_mm"] == pytest.approx(DEFAULT_HD95_PENALTY_MM / 4.0)

    # Invalid label value (5) rejected strictly
    bad = ref.copy(); bad[0, 0, 0] = 5
    with pytest.raises(ValueError, match="Unexpected raw label"):
        evaluate_case_v2(bad, ref, case_id="bad", patient_id="P1")


# ══════════════════════════════════════════════════════════════════════════════
# 4. PATIENT-AVERAGED PRIMARY vs SCAN-LEVEL SECONDARY & CLUSTERED BOOTSTRAP
# ══════════════════════════════════════════════════════════════════════════════

def test_patient_averaged_primary_vs_scan_level_and_clustered_bootstrap():
    # Patient A has 4 visits (all 1.0), Patient B has 1 visit (0.0)
    # Patient-averaged primary mean = (1.0 + 0.0)/2 = 0.50; scan-level mean = 4/5 = 0.80!
    clusters = {"P_A": [1.0, 1.0, 1.0, 1.0], "P_B": [0.0]}
    boot1 = patient_clustered_bootstrap_ci(clusters, n_bootstrap=1000, confidence_level=0.95, seed=2024)
    boot2 = patient_clustered_bootstrap_ci(clusters, n_bootstrap=1000, confidence_level=0.95, seed=2024)
    assert boot1 == boot2

    pa = boot1["patient_averaged"]
    sl = boot1["scan_level"]
    assert pa["mean"] == pytest.approx(0.50)
    assert pa["n_patients_total"] == 2 and pa["n_patients_contributing"] == 2
    assert sl["mean"] == pytest.approx(0.80)
    assert sl["n_scans_contributing"] == 5
    assert 0.0 <= pa["ci_low"] <= pa["mean"] <= pa["ci_high"] <= 1.0
    assert 0.0 <= sl["ci_low"] <= sl["mean"] <= sl["ci_high"] <= 1.0

    # End-to-end cohort aggregation with mixed states across 3 patients (unequal visits)
    shape = (10, 10, 10)
    ref_full = np.zeros(shape, dtype=np.uint8)
    ref_full[2:4, 2:4, 2:4] = 3  # 8 ET
    ref_full[4:6, 2:4, 2:4] = 2  # 8 SNFH
    ref_empty_et = np.zeros(shape, dtype=np.uint8)
    ref_empty_et[4:6, 2:4, 2:4] = 2

    cases = [
        # P1: 4 visits, all perfect (ET present & exact)
        *[evaluate_case_v2(ref_full, ref_full, case_id=f"P1-{i}", patient_id="P1") for i in range(4)],
        # P2: 1 visit, ET present but missed completely (FN)
        evaluate_case_v2(ref_empty_et, ref_full, case_id="P2-0", patient_id="P2"),
        # P3: 1 visit, ET absent in both ref & pred (both_empty TN)
        evaluate_case_v2(ref_empty_et, ref_empty_et, case_id="P3-0", patient_id="P3"),
    ]
    agg = aggregate_cohort_metrics_v2(cases, n_bootstrap=500, seed=2024)
    assert agg["n_patients"] == 3 and agg["n_scans"] == 6

    et = agg["primary_regions"]["ET"]
    # ET dice_all: P1=1.0, P2=0.0, P3=1.0 -> patient mean = 2/3; scan mean = 5/6
    assert et["dice_all"]["patient_averaged"]["mean"] == pytest.approx(2.0 / 3.0)
    assert et["dice_all"]["scan_level"]["mean"] == pytest.approx(5.0 / 6.0)
    # ET dice_present_ref excludes P3 (both_empty): P1=1.0, P2=0.0 -> patient mean = 0.50; scan mean = 4/5 = 0.80
    assert et["dice_present_ref"]["patient_averaged"]["mean"] == pytest.approx(0.50)
    assert et["dice_present_ref"]["patient_averaged"]["n_patients_contributing"] == 2
    assert et["dice_present_ref"]["scan_level"]["mean"] == pytest.approx(0.80)
    # ET HD95 defined only on P1's 4 scans (both_present); undefined on P2 (FN) & P3 (TN)
    assert et["state_counts"]["n_hd95_defined"] == 4
    assert et["state_counts"]["n_hd95_undefined"] == 2
    assert et["state_counts"]["empty_ref_specificity"] == pytest.approx(1.0)
    assert et["state_counts"]["nonempty_pred_rate_on_present_ref"] == pytest.approx(4.0 / 5.0)
    assert et["hd95_defined_mm"]["patient_averaged"]["mean"] == pytest.approx(0.0)
    assert et["hd95_defined_mm"]["patient_averaged"]["n_patients_contributing"] == 1
    # Penalized HD95: P1=0.0, P2=337.0, P3=0.0 -> patient mean = 337/3
    assert et["hd95_penalized_mm"]["patient_averaged"]["mean"] == pytest.approx(DEFAULT_HD95_PENALTY_MM / 3.0)


def test_disjoint_mask_has_zero_dice_but_unit_nonempty_pred_rate():
    """
    Explicitly verify that nonempty_pred_rate_on_present_ref measures ONLY
    whether a non-empty prediction was emitted on reference-positive scans,
    NOT spatially correct lesion detection (disjoint prediction -> Dice=0,
    finite HD95>0, yet nonempty_pred_rate_on_present_ref=1.0).
    """
    shape = (12, 12, 12)
    ref = np.zeros(shape, dtype=np.uint8)
    ref[1:3, 1:3, 1:3] = 3     # 8 ET voxels near origin
    pred = np.zeros(shape, dtype=np.uint8)
    pred[9:11, 9:11, 9:11] = 3  # 8 ET voxels completely disjoint from ref

    c_disjoint = evaluate_case_v2(pred, ref, case_id="DISJOINT-1", patient_id="P_DISJ")
    et_case = c_disjoint["primary_regions"]["ET"]
    assert et_case["state"] == CASE_STATE_BOTH_PRESENT
    assert et_case["dice"] == pytest.approx(0.0)
    assert et_case["hd95_defined"] is True and et_case["hd95_mm"] > 0.0

    agg = aggregate_cohort_metrics_v2([c_disjoint], n_bootstrap=100, seed=2024)
    et_agg = agg["primary_regions"]["ET"]
    assert et_agg["dice_present_ref"]["patient_averaged"]["mean"] == pytest.approx(0.0)
    assert et_agg["state_counts"]["nonempty_pred_rate_on_present_ref"] == pytest.approx(1.0)


def test_aggregation_rejects_duplicate_missing_null_blank_and_invalid_ids():
    shape = (8, 8, 8)
    mask = np.zeros(shape, dtype=np.uint8)
    mask[2:4, 2:4, 2:4] = 3
    ok_a = evaluate_case_v2(mask, mask, case_id="CASE-A", patient_id="PAT-1")
    ok_b = evaluate_case_v2(mask, mask, case_id="CASE-A", patient_id="PAT-2")

    # 1. Duplicate case_id rejected
    with pytest.raises(ValueError, match="duplicate case_id"):
        aggregate_cohort_metrics_v2([ok_a, ok_b], n_bootstrap=50)

    # 2. Missing case_id / patient_id key rejected
    no_cid = {k: v for k, v in ok_a.items() if k != "case_id"}
    with pytest.raises(ValueError, match="missing required 'case_id'"):
        aggregate_cohort_metrics_v2([no_cid], n_bootstrap=50)
    no_pid = {k: v for k, v in ok_a.items() if k != "patient_id"}
    with pytest.raises(ValueError, match="missing required 'patient_id'"):
        aggregate_cohort_metrics_v2([no_pid], n_bootstrap=50)

    # 3. None (null), blank, whitespace-only, int, and bool rejected BEFORE string coercion
    for bad_val in (None, "", "   ", 123, True, 3.14):
        with pytest.raises(ValueError, match="'case_id'"):
            aggregate_cohort_metrics_v2([{**ok_a, "case_id": bad_val}], n_bootstrap=50)
        with pytest.raises(ValueError, match="'patient_id'"):
            aggregate_cohort_metrics_v2([{**ok_a, "patient_id": bad_val}], n_bootstrap=50)

    # 4. patient_clustered_bootstrap_ci also rejects invalid/blank patient keys
    for bad_key in (None, "", "  ", 42):
        with pytest.raises(ValueError, match="'patient_id'"):
            patient_clustered_bootstrap_ci({bad_key: [1.0]}, n_bootstrap=50)  # type: ignore[dict-item]


# ══════════════════════════════════════════════════════════════════════════════
# 5. FIVE-CLASS SOFTMAX DICE + CROSS-ENTROPY BASELINE LOSS
# ══════════════════════════════════════════════════════════════════════════════

def test_softmax_dice_ce_loss_hand_calculable_values_and_config_options():
    # Shape: (B=1, C=5, 4, 4, 4) = 64 voxels
    # Put 16 voxels of class 0, 12 of class 1, 12 of class 2, 12 of class 3, 12 of class 4
    tgt = torch.zeros((1, 1, 4, 4, 4), dtype=torch.long)
    tgt[0, 0, 1, :, :3] = 1   # 12 NETC
    tgt[0, 0, 2, :, :3] = 2   # 12 SNFH
    tgt[0, 0, 3, :, :3] = 3   # 12 ET
    tgt[0, 0, 0, :, :3] = 4   # 12 RC
    # Remaining 16 voxels are 0 (BG)

    # 1. Uniform zero logits -> exact CE = ln(5); softmax prob = 0.2 everywhere
    #    For each foreground class (12 target voxels, sum(p)=64*0.2=12.8, inter=12*0.2=2.4):
    #    Dice = (2*2.4 + 1e-5) / (12.8 + 12 + 1e-5) = 4.80001 / 24.80001
    logits_zero = torch.zeros((1, 5, 4, 4, 4), dtype=torch.float32, requires_grad=True)
    loss_fn = SoftmaxDiceCELossV2(DiceCELossConfigV2(include_background_in_dice=False))
    comp = loss_fn(logits_zero, tgt, return_components=True)

    expected_ce = math.log(5.0)
    expected_fg_dice = (2.0 * 2.4 + 1e-5) / (12.8 + 12.0 + 1e-5)
    expected_dice_loss = 1.0 - expected_fg_dice
    assert comp["ce_loss"].item() == pytest.approx(expected_ce, rel=1e-5)
    assert comp["dice_loss"].item() == pytest.approx(expected_dice_loss, rel=1e-5)
    assert comp["loss"].item() == pytest.approx(expected_ce + expected_dice_loss, rel=1e-5)
    assert set(comp["per_class_dice"].keys()) == {"NETC", "SNFH", "ET", "RC"}

    # 2. High-confidence correct logits -> CE ~ 0, Dice ~ 1, total loss < 1e-4
    logits_perf = torch.zeros((1, 5, 4, 4, 4), dtype=torch.float32)
    for c in range(5):
        logits_perf[0, c][tgt[0, 0] == c] = 20.0
    comp_p = loss_fn(logits_perf, tgt, return_components=True)
    assert comp_p["ce_loss"].item() < 1e-5
    assert comp_p["dice_loss"].item() < 1e-5
    assert comp_p["loss"].item() < 1e-4

    # 3. include_background_in_dice=True includes all 5 classes including BG
    loss_bg = SoftmaxDiceCELossV2(DiceCELossConfigV2(include_background_in_dice=True))
    comp_bg = loss_bg(logits_zero, tgt, return_components=True)
    assert set(comp_bg["per_class_dice"].keys()) == {"BG", "NETC", "SNFH", "ET", "RC"}
    expected_bg_dice = (2.0 * (16 * 0.2) + 1e-5) / (12.8 + 16.0 + 1e-5)
    assert comp_bg["per_class_dice"]["BG"] == pytest.approx(expected_bg_dice, rel=1e-5)

    # 4. batch vs per_sample mode on 2-sample batch with absent class in sample 1
    tgt2 = torch.zeros((2, 1, 4, 4, 4), dtype=torch.long)
    tgt2[0, 0, :2, :2, :2] = 3  # sample 0 has ET; sample 1 is all BG
    logits2 = torch.randn((2, 5, 4, 4, 4), generator=torch.Generator().manual_seed(7))
    l_ps = SoftmaxDiceCELossV2(DiceCELossConfigV2(dice_mode="per_sample"))(logits2, tgt2)
    l_bt = SoftmaxDiceCELossV2(DiceCELossConfigV2(dice_mode="batch"))(logits2, tgt2)
    assert torch.isfinite(l_ps) and torch.isfinite(l_bt)
    assert not torch.isclose(l_ps, l_bt)


def test_excluding_bg_class_does_not_exclude_padded_voxels_without_valid_mask():
    """
    Demonstrate that include_background_in_dice=False excludes class 0 (BG)
    from the Dice class loop, NOT padded voxels from the spatial denominator:
      - Without valid_mask, perturbing foreground logits in padded voxels
        changes BOTH dice_loss and ce_loss and yields non-zero gradients there.
      - With an explicit padding-validity valid_mask, perturbing padded voxels
        changes NEITHER dice_loss NOR ce_loss and yields exact 0.0 gradients there.
    """
    tgt = torch.zeros((1, 1, 6, 6, 6), dtype=torch.long)
    tgt[0, 0, 2:4, 2:4, 2:4] = 3  # 8 ET voxels inside unpadded interior
    padding_valid_mask = torch.zeros((1, 1, 6, 6, 6), dtype=torch.bool)
    padding_valid_mask[0, 0, 1:5, 1:5, 1:5] = True  # unpadded interior (includes unpadded BG + ET)

    g = torch.Generator().manual_seed(321)
    logits_base = torch.randn((1, 5, 6, 6, 6), generator=g)
    logits_perturbed = logits_base.clone()
    # Predict strong ET (class 3) on padded border slice x=0 (outside padding_valid_mask)
    logits_perturbed[0, 3, 0, :, :] = 12.0

    loss_fn = SoftmaxDiceCELossV2(DiceCELossConfigV2(include_background_in_dice=False))

    # Case A: valid_mask=None -> padded voxels DO affect foreground dice_loss AND ce_loss!
    l_base_nomask = logits_base.clone().requires_grad_(True)
    c_base_nm = loss_fn(l_base_nomask, tgt, valid_mask=None, return_components=True)
    c_pert_nm = loss_fn(logits_perturbed, tgt, valid_mask=None, return_components=True)
    assert not torch.isclose(c_base_nm["dice_loss"], c_pert_nm["dice_loss"])
    assert not torch.isclose(c_base_nm["ce_loss"], c_pert_nm["ce_loss"])
    assert c_pert_nm["dice_loss"].item() > c_base_nm["dice_loss"].item()
    c_base_nm["loss"].backward()
    assert float(l_base_nomask.grad[:, :, 0, :, :].abs().sum().item()) > 0.0

    # Case B: explicit padding-validity valid_mask -> padded voxels excluded from BOTH losses!
    l_base_masked = logits_base.clone().requires_grad_(True)
    c_base_m = loss_fn(l_base_masked, tgt, valid_mask=padding_valid_mask, return_components=True)
    c_pert_m = loss_fn(logits_perturbed, tgt, valid_mask=padding_valid_mask, return_components=True)
    assert torch.allclose(c_base_m["dice_loss"], c_pert_m["dice_loss"], atol=1e-6)
    assert torch.allclose(c_base_m["ce_loss"], c_pert_m["ce_loss"], atol=1e-6)
    assert torch.allclose(c_base_m["loss"], c_pert_m["loss"], atol=1e-6)
    c_base_m["loss"].backward()
    assert float(l_base_masked.grad[:, :, 0, :, :].abs().sum().item()) == 0.0


def test_loss_padding_valid_mask_gradients_and_type_guards():
    # Valid interior [1:5, 1:5, 1:5], padded border outside
    tgt = torch.zeros((1, 1, 6, 6, 6), dtype=torch.long)
    tgt[0, 0, 2:4, 2:4, 2:4] = 3  # 8 ET voxels inside valid region
    valid_mask = torch.zeros((1, 1, 6, 6, 6), dtype=torch.bool)
    valid_mask[0, 0, 1:5, 1:5, 1:5] = True

    g = torch.Generator().manual_seed(123)
    logits_a = torch.randn((1, 5, 6, 6, 6), generator=g, requires_grad=True)
    logits_b = logits_a.detach().clone()
    # Wildly perturb padded voxels outside valid_mask -> masked loss MUST be identical!
    logits_b[:, :, 0, :, :] = 15.0
    logits_b.requires_grad_(True)

    loss_fn = SoftmaxDiceCELossV2()
    la = loss_fn(logits_a, tgt, valid_mask=valid_mask)
    lb = loss_fn(logits_b, tgt, valid_mask=valid_mask)
    assert torch.allclose(la, lb, atol=1e-6)

    # Backward: finite gradients, non-zero inside valid_mask, EXACTLY ZERO outside valid_mask!
    la.backward()
    assert logits_a.grad is not None and torch.isfinite(logits_a.grad).all()
    assert float(logits_a.grad[:, :, 1:5, 1:5, 1:5].abs().sum().item()) > 0.0
    assert float(logits_a.grad[:, :, 0, :, :].abs().sum().item()) == 0.0

    # Tiny 1-voxel ET & all-empty-BG targets both produce finite loss & finite gradients
    for name, t_edge in (
        ("all_bg", torch.zeros((1, 1, 4, 4, 4), dtype=torch.long)),
        ("tiny_1vox", torch.zeros((1, 1, 4, 4, 4), dtype=torch.long)),
    ):
        if name == "tiny_1vox":
            t_edge[0, 0, 2, 2, 2] = 3
        lg = torch.randn((1, 5, 4, 4, 4), requires_grad=True)
        lv = loss_fn(lg, t_edge)
        lv.backward()
        assert torch.isfinite(lv) and lg.grad is not None and torch.isfinite(lg.grad).all()

    # Conversion helpers keep logits / probabilities / integer labels strictly distinct
    raw_lg = torch.randn((1, 5, 4, 4, 4))
    probs = logits_to_probabilities_v2(raw_lg)
    assert torch.allclose(probs.sum(dim=1), torch.ones((1, 4, 4, 4)), atol=1e-5)
    lbl_from_p = probabilities_to_labels_v2(probs)
    lbl_from_l = logits_to_labels_v2(raw_lg)
    assert lbl_from_p.dtype == torch.long and torch.equal(lbl_from_p, lbl_from_l)

    # Strict input rejection
    with pytest.raises(TypeError, match="integer class indices"):
        loss_fn(raw_lg, tgt[:, :, :4, :4, :4].float())
    with pytest.raises(TypeError, match="integer class indices"):
        loss_fn(raw_lg, torch.zeros((1, 1, 4, 4, 4), dtype=torch.bool))
    bad_tgt = torch.zeros((1, 1, 4, 4, 4), dtype=torch.long); bad_tgt[0, 0, 0, 0, 0] = 5
    with pytest.raises(ValueError, match="out-of-range"):
        loss_fn(raw_lg, bad_tgt)
    nan_lg = raw_lg.clone(); nan_lg[0, 0, 0, 0, 0] = float("nan")
    with pytest.raises(ValueError, match="non-finite"):
        loss_fn(nan_lg, torch.zeros((1, 1, 4, 4, 4), dtype=torch.long))
    with pytest.raises(ValueError, match="zero True voxels"):
        loss_fn(raw_lg, torch.zeros((1, 1, 4, 4, 4), dtype=torch.long), valid_mask=torch.zeros((1, 1, 4, 4, 4), dtype=torch.bool))
