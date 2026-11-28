"""
Focused unit & invariant tests for Milestone 2A:
  - Canonical 5-class BraTS-GLI 2024 label specification (labels_v2.py)
  - Deterministic patient-grouped 5-fold CV manifest generation & verification (patient_splits.py)
  - Isolation from legacy config.LABEL_MAP and legacy data_split.json
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pytest
import torch

import src.cranovision.config as legacy_config
from src.cranovision.data.labels_v2 import (
    EVAL_REGIONS_V2,
    LABEL_DEFINITIONS_V2,
    LABEL_SCHEMA_VERSION,
    NUM_CLASSES_V2,
    RAW_LABEL_MAP_V2,
    VALID_RAW_LABELS_V2,
    ValidateRawLabelsV2d,
    build_region_masks,
    label_schema_to_dict,
    summarize_mask_labels_and_regions,
    validate_raw_labels,
)
from src.cranovision.data.patient_splits import (
    DEFAULT_MANIFEST_PATH,
    OUTER_TEST_LOCK_POLICY,
    compute_manifest_structure_sha256,
    generate_patient_grouped_5fold_manifest,
    load_case_records_from_inventory,
    plot_patient_by_fold_splits,
    verify_patient_grouped_manifest,
)


# ══════════════════════════════════════════════════════════════════════════════
# 1. FIVE-CLASS SPECIFICATION & UNEXPECTED LABEL REJECTION
# ══════════════════════════════════════════════════════════════════════════════

def test_five_class_spec_and_composite_regions_exclude_rc():
    assert NUM_CLASSES_V2 == 5
    assert VALID_RAW_LABELS_V2 == frozenset({0, 1, 2, 3, 4})
    assert RAW_LABEL_MAP_V2 == {0: 0, 1: 1, 2: 2, 3: 3, 4: 4}
    assert EVAL_REGIONS_V2 == {
        "ET": frozenset({3}),
        "TC": frozenset({1, 3}),
        "WT": frozenset({1, 2, 3}),
        "RC": frozenset({4}),
    }

    mask = np.zeros((8, 8, 8), dtype=np.int16)
    mask[0:2, 0:2, 0:2] = 1  # 8 NETC
    mask[2:4, 0:2, 0:2] = 2  # 8 SNFH
    mask[4:6, 0:2, 0:2] = 3  # 8 ET
    mask[6:8, 0:2, 0:2] = 4  # 8 RC

    # Numpy path
    rm_np = build_region_masks(mask)
    assert int(rm_np["ET"].sum()) == 8
    assert int(rm_np["TC"].sum()) == 16   # NETC (8) + ET (8); RC strictly excluded!
    assert int(rm_np["WT"].sum()) == 24   # NETC (8) + SNFH (8) + ET (8); RC strictly excluded!
    assert int(rm_np["RC"].sum()) == 8
    assert not np.any(rm_np["TC"] & rm_np["RC"])
    assert not np.any(rm_np["WT"] & rm_np["RC"])

    # Torch path preserves torch.bool tensor
    rm_t = build_region_masks(torch.from_numpy(mask))
    assert rm_t["TC"].dtype == torch.bool
    assert int(rm_t["TC"].sum().item()) == 16
    assert int(rm_t["WT"].sum().item()) == 24
    assert int(rm_t["RC"].sum().item()) == 8

    # Summary helper
    summary = summarize_mask_labels_and_regions(mask, voxel_volume_mm3=2.0)
    assert summary["schema_version"] == LABEL_SCHEMA_VERSION
    assert summary["raw_voxels"] == {"BG": 480, "NETC": 8, "SNFH": 8, "ET": 8, "RC": 8}
    assert summary["region_voxels"] == {"ET": 8, "TC": 16, "WT": 24, "RC": 8}
    assert summary["region_volumes_cm3"]["TC"] == pytest.approx(16 * 0.002)
    assert summary["region_volumes_cm3"]["WT"] == pytest.approx(24 * 0.002)

    # Serializable schema dict & ET description consistency with reviewed notebook
    assert LABEL_DEFINITIONS_V2[3].description == "Contrast-enhancing tissue on post-contrast T1c."
    schema_d = label_schema_to_dict()
    assert schema_d["classes"]["3"]["description"] == "Contrast-enhancing tissue on post-contrast T1c."
    assert schema_d["rc_excluded_from_tc_and_wt"] is True
    assert schema_d["reject_unexpected_labels"] is True


def test_validate_raw_labels_rejects_unexpected_fractional_nonfinite_and_bool():
    # Unexpected integer labels (5, -1)
    for bad_val in (5, -1, 99):
        arr = np.array([0, 1, 2, 3, 4, bad_val], dtype=np.int16)
        with pytest.raises(ValueError, match="Unexpected raw label"):
            validate_raw_labels(arr, context="bad_int_case")
        with pytest.raises(ValueError, match="Unexpected raw label"):
            build_region_masks(arr, context="bad_int_case")

    # Fractional float label
    frac = np.array([0.0, 1.0, 2.5, 3.0], dtype=np.float32)
    with pytest.raises(ValueError, match="non-integer"):
        validate_raw_labels(frac, context="frac_case")

    # NaN / Inf
    nan_arr = np.array([0.0, np.nan, 2.0], dtype=np.float32)
    with pytest.raises(ValueError, match="non-finite"):
        validate_raw_labels(nan_arr)

    inf_arr = np.array([0.0, np.inf, 2.0], dtype=np.float32)
    with pytest.raises(ValueError, match="non-finite"):
        validate_raw_labels(inf_arr)

    # Boolean mask rejected
    with pytest.raises(ValueError, match="bool"):
        validate_raw_labels(np.array([True, False], dtype=bool))

    # Dict transform accepts valid 0..4 and rejects unexpected 6
    tx = ValidateRawLabelsV2d(keys=("label",), allow_missing_keys=True)
    ok = tx({"case_id": "BraTS-GLI-00001-100", "label": np.array([0, 1, 2, 3, 4], dtype=np.int16)})
    assert ok["label"].tolist() == [0, 1, 2, 3, 4]
    # Missing key is no-op when allow_missing_keys=True
    assert tx({"image": np.zeros((4, 4))})["image"].shape == (4, 4)

    with pytest.raises(ValueError, match="BraTS-GLI-00001-100:label"):
        tx({"case_id": "BraTS-GLI-00001-100", "label": np.array([0, 1, 6], dtype=np.int16)})


def test_isolation_from_legacy_config():
    """Milestone 2A must not mutate legacy config.LABEL_MAP or NUM_CLASSES."""
    assert legacy_config.LABEL_MAP == {0: 0, 2: 1, 3: 2, 4: 3}
    assert legacy_config.NUM_CLASSES == 4


# ══════════════════════════════════════════════════════════════════════════════
# 2. DETERMINISTIC PATIENT-GROUPED 5-FOLD SPLITS & INVARIANT CHECKS
# ══════════════════════════════════════════════════════════════════════════════

def _make_synthetic_cohort_records(n_patients: int = 39) -> List[Dict[str, Any]]:
    records: List[Dict[str, Any]] = []
    for p_idx in range(n_patients):
        pid = f"BraTS-GLI-{20000 + p_idx:05d}"
        # Mimic real longitudinal counts (4..10 scans/patient)
        n_tp = 4 + (p_idx % 5) + (2 if p_idx == 0 else 0)
        for t in range(n_tp):
            cid = f"{pid}-{100 + t:03d}"
            records.append(
                {
                    "case_id": cid,
                    "patient_id": pid,
                    "timepoint": 100 + t,
                    "has_netc": int((p_idx + t) % 3 == 0),
                    "has_snfh": 1,
                    "has_et": int((p_idx + t) % 5 != 0),
                    "has_rc": int(p_idx % 7 != 0),
                }
            )
    return records


def test_patient_grouped_5fold_invariants_and_reproducibility(tmp_path: Path):
    records = _make_synthetic_cohort_records(n_patients=39)

    m1 = generate_patient_grouped_5fold_manifest(records, n_folds=5, seed=2024)
    # Reversing input row order MUST produce an identical split structure & SHA-256
    m2 = generate_patient_grouped_5fold_manifest(list(reversed(records)), n_folds=5, seed=2024)
    assert m1["manifest_structure_sha256"] == m2["manifest_structure_sha256"]
    assert m1["patient_outer_fold"] == m2["patient_outer_fold"]
    assert m1["folds"] == m2["folds"]

    ver = verify_patient_grouped_manifest(m1, expected_case_records=records)
    assert ver["all_passed"] is True
    assert ver["valid_unique_fold_ids"] is True
    assert ver["structure_sha256_valid"] is True
    assert ver["no_duplicate_entries_all_folds"] is True
    assert ver["patient_outer_fold_and_buckets_consistent"] is True
    assert ver["zero_patient_overlap_all_folds"] is True
    assert ver["complete_case_coverage_all_folds"] is True
    assert ver["complete_patient_coverage_all_folds"] is True
    assert ver["exactly_one_outer_test_per_patient"] is True
    assert ver["exactly_one_outer_test_per_case"] is True

    # Protocol lock policy explicitly documented
    assert m1["protocol_policy"]["outer_test_lock_rule"] == OUTER_TEST_LOCK_POLICY
    assert m1["protocol_policy"]["checkpoint_selection_partition"] == "val"
    assert m1["protocol_policy"]["final_reporting_partition"] == "test"

    # Patient-by-fold chart renders cleanly
    fig_path = tmp_path / "patient_grouped_5fold_splits.png"
    meta = plot_patient_by_fold_splits(m1, fig_path)
    assert fig_path.exists() and fig_path.stat().st_size > 10_000
    assert meta["n_patients"] == 39
    assert sum(meta["outer_test_patients_per_fold"]) == 39

    # Tampering a manifest to leak one patient between train and test MUST fail verification
    tampered = json.loads(json.dumps(m1))
    leaked_patient = tampered["folds"][0]["test_patients"][0]
    tampered["folds"][0]["train_patients"].append(leaked_patient)
    bad_ver = verify_patient_grouped_manifest(tampered, expected_case_records=records)
    assert bad_ver["all_passed"] is False
    assert bad_ver["zero_patient_overlap_all_folds"] is False


def _clone_manifest(manifest: Dict[str, Any]) -> Dict[str, Any]:
    return json.loads(json.dumps(manifest))


def test_verify_rejects_duplicate_case_and_patient_entries():
    records = _make_synthetic_cohort_records(n_patients=39)
    base = generate_patient_grouped_5fold_manifest(records, n_folds=5, seed=2024)

    for field in (
        "train_cases",
        "val_cases",
        "test_cases",
        "train_patients",
        "val_patients",
        "test_patients",
    ):
        tampered = _clone_manifest(base)
        tampered["folds"][0][field].append(tampered["folds"][0][field][0])
        # Recompute SHA-256 so the failure is strictly due to duplicate detection
        tampered["manifest_structure_sha256"] = compute_manifest_structure_sha256(tampered)

        ver = verify_patient_grouped_manifest(tampered, expected_case_records=records)
        assert ver["all_passed"] is False
        assert ver["structure_sha256_valid"] is True
        assert ver["no_duplicate_entries_all_folds"] is False
        assert any(f"duplicate entries in '{field}'" in e for e in ver["errors"])


def test_verify_rejects_duplicate_and_invalid_fold_ids():
    records = _make_synthetic_cohort_records(n_patients=39)
    base = generate_patient_grouped_5fold_manifest(records, n_folds=5, seed=2024)

    # Duplicate fold ID: [0, 0, 2, 3, 4]
    dup_fold = _clone_manifest(base)
    dup_fold["folds"][1]["fold"] = 0
    dup_fold["manifest_structure_sha256"] = compute_manifest_structure_sha256(dup_fold)
    ver_dup = verify_patient_grouped_manifest(dup_fold, expected_case_records=records)
    assert ver_dup["all_passed"] is False
    assert ver_dup["valid_unique_fold_ids"] is False
    assert any("Duplicate fold ID" in e for e in ver_dup["errors"])

    # Invalid fold IDs: out-of-range, negative, bool, string
    for bad_fid in (5, -1, True, "0"):
        bad_fold = _clone_manifest(base)
        bad_fold["folds"][0]["fold"] = bad_fid
        bad_fold["manifest_structure_sha256"] = compute_manifest_structure_sha256(bad_fold)
        ver_bad = verify_patient_grouped_manifest(bad_fold, expected_case_records=records)
        assert ver_bad["all_passed"] is False
        assert ver_bad["valid_unique_fold_ids"] is False
        assert any("invalid fold ID" in e for e in ver_bad["errors"])


def test_verify_rejects_incorrect_or_missing_manifest_structure_sha256():
    records = _make_synthetic_cohort_records(n_patients=39)
    base = generate_patient_grouped_5fold_manifest(records, n_folds=5, seed=2024)

    # Wrong SHA-256 digest
    wrong_hash = _clone_manifest(base)
    wrong_hash["manifest_structure_sha256"] = "0" * 64
    ver_wrong = verify_patient_grouped_manifest(wrong_hash, expected_case_records=records)
    assert ver_wrong["all_passed"] is False
    assert ver_wrong["structure_sha256_valid"] is False
    assert any("manifest_structure_sha256 mismatch" in e for e in ver_wrong["errors"])

    # Missing SHA-256 key
    missing_hash = _clone_manifest(base)
    del missing_hash["manifest_structure_sha256"]
    ver_missing = verify_patient_grouped_manifest(missing_hash, expected_case_records=records)
    assert ver_missing["all_passed"] is False
    assert ver_missing["structure_sha256_valid"] is False
    assert any("Missing or empty 'manifest_structure_sha256'" in e for e in ver_missing["errors"])


def test_verify_rejects_patient_outer_fold_inconsistencies():
    records = _make_synthetic_cohort_records(n_patients=39)
    base = generate_patient_grouped_5fold_manifest(records, n_folds=5, seed=2024)

    # 1. Wrong fold assignment for a patient (even with recomputed SHA-256)
    wrong_map = _clone_manifest(base)
    pid0 = sorted(wrong_map["patient_outer_fold"].keys())[0]
    wrong_map["patient_outer_fold"][pid0] = (wrong_map["patient_outer_fold"][pid0] + 1) % 5
    wrong_map["manifest_structure_sha256"] = compute_manifest_structure_sha256(wrong_map)
    ver_wrong = verify_patient_grouped_manifest(wrong_map, expected_case_records=records)
    assert ver_wrong["all_passed"] is False
    assert ver_wrong["structure_sha256_valid"] is True
    assert ver_wrong["patient_outer_fold_and_buckets_consistent"] is False
    assert any("does not match patient_outer_fold" in e for e in ver_wrong["errors"])

    # 2. Missing patient key in patient_outer_fold
    missing_pt = _clone_manifest(base)
    del missing_pt["patient_outer_fold"][pid0]
    missing_pt["manifest_structure_sha256"] = compute_manifest_structure_sha256(missing_pt)
    ver_missing = verify_patient_grouped_manifest(missing_pt, expected_case_records=records)
    assert ver_missing["all_passed"] is False
    assert ver_missing["patient_outer_fold_and_buckets_consistent"] is False
    assert any("patient_outer_fold keys mismatch" in e for e in ver_missing["errors"])

    # 3. Extra unknown patient key in patient_outer_fold
    extra_pt = _clone_manifest(base)
    extra_pt["patient_outer_fold"]["BraTS-GLI-99999"] = 0
    extra_pt["manifest_structure_sha256"] = compute_manifest_structure_sha256(extra_pt)
    ver_extra = verify_patient_grouped_manifest(extra_pt, expected_case_records=records)
    assert ver_extra["all_passed"] is False
    assert ver_extra["patient_outer_fold_and_buckets_consistent"] is False
    assert any("patient_outer_fold keys mismatch" in e for e in ver_extra["errors"])

    # 4. Invalid (bool / out-of-range) fold value in patient_outer_fold
    bad_val = _clone_manifest(base)
    bad_val["patient_outer_fold"][pid0] = True
    bad_val["manifest_structure_sha256"] = compute_manifest_structure_sha256(bad_val)
    ver_val = verify_patient_grouped_manifest(bad_val, expected_case_records=records)
    assert ver_val["all_passed"] is False
    assert ver_val["patient_outer_fold_and_buckets_consistent"] is False
    assert any("invalid fold assignments" in e for e in ver_val["errors"])


def test_verify_rejects_bucket_metadata_and_partition_inconsistencies():
    records = _make_synthetic_cohort_records(n_patients=39)
    base = generate_patient_grouped_5fold_manifest(records, n_folds=5, seed=2024)

    # 1. outer_test_bucket disagrees with fold ID and test_patients
    bad_outer = _clone_manifest(base)
    bad_outer["folds"][0]["outer_test_bucket"] = 2
    ver_outer = verify_patient_grouped_manifest(bad_outer, expected_case_records=records)
    assert ver_outer["all_passed"] is False
    assert ver_outer["patient_outer_fold_and_buckets_consistent"] is False
    assert any("outer_test_bucket" in e for e in ver_outer["errors"])

    # 2. inner_val_bucket disagrees with cyclic rule & val_patients
    bad_val_b = _clone_manifest(base)
    bad_val_b["folds"][0]["inner_val_bucket"] = 2
    ver_val_b = verify_patient_grouped_manifest(bad_val_b, expected_case_records=records)
    assert ver_val_b["all_passed"] is False
    assert ver_val_b["patient_outer_fold_and_buckets_consistent"] is False
    assert any("inner_val_bucket" in e for e in ver_val_b["errors"])

    # 3. train_buckets has duplicate / missing bucket
    bad_tr_b = _clone_manifest(base)
    bad_tr_b["folds"][0]["train_buckets"] = [2, 2, 3]
    ver_tr_b = verify_patient_grouped_manifest(bad_tr_b, expected_case_records=records)
    assert ver_tr_b["all_passed"] is False
    assert ver_tr_b["patient_outer_fold_and_buckets_consistent"] is False
    assert any("train_buckets" in e for e in ver_tr_b["errors"])

    # 4. Actual partition membership moved (a patient moved from train -> val in Fold 0)
    #    while bucket metadata & patient_outer_fold remain unchanged, even with recomputed SHA-256
    moved_pt = _clone_manifest(base)
    f0 = moved_pt["folds"][0]
    p_move = f0["train_patients"].pop(0)
    f0["val_patients"].append(p_move)
    moved_cases = [c for c in f0["train_cases"] if c.startswith(p_move + "-")]
    f0["train_cases"] = [c for c in f0["train_cases"] if not c.startswith(p_move + "-")]
    f0["val_cases"] = sorted(f0["val_cases"] + moved_cases)
    moved_pt["manifest_structure_sha256"] = compute_manifest_structure_sha256(moved_pt)
    ver_moved = verify_patient_grouped_manifest(moved_pt, expected_case_records=records)
    assert ver_moved["all_passed"] is False
    assert ver_moved["structure_sha256_valid"] is True
    assert ver_moved["zero_patient_overlap_all_folds"] is True
    assert ver_moved["complete_case_coverage_all_folds"] is True
    assert ver_moved["patient_outer_fold_and_buckets_consistent"] is False
    assert any("val_patients does not match patient_outer_fold" in e for e in ver_moved["errors"])


def test_real_audited_200_scan_manifest_invariants_if_present():
    """Verify the real generated 200-scan / 39-patient manifest if present on disk."""
    inv_path = Path("outputs/audit/case_inventory.csv")
    if not (inv_path.exists() and DEFAULT_MANIFEST_PATH.exists()):
        pytest.skip("Real audited inventory or generated manifest not present in this checkout.")

    records = load_case_records_from_inventory(inv_path)
    manifest = json.loads(DEFAULT_MANIFEST_PATH.read_text(encoding="utf-8"))
    ver = verify_patient_grouped_manifest(manifest, expected_case_records=records)

    assert ver["all_passed"] is True
    assert ver["n_expected_cases"] == 200
    assert ver["n_expected_patients"] == 39
    assert ver["valid_unique_fold_ids"] is True
    assert ver["structure_sha256_valid"] is True
    assert ver["no_duplicate_entries_all_folds"] is True
    assert ver["patient_outer_fold_and_buckets_consistent"] is True
    assert ver["zero_patient_overlap_all_folds"] is True
    assert ver["complete_case_coverage_all_folds"] is True
    assert ver["exactly_one_outer_test_per_patient"] is True
    assert ver["exactly_one_outer_test_per_case"] is True
    assert manifest["manifest_structure_sha256"] == (
        "ce8c59dc4cd02e7c98eab9651c532a97939cbfb8ee3746f4afdc297ef926283f"
    )

    # Determinism check against live regeneration (in-memory only; file preserved untouched)
    regen = generate_patient_grouped_5fold_manifest(
        records, n_folds=manifest["n_folds"], seed=manifest["seed"]
    )
    assert regen["manifest_structure_sha256"] == manifest["manifest_structure_sha256"]
