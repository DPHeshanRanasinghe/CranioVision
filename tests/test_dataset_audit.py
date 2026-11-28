"""
Unit & regression tests for CranioVision Milestone 1 dataset & artifact audit module.

All tests operate on fast synthetic NIfTI volumes in pytest ``tmp_path`` and never
touch real dataset files, splits, checkpoints, or legacy outputs.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Dict, Optional, Tuple

import nibabel as nib
import numpy as np
import pytest

import src.cranovision.config as prod_config
import src.cranovision.data.dataset as prod_dataset
from src.cranovision.analysis.dataset_audit import (
    CASE_INVENTORY_COLUMNS,
    LEGACY_LABEL_MAP,
    LEGACY_MODALITIES,
    LEGACY_SPLIT_SEED,
    LEGACY_VAL_SPATIAL_SIZE,
    PATIENT_SUMMARY_COLUMNS,
    SCHEMA_VERSION,
    analyze_split_leakage,
    audit_case_niftis,
    build_production_spatial_audit_transforms,
    compute_file_sha256,
    legacy_random_split,
    main as audit_cli_main,
    parse_case_id,
    run_dataset_audit,
    verify_monai_label_mapping,
    verify_production_crop_loss,
)


# ══════════════════════════════════════════════════════════════════════════════
# SYNTHETIC FIXTURE HELPERS
# ══════════════════════════════════════════════════════════════════════════════

def _las_affine(spacing: Tuple[float, float, float] = (1.0, 1.0, 1.0)) -> np.ndarray:
    """Return a diagonal LAS-oriented affine with the requested voxel spacing."""
    sx, sy, sz = spacing
    return np.array(
        [
            [-sx, 0.0, 0.0, 0.0],
            [0.0, sy, 0.0, 0.0],
            [0.0, 0.0, sz, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )


def _graded_brain_array(
    shape: Tuple[int, int, int],
    base_val: float = 100.0,
    margin: int = 2,
) -> np.ndarray:
    """
    Create a foreground box with non-zero variance (so NormalizeIntensityd has
    std > 0) and positive z-scores spanning the entire foreground boundary.
    """
    arr = np.zeros(shape, dtype=np.float32)
    sx, sy, sz = shape
    x0, x1 = margin, sx - margin
    y0, y1 = margin, sy - margin
    z0, z1 = margin, sz - margin
    # Set outer foreground shell slightly higher than interior so NormalizeIntensityd
    # yields z > 0 on the full outer foreground envelope (matching real skull-stripped MRI).
    arr[x0:x1, y0:y1, z0:z1] = base_val + 20.0
    if (x1 - x0) > 2 and (y1 - y0) > 2 and (z1 - z0) > 2:
        arr[x0 + 1 : x1 - 1, y0 + 1 : y1 - 1, z0 + 1 : z1 - 1] = base_val - 20.0
    return arr


def _write_synthetic_case(
    root: Path,
    case_id: str,
    shape: Tuple[int, int, int] = (20, 24, 20),
    spacing: Tuple[float, float, float] = (1.0, 1.0, 1.0),
    seg_data: Optional[np.ndarray] = None,
    mod_arrays: Optional[Dict[str, np.ndarray]] = None,
    per_file_affines: Optional[Dict[str, np.ndarray]] = None,
    gzipped: bool = False,
) -> Path:
    case_dir = root / case_id
    case_dir.mkdir(parents=True, exist_ok=True)
    base_affine = _las_affine(spacing)
    ext = ".nii.gz" if gzipped else ".nii"

    for i, mod in enumerate(LEGACY_MODALITIES):
        if mod_arrays is not None and mod in mod_arrays:
            arr = mod_arrays[mod]
        else:
            arr = _graded_brain_array(shape, base_val=100.0 + 10.0 * i, margin=2)
        aff = (per_file_affines or {}).get(mod, base_affine)
        nib.save(nib.Nifti1Image(arr, aff), str(case_dir / f"{case_id}-{mod}{ext}"))

    if seg_data is None:
        seg_data = np.zeros(shape, dtype=np.int16)
        seg_data[8:10, 10:12, 8:10] = 1  # NETC
        seg_data[6:8, 10:12, 8:10] = 2   # SNFH
        seg_data[10:12, 10:12, 8:10] = 3 # ET
        seg_data[12:14, 10:12, 8:10] = 4 # RC

    seg_aff = (per_file_affines or {}).get("seg", base_affine)
    nib.save(nib.Nifti1Image(seg_data, seg_aff), str(case_dir / f"{case_id}-seg{ext}"))
    return case_dir


# ══════════════════════════════════════════════════════════════════════════════
# 1. PATIENT ID PARSING & LONGITUDINAL GROUPING
# ══════════════════════════════════════════════════════════════════════════════

def test_parse_case_id_valid_and_fallback():
    pid, tp, matched = parse_case_id("BraTS-GLI-02062-105")
    assert pid == "BraTS-GLI-02062"
    assert tp == 105
    assert matched is True

    pid0, tp0, matched0 = parse_case_id("BraTS-GLI-00001-000")
    assert pid0 == "BraTS-GLI-00001"
    assert tp0 == 0
    assert matched0 is True

    for bad in ("BraTS-GLI-02062", "BraTS-MET-02062-100", "custom_patient_A", "BraTS-GLI-1234-100"):
        fb_pid, fb_tp, fb_matched = parse_case_id(bad)
        assert fb_pid == bad
        assert fb_tp is None
        assert fb_matched is False


# ══════════════════════════════════════════════════════════════════════════════
# 2. SPLIT LEAKAGE DETECTION & DECOUPLING FROM PRODUCTION SETTINGS
# ══════════════════════════════════════════════════════════════════════════════

def test_analyze_split_leakage_clean_and_overlapping():
    case_to_patient = {
        "BraTS-GLI-00001-100": "BraTS-GLI-00001",
        "BraTS-GLI-00001-101": "BraTS-GLI-00001",
        "BraTS-GLI-00002-100": "BraTS-GLI-00002",
        "BraTS-GLI-00002-101": "BraTS-GLI-00002",
        "BraTS-GLI-00003-100": "BraTS-GLI-00003",
        "BraTS-GLI-00003-101": "BraTS-GLI-00003",
        "BraTS-GLI-00004-100": "BraTS-GLI-00004",
    }

    clean = analyze_split_leakage(
        case_to_patient,
        train_ids=["BraTS-GLI-00001-100", "BraTS-GLI-00001-101", "BraTS-GLI-00004-100"],
        val_ids=["BraTS-GLI-00002-100", "BraTS-GLI-00002-101"],
        test_ids=["BraTS-GLI-00003-100", "BraTS-GLI-00003-101"],
    )
    assert clean["has_leakage"] is False
    assert clean["n_patients_any_leakage"] == 0
    assert clean["n_val_cases_leaked_from_train"] == 0
    assert clean["n_test_cases_leaked_from_train"] == 0

    leaked = analyze_split_leakage(
        case_to_patient,
        train_ids=["BraTS-GLI-00001-100", "BraTS-GLI-00002-100", "BraTS-GLI-00004-100"],
        val_ids=["BraTS-GLI-00001-101", "BraTS-GLI-00003-100"],
        test_ids=["BraTS-GLI-00002-101", "BraTS-GLI-00003-101"],
    )
    assert leaked["has_leakage"] is True
    assert leaked["train_val_overlap_patients"] == ["BraTS-GLI-00001"]
    assert leaked["train_test_overlap_patients"] == ["BraTS-GLI-00002"]
    assert leaked["val_test_overlap_patients"] == ["BraTS-GLI-00003"]
    assert leaked["n_patients_any_leakage"] == 3
    assert leaked["test_cases_leaked_from_train_or_val_pct"] == pytest.approx(100.0)


def test_historical_reproduction_decoupled_from_production_changes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """
    Regression test for Item 1: mutating production config.LABEL_MAP,
    config.VAL_SPATIAL_SIZE, config.SEED, and dataset.split_dataset (as will
    happen in Milestone 2) MUST NOT alter historical audit outputs.
    """
    raw_dir = tmp_path / "raw"
    out_dir = tmp_path / "audit_out"
    raw_dir.mkdir()

    case_ids = [
        "BraTS-GLI-00100-100",
        "BraTS-GLI-00100-101",
        "BraTS-GLI-00101-100",
        "BraTS-GLI-00101-101",
        "BraTS-GLI-00102-100",
        "BraTS-GLI-00102-101",
        "BraTS-GLI-00103-100",
    ]
    for cid in case_ids:
        _write_synthetic_case(raw_dir, cid, shape=(16, 16, 16))

    # Simulate Milestone 2 production changes
    monkeypatch.setattr(prod_config, "LABEL_MAP", {0: 0, 1: 1, 2: 2, 3: 3, 4: 4})
    monkeypatch.setattr(prod_config, "VAL_SPATIAL_SIZE", (128, 128, 128))
    monkeypatch.setattr(prod_config, "SEED", 999)

    def _broken_if_called(*args, **kwargs):
        raise AssertionError("dataset_audit must NOT call production split_dataset!")

    monkeypatch.setattr(prod_dataset, "split_dataset", _broken_if_called)

    summary = run_dataset_audit(
        data_dir=raw_dir,
        out_dir=out_dir,
        split_file=tmp_path / "missing_split.json",
        outputs_dir=tmp_path / "empty_outputs",
        models_dir=tmp_path / "empty_models",
        resources_dir=tmp_path / "empty_resources",
        research_results_dir=tmp_path / "empty_research",
        skip_hashes=True,
        check_monai_mapping=True,
        run_production_crop_check=False,
        verbose=False,
    )

    assert summary["legacy_settings"]["label_map"] == {
        str(k): v for k, v in LEGACY_LABEL_MAP.items()
    }
    assert summary["legacy_settings"]["val_spatial_size"] == list(LEGACY_VAL_SPATIAL_SIZE)
    assert summary["legacy_settings"]["split_seed"] == LEGACY_SPLIT_SEED
    assert summary["label_map_audit"]["monai_verification"]["mapped_output"] == [0, 1, 1, 2, 3]

    exp_tr, exp_va, exp_te = legacy_random_split(case_ids, seed=LEGACY_SPLIT_SEED)
    assert summary["splits"]["simulated_split"]["train_ids"] == exp_tr
    assert summary["splits"]["simulated_split"]["val_ids"] == exp_va
    assert summary["splits"]["simulated_split"]["test_ids"] == exp_te


# ══════════════════════════════════════════════════════════════════════════════
# 3. 5-LABEL COUNTS, BRATS-GLI 2024 VOLUMES, & PRODUCTION SPATIAL CROP LOSS
# ══════════════════════════════════════════════════════════════════════════════

def test_labels_volumes_tc_wt_exclude_rc_and_monai_mapping(tmp_path: Path):
    shape = (16, 16, 16)
    spacing = (2.0, 2.0, 2.0)  # voxel vol = 8.0 mm^3 = 0.008 cm^3
    seg = np.zeros(shape, dtype=np.int16)
    seg[4:6, 4:6, 4:6] = 1   # 8 voxels NETC
    seg[6:10, 4:6, 4:6] = 2  # 16 voxels SNFH
    seg[4:6, 6:9, 4:6] = 3   # 12 voxels ET
    seg[6:10, 6:10, 4:6] = 4 # 32 voxels RC

    case_dir = _write_synthetic_case(
        tmp_path,
        "BraTS-GLI-09999-100",
        shape=shape,
        spacing=spacing,
        seg_data=seg,
        gzipped=True,
    )
    res = audit_case_niftis(
        case_dir, compute_hashes=False, val_spatial_size=(16, 16, 16)
    )

    assert res["complete"] is True
    assert res["voxels_netc"] == 8
    assert res["voxels_snfh"] == 16
    assert res["voxels_et"] == 12
    assert res["voxels_rc"] == 32
    assert res["vol_tc_cm3"] == pytest.approx((8 + 12) * 0.008)
    assert res["vol_wt_cm3"] == pytest.approx((8 + 16 + 12) * 0.008)
    assert res["netc_collision_pct_of_mapped_class1"] == pytest.approx(100.0 * 8 / 24, rel=1e-5)

    monai_res = verify_monai_label_mapping(LEGACY_LABEL_MAP, use_monai=True)
    assert monai_res["checked_with_monai"] is True
    assert monai_res["mapped_output"] == [0, 1, 1, 2, 3]
    assert monai_res["raw_1_netc_collides_with_raw_2_snfh"] is True


def test_production_spatial_transform_crop_loss_per_class_and_neg_z_fg_crop(tmp_path: Path):
    """
    Regression test for Item 2:
      1. Production spatial transform sequence omits MapLabelValued so raw labels
         1, 2, 3, 4 are counted separately without collision.
      2. CenterSpatialCropd loss is tracked per class (NETC, SNFH, ET, RC).
      3. CropForegroundd running AFTER NormalizeIntensityd(nonzero=True) catches
         peripheral tumor voxels sitting in negative-z-score regions (which a raw
         arr != 0 bbox check would have missed).
    """
    seq = build_production_spatial_audit_transforms(spatial_size=(16, 20, 16))
    seq_names = [type(t).__name__ for t in seq]
    assert "MapLabelValued" not in seq_names
    assert "NormalizeIntensityd" in seq_names
    assert "CropForegroundd" in seq_names
    assert "CenterSpatialCropd" in seq_names
    assert seq_names.index("NormalizeIntensityd") < seq_names.index("CropForegroundd")

    # Part A: Full 24x28x24 foreground with outer shell z > 0 -> fg_bbox == (24, 28, 24).
    # CenterSpatialCropd((16, 20, 16)) keeps RAS x in [4:20], y in [4:24], z in [4:20].
    shape = (24, 28, 24)
    full_mods = {
        m: _graded_brain_array(shape, base_val=100.0 + 5.0 * i, margin=0)
        for i, m in enumerate(LEGACY_MODALITIES)
    }

    # Place distinct raw classes outside the center-crop window on x in [0:4] (LAS->RAS maps to [20:24]):
    seg_center_clip = np.zeros(shape, dtype=np.int16)
    seg_center_clip[0:2, 12:14, 10:12] = 1  # 8 voxels NETC clipped by CenterSpatialCropd
    seg_center_clip[2:4, 12:14, 10:12] = 2  # 8 voxels SNFH clipped by CenterSpatialCropd
    seg_center_clip[0:2, 14:16, 10:12] = 3  # 8 voxels ET clipped by CenterSpatialCropd
    seg_center_clip[2:4, 14:16, 10:12] = 4  # 8 voxels RC clipped by CenterSpatialCropd
    # Plus inside-crop voxels for all 4 classes
    seg_center_clip[10:12, 12:14, 10:12] = 1
    seg_center_clip[12:14, 12:14, 10:12] = 2
    seg_center_clip[10:12, 14:16, 10:12] = 3
    seg_center_clip[12:14, 14:16, 10:12] = 4

    c_dir = _write_synthetic_case(
        tmp_path,
        "BraTS-GLI-00031-100",
        shape=shape,
        mod_arrays=full_mods,
        seg_data=seg_center_clip,
    )
    res = audit_case_niftis(
        c_dir,
        compute_hashes=False,
        val_spatial_size=(16, 20, 16),
        production_spatial_transforms=seq,
    )
    assert (res["fg_bbox_x"], res["fg_bbox_y"], res["fg_bbox_z"]) == (24, 28, 24)
    assert res["clipped_by_fg_crop"] == 0
    assert res["clipped_by_center_crop"] == 32
    assert res["clipped_tumor_voxels"] == 32
    assert res["clipped_netc_voxels"] == 8
    assert res["clipped_snfh_voxels"] == 8
    assert res["clipped_et_voxels"] == 8
    assert res["clipped_rc_voxels"] == 8

    # Part B: Peripheral low-intensity (z < 0 after NormalizeIntensityd) rim clipped by CropForegroundd
    # Make a 20x20x20 brain where the outer x-slices (x=0..1) are nonzero (intensity 10)
    # while interior x=2..17 has high intensity (200) -> z-score at x=0..1 is strictly negative!
    rim_mods = {}
    for m in LEGACY_MODALITIES:
        arr = np.zeros((20, 20, 20), dtype=np.float32)
        arr[0:18, 2:18, 2:18] = 10.0   # nonzero low-intensity rim
        arr[4:16, 4:16, 4:16] = 200.0  # bright core -> forces rim z < 0
        rim_mods[m] = arr

    seg_rim = np.zeros((20, 20, 20), dtype=np.int16)
    seg_rim[0:2, 8:10, 8:10] = 4   # 8 RC voxels sitting in nonzero but z<0 rim!
    seg_rim[8:10, 8:10, 8:10] = 3  # 8 ET voxels safely in bright z>0 core

    c_rim = _write_synthetic_case(
        tmp_path,
        "BraTS-GLI-00032-100",
        shape=(20, 20, 20),
        mod_arrays=rim_mods,
        seg_data=seg_rim,
    )
    res_rim = audit_case_niftis(
        c_rim, compute_hashes=False, val_spatial_size=(20, 20, 20)
    )
    assert res_rim["clipped_by_fg_crop"] == 8
    assert res_rim["clipped_by_center_crop"] == 0
    assert res_rim["clipped_rc_voxels"] == 8
    assert res_rim["clipped_et_voxels"] == 0
    assert res_rim["clipped_tumor_voxels"] == 8


# ══════════════════════════════════════════════════════════════════════════════
# 4. FILE BYTES, UNEXPECTED FILES, CROSS-CASE AFFINE, & EXPLICIT CORRUPT FAILURE
# ══════════════════════════════════════════════════════════════════════════════

def test_file_bytes_unexpected_files_cross_case_affine_and_corrupt_failure(tmp_path: Path):
    """
    Regression test for Items 3 & 4:
      - Records exact file byte totals, unexpected files inside case folders,
        and cross-case affine mismatches.
      - Records corrupt/unreadable NIfTI and 0-byte empty NIfTI without crashing,
        writes full audit outputs, and returns non-zero CLI exit code (1).
    """
    raw_dir = tmp_path / "raw"
    out_dir = tmp_path / "audit_out"
    raw_dir.mkdir()

    # Case 1: clean reference case
    c1 = _write_synthetic_case(raw_dir, "BraTS-GLI-00200-100", shape=(16, 16, 16))
    # Case 2: shifted affine across all 5 files (within-case consistent, CROSS-CASE mismatch!)
    shifted_aff = _las_affine((1.0, 1.0, 1.0))
    shifted_aff[0, 3] = 12.5
    c2 = _write_synthetic_case(
        raw_dir,
        "BraTS-GLI-00201-100",
        shape=(16, 16, 16),
        per_file_affines={k: shifted_aff for k in (*LEGACY_MODALITIES, "seg")},
    )
    # Add an unexpected extra file inside case 2
    (c2 / "extra_notes.txt").write_text("unexpected", encoding="utf-8")

    # Case 3: corrupt t1c (garbage bytes) + empty 0-byte t2w
    c3 = _write_synthetic_case(raw_dir, "BraTS-GLI-00202-100", shape=(16, 16, 16))
    (c3 / "BraTS-GLI-00202-100-t1c.nii").write_bytes(b"NOT_A_VALID_NIFTI_FILE")
    (c3 / "BraTS-GLI-00202-100-t2w.nii").write_bytes(b"")

    rc = audit_cli_main(
        [
            "--data-dir", str(raw_dir),
            "--out-dir", str(out_dir),
            "--split-file", str(tmp_path / "no_split.json"),
            "--outputs-dir", str(tmp_path / "no_outputs"),
            "--models-dir", str(tmp_path / "no_models"),
            "--resources-dir", str(tmp_path / "no_resources"),
            "--research-results-dir", str(tmp_path / "no_research"),
            "--skip-hashes",
            "--no-monai-check",
            "--no-production-crop-check",
        ]
    )
    # Explicit non-zero failure exit code!
    assert rc == 1

    # Diagnostics MUST still be written cleanly to out_dir
    summary = json.loads((out_dir / "dataset_audit_summary.json").read_text(encoding="utf-8"))
    assert summary["audit_status"]["ok"] is False
    assert summary["audit_status"]["exit_code"] == 1
    assert summary["audit_status"]["n_unreadable_files"] == 1
    assert summary["audit_status"]["n_empty_files"] == 1
    assert summary["audit_status"]["n_incomplete_cases"] == 1
    assert summary["audit_status"]["n_unexpected_case_files"] == 1
    assert len(summary["audit_status"]["failure_reasons"]) >= 4

    # Verify exact corrupt & empty file provenance recorded
    unreadable = summary["completeness"]["unreadable_files"]
    assert len(unreadable) == 1
    assert unreadable[0]["case_id"] == "BraTS-GLI-00202-100"
    assert unreadable[0]["key"] == "t1c"
    empty = summary["completeness"]["empty_files"]
    assert len(empty) == 1
    assert empty[0]["case_id"] == "BraTS-GLI-00202-100"
    assert empty[0]["key"] == "t2w"

    # Verify unexpected file recorded
    assert summary["completeness"]["n_cases_with_unexpected_files"] == 1
    assert summary["completeness"]["unexpected_case_files"] == [
        {"case_id": "BraTS-GLI-00201-100", "unexpected_files": ["extra_notes.txt"]}
    ]

    # Verify byte totals are strictly positive & sum of per_key_bytes
    assert summary["completeness"]["total_bytes"] > 0
    assert summary["completeness"]["total_bytes"] == sum(
        summary["completeness"]["per_key_bytes"].values()
    )

    # Verify cross-case affine mismatch detected even though c2 is within-case consistent
    geom = summary["geometry"]
    assert geom["n_cases_affine_mismatch"] == 0
    assert geom["n_unique_cross_case_affines"] == 2
    assert geom["n_cases_cross_case_affine_mismatch"] == 1
    assert geom["cross_case_affine_mismatch_cases"][0]["case_id"] == "BraTS-GLI-00201-100"
    assert geom["max_cross_case_affine_diff"] == pytest.approx(12.5)
    assert geom["all_geometries_uniform"] is False


# ══════════════════════════════════════════════════════════════════════════════
# 5. END-TO-END CLEAN RUN & CLI CONTRACT TEST
# ══════════════════════════════════════════════════════════════════════════════

def test_end_to_end_run_dataset_audit_and_cli_clean_pass(tmp_path: Path):
    raw_dir = tmp_path / "raw"
    out_dir = tmp_path / "audit_out"
    outputs_dir = tmp_path / "outputs"
    models_dir = tmp_path / "models"
    resources_dir = tmp_path / "Resources"
    research_dir = tmp_path / "research_results"
    split_file = tmp_path / "data_split.json"

    raw_dir.mkdir()
    outputs_dir.mkdir()
    models_dir.mkdir()
    (resources_dir / "Models").mkdir(parents=True)
    research_dir.mkdir()

    case_ids = [
        "BraTS-GLI-00100-100",
        "BraTS-GLI-00100-101",
        "BraTS-GLI-00101-100",
        "BraTS-GLI-00101-101",
        "BraTS-GLI-00102-100",
        "BraTS-GLI-00102-101",
        "BraTS-GLI-00103-100",
    ]
    for idx, cid in enumerate(case_ids):
        seg = np.zeros((16, 16, 16), dtype=np.int16)
        seg[6:8, 6:8, 6:8] = 1
        seg[8:10, 6:8, 6:8] = 2
        if idx != 0:
            seg[6:8, 8:10, 6:8] = 3
        if idx != 1:
            seg[8:10, 8:10, 6:8] = 4
        # Slightly distinct intensity per case except cases 5 & 6 (identical duplicate test)
        val = 100.0 + (idx if idx < 6 else 5)
        mods = {m: _graded_brain_array((16, 16, 16), base_val=val, margin=2) for m in LEGACY_MODALITIES}
        _write_synthetic_case(raw_dir, cid, shape=(16, 16, 16), mod_arrays=mods, seg_data=seg)

    split_payload = {
        "seed": 42,
        "train": case_ids[:4],
        "val": [case_ids[4]],
        "test": case_ids[5:],
    }
    split_file.write_text(json.dumps(split_payload), encoding="utf-8")

    (outputs_dir / "ensemble_test_results.json").write_text(
        json.dumps({"per_case_ids": [case_ids[0], case_ids[6]]}), encoding="utf-8"
    )
    (research_dir / "per_case_raw.json").write_text(
        json.dumps([{"case_id": case_ids[0]}, {"case_id": case_ids[1]}]), encoding="utf-8"
    )
    (research_dir / "validation_summary.json").write_text(
        json.dumps({"n_cases": 1, "cases": [case_ids[0]]}), encoding="utf-8"
    )

    ac_case = outputs_dir / "atlas_cache" / case_ids[0]
    ac_case.mkdir(parents=True)
    (ac_case / "metadata.json").write_text(
        json.dumps({"case_id": case_ids[0], "registration_mask_used": True, "t1_hash": "abc123"}),
        encoding="utf-8",
    )
    nib.save(
        nib.Nifti1Image(np.zeros((8, 8, 8), dtype=np.uint8), np.eye(4)),
        str(ac_case / "warped_mask.nii.gz"),
    )

    (models_dir / "swin_unetr_best.pth").write_bytes(b"fake-checkpoint-bytes")
    (resources_dir / "Models" / "swin_unetr_best.pth").write_bytes(b"fake-checkpoint-bytes")

    rc = audit_cli_main(
        [
            "--data-dir", str(raw_dir),
            "--out-dir", str(out_dir),
            "--split-file", str(split_file),
            "--outputs-dir", str(outputs_dir),
            "--models-dir", str(models_dir),
            "--resources-dir", str(resources_dir),
            "--research-results-dir", str(research_dir),
            "--no-monai-check",
        ]
    )
    assert rc == 0

    created_files = sorted(p.name for p in out_dir.iterdir())
    assert created_files == [
        "case_inventory.csv",
        "dataset_audit_summary.json",
        "patient_summary.csv",
    ]

    with (out_dir / "case_inventory.csv").open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        assert reader.fieldnames == CASE_INVENTORY_COLUMNS
        inv_rows = list(reader)
    assert len(inv_rows) == 7
    assert sum(int(r["in_legacy_test_json"]) for r in inv_rows) == 2

    with (out_dir / "patient_summary.csv").open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        assert reader.fieldnames == PATIENT_SUMMARY_COLUMNS
        pat_rows = list(reader)
    assert len(pat_rows) == 4

    summary = json.loads((out_dir / "dataset_audit_summary.json").read_text(encoding="utf-8"))
    assert summary["schema_version"] == SCHEMA_VERSION
    assert summary["audit_status"]["ok"] is True
    assert summary["audit_status"]["exit_code"] == 0
    assert summary["completeness"]["n_complete_cases"] == 7
    assert summary["completeness"]["n_empty_files"] == 0
    assert summary["completeness"]["n_unreadable_files"] == 0
    assert summary["completeness"]["n_unexpected_files_total"] == 0
    assert summary["geometry"]["n_unique_cross_case_affines"] == 1
    assert summary["geometry"]["n_cases_cross_case_affine_mismatch"] == 0
    assert summary["geometry"]["all_geometries_uniform"] is True
    assert summary["crop_audit"]["verified_via_production_spatial_transforms"] is True
    assert summary["crop_audit"]["raw_labels_preserved"] is True
    assert summary["crop_audit"]["total_clipped_tumor_voxels"] == 0
    assert summary["intensities"]["t1c"]["max_to_p99_5_ratio_summary"]["count"] == 7
    assert summary["duplicates"]["n_duplicate_t1c_groups"] == 1
    assert summary["checkpoints"]["n_checkpoint_files"] == 2
    assert len(summary["checkpoints"]["duplicate_sha256_groups"]) == 1
