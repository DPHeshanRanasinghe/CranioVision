"""
Unit tests for ``src.cranovision.analysis.dataset_audit_viz``.

Uses lightweight synthetic CSV/JSON audit tables and small 3D NIfTI volumes in
``tmp_path`` so the entire test suite runs in seconds without touching real
dataset or audit outputs.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any, Dict, List, Tuple

import nibabel as nib
import numpy as np
import pytest

from src.cranovision.analysis.dataset_audit_viz import (
    CATEGORY_ORDER,
    plot_historical_split_leakage,
    plot_label_presence_and_volume,
    plot_patient_timepoint_distribution,
    render_contact_sheet,
    render_triplanar_overlay,
    run_audit_visualizations,
    select_audit_examples,
    select_focus_slice_coords,
)

PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"

CASE_COLUMNS = [
    "case_id",
    "patient_id",
    "timepoint",
    "shape",
    "spacing_mm",
    "axcodes",
    "voxels_bg",
    "voxels_netc",
    "voxels_snfh",
    "voxels_et",
    "voxels_rc",
    "vol_netc_cm3",
    "vol_snfh_cm3",
    "vol_et_cm3",
    "vol_rc_cm3",
    "vol_tc_cm3",
    "vol_wt_cm3",
    "has_netc",
    "has_snfh",
    "has_et",
    "has_rc",
    "netc_collision_pct_of_mapped_class1",
    "fg_bbox_x",
    "fg_bbox_y",
    "fg_bbox_z",
    "clipped_tumor_voxels",
    "sim_split",
    "committed_split",
    "in_legacy_test_json",
    "t1c_sha256",
    "seg_sha256",
]

PATIENT_COLUMNS = [
    "patient_id",
    "n_timepoints",
    "timepoints",
    "n_has_netc",
    "n_has_snfh",
    "n_has_et",
    "n_has_rc",
    "n_sim_train",
    "n_sim_val",
    "n_sim_test",
    "n_committed_train",
    "n_committed_val",
    "n_committed_test",
    "leaks_train_val",
    "leaks_train_test",
    "leaks_any",
]


def _make_case_row(
    case_id: str,
    patient_id: str,
    timepoint: str,
    *,
    voxels_netc: int = 0,
    voxels_snfh: int = 1000,
    voxels_et: int = 0,
    voxels_rc: int = 0,
    sim_split: str = "train",
    committed_split: str = "",
    in_legacy_test_json: int = 0,
) -> Dict[str, Any]:
    """Construct a self-consistent synthetic row matching case_inventory.csv."""
    # Assume 1 mm^3 voxels -> 1000 voxels = 1.0 cm^3
    vol_netc = voxels_netc / 1000.0
    vol_snfh = voxels_snfh / 1000.0
    vol_et = voxels_et / 1000.0
    vol_rc = voxels_rc / 1000.0
    vol_tc = vol_netc + vol_et
    vol_wt = vol_netc + vol_snfh + vol_et
    mapped_c1 = voxels_netc + voxels_snfh
    coll_pct = (100.0 * voxels_netc / mapped_c1) if mapped_c1 > 0 else 0.0
    return {
        "case_id": case_id,
        "patient_id": patient_id,
        "timepoint": timepoint,
        "shape": "(32, 32, 32)",
        "spacing_mm": "(1.0, 1.0, 1.0)",
        "axcodes": "RAS",
        "voxels_bg": 32768 - (voxels_netc + voxels_snfh + voxels_et + voxels_rc),
        "voxels_netc": voxels_netc,
        "voxels_snfh": voxels_snfh,
        "voxels_et": voxels_et,
        "voxels_rc": voxels_rc,
        "vol_netc_cm3": round(vol_netc, 6),
        "vol_snfh_cm3": round(vol_snfh, 6),
        "vol_et_cm3": round(vol_et, 6),
        "vol_rc_cm3": round(vol_rc, 6),
        "vol_tc_cm3": round(vol_tc, 6),
        "vol_wt_cm3": round(vol_wt, 6),
        "has_netc": 1 if voxels_netc > 0 else 0,
        "has_snfh": 1 if voxels_snfh > 0 else 0,
        "has_et": 1 if voxels_et > 0 else 0,
        "has_rc": 1 if voxels_rc > 0 else 0,
        "netc_collision_pct_of_mapped_class1": round(coll_pct, 4),
        "fg_bbox_x": 20,
        "fg_bbox_y": 20,
        "fg_bbox_z": 20,
        "clipped_tumor_voxels": 0,
        "sim_split": sim_split,
        "committed_split": committed_split,
        "in_legacy_test_json": in_legacy_test_json,
        "t1c_sha256": f"t1c_{case_id}",
        "seg_sha256": f"seg_{case_id}",
    }


def _build_synthetic_cohort() -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """
    Create a deterministic 12-case, 8-patient cohort designed to exercise all
    7 selection categories, distinct-patient preference, legacy-test preference,
    and split leakage accounting.
    """
    cases = [
        # P01: highest NETC collision among 4-label cases (50% collision!) -> netc_present
        _make_case_row(
            "BraTS-GLI-00001-100",
            "BraTS-GLI-00001",
            "100",
            voxels_netc=2000,
            voxels_snfh=2000,
            voxels_et=1000,
            voxels_rc=1500,
            sim_split="train",
            committed_split="train",
        ),
        # P01 second scan (netc_absent candidate, SAME patient as P01 — should be skipped in favor of P02!)
        _make_case_row(
            "BraTS-GLI-00001-101",
            "BraTS-GLI-00001",
            "101",
            voxels_netc=0,
            voxels_snfh=5000,
            voxels_et=1000,
            voxels_rc=1200,
            sim_split="val",
            committed_split="val",
        ),
        # P02: netc_absent (has_netc=0, has_et=1, has_rc=1), vol_wt = 6.0 (exact stratum median = 6.0!)
        _make_case_row(
            "BraTS-GLI-00002-100",
            "BraTS-GLI-00002",
            "100",
            voxels_netc=0,
            voxels_snfh=4800,
            voxels_et=1200,
            voxels_rc=800,
            sim_split="train",
            committed_split="train",
        ),
        # P02 second scan (leaks train->test)
        _make_case_row(
            "BraTS-GLI-00002-101",
            "BraTS-GLI-00002",
            "101",
            voxels_netc=400,
            voxels_snfh=3600,
            voxels_et=5000,
            voxels_rc=3000,
            sim_split="test",
            committed_split="test",
            in_legacy_test_json=1,
        ),
        # P03: et_present median candidate (ET = 1020 vox = 1.02 cm3, uniquely closest to median 1.0)
        _make_case_row(
            "BraTS-GLI-00003-100",
            "BraTS-GLI-00003",
            "100",
            voxels_netc=200,
            voxels_snfh=4000,
            voxels_et=1020,
            voxels_rc=900,
            sim_split="train",
        ),
        # P04: et_absent + in_legacy_test_json=1 -> must win et_absent!
        _make_case_row(
            "BraTS-GLI-00004-100",
            "BraTS-GLI-00004",
            "100",
            voxels_netc=0,
            voxels_snfh=4200,
            voxels_et=0,
            voxels_rc=1100,
            sim_split="test",
            in_legacy_test_json=1,
        ),
        # P04 train scan (so P04 leaks train->test)
        _make_case_row(
            "BraTS-GLI-00004-101",
            "BraTS-GLI-00004",
            "101",
            voxels_netc=0,
            voxels_snfh=8000,
            voxels_et=0,
            voxels_rc=2000,
            sim_split="train",
        ),
        # P05: rc_present median candidate (RC = 1150 vox = 1.15 cm3)
        _make_case_row(
            "BraTS-GLI-00005-100",
            "BraTS-GLI-00005",
            "100",
            voxels_netc=300,
            voxels_snfh=3500,
            voxels_et=2500,
            voxels_rc=1150,
            sim_split="train",
        ),
        # P06: rc_absent + in_legacy_test_json=1 -> must win rc_absent!
        _make_case_row(
            "BraTS-GLI-00006-100",
            "BraTS-GLI-00006",
            "100",
            voxels_netc=100,
            voxels_snfh=3800,
            voxels_et=800,
            voxels_rc=0,
            sim_split="test",
            in_legacy_test_json=1,
        ),
        # P06 train scan
        _make_case_row(
            "BraTS-GLI-00006-101",
            "BraTS-GLI-00006",
            "101",
            voxels_netc=0,
            voxels_snfh=7000,
            voxels_et=900,
            voxels_rc=0,
            sim_split="train",
        ),
        # P07: small_lesion (voxels_et = 35 in [10, 500]) -> must win small_lesion!
        _make_case_row(
            "BraTS-GLI-00007-100",
            "BraTS-GLI-00007",
            "100",
            voxels_netc=0,
            voxels_snfh=2500,
            voxels_et=35,
            voxels_rc=1000,
            sim_split="train",
        ),
        # P08: unseen val patient (no train scan) + larger small_lesion (voxels_et=180)
        _make_case_row(
            "BraTS-GLI-00008-100",
            "BraTS-GLI-00008",
            "100",
            voxels_netc=0,
            voxels_snfh=3000,
            voxels_et=180,
            voxels_rc=0,
            sim_split="val",
        ),
    ]

    # Build patient_summary rows directly from cases
    by_pt: Dict[str, List[Dict[str, Any]]] = {}
    for c in cases:
        by_pt.setdefault(c["patient_id"], []).append(c)

    patients: List[Dict[str, Any]] = []
    for pid in sorted(by_pt):
        pts = by_pt[pid]
        n_st = sum(1 for r in pts if r["sim_split"] == "train")
        n_sv = sum(1 for r in pts if r["sim_split"] == "val")
        n_ste = sum(1 for r in pts if r["sim_split"] == "test")
        n_ct = sum(1 for r in pts if r["committed_split"] == "train")
        n_cv = sum(1 for r in pts if r["committed_split"] == "val")
        n_cte = sum(1 for r in pts if r["committed_split"] == "test")
        ltv = 1 if (n_st > 0 and n_sv > 0) else 0
        ltt = 1 if (n_st > 0 and n_ste > 0) else 0
        lany = 1 if (sum(1 for n in (n_st, n_sv, n_ste) if n > 0) >= 2) else 0
        patients.append(
            {
                "patient_id": pid,
                "n_timepoints": len(pts),
                "timepoints": ";".join(sorted(r["timepoint"] for r in pts)),
                "n_has_netc": sum(r["has_netc"] for r in pts),
                "n_has_snfh": sum(r["has_snfh"] for r in pts),
                "n_has_et": sum(r["has_et"] for r in pts),
                "n_has_rc": sum(r["has_rc"] for r in pts),
                "n_sim_train": n_st,
                "n_sim_val": n_sv,
                "n_sim_test": n_ste,
                "n_committed_train": n_ct,
                "n_committed_val": n_cv,
                "n_committed_test": n_cte,
                "leaks_train_val": ltv,
                "leaks_train_test": ltt,
                "leaks_any": lany,
            }
        )
    return cases, patients


def _write_synthetic_nifti_case(
    data_dir: Path,
    case_row: Dict[str, Any],
    *,
    use_gz: bool = False,
    flip_x_affine: bool = False,
) -> Path:
    """Create tiny synthetic 32×32×32 T1c, T2-FLAIR, and 5-class Seg NIfTIs."""
    case_id = case_row["case_id"]
    case_dir = data_dir / case_id
    case_dir.mkdir(parents=True, exist_ok=True)

    shape = (32, 32, 32)
    xx, yy, zz = np.ogrid[: shape[0], : shape[1], : shape[2]]
    brain = ((xx - 16) ** 2 + (yy - 16) ** 2 + (zz - 16) ** 2) <= 12**2

    t1c = np.zeros(shape, dtype=np.float32)
    t2f = np.zeros(shape, dtype=np.float32)
    z_grad = np.broadcast_to((zz / 32.0).astype(np.float32), shape)
    y_grad = np.broadcast_to((yy / 32.0).astype(np.float32), shape)
    t1c[brain] = 100.0 + 15.0 * z_grad[brain]
    t2f[brain] = 80.0 + 20.0 * y_grad[brain]

    seg = np.zeros(shape, dtype=np.int16)
    if case_row["has_snfh"]:
        snfh_mask = ((xx - 16) ** 2 + (yy - 16) ** 2 + (zz - 16) ** 2) <= 6**2
        seg[snfh_mask] = 2
        t2f[snfh_mask] = 220.0
    if case_row["has_rc"]:
        rc_mask = ((xx - 13) ** 2 + (yy - 15) ** 2 + (zz - 16) ** 2) <= 3**2
        seg[rc_mask] = 4
        t1c[rc_mask] = 25.0
    if case_row["has_netc"]:
        netc_mask = ((xx - 18) ** 2 + (yy - 17) ** 2 + (zz - 16) ** 2) <= 3**2
        seg[netc_mask] = 1
        t1c[netc_mask] = 45.0
    if case_row["has_et"]:
        if case_row["voxels_et"] <= 100:
            # Tiny focal enhancing lesion (2x2x2 cube)
            seg[20:22, 18:20, 16:18] = 3
            t1c[20:22, 18:20, 16:18] = 260.0
        else:
            # Hollow enhancing ring (tests focus slice picking on non-convex shapes!)
            r2 = (xx - 18) ** 2 + (yy - 17) ** 2 + (zz - 16) ** 2
            et_ring = (r2 >= 3**2) & (r2 <= 4**2)
            seg[et_ring] = 3
            t1c[et_ring] = 255.0

    affine = np.eye(4, dtype=np.float64)
    if flip_x_affine:
        # LPS-like flipped X axis to verify canonicalization to RAS
        affine[0, 0] = -1.0
        affine[0, 3] = 31.0

    ext = ".nii.gz" if use_gz else ".nii"
    nib.save(nib.Nifti1Image(t1c, affine), str(case_dir / f"{case_id}-t1c{ext}"))
    nib.save(nib.Nifti1Image(t2f, affine), str(case_dir / f"{case_id}-t2f{ext}"))
    nib.save(nib.Nifti1Image(seg, affine), str(case_dir / f"{case_id}-seg{ext}"))
    return case_dir


def _assert_valid_png(path: Path, min_bytes: int = 5000) -> None:
    assert path.exists(), f"Expected PNG missing: {path}"
    data = path.read_bytes()
    assert data[:8] == PNG_SIGNATURE, f"Invalid PNG signature in {path}"
    assert len(data) >= min_bytes, f"PNG unexpectedly small ({len(data)} bytes): {path}"


# ══════════════════════════════════════════════════════════════════════════════
# TEST 1: DETERMINISTIC EXAMPLE SELECTION
# ══════════════════════════════════════════════════════════════════════════════


def test_select_audit_examples_deterministic_and_distinct_patients():
    cases, _ = _build_synthetic_cohort()

    res1 = select_audit_examples(cases)
    # Reversing input order must yield identical output (full determinism)
    res2 = select_audit_examples(list(reversed(cases)))
    assert res1 == res2

    assert res1["categories_order"] == list(CATEGORY_ORDER)
    assert set(res1["examples"].keys()) == set(CATEGORY_ORDER)
    assert res1["n_total_cases"] == len(cases)

    ex = res1["examples"]
    # Exact expected picks for every single category
    assert ex["netc_present"]["case_id"] == "BraTS-GLI-00001-100"
    assert ex["netc_present"]["focus_label"] == 1
    assert ex["netc_present"]["n_candidates"] == 4

    # P01-101 had identical vol_wt=6.0, but P01 was already picked for netc_present -> P02 wins!
    assert ex["netc_absent"]["case_id"] == "BraTS-GLI-00002-100"
    assert ex["netc_absent"]["preference_tier_used"] == "unseen_patient"
    assert ex["netc_absent"]["has_labels"]["netc"] is False
    assert ex["netc_absent"]["has_labels"]["et"] is True
    assert ex["netc_absent"]["has_labels"]["rc"] is True

    # Median ET among 10 ET+ cases is 1.05 -> P03-100 (1.1 cm3) is closest unseen patient
    assert ex["et_present"]["case_id"] == "BraTS-GLI-00003-100"
    assert ex["et_present"]["focus_label"] == 3

    # P04-100 has has_et=0 AND in_legacy_test_json=1 -> must beat P04-101
    assert ex["et_absent"]["case_id"] == "BraTS-GLI-00004-100"
    assert ex["et_absent"]["in_legacy_test_json"] is True
    assert ex["et_absent"]["has_labels"]["et"] is False
    assert ex["et_absent"]["focus_label"] is None

    # P05-100 is closest unseen patient to median RC volume
    assert ex["rc_present"]["case_id"] == "BraTS-GLI-00005-100"
    assert ex["rc_present"]["focus_label"] == 4

    # P06-100 has has_rc=0 AND in_legacy_test_json=1
    assert ex["rc_absent"]["case_id"] == "BraTS-GLI-00006-100"
    assert ex["rc_absent"]["in_legacy_test_json"] is True
    assert ex["rc_absent"]["has_labels"]["rc"] is False

    # P07-100 has smallest non-zero voxels_et=35 in [10, 500]
    assert ex["small_lesion"]["case_id"] == "BraTS-GLI-00007-100"
    assert ex["small_lesion"]["voxels"]["et"] == 35
    assert ex["small_lesion"]["focus_label"] == 3

    # All 7 selected examples come from 7 distinct patients!
    picked_patients = {ex[c]["patient_id"] for c in CATEGORY_ORDER}
    assert len(picked_patients) == 7
    assert res1["n_distinct_patients_selected"] == 7

    # Metadata completeness check
    for cat in CATEGORY_ORDER:
        rec = ex[cat]
        assert rec["selection_rule_description"]
        assert rec["filter_criteria"]
        assert rec["n_candidates"] >= 1
        assert rec["overlay_png_path"] == f"figures/overlays/{cat}_{rec['case_id']}_triplanar.png"


# ══════════════════════════════════════════════════════════════════════════════
# TEST 2: SUMMARY CHART GENERATION & METRIC FIDELITY
# ══════════════════════════════════════════════════════════════════════════════


def test_summary_charts_generation_and_plotted_values(tmp_path: Path):
    cases, patients = _build_synthetic_cohort()
    figs_dir = tmp_path / "figures"

    # Chart 1: Patient Timepoint Distribution
    out1 = figs_dir / "patient_timepoint_distribution.png"
    stats1 = plot_patient_timepoint_distribution(patients, cases, out1)
    _assert_valid_png(out1)
    assert stats1["n_scans"] == 12
    assert stats1["n_patients"] == 8
    assert stats1["min_timepoints"] == 1
    assert stats1["max_timepoints"] == 2
    assert stats1["frequency_distribution"] == {1: 4, 2: 4}
    assert stats1["n_multi_timepoint_patients"] == 4

    # Chart 2: Label Presence, Volume & LABEL_MAP Impact
    out2 = figs_dir / "label_presence_and_volume.png"
    stats2 = plot_label_presence_and_volume(cases, out2)
    _assert_valid_png(out2)
    assert stats2["n_cases"] == 12
    assert stats2["presence"]["NETC"]["present"] == 5
    assert stats2["presence"]["SNFH"]["present"] == 12
    assert stats2["presence"]["ET"]["present"] == 10
    assert stats2["presence"]["RC"]["present"] == 9
    assert stats2["label_map_impact"]["n_netc_collision_cases"] == 5
    assert stats2["label_map_impact"]["n_rc_mislabeled_cases"] == 9
    assert stats2["label_map_impact"]["peak_collision_case_id"] == "BraTS-GLI-00001-100"
    assert stats2["label_map_impact"]["peak_collision_pct"] == pytest.approx(50.0, abs=1e-3)

    # Chart 3: Historical Split Leakage
    out3 = figs_dir / "historical_split_leakage.png"
    stats3 = plot_historical_split_leakage(patients, cases, out3)
    _assert_valid_png(out3)
    assert stats3["train_scans"] == 7
    assert stats3["val_scans"] == 2
    assert stats3["test_scans"] == 3
    # Val: P01-101 leaked from train (1), P08-100 unseen (1)
    assert stats3["val_leaked_scans"] == 1
    assert stats3["val_unseen_scans"] == 1
    # Test: P02-101, P04-100, P06-100 all leaked from train (3/3)
    assert stats3["test_leaked_scans"] == 3
    assert stats3["test_unseen_scans"] == 0
    assert stats3["any_leaked_patients"] == 4
    # Committed split inset stats (P01 + P02 -> 4 cases: 2 train, 1 val, 1 test, 100% overlap)
    assert stats3["committed_split"]["total_cases"] == 4
    assert stats3["committed_split"]["n_patients"] == 2
    assert stats3["committed_split"]["eval_leaked_scans"] == 2
    assert stats3["committed_split"]["eval_total_scans"] == 2


# ══════════════════════════════════════════════════════════════════════════════
# TEST 3: FOCUS SLICE SELECTION, TRIPLANAR OVERLAYS & END-TO-END CLI PIPELINE
# ══════════════════════════════════════════════════════════════════════════════


def test_select_focus_slice_coords_hollow_ring_stays_inside_mask():
    """On a hollow spherical shell, the chosen (x, y, z) MUST lie on the shell, not the empty center."""
    seg = np.zeros((32, 32, 32), dtype=np.int16)
    xx, yy, zz = np.ogrid[:32, :32, :32]
    r2 = (xx - 16) ** 2 + (yy - 16) ** 2 + (zz - 16) ** 2
    ring = (r2 >= 4**2) & (r2 <= 5**2)
    seg[ring] = 3

    x0, y0, z0 = select_focus_slice_coords(seg, focus_label=3)
    assert seg[x0, y0, z0] == 3
    assert np.any(seg[:, :, z0] == 3)
    assert np.any(seg[:, y0, :] == 3)
    assert np.any(seg[x0, :, :] == 3)


def test_end_to_end_pipeline_overlays_and_contact_sheet(tmp_path: Path):
    cases, patients = _build_synthetic_cohort()
    audit_dir = tmp_path / "audit"
    data_dir = tmp_path / "raw_data"
    audit_dir.mkdir(parents=True)
    data_dir.mkdir(parents=True)

    # Write synthetic CSVs + JSON matching Agent A's exact schema
    with (audit_dir / "case_inventory.csv").open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=CASE_COLUMNS)
        w.writeheader()
        w.writerows(cases)

    with (audit_dir / "patient_summary.csv").open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=PATIENT_COLUMNS)
        w.writeheader()
        w.writerows(patients)

    (audit_dir / "dataset_audit_summary.json").write_text(
        json.dumps({"schema_version": "1.0", "data_dir": str(data_dir)}),
        encoding="utf-8",
    )

    # Write synthetic NIfTI volumes for all cases (mix .nii and .nii.gz + flipped affine)
    for idx, c in enumerate(cases):
        _write_synthetic_nifti_case(
            data_dir,
            c,
            use_gz=(idx % 2 == 1),
            flip_x_affine=(idx % 3 == 0),
        )

    results = run_audit_visualizations(audit_dir=audit_dir, data_dir=data_dir)

    # Verify all 3 summary charts exist and are valid PNGs
    _assert_valid_png(audit_dir / "figures" / "patient_timepoint_distribution.png")
    _assert_valid_png(audit_dir / "figures" / "label_presence_and_volume.png")
    _assert_valid_png(audit_dir / "figures" / "historical_split_leakage.png")

    # Verify selected_examples.json
    sel_json_path = audit_dir / "selected_examples.json"
    assert sel_json_path.exists()
    sel = json.loads(sel_json_path.read_text(encoding="utf-8"))
    assert sel["categories_order"] == list(CATEGORY_ORDER)

    for cat in CATEGORY_ORDER:
        ex = sel["examples"][cat]
        png_path = audit_dir / ex["overlay_png_path"]
        _assert_valid_png(png_path, min_bytes=10000)

        # Verify slice_coords_ras was recorded and points inside focus / foreground mask
        coords = ex["slice_coords_ras"]
        assert isinstance(coords, list) and len(coords) == 3
        x0, y0, z0 = coords
        ov = results["overlays"][cat]
        assert ov["slice_coords_ras"] == coords
        focus_lbl = ex["focus_label"]
        if focus_lbl in (1, 2, 3, 4):
            assert ov["focus_mask_voxel_count_at_center"] == focus_lbl
        else:
            assert ov["focus_mask_voxel_count_at_center"] > 0

    # Verify contact sheet
    _assert_valid_png(audit_dir / "figures" / "selected_examples_contact_sheet.png", min_bytes=10000)
