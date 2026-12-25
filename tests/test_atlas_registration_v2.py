"""
Fast unit & contract tests for Feature 2 (`src/cranovision/atlas/registration_v2.py`).

Verifies:
1. NIfTI RAS+ vs. ANTs/ITK LPS+ orientation conversion and empirical L/R agreement
   against FSL Harvard-Oxford lateralized subcortical labels (Left 1..7,9..11 vs Right 12..21).
2. Discrete 5-label preservation ({0, 1, 2, 3, 4}) under genericLabel/nearestNeighbor
   warping (zero invented labels; rejects unexpected labels) and scalar heatmap linear warping.
3. Independent QC gate (`evaluate_registration_qc_v2`) pass/fail behavior, including
   automatic atlas interpretation suppression whenever QC fails (never leaks labels!).
4. Strict outer-test lock (`assert_not_outer_test_case`) rejecting Fold 0 outer-test IDs
   while allowing Fold 0 inner-val IDs.
5. Multi-compartment exploratory atlas context (`compute_exploratory_atlas_context_v2`):
   separate breakdown of NETC, SNFH, ET, RC + TC/WT excluding RC, authoritative native
   volumes preserved unchanged, explicit 25% threshold & exploratory non-clinical metadata.
"""
from __future__ import annotations

from pathlib import Path
import json

import ants
import nibabel as nib
import numpy as np
import pytest

from src.cranovision.atlas.registration_v2 import (
    ATLAS_PROVENANCE_V2,
    CANONICAL_MNI6_AFFINE,
    CANONICAL_MNI6_SHAPE,
    DEFAULT_SPLIT_MANIFEST,
    HO_LEFT_SUBCORTICAL_IDS,
    HO_RIGHT_SUBCORTICAL_IDS,
    INTERPOLATION_POLICY_V2,
    QC_THRESHOLDS_V2,
    ants_voxels_to_lps_mm,
    assert_not_outer_test_case,
    build_healthy_brain_registration_mask,
    classify_hemisphere_lps,
    classify_hemisphere_ras,
    compute_exploratory_atlas_context_v2,
    evaluate_registration_qc_v2,
    load_fold0_partitions,
    lps_to_ras_mm,
    ras_to_lps_mm,
    resolve_template_and_atlas_paths_v2,
    verify_harvard_oxford_lr_orientation,
    voxels_to_ras_mm,
    warp_volume_v2,
)


def _make_synthetic_ants_image(
    arr: np.ndarray,
    *,
    origin: tuple[float, float, float] = (-20.0, 20.0, -20.0),
    spacing: tuple[float, float, float] = (1.0, 1.0, 1.0),
    direction: np.ndarray | None = None,
) -> ants.ANTsImage:
    """Create an ANTsImage with LAS-equivalent LPS direction (x_LPS increases with i -> x_RAS decreases)."""
    if direction is None:
        # Matches LAS NIfTI affine [[-1,0,0,20],[0,1,0,-20],[0,0,1,-20]] in ANTs LPS+:
        # origin_LPS = (-20, +20, -20), direction = diag(+1, -1, +1)
        direction = np.array([[1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, 1.0]])
    return ants.from_numpy(
        arr.astype(np.float32),
        origin=origin,
        spacing=spacing,
        direction=direction,
    )


def _make_synthetic_brain_and_atlas(shape: tuple[int, int, int] = (41, 41, 41)):
    """Build a small 3D synthetic brain + matched lateralized HO-like subcortical/cortical atlas."""
    cx, cy, cz = shape[0] // 2, shape[1] // 2, shape[2] // 2
    zz, yy, xx = np.meshgrid(
        np.arange(shape[0]), np.arange(shape[1]), np.arange(shape[2]), indexing="ij"
    )
    r2 = (zz - cx) ** 2 + (yy - cy) ** 2 + (xx - cz) ** 2
    brain_mask = r2 <= 14**2

    # Structured T1-like intensity inside brain (positive smooth gradient + ventricles)
    t1 = np.zeros(shape, dtype=np.float32)
    t1[brain_mask] = 100.0 + 40.0 * np.cos(0.25 * (zz[brain_mask] - cx)) * np.cos(
        0.25 * (yy[brain_mask] - cy)
    ) + 20.0 * np.sin(0.2 * (xx[brain_mask] - cz))
    t1[r2 <= 4**2] = 25.0  # central ventricle-like dark core

    # LAS origin=(-20, 20, -20), dir=diag(1, -1, 1):
    # i=0 -> x_LPS=-20 -> x_RAS=+20 (Right); i=40 -> x_LPS=+20 -> x_RAS=-20 (Left)
    ho_sub = np.zeros(shape, dtype=np.int32)
    ho_sub[brain_mask & (zz > cx)] = 1   # Left Cerebral White Matter
    ho_sub[brain_mask & (zz < cx)] = 12  # Right Cerebral White Matter

    ho_cort = np.zeros(shape, dtype=np.int32)
    shell = brain_mask & (r2 >= 10**2)
    ho_cort[shell & (yy >= cy)] = 1  # Frontal Pole
    ho_cort[shell & (yy < cy)] = 48  # Occipital Pole

    # 5-class BraTS mask in the Left hemisphere (zz > cx) with all 4 foreground compartments
    seg = np.zeros(shape, dtype=np.int16)
    seg[cx + 3 : cx + 6, cy - 2 : cy + 2, cz - 2 : cz + 2] = 1  # NETC (48 vox)
    seg[cx + 6 : cx + 10, cy - 3 : cy + 3, cz - 3 : cz + 3] = 2  # SNFH (144 vox)
    seg[cx + 2 : cx + 4, cy + 2 : cy + 5, cz - 2 : cz + 2] = 3  # ET (24 vox)
    seg[cx + 10 : cx + 12, cy - 2 : cy + 2, cz - 2 : cz + 2] = 4  # RC (32 vox)

    return (
        _make_synthetic_ants_image(t1),
        _make_synthetic_ants_image(brain_mask.astype(np.float32)),
        _make_synthetic_ants_image(ho_cort.astype(np.float32)),
        _make_synthetic_ants_image(ho_sub.astype(np.float32)),
        _make_synthetic_ants_image(seg.astype(np.float32)),
    )


# ---------------------------------------------------------------------------
# 1. RAS+ / LPS+ Orientation & Harvard-Oxford Lateralization Verification
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("invalid_ncc", [float("nan"), float("inf"), -float("inf")])
def test_registration_qc_rejects_nonfinite_correlation(monkeypatch, invalid_ncc):
    t1, tmask, _, ho_sub, _ = _make_synthetic_brain_and_atlas()
    monkeypatch.setattr(np, "corrcoef", lambda *args, **kwargs: np.array([[1.0, invalid_ncc], [invalid_ncc, 1.0]]))
    qc = evaluate_registration_qc_v2(
        warped_t1_img=t1, template_t1_img=t1,
        template_brain_mask_img=tmask, ho_subcortical_img=ho_sub,
    )
    assert qc["qc_passed"] is False
    assert qc["suppress_atlas_interpretation"] is True
    assert "nonfinite_registration_metric: healthy_ncc" in qc["failure_reasons"]
    assert qc["metrics"]["healthy_ncc"] is None
    json.dumps(qc, allow_nan=False)


@pytest.mark.parametrize("field_state", ["missing", "empty", "nonfinite"])
def test_registration_qc_requires_valid_supplied_deformation(tmp_path, monkeypatch, field_state):
    t1, tmask, _, ho_sub, _ = _make_synthetic_brain_and_atlas()
    field = tmp_path / "deformation.nii.gz"
    if field_state != "missing":
        field.write_bytes(b"fixture" if field_state == "nonfinite" else b"")
    if field_state == "nonfinite":
        jacobian = _make_synthetic_ants_image(np.full(t1.shape, np.nan, dtype=np.float32))
        monkeypatch.setattr(ants, "create_jacobian_determinant_image", lambda *args, **kwargs: jacobian)
    qc = evaluate_registration_qc_v2(
        warped_t1_img=t1, template_t1_img=t1,
        template_brain_mask_img=tmask, ho_subcortical_img=ho_sub,
        fwd_warp_path=field,
    )
    assert qc["qc_passed"] is False
    assert qc["suppress_atlas_interpretation"] is True
    if field_state == "nonfinite":
        assert "nonfinite_registration_metric: min_det_j_healthy" in qc["failure_reasons"]
        json.dumps(qc, allow_nan=False)
    else:
        assert "required_deformation_field_missing_or_empty" in qc["failure_reasons"]


def test_ras_lps_conversion_and_hemisphere_classification():
    ras_pts = np.array([[-30.0, 10.0, 5.0], [25.0, -15.0, 12.0], [0.0, 0.0, 0.0]])
    lps_pts = ras_to_lps_mm(ras_pts)
    assert np.allclose(lps_pts, np.array([[30.0, -10.0, 5.0], [-25.0, 15.0, 12.0], [0.0, 0.0, 0.0]]))
    assert np.allclose(lps_to_ras_mm(lps_pts), ras_pts)

    h_ras = classify_hemisphere_ras(ras_pts)
    h_lps = classify_hemisphere_lps(lps_pts)
    assert h_ras == h_lps
    assert h_ras["left_pct"] == pytest.approx(33.333, abs=0.01)
    assert h_ras["right_pct"] == pytest.approx(33.333, abs=0.01)
    assert h_ras["midline_pct"] == pytest.approx(33.333, abs=0.01)


def test_real_harvard_oxford_subcortical_lr_orientation_zero_inversions():
    paths = resolve_template_and_atlas_paths_v2(allow_download=False)
    audit = verify_harvard_oxford_lr_orientation(paths["ho_subcortical"])
    assert audit["lr_verified"] is True
    assert audit["axcodes"] == "LAS"
    assert tuple(audit["shape"]) == CANONICAL_MNI6_SHAPE
    assert audit["ras_left_x_mean_mm"] < -20.0
    assert audit["ras_right_x_mean_mm"] > 20.0
    assert audit["lps_left_x_mean_mm"] > 20.0
    assert audit["lps_right_x_mean_mm"] < -20.0
    assert audit["left_in_left_incl_midline_pct"] >= 99.0
    assert audit["right_in_right_incl_midline_pct"] >= 99.0
    assert audit["max_ras_lps_conversion_error_mm"] < 1e-4

    # Also confirm canonicalized MNI152NLin6Asym LAS template matches Harvard-Oxford grid exactly
    tpl_nib = nib.load(str(paths["mni6_t1_las"]))
    ho_nib = nib.load(str(paths["ho_subcortical"]))
    assert tpl_nib.shape == ho_nib.shape == CANONICAL_MNI6_SHAPE
    assert np.allclose(tpl_nib.affine, CANONICAL_MNI6_AFFINE, atol=1e-4)
    assert np.allclose(ho_nib.affine, CANONICAL_MNI6_AFFINE, atol=1e-4)


# ---------------------------------------------------------------------------
# 2. Outer-Test Lock Enforcement
# ---------------------------------------------------------------------------

def test_outer_test_lock_blocks_test_cases_and_allows_inner_val():
    parts = load_fold0_partitions(DEFAULT_SPLIT_MANIFEST)
    assert len(parts["val_cases"]) == 41
    assert len(parts["test_cases"]) == 41
    assert set(parts["val_cases"]).isdisjoint(set(parts["test_cases"]))

    # Every inner-val case is allowed
    assert_not_outer_test_case(parts["val_cases"][0])
    assert_not_outer_test_case("BraTS-GLI-02194-103")

    # Every outer-test case raises PermissionError
    with pytest.raises(PermissionError, match="OUTER-TEST LOCK VIOLATION"):
        assert_not_outer_test_case(parts["test_cases"][0])


# ---------------------------------------------------------------------------
# 3. Discrete 5-Label Preservation & Interpolation Policy
# ---------------------------------------------------------------------------

def test_discrete_5label_preservation_and_heatmap_warping(tmp_path: Path):
    t1, _, _, _, seg = _make_synthetic_brain_and_atlas()
    # Create a small rigid translation transform via ANTs
    shifted_arr = np.roll(t1.numpy(), shift=2, axis=1)
    shifted_t1 = _make_synthetic_ants_image(shifted_arr)
    tx = ants.create_ants_transform(
        transform_type="Euler3DTransform",
        parameters=[0.0, 0.0, 0.0, 1.5, -1.5, 0.5],
        fixed_parameters=[0.0, 0.0, 0.0],
    )
    tx_path = tmp_path / "test_rigid.mat"
    ants.write_transform(tx, str(tx_path))

    # Discrete 5-class mask warped with genericLabel preserves exact label subset {0,1,2,3,4}
    warped_seg = warp_volume_v2(
        seg, shifted_t1, [str(tx_path)], volume_type="discrete_mask"
    )
    out_labels = set(np.unique(np.rint(warped_seg.numpy()).astype(np.int32)).tolist())
    assert out_labels.issubset({0, 1, 2, 3, 4})
    assert {1, 2, 3, 4}.issubset(out_labels)

    # Scalar heatmap warped with linear remains finite and non-negative
    hm = _make_synthetic_ants_image(np.clip(t1.numpy() / 160.0, 0.0, 1.0))
    warped_hm = warp_volume_v2(
        hm, shifted_t1, [str(tx_path)], volume_type="scalar_heatmap"
    )
    whm = warped_hm.numpy()
    assert np.isfinite(whm).all()
    assert float(whm.min()) >= 0.0
    assert float(whm.max()) <= 1.01

    # Unexpected discrete label (e.g., 7) is rejected
    bad_seg = _make_synthetic_ants_image(np.where(seg.numpy() == 4, 7.0, seg.numpy()))
    with pytest.raises(ValueError, match="Unexpected BraTS discrete labels"):
        warp_volume_v2(bad_seg, shifted_t1, [], volume_type="discrete_mask")

    # Cost-function mask excludes dilated lesion/cavity voxels
    reg_mask = build_healthy_brain_registration_mask(t1, seg, dilate_voxels=2)
    assert np.sum((reg_mask.numpy() > 0) & (seg.numpy() > 0)) == 0
    assert np.sum(reg_mask.numpy() > 0) > 0


# ---------------------------------------------------------------------------
# 4. QC Gate Pass / Fail & Automatic Atlas Suppression
# ---------------------------------------------------------------------------

def test_qc_gate_passes_aligned_and_suppresses_misaligned_and_lr_flipped(tmp_path: Path):
    t1, tmask, ho_cort, ho_sub, seg = _make_synthetic_brain_and_atlas()

    # Case A: Perfectly aligned -> QC PASS
    qc_pass = evaluate_registration_qc_v2(
        warped_t1_img=t1,
        template_t1_img=t1,
        template_brain_mask_img=tmask,
        ho_subcortical_img=ho_sub,
        native_t1_img=t1,
        native_mask_img=seg,
        warped_mask_img=seg,
        inverse_ho_subcortical_img=ho_sub,
    )
    assert qc_pass["qc_passed"] is True
    assert qc_pass["status"] == "passed"
    assert qc_pass["suppress_atlas_interpretation"] is False
    assert qc_pass["metrics"]["healthy_brain_dice"] == pytest.approx(1.0, abs=1e-4)
    assert qc_pass["metrics"]["healthy_ncc"] == pytest.approx(1.0, abs=1e-4)
    assert qc_pass["metrics"]["lesion_lr_flip"] is False

    # Case B: Severely shifted brain -> QC FAIL (Dice < 0.90, centroid shift > 3 mm)
    shifted_t1 = _make_synthetic_ants_image(np.roll(t1.numpy(), shift=10, axis=0))
    qc_fail_shift = evaluate_registration_qc_v2(
        warped_t1_img=shifted_t1,
        template_t1_img=t1,
        template_brain_mask_img=tmask,
        ho_subcortical_img=ho_sub,
        native_t1_img=t1,
        native_mask_img=seg,
        warped_mask_img=seg,
    )
    assert qc_fail_shift["qc_passed"] is False
    assert qc_fail_shift["suppress_atlas_interpretation"] is True
    assert any("healthy_brain_dice" in r for r in qc_fail_shift["failure_reasons"])

    # Case C: L/R flipped warped lesion -> QC FAIL with lesion_lr_flip=True
    flipped_seg = _make_synthetic_ants_image(seg.numpy()[::-1, :, :])
    qc_fail_flip = evaluate_registration_qc_v2(
        warped_t1_img=t1,
        template_t1_img=t1,
        template_brain_mask_img=tmask,
        ho_subcortical_img=ho_sub,
        native_t1_img=t1,
        native_mask_img=seg,
        warped_mask_img=flipped_seg,
    )
    assert qc_fail_flip["qc_passed"] is False
    assert qc_fail_flip["metrics"]["lesion_lr_flip"] is True
    assert any("lesion_lr_flip=True" in r for r in qc_fail_flip["failure_reasons"])

    # Save synthetic files to verify compute_exploratory_atlas_context_v2
    seg_path = tmp_path / "native_seg.nii.gz"
    inv_cort_path = tmp_path / "inv_cort.nii.gz"
    inv_sub_path = tmp_path / "inv_sub.nii.gz"
    ants.image_write(seg, str(seg_path))
    ants.image_write(ho_cort, str(inv_cort_path))
    ants.image_write(ho_sub, str(inv_sub_path))

    # Suppression check: failed QC MUST return atlas_available=False and empty compartments!
    suppressed = compute_exploratory_atlas_context_v2(
        native_mask_path=seg_path,
        registration_result={
            "case_id": "SYNTH-001",
            "method": "identity",
            "qc": qc_fail_shift,
            "paths": {
                "ho_cortical_in_patient_native": str(inv_cort_path),
                "ho_subcortical_in_patient_native": str(inv_sub_path),
            },
        },
    )
    assert suppressed["atlas_available"] is False
    assert suppressed["status"] == "suppressed_qc_failed"
    assert suppressed["compartments"] == {}
    assert len(suppressed["suppression_reasons"]) >= 1
    assert suppressed["probability_threshold_pct"] == 25
    assert "exploratory" in suppressed["disclaimer"].lower()
    # Authoritative native volumes are STILL preserved even when atlas is suppressed!
    assert suppressed["authoritative_native_volumes_ml"]["RC"] == pytest.approx(0.032, abs=1e-4)

    # Passing QC returns per-compartment breakdown for all 4 classes + TC/WT excluding RC
    available = compute_exploratory_atlas_context_v2(
        native_mask_path=seg_path,
        registration_result={
            "case_id": "SYNTH-001",
            "method": "syn_masked",
            "qc": qc_pass,
            "paths": {
                "ho_cortical_in_patient_native": str(inv_cort_path),
                "ho_subcortical_in_patient_native": str(inv_sub_path),
            },
        },
    )
    assert available["atlas_available"] is True
    assert available["status"] == "available_exploratory"
    assert available["probability_threshold_pct"] == 25
    assert available["interpretation_scope"] == "exploratory_anatomical_context_only"
    assert available["rc_excluded_from_tc_and_wt"] is True
    assert set(available["compartments"].keys()) == {"NETC", "SNFH", "ET", "RC"}
    assert available["compartments"]["NETC"]["native_volume_ml"] == pytest.approx(0.048, abs=1e-4)
    assert available["compartments"]["SNFH"]["native_volume_ml"] == pytest.approx(0.144, abs=1e-4)
    assert available["compartments"]["ET"]["native_volume_ml"] == pytest.approx(0.024, abs=1e-4)
    assert available["compartments"]["RC"]["native_volume_ml"] == pytest.approx(0.032, abs=1e-4)
    # TC = NETC + ET (0.072), WT = NETC + SNFH + ET (0.216) — strictly excluding RC (0.032)!
    assert available["derived_regions"]["TC"]["native_volume_ml"] == pytest.approx(0.072, abs=1e-4)
    assert available["derived_regions"]["WT"]["native_volume_ml"] == pytest.approx(0.216, abs=1e-4)
    assert available["derived_regions"]["ALL_FOREGROUND"]["native_volume_ml"] == pytest.approx(0.248, abs=1e-4)
    # Every compartment is in the Left hemisphere -> lateralization == "left" and subcortical label = Left Cerebral White Matter
    for code in ("NETC", "SNFH", "ET", "RC"):
        assert available["compartments"][code]["hemisphere"]["lateralization"] == "left"
        assert available["compartments"][code]["top_subcortical_regions"][0]["region_name"] == "Left Cerebral White Matter"


def test_earlier_cache_version_regenerates_and_syn_requires_deformation(tmp_path: Path, monkeypatch):
    import src.cranovision.atlas.registration_v2 as reg_v2

    t1, tmask, ho_cort, ho_sub, seg = _make_synthetic_brain_and_atlas()
    tpl_dir = tmp_path / "templates"
    tpl_dir.mkdir()
    cache_dir = tmp_path / "cache"
    t1_path = tmp_path / "case_t1n.nii.gz"
    seg_path = tmp_path / "case_seg.nii.gz"
    ants.image_write(t1, str(t1_path))
    ants.image_write(seg, str(seg_path))
    tpl_paths = {
        "mni6_t1_las": tpl_dir / "mni6_t1.nii.gz",
        "mni6_mask_las": tpl_dir / "mni6_mask.nii.gz",
        "ho_cortical": tpl_dir / "ho_cort.nii.gz",
        "ho_subcortical": tpl_dir / "ho_sub.nii.gz",
    }
    ants.image_write(t1, str(tpl_paths["mni6_t1_las"]))
    ants.image_write(tmask, str(tpl_paths["mni6_mask_las"]))
    ants.image_write(ho_cort, str(tpl_paths["ho_cortical"]))
    ants.image_write(ho_sub, str(tpl_paths["ho_subcortical"]))
    monkeypatch.setattr(reg_v2, "resolve_template_and_atlas_paths_v2", lambda template_dir=None: tpl_paths)

    # Seed an earlier gate-version cache (no gate_version field) with matching SHA-256
    old_cache = cache_dir / "SYNTH-CACHE" / "syn_masked"
    old_cache.mkdir(parents=True)
    ants.image_write(t1, str(old_cache / "warped_t1.nii.gz"))
    ants.image_write(ho_cort, str(old_cache / "ho_cortical_in_patient_native.nii.gz"))
    ants.image_write(ho_sub, str(old_cache / "ho_subcortical_in_patient_native.nii.gz"))
    (old_cache / "metadata.json").write_text(
        json.dumps(
            {
                "pipeline_version": "registration_v2",
                "method": "syn_masked",
                "t1_sha256": reg_v2.sha256_file(t1_path),
                "lesion_mask_sha256": reg_v2.sha256_file(seg_path),
                "artifact_paths": {"warped_t1": str(old_cache / "warped_t1.nii.gz")},
                "qc": {"qc_passed": True, "status": "passed"},
            }
        ),
        encoding="utf-8",
    )

    # Simulate a nonlinear SyN run that fails to emit a deformation field (.nii.gz)
    affine_mat = tmp_path / "dummy_affine.mat"
    tx = ants.create_ants_transform(
        transform_type="Euler3DTransform",
        parameters=[0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        fixed_parameters=[0.0, 0.0, 0.0],
    )
    ants.write_transform(tx, str(affine_mat))
    reg_calls = []

    def fake_ants_registration(**kwargs):
        reg_calls.append(kwargs["type_of_transform"])
        return {
            "warpedmovout": t1,
            "fwdtransforms": [str(affine_mat)],  # Missing nonlinear warp .nii.gz!
            "invtransforms": [str(affine_mat)],
        }

    monkeypatch.setattr(ants, "registration", fake_ants_registration)

    res = reg_v2.register_patient_to_mni_v2(
        case_id="SYNTH-CACHE",
        t1_path=t1_path,
        lesion_mask_path=seg_path,
        method="syn_masked",
        cache_dir=cache_dir,
        template_dir=tpl_dir,
        use_cache=True,
        enforce_outer_test_lock=False,
    )
    # Earlier cache (without gate_version == 2) MUST be regenerated rather than reused
    assert res["from_cache"] is False
    assert reg_calls == ["SyN"]
    assert res["qc"]["gate_version"] == 2
    # Nonlinear SyN without a deformation field MUST fail QC explicitly
    assert res["qc"]["qc_passed"] is False
    assert res["qc"]["suppress_atlas_interpretation"] is True
    assert "required_deformation_field_missing_or_empty" in res["qc"]["failure_reasons"]
    json.dumps(res["qc"], allow_nan=False)

    # Second call with gate_version == 2 cache present reuses cache without re-running ANTs
    res2 = reg_v2.register_patient_to_mni_v2(
        case_id="SYNTH-CACHE",
        t1_path=t1_path,
        lesion_mask_path=seg_path,
        method="syn_masked",
        cache_dir=cache_dir,
        template_dir=tpl_dir,
        use_cache=True,
        enforce_outer_test_lock=False,
    )
    assert res2["from_cache"] is True
    assert len(reg_calls) == 1
