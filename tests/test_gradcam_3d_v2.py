"""Unit and real-heatmap integration tests for Patient-Space 3D Grad-CAM (v2)."""
from __future__ import annotations

import json
from pathlib import Path

import nibabel as nib
import numpy as np
import pytest

from src.cranovision.inference.gradcam_3d_v2 import (
    GRADCAM_3D_METHOD_V2,
    compute_nested_shell_specs_v2,
    extract_gradcam_3d_isosurfaces_v2,
    extract_gradcam_3d_volume_trace_v2,
    gradcam_palette_hex_v2,
    gradcam_palette_rgb_v2,
    rot90_slice_pixel_to_voxel_v2,
    verify_3d_slice_alignment_v2,
    voxel_to_rot90_slice_pixel_v2,
)

import os

REPO_ROOT = Path(__file__).resolve().parents[1]
M3E_HM_DIR = REPO_ROOT / "outputs" / "gradcam_m3e_feasibility" / "heatmaps"
NNU_HM_DIR = REPO_ROOT / "outputs" / "gradcam_nnunet_feasibility" / "heatmaps"
RAW_DATA_ROOT = Path(
    os.getenv("CRANIOVISION_DATA_DIR", str(REPO_ROOT / "data" / "raw" / "BraTS2024_small_dataset"))
)


def _make_gaussian_blob_nifti(
    path: Path,
    *,
    shape: tuple[int, int, int] = (48, 56, 44),
    center: tuple[float, float, float] = (20.0, 30.0, 22.0),
    sigma: float = 4.5,
    peak: float = 1.0,
    affine: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    if affine is None:
        # Exact BraTS LAS-style affine with non-trivial origin & negative X axis
        affine = np.array(
            [
                [-1.0, 0.0, 0.0, 90.0],
                [0.0, 1.0, 0.0, -126.0],
                [0.0, 0.0, 1.0, -72.0],
                [0.0, 0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )
    gx, gy, gz = np.meshgrid(
        np.arange(shape[0], dtype=np.float32),
        np.arange(shape[1], dtype=np.float32),
        np.arange(shape[2], dtype=np.float32),
        indexing="ij",
    )
    d2 = (gx - center[0]) ** 2 + (gy - center[1]) ** 2 + (gz - center[2]) ** 2
    vol = (peak * np.exp(-0.5 * d2 / (sigma ** 2))).astype(np.float32)
    vol[vol < 0.01] = 0.0
    img = nib.Nifti1Image(vol, affine)
    img.set_data_dtype(np.float32)
    nib.save(img, str(path))
    return vol, affine


def _make_brain_t1c_nifti(
    path: Path,
    *,
    shape: tuple[int, int, int] = (48, 56, 44),
    center: tuple[float, float, float] = (24.0, 28.0, 22.0),
    radius: float = 19.0,
    affine: np.ndarray,
) -> np.ndarray:
    gx, gy, gz = np.meshgrid(
        np.arange(shape[0], dtype=np.float32),
        np.arange(shape[1], dtype=np.float32),
        np.arange(shape[2], dtype=np.float32),
        indexing="ij",
    )
    d2 = (gx - center[0]) ** 2 + (gy - center[1]) ** 2 + (gz - center[2]) ** 2
    t1c = np.where(d2 <= radius ** 2, 120.0, 0.0).astype(np.float32)
    img = nib.Nifti1Image(t1c, affine)
    nib.save(img, str(path))
    return t1c


def test_exact_ras_alignment_and_rot90_slice_parity_synthetic(tmp_path: Path) -> None:
    """Verify exact 0.0 mm 3D-vs-2D alignment on an LAS affine + oblique rotated affine."""
    hm_path = tmp_path / "hm_las.nii.gz"
    t1c_path = tmp_path / "t1c_las.nii.gz"
    _, affine = _make_gaussian_blob_nifti(hm_path, center=(19.0, 31.0, 23.0), sigma=4.0)
    _make_brain_t1c_nifti(t1c_path, affine=affine)

    res = extract_gradcam_3d_isosurfaces_v2(
        hm_path,
        threshold=0.35,
        target_class=3,
        model_id="attention_unet",
        target_layer="model.1.merge",
    )
    assert res["status"] == "ok"
    assert res["peak_voxel"] == [19, 31, 23]
    expected_world = (affine @ np.array([19.0, 31.0, 23.0, 1.0]))[:3]
    np.testing.assert_allclose(res["peak_world_mm"], expected_world, atol=1e-4)
    assert len(res["surfaces"]) == 3
    assert [s["level"] for s in res["surfaces"]] == [0.35, 0.60, 0.80]

    align = verify_3d_slice_alignment_v2(
        hm_path,
        t1c_nifti_path=t1c_path,
        isosurface_result=res,
        target_class=3,
        model_id="attention_unet",
        target_layer="model.1.merge",
    )
    assert align["all_alignment_checks_passed"] is True
    assert align["max_2d_3d_peak_error_mm"] == 0.0
    assert align["outside_brain_vertices"] == 0
    assert align["vertices_outside_brain_aabb"] == 0
    assert align["peak_inside_hottest_shell_bbox"] is True
    assert align["hottest_centroid_to_peak_mm"] < 1.0

    # Also test an oblique rotated & anisotropic clinical affine
    theta = np.deg2rad(18.0)
    oblique = np.array(
        [
            [-0.9 * np.cos(theta), 0.9 * np.sin(theta), 0.0, 42.5],
            [-1.1 * np.sin(theta), -1.1 * np.cos(theta), 0.0, 61.0],
            [0.0, 0.0, 1.5, -35.0],
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    hm_ob = tmp_path / "hm_oblique.nii.gz"
    _make_gaussian_blob_nifti(hm_ob, center=(15.0, 25.0, 18.0), sigma=3.5, affine=oblique)
    res_ob = extract_gradcam_3d_isosurfaces_v2(
        hm_ob,
        threshold=0.35,
        target_class=4,
        model_id="nnunet",
        target_layer="decoder.stages.4",
    )
    align_ob = verify_3d_slice_alignment_v2(
        hm_ob,
        isosurface_result=res_ob,
        target_class=4,
        model_id="nnunet",
        target_layer="decoder.stages.4",
    )
    assert align_ob["max_2d_3d_peak_error_mm"] == 0.0
    assert align_ob["all_alignment_checks_passed"] is True


def test_rot90_roundtrip_all_axes() -> None:
    shape = (182, 218, 182)
    voxel = (47, 139, 92)
    for axis in (0, 1, 2):
        s_idx, r, c = voxel_to_rot90_slice_pixel_v2(axis, voxel, shape)
        recovered = rot90_slice_pixel_to_voxel_v2(axis, s_idx, r, c, shape)
        assert recovered == voxel


def test_threshold_variation_and_empty_above_threshold(tmp_path: Path) -> None:
    hm_path = tmp_path / "hm_thresh.nii.gz"
    _make_gaussian_blob_nifti(hm_path, peak=0.72, sigma=4.5)

    low = extract_gradcam_3d_isosurfaces_v2(
        hm_path, threshold=0.20, target_class=2, model_id="attention_unet", target_layer="model.1.merge",
    )
    mid = extract_gradcam_3d_isosurfaces_v2(
        hm_path, threshold=0.45, target_class=2, model_id="attention_unet", target_layer="model.1.merge",
    )
    empty = extract_gradcam_3d_isosurfaces_v2(
        hm_path, threshold=0.80, target_class=2, model_id="attention_unet", target_layer="model.1.merge",
    )

    assert low["status"] == "ok"
    assert mid["status"] == "ok"
    assert low["voxels_above_threshold"] > mid["voxels_above_threshold"] > 0
    # At peak=0.72, level_3 (0.75) has 0 voxels so only shells < 0.72 survive
    assert all(s["level"] < 0.72 for s in low["surfaces"])
    assert empty["status"] == "empty_above_threshold"
    assert empty["surfaces"] == []
    assert empty["voxels_above_threshold"] == 0
    assert "0.80" in empty["status_reason"]

    # High threshold shell deduplication
    specs_hi = compute_nested_shell_specs_v2(0.85)
    assert [s["level"] for s in specs_hi] == [0.85, 0.95]
    specs_vhi = compute_nested_shell_specs_v2(0.95)
    assert [s["level"] for s in specs_vhi] == [0.95]


def test_target_absent_and_uninformative_suppression(tmp_path: Path) -> None:
    zero_path = tmp_path / "zero.nii.gz"
    affine = np.eye(4, dtype=np.float64)
    nib.save(nib.Nifti1Image(np.zeros((24, 24, 24), dtype=np.float32), affine), str(zero_path))

    # Explicit target_absent
    res_abs = extract_gradcam_3d_isosurfaces_v2(
        zero_path,
        target_class=3,
        model_id="attention_unet",
        target_layer="model.1.merge",
        status="target_absent",
        status_reason="Predicted 0 voxels for ET.",
    )
    assert res_abs["status"] == "target_absent"
    assert res_abs["surfaces"] == []
    assert res_abs["peak_voxel"] is None
    assert res_abs["peak_world_mm"] is None
    assert "Predicted 0 voxels" in res_abs["status_reason"]

    # Explicit uninformative even if volume has non-zero entries -> strictly suppressed!
    blob_path = tmp_path / "blob.nii.gz"
    _make_gaussian_blob_nifti(blob_path)
    res_uninf = extract_gradcam_3d_isosurfaces_v2(
        blob_path,
        target_class=1,
        model_id="nnunet",
        target_layer="decoder.stages.4",
        status="uninformative",
    )
    assert res_uninf["status"] == "uninformative"
    assert res_uninf["surfaces"] == []

    # All-zero volume passed with status="ok" -> automatically caught as uninformative
    res_zero_ok = extract_gradcam_3d_isosurfaces_v2(
        zero_path,
        target_class=1,
        model_id="nnunet",
        target_layer="decoder.stages.4",
        status="ok",
    )
    assert res_zero_ok["status"] == "uninformative"
    assert res_zero_ok["surfaces"] == []


def test_swin_unetr_blocked_and_nonfinite_out_of_range_rejected(tmp_path: Path) -> None:
    good_path = tmp_path / "good.nii.gz"
    _make_gaussian_blob_nifti(good_path)

    with pytest.raises(ValueError, match="NO-GO"):
        extract_gradcam_3d_isosurfaces_v2(
            good_path, target_class=3, model_id="swin_unetr", target_layer="decoder",
        )

    with pytest.raises(ValueError, match="target_class"):
        extract_gradcam_3d_isosurfaces_v2(
            good_path, target_class=0, model_id="attention_unet", target_layer="model.1.merge",
        )

    with pytest.raises(ValueError, match="threshold"):
        extract_gradcam_3d_isosurfaces_v2(
            good_path, threshold=1.2, target_class=3, model_id="attention_unet", target_layer="model.1.merge",
        )

    # NaN rejection
    nan_vol = np.zeros((16, 16, 16), dtype=np.float32)
    nan_vol[4, 4, 4] = np.nan
    nan_path = tmp_path / "nan.nii.gz"
    nib.save(nib.Nifti1Image(nan_vol, np.eye(4)), str(nan_path))
    with pytest.raises(ValueError, match="non-finite"):
        extract_gradcam_3d_isosurfaces_v2(
            nan_path, target_class=3, model_id="attention_unet", target_layer="model.1.merge",
        )

    # Inf rejection
    inf_vol = np.zeros((16, 16, 16), dtype=np.float32)
    inf_vol[4, 4, 4] = np.inf
    inf_path = tmp_path / "inf.nii.gz"
    nib.save(nib.Nifti1Image(inf_vol, np.eye(4)), str(inf_path))
    with pytest.raises(ValueError, match="non-finite"):
        extract_gradcam_3d_isosurfaces_v2(
            inf_path, target_class=3, model_id="attention_unet", target_layer="model.1.merge",
        )

    # Out-of-[0, 1] rejection
    oob_vol = np.zeros((16, 16, 16), dtype=np.float32)
    oob_vol[4, 4, 4] = 2.5
    oob_path = tmp_path / "oob.nii.gz"
    nib.save(nib.Nifti1Image(oob_vol, np.eye(4)), str(oob_path))
    with pytest.raises(ValueError, match=r"\[0, 1\]"):
        extract_gradcam_3d_isosurfaces_v2(
            oob_path, target_class=3, model_id="attention_unet", target_layer="model.1.merge",
        )


def test_outside_brain_detection_catches_misalignment(tmp_path: Path) -> None:
    """Confirm verify_3d_slice_alignment_v2 flags vertices placed outside the native brain mask."""
    hm_path = tmp_path / "hm_outside.nii.gz"
    t1c_path = tmp_path / "t1c_small.nii.gz"
    # Place heatmap blob near corner (6, 6, 6) while brain sphere is centered at (30, 30, 22) radius 10
    _, affine = _make_gaussian_blob_nifti(hm_path, center=(6.0, 6.0, 6.0), sigma=2.5)
    _make_brain_t1c_nifti(t1c_path, center=(30.0, 30.0, 22.0), radius=10.0, affine=affine)

    align = verify_3d_slice_alignment_v2(
        hm_path,
        t1c_nifti_path=t1c_path,
        target_class=3,
        model_id="attention_unet",
        target_layer="model.1.merge",
    )
    assert align["outside_brain_vertices"] > 0
    assert align["all_alignment_checks_passed"] is False


def test_provenance_and_palette_match_2d_renderer(tmp_path: Path) -> None:
    hm_path = tmp_path / "hm_prov.nii.gz"
    _make_gaussian_blob_nifti(hm_path)
    res = extract_gradcam_3d_isosurfaces_v2(
        hm_path,
        threshold=0.35,
        target_class=3,
        model_id="attention_unet",
        target_layer="model.1.merge",
    )

    assert res["model"] == "attention_unet"
    assert res["target_class"] == 3
    assert res["target_class_code"] == "ET"
    assert res["target_layer"] == "model.1.merge"
    assert res["method"] == GRADCAM_3D_METHOD_V2
    assert res["coordinate_space"] == "patient_native_ras_mm"
    assert res["axis_labels"] == {"x_pos": "R", "x_neg": "L"}
    assert "relative positive" in res["normalization_note"].lower()
    assert "never colored segmentation meshes" in res["experimental_notice"].lower()
    assert res["payload_bytes_estimate"] > 0
    assert res["extraction_seconds"] >= 0.0

    # Verify exact palette parity with prototype.py:_gradcam_colormap_rgb
    assert gradcam_palette_rgb_v2(0.0) == (120, 10, 40)
    assert gradcam_palette_rgb_v2(0.35) == (220, 50, 32)
    assert gradcam_palette_rgb_v2(0.70) == (250, 155, 20)
    assert gradcam_palette_rgb_v2(1.0) == (255, 250, 165)
    assert res["surfaces"][0]["color"] == gradcam_palette_hex_v2(0.35)

    # Verify payload is JSON-serializable and matches byte estimate
    serialized = json.dumps(res, separators=(",", ":")).encode("utf-8")
    assert abs(len(serialized) - res["payload_bytes_estimate"]) < 32


@pytest.mark.skipif(
    not (M3E_HM_DIR.is_dir() and NNU_HM_DIR.is_dir()),
    reason="Saved Fold 0 inner-val feasibility heatmaps not present.",
)
def test_real_saved_fold0_heatmaps_alignment_and_budget() -> None:
    """Verify real Attention U-Net M3E and nnU-Net v2 Fold 0 heatmaps pass F3-1..F3-4."""
    cases = [
        ("attention_unet", M3E_HM_DIR / "BraTS-GLI-02194-103_cls3_ET_gradcam_native.nii.gz", "BraTS-GLI-02194-103", 3, "model.1.merge", "ok"),
        ("nnunet", NNU_HM_DIR / "BraTS-GLI-02194-103_cls2_SNFH_gradcam_native.nii.gz", "BraTS-GLI-02194-103", 2, "decoder.stages.4", "ok"),
        ("attention_unet", M3E_HM_DIR / "BraTS-GLI-02092-103_cls3_ET_gradcam_native.nii.gz", "BraTS-GLI-02092-103", 3, "model.1.merge", "target_absent"),
        ("nnunet", NNU_HM_DIR / "BraTS-GLI-02092-103_cls1_NETC_gradcam_native.nii.gz", "BraTS-GLI-02092-103", 1, "decoder.stages.4", "target_absent"),
    ]
    for model_id, hm_path, case_id, cls_id, layer, status in cases:
        res = extract_gradcam_3d_isosurfaces_v2(
            hm_path,
            threshold=0.35,
            target_class=cls_id,
            model_id=model_id,
            target_layer=layer,
            status=status,
        )
        assert res["extraction_seconds"] <= 5.0
        assert res["payload_bytes_estimate"] <= int(3.5 * 1024 * 1024)

        t1c = next(
            (
                p
                for ext in (".nii.gz", ".nii")
                if (p := RAW_DATA_ROOT / case_id / f"{case_id}-t1c{ext}").is_file()
            ),
            None,
        )
        align = verify_3d_slice_alignment_v2(
            hm_path,
            t1c_nifti_path=t1c,
            isosurface_result=res,
            target_class=cls_id,
            model_id=model_id,
            target_layer=layer,
            status=status,
        )
        if status == "ok":
            assert len(res["surfaces"]) >= 1
            assert align["max_2d_3d_peak_error_mm"] == 0.0
            assert align["outside_brain_vertices"] == 0
            assert align["all_alignment_checks_passed"] is True
        else:
            assert res["surfaces"] == []
            assert align["suppression_verified"] is True

    # Sanity-check Option B helper on real diffuse map shows payload > Option A
    snfh_hm = NNU_HM_DIR / "BraTS-GLI-02194-103_cls2_SNFH_gradcam_native.nii.gz"
    opt_b2 = extract_gradcam_3d_volume_trace_v2(snfh_hm, threshold=0.35, downsample_factor=2)
    assert opt_b2["status"] == "ok"
    assert opt_b2["payload_bytes_estimate"] > int(3.5 * 1024 * 1024)
