"""
Focused tests for Milestone 2B.1 — deterministic v2 preprocessing and
native-space restoration (synthetic boundary lesions, spatial round trips,
resampling, input rejection, manifest integration, and one real-case audit).
"""
from __future__ import annotations

import ast
import inspect
import json
from pathlib import Path
from typing import Dict, List, Tuple

import nibabel as nib
import numpy as np
import pytest

import src.cranovision.data.preprocessing_v2 as pp_mod
from src.cranovision.config import RAW_DATA_DIR
from src.cranovision.data.patient_splits import DEFAULT_MANIFEST_PATH
from src.cranovision.data.preprocessing_v2 import (
    IMAGE_DTYPE_V2,
    LABEL_DTYPE_V2,
    MODALITY_ORDER_V2,
    PreprocessConfigV2,
    PreprocessingError,
    build_manifest_case_dicts_v2,
    denormalize_native_image,
    load_verified_manifest_v2,
    preprocess_case,
    preprocessing_spec_v2,
    restore_label_to_native_nifti,
    restore_to_native,
)

BRAIN_BOX = ((6, 58), (9, 71), (4, 50))  # [start, end) per axis inside a (66, 80, 56) volume


def _make_case(
    shape: Tuple[int, int, int] = (66, 80, 56),
    box: Tuple[Tuple[int, int], ...] = BRAIN_BOX,
    seed: int = 0,
) -> Tuple[List[np.ndarray], np.ndarray]:
    rng = np.random.default_rng(seed)
    fg = np.zeros(shape, dtype=bool)
    fg[box[0][0]:box[0][1], box[1][0]:box[1][1], box[2][0]:box[2][1]] = True
    imgs = []
    for c in range(4):
        a = np.zeros(shape, dtype=np.float32)
        a[fg] = np.abs(rng.normal(300 + 120 * c, 40 + 10 * c, int(fg.sum()))).astype(np.float32) + 1.0
        imgs.append(a)
    label = np.zeros(shape, dtype=np.uint8)
    (x0, x1), (y0, y1), (z0, z1) = box
    label[x0:x0 + 3, 30:36, 20:26] = 3          # ET touching the x-start face of the foreground
    label[x1 - 3:x1, 40:46, 22:28] = 4          # RC touching the x-end face
    label[20:26, y1 - 2:y1, 25:30] = 1          # NETC touching the y-end face
    label[30:40, 20:30, z0:z0 + 2] = 2          # SNFH touching the z-start face
    label[35:37, 50:52, z1 - 1:z1] = 3          # tiny ET touching the z-end face
    return imgs, label


def _affine(kind: str, zooms=(1.0, 1.0, 1.0)) -> np.ndarray:
    zx, zy, zz = zooms
    if kind == "RAS":
        m = np.diag([zx, zy, zz])
    elif kind == "LAS":
        m = np.diag([-zx, zy, zz])
    elif kind == "LPS":
        m = np.diag([-zx, -zy, zz])
    elif kind == "PERMUTED":   # voxel axes (i, j, k) -> world (y, z, -x)
        m = np.array([[0.0, 0.0, -zz], [zx, 0.0, 0.0], [0.0, zy, 0.0]])
    else:
        raise ValueError(kind)
    a = np.eye(4)
    a[:3, :3] = m
    a[:3, 3] = [90.0, -126.0, -72.0]
    return a


def _counts(lbl: np.ndarray) -> Dict[int, int]:
    return {k: int(np.count_nonzero(lbl == k)) for k in range(5)}


# ══════════════════════════════════════════════════════════════════════════════

def test_fixed_specification_constants():
    assert MODALITY_ORDER_V2 == ("t1n", "t1c", "t2w", "t2f")
    assert IMAGE_DTYPE_V2 == np.float32 and LABEL_DTYPE_V2 == np.uint8
    spec = preprocessing_spec_v2()
    assert spec["channel_order"] == ["t1n", "t1c", "t2w", "t2f"]
    assert spec["orientation"].startswith("RAS")
    assert spec["spacing_mm"] == [1.0, 1.0, 1.0]
    assert spec["image_dtype"] == "float32" and spec["label_dtype"] == "uint8"
    assert "segmentation mask is never used" in spec["foreground_crop"]
    # Isolation: verify AST has no imports/code references to legacy label remapping or centre crop
    tree = ast.parse(inspect.getsource(pp_mod))
    code_names = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Name):
            code_names.add(node.id)
        elif isinstance(node, ast.Attribute):
            code_names.add(node.attr)
        elif isinstance(node, ast.ImportFrom):
            for alias in node.names:
                code_names.add(alias.name)
    for forbidden in ("MapLabelValued", "CenterSpatialCropd", "CenterSpatialCrop", "LABEL_MAP", "transforms"):
        assert forbidden not in code_names, f"Unexpected legacy reference '{forbidden}' in preprocessing_v2.py"


def test_boundary_lesions_preserved_and_crop_ignores_labels():
    imgs, label = _make_case()
    aff = _affine("LAS")
    res = preprocess_case(imgs, aff, label, label_affine=aff, case_id="synthetic-boundary")
    ip = res.record["image_pipeline"]
    lp = res.record["label_pipeline"]

    # Crop equals the image foreground box re-expressed in RAS (x flipped for LAS)
    n_x = imgs[0].shape[0]
    assert ip["foreground_crop"]["bbox_start"] == [n_x - BRAIN_BOX[0][1], BRAIN_BOX[1][0], BRAIN_BOX[2][0]]
    assert ip["foreground_crop"]["crop_shape"] == [b - a for a, b in BRAIN_BOX]
    assert lp["min_label_distance_to_crop_boundary_vox"] == 0   # lesions touch the crop boundary

    # Every annotated voxel of every class survives cropping and padding
    assert lp["total_foreground_voxels_lost"] == 0
    for k in range(1, 5):
        assert int(np.count_nonzero(res.label[0] == k)) == int(np.count_nonzero(label == k))

    # Dtypes, layout, and padded shape constraints
    assert res.image.dtype == np.float32 and res.label.dtype == np.uint8
    assert res.image.shape[0] == 4 and res.label.shape[0] == 1
    assert all(s >= 128 and s % 32 == 0 for s in res.image.shape[1:])

    # Image-only run is bit-identical; a different (empty) label does not change the image path
    res_img = preprocess_case(imgs, aff, None, case_id="synthetic-boundary")
    res_empty = preprocess_case(imgs, aff, np.zeros_like(label), case_id="synthetic-boundary")
    for other in (res_img, res_empty):
        assert np.array_equal(res.image, other.image)
        assert np.array_equal(res.foreground_mask, other.foreground_mask)
        assert res.record["image_pipeline"] == other.record["image_pipeline"]
    assert res_img.label is None and res_img.record["label_pipeline"] is None


def test_foreground_touching_volume_edges_is_fully_preserved():
    shape = (60, 70, 50)
    box = ((0, 60), (0, 41), (12, 50))     # foreground touches x-start/x-end, y-start, z-end edges
    imgs, _ = _make_case(shape=shape, box=box, seed=3)
    label = np.zeros(shape, dtype=np.uint8)
    label[0:2, 0:3, 30:34] = 3
    label[58:60, 10:14, 46:50] = 4
    label[10:20, 38:41, 12:15] = 1
    res = preprocess_case(imgs, _affine("RAS"), label, case_id="edge")
    assert res.record["label_pipeline"]["total_foreground_voxels_lost"] == 0
    assert res.record["label_pipeline"]["min_label_distance_to_volume_edge_vox"] == 0
    restored = restore_to_native(res.label, res.record, is_label=True)[0]
    assert np.array_equal(restored, label)


def test_labels_outside_image_foreground_are_reported_not_used_for_cropping():
    imgs, label = _make_case()
    label_bad = label.copy()
    label_bad[0:2, 0:2, 0:2] = 4           # annotated voxels where all MRI channels are zero
    aff = _affine("RAS")
    res = preprocess_case(imgs, aff, label_bad, case_id="outside-fg")
    ref = preprocess_case(imgs, aff, None, case_id="outside-fg")
    assert res.record["image_pipeline"] == ref.record["image_pipeline"]     # crop unchanged by labels
    lp = res.record["label_pipeline"]
    assert lp["label_voxels_outside_image_foreground"] == 8
    assert lp["voxels_lost_by_crop"]["RC"] == 8 and lp["total_foreground_voxels_lost"] == 8


@pytest.mark.parametrize("kind", ["RAS", "LAS", "LPS", "PERMUTED"])
def test_spatial_roundtrip_restores_native_shape_affine_orientation(kind: str, tmp_path: Path):
    imgs, label = _make_case(seed=7)
    aff = _affine(kind)
    res = preprocess_case(imgs, aff, label, label_affine=aff, case_id=f"rt-{kind}")
    rec = json.loads(json.dumps(res.record))           # metadata must survive JSON serialisation
    assert rec["image_pipeline"]["orientation"]["target_axcodes"] == "RAS"
    assert "".join(nib.aff2axcodes(np.asarray(rec["image_pipeline"]["output"]["preprocessed_affine"]))) == "RAS"

    # World-coordinate consistency: native voxel -> preprocessed voxel through the affines
    pp_aff = np.asarray(rec["image_pipeline"]["output"]["preprocessed_affine"])
    for ijk in np.argwhere(label > 0)[::97]:
        world = aff @ np.r_[ijk, 1.0]
        p = np.rint(np.linalg.solve(pp_aff, world)[:3]).astype(int)
        assert res.label[0][tuple(p)] == label[tuple(ijk)]

    # Exact label restoration through NIfTI serialisation (in memory and on disk)
    nii = restore_label_to_native_nifti(res.label, rec)
    path = tmp_path / f"restored_{kind}.nii.gz"
    nib.save(nii, str(path))
    for img in (nib.Nifti1Image.from_bytes(nii.to_bytes()), nib.load(str(path))):
        data = np.asarray(img.dataobj)
        assert data.shape == label.shape and data.dtype == np.uint8
        assert np.array_equal(data, label)
        assert np.allclose(img.affine, aff, atol=1e-6)
        assert nib.aff2axcodes(img.affine) == nib.aff2axcodes(aff)

    # Foreground mask and image restoration (+ de-normalisation)
    native_fg = np.any(np.stack(imgs) != 0, axis=0)
    restored_fg = restore_to_native(res.foreground_mask, rec, is_label=True).astype(bool)
    assert np.array_equal(restored_fg, native_fg)
    restored_img = restore_to_native(res.image, rec, is_label=False)
    assert restored_img.shape == (4,) + label.shape and restored_img.dtype == np.float32
    denorm = denormalize_native_image(restored_img, restored_fg, rec)
    for c, st in enumerate(rec["image_pipeline"]["normalization"]["per_channel"]):
        assert np.max(np.abs(denorm[c] - imgs[c])) / st["std"] < 1e-4

    # A "prediction" in preprocessed space restores to the matching native voxels
    pred = np.zeros_like(res.label)
    pred[res.label == 3] = 3
    restored_pred = restore_to_native(pred, rec, is_label=True)[0]
    assert np.array_equal(restored_pred == 3, label == 3)


def test_resampling_path_uses_nearest_neighbour_for_labels():
    imgs, label = _make_case(seed=11)
    aff = _affine("LAS", zooms=(2.0, 2.0, 2.0))
    res = preprocess_case(imgs, aff, label, case_id="resample")
    sp = res.record["image_pipeline"]["spacing"]
    assert sp["resampled"] is True
    assert sp["label_interpolation"].startswith("nearest") and sp["image_interpolation"].startswith("linear")
    assert sp["resampled_shape"] == [2 * s for s in imgs[0].shape]
    assert set(np.unique(res.label).tolist()) <= {0, 1, 2, 3, 4}
    for k in range(1, 5):   # each 2 mm voxel becomes exactly 8 x 1 mm voxels
        assert int(np.count_nonzero(res.label == k)) == 8 * int(np.count_nonzero(label == k))
    restored = restore_to_native(res.label, res.record, is_label=True)[0]
    assert restored.shape == label.shape and np.array_equal(restored, label)
    assert np.allclose(restore_label_to_native_nifti(res.label, res.record).affine, aff)


def test_anisotropic_resampling_preserves_valid_labels_and_native_geometry():
    imgs, label = _make_case(seed=19)
    aff = _affine("LPS", zooms=(1.5, 1.5, 2.0))
    res = preprocess_case(imgs, aff, label, case_id="aniso-resample")
    sp = res.record["image_pipeline"]["spacing"]
    assert sp["resampled"] is True
    assert sp["label_interpolation"].startswith("nearest")
    assert res.label.dtype == np.uint8
    assert set(np.unique(res.label).tolist()) <= {0, 1, 2, 3, 4}

    nii = restore_label_to_native_nifti(res.label, res.record)
    restored = np.asarray(nii.dataobj)
    assert restored.shape == label.shape
    assert restored.dtype == np.uint8
    assert set(np.unique(restored).tolist()) <= {0, 1, 2, 3, 4}
    assert np.allclose(nii.affine, aff, atol=1e-6)
    assert nib.aff2axcodes(nii.affine) == nib.aff2axcodes(aff)


def test_no_resampling_when_spacing_already_matches():
    imgs, label = _make_case()
    aff = _affine("LAS", zooms=(1.0004, 0.9996, 1.0))   # within the 1e-3 mm tolerance
    res = preprocess_case(imgs, aff, label)
    assert res.record["image_pipeline"]["spacing"]["resampled"] is False
    assert res.record["image_pipeline"]["spacing"]["image_interpolation"] == "none"


def test_invalid_inputs_are_rejected():
    imgs, label = _make_case()
    aff = _affine("RAS")
    with pytest.raises(PreprocessingError, match="Expected 4 channels"):
        preprocess_case(imgs[:3], aff)
    with pytest.raises(PreprocessingError, match="identical shape"):
        preprocess_case(imgs[:3] + [imgs[3][:-1]], aff)
    bad = [a.copy() for a in imgs]
    bad[1][10, 10, 10] = np.nan
    with pytest.raises(PreprocessingError, match="Non-finite"):
        preprocess_case(bad, aff)
    with pytest.raises(ValueError, match="Unexpected raw label"):
        lbl5 = label.copy()
        lbl5[20, 20, 20] = 5
        preprocess_case(imgs, aff, lbl5)
    with pytest.raises(ValueError, match="non-integer"):
        preprocess_case(imgs, aff, label.astype(np.float32) + 0.5)
    with pytest.raises(PreprocessingError, match="Label shape"):
        preprocess_case(imgs, aff, label[:-1])
    shifted = aff.copy()
    shifted[0, 3] += 1.0
    with pytest.raises(PreprocessingError, match="Label affine"):
        preprocess_case(imgs, aff, label, label_affine=shifted)
    with pytest.raises(PreprocessingError, match="foreground is empty"):
        preprocess_case([np.zeros_like(a) for a in imgs], aff)
    res = preprocess_case(imgs, aff, label)
    with pytest.raises(PreprocessingError, match="incompatible"):
        restore_to_native(res.label[0][:-1], res.record, is_label=True)
    with pytest.raises(ValueError, match="Unexpected raw label"):
        restore_to_native(np.full_like(res.label, 7), res.record, is_label=True)


def test_config_is_respected_for_padding():
    imgs, label = _make_case()
    cfg = PreprocessConfigV2(pad_divisor=16, min_spatial_size=(64, 64, 64))
    res = preprocess_case(imgs, _affine("RAS"), label, config=cfg)
    assert all(s >= 64 and s % 16 == 0 for s in res.image.shape[1:])
    assert np.array_equal(restore_to_native(res.label, res.record, is_label=True)[0], label)


_HAVE_REAL = DEFAULT_MANIFEST_PATH.exists() and (RAW_DATA_DIR / "BraTS-GLI-02143-104").exists()


@pytest.mark.skipif(not _HAVE_REAL, reason="Approved manifest or raw cohort not present")
def test_manifest_case_dicts_use_fixed_channel_order():
    manifest = load_verified_manifest_v2(DEFAULT_MANIFEST_PATH)
    dicts = build_manifest_case_dicts_v2(manifest, fold=0, partition="test")
    f0 = next(f for f in manifest["folds"] if f["fold"] == 0)
    assert [d["case_id"] for d in dicts] == f0["test_cases"]
    for d in dicts:
        assert [Path(p).name.split("-")[-1].split(".")[0] for p in d["image"]] == list(MODALITY_ORDER_V2)
        assert d["label"].endswith(("-seg.nii", "-seg.nii.gz"))


@pytest.mark.skipif(not _HAVE_REAL, reason="Approved manifest or raw cohort not present")
def test_real_case_passes_full_preprocessing_audit():
    from src.cranovision.analysis.preprocessing_v2_audit import CHECK_COLUMNS, audit_case_preprocessing_v2

    out = audit_case_preprocessing_v2("BraTS-GLI-02143-104", RAW_DATA_DIR)
    row = out["row"]
    assert row["error"] == ""
    failed = [c for c in CHECK_COLUMNS if not row[c]]
    assert failed == [], failed
    assert row["all_checks_passed"] is True
    assert row["native_axcodes"] == "LAS" and row["resampled"] is False
    assert out["record"]["image_pipeline"]["orientation"]["target_axcodes"] == "RAS"
