"""
Focused tests for Milestone 2B.2 — isolated v2 training/eval data loaders,
deterministic preprocessing cache, patient-balanced sampling, foreground-aware
patch sampling (absent classes & tiny lesions), conservative synchronized
augmentation, seeding/reproducibility (num_workers=0 & num_workers=2), and
strict sample-integrity rejection.
"""
from __future__ import annotations

import ast
import inspect
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import nibabel as nib
import numpy as np
import pytest
import torch

import src.cranovision.data.loaders_v2 as loaders_mod
from src.cranovision.config import RAW_DATA_DIR
from src.cranovision.data.loaders_v2 import (
    AugmentationConfigV2,
    DeterministicPreprocessCacheV2,
    EvalDatasetV2,
    PatchSamplingConfigV2,
    PatientBalancedSamplerConfigV2,
    PatientBalancedScanSamplerV2,
    SampleValidationError,
    TrainDatasetV2,
    augment_patch_v2,
    build_eval_loader_v2,
    build_train_loader_v2,
    loader_spec_v2,
    sample_patch_v2,
    validate_preprocessed_sample_v2,
)
from src.cranovision.data.patient_splits import DEFAULT_MANIFEST_PATH
from src.cranovision.data.preprocessing_v2 import (
    MODALITY_ORDER_V2,
    PreprocessConfigV2,
    PreprocessingError,
    build_manifest_case_dicts_v2,
    load_verified_manifest_v2,
    preprocess_case,
)


def _write_synthetic_nifti_case(
    root: Path,
    case_id: str,
    patient_id: str,
    *,
    shape: Tuple[int, int, int] = (72, 80, 68),
    present_classes: Tuple[int, ...] = (1, 2, 3, 4),
    tiny_et_voxels: Optional[int] = None,
    seed: int = 0,
    corrupt_image_nan: bool = False,
    corrupt_label_val: Optional[int] = None,
    shift_label_affine: bool = False,
    label_outside_fg: bool = False,
) -> Dict[str, Any]:
    rng = np.random.default_rng(seed)
    cdir = root / case_id
    cdir.mkdir(parents=True, exist_ok=True)
    aff = np.diag([-1.0, 1.0, 1.0, 1.0])
    aff[:3, 3] = [36.0, -40.0, -34.0]

    fg = np.zeros(shape, dtype=bool)
    fg[6:66, 8:72, 6:62] = True
    img_paths = []
    for c, mod in enumerate(MODALITY_ORDER_V2):
        vol = np.zeros(shape, dtype=np.float32)
        vol[fg] = np.abs(rng.normal(250 + 80 * c, 35, int(fg.sum()))).astype(np.float32) + 5.0
        if corrupt_image_nan and c == 1:
            vol[20, 20, 20] = np.nan
        p = cdir / f"{case_id}-{mod}.nii.gz"
        nib.save(nib.Nifti1Image(vol, aff), str(p))
        img_paths.append(str(p))

    lbl = np.zeros(shape, dtype=np.uint8)
    if 1 in present_classes:
        lbl[16:24, 20:28, 18:26] = 1
    if 2 in present_classes:
        lbl[26:44, 24:44, 20:38] = 2
    if 3 in present_classes:
        if tiny_et_voxels is not None:
            # Place exact tiny ET voxels inside foreground
            for i in range(tiny_et_voxels):
                lbl[46 + (i % 2), 46 + ((i // 2) % 2), 40 + (i // 4)] = 3
        else:
            lbl[45:52, 42:50, 36:44] = 3
    if 4 in present_classes:
        lbl[18:26, 48:56, 30:38] = 4
    if corrupt_label_val is not None:
        lbl[30, 30, 30] = corrupt_label_val
    if label_outside_fg:
        lbl[0:2, 0:2, 0:2] = 4

    lbl_aff = aff.copy()
    if shift_label_affine:
        lbl_aff[0, 3] += 2.0
    seg_p = cdir / f"{case_id}-seg.nii.gz"
    nib.save(nib.Nifti1Image(lbl, lbl_aff), str(seg_p))
    return {
        "case_id": case_id,
        "patient_id": patient_id,
        "fold": 0,
        "partition": "train",
        "image": img_paths,
        "label": str(seg_p),
    }


def _make_synthetic_pp_arrays(
    shape: Tuple[int, int, int] = (96, 96, 96),
    present_classes: Tuple[int, ...] = (1, 2, 3, 4),
    tiny_et: Optional[int] = None,
    seed: int = 1,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    fg = np.zeros(shape, dtype=np.bool_)
    fg[8:-8, 8:-8, 8:-8] = True
    img = np.zeros((4,) + shape, dtype=np.float32)
    for c in range(4):
        vals = rng.normal(0.0, 1.0, int(fg.sum())).astype(np.float32)
        img[c][fg] = vals
    lbl = np.zeros((1,) + shape, dtype=np.uint8)
    if 1 in present_classes:
        lbl[0, 16:24, 16:24, 16:24] = 1
    if 2 in present_classes:
        lbl[0, 30:54, 30:54, 30:54] = 2
    if 3 in present_classes:
        s3 = shape[0] // 2 + 10
        if tiny_et is not None:
            for i in range(tiny_et):
                lbl[0, s3 + (i % 2), s3 + ((i // 2) % 2), s3 + (i // 4)] = 3
        else:
            lbl[0, s3 - 4:s3 + 4, s3 - 4:s3 + 4, s3 - 4:s3 + 4] = 3
    if 4 in present_classes:
        s4 = shape[1] - 20
        lbl[0, 14:24, s4 - 4:s4 + 6, 14:24] = 4
    return img, lbl, fg


# ══════════════════════════════════════════════════════════════════════════════
# 1. ISOLATION & SPEC
# ══════════════════════════════════════════════════════════════════════════════

def test_loaders_v2_isolation_from_legacy_modules():
    tree = ast.parse(inspect.getsource(loaders_mod))
    imported_modules = set()
    refs = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Name):
            refs.add(node.id)
        elif isinstance(node, ast.Attribute):
            refs.add(node.attr)
        elif isinstance(node, ast.ImportFrom):
            if node.module:
                imported_modules.add(node.module)
            for a in node.names:
                refs.add(a.name)
        elif isinstance(node, ast.Import):
            for a in node.names:
                imported_modules.add(a.name)
    for forbidden_mod in ("transforms", "dataset", "src.cranovision.data.transforms", "src.cranovision.data.dataset"):
        assert forbidden_mod not in imported_modules, f"Unexpected legacy import '{forbidden_mod}'"
    for forbidden_sym in ("MapLabelValued", "CenterSpatialCropd", "CenterSpatialCrop", "LABEL_MAP"):
        assert forbidden_sym not in refs, f"Unexpected legacy reference '{forbidden_sym}' in loaders_v2.py"

    spec = loader_spec_v2()
    assert spec["train_only_stochastic_ops"] is True
    assert spec["eval_preserves_complete_foreground_volume"] is True
    assert spec["eval_batch_size_enforced"] == 1


# ══════════════════════════════════════════════════════════════════════════════
# 2. CONFIGURABLE PATCH SAMPLING, ABSENT CLASSES & TINY LESIONS
# ══════════════════════════════════════════════════════════════════════════════

@pytest.mark.parametrize("patch_size", [(32, 32, 32), (64, 64, 64), (80, 64, 64)])
def test_configurable_patch_size_and_all_four_classes(patch_size: Tuple[int, int, int]):
    img, lbl, fg = _make_synthetic_pp_arrays(shape=(96, 96, 96))
    cfg = PatchSamplingConfigV2(patch_size=patch_size, foreground_prob=1.0)
    rng = np.random.default_rng(42)

    seen_targets = Counter()
    for _ in range(80):
        ip, lp, fp, meta = sample_patch_v2(img, lbl, fg, rng, config=cfg)
        assert ip.shape == (4,) + patch_size
        assert lp.shape == (1,) + patch_size
        assert fp.shape == patch_size
        assert meta["mode"] == "foreground"
        assert meta["anchor_in_patch"] is True
        assert meta["patch_voxel_counts"][meta["target_class_code"]] > 0
        seen_targets[meta["target_class"]] += 1

    # All 4 foreground classes sampled
    assert set(seen_targets.keys()) == {1, 2, 3, 4}


def test_absent_classes_redistribute_and_empty_scan_falls_back_cleanly():
    # Scan with ONLY SNFH (2) and RC (4); NETC (1) and ET (3) absent
    img, lbl, fg = _make_synthetic_pp_arrays(shape=(96, 96, 96), present_classes=(2, 4))
    cfg = PatchSamplingConfigV2(patch_size=(64, 64, 64), foreground_prob=1.0)
    rng = np.random.default_rng(7)
    targets = Counter()
    for _ in range(60):
        _, _, _, meta = sample_patch_v2(img, lbl, fg, rng, config=cfg)
        assert meta["absent_classes_in_scan"] == ["NETC", "ET"]
        assert set(meta["effective_class_probs"].keys()) == {"SNFH", "RC"}
        assert meta["effective_class_probs"]["SNFH"] == pytest.approx(0.5)
        targets[meta["target_class"]] += 1
    assert set(targets.keys()) == {2, 4}

    # Completely empty-annotation scan falls back cleanly to random without crashing
    img_e, lbl_e, fg_e = _make_synthetic_pp_arrays(shape=(96, 96, 96), present_classes=())
    ip, lp, _, meta_e = sample_patch_v2(img_e, lbl_e, fg_e, rng, config=cfg)
    assert ip.shape == (4, 64, 64, 64) and lp.shape == (1, 64, 64, 64)
    assert meta_e["mode"] == "random_fallback_no_foreground"
    assert meta_e["fallback_reason"] == "no_foreground_labels_in_scan"


@pytest.mark.parametrize("n_vox", [1, 12])
def test_tiny_lesion_containment_and_interior_margin(n_vox: int):
    img, lbl, fg = _make_synthetic_pp_arrays(shape=(128, 128, 128), tiny_et=n_vox, seed=5)
    cfg = PatchSamplingConfigV2(
        patch_size=(64, 64, 64),
        foreground_prob=1.0,
        tiny_lesion_voxel_threshold=500,
        tiny_lesion_inner_margin_fraction=0.25,
    )
    rng = np.random.default_rng(123)
    for _ in range(40):
        _, lp, _, meta = sample_patch_v2(img, lbl, fg, rng, config=cfg, force_target_class=3)
        assert meta["is_tiny_lesion_target"] is True
        assert meta["anchor_in_patch"] is True
        assert meta["patch_voxel_counts"]["ET"] > 0
        # Check interior margin: anchor sits at least 16 voxels from every patch border
        rel = [a - s for a, s in zip(meta["anchor_xyz"], meta["patch_bbox_start"])]
        for r in rel:
            assert 16 <= r <= 63 - 16


# ══════════════════════════════════════════════════════════════════════════════
# 3. PATIENT-BALANCED SAMPLER POLICY
# ══════════════════════════════════════════════════════════════════════════════

def test_patient_balanced_sampler_equalizes_unequal_visit_counts():
    # Patient A has 10 visits, Patient B has 2 visits, Patient C has 4 visits
    case_dicts: List[Dict[str, Any]] = []
    for pid, n_vis in (("P_A", 10), ("P_B", 2), ("P_C", 4)):
        for v in range(n_vis):
            case_dicts.append({"case_id": f"{pid}-{100 + v}", "patient_id": pid})

    sampler = PatientBalancedScanSamplerV2(
        case_dicts,
        PatientBalancedSamplerConfigV2(samples_per_epoch=30, base_seed=2024),
    )
    pt_counts = Counter()
    vis_counts = Counter()
    for ep in range(10):
        for ds_idx, _ in sampler.plan_epoch(ep):
            pt_counts[case_dicts[ds_idx]["patient_id"]] += 1
            vis_counts[case_dicts[ds_idx]["case_id"]] += 1

    # Exact equality across patients (100 draws each out of 300)
    assert pt_counts["P_A"] == 100
    assert pt_counts["P_B"] == 100
    assert pt_counts["P_C"] == 100
    # Visit frequency scales inversely with visit count: P_B visits (50 each) vs P_A visits (10 each) vs P_C (~25 each)
    assert all(vis_counts[f"P_A-{100 + v}"] == 10 for v in range(10))
    assert all(vis_counts[f"P_B-{100 + v}"] == 50 for v in range(2))
    pc_counts = [vis_counts[f"P_C-{100 + v}"] for v in range(4)]
    assert sum(pc_counts) == 100 and all(20 <= c <= 30 for c in pc_counts)


# ══════════════════════════════════════════════════════════════════════════════
# 4. SYNCHRONIZED SPATIAL & IMAGE-ONLY INTENSITY AUGMENTATION
# ══════════════════════════════════════════════════════════════════════════════

def test_spatial_augmentation_synchronized_and_intensity_image_only():
    img, lbl, fg = _make_synthetic_pp_arrays(shape=(64, 64, 64), seed=9)
    # Put an unmistakable bright marker in T1c exactly matching ET voxels
    img[1][lbl[0] == 3] = 50.0

    # 1. Pure spatial augmentation (flips + rot90 + small affine): marker & ET stay aligned
    sp_cfg = AugmentationConfigV2(
        enabled=True,
        flip_prob_per_axis=1.0,
        rotate90_xy_prob=1.0,
        small_affine_prob=0.0,
        intensity_scale_prob=0.0,
        intensity_shift_prob=0.0,
        contrast_prob=0.0,
        gaussian_noise_prob=0.0,
    )
    img_s, lbl_s, fg_s, meta_s = augment_patch_v2(img, lbl, fg, np.random.default_rng(11), config=sp_cfg)
    assert meta_s["flipped_axes"] == [0, 1, 2]
    assert meta_s["rotate90_xy_k"] in (1, 2, 3)
    # Exact voxel-for-voxel alignment between bright T1c marker and ET mask after flip + rot90!
    assert np.array_equal(img_s[1] == 50.0, lbl_s[0] == 3)
    assert set(np.unique(lbl_s).tolist()) <= {0, 1, 2, 3, 4}

    # 2. Small affine spatial augmentation preserves integer labels 0..4 and finite images
    aff_cfg = AugmentationConfigV2(
        enabled=True,
        flip_prob_per_axis=0.0,
        rotate90_xy_prob=0.0,
        small_affine_prob=1.0,
        max_rotation_deg=10.0,
        scale_range=(0.90, 1.10),
        intensity_scale_prob=0.0,
        intensity_shift_prob=0.0,
        contrast_prob=0.0,
        gaussian_noise_prob=0.0,
    )
    img_a, lbl_a, fg_a, meta_a = augment_patch_v2(img, lbl, fg, np.random.default_rng(13), config=aff_cfg)
    assert meta_a["small_affine_applied"] is True
    assert lbl_a.dtype == np.uint8
    assert set(np.unique(lbl_a).tolist()) <= {0, 1, 2, 3, 4}
    assert np.all(np.isfinite(img_a))
    assert np.all(img_a[:, ~fg_a] == 0.0)
    # Bright transformed voxels overlap transformed ET (high Dice)
    overlap = np.count_nonzero((img_a[1] > 20.0) & (lbl_a[0] == 3))
    assert overlap > 0.7 * np.count_nonzero(lbl_a[0] == 3)

    # 3. Pure intensity augmentation NEVER modifies labels or background zeros
    int_cfg = AugmentationConfigV2(
        enabled=True,
        flip_prob_per_axis=0.0,
        rotate90_xy_prob=0.0,
        small_affine_prob=0.0,
        intensity_scale_prob=1.0,
        intensity_shift_prob=1.0,
        contrast_prob=1.0,
        gaussian_noise_prob=1.0,
    )
    img_i, lbl_i, fg_i, meta_i = augment_patch_v2(img, lbl, fg, np.random.default_rng(17), config=int_cfg)
    assert meta_i["intensity_scale_applied"] and meta_i["intensity_shift_applied"]
    assert meta_i["contrast_applied"] and meta_i["gaussian_noise_applied"]
    assert np.array_equal(lbl_i, lbl)
    assert np.array_equal(fg_i, fg)
    assert np.all(img_i[:, ~fg_i] == 0.0)
    assert not np.array_equal(img_i[:, fg_i], img[:, fg_i])


# ══════════════════════════════════════════════════════════════════════════════
# 5. CACHE ISOLATION, REPRODUCIBILITY (w=0 & w=2) & TRAIN vs EVAL SEPARATION
# ══════════════════════════════════════════════════════════════════════════════

def test_cache_isolation_reproducibility_and_eval_full_volume(tmp_path: Path):
    pp_cfg = PreprocessConfigV2(min_spatial_size=(64, 64, 64), pad_divisor=16)
    samp_cfg = PatchSamplingConfigV2(patch_size=(48, 48, 48), foreground_prob=0.67)
    aug_cfg = AugmentationConfigV2(enabled=True, small_affine_prob=0.5)

    c1 = _write_synthetic_nifti_case(tmp_path, "BraTS-GLI-90001-100", "BraTS-GLI-90001", seed=1)
    c2 = _write_synthetic_nifti_case(tmp_path, "BraTS-GLI-90001-101", "BraTS-GLI-90001", seed=2)
    c3 = _write_synthetic_nifti_case(tmp_path, "BraTS-GLI-90002-100", "BraTS-GLI-90002", seed=3, present_classes=(2, 3), tiny_et_voxels=8)
    train_dicts = [c1, c2, c3]
    val_dicts = [{**c3, "partition": "val"}]
    cache_dir = tmp_path / "disk_cache"

    # Run 1: num_workers=0
    l0, ds0, s0 = build_train_loader_v2(
        case_dicts_override=train_dicts,
        allow_synthetic_override=True,
        batch_size=2,
        num_workers=0,
        preprocess_config=pp_cfg,
        sampling_config=samp_cfg,
        aug_config=aug_cfg,
        sampler_config=PatientBalancedSamplerConfigV2(samples_per_epoch=4, base_seed=99),
        cache_mode="disk",
        cache_dir=cache_dir,
        seed=99,
    )
    s0.set_epoch(0)
    b_w0_a = list(l0)

    # Run 2: num_workers=0 (hits disk cache -> identical epoch 0!)
    s0.set_epoch(0)
    b_w0_b = list(l0)
    assert ds0.cache.stats["hits"] >= 4

    # Run 3: num_workers=2 (Windows spawn workers -> bit-identical to num_workers=0!)
    l2, _, s2 = build_train_loader_v2(
        case_dicts_override=train_dicts,
        allow_synthetic_override=True,
        batch_size=2,
        num_workers=2,
        preprocess_config=pp_cfg,
        sampling_config=samp_cfg,
        aug_config=aug_cfg,
        sampler_config=PatientBalancedSamplerConfigV2(samples_per_epoch=4, base_seed=99),
        cache_mode="disk",
        cache_dir=cache_dir,
        seed=99,
    )
    s2.set_epoch(0)
    b_w2 = list(l2)

    for a, b, c in zip(b_w0_a, b_w0_b, b_w2):
        assert a["case_id"] == b["case_id"] == c["case_id"]
        assert a["image"].shape == (2, 4, 48, 48, 48)
        assert a["label"].shape == (2, 1, 48, 48, 48)
        assert a["label"].dtype == torch.long
        assert torch.equal(a["image"], b["image"]) and torch.equal(a["image"], c["image"])
        assert torch.equal(a["label"], b["label"]) and torch.equal(a["label"], c["label"])

    # Epoch 1 draws fresh patches/augmentations while reading deterministic cache
    s0.set_epoch(1)
    b_ep1 = list(l0)
    assert any(not torch.equal(a["image"], e["image"]) for a, e in zip(b_w0_a, b_ep1))

    # Eval loader preserves COMPLETE deterministic preprocessed volume (NO 48³ patch crop, NO aug)
    val_loader, _ = build_eval_loader_v2(
        case_dicts_override=val_dicts,
        allow_synthetic_override=True,
        partition="val",
        preprocess_config=pp_cfg,
        cache_mode="disk",
        cache_dir=cache_dir,
        seed=99,
    )
    vb1 = next(iter(val_loader))
    vb2 = next(iter(val_loader))
    expected_full = vb1["record"][0]["image_pipeline"]["output"]["image_shape"]
    assert list(vb1["image"].shape) == [1] + expected_full
    assert list(vb1["image"].shape[2:]) != [48, 48, 48]
    assert torch.equal(vb1["image"], vb2["image"]) and torch.equal(vb1["label"], vb2["label"])

    # TrainDatasetV2 refuses non-train partitions
    with pytest.raises(ValueError, match="partition conflict"):
        TrainDatasetV2(val_dicts, allow_synthetic_override=True, cache_mode="none")


def test_cold_disk_cache_concurrent_workers_same_case_safe_and_deterministic(tmp_path: Path):
    """
    Cold-cache concurrency test: 4 parallel DataLoader workers simultaneously
    request the EXACT SAME uncached case 8 times. Verifies atomic publication,
    zero leftover temp files, readable consistent cache entry, and bit-identical
    results against num_workers=0.
    """
    pp_cfg = PreprocessConfigV2(min_spatial_size=(64, 64, 64), pad_divisor=16)
    samp_cfg = PatchSamplingConfigV2(patch_size=(48, 48, 48), foreground_prob=0.67)
    aug_cfg = AugmentationConfigV2(enabled=True, small_affine_prob=0.3)

    single_case = _write_synthetic_nifti_case(
        tmp_path, "BraTS-GLI-90111-100", "BraTS-GLI-90111", seed=42
    )
    cold_cache_dir = tmp_path / "cold_concurrent_cache"
    ref_cache_dir = tmp_path / "ref_single_cache"

    # Concurrent cold-cache run: 4 workers hit the exact same uncached case 8 times
    l_conc, ds_conc, s_conc = build_train_loader_v2(
        case_dicts_override=[single_case],
        allow_synthetic_override=True,
        batch_size=2,
        num_workers=4,
        preprocess_config=pp_cfg,
        sampling_config=samp_cfg,
        aug_config=aug_cfg,
        sampler_config=PatientBalancedSamplerConfigV2(samples_per_epoch=8, base_seed=777),
        cache_mode="disk",
        cache_dir=cold_cache_dir,
        seed=777,
    )
    s_conc.set_epoch(0)
    conc_batches = list(l_conc)
    assert len(conc_batches) == 4

    # Verify exactly 1 complete published entry and zero leftover temp files
    all_files = sorted(p.name for p in cold_cache_dir.iterdir())
    assert len(all_files) == 1 and all_files[0].endswith(".v2.npz"), f"Unexpected cache files: {all_files}"
    assert not any(".tmp." in name for name in all_files)

    # Verify published entry is cleanly readable & metadata matches
    entry_path = cold_cache_dir / all_files[0]
    cached_res = ds_conc.cache._read_disk_entry(
        entry_path, case_id=single_case["case_id"], include_label=True, reject_crop_loss=True
    )
    assert cached_res.record["case_id"] == single_case["case_id"]
    assert cached_res.image.dtype == np.float32 and np.all(np.isfinite(cached_res.image))
    assert cached_res.label is not None and cached_res.label.dtype == np.uint8

    # Compare against deterministic num_workers=0 reference on an independent cache
    l_ref, _, s_ref = build_train_loader_v2(
        case_dicts_override=[single_case],
        allow_synthetic_override=True,
        batch_size=2,
        num_workers=0,
        preprocess_config=pp_cfg,
        sampling_config=samp_cfg,
        aug_config=aug_cfg,
        sampler_config=PatientBalancedSamplerConfigV2(samples_per_epoch=8, base_seed=777),
        cache_mode="disk",
        cache_dir=ref_cache_dir,
        seed=777,
    )
    s_ref.set_epoch(0)
    ref_batches = list(l_ref)
    for b_c, b_r in zip(conc_batches, ref_batches):
        assert b_c["case_id"] == b_r["case_id"]
        assert b_c["sample_seed"] == b_r["sample_seed"]
        assert torch.equal(b_c["image"], b_r["image"])
        assert torch.equal(b_c["label"], b_r["label"])


def test_eval_and_train_partition_fold_and_manifest_guards(tmp_path: Path):
    c0 = _write_synthetic_nifti_case(tmp_path, "BraTS-GLI-90201-100", "BraTS-GLI-90201", seed=1)
    c1 = _write_synthetic_nifti_case(tmp_path, "BraTS-GLI-90202-100", "BraTS-GLI-90202", seed=2)

    # 1. Reject conflicting partition in EvalDatasetV2 (train -> val, test -> val, val -> test)
    with pytest.raises(ValueError, match="partition conflict"):
        EvalDatasetV2([{**c0, "partition": "train"}], partition="val", allow_synthetic_override=True, cache_mode="none")
    with pytest.raises(ValueError, match="partition conflict"):
        EvalDatasetV2([{**c0, "partition": "test"}], partition="val", allow_synthetic_override=True, cache_mode="none")
    with pytest.raises(ValueError, match="partition conflict"):
        EvalDatasetV2([{**c0, "partition": "val"}], partition="test", allow_synthetic_override=True, cache_mode="none")

    # 2. Reject missing partition metadata when allow_synthetic_override=False
    c_no_part = {k: v for k, v in c0.items() if k != "partition"}
    with pytest.raises(ValueError, match="missing required 'partition'"):
        EvalDatasetV2([c_no_part], partition="val", allow_synthetic_override=False, cache_mode="none")

    # 3. Reject conflicting fold metadata (vs expected_fold, mixed folds, invalid bool fold)
    with pytest.raises(ValueError, match="fold conflict"):
        EvalDatasetV2(
            [{**c0, "partition": "val", "fold": 1}],
            partition="val",
            expected_fold=0,
            allow_synthetic_override=True,
            cache_mode="none",
        )
    with pytest.raises(ValueError, match="conflicting fold metadata"):
        EvalDatasetV2(
            [{**c0, "partition": "val", "fold": 0}, {**c1, "partition": "val", "fold": 1}],
            partition="val",
            allow_synthetic_override=True,
            cache_mode="none",
        )
    with pytest.raises(ValueError, match="non-integer fold"):
        EvalDatasetV2(
            [{**c0, "partition": "val", "fold": True}],
            partition="val",
            allow_synthetic_override=True,
            cache_mode="none",
        )

    # 4. Synthetic records passed to build_eval_loader_v2 WITHOUT allow_synthetic_override=True
    #    must be rejected against the approved manifest (if present)
    if DEFAULT_MANIFEST_PATH.exists():
        with pytest.raises(ValueError, match="Manifest guard rejected"):
            build_eval_loader_v2(
                fold=0,
                partition="val",
                case_dicts_override=[{**c0, "partition": "val", "fold": 0}],
                allow_synthetic_override=False,
                cache_mode="none",
            )
        with pytest.raises(ValueError, match="Manifest guard rejected"):
            build_train_loader_v2(
                fold=0,
                case_dicts_override=[{**c0, "partition": "train", "fold": 0}],
                allow_synthetic_override=False,
                cache_mode="none",
            )

        # Spoofing a real Fold 0 test record as partition="val" MUST be rejected by manifest guard!
        if (RAW_DATA_DIR / "BraTS-GLI-02143-104").exists():
            manifest = load_verified_manifest_v2(DEFAULT_MANIFEST_PATH)
            f0_test = build_manifest_case_dicts_v2(manifest, fold=0, partition="test", data_dir=RAW_DATA_DIR)[:1]
            f1_val = build_manifest_case_dicts_v2(manifest, fold=1, partition="val", data_dir=RAW_DATA_DIR)[:1]

            # Real Fold 0 test case -> rejected for Fold 0 val (both raw & spoofed partition="val")
            with pytest.raises(ValueError, match="partition conflict"):
                build_eval_loader_v2(fold=0, partition="val", case_dicts_override=f0_test, cache_mode="none")
            with pytest.raises(ValueError, match="Manifest guard rejected"):
                build_eval_loader_v2(
                    fold=0,
                    partition="val",
                    case_dicts_override=[{**f0_test[0], "partition": "val"}],
                    cache_mode="none",
                )
            # Real Fold 1 val case -> rejected for Fold 0 val (both raw & spoofed fold=0)
            with pytest.raises(ValueError, match="fold conflict"):
                build_eval_loader_v2(fold=0, partition="val", case_dicts_override=f1_val, cache_mode="none")
            with pytest.raises(ValueError, match="Manifest guard rejected"):
                build_eval_loader_v2(
                    fold=0,
                    partition="val",
                    case_dicts_override=[{**f1_val[0], "fold": 0}],
                    cache_mode="none",
                )


# ══════════════════════════════════════════════════════════════════════════════
# 6. STRICT SAMPLE REJECTION (REQ 7)
# ══════════════════════════════════════════════════════════════════════════════

def test_rejects_invalid_labels_nonfinite_geometry_and_crop_loss(tmp_path: Path):
    pp_cfg = PreprocessConfigV2(min_spatial_size=(64, 64, 64), pad_divisor=16)

    # 1. Non-finite raw image rejected
    c_nan = _write_synthetic_nifti_case(tmp_path, "BraTS-GLI-91001-100", "BraTS-GLI-91001", corrupt_image_nan=True)
    ds_nan = TrainDatasetV2([c_nan], allow_synthetic_override=True, preprocess_config=pp_cfg, cache_mode="none")
    with pytest.raises(PreprocessingError, match="Non-finite"):
        _ = ds_nan[(0, 1)]

    # 2. Invalid raw label value (5) rejected
    c_lbl5 = _write_synthetic_nifti_case(tmp_path, "BraTS-GLI-91002-100", "BraTS-GLI-91002", corrupt_label_val=5)
    ds_lbl5 = TrainDatasetV2([c_lbl5], allow_synthetic_override=True, preprocess_config=pp_cfg, cache_mode="none")
    with pytest.raises(ValueError, match="Unexpected raw label"):
        _ = ds_lbl5[(0, 1)]

    # 3. Geometry failure (label affine shifted from image affine) rejected
    c_geo = _write_synthetic_nifti_case(tmp_path, "BraTS-GLI-91003-100", "BraTS-GLI-91003", shift_label_affine=True)
    ds_geo = TrainDatasetV2([c_geo], allow_synthetic_override=True, preprocess_config=pp_cfg, cache_mode="none")
    with pytest.raises(PreprocessingError, match="Geometry check failed"):
        _ = ds_geo[(0, 1)]

    # 4. Recorded deterministic crop loss (label outside MRI foreground bbox) rejected!
    c_loss = _write_synthetic_nifti_case(tmp_path, "BraTS-GLI-91004-100", "BraTS-GLI-91004", label_outside_fg=True)
    ds_loss = TrainDatasetV2([c_loss], allow_synthetic_override=True, preprocess_config=pp_cfg, cache_mode="none")
    with pytest.raises(SampleValidationError, match="Recorded deterministic crop loss rejected"):
        _ = ds_loss[(0, 1)]

    # Direct validator checks on preprocessed tensors
    img, lbl, fg = _make_synthetic_pp_arrays(shape=(64, 64, 64))
    aff = np.eye(4)
    res = preprocess_case([img[c] for c in range(4)], aff, lbl[0], config=pp_cfg)
    bad_img = res.image.copy()
    bad_img[0, 5, 5, 5] = np.inf
    with pytest.raises(SampleValidationError, match="non-finite"):
        validate_preprocessed_sample_v2(bad_img, res.label, res.foreground_mask, res.record)
    with pytest.raises(SampleValidationError, match="Label shape"):
        validate_preprocessed_sample_v2(res.image, res.label[:, :-1], res.foreground_mask, res.record)


# ══════════════════════════════════════════════════════════════════════════════
# 7. REAL FOLD 0 TRAIN + VAL SMOKE TEST (IF LOCAL DATA PRESENT)
# ══════════════════════════════════════════════════════════════════════════════

_HAVE_REAL = DEFAULT_MANIFEST_PATH.exists() and (RAW_DATA_DIR / "BraTS-GLI-02524-105").exists()


@pytest.mark.skipif(not _HAVE_REAL, reason="Approved manifest or raw cohort not present")
def test_real_fold0_train_and_val_loaders_smoke(tmp_path: Path):
    manifest = load_verified_manifest_v2(DEFAULT_MANIFEST_PATH)
    tr_all = build_manifest_case_dicts_v2(manifest, fold=0, partition="train", data_dir=RAW_DATA_DIR)
    va_all = build_manifest_case_dicts_v2(manifest, fold=0, partition="val", data_dir=RAW_DATA_DIR)
    tr_sub = [d for d in tr_all if d["case_id"] in ("BraTS-GLI-02524-105", "BraTS-GLI-02205-101")]
    va_sub = va_all[:1]

    tr_loader, _, tr_sampler = build_train_loader_v2(
        case_dicts_override=tr_sub,
        batch_size=2,
        num_workers=0,
        sampler_config=PatientBalancedSamplerConfigV2(samples_per_epoch=2, base_seed=2024),
        cache_mode="memory",
        seed=2024,
    )
    tr_sampler.set_epoch(0)
    tb = next(iter(tr_loader))
    assert tb["image"].shape == (2, 4, 128, 128, 128)
    assert tb["label"].shape == (2, 1, 128, 128, 128)
    assert torch.isfinite(tb["image"]).all()
    assert set(tb["label"].unique().tolist()) <= {0, 1, 2, 3, 4}

    va_loader, _ = build_eval_loader_v2(
        case_dicts_override=va_sub,
        partition="val",
        num_workers=0,
        cache_mode="none",
        seed=2024,
    )
    vb = next(iter(va_loader))
    exp_shape = vb["record"][0]["image_pipeline"]["output"]["image_shape"]
    assert list(vb["image"].shape) == [1] + exp_shape
    assert torch.isfinite(vb["image"]).all()
    assert set(vb["label"].unique().tolist()) <= {0, 1, 2, 3, 4}
