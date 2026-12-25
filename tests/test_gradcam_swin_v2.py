"""
CranioVision — Fast Unit & Synthetic Tests for Corrected 5-Class Scratch
SwinUNETR Grad-CAM (v2) and Feasibility Analysis Helpers.

Uses a tiny ``feature_size=12`` MONAI ``SwinUNETR`` on compact 64^3–68^3
synthetic volumes (minimum 64^3 so the 32x bottleneck is 2^3 > 1 for InstanceNorm3d) so the entire test suite runs quickly on CPU while exercising
the exact v2 SwinUNETR Grad-CAM code paths:
  1. Strict v2 isolation (zero imports from legacy transforms/grad_cam/predict/config/backend).
  2. Explicit target layer resolution & C1 dry-run audit (exposing pre-IN
     ``decoder1.conv_block.conv2`` GAP collapse vs. post-IN ``decoder1``).
  3. Saved-prediction alignment onto the ``preprocessing_v2`` grid & exact
     native-space restoration (non-RAS LPS affine, shape, axcodes, 0 outside-brain mass).
  4. Strict absent-target fast path (``status="target_absent"``) & uninformative guard
     (``status="uninformative"``).
  5. Repeatability & target-class sensitivity across distinct foreground compartments.
  6. Adebayo cascading parameter randomization (100% parameter coverage on
     ``full_model_cascade``) holding original ``fixed_target_support_pp`` fixed.
  7. Perturbation deletion vs. 3-seed random baseline (verifying shared-baseline
     exact numerical parity) & strict model weight/mode/hook immutability.
"""
from __future__ import annotations

import ast
from pathlib import Path

import nibabel as nib
import numpy as np
import pytest
import torch
import torch.nn as nn

from src.cranovision.analysis.gradcam_feasibility_v2 import (
    ADEBAYO_RANDOMIZATION_SEED_V2,
    RANDOM_DELETION_SEEDS_V2,
    compute_map_correlations_v2,
)
from src.cranovision.analysis.gradcam_swin_feasibility_v2 import (
    build_swin_cascading_randomized_model_v2,
    compute_model_param_sha256_v2,
    compute_shared_random_deletion_baselines_v2,
    evaluate_swin_acceptance_criteria_v2,
    run_swin_perturbation_deletion_check_v2,
)
from src.cranovision.data.preprocessing_v2 import (
    LABEL_DTYPE_V2,
    PreprocessConfigV2,
    load_case_v2,
    preprocess_loaded_case,
    resolve_case_paths_v2,
    restore_label_to_native_nifti,
)
from src.cranovision.inference.gradcam_swin_v2 import (
    DEFAULT_SWIN_TARGET_LAYER_V2,
    SWIN_DECODER1_CONV_BLOCK_V2,
    SWIN_DECODER1_PRE_IN_LAYER_V2,
    SWIN_DECODER2_LAYER_V2,
    align_native_prediction_to_preprocessed_v2,
    compute_gradcam_for_preprocessed_volume_v2,
    compute_swin_gradcam_from_saved_prediction_v2,
    default_swin_gradcam_config_v2,
    resolve_target_layer_v2,
    run_swin_target_layer_dry_run_v2,
    validate_target_class_v2,
)
from src.cranovision.training.swin_unetr_fold0_v2 import (
    SwinUNETRArchConfigV2,
    build_swin_unetr_v2,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
GRADCAM_SWIN_V2_PATH = REPO_ROOT / "src" / "cranovision" / "inference" / "gradcam_swin_v2.py"
FEASIBILITY_SWIN_V2_PATH = (
    REPO_ROOT / "src" / "cranovision" / "analysis" / "gradcam_swin_feasibility_v2.py"
)


def _build_tiny_swin(seed: int = 20260501) -> nn.Module:
    arch = SwinUNETRArchConfigV2(
        preset_name="swin_unetr_tiny_f12",
        feature_size=12,
        depths=(1, 1, 1, 1),
        num_heads=(3, 3, 6, 12),
        use_checkpoint=False,
    )
    model, _ = build_swin_unetr_v2(arch, seed=seed, strict_monai_pin=False)
    model.eval()
    return model


def _make_synthetic_swin_case_and_saved_pred(
    root: Path,
    case_id: str = "BraTS-SYN-SWIN-101",
    *,
    shape: tuple[int, int, int] = (68, 68, 68),
    seed: int = 19,
) -> tuple[Path, Path]:
    rng = np.random.default_rng(seed)
    cdir = root / case_id
    cdir.mkdir(parents=True, exist_ok=True)
    # Non-RAS LPS affine to exercise exact orientation + inverse restoration
    affine = np.array(
        [
            [-1.0, 0.0, 0.0, 20.0],
            [0.0, -1.0, 0.0, 20.0],
            [0.0, 0.0, 1.0, -10.0],
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    gx, gy, gz = np.ogrid[: shape[0], : shape[1], : shape[2]]
    cx, cy, cz = shape[0] // 2, shape[1] // 2, shape[2] // 2
    brain = ((gx - cx) ** 2 + (gy - cy) ** 2 + (gz - cz) ** 2) <= (min(shape) // 2 - 3) ** 2

    for c_idx, mod in enumerate(("t1n", "t1c", "t2w", "t2f")):
        vol = np.zeros(shape, dtype=np.float32)
        vol[brain] = rng.normal(loc=100.0 + 10.0 * c_idx, scale=15.0, size=int(brain.sum())).astype(
            np.float32
        )
        vol[cx - 6 : cx - 1, cy - 6 : cy - 1, cz - 4 : cz + 4] += 90.0 * (1.0 if mod == "t1c" else 0.15)
        vol[cx + 1 : cx + 6, cy + 1 : cy + 6, cz - 4 : cz + 4] += 95.0 * (1.0 if mod == "t2f" else 0.10)
        nib.save(nib.Nifti1Image(vol, affine), str(cdir / f"{case_id}-{mod}.nii"))

    # Saved native 5-class prediction with ET (3) & RC (4) present, NETC (1) absent
    pred_nat = np.zeros(shape, dtype=LABEL_DTYPE_V2)
    pred_nat[cx - 6 : cx - 1, cy - 6 : cy - 1, cz - 3 : cz + 3] = 3
    pred_nat[cx + 1 : cx + 6, cy + 1 : cy + 6, cz - 3 : cz + 3] = 4
    pred_nat[~brain] = 0
    pred_path = root / f"{case_id}_pred.nii.gz"
    nib.save(nib.Nifti1Image(pred_nat, affine), str(pred_path))
    return cdir, pred_path


def test_strict_v2_isolation_no_legacy_imports() -> None:
    forbidden = {"grad_cam", "transforms", "predict", "config", "backend", "frontend"}
    for path in (GRADCAM_SWIN_V2_PATH, FEASIBILITY_SWIN_V2_PATH):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert not (set(alias.name.split(".")) & forbidden)
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                assert not (set(mod.split(".")) & forbidden)


def test_swin_target_layer_resolution_and_dry_run_instancenorm_collapse() -> None:
    for cls in (1, 2, 3, 4):
        assert validate_target_class_v2(cls) == cls
    with pytest.raises(ValueError):
        validate_target_class_v2(0)

    model = _build_tiny_swin(seed=11)
    assert isinstance(resolve_target_layer_v2(model, DEFAULT_SWIN_TARGET_LAYER_V2), nn.Module)
    assert isinstance(resolve_target_layer_v2(model, SWIN_DECODER1_CONV_BLOCK_V2), nn.Module)
    with pytest.raises(KeyError):
        resolve_target_layer_v2(model, "nonexistent.decoder.block")

    report = run_swin_target_layer_dry_run_v2(
        model,
        candidate_layers=(
            DEFAULT_SWIN_TARGET_LAYER_V2,
            SWIN_DECODER1_CONV_BLOCK_V2,
            SWIN_DECODER1_PRE_IN_LAYER_V2,
            SWIN_DECODER2_LAYER_V2,
        ),
        patch_size=(64, 64, 64),
        target_class=3,
        seed=42,
    )
    by_name = {c["layer_name"]: c for c in report["candidates"]}

    # decoder1 and decoder1.conv_block produce identical non-collapsed full-res activations
    assert by_name[DEFAULT_SWIN_TARGET_LAYER_V2]["activation_shape"] == [1, 12, 64, 64, 64]
    assert by_name[DEFAULT_SWIN_TARGET_LAYER_V2]["activations_finite"] is True
    assert by_name[DEFAULT_SWIN_TARGET_LAYER_V2]["gradients_finite"] is True
    assert by_name[DEFAULT_SWIN_TARGET_LAYER_V2]["instancenorm_gap_collapsed"] is False
    assert by_name[DEFAULT_SWIN_TARGET_LAYER_V2]["passes_uninformative_guard"] is True
    assert by_name[SWIN_DECODER1_CONV_BLOCK_V2]["patch_raw_max"] == pytest.approx(
        by_name[DEFAULT_SWIN_TARGET_LAYER_V2]["patch_raw_max"], rel=1e-6
    )

    # Pre-InstanceNorm decoder1.conv_block.conv2 collapses mathematically due to norm2
    assert by_name[SWIN_DECODER1_PRE_IN_LAYER_V2]["instancenorm_gap_collapsed"] is True
    assert by_name[SWIN_DECODER1_PRE_IN_LAYER_V2]["gap_to_grad_ratio"] < 1e-2


def test_saved_prediction_alignment_native_restoration_repeatability_and_class_sensitivity(
    tmp_path: Path,
) -> None:
    model = _build_tiny_swin(seed=23)
    case_id = "BraTS-SYN-SWIN-101"
    cdir, pred_path = _make_synthetic_swin_case_and_saved_pred(tmp_path, case_id=case_id)
    case_paths = resolve_case_paths_v2(cdir, case_id, require_label=False)

    pp_cfg = PreprocessConfigV2(min_spatial_size=(64, 64, 64), pad_divisor=32)
    gc_cfg = default_swin_gradcam_config_v2(
        target_layer_name=DEFAULT_SWIN_TARGET_LAYER_V2,
        roi_size=(64, 64, 64),
        overlap=0.5,
    )

    # Verify exact round-trip of saved-prediction alignment
    loaded = load_case_v2(case_paths, case_id=case_id, include_label=False)
    pp = preprocess_loaded_case(loaded, include_label=False, config=pp_cfg)
    pred_nii = nib.load(str(pred_path))
    pred_nat = np.asarray(pred_nii.dataobj, dtype=LABEL_DTYPE_V2)
    pred_pp, align_info = align_native_prediction_to_preprocessed_v2(
        pred_nat, pp.record, pred_affine=pred_nii.affine, case_id=case_id
    )
    rt_nat = np.asarray(
        restore_label_to_native_nifti(pred_pp[None], pp.record, reference_header=loaded.reference_header).dataobj,
        dtype=LABEL_DTYPE_V2,
    )
    assert int(np.count_nonzero(rt_nat != pred_nat)) == 0
    assert align_info["counts_native"]["ET"] == align_info["counts_preprocessed"]["ET"] > 0
    assert align_info["counts_native"]["NETC"] == 0

    # End-to-end saved-prediction Grad-CAM: ET Run 1, ET Run 2, RC Run 1, NETC (absent)
    nifti_out = tmp_path / "et_swin_cam.nii.gz"
    r_et1 = compute_swin_gradcam_from_saved_prediction_v2(
        model,
        case_paths,
        case_id=case_id,
        target_class=3,
        saved_prediction_path=pred_path,
        config=gc_cfg,
        preprocess_config=pp_cfg,
        save_native_nifti_path=nifti_out,
    )
    r_et2 = compute_swin_gradcam_from_saved_prediction_v2(
        model,
        case_paths,
        case_id=case_id,
        target_class=3,
        saved_prediction_path=pred_path,
        config=gc_cfg,
        preprocess_config=pp_cfg,
    )
    r_rc = compute_swin_gradcam_from_saved_prediction_v2(
        model,
        case_paths,
        case_id=case_id,
        target_class=4,
        saved_prediction_path=pred_path,
        config=gc_cfg,
        preprocess_config=pp_cfg,
    )
    r_netc_absent = compute_swin_gradcam_from_saved_prediction_v2(
        model,
        case_paths,
        case_id=case_id,
        target_class=1,
        saved_prediction_path=pred_path,
        config=gc_cfg,
        preprocess_config=pp_cfg,
    )

    assert r_et1["status"] == "ok" and r_et2["status"] == "ok" and r_rc["status"] == "ok"
    assert nifti_out.is_file()
    geom = r_et1["native_geometry_verified"]
    assert geom["matches_native_shape"] is True
    assert geom["matches_native_axcodes"] is True
    assert geom["native_axcodes"] == "LPS"
    assert geom["affine_max_diff"] <= 1e-5
    assert geom["outside_brain_mass"] == 0.0
    assert geom["all_finite"] is True
    assert 0.0 <= geom["min_value"] <= geom["max_value"] <= 1.0

    # Strict absent-target fast path
    assert r_netc_absent["status"] == "target_absent"
    assert r_netc_absent["n_support_voxels"] == 0
    assert r_netc_absent["n_active_windows"] == 0
    assert float(np.max(r_netc_absent["heatmap_native"])) == 0.0
    assert r_netc_absent["native_geometry_verified"]["outside_brain_mass"] == 0.0

    # Exact repeatability
    assert float(np.max(np.abs(r_et1["heatmap_native"] - r_et2["heatmap_native"]))) == 0.0
    rep_corr = compute_map_correlations_v2(
        r_et1["heatmap_native"], r_et2["heatmap_native"], r_et1["brain_mask_native"], compute_spearman=False
    )
    assert rep_corr["pearson_r"] == pytest.approx(1.0, abs=1e-6)

    # Target-class sensitivity (ET vs RC must differ)
    cls_corr = compute_map_correlations_v2(
        r_et1["heatmap_native"], r_rc["heatmap_native"], r_et1["brain_mask_native"], compute_spearman=True
    )
    assert cls_corr["pearson_r"] is not None and cls_corr["pearson_r"] < 0.99


def test_uninformative_guard_and_strict_weight_mode_hook_immutability() -> None:
    model = _build_tiny_swin(seed=31)
    orig_hash = compute_model_param_sha256_v2(model)
    model.decoder1.train(True)
    for idx, p in enumerate(model.parameters()):
        p.requires_grad_(idx % 2 == 0)
    orig_modes = {n: bool(m.training) for n, m in model.named_modules()}
    orig_req = {n: bool(p.requires_grad) for n, p in model.named_parameters()}

    img_pp = np.random.default_rng(7).normal(size=(4, 64, 64, 64)).astype(np.float32)
    fg_pp = np.ones((64, 64, 64), dtype=bool)
    sup = np.zeros((64, 64, 64), dtype=bool)
    sup[16:32, 16:32, 16:32] = True

    gc_cfg = default_swin_gradcam_config_v2(
        target_layer_name=DEFAULT_SWIN_TARGET_LAYER_V2,
        roi_size=(64, 64, 64),
        min_raw_max=1e9,
    )
    res_uninf = compute_gradcam_for_preprocessed_volume_v2(
        model, img_pp, fg_pp, target_class=2, config=gc_cfg, fixed_target_support_pp=sup
    )
    assert res_uninf["status"] == "uninformative"
    assert float(np.max(res_uninf["heatmap_pp"])) == 0.0
    assert "amplifying noise" in res_uninf["status_reason"]

    # Verify zero weight drift, exact mode & requires_grad restoration, 0 leftover hooks
    assert compute_model_param_sha256_v2(model) == orig_hash
    for n, m in model.named_modules():
        assert bool(m.training) == orig_modes[n]
        assert len(m._forward_hooks) == 0
        assert len(m._backward_hooks) == 0
        assert len(m._backward_pre_hooks) == 0
    for n, p in model.named_parameters():
        assert bool(p.requires_grad) == orig_req[n]
        assert p.grad is None


def test_swin_adebayo_full_randomization_and_shared_deletion_parity() -> None:
    model = _build_tiny_swin(seed=41)
    orig_hash = compute_model_param_sha256_v2(model)

    rng = np.random.default_rng(101)
    img_pp = rng.normal(size=(4, 64, 64, 64)).astype(np.float32)
    fg_pp = np.zeros((64, 64, 64), dtype=bool)
    fg_pp[4:60, 4:60, 4:60] = True
    sup_et = np.zeros((64, 64, 64), dtype=bool)
    sup_et[16:28, 16:28, 16:28] = True
    sup_rc = np.zeros((64, 64, 64), dtype=bool)
    sup_rc[36:48, 36:48, 36:48] = True

    gc_cfg = default_swin_gradcam_config_v2(
        target_layer_name=DEFAULT_SWIN_TARGET_LAYER_V2, roi_size=(64, 64, 64)
    )
    base_et = compute_gradcam_for_preprocessed_volume_v2(
        model, img_pp, fg_pp, target_class=3, config=gc_cfg, fixed_target_support_pp=sup_et
    )
    assert base_et["status"] == "ok"

    # Adebayo cascading randomization must cover 100% of SwinUNETR parameters on full cascade
    rand_top, top_meta = build_swin_cascading_randomized_model_v2(
        model, level="top_decoder_cascade", seed=ADEBAYO_RANDOMIZATION_SEED_V2
    )
    rand_full, full_meta = build_swin_cascading_randomized_model_v2(
        model, level="full_model_cascade", seed=ADEBAYO_RANDOMIZATION_SEED_V2
    )
    assert full_meta["randomized_param_fraction"] == pytest.approx(1.0, abs=1e-6)
    assert full_meta["n_randomized_modules"] > top_meta["n_randomized_modules"] >= 2
    assert compute_model_param_sha256_v2(model) == orig_hash
    assert compute_model_param_sha256_v2(rand_full) != orig_hash

    rand_res = compute_gradcam_for_preprocessed_volume_v2(
        rand_full, img_pp, fg_pp, target_class=3, config=gc_cfg, fixed_target_support_pp=sup_et
    )
    if rand_res["status"] == "ok":
        corr = compute_map_correlations_v2(
            base_et["heatmap_pp"], rand_res["heatmap_pp"], fg_pp, compute_spearman=True
        )
        assert corr["pearson_r"] is None or abs(corr["pearson_r"]) < 0.99

    # Shared random deletion baseline must match standalone calculation bit-for-bit
    active_fg = fg_pp & base_et["active_window_mask_pp"]
    shared = compute_shared_random_deletion_baselines_v2(
        model,
        img_pp,
        active_brain_fg_pp=active_fg,
        active_windows=base_et["active_windows"],
        class_supports_pp={3: sup_et, 4: sup_rc},
        sw_config=gc_cfg.sw_config,
        fractions=(0.10, 0.30),
        random_seeds=RANDOM_DELETION_SEEDS_V2,
        aux_device=torch.device("cpu"),
    )
    del_shared = run_swin_perturbation_deletion_check_v2(
        model,
        img_pp,
        base_et["heatmap_pp"],
        target_class=3,
        fixed_support_pp=sup_et,
        active_brain_fg_pp=active_fg,
        active_windows=base_et["active_windows"],
        sw_config=gc_cfg.sw_config,
        fractions=(0.10, 0.30),
        random_seeds=RANDOM_DELETION_SEEDS_V2,
        aux_device=torch.device("cpu"),
        precomputed_baseline_and_random=shared[3],
    )
    del_direct = run_swin_perturbation_deletion_check_v2(
        model,
        img_pp,
        base_et["heatmap_pp"],
        target_class=3,
        fixed_support_pp=sup_et,
        active_brain_fg_pp=active_fg,
        active_windows=base_et["active_windows"],
        sw_config=gc_cfg.sw_config,
        fractions=(0.10, 0.30),
        random_seeds=RANDOM_DELETION_SEEDS_V2,
        aux_device=torch.device("cpu"),
        precomputed_baseline_and_random=None,
    )
    assert del_shared["delta_aopc_prob"] == pytest.approx(del_direct["delta_aopc_prob"], abs=1e-6)
    assert del_shared["delta_aopc_logit"] == pytest.approx(del_direct["delta_aopc_logit"], abs=1e-6)
    assert compute_model_param_sha256_v2(model) == orig_hash


def test_c8_strict_verdict_gating() -> None:
    """Verify that failing C8 strictly yields NO-GO even if C1-C7 pass."""
    fake_dry = {
        "candidates": [
            {
                "layer_name": "decoder1",
                "present": True,
                "activation_shape": [1, 48, 128, 128, 128],
                "activations_finite": True,
                "gradients_finite": True,
                "instancenorm_gap_collapsed": False,
                "patch_raw_max": 0.5,
            }
        ],
        "focal_multiclass_probe": {
            "decoder1": {
                code: {
                    "activations_finite": True,
                    "gradients_finite": True,
                    "collapsed": False,
                    "patch_raw_max": 0.1,
                }
                for code in ("ET", "NETC", "RC", "SNFH")
            }
        },
    }
    present_rows = [
        {
            "status": "ok",
            "raw_max": 0.2,
            "all_finite": True,
            "native_min": 0.0,
            "native_max": 1.0,
            "native_geometry": {
                "native_shape": [182, 218, 182],
                "affine_max_diff": 0.0,
                "native_axcodes": "LAS",
                "outside_brain_mass": 0.0,
            },
            "repeatability": {"max_abs_diff": 0.0, "pearson_r": 1.0, "run2_cpu_seconds": 150.0},
            "parameter_randomization": {"full_model_cascade": {"pearson_r": 0.15}},
            "deletion_sensitivity": {
                "gradcam_beats_random_prob": True,
                "gradcam_beats_random_logit": True,
                "delta_aopc_prob": 0.70,
                "delta_aopc_logit": 4.0,
            },
            "runtime_cpu": {"gradcam_only_cpu_seconds": 150.0},  # > 120s median limit!
        }
        for _ in range(12)
    ]
    absent_rows = [
        {
            "status": "target_absent",
            "status_reason": "0 predicted voxels",
            "raw_max": 0.0,
            "all_finite": True,
            "native_min": 0.0,
            "native_max": 0.0,
            "native_geometry": {
                "native_shape": [182, 218, 182],
                "affine_max_diff": 0.0,
                "native_axcodes": "LAS",
                "outside_brain_mass": 0.0,
            },
            "runtime_cpu": {"gradcam_only_cpu_seconds": 0.05},
        }
        for _ in range(3)
    ]
    pairs = [
        {"class_a_code": "ET", "class_b_code": "RC", "pearson_r": 0.05, "peak_displacement_mm": 20.0}
        for _ in range(11)
    ]

    gate_fail = evaluate_swin_acceptance_criteria_v2(
        dry_run_report=fake_dry,
        selected_layer="decoder1",
        all_eval_rows=present_rows + absent_rows,
        all_pairs=pairs,
        weights_unchanged=True,
        hooks_clean=True,
        eval_mode_restored=True,
    )
    assert gate_fail["verdict"] == "NO-GO (withhold from UI)"
    assert gate_fail["failed_criteria"] == ["C8_async_cpu_practicality"]

    for r in present_rows:
        r["runtime_cpu"]["gradcam_only_cpu_seconds"] = 95.0
    gate_pass = evaluate_swin_acceptance_criteria_v2(
        dry_run_report=fake_dry,
        selected_layer="decoder1",
        all_eval_rows=present_rows + absent_rows,
        all_pairs=pairs,
        weights_unchanged=True,
        hooks_clean=True,
        eval_mode_restored=True,
    )
    assert gate_pass["verdict"] == "CONDITIONAL GO"
    assert gate_pass["failed_criteria"] == []
