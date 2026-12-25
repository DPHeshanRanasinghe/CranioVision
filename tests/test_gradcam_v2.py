"""
CranioVision — Fast Unit & Synthetic Tests for Corrected 5-Class Attention U-Net
Grad-CAM (v2) and Feasibility Analysis Helpers.

Uses ``smoke_reduced_instancenorm`` on compact 32^3–40^3 synthetic volumes so the
entire test suite runs in seconds on CPU while exercising the exact v2 code paths:
  1. Strict v2 isolation (zero imports from legacy transforms/grad_cam/predict/config/backend).
  2. Explicit named layer resolution & dry-run audit (including InstanceNorm pre-ADN
     GAP-gradient collapse vs. post-ADN ``model.1.merge``).
  3. Downstream-only ``autograd.grad`` vs. full ``score.backward()`` numerical parity.
  4. Native-space geometry restoration (exact shape, affine, axcodes, 0 outside-brain mass)
     on a non-RAS synthetic 4-modality NIfTI case.
  5. Repeatability (exact match across independent runs).
  6. Target-class sensitivity across distinct predicted foreground classes.
  7. Adebayo cascading parameter randomization holding original ``fixed_target_support_pp`` fixed.
  8. Perturbation deletion sensitivity vs. 3-seed random baseline on fixed support.
  9. Strict absent-target policy (``status="target_absent"``) and uninformative-map guard
     (``status="uninformative"``).
 10. Strict weight, training-mode, ``requires_grad``, and hook cleanup immutability.
"""
from __future__ import annotations

import ast
import hashlib
from pathlib import Path

import nibabel as nib
import numpy as np
import pytest
import torch
import torch.nn as nn

from src.cranovision.analysis.gradcam_feasibility_v2 import (
    ADEBAYO_RANDOMIZATION_SEED_V2,
    RANDOM_DELETION_SEEDS_V2,
    build_cascading_randomized_model_v2,
    compute_concentration_ratio_v2,
    compute_map_correlations_v2,
    compute_peak_displacement_mm_v2,
    compute_signal_background_ratio_v2,
    run_perturbation_deletion_check_v2,
    save_native_gradcam_overlay_png_v2,
)
from src.cranovision.data.preprocessing_v2 import PreprocessConfigV2, resolve_case_paths_v2
from src.cranovision.inference.gradcam_v2 import (
    DEFAULT_TARGET_LAYER_V2,
    GradCAMConfigV2,
    _compute_patch_gradcam_v2,
    compute_gradcam_for_case_v2,
    compute_gradcam_for_preprocessed_volume_v2,
    dry_run_target_layers_v2,
    resolve_target_layer_v2,
    validate_target_class_v2,
)
from src.cranovision.inference.sliding_window_v2 import SlidingWindowConfigV2
from src.cranovision.training.smoke_test_v2 import (
    ATTENTION_UNET_PRESETS_V2,
    build_attention_unet_v2,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
GRADCAM_V2_PATH = REPO_ROOT / "src" / "cranovision" / "inference" / "gradcam_v2.py"
FEASIBILITY_V2_PATH = REPO_ROOT / "src" / "cranovision" / "analysis" / "gradcam_feasibility_v2.py"


def _param_sha256(model: nn.Module) -> str:
    return hashlib.sha256(
        b"".join(p.detach().cpu().numpy().tobytes() for p in model.parameters())
    ).hexdigest()


def _build_smoke_model(seed: int = 20260501) -> nn.Module:
    model = build_attention_unet_v2(
        ATTENTION_UNET_PRESETS_V2["smoke_reduced_instancenorm"], seed=seed
    )
    model.eval()
    return model


def _make_synthetic_case_dir(
    root: Path,
    case_id: str = "BraTS-SYN-00001-101",
    *,
    shape: tuple[int, int, int] = (40, 40, 40),
    seed: int = 7,
) -> Path:
    rng = np.random.default_rng(seed)
    cdir = root / case_id
    cdir.mkdir(parents=True, exist_ok=True)
    # Deliberately use non-RAS LPS affine to exercise inverse orientation restoration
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
        vol[brain] = rng.normal(loc=100.0 + 10.0 * c_idx, scale=15.0, size=int(brain.sum())).astype(np.float32)
        # Inject two distinct focal regions so different classes respond in different locations
        vol[cx - 5 : cx, cy - 5 : cy, cz - 4 : cz + 4] += 80.0 * (1 if mod == "t1c" else 0.2)
        vol[cx + 1 : cx + 6, cy + 1 : cy + 6, cz - 4 : cz + 4] += 90.0 * (1 if mod == "t2f" else 0.1)
        nib.save(nib.Nifti1Image(vol, affine), str(cdir / f"{case_id}-{mod}.nii"))

    return cdir


def test_strict_v2_isolation_no_legacy_imports() -> None:
    forbidden = {"grad_cam", "transforms", "predict", "config", "backend"}
    for path in (GRADCAM_V2_PATH, FEASIBILITY_V2_PATH):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    parts = set(alias.name.split("."))
                    assert not (parts & forbidden), f"{path.name} imports forbidden module {alias.name}"
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                parts = set(mod.split("."))
                assert not (parts & forbidden), f"{path.name} imports from forbidden module {mod}"


def test_target_class_validation_and_layer_resolution() -> None:
    for cls in (1, 2, 3, 4):
        assert validate_target_class_v2(cls) == cls
    with pytest.raises(ValueError):
        validate_target_class_v2(0)
    with pytest.raises(ValueError):
        validate_target_class_v2(5)

    model = _build_smoke_model()
    mod = resolve_target_layer_v2(model, DEFAULT_TARGET_LAYER_V2)
    assert isinstance(mod, nn.Module)
    with pytest.raises(KeyError):
        resolve_target_layer_v2(model, "nonexistent.layer.path")


def test_dry_run_exposes_instancenorm_gap_collapse_vs_post_adn_merge() -> None:
    model = _build_smoke_model(seed=11)
    report = dry_run_target_layers_v2(
        model,
        candidate_layers=("model.1.merge", "model.1.merge.conv", "model.1.submodule.1.merge"),
        patch_size=(32, 32, 32),
        target_class=3,
        seed=42,
    )
    by_name = {c["layer_name"]: c for c in report["candidates"]}
    assert by_name["model.1.merge"]["activation_shape"] == [1, 16, 32, 32, 32]
    assert by_name["model.1.merge"]["gradient_shape"] == [1, 16, 32, 32, 32]
    assert by_name["model.1.merge"]["activations_finite"] is True
    assert by_name["model.1.merge"]["gradients_finite"] is True
    assert by_name["model.1.merge"]["passes_uninformative_guard"] is True
    assert by_name["model.1.merge"]["instancenorm_gap_collapsed"] is False

    # Pre-InstanceNorm merge.conv suffers mathematical zero-mean GAP gradient collapse
    assert by_name["model.1.merge.conv"]["activation_shape"] == [1, 16, 32, 32, 32]
    assert by_name["model.1.merge.conv"]["instancenorm_gap_collapsed"] is True
    assert by_name["model.1.merge.conv"]["gap_to_grad_ratio"] < 1e-2

    # Half-resolution post-ADN decoder merge
    assert by_name["model.1.submodule.1.merge"]["activation_shape"] == [1, 32, 16, 16, 16]
    assert by_name["model.1.submodule.1.merge"]["gradients_finite"] is True


def test_downstream_only_grad_matches_full_backward_exactly() -> None:
    model = _build_smoke_model(seed=13)
    patch = torch.randn(1, 4, 32, 32, 32)
    mask = torch.zeros((32, 32, 32), dtype=torch.bool)
    mask[8:20, 8:20, 8:20] = True

    for lname in ("model.1.merge", "model.1.submodule.1.merge"):
        layer = resolve_target_layer_v2(model, lname)
        res_down = _compute_patch_gradcam_v2(
            model, patch, layer, 2, mask, use_downstream_only_grad=True
        )
        res_full = _compute_patch_gradcam_v2(
            model, patch, layer, 2, mask, use_downstream_only_grad=False
        )
        max_diff = float(np.max(np.abs(res_down["cam_patch_raw"] - res_full["cam_patch_raw"])))
        assert max_diff <= 1e-6, f"{lname}: downstream vs full backward diff={max_diff}"


def test_native_alignment_repeatability_class_sensitivity_and_overlays(tmp_path: Path) -> None:
    model = _build_smoke_model(seed=21)
    case_dir = _make_synthetic_case_dir(tmp_path, shape=(40, 40, 40))
    case_paths = resolve_case_paths_v2(case_dir, "BraTS-SYN-00001-101", require_label=False)

    pp_cfg = PreprocessConfigV2(min_spatial_size=(32, 32, 32), pad_divisor=16)
    sw_cfg = SlidingWindowConfigV2(roi_size=(32, 32, 32), overlap=0.5, blend_mode="gaussian")
    gc_cfg = GradCAMConfigV2(target_layer_name=DEFAULT_TARGET_LAYER_V2, sw_config=sw_cfg)

    # Create explicit non-empty supports for two distinct classes in preprocessed space
    # First run with fixed supports so the test does not depend on untrained argmax class balance
    probe = compute_gradcam_for_case_v2(
        model,
        case_paths,
        case_id="BraTS-SYN-00001-101",
        target_class=3,
        config=gc_cfg,
        preprocess_config=pp_cfg,
        fixed_target_support_pp=np.ones((32, 32, 32), dtype=bool)
        if False
        else None,
    )
    fg_pp = probe["preprocessed_foreground_mask"]
    shp_pp = fg_pp.shape
    mx, my, mz = shp_pp[0] // 2, shp_pp[1] // 2, shp_pp[2] // 2
    sup_et = np.zeros(shp_pp, dtype=bool)
    sup_et[mx - 6 : mx, my - 6 : my, mz - 4 : mz + 4] = True
    sup_et &= fg_pp
    sup_rc = np.zeros(shp_pp, dtype=bool)
    sup_rc[mx : mx + 6, my : my + 6, mz - 4 : mz + 4] = True
    sup_rc &= fg_pp
    assert sup_et.any() and sup_rc.any()

    nifti_path = tmp_path / "et_cam_native.nii.gz"
    r1 = compute_gradcam_for_case_v2(
        model,
        case_paths,
        case_id="BraTS-SYN-00001-101",
        target_class=3,
        config=gc_cfg,
        preprocess_config=pp_cfg,
        fixed_target_support_pp=sup_et,
        save_native_nifti_path=nifti_path,
    )
    r2 = compute_gradcam_for_case_v2(
        model,
        case_paths,
        case_id="BraTS-SYN-00001-101",
        target_class=3,
        config=gc_cfg,
        preprocess_config=pp_cfg,
        fixed_target_support_pp=sup_et,
    )
    r_rc = compute_gradcam_for_case_v2(
        model,
        case_paths,
        case_id="BraTS-SYN-00001-101",
        target_class=4,
        config=gc_cfg,
        preprocess_config=pp_cfg,
        fixed_target_support_pp=sup_rc,
    )

    assert r1["status"] == "ok" and r2["status"] == "ok" and r_rc["status"] == "ok"
    assert nifti_path.is_file()
    geom = r1["native_geometry_verified"]
    assert geom["matches_native_shape"] is True
    assert geom["matches_native_axcodes"] is True
    assert geom["native_axcodes"] == "LPS"
    assert geom["affine_max_diff"] <= 1e-5
    assert geom["outside_brain_mass"] == 0.0
    assert geom["all_finite"] is True
    assert 0.0 <= geom["min_value"] <= geom["max_value"] <= 1.0

    # Repeatability
    assert float(np.max(np.abs(r1["heatmap_native"] - r2["heatmap_native"]))) == 0.0
    rep_corr = compute_map_correlations_v2(
        r1["heatmap_native"], r2["heatmap_native"], r1["brain_mask_native"], compute_spearman=False
    )
    assert rep_corr["pearson_r"] == pytest.approx(1.0, abs=1e-6)

    # Target-class sensitivity (ET vs RC must differ!)
    cls_corr = compute_map_correlations_v2(
        r1["heatmap_native"], r_rc["heatmap_native"], r1["brain_mask_native"], compute_spearman=True
    )
    assert cls_corr["pearson_r"] is not None and cls_corr["pearson_r"] < 0.99
    disp = compute_peak_displacement_mm_v2(r1["heatmap_native"], r_rc["heatmap_native"], (1.0, 1.0, 1.0))
    assert disp["peak_displacement_mm"] >= 0.0

    # Spatial descriptors and overlay rendering smoke check
    t1c_nat = np.asarray(nib.load(str(case_paths["t1c"])).dataobj, dtype=np.float32)
    t2f_nat = np.asarray(nib.load(str(case_paths["t2f"])).dataobj, dtype=np.float32)
    fake_pred = np.zeros_like(r1["heatmap_native"], dtype=np.uint8)
    fake_pred[r1["heatmap_native"] > 0.5] = 3
    sbr = compute_signal_background_ratio_v2(r1["heatmap_native"], fake_pred == 3, r1["brain_mask_native"])
    conc = compute_concentration_ratio_v2(r1["heatmap_native"], fake_pred == 3, r1["brain_mask_native"])
    assert sbr is not None and sbr > 1.0
    assert conc is not None and 0.0 < conc <= 1.0

    ov_png = save_native_gradcam_overlay_png_v2(
        t1c_native=t1c_nat,
        t2f_native=t2f_nat,
        pred_native=fake_pred,
        heatmap_native=r1["heatmap_native"],
        case_id="BraTS-SYN-00001-101",
        target_class=3,
        status="ok",
        target_layer_name=DEFAULT_TARGET_LAYER_V2,
        metrics_note="unit test",
        output_path=tmp_path / "overlay.png",
    )
    assert ov_png.is_file() and ov_png.stat().st_size > 1000


def test_absent_target_and_uninformative_guard_and_weight_immutability() -> None:
    model = _build_smoke_model(seed=31)
    # Give the model mixed .training and requires_grad states to verify exact restoration
    orig_hash = _param_sha256(model)
    model.model[0].train(True)
    for idx, p in enumerate(model.parameters()):
        p.requires_grad_(idx % 2 == 0)
    orig_modes = {n: bool(m.training) for n, m in model.named_modules()}
    orig_req = {n: bool(p.requires_grad) for n, p in model.named_parameters()}

    img_pp = np.random.default_rng(0).normal(size=(4, 32, 32, 32)).astype(np.float32)
    fg_pp = np.ones((32, 32, 32), dtype=bool)
    sw_cfg = SlidingWindowConfigV2(roi_size=(32, 32, 32), overlap=0.5)

    # 1. Strict absent-target policy
    empty_pred = np.zeros((32, 32, 32), dtype=np.uint8)
    res_abs = compute_gradcam_for_preprocessed_volume_v2(
        model,
        img_pp,
        fg_pp,
        target_class=1,
        config=GradCAMConfigV2(target_layer_name=DEFAULT_TARGET_LAYER_V2, sw_config=sw_cfg),
        pred_labels_pp=empty_pred,
    )
    assert res_abs["status"] == "target_absent"
    assert res_abs["n_support_voxels"] == 0
    assert float(np.max(res_abs["heatmap_pp"])) == 0.0
    assert "0 predicted voxels" in res_abs["status_reason"]

    # 2. Uninformative-map guard (trigger via high min_raw_max threshold)
    nonempty_sup = np.zeros((32, 32, 32), dtype=bool)
    nonempty_sup[8:16, 8:16, 8:16] = True
    res_uninf = compute_gradcam_for_preprocessed_volume_v2(
        model,
        img_pp,
        fg_pp,
        target_class=2,
        config=GradCAMConfigV2(
            target_layer_name=DEFAULT_TARGET_LAYER_V2, sw_config=sw_cfg, min_raw_max=1e9
        ),
        fixed_target_support_pp=nonempty_sup,
    )
    assert res_uninf["status"] == "uninformative"
    assert float(np.max(res_uninf["heatmap_pp"])) == 0.0
    assert "amplifying noise" in res_uninf["status_reason"]

    # 3. Verify strict weight immutability, exact mode/requires_grad restoration, and 0 leftover hooks
    assert _param_sha256(model) == orig_hash
    for n, m in model.named_modules():
        assert bool(m.training) == orig_modes[n]
        assert len(m._forward_hooks) == 0
        assert len(m._backward_hooks) == 0
        assert len(m._backward_pre_hooks) == 0
    for n, p in model.named_parameters():
        assert bool(p.requires_grad) == orig_req[n]
        assert p.grad is None


def test_parameter_randomization_and_deletion_with_fixed_support() -> None:
    model = _build_smoke_model(seed=41)
    orig_hash = _param_sha256(model)

    rng = np.random.default_rng(123)
    img_pp = rng.normal(size=(4, 32, 32, 32)).astype(np.float32)
    fg_pp = np.zeros((32, 32, 32), dtype=bool)
    fg_pp[2:30, 2:30, 2:30] = True
    fixed_sup = np.zeros((32, 32, 32), dtype=bool)
    fixed_sup[10:18, 10:18, 10:18] = True

    sw_cfg = SlidingWindowConfigV2(roi_size=(32, 32, 32), overlap=0.5)
    gc_cfg = GradCAMConfigV2(target_layer_name=DEFAULT_TARGET_LAYER_V2, sw_config=sw_cfg)

    base_res = compute_gradcam_for_preprocessed_volume_v2(
        model, img_pp, fg_pp, target_class=3, config=gc_cfg, fixed_target_support_pp=fixed_sup
    )
    assert base_res["status"] == "ok"

    # Adebayo cascading randomization with fixed seed & fixed support
    rand_top, top_names = build_cascading_randomized_model_v2(
        model, level="top_decoder_cascade", seed=ADEBAYO_RANDOMIZATION_SEED_V2
    )
    rand_full, full_names = build_cascading_randomized_model_v2(
        model, level="full_model_cascade", seed=ADEBAYO_RANDOMIZATION_SEED_V2
    )
    assert len(full_names) > len(top_names) >= 2
    assert _param_sha256(model) == orig_hash  # original trained model untouched

    rand_res = compute_gradcam_for_preprocessed_volume_v2(
        rand_full, img_pp, fg_pp, target_class=3, config=gc_cfg, fixed_target_support_pp=fixed_sup
    )
    if rand_res["status"] == "ok":
        corr = compute_map_correlations_v2(
            base_res["heatmap_pp"], rand_res["heatmap_pp"], fg_pp, compute_spearman=True
        )
        assert corr["pearson_r"] is None or abs(corr["pearson_r"]) < 0.99

    # Perturbation deletion sensitivity with 3-seed random baseline on fixed support
    del_res = run_perturbation_deletion_check_v2(
        model,
        img_pp,
        base_res["heatmap_pp"],
        target_class=3,
        fixed_support_pp=fixed_sup,
        active_brain_fg_pp=fg_pp & base_res["active_window_mask_pp"],
        active_windows=base_res["active_windows"],
        sw_config=sw_cfg,
        fractions=(0.10, 0.30),
        random_seeds=RANDOM_DELETION_SEEDS_V2,
        device=torch.device("cpu"),
    )
    assert del_res["random_seeds"] == list(RANDOM_DELETION_SEEDS_V2)
    assert len(del_res["random_baseline_by_seed"]) == 3
    assert np.isfinite(del_res["gradcam"]["aopc_prob"])
    assert np.isfinite(del_res["random_baseline_summary"]["aopc_prob_mean"])
    assert np.isfinite(del_res["delta_aopc_prob"])
    assert _param_sha256(model) == orig_hash
