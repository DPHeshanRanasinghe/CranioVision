"""
CranioVision — Fast Unit & Synthetic Tests for Corrected 5-Class nnU-Net v2
Grad-CAM and Feasibility Analysis Helpers.

Uses a compact 3-stage ``PlainConvUNet`` (exact nnU-Net v2 architecture class:
``Conv3d -> InstanceNorm3d(affine=True) -> LeakyReLU(inplace=True)``) on small
32^3–40^3 synthetic volumes so the entire suite executes in seconds on CPU:
  1. Strict v2 isolation (zero imports from legacy transforms/grad_cam/predict/config/backend).
  2. Explicit target-layer resolution and dry-run audit exposing InstanceNorm3d
     GAP gradient collapse on pre-IN ``.convs.1.conv`` vs. post-IN decoder stage.
  3. Downstream-only ``autograd.grad`` vs. full ``score.backward()`` numerical parity.
  4. nnU-Net ``NibabelIOWithReorient`` + ``transpose_forward`` + ``bbox_used_for_cropping``
     mask alignment and ``restore_float_volume_to_native_nnunet_v2`` round-trip on a
     non-RAS (``LAS``) synthetic 4-modality NIfTI case (exact shape, affine, axcodes,
     and ``outside_brain_mass == 0.0``).
  5. Strict ``target_absent`` and ``uninformative`` guards.
  6. Exact CPU repeatability (Run 1 vs. Run 2), target-class sensitivity, and
     strict weight/mode/requires_grad/hook immutability.
  7. Adebayo cascading randomization and 3-seed perturbation deletion holding
     original ``fixed_target_support_pp`` strictly fixed.
  8. Automated C1–C8 gate verdict logic (PASS -> CONDITIONAL GO; any FAIL -> NO-GO).
"""
from __future__ import annotations

import ast
import copy
import hashlib
from pathlib import Path

import nibabel as nib
import numpy as np
import pytest
import torch
import torch.nn as nn
from dynamic_network_architectures.architectures.unet import PlainConvUNet
from nnunetv2.imageio.nibabel_reader_writer import NibabelIOWithReorient
from nnunetv2.preprocessing.cropping.cropping import crop_to_nonzero

from src.cranovision.analysis.gradcam_feasibility_v2 import (
    ADEBAYO_RANDOMIZATION_SEED_V2,
    RANDOM_DELETION_SEEDS_V2,
    compute_map_correlations_v2,
)
from src.cranovision.analysis.gradcam_nnunet_feasibility_v2 import (
    build_cascading_randomized_nnunet_v2,
    evaluate_c1_to_c8_criteria_nnunet_v2,
    run_perturbation_deletion_check_nnunet_v2,
)
from src.cranovision.inference.gradcam_nnunet_v2 import (
    NNUNetGradCAMConfigV2,
    _compute_patch_gradcam_nnunet_v2,
    align_native_mask_to_nnunet_pp_v2,
    compute_gradcam_for_preprocessed_volume_nnunet_v2,
    dry_run_nnunet_target_layers_v2,
    restore_float_volume_to_native_nnunet_v2,
)
from src.cranovision.inference.gradcam_v2 import (
    resolve_target_layer_v2,
    validate_target_class_v2,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
GRADCAM_NNUNET_PATH = REPO_ROOT / "src" / "cranovision" / "inference" / "gradcam_nnunet_v2.py"
FEASIBILITY_NNUNET_PATH = (
    REPO_ROOT / "src" / "cranovision" / "analysis" / "gradcam_nnunet_feasibility_v2.py"
)


def _param_sha256(model: nn.Module) -> str:
    return hashlib.sha256(
        b"".join(p.detach().cpu().numpy().tobytes() for p in model.parameters())
    ).hexdigest()


def _build_tiny_plain_conv_unet(seed: int = 20260511) -> PlainConvUNet:
    """Compact 3-stage PlainConvUNet mirroring nnU-Net v2's exact block structure."""
    torch.manual_seed(seed)
    net = PlainConvUNet(
        input_channels=4,
        n_stages=3,
        features_per_stage=[8, 16, 32],
        conv_op=nn.Conv3d,
        kernel_sizes=[[3, 3, 3], [3, 3, 3], [3, 3, 3]],
        strides=[[1, 1, 1], [2, 2, 2], [2, 2, 2]],
        n_conv_per_stage=[2, 2, 2],
        num_classes=5,
        n_conv_per_stage_decoder=[2, 2],
        conv_bias=True,
        norm_op=nn.InstanceNorm3d,
        norm_op_kwargs={"eps": 1e-5, "affine": True},
        dropout_op=None,
        dropout_op_kwargs=None,
        nonlin=nn.LeakyReLU,
        nonlin_kwargs={"inplace": True},
        deep_supervision=False,
    )
    net.eval()
    return net


def _make_synthetic_las_case(
    root: Path,
    case_id: str = "BraTS-SYN-NNU-001",
    shape: tuple[int, int, int] = (40, 44, 36),
    seed: int = 19,
) -> tuple[dict[str, Path], Path, np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    cdir = root / case_id
    cdir.mkdir(parents=True, exist_ok=True)
    # BraTS-like LAS affine (-1, +1, +1) to test NibabelIOWithReorient round-trip
    affine = np.array(
        [
            [-1.0, 0.0, 0.0, 20.0],
            [0.0, 1.0, 0.0, -22.0],
            [0.0, 0.0, 1.0, -18.0],
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    gx, gy, gz = np.ogrid[: shape[0], : shape[1], : shape[2]]
    cx, cy, cz = shape[0] // 2, shape[1] // 2, shape[2] // 2
    brain = ((gx - cx) ** 2 + (gy - cy) ** 2 + (gz - cz) ** 2) <= 13 ** 2

    paths: dict[str, Path] = {}
    for c_idx, mod in enumerate(("t1n", "t1c", "t2w", "t2f")):
        vol = np.zeros(shape, dtype=np.float32)
        vol[brain] = rng.normal(loc=100.0 + 15.0 * c_idx, scale=12.0, size=int(brain.sum())).astype(np.float32)
        vol[cx - 6 : cx - 1, cy - 5 : cy, cz - 3 : cz + 3] += 80.0 * (1.0 if mod == "t1c" else 0.15)
        vol[cx + 1 : cx + 6, cy + 1 : cy + 6, cz - 3 : cz + 3] += 85.0 * (1.0 if mod == "t2f" else 0.15)
        fpath = cdir / f"{case_id}-{mod}.nii"
        nib.save(nib.Nifti1Image(vol, affine), str(fpath))
        paths[mod] = fpath

    pred = np.zeros(shape, dtype=np.uint8)
    pred[cx - 6 : cx - 1, cy - 5 : cy, cz - 3 : cz + 3] = 3  # ET
    pred[cx + 1 : cx + 6, cy + 1 : cy + 6, cz - 3 : cz + 3] = 4  # RC
    pred[~brain] = 0
    pred_path = root / f"{case_id}_pred.nii"
    nib.save(nib.Nifti1Image(pred, affine), str(pred_path))
    return paths, pred_path, affine, brain, pred


def test_strict_v2_isolation_no_legacy_imports() -> None:
    forbidden = {"grad_cam", "transforms", "predict", "config", "backend"}
    for path in (GRADCAM_NNUNET_PATH, FEASIBILITY_NNUNET_PATH):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert not (set(alias.name.split(".")) & forbidden), (
                        f"{path.name} imports forbidden module {alias.name}"
                    )
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                assert not (set(mod.split(".")) & forbidden), (
                    f"{path.name} imports from forbidden module {mod}"
                )


def test_target_layer_resolution_and_dry_run_instancenorm_collapse() -> None:
    for cls in (1, 2, 3, 4):
        assert validate_target_class_v2(cls) == cls
    with pytest.raises(ValueError):
        validate_target_class_v2(0)

    net = _build_tiny_plain_conv_unet(seed=7)
    # 3-stage PlainConvUNet has decoder.stages.0 (half-res) and decoder.stages.1 (full-res)
    assert isinstance(resolve_target_layer_v2(net, "decoder.stages.1"), nn.Module)
    with pytest.raises(KeyError):
        resolve_target_layer_v2(net, "decoder.stages.99")

    rng = np.random.default_rng(7)
    patch = torch.from_numpy(rng.normal(size=(1, 4, 32, 32, 32)).astype(np.float32))
    fg = np.ones((32, 32, 32), dtype=bool)
    pred = np.zeros((32, 32, 32), dtype=np.uint8)
    pred[4:12, 4:12, 4:12] = 1
    pred[12:20, 4:12, 4:12] = 2
    pred[4:12, 12:20, 4:12] = 3
    pred[12:20, 12:20, 4:12] = 4

    report = dry_run_nnunet_target_layers_v2(
        net,
        input_patch=patch,
        pred_patch=pred,
        fg_patch=fg,
        candidate_layers=(
            "decoder.stages.1",
            "decoder.stages.1.convs.1.conv",
            "decoder.stages.0",
            "decoder.stages.0.convs.1.conv",
        ),
        post_in_multiclass_layers=("decoder.stages.1",),
        primary_class=2,
        multiclass_targets=(3, 1, 2, 4),
    )
    by_name = {c["layer_name"]: c for c in report["candidates"]}
    assert by_name["decoder.stages.1"]["activation_shape"] == [1, 8, 32, 32, 32]
    assert by_name["decoder.stages.1"]["activations_finite"] is True
    assert by_name["decoder.stages.1"]["gradients_finite"] is True
    assert by_name["decoder.stages.1"]["instancenorm_gap_collapsed"] is False
    assert by_name["decoder.stages.1"]["passes_uninformative_guard"] is True

    # Pre-InstanceNorm Conv3d layers MUST exhibit mathematical zero-mean GAP gradient collapse
    assert by_name["decoder.stages.1.convs.1.conv"]["instancenorm_gap_collapsed"] is True
    assert by_name["decoder.stages.0.convs.1.conv"]["instancenorm_gap_collapsed"] is True
    assert len(report["multiclass_focal_check"]) == 4


def test_downstream_only_grad_matches_full_backward_on_plain_conv_unet() -> None:
    net = _build_tiny_plain_conv_unet(seed=13)
    patch = torch.randn(1, 4, 32, 32, 32)
    mask = torch.zeros((32, 32, 32), dtype=torch.bool)
    mask[8:18, 8:18, 8:18] = True

    for lname in ("decoder.stages.1", "decoder.stages.0"):
        layer = resolve_target_layer_v2(net, lname)
        res_down = _compute_patch_gradcam_nnunet_v2(
            net, patch, layer, 3, mask, use_downstream_only_grad=True, use_amp=False
        )
        res_full = _compute_patch_gradcam_nnunet_v2(
            net, patch, layer, 3, mask, use_downstream_only_grad=False, use_amp=False
        )
        diff = float(np.max(np.abs(res_down["cam_patch_raw"] - res_full["cam_patch_raw"])))
        assert diff <= 1e-6, f"{lname}: downstream vs full backward diff={diff}"


def test_nnunet_alignment_and_native_restoration_roundtrip_las(tmp_path: Path) -> None:
    """
    Verify exact round-trip of NibabelIOWithReorient + transpose_forward +
    bbox_used_for_cropping -> restore_float_volume_to_native_nnunet_v2 on a LAS volume.
    """
    paths, pred_path, affine, brain, pred_native = _make_synthetic_las_case(tmp_path)
    reader = NibabelIOWithReorient()
    data_raw, props = reader.read_images([str(paths[m]) for m in ("t1n", "t1c", "t2w", "t2f")])
    pred_raw, _ = reader.read_seg(str(pred_path))

    # Exercise non-trivial axis permutation [2, 0, 1] -> backward [1, 2, 0]
    tf = [2, 0, 1]
    tb = [1, 2, 0]
    data_t = data_raw.transpose([0, *[i + 1 for i in tf]])
    props_pp = copy.deepcopy(props)
    props_pp["shape_before_cropping"] = data_t.shape[1:]
    data_cropped, _, bbox = crop_to_nonzero(data_t, None)
    props_pp["bbox_used_for_cropping"] = bbox
    props_pp["shape_after_cropping_and_before_resampling"] = data_cropped.shape[1:]

    pred_pp = align_native_mask_to_nnunet_pp_v2(
        pred_raw,
        props_pp,
        transpose_forward=tf,
        target_shape_pp=tuple(int(s) for s in data_cropped.shape[1:]),
    )
    assert int(np.count_nonzero(pred_pp == 3)) == int(np.count_nonzero(pred_native == 3))
    assert int(np.count_nonzero(pred_pp == 4)) == int(np.count_nonzero(pred_native == 4))

    # Create a continuous [0, 1] synthetic map encoding ET=0.8 and RC=0.4 in pp space
    hm_pp = np.zeros(pred_pp.shape, dtype=np.float32)
    hm_pp[pred_pp == 3] = 0.8
    hm_pp[pred_pp == 4] = 0.4

    ref_hdr = nib.load(str(paths["t1n"])).header
    out_nii = tmp_path / "restored_las.nii.gz"
    rest = restore_float_volume_to_native_nnunet_v2(
        hm_pp,
        props_pp,
        transpose_backward=tb,
        native_shape=pred_native.shape,
        native_affine=affine,
        reference_header=ref_hdr,
        clip_range=(0.0, 1.0),
        brain_mask_native=brain,
        save_nifti_path=out_nii,
    )
    geom = rest["geometry_verified"]
    hm_nat = rest["heatmap_native"]
    assert out_nii.is_file()
    assert geom["matches_native_shape"] is True
    assert geom["native_axcodes"] == "LAS"
    assert geom["matches_native_axcodes"] is True
    assert geom["affine_max_diff"] <= 1e-5
    assert geom["outside_brain_mass"] == 0.0
    assert geom["all_finite"] is True
    # Exact voxel-wise match back to native ET and RC coordinates!
    assert np.allclose(hm_nat[pred_native == 3], 0.8, atol=1e-6)
    assert np.allclose(hm_nat[pred_native == 4], 0.4, atol=1e-6)
    assert float(np.max(hm_nat[pred_native == 0])) == 0.0


def test_absent_uninformative_repeatability_class_sensitivity_and_immutability() -> None:
    net = _build_tiny_plain_conv_unet(seed=31)
    orig_hash = _param_sha256(net)
    # Set mixed modes & requires_grad to verify exact restoration
    net.encoder.train(True)
    for idx, p in enumerate(net.parameters()):
        p.requires_grad_(idx % 2 == 0)
    orig_modes = {n: bool(m.training) for n, m in net.named_modules()}
    orig_req = {n: bool(p.requires_grad) for n, p in net.named_parameters()}

    rng = np.random.default_rng(5)
    img_pp = rng.normal(size=(4, 36, 36, 32)).astype(np.float32)
    fg_pp = np.zeros((36, 36, 32), dtype=bool)
    fg_pp[2:34, 2:34, 2:30] = True
    pred_pp = np.zeros((36, 36, 32), dtype=np.uint8)
    pred_pp[6:14, 6:14, 6:14] = 3  # ET
    pred_pp[20:28, 20:28, 16:24] = 4  # RC

    cfg = NNUNetGradCAMConfigV2(
        target_layer_name="decoder.stages.1",
        patch_size=(32, 32, 32),
        tile_step_size=0.5,
    )

    # 1. Absent target (class 1 = NETC has 0 voxels)
    r_abs = compute_gradcam_for_preprocessed_volume_nnunet_v2(
        net, img_pp, fg_pp, target_class=1, config=cfg, pred_labels_pp=pred_pp
    )
    assert r_abs["status"] == "target_absent"
    assert r_abs["n_support_voxels"] == 0
    assert float(np.max(r_abs["heatmap_pp"])) == 0.0
    assert "0 voxels" in r_abs["status_reason"]

    # 2. Uninformative guard (forced via high min_raw_max)
    cfg_uninf = NNUNetGradCAMConfigV2(
        target_layer_name="decoder.stages.1",
        patch_size=(32, 32, 32),
        min_raw_max=1e9,
    )
    r_uninf = compute_gradcam_for_preprocessed_volume_nnunet_v2(
        net, img_pp, fg_pp, target_class=3, config=cfg_uninf, pred_labels_pp=pred_pp
    )
    assert r_uninf["status"] == "uninformative"
    assert float(np.max(r_uninf["heatmap_pp"])) == 0.0

    # 3. Repeatability (Run 1 vs Run 2) and class sensitivity (ET vs RC)
    r_et1 = compute_gradcam_for_preprocessed_volume_nnunet_v2(
        net, img_pp, fg_pp, target_class=3, config=cfg, pred_labels_pp=pred_pp
    )
    r_et2 = compute_gradcam_for_preprocessed_volume_nnunet_v2(
        net, img_pp, fg_pp, target_class=3, config=cfg, pred_labels_pp=pred_pp
    )
    r_rc = compute_gradcam_for_preprocessed_volume_nnunet_v2(
        net, img_pp, fg_pp, target_class=4, config=cfg, pred_labels_pp=pred_pp
    )
    assert r_et1["status"] == "ok" and r_et2["status"] == "ok" and r_rc["status"] == "ok"
    assert float(np.max(np.abs(r_et1["heatmap_pp"] - r_et2["heatmap_pp"]))) == 0.0
    pair_corr = compute_map_correlations_v2(
        r_et1["heatmap_pp"], r_rc["heatmap_pp"], fg_pp, compute_spearman=True
    )
    assert pair_corr["pearson_r"] is not None and pair_corr["pearson_r"] < 0.99

    # 4. Strict immutability: weights, modes, requires_grad, hooks, .grad
    assert _param_sha256(net) == orig_hash
    for n, m in net.named_modules():
        assert bool(m.training) == orig_modes[n]
        assert len(m._forward_hooks) == 0
        assert len(m._backward_hooks) == 0
        assert len(m._backward_pre_hooks) == 0
    for n, p in net.named_parameters():
        assert bool(p.requires_grad) == orig_req[n]
        assert p.grad is None


def test_parameter_randomization_and_deletion_with_fixed_support() -> None:
    net = _build_tiny_plain_conv_unet(seed=41)
    orig_hash = _param_sha256(net)

    rng = np.random.default_rng(123)
    img_pp = rng.normal(size=(4, 32, 32, 32)).astype(np.float32)
    fg_pp = np.zeros((32, 32, 32), dtype=bool)
    fg_pp[2:30, 2:30, 2:30] = True
    fixed_sup = np.zeros((32, 32, 32), dtype=bool)
    fixed_sup[10:18, 10:18, 10:18] = True

    cfg = NNUNetGradCAMConfigV2(
        target_layer_name="decoder.stages.1",
        patch_size=(32, 32, 32),
        tile_step_size=0.5,
    )
    base_res = compute_gradcam_for_preprocessed_volume_nnunet_v2(
        net, img_pp, fg_pp, target_class=3, config=cfg, fixed_target_support_pp=fixed_sup
    )
    assert base_res["status"] == "ok"

    rand_full, full_names = build_cascading_randomized_nnunet_v2(
        net, level="full_model_cascade", seed=ADEBAYO_RANDOMIZATION_SEED_V2
    )
    assert len(full_names) >= 10
    assert _param_sha256(net) == orig_hash  # trained model untouched

    rand_res = compute_gradcam_for_preprocessed_volume_nnunet_v2(
        rand_full, img_pp, fg_pp, target_class=3, config=cfg, fixed_target_support_pp=fixed_sup
    )
    if rand_res["status"] == "ok":
        corr = compute_map_correlations_v2(
            base_res["heatmap_pp"], rand_res["heatmap_pp"], fg_pp, compute_spearman=True
        )
        assert corr["pearson_r"] is None or abs(corr["pearson_r"]) < 0.99

    del_res = run_perturbation_deletion_check_nnunet_v2(
        net,
        img_pp,
        base_res["heatmap_pp"],
        target_class=3,
        fixed_support_pp=fixed_sup,
        active_brain_fg_pp=fg_pp & base_res["active_window_mask_pp"],
        active_windows=base_res["active_windows"],
        config=cfg,
        fractions=(0.10, 0.30),
        random_seeds=RANDOM_DELETION_SEEDS_V2,
        device=torch.device("cpu"),
        use_amp=False,
    )
    assert del_res["random_seeds"] == list(RANDOM_DELETION_SEEDS_V2)
    assert len(del_res["random_baseline_by_seed"]) == 3
    assert np.isfinite(del_res["gradcam"]["aopc_prob"])
    assert np.isfinite(del_res["delta_aopc_prob"])
    assert _param_sha256(net) == orig_hash


def test_c1_to_c8_gate_verdict_enforces_all_criteria() -> None:
    dry = {
        "multiclass_focal_check": [
            {
                "layer_name": "decoder.stages.4",
                "present": True,
                "activations_finite": True,
                "gradients_finite": True,
                "instancenorm_gap_collapsed": False,
                "patch_raw_max": 0.1,
                "activation_shape": [1, 32, 160, 160, 128],
            }
            for _ in range(4)
        ]
    }
    ok_geom = {
        "native_shape": [182, 218, 182],
        "matches_native_shape": True,
        "native_axcodes": "LAS",
        "matches_native_axcodes": True,
        "affine_max_diff": 0.0,
        "outside_brain_mass": 0.0,
    }
    present = [
        {
            "status": "ok",
            "raw_max": 0.5,
            "all_finite": True,
            "native_min": 0.0,
            "native_max": 1.0,
            "native_geometry": ok_geom,
            "repeatability": {"max_abs_diff": 0.0, "pearson_r": 1.0},
            "parameter_randomization": {"full_model_cascade": {"pearson_r": 0.2}},
            "deletion_sensitivity": {
                "gradcam_beats_random_prob": True,
                "gradcam_beats_random_logit": True,
                "delta_aopc_prob": 0.5,
            },
            "runtime_cpu": {"gradcam_only_cpu_seconds": 75.0},
        }
        for _ in range(12)
    ]
    absent = [
        {
            "status": "target_absent",
            "status_reason": "0 voxels",
            "n_support_voxels_pp": 0,
            "raw_max": 0.0,
            "all_finite": True,
            "native_min": 0.0,
            "native_max": 0.0,
            "native_geometry": ok_geom,
        }
        for _ in range(3)
    ]
    pairs = [
        {"pair_label": "ET_vs_RC", "pearson_r": 0.1, "peak_displacement_mm": 20.0}
        if i < 4
        else {"pair_label": "NETC_vs_SNFH", "pearson_r": 0.3, "peak_displacement_mm": 12.0}
        for i in range(11)
    ]
    cases = [{"class_sensitivity_pairs": pairs}]

    res_pass = evaluate_c1_to_c8_criteria_nnunet_v2(
        dry_report=dry,
        selected_layer="decoder.stages.4",
        all_eval_rows=present + absent,
        case_results=cases,
        weights_unchanged=True,
        hooks_clean=True,
        eval_mode_restored=True,
    )
    assert res_pass["all_criteria_passed"] is True
    assert res_pass["verdict"] == "CONDITIONAL GO"

    # Violating C8 max > 180s must flip verdict to NO-GO
    present_slow = copy.deepcopy(present)
    present_slow[0]["runtime_cpu"]["gradcam_only_cpu_seconds"] = 195.0
    res_fail = evaluate_c1_to_c8_criteria_nnunet_v2(
        dry_report=dry,
        selected_layer="decoder.stages.4",
        all_eval_rows=present_slow + absent,
        case_results=cases,
        weights_unchanged=True,
        hooks_clean=True,
        eval_mode_restored=True,
    )
    assert res_fail["all_criteria_passed"] is False
    assert res_fail["criteria"]["C8_async_cpu_practicality"]["pass"] is False
    assert res_fail["verdict"] == "NO-GO (withhold from UI)"
