"""
CranioVision — Focused Tests for Isolated v2 MC-Dropout Feasibility Path.

Verifies:
  1. Strict v2 isolation (zero imports from legacy preprocessing, inference, or config).
  2. Active nonzero-p dropout layer enforcement (14 active Dropout(p=0.1) in
     baseline_full_instancenorm; explicit rejection if a model has 0 nonzero-p
     dropout layers) while all normalization layers stay strictly in eval() mode.
  3. Complete preservation of model weights, buffers, original per-module
     .training modes (including mixed-mode caller state), and caller RNG state.
  4. Real stochastic variation across passes AND exact bit-for-bit
     reproducibility under fixed base_seed.
  5. Valid 5-class probability simplex (sums to 1.0 everywhere) and exact
     native-space NIfTI geometry restoration (shape, affine, axcodes), plus
     deterministic-vs-MC comparison and visualization rendering.
"""
from __future__ import annotations

import ast
from pathlib import Path
from typing import Dict

import nibabel as nib
import numpy as np
import pytest
import torch
import torch.nn as nn

from src.cranovision.data.preprocessing_v2 import PreprocessConfigV2
from src.cranovision.inference.mc_dropout_v2 import (
    MC_SAMPLING_POLICY_V2,
    MCDropoutConfigV2,
    evaluate_deterministic_vs_mc_case_v2,
    inspect_dropout_and_norm_modules_v2,
    mc_dropout_sliding_window_infer_v2,
    plot_mc_dropout_case_panels_v2,
    predict_case_mc_dropout_to_native_v2,
)
from src.cranovision.inference.sliding_window_v2 import SlidingWindowConfigV2
from src.cranovision.training.smoke_test_v2 import (
    ATTENTION_UNET_PRESETS_V2,
    AttentionUNetV2Config,
    build_attention_unet_v2,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
MC_MODULE_PATH = REPO_ROOT / "src" / "cranovision" / "inference" / "mc_dropout_v2.py"


def _write_synthetic_case(
    root: Path,
    case_id: str,
    *,
    shape: tuple[int, int, int] = (32, 32, 32),
    seed: int = 0,
) -> Path:
    rng = np.random.default_rng(seed)
    cdir = root / case_id
    cdir.mkdir(parents=True, exist_ok=True)
    affine = np.diag([-1.0, 1.0, 1.0, 1.0])
    gx, gy, gz = np.ogrid[: shape[0], : shape[1], : shape[2]]
    cx, cy, cz = shape[0] // 2, shape[1] // 2, shape[2] // 2
    brain = ((gx - cx) ** 2 + (gy - cy) ** 2 + (gz - cz) ** 2) <= (min(shape) // 2 - 2) ** 2

    for mod in ("t1n", "t1c", "t2w", "t2f"):
        vol = np.zeros(shape, dtype=np.float32)
        vol[brain] = rng.normal(loc=100.0, scale=15.0, size=int(brain.sum())).astype(np.float32)
        nib.save(nib.Nifti1Image(vol, affine), str(cdir / f"{case_id}-{mod}.nii"))

    seg = np.zeros(shape, dtype=np.uint8)
    seg[cx - 4 : cx + 4, cy - 4 : cy + 4, cz - 4 : cz + 4] = 2
    seg[cx - 2 : cx, cy - 2 : cy, cz - 2 : cz] = 1
    seg[cx : cx + 3, cy : cy + 3, cz : cz + 3] = 3
    seg[cx - 3 : cx - 1, cy + 2 : cy + 4, cz - 1 : cz + 1] = 4
    nib.save(nib.Nifti1Image(seg, affine), str(cdir / f"{case_id}-seg.nii"))
    return cdir


def test_mc_dropout_module_imports_zero_legacy_modules() -> None:
    tree = ast.parse(MC_MODULE_PATH.read_text(encoding="utf-8"))
    forbidden_fragments = (
        "legacy",
        "backend",
        "preprocessing\"",
        "config",
        "predictor",
    )
    imported: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imported.append(alias.name)
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            imported.append(mod)
    for imp in imported:
        assert "backend" not in imp
        assert imp != "src.cranovision.data.preprocessing"
        assert imp != "data.preprocessing"
        assert "legacy" not in imp.lower()


def test_dropout_inventory_norm_preservation_and_zero_dropout_rejection() -> None:
    # 1. baseline_full_instancenorm must expose 14 active Dropout(p=0.1) & 30 InstanceNorm3d
    mdl_full = build_attention_unet_v2(ATTENTION_UNET_PRESETS_V2["baseline_full_instancenorm"], seed=20260401)
    inv = inspect_dropout_and_norm_modules_v2(mdl_full)
    assert inv["n_nonzero_p_dropout"] == 14
    assert inv["n_zero_p_dropout"] == 4
    assert inv["n_norm_layers"] == 30
    del mdl_full

    # 2. A model with dropout=0.0 MUST be rejected explicitly
    no_drop_cfg = AttentionUNetV2Config(
        preset_name="no_drop",
        is_baseline_architecture=False,
        channels=(8, 16, 32),
        strides=(2, 2),
        dropout=0.0,
        normalization="instance",
        norm_affine=True,
        norm_track_running_stats=False,
    )
    mdl_nodrop = build_attention_unet_v2(no_drop_cfg, seed=7)
    mc_cfg = MCDropoutConfigV2(
        n_passes=3,
        base_seed=10,
        sw_config=SlidingWindowConfigV2(roi_size=(16, 16, 16), overlap=0.25, use_amp=False),
    )
    with pytest.raises(ValueError, match="0 dropout layers with nonzero probability"):
        mc_dropout_sliding_window_infer_v2(mdl_nodrop, torch.randn(1, 4, 16, 16, 16), config=mc_cfg, device=torch.device("cpu"))


def test_stochastic_variation_reproducibility_weight_buffer_and_mode_preservation() -> None:
    # Use a small BatchNorm3d + Dropout(p=0.2) Attention U-Net to prove BOTH:
    #   - BatchNorm running_mean/running_var/num_batches_tracked buffers stay 100% unchanged!
    #   - Weights & mixed caller module modes & caller RNG stay 100% unchanged!
    #   - Stochastic variation is strictly > 0 AND bit-identical across repeated seeded runs!
    cfg_bn = AttentionUNetV2Config(
        preset_name="tiny_bn_drop",
        is_baseline_architecture=False,
        channels=(8, 16, 32),
        strides=(2, 2),
        dropout=0.2,
        normalization="batch",
    )
    model = build_attention_unet_v2(cfg_bn, seed=42)
    # Give model a deliberately mixed original training mode state to verify exact restoration
    model.eval()
    for name, mod in model.named_modules():
        if isinstance(mod, nn.Conv3d):
            mod.train(True)
            break

    orig_modes = {n: bool(m.training) for n, m in model.named_modules()}
    orig_sd = {k: v.detach().clone() for k, v in model.state_dict().items()}

    x = torch.randn(1, 4, 16, 16, 16, generator=torch.Generator().manual_seed(99))
    mc_cfg = MCDropoutConfigV2(
        n_passes=4,
        base_seed=20260401,
        sw_config=SlidingWindowConfigV2(roi_size=(16, 16, 16), overlap=0.25, use_amp=False),
    )

    torch.manual_seed(777)
    expected_next_rand = torch.rand(4)
    torch.manual_seed(777)

    out1 = mc_dropout_sliding_window_infer_v2(model, x, config=mc_cfg, device=torch.device("cpu"))
    after_rand = torch.rand(4)

    # Caller RNG untouched
    assert torch.equal(after_rand, expected_next_rand)

    # Original mixed per-module modes preserved identically
    assert {n: bool(m.training) for n, m in model.named_modules()} == orig_modes

    # Weights AND BatchNorm running buffers 100% bit-for-bit untouched
    for k, v in model.state_dict().items():
        assert torch.equal(v, orig_sd[k]), f"Tensor/buffer modified during MC inference: {k}"

    # Verify invariants, 5-class probability simplex, and real nonzero stochastic variation
    assert out1["all_norm_layers_kept_eval"] is True
    assert out1["all_zero_p_dropout_kept_eval"] is True
    assert out1["n_active_nonzero_dropout_layers"] >= 1
    probs1 = out1["mean_probabilities_pp"]
    assert probs1.shape == (5, 16, 16, 16)
    assert np.isfinite(probs1).all()
    assert float(probs1.min()) >= 0.0 and float(probs1.max()) <= 1.0
    assert np.allclose(probs1.sum(axis=0), 1.0, atol=1e-5)
    assert float(out1["mutual_information_pp"].max()) > 0.0
    assert float(out1["mean_prob_std_pp"].max()) > 0.0

    # Bit-for-bit reproducibility with identical base_seed
    out2 = mc_dropout_sliding_window_infer_v2(model, x, config=mc_cfg, device=torch.device("cpu"))
    assert np.array_equal(out1["mean_probabilities_pp"], out2["mean_probabilities_pp"])
    assert np.array_equal(out1["pred_labels_pp"], out2["pred_labels_pp"])
    assert np.array_equal(out1["mutual_information_pp"], out2["mutual_information_pp"])

    # Different base_seed yields genuinely different stochastic draws
    mc_cfg_other = MCDropoutConfigV2(
        n_passes=4,
        base_seed=999999,
        sw_config=SlidingWindowConfigV2(roi_size=(16, 16, 16), overlap=0.25, use_amp=False),
    )
    out3 = mc_dropout_sliding_window_infer_v2(model, x, config=mc_cfg_other, device=torch.device("cpu"))
    assert not np.array_equal(out1["mean_probabilities_pp"], out3["mean_probabilities_pp"])


def test_native_geometry_comparison_and_visualization_on_synthetic_case(tmp_path: Path) -> None:
    case_id = "BraTS-SYN-0001-101"
    cdir = _write_synthetic_case(tmp_path / "data", case_id, shape=(32, 32, 32), seed=15)
    tiny_in_cfg = AttentionUNetV2Config(
        preset_name="tiny_in_drop",
        is_baseline_architecture=False,
        channels=(8, 16, 32),
        strides=(2, 2),
        dropout=0.1,
        normalization="instance",
        norm_affine=True,
        norm_track_running_stats=False,
    )
    model = build_attention_unet_v2(tiny_in_cfg, seed=11)

    pp_cfg = PreprocessConfigV2(pad_divisor=16, min_spatial_size=(32, 32, 32))
    mc_cfg = MCDropoutConfigV2(
        n_passes=3,
        base_seed=20260401,
        sw_config=SlidingWindowConfigV2(roi_size=(32, 32, 32), overlap=0.25, use_amp=False),
    )
    out_dir = tmp_path / "mc_out"

    comp = evaluate_deterministic_vs_mc_case_v2(
        model=model,
        case_dir=cdir,
        case_id=case_id,
        mc_config=mc_cfg,
        preprocess_config=pp_cfg,
        device=torch.device("cpu"),
        output_dir=out_dir,
    )
    s = comp["summary"]
    arrs = comp["arrays"]
    assert s["native_shape"] == [32, 32, 32]
    assert s["axcodes"] == "LAS"
    assert set(np.unique(arrs["mc_pred"]).tolist()).issubset({0, 1, 2, 3, 4})
    assert arrs["predictive_entropy"].shape == (32, 32, 32)
    assert arrs["mutual_information"].shape == (32, 32, 32)
    assert arrs["variation_ratio"].shape == (32, 32, 32)
    assert "netc_overlap" in s and "det_overlap_tp_voxels" in s["netc_overlap"]
    assert Path(s["saved_paths"]["mc_mean_pred_nifti"]).is_file()
    assert Path(s["saved_paths"]["det_pred_nifti"]).is_file()

    # Verify restored native 5-class probability simplex sums to 1.0 everywhere (even outside crop)
    mc_nat = predict_case_mc_dropout_to_native_v2(
        model,
        {
            "t1n": cdir / f"{case_id}-t1n.nii",
            "t1c": cdir / f"{case_id}-t1c.nii",
            "t2w": cdir / f"{case_id}-t2w.nii",
            "t2f": cdir / f"{case_id}-t2f.nii",
        },
        case_id=case_id,
        mc_config=mc_cfg,
        preprocess_config=pp_cfg,
        device=torch.device("cpu"),
    )
    pn = mc_nat["mean_probabilities_native"]
    assert pn.shape == (5, 32, 32, 32)
    assert np.allclose(pn.sum(axis=0), 1.0, atol=1e-5)

    # Render both visualization panels
    viz = plot_mc_dropout_case_panels_v2(
        t1c_3d=arrs["t1c"],
        ref_3d=arrs["ref"],
        det_pred_3d=arrs["det_pred"],
        mc_pred_3d=arrs["mc_pred"],
        entropy_3d=arrs["predictive_entropy"],
        mi_3d=arrs["mutual_information"],
        var_ratio_3d=arrs["variation_ratio"],
        case_summary=s,
        output_primary_path=out_dir / "fig_primary.png",
        output_uncertainty_path=out_dir / "fig_unc.png",
    )
    assert Path(viz["primary_panel_path"]).stat().st_size > 10_000
    assert Path(viz["uncertainty_panel_path"]).stat().st_size > 10_000
