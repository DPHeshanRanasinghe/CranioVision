"""
CranioVision — Focused Verification Tests for Milestone 3F:
Bounded NETC Weight-Sensitivity Experiment (ce_class_weights=(1,10,1,1,1) vs M3E (1,5,1,1,1)).
"""
from __future__ import annotations

import ast
import json
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from src.cranovision.training.losses_v2 import (
    DEFAULT_DICE_CE_LOSS_CONFIG_V2,
    DiceCELossConfigV2,
    SoftmaxDiceCELossV2,
)
from src.cranovision.training.norm_ablation_v2 import (
    M3E_DEFAULT_CE_CLASS_WEIGHTS,
    M3F_DEFAULT_CE_CLASS_WEIGHTS,
    M3F_DEFAULT_RUN_ID,
    assert_distinct_run_directories_v2,
    build_fold0_instancenorm_50ep_config_v2,
    build_fold0_m3e_ce_weighted_config_v2,
    build_fold0_m3f_cew10_config_v2,
    build_m3f_vs_m3e_comparison_v2,
    plot_m3f_vs_m3e_comparison_curves_v2,
    verify_m3f_vs_m3e_parity_v2,
)
from src.cranovision.training.pilot_train_v2 import validate_resume_compatibility_v2
from src.cranovision.training.smoke_test_v2 import ATTENTION_UNET_PRESETS_V2, build_attention_unet_v2

REPO_ROOT = Path(__file__).resolve().parents[1]
M3F_NB_PATH = REPO_ROOT / "research" / "training" / "milestone3f_fold0_instancenorm_cew10_50ep_kaggle.ipynb"
M3E_META_PATH = REPO_ROOT / "outputs" / "m3e_kaggle_recovered" / "m3e_fold0_instancenorm_cew5_50ep" / "run_metadata.json"
M3E_HIST_PATH = REPO_ROOT / "outputs" / "m3e_kaggle_recovered" / "m3e_fold0_instancenorm_cew5_50ep" / "epoch_history.json"
M3E_DIAG_PATH = REPO_ROOT / "outputs" / "m3e_kaggle_recovered" / "m3e_fold0_instancenorm_cew5_50ep" / "m3e_instancenorm_cew5_50ep_diagnostics.json"


def test_m3f_weighted_ce_10x_voxel_mean_arithmetic_and_gradients_present_and_absent() -> None:
    g = torch.Generator().manual_seed(20260401)
    base_logits = torch.randn((1, 5, 4, 4, 4), generator=g, dtype=torch.float32)
    N = 64

    loss_m3d = SoftmaxDiceCELossV2(DEFAULT_DICE_CE_LOSS_CONFIG_V2)
    loss_m3e = SoftmaxDiceCELossV2(DiceCELossConfigV2(ce_class_weights=M3E_DEFAULT_CE_CLASS_WEIGHTS))
    loss_m3f = SoftmaxDiceCELossV2(DiceCELossConfigV2(ce_class_weights=M3F_DEFAULT_CE_CLASS_WEIGHTS))
    assert loss_m3f.config.ce_class_weights == (1.0, 10.0, 1.0, 1.0, 1.0)
    assert loss_m3f.config.dice_class_weights is None

    # 1. NETC-absent target: M3F is bit-identical to M3E and M3D
    y_abs = torch.zeros((1, 1, 4, 4, 4), dtype=torch.long)
    y_abs[0, 0, 1:3, 1:3, 1:3] = 2
    y_abs[0, 0, 1, 1, 1] = 3
    y_abs[0, 0, 2, 2, 2] = 4

    ze = base_logits.clone().requires_grad_(True)
    zf = base_logits.clone().requires_grad_(True)
    ce_e = loss_m3e(ze, y_abs, return_components=True)
    ce_f = loss_m3f(zf, y_abs, return_components=True)
    assert np.isclose(float(ce_e["loss"].item()), float(ce_f["loss"].item()), atol=1e-7)
    ce_e["loss"].backward()
    ce_f["loss"].backward()
    assert torch.allclose(ze.grad, zf.grad, atol=1e-7)

    # 2. NETC-present target: exact 10x voxel-mean CE scaling (2x M3E on NETC voxels), unweighted Dice unchanged
    y_pres = y_abs.clone()
    y_pres[0, 0, 0, 0, 0:3] = 1  # 3 NETC voxels

    zd = base_logits.clone().requires_grad_(True)
    ze2 = base_logits.clone().requires_grad_(True)
    zf2 = base_logits.clone().requires_grad_(True)
    cd = loss_m3d(zd, y_pres, return_components=True)
    ce2 = loss_m3e(ze2, y_pres, return_components=True)
    cf2 = loss_m3f(zf2, y_pres, return_components=True)

    log_p = F.log_softmax(base_logits, dim=1)
    nll = -log_p.gather(1, y_pres)[:, 0]
    w10 = torch.tensor(M3F_DEFAULT_CE_CLASS_WEIGHTS, dtype=torch.float32)
    expected_voxel_mean_ce = float((w10[y_pres[:, 0]] * nll).sum().item() / N)
    assert np.isclose(float(cf2["ce_loss"].item()), expected_voxel_mean_ce, atol=1e-6)
    assert not np.isclose(
        expected_voxel_mean_ce,
        float(F.cross_entropy(base_logits, y_pres[:, 0], weight=w10, reduction="mean").item()),
        atol=1e-4,
    )

    # Dice loss & Dice-only gradients identical across M3D, M3E, M3F
    assert np.isclose(float(ce2["dice_loss"].item()), float(cf2["dice_loss"].item()), atol=1e-7)
    ce2["dice_loss"].backward(retain_graph=True)
    cf2["dice_loss"].backward(retain_graph=True)
    assert torch.allclose(ze2.grad, zf2.grad, atol=1e-7)

    # CE-only per-voxel gradients
    zd.grad = None
    ze2.grad.zero_()
    zf2.grad.zero_()
    cd["ce_loss"].backward()
    ce2["ce_loss"].backward()
    cf2["ce_loss"].backward()

    is_netc = y_pres[:, 0] == 1
    assert torch.allclose(zf2.grad[:, 1][is_netc], 10.0 * zd.grad[:, 1][is_netc], atol=1e-6)
    assert torch.allclose(zf2.grad[:, 1][is_netc], 2.0 * ze2.grad[:, 1][is_netc], atol=1e-6)
    assert torch.allclose(zf2.grad[:, 1][~is_netc], ze2.grad[:, 1][~is_netc], atol=1e-6)


def test_m3f_vs_m3e_single_variable_parity_fresh_init_and_sampling_match() -> None:
    cfg_m3e = build_fold0_m3e_ce_weighted_config_v2(run_training=False)
    cfg_m3f = build_fold0_m3f_cew10_config_v2(run_training=False)

    assert cfg_m3f.run_training is False
    assert cfg_m3f.outer_test_locked is True
    assert cfg_m3f.run_id == M3F_DEFAULT_RUN_ID
    assert cfg_m3f.loss_config.ce_class_weights == (1.0, 10.0, 1.0, 1.0, 1.0)
    assert cfg_m3f.loss_config.dice_class_weights is None
    assert cfg_m3f.max_epochs == 50 and cfg_m3f.early_stopping_patience == 10 and cfg_m3f.early_stopping_min_delta == 0.002

    parity = verify_m3f_vs_m3e_parity_v2(
        m3e_run_metadata_path=M3E_META_PATH if M3E_META_PATH.is_file() else None,
        m3e_epoch_history_path=M3E_HIST_PATH if M3E_HIST_PATH.is_file() else None,
    )
    assert parity["all_parity_checks_passed"] is True
    assert parity["config_parity"]["unexpected_differences"] == {}
    assert parity["config_parity"]["intended_differences"]["loss_config"] == {
        "ce_class_weights": {"m3e": [1.0, 5.0, 1.0, 1.0, 1.0], "m3f": [1.0, 10.0, 1.0, 1.0, 1.0]}
    }
    if M3E_HIST_PATH.is_file():
        assert parity["sampling_plan_parity"]["matched_m3e_epochs"] is True
        assert parity["sampling_plan_parity"]["n_epochs_matched_m3e"] == 27

    m1 = build_attention_unet_v2(ATTENTION_UNET_PRESETS_V2[cfg_m3e.model_preset], seed=cfg_m3e.seed)
    m2 = build_attention_unet_v2(ATTENTION_UNET_PRESETS_V2[cfg_m3f.model_preset], seed=cfg_m3f.seed)
    for k, v in m1.state_dict().items():
        assert torch.equal(v, m2.state_dict()[k])


def test_m3f_resume_compatibility_rejects_m3d_and_m3e_checkpoints() -> None:
    d_m3d = build_fold0_instancenorm_50ep_config_v2(run_training=False).to_dict()
    d_m3e = build_fold0_m3e_ce_weighted_config_v2(run_training=False).to_dict()
    d_m3f = build_fold0_m3f_cew10_config_v2(run_training=False).to_dict()

    assert validate_resume_compatibility_v2(d_m3f, d_m3f)["compatible"] is True
    with pytest.raises(ValueError, match="loss_config"):
        validate_resume_compatibility_v2(d_m3e, d_m3f)
    with pytest.raises(ValueError, match="loss_config"):
        validate_resume_compatibility_v2(d_m3f, d_m3e)
    with pytest.raises(ValueError, match="loss_config"):
        validate_resume_compatibility_v2(d_m3d, d_m3f)


def test_m3f_reporting_labels_distinct_dirs_and_clean_kaggle_notebook(tmp_path: Path) -> None:
    m3a = tmp_path / "m3a_fold0_pilot"
    m3c = tmp_path / "m3c_fold0_instancenorm_ablation"
    m3d = tmp_path / "m3d_fold0_instancenorm_50ep"
    m3e = tmp_path / "m3e_fold0_instancenorm_cew5_50ep"
    m3f = tmp_path / M3F_DEFAULT_RUN_ID

    assert_distinct_run_directories_v2(m3f, m3e, extra_protected_dirs=[m3d, m3c, m3a])
    with pytest.raises(ValueError):
        assert_distinct_run_directories_v2(m3e, m3e, extra_protected_dirs=[m3d, m3c, m3a])

    # Tracked Kaggle notebook cleanliness & accurate M3E/M3F wiring
    assert M3F_NB_PATH.is_file()
    nb = json.loads(M3F_NB_PATH.read_text(encoding="utf-8"))
    assert sum(len(c.get("outputs", [])) for c in nb["cells"]) == 0
    assert sum(1 for c in nb["cells"] if c.get("execution_count") is not None) == 0
    all_code = "\n".join("".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code")
    for i, c in enumerate(nb["cells"]):
        if c["cell_type"] == "code":
            ast.parse("".join(c["source"]), filename=f"cell_{i}")
    assert "RUN_TRAINING = False" in all_code
    assert "build_fold0_m3f_cew10_config_v2" in all_code
    assert "verify_m3f_vs_m3e_parity_v2" in all_code
    assert "build_m3f_vs_m3e_comparison_v2" in all_code
    assert "plot_m3f_vs_m3e_comparison_curves_v2" in all_code
    assert "build_m3d_vs_m3c_comparison_v2" not in all_code
    assert "plot_norm_comparison_curves_v2" not in all_code

    # Fixture check for M3F-vs-M3E comparison JSON & curves (zero training/inference)
    if M3E_DIAG_PATH.is_file() and M3E_HIST_PATH.is_file():
        m3e_diag = json.loads(M3E_DIAG_PATH.read_text(encoding="utf-8"))
        m3e_hist = json.loads(M3E_HIST_PATH.read_text(encoding="utf-8"))["history"]
        comp = build_m3f_vs_m3e_comparison_v2(m3e_diag, m3e_diag)
        txt = json.dumps(comp)
        assert comp["comparison_id"] == "m3f_vs_m3e_netc_weight_sensitivity"
        assert "M3E: NETC-weighted CE (1,5,1,1,1)" in comp["baseline_label"]
        assert "M3F: NETC-weighted CE (1,10,1,1,1)" in comp["candidate_label"]
        assert "NOT directly comparable" in comp["protocol_framing"]["training_loss_comparability_note"]
        assert "may worsen" in comp["protocol_framing"]["exploratory_weight_note"]
        for forbidden in ("BatchNorm", "M3A", "M3C", "m3c_10ep", "unweighted CE"):
            assert forbidden not in txt, f"Stale label {forbidden!r} leaked into M3F comparison JSON!"
        png = plot_m3f_vs_m3e_comparison_curves_v2(m3e_hist, m3e_hist[:16], tmp_path / "m3f_vs_m3e.png")
        assert Path(png).stat().st_size > 20_000
