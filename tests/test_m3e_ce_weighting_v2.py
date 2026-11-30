"""
CranioVision — Focused Verification Tests for Milestone 3E:
Single-Variable Exploratory CE Class Weighting (ce_class_weights=(1,5,1,1,1)).

Verifies:
  1. Exact weighted-CE voxel-mean arithmetic and analytical logit/bias gradients
     on small synthetic fixtures (BOTH NETC-present and NETC-absent targets,
     plus valid_mask), confirming:
       - Voxel-mean reduction (sum_i w[y_i]*(-log p_{y_i}) / N) is preserved
         (distinct from PyTorch reduction='mean' which normalizes by sum(w[y_i])).
       - NETC-absent targets produce bit-identical CE loss & gradients to M3D.
       - NETC-present targets scale true-NETC voxel CE loss & gradients by 5.0x
         while leaving non-NETC voxels at 1.0x and Dice loss strictly unweighted.
  2. Strict single-variable parity between M3E and M3D (against both live
     config and recovered M3D metadata/26-epoch sampling plans when present),
     identical fresh weights, and outer-test lock.
  3. Resume compatibility rejects cross-resuming M3D <-> M3E checkpoints while
     accepting matching M3E checkpoints.
  4. Distinct run directory protection against M3A/M3C/M3D and clean tracked
     Kaggle notebook (RUN_TRAINING = False, 0 outputs, 0 execution counts).
"""
from __future__ import annotations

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
    M3E_DEFAULT_RUN_ID,
    assert_distinct_run_directories_v2,
    build_fold0_instancenorm_50ep_config_v2,
    build_fold0_m3e_ce_weighted_config_v2,
    build_m3d_vs_m3c_comparison_v2,
    build_m3e_vs_m3d_comparison_v2,
    plot_m3e_vs_m3d_comparison_curves_v2,
    plot_norm_comparison_curves_v2,
    verify_m3e_vs_m3d_parity_v2,
)
from src.cranovision.training.pilot_train_v2 import (
    validate_resume_compatibility_v2,
)
from src.cranovision.training.smoke_test_v2 import (
    ATTENTION_UNET_PRESETS_V2,
    build_attention_unet_v2,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
M3E_NOTEBOOK_PATH = REPO_ROOT / "research" / "training" / "milestone3e_fold0_instancenorm_cew5_50ep_kaggle.ipynb"
M3D_META_PATH = REPO_ROOT / "outputs" / "m3d_kaggle_recovered" / "m3d_fold0_instancenorm_50ep" / "run_metadata.json"
M3D_HIST_PATH = REPO_ROOT / "outputs" / "m3d_kaggle_recovered" / "m3d_fold0_instancenorm_50ep" / "epoch_history.json"
M3D_DIAG_PATH = REPO_ROOT / "outputs" / "m3d_kaggle_recovered" / "m3d_fold0_instancenorm_50ep" / "m3d_instancenorm_50ep_diagnostics.json"
M3C_DIAG_PATH = REPO_ROOT / "outputs" / "m3c_kaggle_recovered" / "m3c_fold0_instancenorm_ablation" / "m3c_instancenorm_diagnostics.json"
M3C_HIST_PATH = REPO_ROOT / "outputs" / "m3c_kaggle_recovered" / "m3c_fold0_instancenorm_ablation" / "epoch_history.json"


def test_weighted_ce_voxel_mean_arithmetic_and_gradients_present_and_absent() -> None:
    g = torch.Generator().manual_seed(20260401)
    base_logits = torch.randn((1, 5, 4, 4, 4), generator=g, dtype=torch.float32)
    N = int(4 * 4 * 4)

    loss_unw = SoftmaxDiceCELossV2(DEFAULT_DICE_CE_LOSS_CONFIG_V2)
    loss_m3e = SoftmaxDiceCELossV2(DiceCELossConfigV2(ce_class_weights=M3E_DEFAULT_CE_CLASS_WEIGHTS))
    assert loss_m3e.config.dice_class_weights is None
    assert loss_m3e.config.ce_class_weights == (1.0, 5.0, 1.0, 1.0, 1.0)

    # ── Case 1: NETC-ABSENT target ({0, 2, 3, 4} only) ──────────────────────
    y_abs = torch.zeros((1, 1, 4, 4, 4), dtype=torch.long)
    y_abs[0, 0, 1:3, 1:3, 1:3] = 2
    y_abs[0, 0, 1, 1, 1] = 3
    y_abs[0, 0, 2, 2, 2] = 4

    z_u = base_logits.clone().requires_grad_(True)
    z_w = base_logits.clone().requires_grad_(True)
    cu = loss_unw(z_u, y_abs, return_components=True)
    cw = loss_m3e(z_w, y_abs, return_components=True)

    # Identical CE, Dice, and Total loss on NETC-absent patch
    assert np.isclose(float(cu["ce_loss"].item()), float(cw["ce_loss"].item()), atol=1e-7)
    assert np.isclose(float(cu["dice_loss"].item()), float(cw["dice_loss"].item()), atol=1e-7)
    assert np.isclose(float(cu["loss"].item()), float(cw["loss"].item()), atol=1e-7)

    cu["loss"].backward()
    cw["loss"].backward()
    assert torch.allclose(z_u.grad, z_w.grad, atol=1e-7)

    # ── Case 2: NETC-PRESENT target ({0, 1, 2, 3, 4}) ───────────────────────
    y_pres = y_abs.clone()
    y_pres[0, 0, 0, 0, 0:3] = 1  # 3 NETC voxels out of 64

    z_u2 = base_logits.clone().requires_grad_(True)
    z_w2 = base_logits.clone().requires_grad_(True)
    cu2 = loss_unw(z_u2, y_pres, return_components=True)
    cw2 = loss_m3e(z_w2, y_pres, return_components=True)

    # 2a. Verify exact voxel-mean CE arithmetic (divided by N, NOT by sum(w[y_i]))
    log_p = F.log_softmax(base_logits, dim=1)
    nll = -log_p.gather(1, y_pres)[:, 0]  # (1, 4, 4, 4)
    w_vec = torch.tensor(M3E_DEFAULT_CE_CLASS_WEIGHTS, dtype=torch.float32)
    w_map = w_vec[y_pres[:, 0]]
    expected_voxel_mean_ce = float((w_map * nll).sum().item() / N)
    pytorch_weighted_mean_ce = float(F.cross_entropy(base_logits, y_pres[:, 0], weight=w_vec, reduction="mean").item())
    assert np.isclose(float(cw2["ce_loss"].item()), expected_voxel_mean_ce, atol=1e-6)
    # Confirm voxel-mean reduction is distinct from PyTorch's sum-of-weights normalized reduction='mean'
    assert not np.isclose(expected_voxel_mean_ce, pytorch_weighted_mean_ce, atol=1e-4)

    # 2b. Verify Dice loss & Dice-only gradients remain 100% unweighted and identical to M3D
    assert np.isclose(float(cu2["dice_loss"].item()), float(cw2["dice_loss"].item()), atol=1e-7)
    for cls_code in ("NETC", "SNFH", "ET", "RC"):
        assert np.isclose(cu2["per_class_dice"][cls_code], cw2["per_class_dice"][cls_code], atol=1e-7)

    cu2["dice_loss"].backward(retain_graph=True)
    cw2["dice_loss"].backward(retain_graph=True)
    assert torch.allclose(z_u2.grad, z_w2.grad, atol=1e-7)

    # 2c. Verify exact CE-only per-voxel & bias[1] analytical gradients
    z_u2.grad.zero_()
    z_w2.grad.zero_()
    cu2["ce_loss"].backward()
    cw2["ce_loss"].backward()

    probs = torch.softmax(base_logits, dim=1)
    is_netc = y_pres[:, 0] == 1  # (1, 4, 4, 4)
    # On true NETC voxels: dL_ce / dz_1 = 5.0 * (p_1 - 1) / N == 5.0 * unweighted grad
    assert torch.allclose(z_w2.grad[:, 1][is_netc], 5.0 * z_u2.grad[:, 1][is_netc], atol=1e-6)
    assert torch.allclose(z_w2.grad[:, 1][is_netc], 5.0 * (probs[:, 1][is_netc] - 1.0) / N, atol=1e-6)
    # On non-NETC voxels: dL_ce / dz_1 = 1.0 * p_1 / N == 1.0 * unweighted grad
    assert torch.allclose(z_w2.grad[:, 1][~is_netc], z_u2.grad[:, 1][~is_netc], atol=1e-6)
    assert torch.allclose(z_w2.grad[:, 1][~is_netc], probs[:, 1][~is_netc] / N, atol=1e-6)
    # Analytical bias[1] gradient = sum over all voxels of dL_ce/dz_1
    expected_db1 = float(((probs[:, 1][~is_netc]).sum() + 5.0 * (probs[:, 1][is_netc] - 1.0).sum()).item() / N)
    actual_db1 = float(z_w2.grad[:, 1].sum().item())
    assert np.isclose(actual_db1, expected_db1, atol=1e-6)
    # Weighted CE shifts dL_ce/db_1 strictly downward (more NETC-promoting / less suppressive) than unweighted CE
    assert actual_db1 < float(z_u2.grad[:, 1].sum().item())

    # 2d. Verify valid_mask preserves masked voxel-mean reduction
    vmask = torch.ones((1, 4, 4, 4), dtype=torch.bool)
    vmask[0, 3, :, :] = False
    cw_masked = loss_m3e(base_logits, y_pres, valid_mask=vmask, return_components=True)
    expected_masked_ce = float((w_map[vmask] * nll[vmask]).mean().item())
    assert np.isclose(float(cw_masked["ce_loss"].item()), expected_masked_ce, atol=1e-6)


def test_m3e_vs_m3d_single_variable_parity_fresh_init_and_sampling_match() -> None:
    cfg_m3d = build_fold0_instancenorm_50ep_config_v2(run_training=False)
    cfg_m3e = build_fold0_m3e_ce_weighted_config_v2(run_training=False)

    assert cfg_m3e.run_training is False
    assert cfg_m3e.outer_test_locked is True
    assert cfg_m3e.run_id == M3E_DEFAULT_RUN_ID
    assert cfg_m3e.run_id != cfg_m3d.run_id
    assert cfg_m3e.loss_config.ce_class_weights == (1.0, 5.0, 1.0, 1.0, 1.0)
    assert cfg_m3e.loss_config.dice_class_weights is None
    assert cfg_m3e.max_epochs == 50 and cfg_m3e.early_stopping_patience == 10 and cfg_m3e.early_stopping_min_delta == 0.002

    # Parity check against recovered M3D metadata & 26-epoch sampling plans (if locally present)
    parity = verify_m3e_vs_m3d_parity_v2(
        m3d_run_metadata_path=M3D_META_PATH if M3D_META_PATH.is_file() else None,
        m3d_epoch_history_path=M3D_HIST_PATH if M3D_HIST_PATH.is_file() else None,
    )
    assert parity["all_parity_checks_passed"] is True
    assert parity["config_parity"]["unexpected_differences"] == {}
    assert set(parity["config_parity"]["intended_differences"].keys()) <= {"run_id", "pilot_label", "run_training", "loss_config"}
    assert parity["config_parity"]["intended_differences"]["loss_config"] == {
        "ce_class_weights": {"m3d": None, "m3e": [1.0, 5.0, 1.0, 1.0, 1.0]}
    }
    if M3D_HIST_PATH.is_file():
        assert parity["sampling_plan_parity"]["matched_m3d_epochs"] is True
        assert parity["sampling_plan_parity"]["n_epochs_matched_m3d"] == 26

    # Verify fresh weights are bit-identical between M3D and M3E with same seed
    m1 = build_attention_unet_v2(ATTENTION_UNET_PRESETS_V2[cfg_m3d.model_preset], seed=cfg_m3d.seed)
    m2 = build_attention_unet_v2(ATTENTION_UNET_PRESETS_V2[cfg_m3e.model_preset], seed=cfg_m3e.seed)
    for k, v in m1.state_dict().items():
        assert torch.equal(v, m2.state_dict()[k])


def test_m3e_resume_compatibility_rejects_m3d_checkpoint_and_accepts_m3e() -> None:
    d_m3d = build_fold0_instancenorm_50ep_config_v2(run_training=False).to_dict()
    d_m3e = build_fold0_m3e_ce_weighted_config_v2(run_training=False).to_dict()

    # Same-config M3E resume passes cleanly
    ok = validate_resume_compatibility_v2(d_m3e, d_m3e)
    assert ok["compatible"] is True

    # Cross-resume M3D -> M3E and M3E -> M3D MUST be rejected due to loss_config.ce_class_weights mismatch
    with pytest.raises(ValueError, match="loss_config"):
        validate_resume_compatibility_v2(d_m3d, d_m3e)
    with pytest.raises(ValueError, match="loss_config"):
        validate_resume_compatibility_v2(d_m3e, d_m3d)


def test_m3e_distinct_run_dir_and_clean_kaggle_notebook(tmp_path: Path) -> None:
    m3a = tmp_path / "m3a_fold0_pilot"
    m3c = tmp_path / "m3c_fold0_instancenorm_ablation"
    m3d = tmp_path / "m3d_fold0_instancenorm_50ep"
    m3e = tmp_path / M3E_DEFAULT_RUN_ID

    assert_distinct_run_directories_v2(m3e, m3d, extra_protected_dirs=[m3a, m3c])
    with pytest.raises(ValueError):
        assert_distinct_run_directories_v2(m3d, m3d, extra_protected_dirs=[m3a, m3c])

    # Tracked Kaggle notebook must exist, parse as valid JSON, default RUN_TRAINING = False, and have 0 outputs
    assert M3E_NOTEBOOK_PATH.is_file()
    nb = json.loads(M3E_NOTEBOOK_PATH.read_text(encoding="utf-8"))
    assert sum(len(c.get("outputs", [])) for c in nb["cells"]) == 0
    assert sum(1 for c in nb["cells"] if c.get("execution_count") is not None) == 0
    all_code = "\n".join("".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code")
    assert "RUN_TRAINING = False" in all_code
    assert "build_fold0_m3e_ce_weighted_config_v2" in all_code
    assert "verify_m3e_vs_m3d_parity_v2" in all_code
    assert "build_m3e_vs_m3d_comparison_v2" in all_code
    assert "plot_m3e_vs_m3d_comparison_curves_v2" in all_code
    assert "build_m3d_vs_m3c_comparison_v2" not in all_code
    assert "plot_norm_comparison_curves_v2" not in all_code


def test_m3e_comparison_reporting_and_curve_plot_preserve_m3c_m3d(tmp_path: Path) -> None:
    # Build minimal valid fallback fixtures if recovered files are absent; prefer real recovered M3D/M3C fixtures
    if M3D_DIAG_PATH.is_file() and M3D_HIST_PATH.is_file():
        m3d_diag = json.loads(M3D_DIAG_PATH.read_text(encoding="utf-8"))
        m3d_hist = json.loads(M3D_HIST_PATH.read_text(encoding="utf-8"))["history"]
    else:
        pytest.skip("Recovered M3D diagnostics/history fixtures not present locally.")

    # Simulate a distinct M3E fixture by offsetting training CE loss slightly (zero training/inference)
    m3e_hist = []
    for h in m3d_hist[:12]:
        h2 = dict(h)
        h2["train_ce_loss"] = float(h["train_ce_loss"]) * 1.15
        h2["train_loss"] = float(h["train_dice_loss"]) + h2["train_ce_loss"]
        m3e_hist.append(h2)

    comp_3e = build_m3e_vs_m3d_comparison_v2(m3d_diag, m3d_diag)
    comp_3e_txt = json.dumps(comp_3e)
    assert comp_3e["comparison_id"] == "m3e_vs_m3d_ce_weighting"
    assert "M3D: unweighted CE" in comp_3e["baseline_label"]
    assert "M3E: NETC-weighted CE (1,5,1,1,1)" in comp_3e["candidate_label"]
    assert "InstanceNorm" in comp_3e["baseline_label"] and "T_max=50" in comp_3e["baseline_label"]
    assert "InstanceNorm" in comp_3e["candidate_label"] and "T_max=50" in comp_3e["candidate_label"]
    assert "NOT directly comparable" in comp_3e["protocol_framing"]["training_loss_comparability_note"]
    # Zero leakage of legacy BN/M3A/M3C or 10-to-50-epoch framing
    for forbidden in ("BatchNorm", "M3A", "M3C", "m3c_10ep", "10 -> max 50", "T_max: 10 -> 50"):
        assert forbidden not in comp_3e_txt, f"Forbidden stale label {forbidden!r} found in M3E comparison JSON!"

    row0 = comp_3e["best_checkpoint_comparison"]["comparison_rows"][0]
    assert set(row0.keys()) == {"metric", "category", "m3d_unweighted_ce", "m3e_netc_weighted_ce", "delta_m3e_minus_m3d"}

    m3e_png = plot_m3e_vs_m3d_comparison_curves_v2(m3d_hist, m3e_hist, tmp_path / "m3e_vs_m3d_curves.png")
    assert Path(m3e_png).stat().st_size > 20_000

    # Verify existing M3C/M3D comparison & default curve plotting behavior remain 100% intact
    if M3C_DIAG_PATH.is_file() and M3C_HIST_PATH.is_file():
        m3c_diag = json.loads(M3C_DIAG_PATH.read_text(encoding="utf-8"))
        m3c_hist = json.loads(M3C_HIST_PATH.read_text(encoding="utf-8"))["history"]
        comp_3d = build_m3d_vs_m3c_comparison_v2(m3c_diag, m3d_diag)
        assert "m3c_10ep" in comp_3d["best_checkpoint_comparison"]["comparison_rows"][0]
        assert "m3d_50ep" in comp_3d["best_checkpoint_comparison"]["comparison_rows"][0]
        m3c_png = plot_norm_comparison_curves_v2(m3c_hist, m3d_hist, tmp_path / "m3c_vs_m3d_default.png")
        assert Path(m3c_png).stat().st_size > 20_000
