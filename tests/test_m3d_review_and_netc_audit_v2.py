"""
CranioVision — Focused Unit Tests for M3D Results Review & Targeted
Fold 0 Training-Only NETC Signal Audit (Read-Only).
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Dict

import numpy as np
import pytest
import torch

from src.cranovision.analysis.m3d_review_and_netc_audit_v2 import (
    _spatial_only_aug_config,
    _trace_single_patch_read_only,
    resolve_embedded_kaggle_path_v2,
    select_m3d_review_examples_v2,
    verify_recovered_run_integrity_v2,
)
from src.cranovision.data.loaders_v2 import (
    AugmentationConfigV2,
    PatchSamplingConfigV2,
    augment_patch_v2,
    sample_patch_v2,
)
from src.cranovision.training.losses_v2 import (
    DEFAULT_DICE_CE_LOSS_CONFIG_V2,
    SoftmaxDiceCELossV2,
)
from src.cranovision.training.smoke_test_v2 import (
    AttentionUNetV2Config,
    build_attention_unet_v2,
)


def test_resolve_embedded_kaggle_path_v2_maps_and_rejects_missing(tmp_path: Path) -> None:
    run_dir = tmp_path / "m3d_fold0_instancenorm_50ep"
    target = run_dir / "post_eval" / "best_checkpoint" / "predictions" / "BraTS-GLI-02092-101_pred_native.nii.gz"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(b"fake-nifti")

    embedded = "/kaggle/working/m3d_fold0_instancenorm_50ep/post_eval/best_checkpoint/predictions/BraTS-GLI-02092-101_pred_native.nii.gz"
    resolved = resolve_embedded_kaggle_path_v2(
        embedded, local_run_dir=run_dir, run_id="m3d_fold0_instancenorm_50ep", require_exists=True
    )
    assert resolved == target

    with pytest.raises(FileNotFoundError):
        resolve_embedded_kaggle_path_v2(
            "/kaggle/working/m3d_fold0_instancenorm_50ep/post_eval/best_checkpoint/predictions/missing.nii.gz",
            local_run_dir=run_dir,
            run_id="m3d_fold0_instancenorm_50ep",
            require_exists=True,
        )


def test_spatial_only_aug_replay_matches_full_4ch_train_pipeline_bit_for_bit() -> None:
    shape = (40, 40, 40)
    rng_data = np.random.default_rng(7)
    img_4ch = rng_data.normal(size=(4, *shape)).astype(np.float32)
    lbl = np.zeros((1, *shape), dtype=np.uint8)
    lbl[0, 14:24, 14:24, 14:24] = 2
    lbl[0, 18:20, 18:20, 18:20] = 1  # tiny NETC core (8 voxels)
    lbl[0, 20:23, 20:23, 20:23] = 3
    fg = np.ones(shape, dtype=np.bool_)

    samp_cfg = PatchSamplingConfigV2(patch_size=(32, 32, 32))
    full_aug_cfg = AugmentationConfigV2(small_affine_prob=1.0, flip_prob_per_axis=0.5, rotate90_xy_prob=0.5)
    sp_aug_cfg = _spatial_only_aug_config(full_aug_cfg)

    for seed in (101, 202, 303, 404):
        r1 = np.random.default_rng(seed)
        ip1, lp1, fp1, sm1 = sample_patch_v2(img_4ch, lbl, fg, r1, config=samp_cfg)
        _, la1, _, am1 = augment_patch_v2(ip1, lp1, fp1, r1, config=full_aug_cfg)

        r2 = np.random.default_rng(seed)
        dummy_1ch = np.zeros((1, *shape), dtype=np.float32)
        ip2, lp2, fp2, sm2 = sample_patch_v2(dummy_1ch, lbl, fg, r2, config=samp_cfg)
        _, la2, _, am2 = augment_patch_v2(ip2, lp2, fp2, r2, config=sp_aug_cfg)

        assert np.array_equal(lp1, lp2)
        assert np.array_equal(la1, la2)
        assert sm1 == sm2
        for k in ("flipped_axes", "rotate90_xy_k", "small_affine_applied", "rotation_deg", "scale_factor"):
            assert am1[k] == am2[k]


def test_deterministic_example_selection_rules_and_deduplication() -> None:
    def _scan(cid: str, *, netc_ref: int, et_ref: int, et_best: int, rc_ref: int, rc_best: int, z4_m3c: int) -> Dict[str, Any]:
        def _regs(et_p: int, rc_p: int) -> Dict[str, Any]:
            return {
                "NETC": {"ref_voxels": netc_ref, "pred_voxels": 0, "intersection_voxels": 0, "dice": 0.0, "state": "fn", "fp_voxels": 0, "fn_voxels": netc_ref},
                "ET": {"ref_voxels": et_ref, "pred_voxels": et_p, "intersection_voxels": 0, "dice": 0.0, "state": "s", "fp_voxels": et_p, "fn_voxels": et_ref},
                "RC": {"ref_voxels": rc_ref, "pred_voxels": rc_p, "intersection_voxels": 0, "dice": 0.0, "state": "s", "fp_voxels": rc_p, "fn_voxels": rc_ref},
                "WT": {"ref_voxels": 100, "pred_voxels": 100, "intersection_voxels": 50, "dice": 0.5, "state": "bp", "fp_voxels": 50, "fn_voxels": 50},
                "TC": {"ref_voxels": 50, "pred_voxels": 50, "intersection_voxels": 25, "dice": 0.5, "state": "bp", "fp_voxels": 25, "fn_voxels": 25},
                "SNFH": {"ref_voxels": 100, "pred_voxels": 100, "intersection_voxels": 50, "dice": 0.5, "state": "bp", "fp_voxels": 50, "fn_voxels": 50},
            }
        return {
            "case_id": cid,
            "patient_id": cid.rsplit("-", 1)[0],
            "m3c_best": {"all_four_zero_fg_voxels": z4_m3c, "regions": _regs(et_best + 5, rc_best + 5)},
            "m3d_best": {"all_four_zero_fg_voxels": z4_m3c // 2, "regions": _regs(et_best, rc_best)},
            "m3d_last": {"all_four_zero_fg_voxels": z4_m3c // 2, "regions": _regs(et_best + 10, rc_best)},
        }

    comp = {
        "scan_index": {
            "C-1": _scan("C-1", netc_ref=10, et_ref=50, et_best=0, rc_ref=10, rc_best=10, z4_m3c=100),   # new empty ET
            "C-2": _scan("C-2", netc_ref=200, et_ref=0, et_best=500, rc_ref=10, rc_best=10, z4_m3c=9000), # median NETC + largest ET FP + bg top1
            "C-3": _scan("C-3", netc_ref=1000, et_ref=0, et_best=10, rc_ref=0, rc_best=800, z4_m3c=4000), # largest NETC + largest RC FP + bg top2
        }
    }
    sel = select_m3d_review_examples_v2(comp)
    by_cat = {r["category"]: r["case_id"] for r in sel["raw_selections"]}
    assert by_cat["netc_failure_largest_ref"] == "C-3"
    assert by_cat["netc_failure_median_ref"] == "C-2"
    assert by_cat["new_empty_et_prediction"] == "C-1"
    assert by_cat["largest_et_absent_ref_fp"] == "C-2"
    assert by_cat["largest_rc_absent_ref_fp"] == "C-3"
    assert by_cat["severe_background_error_top1"] == "C-2"
    assert by_cat["severe_background_error_top2"] == "C-3"
    # Deduplicated to 3 unique cases with all tags preserved
    assert sel["n_unique_selected_cases"] == 3
    c2 = next(u for u in sel["unique_cases"] if u["case_id"] == "C-2")
    assert set(c2["categories"]) == {"netc_failure_median_ref", "largest_et_absent_ref_fp", "severe_background_error_top1"}


def test_trace_single_patch_read_only_preserves_weights_and_distinguishes_present_vs_absent() -> None:
    cfg = AttentionUNetV2Config(
        preset_name="tiny_trace",
        is_baseline_architecture=False,
        channels=(8, 16, 32),
        strides=(2, 2),
        dropout=0.1,
        normalization="instance",
        norm_affine=True,
        norm_track_running_stats=False,
    )
    model = build_attention_unet_v2(cfg, seed=17)
    model.train(True)  # verify caller mode is restored identically
    orig_sd = {k: v.detach().clone() for k, v in model.state_dict().items()}

    x = torch.randn(1, 4, 16, 16, 16, generator=torch.Generator().manual_seed(5))
    y_pres = torch.zeros((1, 1, 16, 16, 16), dtype=torch.long)
    y_pres[0, 0, 4:10, 4:10, 4:10] = 2
    y_pres[0, 0, 6:8, 6:8, 6:8] = 1  # NETC present (8 voxels)

    y_abs = torch.zeros((1, 1, 16, 16, 16), dtype=torch.long)
    y_abs[0, 0, 4:10, 4:10, 4:10] = 2  # NETC absent

    crit = SoftmaxDiceCELossV2(DEFAULT_DICE_CE_LOSS_CONFIG_V2)
    tr_pres = _trace_single_patch_read_only(model, x, y_pres, criterion=crit, device=torch.device("cpu"))
    tr_abs = _trace_single_patch_read_only(model, x, y_abs, criterion=crit, device=torch.device("cpu"))

    # Weights, buffers, training mode, and zero grads preserved 100%
    assert model.training is True
    for p in model.parameters():
        assert p.grad is None
    for k, v in model.state_dict().items():
        assert torch.equal(v, orig_sd[k]), f"Tensor mutated: {k}"

    assert tr_pres["netc_ref_voxels_in_patch"] == 8
    assert tr_pres["true_netc_voxel_stats"] is not None
    assert tr_abs["netc_ref_voxels_in_patch"] == 0
    assert tr_abs["true_netc_voxel_stats"] is None
    # On NETC-absent patch with positive softmax probability mass, Dice-only and CE-only bias[1] grads are > 0 (suppressive)
    assert tr_abs["final_layer_gradients"]["ce_only"]["bias_grad_by_class"]["NETC"] > 0.0
    assert tr_abs["final_layer_gradients"]["dice_only"]["bias_grad_by_class"]["NETC"] > 0.0

    # Verify exact numerical equivalence of captured-feature final-layer gradients vs full-network backward
    model.eval()
    model.zero_grad(set_to_none=True)
    full_loss = crit(model(x), y_pres)
    full_loss.backward()
    final_conv = [m for m in model.modules() if isinstance(m, torch.nn.Conv3d) and m.out_channels == 5][-1]
    assert np.isclose(
        float(final_conv.bias.grad[1].item()),
        tr_pres["final_layer_gradients"]["total_dice_plus_ce"]["bias_grad_by_class"]["NETC"],
        atol=1e-6,
    )
    assert np.isclose(
        float(final_conv.weight.grad[1].norm().item()),
        tr_pres["final_layer_gradients"]["total_dice_plus_ce"]["weight_grad_l2_by_class"]["NETC"],
        atol=1e-6,
    )
    model.zero_grad(set_to_none=True)


def test_verify_recovered_run_integrity_catches_tampering(tmp_path: Path) -> None:
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    f = run_dir / "sample.json"
    data = b'{"ok": true}'
    f.write_bytes(data)
    dv = tmp_path / "download_verification.json"
    dv.write_text(
        json.dumps({"files": [{"path": "sample.json", "bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}]}),
        encoding="utf-8",
    )
    res = verify_recovered_run_integrity_v2(dv, run_dir=run_dir, label="test_ok")
    assert res["all_passed"] is True and res["n_files_verified"] == 1

    f.write_bytes(b'{"ok": false}')
    with pytest.raises(RuntimeError, match="integrity check FAILED"):
        verify_recovered_run_integrity_v2(dv, run_dir=run_dir, label="test_bad")
