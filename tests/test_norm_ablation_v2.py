"""
CranioVision Milestone 3C — Focused Tests for Controlled Fold 0 Normalization
Experiment (BatchNorm3d vs. InstanceNorm3d).

Covers:
  1. Model construction, complete normalization coverage (encoder, bottleneck,
     attention gates, decoder upconv, pre-existing MONAI merge preservation),
     exact parameter count & initial conv/norm-affine parity, and 10-epoch
     sampling-plan SHA-256 parity.
  2. Explicit normalization metadata in configs, checkpoints, and strict
     resume/load guards (rejecting BatchNorm3d <-> InstanceNorm3d cross-resume
     and option mismatches while preserving legacy M3A BatchNorm3d loading).
  3. Separate run directory guard, sliding-window inference on InstanceNorm3d,
     and dual best_val_summary.json + final_val_summary.json persistence.
  4. End-to-end execution of the Milestone 3C notebook post-training comparison
     and visualization cell (Cell 8, id='m3c-16') on a small synthetic fixture.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict

import nibabel as nib
import numpy as np
import pytest
import torch
import torch.nn as nn

from src.cranovision.data.loaders_v2 import (
    AugmentationConfigV2,
    PatchSamplingConfigV2,
)
from src.cranovision.data.preprocessing_v2 import PreprocessConfigV2
from src.cranovision.inference.sliding_window_v2 import (
    SlidingWindowConfigV2,
    sliding_window_infer_v2,
)
from src.cranovision.training.checkpoints_v2 import load_checkpoint_v2, save_checkpoint_v2
from src.cranovision.training.norm_ablation_v2 import (
    assert_distinct_run_directories_v2,
    build_fold0_instancenorm_config_v2,
    verify_normalization_experiment_parity_v2,
)
from src.cranovision.training.pilot_train_v2 import (
    Fold0PilotConfigV2,
    run_fold0_pilot_v2,
    validate_resume_compatibility_v2,
)
from src.cranovision.training.smoke_test_v2 import (
    ATTENTION_UNET_PRESETS_V2,
    AttentionUNetV2Config,
    build_attention_unet_v2,
    inspect_model_normalization_v2,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
M3C_NOTEBOOK_PATH = REPO_ROOT / "research" / "training" / "milestone3c_fold0_instancenorm_kaggle.ipynb"
MANIFEST_PATH = REPO_ROOT / "data" / "splits" / "brats_gli_2024_5fold_patient_grouped_v1.json"


def _write_synthetic_case(
    root: Path,
    case_id: str,
    *,
    partition: str,
    shape: tuple[int, int, int] = (32, 32, 32),
    seed: int = 0,
) -> Dict[str, Any]:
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

    return {
        "case_id": case_id,
        "patient_id": case_id.rsplit("-", 1)[0],
        "fold": 0,
        "partition": partition,
        "image": [
            str(cdir / f"{case_id}-t1n.nii"),
            str(cdir / f"{case_id}-t1c.nii"),
            str(cdir / f"{case_id}-t2w.nii"),
            str(cdir / f"{case_id}-t2f.nii"),
        ],
        "label": str(cdir / f"{case_id}-seg.nii"),
    }


def test_normalization_config_validation_and_full_layer_coverage() -> None:
    # Invalid normalization options must be rejected explicitly
    with pytest.raises(ValueError, match="Unsupported normalization"):
        AttentionUNetV2Config(preset_name="bad", is_baseline_architecture=False, normalization="group")
    with pytest.raises(ValueError, match="InstanceNorm3d variant requires"):
        AttentionUNetV2Config(
            preset_name="bad_in",
            is_baseline_architecture=False,
            normalization="instance",
            norm_affine=True,
            norm_track_running_stats=True,
        )
    with pytest.raises(ValueError, match="InstanceNorm3d variant requires"):
        AttentionUNetV2Config(
            preset_name="bad_in2",
            is_baseline_architecture=False,
            normalization="instance",
            norm_affine=False,
            norm_track_running_stats=False,
        )

    m3a_hist = REPO_ROOT / "outputs" / "m3a_kaggle_recovered" / "m3a_fold0_pilot" / "epoch_history.json"
    m3a_meta = REPO_ROOT / "outputs" / "m3a_kaggle_recovered" / "m3a_fold0_pilot" / "run_metadata.json"

    parity = verify_normalization_experiment_parity_v2(
        baseline_preset="baseline_full",
        candidate_preset="baseline_full_instancenorm",
        seed=20260401,
        manifest_path=MANIFEST_PATH,
        m3a_epoch_history_path=m3a_hist if m3a_hist.is_file() else None,
        m3a_run_metadata_path=m3a_meta if m3a_meta.is_file() else None,
        max_epochs=10,
    )
    assert parity["all_parity_checks_passed"] is True, parity
    assert parity["parameter_parity"]["exact_param_count_match"] is True
    assert parity["parameter_parity"]["baseline_params"]["total"] == 23_628_677
    assert parity["parameter_parity"]["max_abs_diff_initial_conv_weights"] == 0.0
    assert parity["parameter_parity"]["max_abs_diff_initial_norm_affine"] == 0.0

    cov = parity["normalization_coverage"]
    assert cov["baseline_inventory"]["n_batchnorm3d"] == 26
    assert cov["candidate_inventory"]["n_batchnorm3d"] == 0
    assert cov["n_layers_replaced"] == 26
    assert cov["replaced_by_role"]["encoder_conv"] == 8
    assert cov["replaced_by_role"]["bottleneck_conv"] == 2
    assert cov["replaced_by_role"]["attention_gate"] == 12
    assert cov["replaced_by_role"]["decoder_upconv"] == 4
    assert len(cov["preexisting_monai_merge_layers_preserved"]) == 4
    assert parity["unavoidable_differences"]["n_batchnorm_running_buffers_removed"] == 78
    assert parity["config_parity"]["unexpected_differences"] == {}
    if m3a_hist.is_file():
        assert parity["sampling_plan_parity"]["all_matched_m3a"] is True
        assert parity["sampling_plan_parity"]["n_epochs_matched_m3a"] == 10


def test_checkpoint_and_resume_guards_reject_cross_normalization_and_preserve_legacy(tmp_path: Path) -> None:
    bn_cfg = ATTENTION_UNET_PRESETS_V2["smoke_reduced"]
    in_cfg = ATTENTION_UNET_PRESETS_V2["smoke_reduced_instancenorm"]

    bn_model = build_attention_unet_v2(bn_cfg, seed=7)
    in_model = build_attention_unet_v2(in_cfg, seed=7)
    bn_opt = torch.optim.AdamW(bn_model.parameters(), lr=1e-4)
    in_opt = torch.optim.AdamW(in_model.parameters(), lr=1e-4)

    bn_pilot = Fold0PilotConfigV2(
        model_preset="smoke_reduced",
        patch_size=(32, 32, 32),
        sampling_config=PatchSamplingConfigV2(patch_size=(32, 32, 32)),
    ).to_dict()
    in_pilot = Fold0PilotConfigV2(
        run_id="m3c_test",
        model_preset="smoke_reduced_instancenorm",
        patch_size=(32, 32, 32),
        sampling_config=PatchSamplingConfigV2(patch_size=(32, 32, 32)),
    ).to_dict()

    # 1. validate_resume_compatibility_v2 must reject BN <-> IN
    with pytest.raises(ValueError, match="Incompatible training configuration"):
        validate_resume_compatibility_v2(bn_pilot, in_pilot)

    # 2. Legacy M3A BatchNorm3d config dict (lacking explicit normalization keys) must still match BN but reject IN
    legacy_bn_pilot = dict(bn_pilot)
    legacy_bn_pilot.pop("run_id", None)
    legacy_bn_pilot.pop("normalization", None)
    legacy_bn_pilot.pop("normalization_options", None)
    legacy_arch = dict(bn_pilot["model_architecture"])
    for k in ("normalization", "norm_affine", "norm_track_running_stats"):
        legacy_arch.pop(k, None)
    legacy_bn_pilot["model_architecture"] = legacy_arch

    compat_bn = validate_resume_compatibility_v2(legacy_bn_pilot, bn_pilot)
    assert compat_bn["compatible"] is True
    with pytest.raises(ValueError, match="Incompatible training configuration"):
        validate_resume_compatibility_v2(legacy_bn_pilot, in_pilot)

    # 3. save_checkpoint_v2 & load_checkpoint_v2 enforce normalization metadata
    bn_ckpt_p = tmp_path / "bn.pt"
    in_ckpt_p = tmp_path / "in.pt"
    save_checkpoint_v2(
        bn_ckpt_p,
        model=bn_model,
        optimizer=bn_opt,
        step=5,
        epoch=0,
        seed=7,
        manifest_id="test",
        manifest_structure_sha256="a" * 64,
        config=bn_pilot,
    )
    save_checkpoint_v2(
        in_ckpt_p,
        model=in_model,
        optimizer=in_opt,
        step=5,
        epoch=0,
        seed=7,
        manifest_id="test",
        manifest_structure_sha256="a" * 64,
        config=in_pilot,
    )

    # Cross-loading BN ckpt into IN model and IN ckpt into BN model must fail explicitly
    with pytest.raises(ValueError, match="Checkpoint normalization mismatch"):
        load_checkpoint_v2(bn_ckpt_p, model=in_model, restore_rng=False)
    with pytest.raises(ValueError, match="Checkpoint normalization mismatch"):
        load_checkpoint_v2(in_ckpt_p, model=bn_model, restore_rng=False)

    # Same-normalization load succeeds cleanly
    loaded_in = load_checkpoint_v2(in_ckpt_p, model=in_model, optimizer=in_opt, restore_rng=False)
    assert loaded_in["normalization"] == "instance"
    assert loaded_in["normalization_metadata"]["n_batchnorm3d"] == 0

    # Separate run directory guard rejects colliding or nested directories
    base_dir = tmp_path / "m3a_fold0_pilot"
    base_dir.mkdir()
    with pytest.raises(ValueError, match="strictly separate"):
        assert_distinct_run_directories_v2(base_dir, base_dir)
    with pytest.raises(ValueError, match="strictly separate"):
        assert_distinct_run_directories_v2(base_dir / "nested", base_dir)
    assert_distinct_run_directories_v2(tmp_path / "m3c_fold0_instancenorm_ablation", base_dir)


def test_instancenorm_inference_dual_summaries_and_m3c_visualization_cell(tmp_path: Path) -> None:
    """
    End-to-end test covering:
      - Sliding-window inference on InstanceNorm3d model.
      - Synthetic 2-epoch training of BOTH a BatchNorm3d baseline and an
        InstanceNorm3d candidate verifying BOTH best_val_summary.json AND
        final_val_summary.json are written.
      - Direct execution of Milestone 3C Cell 8 (id='m3c-16') on those synthetic
        runs in a clean namespace (without pre-importing numpy), verifying
        predeclared comparison tables, curves, and 3-row matched overlays.
    """
    data_dir = tmp_path / "data"
    train_cases = [
        _write_synthetic_case(data_dir, "BraTS-SYN-0001-101", partition="train", seed=11),
        _write_synthetic_case(data_dir, "BraTS-SYN-0002-101", partition="train", seed=12),
    ]
    val_cases = [
        _write_synthetic_case(data_dir, "BraTS-SYN-0003-101", partition="val", seed=13),
        _write_synthetic_case(data_dir, "BraTS-SYN-0004-101", partition="val", seed=14),
    ]

    # 1. Verify InstanceNorm3d sliding-window inference produces finite valid 5-class masks
    in_mdl = build_attention_unet_v2(ATTENTION_UNET_PRESETS_V2["smoke_reduced_instancenorm"], seed=42)
    sw_out = sliding_window_infer_v2(
        in_mdl,
        torch.randn(1, 4, 32, 32, 32),
        config=SlidingWindowConfigV2(roi_size=(32, 32, 32), overlap=0.25, use_amp=False),
        device=torch.device("cpu"),
    )
    assert sw_out["eval_mode_enforced"] is True
    assert set(sw_out["unique_pred_labels"]).issubset({0, 1, 2, 3, 4})

    pp_cfg = PreprocessConfigV2(pad_divisor=16, min_spatial_size=(32, 32, 32))
    samp_cfg = PatchSamplingConfigV2(patch_size=(32, 32, 32))
    aug_cfg = AugmentationConfigV2(enabled=False)

    bn_run_dir = tmp_path / "bn_run"
    in_run_dir = tmp_path / "in_run"
    cache_dir = tmp_path / "cache"

    for rdir, preset, rid in (
        (bn_run_dir, "smoke_reduced", "syn_bn"),
        (in_run_dir, "smoke_reduced_instancenorm", "syn_in"),
    ):
        cfg = Fold0PilotConfigV2(
            run_id=rid,
            run_training=True,
            model_preset=preset,
            patch_size=(32, 32, 32),
            max_epochs=2,
            samples_per_epoch=2,
            use_amp=False,
            seed=99,
            num_workers=0,
            pin_memory=False,
            sw_roi_size=(32, 32, 32),
            sw_overlap=0.25,
            val_n_bootstrap=20,
            preprocess_config=pp_cfg,
            sampling_config=samp_cfg,
            aug_config=aug_cfg,
        )
        res = run_fold0_pilot_v2(
            config=cfg,
            data_dir=data_dir,
            run_dir=rdir,
            cache_dir=cache_dir,
            device=torch.device("cpu"),
            train_case_dicts_override=train_cases,
            val_case_dicts_override=val_cases,
            allow_synthetic_override=True,
        )
        assert res["training_executed"] is True
        assert (rdir / "best_val_summary.json").is_file()
        assert (rdir / "final_val_summary.json").is_file()
        assert res["final_val_summary"]["final_epoch"] == 1
        assert res["run_metadata"]["normalization_inventory"]["detected_normalization"] == (
            "batch" if preset == "smoke_reduced" else "instance"
        )

    # 2. Execute Milestone 3C Cell 8 (id='m3c-16') directly on these synthetic runs
    nb = json.loads(M3C_NOTEBOOK_PATH.read_text(encoding="utf-8"))
    cell8 = next(c for c in nb["cells"] if c.get("id") == "m3c-16")
    src8 = "".join(cell8["source"])

    # Patch evaluate_ablation_run_diagnostics_v2 only to inject synthetic val_cases override
    from src.cranovision.training import norm_ablation_v2

    orig_eval_ablation = norm_ablation_v2.evaluate_ablation_run_diagnostics_v2

    def _patched_eval_ablation(*args: Any, **kwargs: Any):
        kwargs["case_dicts_override"] = val_cases
        kwargs["allow_synthetic_override"] = True
        return orig_eval_ablation(*args, **kwargs)

    # Clean namespace WITHOUT pre-importing numpy (Cell 8 must import np itself!)
    ns: Dict[str, Any] = {
        "json": json,
        "PERSISTENT_RUN_DIR": in_run_dir,
        "M3A_BASELINE_DIR": bn_run_dir,
        "DATA_DIR": data_dir,
        "MANIFEST_PATH": MANIFEST_PATH,
        "CACHE_DIR": cache_dir,
        "DEVICE": torch.device("cpu"),
    }
    try:
        norm_ablation_v2.evaluate_ablation_run_diagnostics_v2 = _patched_eval_ablation  # type: ignore[assignment]
        exec(compile(src8, str(M3C_NOTEBOOK_PATH) + "#m3c-16", "exec"), ns)
    finally:
        norm_ablation_v2.evaluate_ablation_run_diagnostics_v2 = orig_eval_ablation  # type: ignore[assignment]

    comp_path = in_run_dir / "m3c_predeclared_comparison.json"
    assert comp_path.is_file()
    comp = json.loads(comp_path.read_text(encoding="utf-8"))
    assert "best_checkpoint_comparison" in comp
    assert "final_epoch_comparison" in comp
    assert "single-seed exploratory" in comp["interpretation_disclaimer"].lower()
    assert (in_run_dir / "figures" / "m3c_instancenorm_curves.png").is_file()
    assert (in_run_dir / "figures" / "m3c_norm_comparison_curves.png").is_file()
    overlays = list((in_run_dir / "figures").glob("matched_overlay_*.png"))
    assert len(overlays) >= 1
    for ov in overlays:
        assert ov.stat().st_size > 10_000
