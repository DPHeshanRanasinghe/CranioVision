"""
CranioVision Milestone 3D — Focused Tests for Fold 0 InstanceNorm3d 50-Epoch
Training-Budget & Cosine-Horizon Experiment Preparation.

Covers:
  1. 50-epoch config defaults (RUN_TRAINING=False, max_epochs=50, T_max=50,
     outer_test_locked=True) and separate run directory guards protecting BOTH
     M3A and M3C directories.
  2. Coupled budget + cosine-horizon parity verification against M3C (exact
     parameter/norm parity, non-budget config parity, explicit epoch 1-10 LR
     trajectory difference, and 10/10 first-epoch sampling-plan parity).
  3. NETC spatial-overlap summary explicitly separating disjoint both-present
     scans (0 overlap TP voxels, Dice=0.0) from nonzero spatial overlap scans
     and missed empty-prediction scans.
  4. Runtime & storage estimator combining empirical M3C warm-epoch timings
     and live GPU preflight (including validation and 1x/2x post-eval).
  5. Concise per-epoch logging, interrupted/partial run labeling, exact
     epoch-boundary resume under a fixed schedule, schedule-change rejection
     (10 <-> 50 epochs rejected on resume), and M3D-vs-M3C comparison flagging
     partial runs accurately.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict

import nibabel as nib
import numpy as np
import pytest
import torch

from src.cranovision.data.loaders_v2 import AugmentationConfigV2, PatchSamplingConfigV2
from src.cranovision.data.preprocessing_v2 import PreprocessConfigV2
from src.cranovision.training.norm_ablation_v2 import (
    M3D_DEFAULT_MAX_EPOCHS,
    M3D_DEFAULT_RUN_ID,
    assert_distinct_run_directories_v2,
    build_fold0_instancenorm_50ep_config_v2,
    build_m3d_vs_m3c_comparison_v2,
    compute_netc_spatial_overlap_summary_v2,
    estimate_training_budget_runtime_v2,
    evaluate_ablation_run_diagnostics_v2,
    verify_50ep_budget_parity_v2,
)
from src.cranovision.training.pilot_train_v2 import (
    Fold0PilotConfigV2,
    run_fold0_pilot_v2,
    validate_resume_compatibility_v2,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
MANIFEST_PATH = REPO_ROOT / "data" / "splits" / "brats_gli_2024_5fold_patient_grouped_v1.json"
M3D_NOTEBOOK_PATH = REPO_ROOT / "research" / "training" / "milestone3d_fold0_instancenorm_50ep_kaggle.ipynb"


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


def test_50ep_config_directory_guards_and_coupled_cosine_parity(tmp_path: Path) -> None:
    cfg = build_fold0_instancenorm_50ep_config_v2()
    d = cfg.to_dict()
    assert d["run_training"] is False
    assert d["run_id"] == M3D_DEFAULT_RUN_ID
    assert d["max_epochs"] == M3D_DEFAULT_MAX_EPOCHS == 50
    assert d["scheduler"]["name"] == "CosineAnnealingLR"
    assert d["scheduler"]["T_max"] == 50
    assert d["outer_test_locked"] is True
    assert d["normalization"] == "instance"
    assert d["normalization_options"] == {"affine": True, "track_running_stats": False}

    # Separate directory guard must block BOTH M3A and M3C collisions
    m3a_dir = tmp_path / "m3a_fold0_pilot"
    m3c_dir = tmp_path / "m3c_fold0_instancenorm_ablation"
    m3d_dir = tmp_path / "m3d_fold0_instancenorm_50ep"
    m3a_dir.mkdir()
    m3c_dir.mkdir()
    with pytest.raises(ValueError, match="strictly separate"):
        assert_distinct_run_directories_v2(m3c_dir, m3c_dir, extra_protected_dirs=[m3a_dir])
    with pytest.raises(ValueError, match="strictly separate"):
        assert_distinct_run_directories_v2(m3a_dir / "sub", m3c_dir, extra_protected_dirs=[m3a_dir])
    assert_distinct_run_directories_v2(m3d_dir, m3c_dir, extra_protected_dirs=[m3a_dir])

    # Coupled budget + cosine-horizon parity check against M3C
    m3c_meta = REPO_ROOT / "outputs" / "m3c_kaggle_recovered" / "m3c_fold0_instancenorm_ablation" / "run_metadata.json"
    m3c_hist = REPO_ROOT / "outputs" / "m3c_kaggle_recovered" / "m3c_fold0_instancenorm_ablation" / "epoch_history.json"
    parity = verify_50ep_budget_parity_v2(
        m3c_run_metadata_path=m3c_meta if m3c_meta.is_file() else None,
        m3c_epoch_history_path=m3c_hist if m3c_hist.is_file() else None,
        manifest_path=MANIFEST_PATH,
        max_epochs=50,
    )
    assert parity["all_parity_checks_passed"] is True
    assert parity["planned_total_updates"] == 5900
    assert parity["config_parity"]["unexpected_differences"] == {}
    assert "not a pure duration-only comparison" in parity["experiment_framing"].lower()
    lr_rows = parity["cosine_lr_trajectory_comparison_ep1_10"]
    assert len(lr_rows) == 10
    assert lr_rows[0]["m3c_lr_tmax10"] == pytest.approx(1e-4)
    assert lr_rows[0]["m3d_lr_tmax50"] == pytest.approx(1e-4)
    # By epoch 10, T_max=50 decays much slower than T_max=10
    assert lr_rows[9]["m3d_lr_tmax50"] > lr_rows[9]["m3c_lr_tmax10"] * 20.0
    if m3c_hist.is_file():
        assert parity["sampling_plan_parity"]["first_10_matched_m3c"] is True
        assert parity["sampling_plan_parity"]["epochs_planned"] == 50


def test_netc_spatial_overlap_distinguishes_disjoint_both_present_from_true_overlap() -> None:
    def _cm(tp: int) -> list[list[int]]:
        m = [[0] * 5 for _ in range(5)]
        m[1][1] = tp
        return m

    cases = [
        # Case 1: Present ref, nonzero spatial overlap (TP=40)
        {
            "case_id": "SYN-01-101",
            "patient_id": "SYN-01",
            "regions": {"NETC": {"ref_voxels": 100, "pred_voxels": 60, "dice": 0.5}},
            "confusion_5x5": _cm(40),
        },
        # Case 2: Disjoint both-present (ref>0, pred>0, TP=0, Dice=0.0) -> MUST NOT count as nonzero overlap!
        {
            "case_id": "SYN-01-102",
            "patient_id": "SYN-01",
            "regions": {"NETC": {"ref_voxels": 200, "pred_voxels": 95, "dice": 0.0}},
            "confusion_5x5": _cm(0),
        },
        # Case 3: Missed reference (empty prediction)
        {
            "case_id": "SYN-02-101",
            "patient_id": "SYN-02",
            "regions": {"NETC": {"ref_voxels": 300, "pred_voxels": 0, "dice": 0.0}},
            "confusion_5x5": _cm(0),
        },
        # Case 4: Empty-ref FP
        {
            "case_id": "SYN-02-102",
            "patient_id": "SYN-02",
            "regions": {"NETC": {"ref_voxels": 0, "pred_voxels": 150, "dice": 0.0}},
            "confusion_5x5": _cm(0),
        },
    ]
    out = compute_netc_spatial_overlap_summary_v2(cases)
    assert out["n_present_ref_scans"] == 3
    assert out["n_absent_ref_scans"] == 1
    assert out["n_nonzero_spatial_overlap_scans"] == 1
    assert out["n_disjoint_both_present_scans"] == 1
    assert out["n_missed_empty_pred_scans"] == 1
    assert out["n_zero_overlap_present_ref_scans"] == 2
    assert out["total_overlap_tp_voxels"] == 40
    assert out["n_empty_ref_fp_scans"] == 1
    assert out["total_fp_voxels_on_empty_ref"] == 150
    # Patient-averaged present-ref Dice: SYN-01 mean(0.5, 0.0)=0.25, SYN-02 mean(0.0)=0.0 -> 0.125
    assert out["patient_avg_dice_present_ref"] == pytest.approx(0.125)
    assert "not lesion detection" in out["terminology_note"].lower()


def test_runtime_estimator_combines_m3c_warm_epochs_and_live_preflight() -> None:
    fake_preflight = {
        "measured": {
            "cold_loader_sec_per_step": 2.7,
            "warm_loader_sec_per_step": 0.25,
            "train_step_sec": 2.8,
            "val_sec_per_scan": 11.2,
            "train_peak_allocated_mb": 3133.0,
            "train_peak_reserved_mb": 3958.0,
            "val_peak_reserved_mb": 2094.0,
        }
    }
    est = estimate_training_budget_runtime_v2(max_epochs=50, preflight_benchmark=fake_preflight)
    emp = est["empirical_m3c_warm_epoch_estimate"]
    pf = est["live_gpu_preflight_estimate"]
    assert emp["planned_total_updates"] == 5900
    assert emp["est_total_hours_mean_best_ne_final"] > emp["est_total_hours_mean_best_eq_final"]
    assert 6.5 < emp["est_total_hours_mean_best_ne_final"] < 9.0
    assert emp["fits_kaggle_commit_12h"] is True
    assert emp["recommended_two_session_resume_split"]["session_1_epochs"] == 25
    assert emp["recommended_two_session_resume_split"]["session_2_epochs"] == 25
    assert pf is not None
    assert pf["val_scaled_warm_est_total_hours_incl_2x_post_eval"] > 0.0
    assert pf["raw_preflight_est_total_hours_incl_2x_post_eval"] > emp["est_total_hours_mean_best_ne_final"]


def test_epoch_logging_partial_run_labeling_and_fixed_schedule_resume(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    train_cases = [
        _write_synthetic_case(data_dir, "BraTS-SYN-0001-101", partition="train", seed=21),
        _write_synthetic_case(data_dir, "BraTS-SYN-0002-101", partition="train", seed=22),
    ]
    val_cases = [
        _write_synthetic_case(data_dir, "BraTS-SYN-0003-101", partition="val", seed=23),
        _write_synthetic_case(data_dir, "BraTS-SYN-0004-101", partition="val", seed=24),
    ]

    pp_cfg = PreprocessConfigV2(pad_divisor=16, min_spatial_size=(32, 32, 32))
    samp_cfg = PatchSamplingConfigV2(patch_size=(32, 32, 32))
    aug_cfg = AugmentationConfigV2(enabled=False)

    cfg_2ep = Fold0PilotConfigV2(
        run_id="syn_m3d_resume",
        run_training=True,
        model_preset="smoke_reduced_instancenorm",
        patch_size=(32, 32, 32),
        max_epochs=2,
        samples_per_epoch=2,
        use_amp=False,
        seed=77,
        num_workers=0,
        pin_memory=False,
        sw_roi_size=(32, 32, 32),
        sw_overlap=0.25,
        val_n_bootstrap=10,
        preprocess_config=pp_cfg,
        sampling_config=samp_cfg,
        aug_config=aug_cfg,
    )

    run_dir = tmp_path / "m3d_syn"
    cache_dir = tmp_path / "cache"

    # Session 1: stop after 1 of 2 epochs -> MUST be labeled interrupted_partial!
    out1 = run_fold0_pilot_v2(
        config=cfg_2ep,
        data_dir=data_dir,
        run_dir=run_dir,
        cache_dir=cache_dir,
        device=torch.device("cpu"),
        max_epochs_this_session=1,
        verbose_epoch_log=False,
        train_case_dicts_override=train_cases,
        val_case_dicts_override=val_cases,
        allow_synthetic_override=True,
    )
    meta1 = out1["run_metadata"]
    assert meta1["run_status"] == "interrupted_partial"
    assert meta1["is_partial_run"] is True
    assert meta1["epochs_completed"] == 1
    assert meta1["final_epoch"] is None
    assert not (run_dir / "final_val_summary.json").exists()
    assert (run_dir / "latest_val_summary.json").is_file()
    assert len(out1["epoch_log_lines"]) == 1
    line0 = out1["epoch_log_lines"][0]
    assert "[Epoch 01/02" in line0 and "val_macro4=" in line0 and "lr=" in line0 and "ckpt=last+best" in line0

    # Changing max_epochs on resume (e.g. 2 -> 4) MUST be rejected!
    cfg_4ep = Fold0PilotConfigV2(**{**cfg_2ep.__dict__, "max_epochs": 4})
    with pytest.raises(ValueError, match="Incompatible training configuration"):
        validate_resume_compatibility_v2(meta1["config"], cfg_4ep.to_dict())

    # Evaluate partial run diagnostics and verify interrupted/partial labeling propagates to M3D-vs-M3C comparison
    diag_partial = evaluate_ablation_run_diagnostics_v2(
        run_dir=run_dir,
        data_dir=data_dir,
        eval_output_dir=run_dir / "post_eval_partial",
        device=torch.device("cpu"),
        cache_dir=cache_dir,
        save_predictions=True,
        case_dicts_override=val_cases,
        allow_synthetic_override=True,
    )
    assert diag_partial["run_status"] == "interrupted_partial"
    assert diag_partial["is_partial_run"] is True
    assert diag_partial["latest_checkpoint_role"] == "interrupted_partial_latest_epoch"
    comp_partial = build_m3d_vs_m3c_comparison_v2(diag_partial, diag_partial)
    assert comp_partial["m3d_is_partial_run"] is True
    assert comp_partial["partial_run_warning"] is not None
    assert "not a completed" in comp_partial["partial_run_warning"].lower()

    # Session 2: resume from epoch boundary under fixed max_epochs=2 -> completes cleanly!
    out2 = run_fold0_pilot_v2(
        config=cfg_2ep,
        data_dir=data_dir,
        run_dir=run_dir,
        cache_dir=cache_dir,
        device=torch.device("cpu"),
        auto_resume_last=True,
        verbose_epoch_log=False,
        train_case_dicts_override=train_cases,
        val_case_dicts_override=val_cases,
        allow_synthetic_override=True,
    )
    meta2 = out2["run_metadata"]
    assert meta2["run_status"] == "completed"
    assert meta2["is_partial_run"] is False
    assert meta2["epochs_completed"] == 2
    assert meta2["final_epoch"] == 1
    assert (run_dir / "final_val_summary.json").is_file()
    assert M3D_NOTEBOOK_PATH.is_file()
