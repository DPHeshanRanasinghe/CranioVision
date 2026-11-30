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
import os
import stat
from pathlib import Path
from typing import Any, Dict

import nibabel as nib
import numpy as np
import pytest
import torch

from src.cranovision.data.loaders_v2 import AugmentationConfigV2, PatchSamplingConfigV2
from src.cranovision.data.preprocessing_v2 import PreprocessConfigV2
from src.cranovision.training.norm_ablation_v2 import (
    M3D_DEFAULT_EARLY_STOPPING_MIN_DELTA,
    M3D_DEFAULT_EARLY_STOPPING_PATIENCE,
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
from src.cranovision.analysis.dataset_audit import compute_file_sha256
from src.cranovision.training.pilot_train_v2 import (
    EarlyStoppingTrackerV2,
    Fold0PilotConfigV2,
    run_fold0_pilot_v2,
    stage_resumed_run_directory_v2,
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
    assert d["early_stopping"]["enabled"] is True
    assert d["early_stopping"]["patience"] == M3D_DEFAULT_EARLY_STOPPING_PATIENCE == 10
    assert d["early_stopping"]["min_delta"] == M3D_DEFAULT_EARLY_STOPPING_MIN_DELTA == pytest.approx(0.002)
    assert d["early_stopping"]["best_checkpoint_decoupled"] is True
    assert "pragmatic_development_setting" in d["early_stopping"]["setting_status"]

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
    scenarios = emp["early_stopping_wall_time_scenarios"]
    assert len(scenarios) >= 5
    assert scenarios[0]["stopped_at_epochs_completed"] == 20
    assert scenarios[-1]["stopped_at_epochs_completed"] == 50
    assert scenarios[0]["est_total_hours_mean_incl_2x_post_eval"] < scenarios[-1]["est_total_hours_mean_incl_2x_post_eval"]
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
    assert diag_partial["latest_checkpoint_role"] == "interrupted_partial_last_completed_checkpoint"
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


def test_early_stopping_improvement_reset_rule_and_resume_config_guards() -> None:
    tracker = EarlyStoppingTrackerV2(enabled=True, patience=3, min_delta=0.002)

    # Track independent highest-score best saving vs early-stopping min_delta rule
    best_score = -1.0
    best_updates: list[int] = []

    def _step(ep: int, score: float) -> Dict[str, Any]:
        nonlocal best_score
        if score > best_score:
            best_score = score
            best_updates.append(ep)
        return tracker.update(score, ep)

    # Epoch 0: initializes reference_score=0.500, no_improve=0
    r0 = _step(0, 0.5000)
    assert r0["material_improvement"] is True and r0["no_improve_checks"] == 0 and r0["triggered_stop"] is False

    # Epoch 1: +0.0010 updates best.pt (0.5010 > 0.5000), but <= min_delta -> no_improve=1, ref stays 0.5000!
    r1 = _step(1, 0.5010)
    assert best_updates == [0, 1]
    assert r1["material_improvement"] is False and r1["no_improve_checks"] == 1 and r1["reference_score"] == pytest.approx(0.5000)

    # Epoch 2: exact boundary 0.5020 == ref + min_delta -> strict '>' rule means no_improve=2, ref stays 0.5000!
    r2 = _step(2, 0.5020)
    assert best_updates == [0, 1, 2]
    assert r2["material_improvement"] is False and r2["no_improve_checks"] == 2 and r2["reference_score"] == pytest.approx(0.5000)

    # Epoch 3: cumulative creep 0.5021 > 0.5000 + 0.002 -> resets patience to 0, updates ref to 0.5021!
    r3 = _step(3, 0.5021)
    assert r3["material_improvement"] is True and r3["no_improve_checks"] == 0 and r3["reference_score"] == pytest.approx(0.5021)

    # Round-trip checkpoint state_dict serialization & restoration
    saved_state = tracker.state_dict()
    restored = EarlyStoppingTrackerV2(enabled=True, patience=3, min_delta=0.002)
    restored.load_state_dict(saved_state)
    assert restored.state_dict() == saved_state

    # Three consecutive non-material checks (ep 4, 5, 6) trigger early stop at epoch 6
    assert restored.update(0.5030, 4)["triggered_stop"] is False  # +0.0009 <= 0.002 -> 1/3
    assert restored.update(0.5010, 5)["triggered_stop"] is False  # drop -> 2/3
    r6 = restored.update(0.5040, 6)  # +0.0019 <= 0.002 -> 3/3 -> STOP!
    assert r6["triggered_stop"] is True
    assert restored.stopped is True
    assert restored.stop_epoch == 6
    assert "early_stopping_patience_reached" in str(restored.stop_reason)

    # Resume config compatibility rejects changing early_stopping settings, preserves legacy checkpoints
    cfg_es10 = build_fold0_instancenorm_50ep_config_v2(early_stopping_patience=10, early_stopping_min_delta=0.002).to_dict()
    cfg_es5 = build_fold0_instancenorm_50ep_config_v2(early_stopping_patience=5, early_stopping_min_delta=0.002).to_dict()
    cfg_no_es = build_fold0_instancenorm_50ep_config_v2(early_stopping_enabled=False).to_dict()
    legacy_no_es = dict(cfg_no_es)
    legacy_no_es.pop("early_stopping")

    assert validate_resume_compatibility_v2(legacy_no_es, cfg_no_es)["compatible"] is True
    with pytest.raises(ValueError, match="early_stopping"):
        validate_resume_compatibility_v2(cfg_es10, cfg_es5)
    with pytest.raises(ValueError, match="early_stopping"):
        validate_resume_compatibility_v2(legacy_no_es, cfg_es10)


def test_uninterrupted_versus_resumed_early_stopping_equivalence(tmp_path: Path) -> None:
    """
    Prove that an uninterrupted early-stopped run and a multi-session resumed
    run (interrupted twice before stopping) stop at the EXACT same epoch with
    identical stop_reason, stopper state, cosine LR schedule (fixed T_max=6),
    best checkpoint, and last_completed_checkpoint weights — and that resuming
    again after early stop executes 0 additional epochs.
    """
    data_dir = tmp_path / "data"
    train_cases = [
        _write_synthetic_case(data_dir, "BraTS-SYN-0001-101", partition="train", seed=31),
        _write_synthetic_case(data_dir, "BraTS-SYN-0002-101", partition="train", seed=32),
    ]
    val_cases = [
        _write_synthetic_case(data_dir, "BraTS-SYN-0003-101", partition="val", seed=33),
        _write_synthetic_case(data_dir, "BraTS-SYN-0004-101", partition="val", seed=34),
    ]

    pp_cfg = PreprocessConfigV2(pad_divisor=16, min_spatial_size=(32, 32, 32))
    samp_cfg = PatchSamplingConfigV2(patch_size=(32, 32, 32))
    aug_cfg = AugmentationConfigV2(enabled=False)

    # max_epochs=6, patience=2, min_delta=0.5 guarantees early stop at epoch 2 (3 epochs completed)
    cfg = Fold0PilotConfigV2(
        run_id="syn_es_equiv",
        run_training=True,
        model_preset="smoke_reduced_instancenorm",
        patch_size=(32, 32, 32),
        max_epochs=6,
        samples_per_epoch=2,
        use_amp=False,
        seed=123,
        num_workers=0,
        pin_memory=False,
        early_stopping_enabled=True,
        early_stopping_patience=2,
        early_stopping_min_delta=0.5,
        sw_roi_size=(32, 32, 32),
        sw_overlap=0.25,
        val_n_bootstrap=10,
        preprocess_config=pp_cfg,
        sampling_config=samp_cfg,
        aug_config=aug_cfg,
    )

    cache_dir = tmp_path / "cache"
    unint_dir = tmp_path / "uninterrupted"
    resum_dir = tmp_path / "resumed"

    # 1. Uninterrupted run
    out_u = run_fold0_pilot_v2(
        config=cfg,
        data_dir=data_dir,
        run_dir=unint_dir,
        cache_dir=cache_dir,
        device=torch.device("cpu"),
        verbose_epoch_log=False,
        train_case_dicts_override=train_cases,
        val_case_dicts_override=val_cases,
        allow_synthetic_override=True,
    )
    meta_u = out_u["run_metadata"]
    assert meta_u["run_status"] == "completed_early_stopped"
    assert meta_u["stopped_early"] is True
    assert meta_u["is_partial_run"] is False
    assert meta_u["epochs_completed"] == 3
    assert meta_u["final_epoch"] is None
    assert meta_u["latest_checkpoint_role"] == "last_completed_checkpoint"
    assert "early_stopping_patience_reached" in meta_u["stop_reason"]
    assert (unint_dir / "last_completed_val_summary.json").is_file()
    assert not (unint_dir / "final_val_summary.json").exists()

    # 2. Multi-session resumed run (stop after ep 0 -> resume ep 1 -> resume & early-stop at ep 2)
    s1 = run_fold0_pilot_v2(
        config=cfg,
        data_dir=data_dir,
        run_dir=resum_dir,
        cache_dir=cache_dir,
        device=torch.device("cpu"),
        max_epochs_this_session=1,
        verbose_epoch_log=False,
        train_case_dicts_override=train_cases,
        val_case_dicts_override=val_cases,
        allow_synthetic_override=True,
    )
    assert s1["run_metadata"]["run_status"] == "interrupted_partial"
    assert s1["run_metadata"]["early_stopping_state"]["no_improve_checks"] == 0

    s2 = run_fold0_pilot_v2(
        config=cfg,
        data_dir=data_dir,
        run_dir=resum_dir,
        cache_dir=cache_dir,
        device=torch.device("cpu"),
        auto_resume_last=True,
        max_epochs_this_session=1,
        verbose_epoch_log=False,
        train_case_dicts_override=train_cases,
        val_case_dicts_override=val_cases,
        allow_synthetic_override=True,
    )
    assert s2["run_metadata"]["run_status"] == "interrupted_partial"
    assert s2["run_metadata"]["early_stopping_state"]["no_improve_checks"] == 1

    s3 = run_fold0_pilot_v2(
        config=cfg,
        data_dir=data_dir,
        run_dir=resum_dir,
        cache_dir=cache_dir,
        device=torch.device("cpu"),
        auto_resume_last=True,
        verbose_epoch_log=False,
        train_case_dicts_override=train_cases,
        val_case_dicts_override=val_cases,
        allow_synthetic_override=True,
    )
    meta_r = s3["run_metadata"]

    # Exact equivalence between uninterrupted and resumed early stopping
    assert meta_r["run_status"] == meta_u["run_status"] == "completed_early_stopped"
    assert meta_r["epochs_completed"] == meta_u["epochs_completed"] == 3
    assert meta_r["best_epoch"] == meta_u["best_epoch"]
    assert meta_r["latest_checkpoint_role"] == "last_completed_checkpoint"
    assert meta_r["early_stopping_state"]["stop_epoch"] == meta_u["early_stopping_state"]["stop_epoch"] == 2
    assert meta_r["early_stopping_state"]["no_improve_checks"] == meta_u["early_stopping_state"]["no_improve_checks"] == 2
    assert meta_r["early_stopping_state"]["reference_score"] == pytest.approx(meta_u["early_stopping_state"]["reference_score"], abs=1e-5)
    assert [h["lr"] for h in s3["history"]] == pytest.approx([h["lr"] for h in out_u["history"]], abs=1e-12)
    assert [h["train_loss"] for h in s3["history"]] == pytest.approx([h["train_loss"] for h in out_u["history"]], abs=1e-5)

    ck_u = torch.load(unint_dir / "checkpoints" / "last.pt", map_location="cpu", weights_only=False)
    ck_r = torch.load(resum_dir / "checkpoints" / "last.pt", map_location="cpu", weights_only=False)
    max_w_diff = max(
        float((ck_u["model_state_dict"][k].float() - ck_r["model_state_dict"][k].float()).abs().max().item())
        for k in ck_u["model_state_dict"]
    )
    assert max_w_diff <= 1e-4

    # 3. Re-invoking resume AFTER early stop must run 0 additional epochs and preserve stop_reason
    s4 = run_fold0_pilot_v2(
        config=cfg,
        data_dir=data_dir,
        run_dir=resum_dir,
        cache_dir=cache_dir,
        device=torch.device("cpu"),
        auto_resume_last=True,
        verbose_epoch_log=False,
        train_case_dicts_override=train_cases,
        val_case_dicts_override=val_cases,
        allow_synthetic_override=True,
    )
    assert s4["run_metadata"]["already_completed"] is True
    assert s4["run_metadata"]["epochs_completed"] == 3
    assert s4["run_metadata"]["run_status"] == "completed_early_stopped"
    assert len(s4["epoch_log_lines"]) == 0

    # 4. Diagnostics & M3D-vs-M3C comparison accurately label last.pt as last_completed_checkpoint
    diag_es = evaluate_ablation_run_diagnostics_v2(
        run_dir=resum_dir,
        data_dir=data_dir,
        eval_output_dir=resum_dir / "post_eval",
        device=torch.device("cpu"),
        cache_dir=cache_dir,
        save_predictions=True,
        case_dicts_override=val_cases,
        allow_synthetic_override=True,
    )
    assert diag_es["run_status"] == "completed_early_stopped"
    assert diag_es["stopped_early"] is True
    assert diag_es["latest_checkpoint_role"] == "last_completed_checkpoint"
    comp_es = build_m3d_vs_m3c_comparison_v2(diag_es, diag_es)
    assert comp_es["m3d_stopped_early"] is True
    assert comp_es["m3d_epochs_completed"] == 3
    assert comp_es["m3d_latest_checkpoint_role"] == "last_completed_checkpoint"
    assert "last_completed_checkpoint" in str(comp_es["partial_run_warning"])


def test_fresh_session_resume_from_readonly_source_preserves_best_and_handles_early_stop(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """
    Regression test for fresh Kaggle session resume (read-only attached source
    folder -> fresh writable destination folder):
      1. Resumes without subsequently improving the previous best score.
      2. Confirms original best.pt and best_val_summary.json remain intact and
         byte-identical in the fresh destination (and post-eval diagnostics work).
      3. Confirms last.pt, cosine LR schedule (fixed T_max), and early-stopping
         patience state advance cleanly while the read-only source stays untouched.
      4. Rejects orphaned external resume_from, conflicting destination artifacts,
         and incompatible schedule/run_id/patience configs before copying.
      5. Resuming an already-early-stopped read-only source into a fresh folder
         preserves all checkpoints/summaries and executes 0 additional epochs.
    """
    import src.cranovision.training.pilot_train_v2 as pt_mod

    data_dir = tmp_path / "data"
    train_cases = [
        _write_synthetic_case(data_dir, "BraTS-SYN-0001-101", partition="train", seed=41),
        _write_synthetic_case(data_dir, "BraTS-SYN-0002-101", partition="train", seed=42),
    ]
    val_cases = [
        _write_synthetic_case(data_dir, "BraTS-SYN-0003-101", partition="val", seed=43),
        _write_synthetic_case(data_dir, "BraTS-SYN-0004-101", partition="val", seed=44),
    ]

    pp_cfg = PreprocessConfigV2(pad_divisor=16, min_spatial_size=(32, 32, 32))
    samp_cfg = PatchSamplingConfigV2(patch_size=(32, 32, 32))
    aug_cfg = AugmentationConfigV2(enabled=False)

    # Fixed T_max=6, patience=2, min_delta=0.002
    cfg = Fold0PilotConfigV2(
        run_id="syn_fresh_kaggle_resume",
        run_training=True,
        model_preset="smoke_reduced_instancenorm",
        patch_size=(32, 32, 32),
        max_epochs=6,
        samples_per_epoch=2,
        use_amp=False,
        seed=202,
        num_workers=0,
        pin_memory=False,
        early_stopping_enabled=True,
        early_stopping_patience=2,
        early_stopping_min_delta=0.002,
        sw_roi_size=(32, 32, 32),
        sw_overlap=0.25,
        val_n_bootstrap=10,
        preprocess_config=pp_cfg,
        sampling_config=samp_cfg,
        aug_config=aug_cfg,
    )

    # Deterministic validation scores so epoch 0 is strictly the highest best (0.750),
    # and resumed epochs 1 (0.700) and 2 (0.690) NEVER beat epoch 0 and trigger early stop!
    orig_eval = pt_mod.evaluate_inner_validation_v2
    score_by_epoch = {0: 0.750, 1: 0.700, 2: 0.690, 3: 0.680}

    def _controlled_eval(*args: Any, **kwargs: Any) -> Dict[str, Any]:
        res = orig_eval(*args, **kwargs)
        ep_idx = int(kwargs["seed"]) - int(cfg.seed)
        if ep_idx in score_by_epoch:
            res["selection_score"] = score_by_epoch[ep_idx]
        return res

    monkeypatch.setattr(pt_mod, "evaluate_inner_validation_v2", _controlled_eval)

    def _set_tree_readonly(root: Path, readonly: bool) -> None:
        mode = stat.S_IREAD if readonly else (stat.S_IREAD | stat.S_IWRITE)
        for p in root.rglob("*"):
            if p.is_file():
                os.chmod(p, mode)

    cache_dir = tmp_path / "cache"
    src_dir = tmp_path / "session1_attached_readonly"
    dst_dir = tmp_path / "session2_fresh_working"
    dst_stopped_dir = tmp_path / "session3_fresh_after_early_stop"
    dst_conflict = tmp_path / "conflict_dest"

    try:
        # Session 1: train epoch 0 only -> best_epoch=0 (0.750), interrupted_partial
        s1 = run_fold0_pilot_v2(
            config=cfg,
            data_dir=data_dir,
            run_dir=src_dir,
            cache_dir=cache_dir,
            device=torch.device("cpu"),
            max_epochs_this_session=1,
            verbose_epoch_log=False,
            train_case_dicts_override=train_cases,
            val_case_dicts_override=val_cases,
            allow_synthetic_override=True,
        )
        assert s1["run_metadata"]["run_status"] == "interrupted_partial"
        assert s1["run_metadata"]["best_epoch"] == 0
        assert s1["run_metadata"]["best_selection_score"] == pytest.approx(0.750)

        # Snapshot source hashes and lock source files read-only (simulating /kaggle/input)
        src_files = sorted(p.relative_to(src_dir).as_posix() for p in src_dir.rglob("*") if p.is_file())
        src_hashes = {rel: compute_file_sha256(src_dir / rel) for rel in src_files}
        orig_best_pt_sha = src_hashes["checkpoints/best.pt"]
        orig_best_sum_sha = src_hashes["best_val_summary.json"]
        orig_last_pt_sha = src_hashes["checkpoints/last.pt"]
        _set_tree_readonly(src_dir, True)

        # Guard A: Bare external resume_from into fresh dir without best.pt MUST be rejected
        with pytest.raises(ValueError, match="resume_from_run_dir"):
            run_fold0_pilot_v2(
                config=cfg,
                data_dir=data_dir,
                run_dir=tmp_path / "bad_bare_resume",
                cache_dir=cache_dir,
                device=torch.device("cpu"),
                resume_from=src_dir / "checkpoints" / "last.pt",
                verbose_epoch_log=False,
                train_case_dicts_override=train_cases,
                val_case_dicts_override=val_cases,
                allow_synthetic_override=True,
            )

        # Guard B: Incompatible schedule / run_id / patience rejected BEFORE copying any byte
        cfg_bad_sched = Fold0PilotConfigV2(**{**cfg.__dict__, "max_epochs": 10})
        with pytest.raises(ValueError, match="Incompatible training configuration"):
            stage_resumed_run_directory_v2(
                source_run_dir=src_dir,
                dest_run_dir=tmp_path / "bad_sched_dest",
                live_config=cfg_bad_sched.to_dict(),
                expected_manifest_sha256="0" * 64,
            )
        assert not (tmp_path / "bad_sched_dest" / "checkpoints" / "best.pt").exists()

        cfg_bad_id = Fold0PilotConfigV2(**{**cfg.__dict__, "run_id": "other_experiment"})
        with pytest.raises(ValueError, match="Run identity mismatch"):
            stage_resumed_run_directory_v2(
                source_run_dir=src_dir,
                dest_run_dir=tmp_path / "bad_id_dest",
                live_config=cfg_bad_id.to_dict(),
                expected_manifest_sha256="0" * 64,
            )

        # Guard C: Conflicting destination artifacts rejected without overwriting
        (dst_conflict / "checkpoints").mkdir(parents=True)
        conflict_marker = dst_conflict / "run_metadata.json"
        conflict_marker.write_text('{"run_id": "different_run"}\n', encoding="utf-8")
        with pytest.raises(ValueError, match="Conflicting destination artifacts"):
            stage_resumed_run_directory_v2(
                source_run_dir=src_dir,
                dest_run_dir=dst_conflict,
                live_config=cfg.to_dict(),
                expected_manifest_sha256="0" * 64,
            )
        assert conflict_marker.read_text(encoding="utf-8") == '{"run_id": "different_run"}\n'

        # Case 1-3: Validated fresh-folder resume WITHOUT ever beating previous best (0.750)
        s2 = run_fold0_pilot_v2(
            config=cfg,
            data_dir=data_dir,
            run_dir=dst_dir,
            cache_dir=cache_dir,
            device=torch.device("cpu"),
            resume_from_run_dir=src_dir,
            verbose_epoch_log=False,
            train_case_dicts_override=train_cases,
            val_case_dicts_override=val_cases,
            allow_synthetic_override=True,
        )
        m2 = s2["run_metadata"]
        assert m2["run_status"] == "completed_early_stopped"
        assert m2["stopped_early"] is True
        assert m2["epochs_completed"] == 3
        assert m2["best_epoch"] == 0
        assert m2["best_selection_score"] == pytest.approx(0.750)
        assert m2["latest_completed_epoch"] == 2
        assert m2["latest_checkpoint_role"] == "last_completed_checkpoint"
        assert m2["early_stopping_state"]["reference_score"] == pytest.approx(0.750)
        assert m2["early_stopping_state"]["no_improve_checks"] == 2
        assert m2["early_stopping_state"]["stopped"] is True
        assert m2["resume_staging_verification"]["source_verified_unchanged"] is True

        # Original best.pt & best_val_summary.json MUST survive byte-for-byte in dst_dir!
        assert (dst_dir / "checkpoints" / "best.pt").is_file()
        assert (dst_dir / "best_val_summary.json").is_file()
        assert (dst_dir / "resume_staging_verification.json").is_file()
        assert compute_file_sha256(dst_dir / "checkpoints" / "best.pt") == orig_best_pt_sha
        assert compute_file_sha256(dst_dir / "best_val_summary.json") == orig_best_sum_sha
        # last.pt advanced beyond Session 1
        assert compute_file_sha256(dst_dir / "checkpoints" / "last.pt") != orig_last_pt_sha

        # Post-training diagnostics work cleanly on dst_dir (both carried-forward best.pt & advanced last.pt)
        diag_dst = evaluate_ablation_run_diagnostics_v2(
            run_dir=dst_dir,
            data_dir=data_dir,
            eval_output_dir=dst_dir / "post_eval",
            device=torch.device("cpu"),
            cache_dir=cache_dir,
            save_predictions=True,
            case_dicts_override=val_cases,
            allow_synthetic_override=True,
        )
        assert diag_dst["best_epoch"] == 0
        assert diag_dst["final_epoch"] == 2
        assert diag_dst["latest_checkpoint_role"] == "last_completed_checkpoint"

        # Attached read-only source stayed 100% untouched
        for rel, exp_sha in src_hashes.items():
            assert compute_file_sha256(src_dir / rel) == exp_sha

        # Case 4: Resuming an ALREADY-early-stopped read-only source into a fresh destination
        # executes ZERO additional epochs and preserves both best.pt & last.pt + stop_reason!
        dst_best_sha = compute_file_sha256(dst_dir / "checkpoints" / "best.pt")
        dst_last_sha = compute_file_sha256(dst_dir / "checkpoints" / "last.pt")
        _set_tree_readonly(dst_dir, True)

        s3 = run_fold0_pilot_v2(
            config=cfg,
            data_dir=data_dir,
            run_dir=dst_stopped_dir,
            cache_dir=cache_dir,
            device=torch.device("cpu"),
            resume_from_run_dir=dst_dir,
            verbose_epoch_log=False,
            train_case_dicts_override=train_cases,
            val_case_dicts_override=val_cases,
            allow_synthetic_override=True,
        )
        m3 = s3["run_metadata"]
        assert m3["already_completed"] is True
        assert m3["epochs_completed"] == 3
        assert m3["run_status"] == "completed_early_stopped"
        assert m3["stop_reason"] == m2["stop_reason"]
        assert len(s3["epoch_log_lines"]) == 0
        assert compute_file_sha256(dst_stopped_dir / "checkpoints" / "best.pt") == dst_best_sha
        assert compute_file_sha256(dst_stopped_dir / "checkpoints" / "last.pt") == dst_last_sha
        assert compute_file_sha256(dst_stopped_dir / "best_val_summary.json") == orig_best_sum_sha
    finally:
        if src_dir.exists():
            _set_tree_readonly(src_dir, False)
        if dst_dir.exists():
            _set_tree_readonly(dst_dir, False)
