"""
CranioVision — Focused Tests for nnU-Net v2 Fold 0 Pilot Adapter.

Explicitly separates TWO verification tiers (neither replaces live Kaggle T4 execution
on the full real BraTS-GLI 2024 cohort):
  - Tier 1 (Synthetic Adapter & Regression Tests): manifest/outer-test lock, two-phase
    zero-leakage staging, frozen-plan tamper detection, strict pre-cast label validation
    (nonfinite/fractional/out-of-range), strict rtol=0.0 affine checks, and notebook hygiene.
  - Tier 2 (Tiny Real nnunetv2==2.6.4 Framework Integration Test): executes actual
    nnunetv2==2.6.4 fingerprinting, planning, train preprocessing, frozen-plan val
    preprocessing, custom trainer registration (save_every=1, num_epochs=50), actual
    trainer.train_step preflight, checkpoint save/load restoration, and NibabelIOWithReorient
    native-space export on tiny synthetic 32x32x32 volumes in tmp_path.
"""
from __future__ import annotations

import ast
import importlib.metadata
import json
import os
from pathlib import Path
from typing import Dict, Tuple

import nibabel as nib
import numpy as np
import pytest

from src.cranovision.analysis.nnunet_fold0_recovery_v2 import (
    NNUNET_ORIGINAL_FOLD0_PILOT_REFERENCE_SUMMARY_V2,
    compare_nnunet_fold0_seeds_v2,
    verify_nnunet_best_vs_final_weights_v2,
    verify_nnunet_recovered_artifacts_v2,
)
from src.cranovision.training.nnunet_v2_fold0_pilot import (
    NNUNET_CHANNEL_NAMES,
    NNUNET_DATASET_ID,
    NNUNET_DATASET_NAME,
    NNUNET_FOLD0_REFERENCE_PLAN_CONTRACT_V2,
    NNUNET_LABELS_MAP,
    NNUNET_ORIGINAL_PILOT_SEED_AUDIT_V2,
    NNUNET_PILOT_TRAINER,
    NNUNET_REPRO_SEED_DEFAULT,
    NNUNET_REPRO_TRAINER_SEED2026,
    NNUNET_V2_PINNED_SPEC,
    NNUNET_V2_REQUIRES_PYTHON,
    build_nnunet_fold0_pilot_spec_v2,
    derive_nnunet_worker_seeds_v2,
    evaluate_nnunet_native_predictions_v2,
    install_nnunet_save_every_epoch_trainer_v2,
    install_nnunet_seeded_save_every_epoch_trainer_v2,
    load_fold0_manifest_partition_v2,
    preprocess_val_cases_with_frozen_plans_v2,
    record_frozen_nnunet_plan_hashes_v2,
    resolve_or_reuse_frozen_nnunet_preprocessed_v2,
    run_nnunet_t4_preflight_probe_v2,
    stage_nnunet_fold0_train_only_raw_v2,
    stage_nnunet_fold0_val_after_frozen_plan_v2,
    stage_val_gt_segmentations_v2,
    verify_frozen_nnunet_plan_hashes_v2,
    verify_nnunet_plan_equivalence_v2,
    verify_output_isolation_v2,
    write_nnunet_fold0_splits_final_v2,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
MANIFEST_PATH = REPO_ROOT / "data" / "splits" / "brats_gli_2024_5fold_patient_grouped_v1.json"
NNUNET_NB = REPO_ROOT / "research" / "training" / "nnunet_v2_fold0_3d_fullres_pilot_kaggle.ipynb"
NNUNET_SEED2026_NB = REPO_ROOT / "research" / "training" / "nnunet_v2_fold0_3d_fullres_seed2026_kaggle.ipynb"
NNUNET_REVIEW_NB = REPO_ROOT / "research" / "training" / "nnunet_v2_fold0_results_review.ipynb"
NNUNET_STABILITY_REVIEW_NB = REPO_ROOT / "research" / "training" / "nnunet_v2_fold0_seed2026_stability_review.ipynb"


def _save_nii(path: Path, data: np.ndarray, affine: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    nib.save(nib.Nifti1Image(data, affine), str(path))


def _build_synthetic_brats_tree(
    base: Path,
    *,
    shape: Tuple[int, int, int] = (16, 16, 16),
    translation: Tuple[float, float, float] = (0.0, 0.0, 0.0),
) -> Tuple[Path, Dict[str, object]]:
    raw_dir = base / "raw_brats"
    aff = np.diag([-1.0, 1.0, 1.0, 1.0])  # LAS 1mm isotropic
    aff[:3, 3] = list(translation)
    rng = np.random.default_rng(7)

    fold0 = {
        "manifest_id": "synthetic_manifest_v1",
        "manifest_structure_sha256": "a" * 64,
        "fold": 0,
        "train_patients": ["BraTS-GLI-00001", "BraTS-GLI-00002"],
        "val_patients": ["BraTS-GLI-00003", "BraTS-GLI-00004"],
        "test_patients_locked": ["BraTS-GLI-00005"],
        "train_cases": ["BraTS-GLI-00001-100", "BraTS-GLI-00002-100"],
        "val_cases": ["BraTS-GLI-00003-100", "BraTS-GLI-00004-100"],
        "test_cases_locked": ["BraTS-GLI-00005-100"],
        "case_to_patient": {
            "BraTS-GLI-00001-100": "BraTS-GLI-00001",
            "BraTS-GLI-00002-100": "BraTS-GLI-00002",
            "BraTS-GLI-00003-100": "BraTS-GLI-00003",
            "BraTS-GLI-00004-100": "BraTS-GLI-00004",
            "BraTS-GLI-00005-100": "BraTS-GLI-00005",
        },
        "outer_test_locked": True,
    }

    sx, sy, sz = shape
    for cid in fold0["train_cases"] + fold0["val_cases"] + fold0["test_cases_locked"]:
        vol = np.zeros(shape, dtype=np.float32)
        vol[2 : sx - 2, 2 : sy - 2, 2 : sz - 2] = rng.uniform(
            10.0, 100.0, size=(sx - 4, sy - 4, sz - 4)
        ).astype(np.float32)
        for mod in ("t1n", "t1c", "t2w", "t2f"):
            _save_nii(raw_dir / cid / f"{cid}-{mod}.nii", vol, aff)
        seg = np.zeros(shape, dtype=np.uint8)
        # Ensure all 4 foreground classes appear across training & val cases
        seg[4:7, 4:7, 4:7] = 1 if cid in ("BraTS-GLI-00001-100", "BraTS-GLI-00003-100") else 0
        seg[7:10, 7:10, 7:10] = 2
        seg[10:12, 10:12, 10:12] = 3 if cid in ("BraTS-GLI-00001-100", "BraTS-GLI-00002-100", "BraTS-GLI-00003-100") else 0
        seg[4:6, 10:12, 10:12] = 4
        _save_nii(raw_dir / cid / f"{cid}-seg.nii", seg, aff)
    return raw_dir, fold0


# ══════════════════════════════════════════════════════════════════════════════
# TIER 1: SYNTHETIC ADAPTER & REGRESSION TESTS
# ══════════════════════════════════════════════════════════════════════════════


def test_real_fold0_manifest_counts_and_pilot_spec_python310_and_resume() -> None:
    fold0 = load_fold0_manifest_partition_v2(MANIFEST_PATH)
    assert len(fold0["train_patients"]) == 23 and len(fold0["train_cases"]) == 118
    assert len(fold0["val_patients"]) == 8 and len(fold0["val_cases"]) == 41
    assert len(fold0["test_patients_locked"]) == 8 and len(fold0["test_cases_locked"]) == 41
    assert fold0["outer_test_locked"] is True

    spec = build_nnunet_fold0_pilot_spec_v2(fold0=fold0)
    assert spec["official_references"]["package_pin"] == NNUNET_V2_PINNED_SPEC
    assert spec["official_references"]["requires_python"] == ">=3.10"
    assert NNUNET_V2_REQUIRES_PYTHON == ">=3.10"
    assert spec["trainer"] == NNUNET_PILOT_TRAINER
    assert spec["save_every_epochs"] == 1
    assert spec["training_budget_and_schedule"]["total_optimizer_updates"] == 12_500
    assert len(spec["training_budget_and_schedule"]["resume_policy"]["fresh_kaggle_session_requirements"]) >= 4
    assert spec["partition_contract"]["train_only_fingerprinting_and_planning"] is True
    assert spec["partition_contract"]["nnunet_default_random_splits_disabled"] is True


def test_two_phase_zero_leakage_staging_frozen_plan_guard_and_splits_final(tmp_path: Path) -> None:
    raw_dir, fold0 = _build_synthetic_brats_tree(tmp_path)
    nnu_raw = tmp_path / "nnUNet_raw"
    nnu_pp = tmp_path / "nnUNet_preprocessed"

    pa = stage_nnunet_fold0_train_only_raw_v2(
        raw_data_dir=raw_dir, nnunet_raw_root=nnu_raw, fold0=fold0, link_mode="symlink"
    )
    assert pa["n_train_cases_staged"] == 2
    assert pa["n_val_cases_staged"] == 0
    assert pa["n_outer_test_cases_staged"] == 0
    ds_json = json.loads(Path(pa["dataset_json_path"]).read_text(encoding="utf-8"))
    assert ds_json["channel_names"] == NNUNET_CHANNEL_NAMES
    assert ds_json["labels"] == NNUNET_LABELS_MAP
    assert ds_json["numTraining"] == 2

    pp_ds = nnu_pp / NNUNET_DATASET_NAME
    pp_ds.mkdir(parents=True)
    fp_path = pp_ds / "dataset_fingerprint.json"
    pl_path = pp_ds / "nnUNetPlans.json"
    fp_path.write_text(json.dumps({"shapes_after_crop": [[12, 12, 12], [12, 12, 12]]}), encoding="utf-8")
    pl_path.write_text(json.dumps({"configurations": {"3d_fullres": {"patch_size": [128, 128, 128], "batch_size": 2}}}), encoding="utf-8")
    frozen = record_frozen_nnunet_plan_hashes_v2(nnunet_preprocessed_root=nnu_pp)
    assert verify_frozen_nnunet_plan_hashes_v2(frozen)["plans_unchanged"] is True

    pc = stage_nnunet_fold0_val_after_frozen_plan_v2(
        raw_data_dir=raw_dir, nnunet_raw_root=nnu_raw, fold0=fold0, frozen_record=frozen, link_mode="symlink"
    )
    assert pc["n_train_plus_val_staged"] == 4
    assert pc["n_outer_test_staged"] == 0
    assert not any("00005" in p.name for p in (nnu_raw / NNUNET_DATASET_NAME).rglob("*"))

    sp = write_nnunet_fold0_splits_final_v2(nnunet_preprocessed_root=nnu_pp, fold0=fold0)
    assert json.loads(Path(sp["splits_final_path"]).read_text(encoding="utf-8")) == [
        {"train": sorted(fold0["train_cases"]), "val": sorted(fold0["val_cases"])}
    ]

    pl_path.write_text(json.dumps({"configurations": {"3d_fullres": {"patch_size": [96, 96, 96], "batch_size": 2}}}), encoding="utf-8")
    with pytest.raises(RuntimeError, match="DATA LEAKAGE GUARD FAILED"):
        verify_frozen_nnunet_plan_hashes_v2(frozen)


def test_native_eval_rejects_nonfinite_fractional_out_of_range_and_rtol0_affine(tmp_path: Path) -> None:
    """Focused regression tests for strict pre-cast label checks and rtol=0.0 affine checks."""
    # Large translation (200.0 mm) exposes rtol=1e-5 laxity (1e-5*200 = 2e-3 > 1e-4)
    raw_dir, fold0 = _build_synthetic_brats_tree(tmp_path, translation=(200.0, -150.0, 120.0))
    pred_dir = tmp_path / "preds"
    pred_dir.mkdir()
    aff = np.diag([-1.0, 1.0, 1.0, 1.0])
    aff[:3, 3] = [200.0, -150.0, 120.0]

    ref1 = np.asarray(nib.load(str(raw_dir / "BraTS-GLI-00003-100" / "BraTS-GLI-00003-100-seg.nii")).dataobj, dtype=np.uint8)
    ref2 = np.asarray(nib.load(str(raw_dir / "BraTS-GLI-00004-100" / "BraTS-GLI-00004-100-seg.nii")).dataobj, dtype=np.uint8)

    # 1. Valid baseline passes
    _save_nii(pred_dir / "BraTS-GLI-00003-100.nii.gz", ref1, aff)
    _save_nii(pred_dir / "BraTS-GLI-00004-100.nii.gz", ref2, aff)
    ok = evaluate_nnunet_native_predictions_v2(
        pred_dir=pred_dir, raw_data_dir=raw_dir, fold0=fold0, checkpoint_label="valid", n_bootstrap=20
    )
    assert ok["native_geometry_verified_scans"] == 2
    assert ok["affine_check_policy"] == {"rtol": 0.0, "atol": 1e-4}

    # 2. NaN in float prediction mask -> rejected BEFORE integer cast!
    bad_nan = ref1.astype(np.float32)
    bad_nan[0, 0, 0] = np.nan
    _save_nii(pred_dir / "BraTS-GLI-00003-100.nii.gz", bad_nan, aff)
    with pytest.raises(ValueError, match="nonfinite"):
        evaluate_nnunet_native_predictions_v2(
            pred_dir=pred_dir, raw_data_dir=raw_dir, fold0=fold0, checkpoint_label="nan", n_bootstrap=10
        )

    # 3. +Inf in float prediction mask -> rejected!
    bad_inf = ref1.astype(np.float32)
    bad_inf[0, 0, 0] = np.inf
    _save_nii(pred_dir / "BraTS-GLI-00003-100.nii.gz", bad_inf, aff)
    with pytest.raises(ValueError, match="nonfinite"):
        evaluate_nnunet_native_predictions_v2(
            pred_dir=pred_dir, raw_data_dir=raw_dir, fold0=fold0, checkpoint_label="inf", n_bootstrap=10
        )

    # 4. Fractional label (1.4) -> rejected (NOT silently rounded to 1)!
    bad_frac = ref1.astype(np.float32)
    bad_frac[0, 0, 0] = 1.4
    _save_nii(pred_dir / "BraTS-GLI-00003-100.nii.gz", bad_frac, aff)
    with pytest.raises(ValueError, match="fractional"):
        evaluate_nnunet_native_predictions_v2(
            pred_dir=pred_dir, raw_data_dir=raw_dir, fold0=fold0, checkpoint_label="frac", n_bootstrap=10
        )

    # 5. Out-of-range labels (5 and -1) -> rejected!
    for bad_val in (5, -1):
        bad_rng = ref1.astype(np.int16)
        bad_rng[0, 0, 0] = bad_val
        _save_nii(pred_dir / "BraTS-GLI-00003-100.nii.gz", bad_rng, aff)
        with pytest.raises(ValueError, match="out-of-range"):
            evaluate_nnunet_native_predictions_v2(
                pred_dir=pred_dir, raw_data_dir=raw_dir, fold0=fold0, checkpoint_label="oor", n_bootstrap=10
            )

    # 6. Affine drift of 5e-4 on translation 200.0 (would pass rtol=1e-5, MUST fail rtol=0.0, atol=1e-4!)
    drift_aff = aff.copy()
    drift_aff[0, 3] = 200.0005
    assert np.allclose(drift_aff, aff, atol=1e-4)  # Proves default rtol=1e-5 would miss this!
    _save_nii(pred_dir / "BraTS-GLI-00003-100.nii.gz", ref1, drift_aff)
    with pytest.raises(ValueError, match="rtol=0.0"):
        evaluate_nnunet_native_predictions_v2(
            pred_dir=pred_dir, raw_data_dir=raw_dir, fold0=fold0, checkpoint_label="drift", n_bootstrap=10
        )

    # 7. Outer-test prediction in pred_dir -> rejected!
    _save_nii(pred_dir / "BraTS-GLI-00003-100.nii.gz", ref1, aff)
    _save_nii(pred_dir / "BraTS-GLI-00005-100.nii.gz", ref2, aff)
    with pytest.raises(ValueError, match="OUTER-TEST LOCK VIOLATION"):
        evaluate_nnunet_native_predictions_v2(
            pred_dir=pred_dir, raw_data_dir=raw_dir, fold0=fold0, checkpoint_label="leak", n_bootstrap=10
        )


def test_nnunet_kaggle_notebook_is_clean_ast_valid_and_training_off() -> None:
    assert NNUNET_NB.is_file()
    nb = json.loads(NNUNET_NB.read_text(encoding="utf-8"))
    assert sum(len(c.get("outputs", [])) for c in nb["cells"]) == 0
    assert sum(1 for c in nb["cells"] if c.get("execution_count") is not None) == 0
    all_src = ""
    for i, c in enumerate(nb["cells"]):
        if c["cell_type"] == "code":
            src = "".join(c["source"])
            ast.parse(src, filename=f"cell_{i}")
            all_src += "\n" + src
    assert "RUN_TRAINING: bool = False" in all_src
    assert 'NNUNET_PACKAGE_PIN = "nnunetv2==2.6.4"' in all_src
    assert "install_nnunet_save_every_epoch_trainer_v2" in all_src
    assert "sys.version_info >= (3, 10)" in all_src
    assert "stage_nnunet_fold0_train_only_raw_v2" in all_src
    assert "preprocess_val_cases_with_frozen_plans_v2" in all_src
    assert "run_nnunet_t4_preflight_probe_v2" in all_src
    assert "evaluate_nnunet_native_predictions_v2" in all_src


def test_stage_val_gt_segmentations_populates_val_masks_locks_outer_test_and_preserves_plans(tmp_path: Path) -> None:
    """
    Regression test for the Kaggle post-training scoring failure:
    Phase B nnUNetv2_preprocess populates gt_segmentations/ with train masks ONLY.
    stage_val_gt_segmentations_v2 must populate all inner-val native reference masks
    into gt_segmentations/, reject outer-test masks, and keep frozen plan hashes unchanged.
    """
    raw_dir, fold0 = _build_synthetic_brats_tree(tmp_path)
    nnu_raw = tmp_path / "nnUNet_raw"
    nnu_pp = tmp_path / "nnUNet_preprocessed"

    stage_nnunet_fold0_train_only_raw_v2(
        raw_data_dir=raw_dir, nnunet_raw_root=nnu_raw, fold0=fold0, link_mode="copy"
    )
    pp_ds = nnu_pp / NNUNET_DATASET_NAME
    gt_dir = pp_ds / "gt_segmentations"
    gt_dir.mkdir(parents=True)
    # Simulate Phase B: only train masks in gt_segmentations/
    for cid in fold0["train_cases"]:
        src = nnu_raw / NNUNET_DATASET_NAME / "labelsTr" / f"{cid}.nii"
        (gt_dir / f"{cid}.nii").write_bytes(src.read_bytes())

    (pp_ds / "dataset_fingerprint.json").write_text(json.dumps({"shapes_after_crop": [[12, 12, 12]] * 2}), encoding="utf-8")
    (pp_ds / "nnUNetPlans.json").write_text(json.dumps({"configurations": {"3d_fullres": {"patch_size": [128, 128, 128]}}}), encoding="utf-8")
    frozen = record_frozen_nnunet_plan_hashes_v2(nnunet_preprocessed_root=nnu_pp)

    stage_nnunet_fold0_val_after_frozen_plan_v2(
        raw_data_dir=raw_dir, nnunet_raw_root=nnu_raw, fold0=fold0, frozen_record=frozen, link_mode="copy"
    )
    assert not (gt_dir / "BraTS-GLI-00003-100.nii").exists()
    assert not (gt_dir / "BraTS-GLI-00004-100.nii").exists()

    gt_res = stage_val_gt_segmentations_v2(
        nnunet_raw_root=nnu_raw,
        nnunet_preprocessed_root=nnu_pp,
        fold0=fold0,
        frozen_record=frozen,
    )
    assert gt_res["n_val_gt_copied"] == 2
    assert gt_res["n_val_gt_verified"] == 2
    assert gt_res["n_total_gt_segmentations"] == 4
    assert gt_res["n_outer_test_gt_present"] == 0
    assert gt_res["frozen_plan_post_check"]["fingerprint_unchanged"] is True
    assert gt_res["frozen_plan_post_check"]["plans_unchanged"] is True
    for cid in fold0["val_cases"]:
        assert (gt_dir / f"{cid}.nii").is_file()

    # Outer-test mask present in gt_segmentations/ -> immediate lock failure!
    (gt_dir / "BraTS-GLI-00005-100.nii").write_bytes(b"leak")
    with pytest.raises(RuntimeError, match="OUTER-TEST LOCK VIOLATION"):
        stage_val_gt_segmentations_v2(
            nnunet_raw_root=nnu_raw,
            nnunet_preprocessed_root=nnu_pp,
            fold0=fold0,
            frozen_record=frozen,
        )


def test_verify_nnunet_best_vs_final_weights_identical_and_differing(tmp_path: Path) -> None:
    import torch

    d_same = tmp_path / "same"
    d_same.mkdir()
    w = {"layer.weight": torch.tensor([[1.0, -2.0], [3.0, 4.0]], dtype=torch.float32)}
    ck = {"network_weights": w, "current_epoch": 50, "_best_ema": 0.7369}
    torch.save(ck, d_same / "checkpoint_best.pth")
    torch.save(ck, d_same / "checkpoint_final.pth")
    res_same = verify_nnunet_best_vs_final_weights_v2(d_same)
    assert res_same["weights_identical"] is True
    assert res_same["n_differing_tensors"] == 0
    assert res_same["max_abs_weight_diff"] == 0.0
    assert res_same["additional_inference_required"] is False

    d_diff = tmp_path / "diff"
    d_diff.mkdir()
    w2 = {"layer.weight": torch.tensor([[1.0, -2.0], [3.0, 4.25]], dtype=torch.float32)}
    torch.save({"network_weights": w, "current_epoch": 42, "_best_ema": 0.74}, d_diff / "checkpoint_best.pth")
    torch.save({"network_weights": w2, "current_epoch": 50, "_best_ema": 0.74}, d_diff / "checkpoint_final.pth")
    res_diff = verify_nnunet_best_vs_final_weights_v2(d_diff)
    assert res_diff["weights_identical"] is False
    assert res_diff["n_differing_tensors"] == 1
    assert res_diff["max_abs_weight_diff"] == pytest.approx(0.25)
    assert res_diff["additional_inference_required"] is True


def test_nnunet_results_review_notebook_is_clean_and_ast_valid() -> None:
    assert NNUNET_REVIEW_NB.is_file()
    nb = json.loads(NNUNET_REVIEW_NB.read_text(encoding="utf-8"))
    assert sum(len(c.get("outputs", [])) for c in nb["cells"]) == 0
    assert sum(1 for c in nb["cells"] if c.get("execution_count") is not None) == 0
    all_src = ""
    for i, c in enumerate(nb["cells"]):
        if c["cell_type"] == "code":
            src = "".join(c["source"])
            ast.parse(src, filename=f"review_cell_{i}")
            all_src += "\n" + src
    assert "verify_nnunet_recovered_artifacts_v2" in all_src
    assert "verify_nnunet_best_vs_final_weights_v2" in all_src
    assert "build_nnunet_vs_m3e_recovery_summary_v2" in all_src
    assert "select_nnunet_review_examples_v2" in all_src
    assert "m3e_best_optimizer_updates" in all_src
    assert "hd95_penalized_mm" in all_src
    assert "nnUNetv2_train" not in all_src  # Strictly evaluation-only recovery!

    # Reporting-accuracy guard: M3E best is ep 17 (2,006 updates = 17x118), not 3,186
    rec_src = (REPO_ROOT / "src" / "cranovision" / "analysis" / "nnunet_fold0_recovery_v2.py").read_text(encoding="utf-8")
    assert "ep 17 / 2,006 upd" in rec_src
    assert "CE x5, 3,186 upd" not in rec_src


def test_recovered_kaggle_fold0_artifacts_integrity_and_weight_identity_if_present() -> None:
    rec_root = REPO_ROOT / "outputs" / "nnunet_fold0_kaggle_recovered"
    if not rec_root.is_dir():
        pytest.skip("Local private recovered nnU-Net Kaggle artifacts not present.")
    integrity = verify_nnunet_recovered_artifacts_v2(
        recovered_root=rec_root,
        manifest_path=MANIFEST_PATH,
    )
    assert integrity["all_checks_passed"] is True
    assert integrity["n_recovered_files_verified"] == integrity["n_recovered_files_expected"]
    assert integrity["frozen_plan_check"]["fingerprint_unchanged"] is True
    assert integrity["frozen_plan_check"]["plans_unchanged"] is True
    assert integrity["splits_final_exact_fold0_match"] is True
    assert integrity["n_saved_val_predictions"] == 41
    assert integrity["outer_test_locked"] is True

    res_fold0 = (
        rec_root
        / "outputs"
        / "nnunet_v2_fold0_pilot"
        / "nnUNet_results"
        / NNUNET_DATASET_NAME
        / f"{NNUNET_PILOT_TRAINER}__nnUNetPlans__3d_fullres"
        / "fold_0"
    )
    wc = verify_nnunet_best_vs_final_weights_v2(res_fold0)
    assert wc["weights_identical"] is True
    assert wc["n_differing_tensors"] == 0
    assert wc["max_abs_weight_diff"] == 0.0
    assert wc["additional_inference_required"] is False


# ══════════════════════════════════════════════════════════════════════════════
# TIER 2: TINY REAL nnunetv2==2.6.4 FRAMEWORK INTEGRATION CHECK
# (Distinct from full real-BraTS Kaggle T4 execution!)
# ══════════════════════════════════════════════════════════════════════════════


def test_real_nnunetv2_264_preprocessing_trainer_step_checkpoint_resume_and_export(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    Real nnunetv2==2.6.4 integration check on tiny synthetic 32x32x32 volumes:
      1. Train-only extract_fingerprint -> plan_experiment -> preprocess (3d_fullres)
      2. Frozen plan SHA-256 lock + real DefaultPreprocessor val preprocessing
      3. Register nnUNetTrainer_50epochs_SaveEveryEpoch (num_epochs=50, save_every=1)
      4. Actual trainer.train_step preflight (DeepSupervisionWrapper + DC_and_CE_loss)
      5. Checkpoint save + fresh trainer load_checkpoint restoration (epoch/LR/EMA/weights)
      6. Real NibabelIOWithReorient native-space round-trip export + strict metrics_v2 eval
    """
    try:
        ver = importlib.metadata.version("nnunetv2")
    except importlib.metadata.PackageNotFoundError:
        pytest.skip("nnunetv2==2.6.4 not installed in this environment.")
    assert ver == "2.6.4", f"Expected pinned nnunetv2==2.6.4, got {ver}"

    raw_dir, fold0 = _build_synthetic_brats_tree(tmp_path, shape=(32, 32, 32), translation=(100.0, -80.0, 60.0))
    nnu_raw = tmp_path / "nnUNet_raw"
    nnu_pp = tmp_path / "nnUNet_preprocessed"
    nnu_res = tmp_path / "nnUNet_results"
    for d in (nnu_raw, nnu_pp, nnu_res):
        d.mkdir(parents=True)

    # Point nnunetv2 paths cleanly to tmp_path
    monkeypatch.setenv("nnUNet_raw", str(nnu_raw))
    monkeypatch.setenv("nnUNet_preprocessed", str(nnu_pp))
    monkeypatch.setenv("nnUNet_results", str(nnu_res))
    import nnunetv2.paths as nnu_paths
    import nnunetv2.experiment_planning.plan_and_preprocess_api as pp_api

    monkeypatch.setattr(nnu_paths, "nnUNet_raw", str(nnu_raw))
    monkeypatch.setattr(nnu_paths, "nnUNet_preprocessed", str(nnu_pp))
    monkeypatch.setattr(nnu_paths, "nnUNet_results", str(nnu_res))
    monkeypatch.setattr(pp_api, "nnUNet_raw", str(nnu_raw))
    monkeypatch.setattr(pp_api, "nnUNet_preprocessed", str(nnu_pp))

    # 1. Phase A: Train-only staging (2 train cases ONLY)
    stage_nnunet_fold0_train_only_raw_v2(
        raw_data_dir=raw_dir, nnunet_raw_root=nnu_raw, fold0=fold0, link_mode="copy"
    )

    # Real nnunetv2==2.6.4 train-only fingerprint -> plan -> train preprocess
    pp_api.extract_fingerprint_dataset(NNUNET_DATASET_ID, num_processes=1, check_dataset_integrity=True)
    pp_api.plan_experiment_dataset(NNUNET_DATASET_ID, gpu_memory_target_in_gb=8.0)
    pp_api.preprocess_dataset(NNUNET_DATASET_ID, configurations=("3d_fullres",), num_processes=(1,))

    frozen = record_frozen_nnunet_plan_hashes_v2(nnunet_preprocessed_root=nnu_pp)
    assert frozen["n_fingerprinted_shapes"] == 2  # Strictly train-only!
    assert "3d_fullres" in frozen["configurations_planned"]

    # 2. Phase C: Stage val cases + real DefaultPreprocessor using FROZEN plans
    # Confirm Phase B populated gt_segmentations/ with train masks ONLY (reproducing Kaggle failure mode)
    gt_dir = nnu_pp / NNUNET_DATASET_NAME / "gt_segmentations"
    assert sorted(p.name for p in gt_dir.glob("*.nii")) == [f"{c}.nii" for c in sorted(fold0["train_cases"])]

    stage_nnunet_fold0_val_after_frozen_plan_v2(
        raw_data_dir=raw_dir, nnunet_raw_root=nnu_raw, fold0=fold0, frozen_record=frozen, link_mode="copy"
    )
    val_pp = preprocess_val_cases_with_frozen_plans_v2(
        nnunet_raw_root=nnu_raw,
        nnunet_preprocessed_root=nnu_pp,
        fold0=fold0,
        frozen_record=frozen,
        configuration_name="3d_fullres",
    )
    assert val_pp["n_val_cases_preprocessed"] == 2
    assert val_pp["gt_segmentations_staging"]["n_val_gt_copied"] == 2
    assert val_pp["gt_segmentations_staging"]["n_val_gt_verified"] == 2
    assert val_pp["gt_segmentations_staging"]["n_total_gt_segmentations"] == 4
    assert val_pp["gt_segmentations_staging"]["n_outer_test_gt_present"] == 0
    assert sorted(p.name for p in gt_dir.glob("*.nii")) == [
        f"{c}.nii" for c in sorted(fold0["train_cases"] + fold0["val_cases"])
    ]
    assert val_pp["frozen_plan_post_check"]["fingerprint_unchanged"] is True
    assert val_pp["frozen_plan_post_check"]["plans_unchanged"] is True

    splits_info = write_nnunet_fold0_splits_final_v2(nnunet_preprocessed_root=nnu_pp, fold0=fold0)
    assert splits_info["fold0_train_cases"] == 2 and splits_info["fold0_val_cases"] == 2

    # 3. Register custom SaveEveryEpoch trainer & run actual trainer.train_step preflight
    reg = install_nnunet_save_every_epoch_trainer_v2()
    assert reg["trainer_name"] == NNUNET_PILOT_TRAINER

    probe = run_nnunet_t4_preflight_probe_v2(
        nnunet_preprocessed_root=nnu_pp,
        configuration_name="3d_fullres",
        trainer_name=NNUNET_PILOT_TRAINER,
        n_warmup=1,
        n_timed=2,
        device_str="cpu",  # Fast deterministic CPU check for tiny 32^3 integration
    )
    assert probe["trainer_config"]["uses_actual_trainer_train_step"] is True
    assert probe["trainer_config"]["num_epochs"] == 50
    assert probe["trainer_config"]["save_every"] == 1
    assert probe["trainer_config"]["deep_supervision_enabled"] is True
    assert "DeepSupervision" in probe["trainer_config"]["loss_class"]
    assert probe["measured_model_step"]["last_step_loss_finite"] is True
    assert "model_step_only_full_pilot_hours" in probe["estimated_end_to_end_runtime"]

    # 4. Verify real checkpoint save & restoration (epoch, num_epochs=50 PolyLR, EMA, weights)
    import torch
    from nnunetv2.training.nnUNetTrainer.variants.training_length.nnUNetTrainer_50epochs_SaveEveryEpoch import (
        nnUNetTrainer_50epochs_SaveEveryEpoch,
    )

    plans = json.loads((nnu_pp / NNUNET_DATASET_NAME / "nnUNetPlans.json").read_text(encoding="utf-8"))
    ds_json = json.loads((nnu_pp / NNUNET_DATASET_NAME / "dataset.json").read_text(encoding="utf-8"))

    t1 = nnUNetTrainer_50epochs_SaveEveryEpoch(plans, "3d_fullres", 0, ds_json, device=torch.device("cpu"))
    t1.initialize()
    t1.current_epoch = 7  # Completed epoch 7 (saved inside on_epoch_end before current_epoch += 1)
    t1._best_ema = 0.6123
    expected_resumed_lr = float(t1.initial_lr) * ((1.0 - 8.0 / 50.0) ** 0.9)
    ckpt_p = tmp_path / "checkpoint_latest.pth"
    t1.save_checkpoint(str(ckpt_p))
    w1_ref = next(t1.network.parameters()).detach().clone()

    t2 = nnUNetTrainer_50epochs_SaveEveryEpoch(plans, "3d_fullres", 0, ds_json, device=torch.device("cpu"))
    t2.initialize()
    t2.load_checkpoint(str(ckpt_p))
    t2.lr_scheduler.step(t2.current_epoch)
    assert t2.current_epoch == 8  # Resumes at next epoch (7 + 1) without repeating epoch 7
    assert t2.num_epochs == 50
    assert t2.save_every == 1
    assert abs(float(t2._best_ema) - 0.6123) < 1e-6
    assert abs(float(t2.optimizer.param_groups[0]["lr"]) - expected_resumed_lr) < 1e-10
    assert torch.equal(next(t2.network.parameters()).detach(), w1_ref)

    # 5. Real NibabelIOWithReorient native-space export round-trip + nnU-Net compute_metrics_on_folder + strict metrics_v2 eval
    from nnunetv2.evaluation.evaluate_predictions import compute_metrics_on_folder
    from nnunetv2.imageio.nibabel_reader_writer import NibabelIOWithReorient
    from nnunetv2.utilities.label_handling.label_handling import LabelManager

    rw = NibabelIOWithReorient()
    pred_dir = tmp_path / "exported_native_preds"
    pred_dir.mkdir()
    for cid in fold0["val_cases"]:
        img_files = [str(nnu_raw / NNUNET_DATASET_NAME / "imagesTr" / f"{cid}_{ch:04d}.nii") for ch in range(4)]
        seg_file = str(nnu_raw / NNUNET_DATASET_NAME / "labelsTr" / f"{cid}.nii")
        _imgs, props = rw.read_images(img_files)
        seg_reoriented, _ = rw.read_seg(seg_file)
        # Export segmentation back to native space via NibabelIOWithReorient.write_seg (.nii matching dataset.json)
        rw.write_seg(seg_reoriented[0].astype(np.uint8), str(pred_dir / f"{cid}.nii"), props)

    # Prove nnU-Net's exact post-training scoring call succeeds against Phase-C populated gt_segmentations/
    lm = LabelManager(ds_json["labels"], regions_class_order=None)
    nnu_summary = compute_metrics_on_folder(
        folder_ref=str(gt_dir),
        folder_pred=str(pred_dir),
        output_file=str(pred_dir / "summary.json"),
        image_reader_writer=rw,
        file_ending=".nii",
        regions_or_labels=lm.foreground_labels,
        ignore_label=lm.ignore_label,
        num_processes=1,
    )
    assert (pred_dir / "summary.json").is_file()
    assert nnu_summary["foreground_mean"]["Dice"] == pytest.approx(1.0)

    eval_out = evaluate_nnunet_native_predictions_v2(
        pred_dir=pred_dir,
        raw_data_dir=raw_dir,
        fold0=fold0,
        checkpoint_label="real_nnunetv2_export_roundtrip",
        n_bootstrap=20,
    )
    assert eval_out["native_geometry_verified_scans"] == 2
    assert eval_out["cohort_metrics_v2"]["primary_macro_4"]["dice_all"]["patient_averaged"]["mean"] == pytest.approx(1.0)

    # 6. Real nnunetv2==2.6.4 seed propagation check (model init, patch sampling, and augmentation workers)
    reg_2026 = install_nnunet_seeded_save_every_epoch_trainer_v2(seed=NNUNET_REPRO_SEED_DEFAULT)
    reg_2027 = install_nnunet_seeded_save_every_epoch_trainer_v2(seed=2027)
    assert reg_2026["trainer_name"] == NNUNET_REPRO_TRAINER_SEED2026
    assert reg_2027["trainer_name"] == "nnUNetTrainer_50epochs_SaveEveryEpoch_Seed2027"

    from nnunetv2.training.nnUNetTrainer.variants.training_length.nnUNetTrainer_50epochs_SaveEveryEpoch_Seed2026 import (
        nnUNetTrainer_50epochs_SaveEveryEpoch_Seed2026,
    )
    from nnunetv2.training.nnUNetTrainer.variants.training_length.nnUNetTrainer_50epochs_SaveEveryEpoch_Seed2027 import (
        nnUNetTrainer_50epochs_SaveEveryEpoch_Seed2027,
    )

    # (a) Model initialization: identical initial weights for same seed, distinct for different seeds
    s26_a = nnUNetTrainer_50epochs_SaveEveryEpoch_Seed2026(plans, "3d_fullres", 0, ds_json, device=torch.device("cpu"))
    s26_a.initialize()
    s26_b = nnUNetTrainer_50epochs_SaveEveryEpoch_Seed2026(plans, "3d_fullres", 0, ds_json, device=torch.device("cpu"))
    s26_b.initialize()
    s27 = nnUNetTrainer_50epochs_SaveEveryEpoch_Seed2027(plans, "3d_fullres", 0, ds_json, device=torch.device("cpu"))
    s27.initialize()

    assert s26_a.num_epochs == 50 and s26_a.save_every == 1
    assert s26_a.cranovision_seed == 2026 and s27.cranovision_seed == 2027
    for p_a, p_b in zip(s26_a.network.parameters(), s26_b.network.parameters()):
        assert torch.equal(p_a.detach(), p_b.detach()), "Same explicit seed must yield identical initial weights!"
    assert any(
        not torch.equal(p_a.detach(), p_c.detach())
        for p_a, p_c in zip(s26_a.network.parameters(), s27.network.parameters())
    ), "Distinct explicit seeds must yield distinct initial weights!"

    # (b) Patch sampling & augmentation propagation (single-threaded n_proc_DA=0 -> exact deterministic replay)
    monkeypatch.setenv("nnUNet_n_proc_DA", "0")
    dl_tr_26a, _ = s26_a.get_dataloaders()
    b_26a = next(dl_tr_26a)
    dl_tr_26b, _ = s26_b.get_dataloaders()
    b_26b = next(dl_tr_26b)
    dl_tr_27, _ = s27.get_dataloaders()
    b_27 = next(dl_tr_27)

    assert torch.equal(b_26a["data"], b_26b["data"]), "Same explicit seed must yield identical sampled/augmented batch!"
    assert not torch.equal(b_26a["data"], b_27["data"]), "Distinct explicit seeds must yield distinct sampled/augmented batches!"

    # (c) Multi-process NonDetMultiThreadedAugmenter worker seeds (n_proc_DA=2 -> explicit non-None distinct seeds)
    monkeypatch.setenv("nnUNet_n_proc_DA", "2")
    mp_tr_26, mp_va_26 = s26_a.get_dataloaders()
    try:
        expected_ws = derive_nnunet_worker_seeds_v2(2026, n_train_workers=2, n_val_workers=1)
        assert mp_tr_26.seeds == expected_ws["train_worker_seeds"]
        assert mp_va_26.seeds == expected_ws["val_worker_seeds"]
        assert len(mp_tr_26.seeds) == 2 and all(isinstance(s, int) for s in mp_tr_26.seeds)
        assert len(set(mp_tr_26.seeds + mp_va_26.seeds)) == 3
    finally:
        mp_tr_26._finish()
        mp_va_26._finish()


# ══════════════════════════════════════════════════════════════════════════════
# TIER 3: ADDITIONAL-SEED REPRODUCIBILITY, ISOLATION, MONAI-FREE IMPORT & HYGIENE
# ══════════════════════════════════════════════════════════════════════════════


def test_monai_free_import_of_nnunet_pilot_and_recovery_modules() -> None:
    """Verify nnU-Net pilot & recovery modules import cleanly when MONAI is unavailable."""
    import subprocess
    import sys

    code = (
        "import sys; sys.modules['monai'] = None; "
        "from src.cranovision.training.nnunet_v2_fold0_pilot import install_nnunet_seeded_save_every_epoch_trainer_v2; "
        "from src.cranovision.analysis.nnunet_fold0_recovery_v2 import compare_nnunet_fold0_seeds_v2; "
        "print('MONAI_FREE_OK')"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=True,
    )
    assert "MONAI_FREE_OK" in proc.stdout


def test_output_isolation_and_original_seed_audit_contract(tmp_path: Path) -> None:
    assert NNUNET_ORIGINAL_PILOT_SEED_AUDIT_V2["explicit_training_seed"] is None
    assert NNUNET_ORIGINAL_PILOT_SEED_AUDIT_V2["matches_attention_unet_seed_42"] is False
    assert NNUNET_ORIGINAL_PILOT_SEED_AUDIT_V2["dataloader_worker_seeds"] is None
    assert NNUNET_ORIGINAL_PILOT_SEED_AUDIT_V2["cudnn_deterministic"] is False
    assert NNUNET_ORIGINAL_PILOT_SEED_AUDIT_V2["cudnn_benchmark"] is True

    orig = tmp_path / "nnunet_v2_fold0_pilot"
    iso = tmp_path / "nnunet_v2_fold0_pilot_seed2026"
    ok = verify_output_isolation_v2(
        new_work_root=iso,
        reference_work_root=orig,
        new_trainer=NNUNET_REPRO_TRAINER_SEED2026,
        reference_trainer=NNUNET_PILOT_TRAINER,
    )
    assert ok["isolated"] is True

    with pytest.raises(RuntimeError, match="OUTPUT ISOLATION VIOLATION"):
        verify_output_isolation_v2(new_work_root=orig, reference_work_root=orig, new_trainer=NNUNET_REPRO_TRAINER_SEED2026)
    with pytest.raises(RuntimeError, match="OUTPUT ISOLATION VIOLATION"):
        verify_output_isolation_v2(new_work_root=orig / "nested", reference_work_root=orig, new_trainer=NNUNET_REPRO_TRAINER_SEED2026)
    with pytest.raises(RuntimeError, match="OUTPUT ISOLATION VIOLATION"):
        verify_output_isolation_v2(new_work_root=iso, reference_work_root=orig, new_trainer=NNUNET_PILOT_TRAINER)


def test_plan_equivalence_and_frozen_preprocessed_reuse_and_gt_completeness(tmp_path: Path) -> None:
    # 1. Verify against real recovered frozen plans if present locally
    rec_pp = REPO_ROOT / "outputs" / "nnunet_fold0_kaggle_recovered" / "outputs" / "nnunet_v2_fold0_pilot" / "nnUNet_preprocessed"
    if (rec_pp / NNUNET_DATASET_NAME / "nnUNetPlans.json").is_file():
        eq_real = verify_nnunet_plan_equivalence_v2(nnunet_preprocessed_root=rec_pp)
        assert eq_real["plan_equivalent"] is True
        assert eq_real["fingerprint_sha256_identical"] is True
        assert eq_real["plans_sha256_identical"] is True

    # 2. Synthetic plan equivalence + reuse + incomplete gt_segmentations rejection
    _, fold0 = _build_synthetic_brats_tree(tmp_path)
    cand_root = tmp_path / "cand_pp"
    cand_ds = cand_root / NNUNET_DATASET_NAME
    (cand_ds / "nnUNetPlans_3d_fullres").mkdir(parents=True)
    (cand_ds / "gt_segmentations").mkdir(parents=True)

    ref_contract = json.loads(json.dumps(NNUNET_FOLD0_REFERENCE_PLAN_CONTRACT_V2))
    ref_contract["n_fingerprinted_shapes"] = 2
    fp_obj = {"shapes_after_crop": [[16, 16, 16], [16, 16, 16]]}
    pl_obj = {
        "dataset_name": ref_contract["dataset_name"],
        "plans_name": ref_contract["plans_name"],
        "image_reader_writer": ref_contract["image_reader_writer"],
        "original_median_spacing_after_transp": ref_contract["original_median_spacing_after_transp"],
        "original_median_shape_after_transp": ref_contract["original_median_shape_after_transp"],
        "transpose_forward": ref_contract["transpose_forward"],
        "transpose_backward": ref_contract["transpose_backward"],
        "configurations": {"3d_fullres": ref_contract["configuration_3d_fullres"]},
        "foreground_intensity_properties_per_channel": ref_contract["foreground_intensity_properties_per_channel"],
    }
    (cand_ds / "dataset_fingerprint.json").write_text(json.dumps(fp_obj), encoding="utf-8")
    (cand_ds / "nnUNetPlans.json").write_text(json.dumps(pl_obj), encoding="utf-8")
    (cand_ds / "splits_final.json").write_text(
        json.dumps([{"train": sorted(fold0["train_cases"]), "val": sorted(fold0["val_cases"])}]),
        encoding="utf-8",
    )
    for cid in fold0["train_cases"] + fold0["val_cases"]:
        (cand_ds / "nnUNetPlans_3d_fullres" / f"{cid}.pkl").write_bytes(b"ok")
    # Missing val masks in gt_segmentations -> reuse MUST reject!
    for cid in fold0["train_cases"]:
        (cand_ds / "gt_segmentations" / f"{cid}.nii").write_bytes(b"ok")

    target_root = tmp_path / "target_pp"
    res_incomplete = resolve_or_reuse_frozen_nnunet_preprocessed_v2(
        candidate_preprocessed_roots=[cand_root],
        target_preprocessed_root=target_root,
        fold0=fold0,
        reference_contract=ref_contract,
    )
    assert res_incomplete["reused"] is False

    # Populate missing val masks -> reuse succeeds!
    for cid in fold0["val_cases"]:
        (cand_ds / "gt_segmentations" / f"{cid}.nii").write_bytes(b"ok")
    res_ok = resolve_or_reuse_frozen_nnunet_preprocessed_v2(
        candidate_preprocessed_roots=[cand_root],
        target_preprocessed_root=target_root,
        fold0=fold0,
        reference_contract=ref_contract,
    )
    assert res_ok["reused"] is True
    assert res_ok["outer_test_locked"] is True
    assert res_ok["n_gt_segmentations_verified"] == 4

    # Mutate patch_size -> plan equivalence MUST fail!
    pl_bad = json.loads(json.dumps(pl_obj))
    pl_bad["configurations"]["3d_fullres"]["patch_size"] = [128, 128, 128]
    (cand_ds / "nnUNetPlans.json").write_text(json.dumps(pl_bad), encoding="utf-8")
    with pytest.raises(RuntimeError, match="PLAN EQUIVALENCE CHECK FAILED"):
        verify_nnunet_plan_equivalence_v2(nnunet_preprocessed_root=cand_root, reference_contract=ref_contract)


def test_two_seed_comparison_schema_and_non_winning_seed_policy() -> None:
    seed_b = json.loads(json.dumps(NNUNET_ORIGINAL_FOLD0_PILOT_REFERENCE_SUMMARY_V2))
    seed_b["run_label"] = "seed2026_synthetic_check"
    seed_b["explicit_seed"] = 2026
    seed_b["macro_4"]["dice_all"] = 0.752137
    seed_b["regions"]["ET"]["hd95_defined_n_scans"] = 25
    seed_b["regions"]["ET"]["empty_pred_fn_scans"] = 7

    comp = compare_nnunet_fold0_seeds_v2(
        seed_a=NNUNET_ORIGINAL_FOLD0_PILOT_REFERENCE_SUMMARY_V2,
        seed_b=seed_b,
        seed_a_label="original_unseeded",
        seed_b_label="seed2026",
        seed_a_explicit_seed=None,
        seed_b_explicit_seed=2026,
    )
    assert comp["reproducibility_policy"] == "REPORT_BOTH_SEEDS_DO_NOT_SELECT_WINNING_SEED_AS_UNBIASED_BENCHMARK"
    assert comp["selected_winning_seed"] is None
    assert comp["outer_test_locked"] is True
    assert comp["macro_4_comparison"]["delta_dice_all"] == pytest.approx(0.006, abs=1e-6)
    assert len(comp["region_comparison"]) == 6
    et_row = next(r for r in comp["region_comparison"] if r["region"] == "ET")
    assert et_row["seed_a_hd95_defined_n_scans"] == 23 and et_row["seed_a_hd95_defined_n_patients"] == 4
    assert et_row["seed_a_hd95_penalized_mm"] == 87.98
    assert et_row["seed_b_hd95_defined_n_scans"] == 25 and et_row["seed_b_empty_pred_fn_scans"] == 7
    assert len(comp["patient_comparison"]) == 8


def test_seed2026_notebook_freeze_calls_use_real_helper_api(tmp_path: Path) -> None:
    """Execute both live notebook freeze calls, including the fresh Kaggle path."""
    pp_dir = tmp_path / NNUNET_DATASET_NAME
    pp_dir.mkdir()
    (pp_dir / "dataset_fingerprint.json").write_text(
        json.dumps({"shapes_after_crop": [[32, 32, 32]]}), encoding="utf-8"
    )
    (pp_dir / "nnUNetPlans.json").write_text(
        json.dumps({"configurations": {"3d_fullres": {}}}), encoding="utf-8"
    )
    nb = json.loads(NNUNET_SEED2026_NB.read_text(encoding="utf-8"))
    calls = [
        node
        for cell in nb["cells"] if cell["cell_type"] == "code"
        for node in ast.walk(ast.parse("".join(cell["source"])))
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
        and node.func.id == "record_frozen_nnunet_plan_hashes_v2"
    ]
    assert len(calls) == 2
    ns = {
        "record_frozen_nnunet_plan_hashes_v2": record_frozen_nnunet_plan_hashes_v2,
        "NNUNET_PREPROCESSED": tmp_path,
        "NNUNET_DATASET_NAME": NNUNET_DATASET_NAME,
        "frozen_hash_file": pp_dir / "cranovision_frozen_train_plan_hashes.json",
    }
    for call in calls:
        record = eval(compile(ast.Expression(body=call), "notebook_freeze_call", "eval"), ns)
        saved = json.loads(ns["frozen_hash_file"].read_text(encoding="utf-8"))
        assert saved == record
        assert record["n_fingerprinted_shapes"] == 1
        assert verify_frozen_nnunet_plan_hashes_v2(record)["plans_unchanged"] is True


def test_nnunet_seed2026_kaggle_notebook_is_clean_ast_valid_and_training_off() -> None:
    assert NNUNET_SEED2026_NB.is_file()
    nb = json.loads(NNUNET_SEED2026_NB.read_text(encoding="utf-8"))
    assert sum(len(c.get("outputs", [])) for c in nb["cells"]) == 0
    assert sum(1 for c in nb["cells"] if c.get("execution_count") is not None) == 0
    all_src = ""
    for i, c in enumerate(nb["cells"]):
        if c["cell_type"] == "code":
            src = "".join(c["source"])
            ast.parse(src, filename=f"seed2026_cell_{i}")
            all_src += "\n" + src
    assert "REPRO_SEED: int = 2026" in all_src
    assert "RUN_TRAINING: bool = False" in all_src
    assert "RUN_NATIVE_VAL_EVAL: bool = True" in all_src
    assert 'NNUNET_PACKAGE_PIN = "nnunetv2==2.6.4"' in all_src
    assert "install_nnunet_seeded_save_every_epoch_trainer_v2" in all_src
    assert "verify_output_isolation_v2" in all_src
    assert "resolve_or_reuse_frozen_nnunet_preprocessed_v2" in all_src
    assert "verify_nnunet_plan_equivalence_v2" in all_src
    assert "stage_val_gt_segmentations_v2" in all_src
    assert "checkpoint_best.pth" in all_src and "checkpoint_final.pth" in all_src
    assert "compare_nnunet_fold0_seeds_v2" in all_src


def test_nnunet_seed2026_stability_review_notebook_is_clean_and_ast_valid() -> None:
    assert NNUNET_STABILITY_REVIEW_NB.is_file()
    nb = json.loads(NNUNET_STABILITY_REVIEW_NB.read_text(encoding="utf-8"))
    assert sum(len(c.get("outputs", [])) for c in nb["cells"]) == 0
    assert sum(1 for c in nb["cells"] if c.get("execution_count") is not None) == 0
    all_src = ""
    for i, c in enumerate(nb["cells"]):
        if c["cell_type"] == "code":
            src = "".join(c["source"])
            ast.parse(src, filename=f"stability_review_cell_{i}")
            all_src += "\n" + src
    assert "verify_two_seed_recovered_artifacts_v2" in all_src
    assert "build_two_seed_stability_summary_v2" in all_src
    assert "selected_winning_seed" in all_src
    assert "provenance_verification_complete" in all_src
    assert "nnUNetv2_train" not in all_src
    assert "nnUNetv2_predict" not in all_src


def test_two_seed_stability_et_miss_and_provenance_if_recovered_present() -> None:
    orig_root = REPO_ROOT / "outputs" / "nnunet_fold0_kaggle_recovered"
    seed_root = REPO_ROOT / "outputs" / "nnunet_seed2026_kaggle_recovered"
    prov_path = REPO_ROOT / "outputs" / "brats_provenance_review" / "research_findings.json"
    if not (orig_root.is_dir() and seed_root.is_dir() and prov_path.is_file()):
        pytest.skip("Local recovered two-seed or provenance artifacts not present.")

    from src.cranovision.analysis.nnunet_seed_stability_v2 import (
        analyze_et_misses_two_seed_v2,
        load_brats_provenance_findings_v2,
        verify_two_seed_recovered_artifacts_v2,
    )

    integ = verify_two_seed_recovered_artifacts_v2(
        orig_recovered_root=orig_root,
        seed_recovered_root=seed_root,
        manifest_path=MANIFEST_PATH,
    )
    assert integ["all_checks_passed"] is True
    assert integ["outer_test_locked"] is True
    assert integ["original_run"]["explicit_seed"] is None
    assert integ["seed2026_run"]["explicit_seed"] == 2026
    assert integ["cross_run_parity"]["n_weight_tensors_differing_between_runs"] == 291

    fold0 = load_fold0_manifest_partition_v2(MANIFEST_PATH)
    orig_val = (
        orig_root
        / "outputs"
        / "nnunet_v2_fold0_pilot"
        / "nnUNet_results"
        / NNUNET_DATASET_NAME
        / f"{NNUNET_PILOT_TRAINER}__nnUNetPlans__3d_fullres"
        / "fold_0"
        / "validation"
    )
    seed_val = (
        seed_root
        / "outputs"
        / "nnunet_v2_fold0_pilot_seed2026"
        / "nnUNet_results"
        / NNUNET_DATASET_NAME
        / f"{NNUNET_REPRO_TRAINER_SEED2026}__nnUNetPlans__3d_fullres"
        / "fold_0"
        / "validation"
    )
    et = analyze_et_misses_two_seed_v2(
        orig_pred_dir=orig_val,
        seed_pred_dir=seed_val,
        raw_data_dir=REPO_ROOT / "data" / "raw" / "BraTS2024_small_dataset",
        fold0=fold0,
    )
    assert et["exact_same_9_scans_missed"] is True
    assert et["n_recurring_empty_misses"] == 9
    assert et["n_recurring_miss_patient_groups"] == 5
    assert et["recurring_miss_patient_group_ids"] == [
        "BraTS-GLI-02092",
        "BraTS-GLI-02103",
        "BraTS-GLI-02199",
        "BraTS-GLI-02244",
        "BraTS-GLI-02247",
    ]
    assert et["recurring_miss_confusion_patterns"]["bg_predominant_case_ids"] == ["BraTS-GLI-02103-102"]
    assert et["recurring_miss_confusion_patterns"]["netc_confused_voxels_original"] == 0
    assert et["recurring_miss_confusion_patterns"]["netc_confused_voxels_seed2026"] == 0

    doc_txt = (REPO_ROOT / "research" / "training" / "NNUNET_V2_FOLD0_SEED2026_STABILITY_REVIEW.md").read_text(encoding="utf-8")
    assert "FIVE patient-ID groups" in doc_txt
    assert "confirms under-training" not in doc_txt.lower()
    assert "vascular" not in doc_txt.lower()
    assert "consecutive visit" not in doc_txt.lower()
    assert "coupled training-budget and PolyLR-horizon" in doc_txt
    assert "not guaranteed" in doc_txt.lower()

    prov = load_brats_provenance_findings_v2(prov_path)
    assert prov["provenance_verification_complete"] is False
    assert prov["official_label_correction"]["date"] == "2024-06-17"
    assert prov["kaggle_mirror"]["official_release_identity"] == "unverified"
