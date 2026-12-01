"""
CranioVision — Focused Synthetic/Local Tests for nnU-Net v2 Fold 0 Pilot Adapter.

Uses small synthetic BraTS-format NIfTI fixtures in tmp_path — does NOT copy the
full raw BraTS dataset, does NOT run GPU training, and does NOT touch existing
splits, checkpoints, or results.
"""
from __future__ import annotations

import ast
import json
from pathlib import Path
from typing import Dict, Tuple

import nibabel as nib
import numpy as np
import pytest

from src.cranovision.training.nnunet_v2_fold0_pilot import (
    NNUNET_CHANNEL_NAMES,
    NNUNET_DATASET_NAME,
    NNUNET_LABELS_MAP,
    NNUNET_V2_PINNED_SPEC,
    build_nnunet_fold0_pilot_spec_v2,
    evaluate_nnunet_native_predictions_v2,
    load_fold0_manifest_partition_v2,
    record_frozen_nnunet_plan_hashes_v2,
    stage_nnunet_fold0_train_only_raw_v2,
    stage_nnunet_fold0_val_after_frozen_plan_v2,
    verify_frozen_nnunet_plan_hashes_v2,
    write_nnunet_fold0_splits_final_v2,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
MANIFEST_PATH = REPO_ROOT / "data" / "splits" / "brats_gli_2024_5fold_patient_grouped_v1.json"
NNUNET_NB = REPO_ROOT / "research" / "training" / "nnunet_v2_fold0_3d_fullres_pilot_kaggle.ipynb"


def _save_nii(path: Path, data: np.ndarray, affine: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    nib.save(nib.Nifti1Image(data, affine), str(path))


def _build_synthetic_brats_tree(base: Path) -> Tuple[Path, Dict[str, object]]:
    raw_dir = base / "raw_brats"
    aff = np.diag([-1.0, 1.0, 1.0, 1.0])  # LAS 1mm isotropic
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

    for cid in fold0["train_cases"] + fold0["val_cases"] + fold0["test_cases_locked"]:
        vol = np.zeros((16, 16, 16), dtype=np.float32)
        vol[2:14, 2:14, 2:14] = rng.uniform(10.0, 100.0, size=(12, 12, 12)).astype(np.float32)
        for mod in ("t1n", "t1c", "t2w", "t2f"):
            _save_nii(raw_dir / cid / f"{cid}-{mod}.nii", vol, aff)
        seg = np.zeros((16, 16, 16), dtype=np.uint8)
        if cid == "BraTS-GLI-00003-100":
            seg[4:7, 4:7, 4:7] = 1  # NETC
            seg[7:10, 7:10, 7:10] = 2  # SNFH
            seg[10:12, 10:12, 10:12] = 3  # ET
            seg[4:6, 10:12, 10:12] = 4  # RC
        else:
            seg[5:9, 5:9, 5:9] = 2
            seg[9:11, 9:11, 9:11] = 4
        _save_nii(raw_dir / cid / f"{cid}-seg.nii", seg, aff)
    return raw_dir, fold0


def test_real_fold0_manifest_counts_and_outer_test_lock() -> None:
    fold0 = load_fold0_manifest_partition_v2(MANIFEST_PATH)
    assert len(fold0["train_patients"]) == 23 and len(fold0["train_cases"]) == 118
    assert len(fold0["val_patients"]) == 8 and len(fold0["val_cases"]) == 41
    assert len(fold0["test_patients_locked"]) == 8 and len(fold0["test_cases_locked"]) == 41
    assert fold0["outer_test_locked"] is True

    spec = build_nnunet_fold0_pilot_spec_v2(fold0=fold0)
    assert spec["official_references"]["package_pin"] == NNUNET_V2_PINNED_SPEC
    assert spec["training_budget_and_schedule"]["total_optimizer_updates"] == 12_500
    assert spec["partition_contract"]["train_only_fingerprinting_and_planning"] is True
    assert spec["partition_contract"]["nnunet_default_random_splits_disabled"] is True
    assert "do not equate" in spec["training_budget_and_schedule"]["epoch_equivalence_warning"].lower()


def test_two_phase_zero_leakage_staging_frozen_plan_guard_and_splits_final(tmp_path: Path) -> None:
    raw_dir, fold0 = _build_synthetic_brats_tree(tmp_path)
    nnu_raw = tmp_path / "nnUNet_raw"
    nnu_pp = tmp_path / "nnUNet_preprocessed"

    # Phase A: Train-only staging (MUST exclude val AND outer test!)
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
    assert ds_json["file_ending"] == ".nii"

    # Simulate Phase B train-only fingerprint & plans
    pp_ds = nnu_pp / NNUNET_DATASET_NAME
    pp_ds.mkdir(parents=True)
    fp_path = pp_ds / "dataset_fingerprint.json"
    pl_path = pp_ds / "nnUNetPlans.json"
    fp_path.write_text(json.dumps({"shapes_after_crop": [[12, 12, 12], [12, 12, 12]]}), encoding="utf-8")
    pl_path.write_text(json.dumps({"configurations": {"3d_fullres": {"patch_size": [128, 128, 128], "batch_size": 2}}}), encoding="utf-8")
    frozen = record_frozen_nnunet_plan_hashes_v2(nnunet_preprocessed_root=nnu_pp)
    assert frozen["n_fingerprinted_shapes"] == 2
    assert verify_frozen_nnunet_plan_hashes_v2(frozen)["plans_unchanged"] is True

    # Phase C: Stage inner-val ONLY after frozen plan; outer test remains strictly absent
    pc = stage_nnunet_fold0_val_after_frozen_plan_v2(
        raw_data_dir=raw_dir, nnunet_raw_root=nnu_raw, fold0=fold0, frozen_record=frozen, link_mode="symlink"
    )
    assert pc["n_train_plus_val_staged"] == 4
    assert pc["n_outer_test_staged"] == 0
    assert not any("00005" in p.name for p in (nnu_raw / NNUNET_DATASET_NAME).rglob("*"))

    # Write exact splits_final.json
    sp = write_nnunet_fold0_splits_final_v2(nnunet_preprocessed_root=nnu_pp, fold0=fold0)
    splits_obj = json.loads(Path(sp["splits_final_path"]).read_text(encoding="utf-8"))
    assert splits_obj == [{"train": sorted(fold0["train_cases"]), "val": sorted(fold0["val_cases"])}]
    assert sp["outer_test_cases_in_splits"] == 0

    # Tampering with frozen plans MUST trigger leakage guard error!
    pl_path.write_text(json.dumps({"configurations": {"3d_fullres": {"patch_size": [96, 96, 96], "batch_size": 2}}}), encoding="utf-8")
    with pytest.raises(RuntimeError, match="DATA LEAKAGE GUARD FAILED"):
        verify_frozen_nnunet_plan_hashes_v2(frozen)


def test_native_space_eval_bridge_and_outer_test_and_geometry_guards(tmp_path: Path) -> None:
    raw_dir, fold0 = _build_synthetic_brats_tree(tmp_path)
    pred_dir = tmp_path / "preds"
    pred_dir.mkdir()
    aff = np.diag([-1.0, 1.0, 1.0, 1.0])

    # Perfect prediction on val case 1, partial NETC FP on val case 2 (NETC-absent)
    ref1 = np.asarray(nib.load(str(raw_dir / "BraTS-GLI-00003-100" / "BraTS-GLI-00003-100-seg.nii")).dataobj, dtype=np.uint8)
    ref2 = np.asarray(nib.load(str(raw_dir / "BraTS-GLI-00004-100" / "BraTS-GLI-00004-100-seg.nii")).dataobj, dtype=np.uint8)
    pred2 = ref2.copy()
    pred2[3, 3, 3] = 1  # 1 absent-ref NETC FP voxel
    _save_nii(pred_dir / "BraTS-GLI-00003-100.nii.gz", ref1, aff)
    _save_nii(pred_dir / "BraTS-GLI-00004-100.nii.gz", pred2, aff)

    res = evaluate_nnunet_native_predictions_v2(
        pred_dir=pred_dir, raw_data_dir=raw_dir, fold0=fold0, checkpoint_label="test_ck", n_bootstrap=50
    )
    assert res["native_geometry_verified_scans"] == 2
    assert res["outer_test_locked"] is True
    assert res["netc_overlap_and_fp_diagnostics"]["n_nonzero_spatial_overlap_scans"] == 1
    assert res["netc_overlap_and_fp_diagnostics"]["total_absent_ref_fp_voxels"] == 1

    # Outer-test prediction in pred_dir MUST be rejected!
    _save_nii(pred_dir / "BraTS-GLI-00005-100.nii.gz", ref2, aff)
    with pytest.raises(ValueError, match="OUTER-TEST LOCK VIOLATION"):
        evaluate_nnunet_native_predictions_v2(
            pred_dir=pred_dir, raw_data_dir=raw_dir, fold0=fold0, checkpoint_label="test_ck", n_bootstrap=20
        )
    (pred_dir / "BraTS-GLI-00005-100.nii.gz").unlink()

    # Affine mismatch MUST be rejected!
    bad_aff = np.diag([1.0, 1.0, 1.0, 1.0])
    _save_nii(pred_dir / "BraTS-GLI-00003-100.nii.gz", ref1, bad_aff)
    with pytest.raises(ValueError, match="Native affine mismatch"):
        evaluate_nnunet_native_predictions_v2(
            pred_dir=pred_dir, raw_data_dir=raw_dir, fold0=fold0, checkpoint_label="test_ck", n_bootstrap=20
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
    assert "stage_nnunet_fold0_train_only_raw_v2" in all_src
    assert "preprocess_val_cases_with_frozen_plans_v2" in all_src
    assert "run_nnunet_t4_preflight_probe_v2" in all_src
    assert "evaluate_nnunet_native_predictions_v2" in all_src
