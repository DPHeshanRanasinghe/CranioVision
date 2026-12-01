"""
CranioVision — Isolated nnU-Net v2 Fold 0 Feasibility Pilot Adapter & Evaluation Bridge.

Strictly isolated from existing BraTS-GLI 2024 Attention U-Net checkpoints, splits,
and preprocessing code:
  - Reuses ``data/splits/brats_gli_2024_5fold_patient_grouped_v1.json`` verbatim:
      * Train            : 23 patients / 118 scans
      * Inner validation :  8 patients /  41 scans
      * Outer test       :  8 patients /  41 scans (STRICTLY LOCKED — never staged)
  - Zero-leakage two-phase staging:
      1. Stage ONLY the 118 training scans into ``nnUNet_raw/Dataset501_.../`` so
         ``nnUNetv2_extract_fingerprint`` and ``nnUNetv2_plan_experiment`` use
         training data ONLY.
      2. Freeze & SHA-256 hash ``dataset_fingerprint.json`` and ``nnUNetPlans.json``.
      3. Stage the 41 inner-validation scans and preprocess them using the FROZEN
         training plans (via nnU-Net v2's ``DefaultPreprocessor``), verifying that
         fingerprint and plan hashes are bit-identical before and after.
      4. Write deterministic ``splits_final.json`` matching Fold 0 exactly so
         nnU-Net's default random 5-fold splitting is NEVER used.
  - Native-space evaluation bridge:
      Validates exact native geometry restoration (shape, affine, orientation,
      integer labels 0..4) and evaluates predictions with CranioVision's exact
      ``metrics_v2`` (patient-averaged Macro-4 All/Present-Ref, 4-state empty-case
      handling, NETC spatial overlap vs within-scan/absent-scan FP, ET/RC empty-ref
      FPs, and all-four-zero background FG).

Official nnU-Net v2 Citations:
  - Isensee et al., Nature Methods 18, 203-211 (2021),
    https://doi.org/10.1038/s41592-020-01008-z
  - Isensee et al., "nnU-Net Revisited: A Call for Rigorous Validation in 3D Medical
    Image Segmentation", MICCAI 2024, https://arxiv.org/abs/2404.09556
  - Repository & Docs: https://github.com/MIC-DKFZ/nnUNet
  - Pinned PyPI package: nnunetv2==2.6.4 (https://pypi.org/project/nnunetv2/2.6.4/)
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import nibabel as nib
import numpy as np
from nibabel.orientations import aff2axcodes

from ..data.labels_v2 import LABEL_DEFINITIONS_V2, validate_raw_labels
from ..data.preprocessing_v2 import MODALITY_ORDER_V2, load_verified_manifest_v2
from .metrics_v2 import (
    ALL_REPORTED_REGIONS_V2,
    CASE_STATE_BOTH_EMPTY,
    CASE_STATE_BOTH_PRESENT,
    CASE_STATE_FN_EMPTY_PRED,
    CASE_STATE_FP_EMPTY_REF,
    DEFAULT_HD95_PENALTY_MM,
    aggregate_cohort_metrics_v2,
    evaluate_case_v2,
)

NNUNET_PILOT_ADAPTER_VERSION = "cranovision_nnunet_v2_fold0_pilot_v1.0.0"
NNUNET_V2_PINNED_SPEC = "nnunetv2==2.6.4"
NNUNET_DATASET_ID = 501
NNUNET_DATASET_NAME = f"Dataset{NNUNET_DATASET_ID:03d}_CranioVisionBraTSF0"
NNUNET_PILOT_TRAINER = "nnUNetTrainer_50epochs"
NNUNET_PILOT_CONFIG = "3d_fullres"
NNUNET_PILOT_PLANNER = "ExperimentPlanner"
NNUNET_T4_GPU_MEMORY_TARGET_GB = 12.0

NNUNET_OFFICIAL_REFERENCES: Dict[str, Any] = {
    "package_pin": NNUNET_V2_PINNED_SPEC,
    "pypi_url": "https://pypi.org/project/nnunetv2/2.6.4/",
    "github_repo": "https://github.com/MIC-DKFZ/nnUNet",
    "docs_dataset_format": "https://github.com/MIC-DKFZ/nnUNet/blob/master/documentation/dataset_format.md",
    "docs_how_to_use": "https://github.com/MIC-DKFZ/nnUNet/blob/master/documentation/how_to_use_nnunet.md",
    "docs_manual_splits": "https://github.com/MIC-DKFZ/nnUNet/blob/master/documentation/manual_data_splits.md",
    "docs_resenc_presets": "https://github.com/MIC-DKFZ/nnUNet/blob/master/documentation/resenc_presets.md",
    "paper_nature_methods_2021": "https://doi.org/10.1038/s41592-020-01008-z",
    "paper_revisited_2024": "https://arxiv.org/abs/2404.09556",
}

NNUNET_CHANNEL_NAMES: Dict[str, str] = {
    "0": "t1n",
    "1": "t1c",
    "2": "t2w",
    "3": "t2f",
}

NNUNET_LABELS_MAP: Dict[str, int] = {
    "background": 0,
    "NETC": 1,
    "SNFH": 2,
    "ET": 3,
    "RC": 4,
}


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _resolve_brats_case_files(raw_data_dir: Path, case_id: str) -> Tuple[Dict[str, Path], str]:
    """Locate the 4 MRI modalities and segmentation file for a BraTS-GLI 2024 case."""
    cdir = Path(raw_data_dir) / case_id
    if not cdir.is_dir():
        raise FileNotFoundError(f"Case directory missing: {cdir}")

    detected_ext: Optional[str] = None
    paths: Dict[str, Path] = {}
    for role in (*MODALITY_ORDER_V2, "seg"):
        found: Optional[Path] = None
        for ext in (".nii", ".nii.gz"):
            cand = cdir / f"{case_id}-{role}{ext}"
            if cand.is_file():
                found = cand
                if detected_ext is None:
                    detected_ext = ext
                elif detected_ext != ext:
                    raise ValueError(
                        f"Mixed file endings inside {case_id}: expected {detected_ext}, found {ext} for {role}."
                    )
                break
        if found is None:
            raise FileNotFoundError(f"Missing {case_id}-{role}.nii[.gz] under {cdir}")
        paths[role] = found
    assert detected_ext is not None
    return paths, detected_ext


def _link_or_copy(src: Path, dst: Path, *, mode: str = "symlink") -> str:
    """Create a symlink (preferred on Kaggle Linux, zero data duplication), or fallback copy if requested."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() or dst.is_symlink():
        if dst.is_symlink() and dst.resolve() == src.resolve():
            return "symlink_existing"
        raise FileExistsError(f"Refusing to overwrite existing destination file: {dst}")
    if mode == "symlink":
        try:
            os.symlink(str(src.resolve()), str(dst))
            return "symlink"
        except OSError:
            # Windows non-admin fallback for small synthetic unit-test fixtures only
            shutil.copy2(str(src), str(dst))
            return "copy_fallback"
    elif mode == "hardlink":
        os.link(str(src), str(dst))
        return "hardlink"
    elif mode == "copy":
        shutil.copy2(str(src), str(dst))
        return "copy"
    raise ValueError(f"Unsupported link mode: {mode!r}")


# ══════════════════════════════════════════════════════════════════════════════
# 1. MANIFEST LOADING & STRICT FOLD 0 PARTITION VERIFICATION
# ══════════════════════════════════════════════════════════════════════════════


def load_fold0_manifest_partition_v2(
    manifest_path: Path,
    *,
    expected_train_patients: int = 23,
    expected_train_scans: int = 118,
    expected_val_patients: int = 8,
    expected_val_scans: int = 41,
    expected_test_patients: int = 8,
    expected_test_scans: int = 41,
    strict_brats_counts: bool = True,
) -> Dict[str, Any]:
    """
    Load the verified CranioVision 5-fold patient-grouped manifest and return
    Fold 0 partitions with strict patient-disjointness and outer-test lock checks.
    """
    manifest = load_verified_manifest_v2(manifest_path)
    f0 = manifest["folds"][0]
    train_pts = sorted(f0["train_patients"])
    val_pts = sorted(f0["val_patients"])
    test_pts = sorted(f0["test_patients"])
    train_cases = sorted(f0["train_cases"])
    val_cases = sorted(f0["val_cases"])
    test_cases = sorted(f0["test_cases"])

    if set(train_pts) & set(val_pts) or set(train_pts) & set(test_pts) or set(val_pts) & set(test_pts):
        raise ValueError("Patient leakage detected across Fold 0 train/val/test partitions!")
    if set(train_cases) & set(val_cases) or set(train_cases) & set(test_cases) or set(val_cases) & set(test_cases):
        raise ValueError("Scan leakage detected across Fold 0 train/val/test partitions!")

    if strict_brats_counts:
        assert len(train_pts) == expected_train_patients and len(train_cases) == expected_train_scans
        assert len(val_pts) == expected_val_patients and len(val_cases) == expected_val_scans
        assert len(test_pts) == expected_test_patients and len(test_cases) == expected_test_scans

    case_to_patient: Dict[str, str] = {}
    for cid in train_cases + val_cases + test_cases:
        # BraTS-GLI-XXXXX-YYY -> BraTS-GLI-XXXXX
        parts = cid.rsplit("-", 1)
        case_to_patient[cid] = parts[0] if len(parts) == 2 else cid

    return {
        "manifest_id": manifest["manifest_id"],
        "manifest_structure_sha256": manifest["manifest_structure_sha256"],
        "fold": 0,
        "train_patients": train_pts,
        "val_patients": val_pts,
        "test_patients_locked": test_pts,
        "train_cases": train_cases,
        "val_cases": val_cases,
        "test_cases_locked": test_cases,
        "case_to_patient": case_to_patient,
        "outer_test_locked": True,
    }


# ══════════════════════════════════════════════════════════════════════════════
# 2. ZERO-LEAKAGE TWO-PHASE nnU-Net v2 DATASET STAGING & FROZEN-PLAN VERIFICATION
# ══════════════════════════════════════════════════════════════════════════════


def stage_nnunet_fold0_train_only_raw_v2(
    *,
    raw_data_dir: Path,
    nnunet_raw_root: Path,
    fold0: Mapping[str, Any],
    dataset_name: str = NNUNET_DATASET_NAME,
    link_mode: str = "symlink",
) -> Dict[str, Any]:
    """
    Phase A (Train-only raw dataset for fingerprinting & planning):
    Stages ONLY Fold 0 training scans into ``nnUNet_raw/<dataset_name>/{imagesTr,labelsTr}``.
    Validation and outer-test scans are strictly excluded so ``nnUNetv2_extract_fingerprint``
    and ``nnUNetv2_plan_experiment`` see training data ONLY.
    """
    ds_dir = Path(nnunet_raw_root) / dataset_name
    images_tr = ds_dir / "imagesTr"
    labels_tr = ds_dir / "labelsTr"
    if ds_dir.exists() and any(ds_dir.iterdir()):
        raise FileExistsError(
            f"Refusing to overwrite non-empty nnUNet raw dataset dir: {ds_dir}. "
            "Use a clean directory or inspect existing staged artifacts."
        )
    images_tr.mkdir(parents=True, exist_ok=True)
    labels_tr.mkdir(parents=True, exist_ok=True)

    train_cases = list(fold0["train_cases"])
    val_set = set(fold0["val_cases"])
    test_set = set(fold0["test_cases_locked"])

    file_ending: Optional[str] = None
    link_methods: Dict[str, int] = defaultdict(int)
    for cid in train_cases:
        if cid in val_set or cid in test_set:
            raise ValueError(f"Leakage guard triggered: {cid} is in val or outer-test!")
        cfiles, ext = _resolve_brats_case_files(raw_data_dir, cid)
        if file_ending is None:
            file_ending = ext
        elif file_ending != ext:
            raise ValueError(f"Inconsistent file ending across cases: {file_ending} vs {ext} ({cid}).")
        for ch_idx, mod in enumerate(MODALITY_ORDER_V2):
            m = _link_or_copy(cfiles[mod], images_tr / f"{cid}_{ch_idx:04d}{file_ending}", mode=link_mode)
            link_methods[m] += 1
        m_seg = _link_or_copy(cfiles["seg"], labels_tr / f"{cid}{file_ending}", mode=link_mode)
        link_methods[m_seg] += 1

    assert file_ending is not None
    dataset_json = {
        "channel_names": dict(NNUNET_CHANNEL_NAMES),
        "labels": dict(NNUNET_LABELS_MAP),
        "numTraining": len(train_cases),
        "file_ending": file_ending,
        "overwrite_image_reader_writer": "NibabelIOWithReorient",
        "_cranovision_provenance": {
            "adapter_version": NNUNET_PILOT_ADAPTER_VERSION,
            "staging_phase": "phase_a_train_only_for_fingerprinting_and_planning",
            "manifest_id": fold0["manifest_id"],
            "manifest_structure_sha256": fold0["manifest_structure_sha256"],
            "n_train_patients": len(fold0["train_patients"]),
            "n_train_scans": len(train_cases),
            "val_excluded_during_planning": True,
            "outer_test_locked": True,
        },
    }
    (ds_dir / "dataset.json").write_text(json.dumps(dataset_json, indent=2), encoding="utf-8")

    # Verify zero val or outer-test presence
    staged_labels = {p.name[:-len(file_ending)] for p in labels_tr.iterdir() if p.is_file() or p.is_symlink()}
    assert staged_labels == set(train_cases)
    assert len(staged_labels & val_set) == 0
    assert len(staged_labels & test_set) == 0

    return {
        "dataset_dir": str(ds_dir),
        "file_ending": file_ending,
        "n_train_cases_staged": len(train_cases),
        "n_val_cases_staged": 0,
        "n_outer_test_cases_staged": 0,
        "link_methods": dict(link_methods),
        "dataset_json_path": str(ds_dir / "dataset.json"),
    }


def record_frozen_nnunet_plan_hashes_v2(
    *,
    nnunet_preprocessed_root: Path,
    dataset_name: str = NNUNET_DATASET_NAME,
    plans_filename: str = "nnUNetPlans.json",
) -> Dict[str, Any]:
    """Record SHA-256 hashes of train-only dataset_fingerprint.json and nnUNetPlans.json."""
    pp_dir = Path(nnunet_preprocessed_root) / dataset_name
    fp_path = pp_dir / "dataset_fingerprint.json"
    pl_path = pp_dir / plans_filename
    if not fp_path.is_file() or not pl_path.is_file():
        raise FileNotFoundError(
            f"Expected train-only fingerprint and plans under {pp_dir} ({fp_path.name}, {pl_path.name})."
        )
    fp_obj = json.loads(fp_path.read_text(encoding="utf-8"))
    pl_obj = json.loads(pl_path.read_text(encoding="utf-8"))
    record = {
        "dataset_name": dataset_name,
        "dataset_fingerprint_path": str(fp_path),
        "dataset_fingerprint_sha256": _sha256_file(fp_path),
        "plans_path": str(pl_path),
        "plans_sha256": _sha256_file(pl_path),
        "n_fingerprinted_shapes": len(fp_obj.get("shapes_after_crop", [])),
        "configurations_planned": sorted(pl_obj.get("configurations", {}).keys()),
    }
    (pp_dir / "cranovision_frozen_train_plan_hashes.json").write_text(
        json.dumps(record, indent=2), encoding="utf-8"
    )
    return record


def verify_frozen_nnunet_plan_hashes_v2(
    frozen_record: Mapping[str, Any],
) -> Dict[str, Any]:
    """Assert train-only fingerprint and plans files were NOT modified after validation preprocessing."""
    fp_now = _sha256_file(Path(frozen_record["dataset_fingerprint_path"]))
    pl_now = _sha256_file(Path(frozen_record["plans_path"]))
    if fp_now != frozen_record["dataset_fingerprint_sha256"]:
        raise RuntimeError(
            "DATA LEAKAGE GUARD FAILED: dataset_fingerprint.json changed after train-only freeze!"
        )
    if pl_now != frozen_record["plans_sha256"]:
        raise RuntimeError(
            "DATA LEAKAGE GUARD FAILED: nnUNetPlans.json changed after train-only freeze!"
        )
    return {
        "fingerprint_unchanged": True,
        "plans_unchanged": True,
        "dataset_fingerprint_sha256": fp_now,
        "plans_sha256": pl_now,
    }


def stage_nnunet_fold0_val_after_frozen_plan_v2(
    *,
    raw_data_dir: Path,
    nnunet_raw_root: Path,
    fold0: Mapping[str, Any],
    frozen_record: Mapping[str, Any],
    dataset_name: str = NNUNET_DATASET_NAME,
    link_mode: str = "symlink",
) -> Dict[str, Any]:
    """
    Phase C (Post-freeze inner-validation staging):
    Verify train-only plan hashes are frozen, then stage ONLY the 41 Fold 0
    inner-validation scans into ``imagesTr`` / ``labelsTr`` (for nnU-Net trainer
    validation & final validation export) plus a clean ``imagesVal_fold0/`` folder
    for ``nnUNetv2_predict``. Outer-test cases remain strictly absent.
    """
    verify_frozen_nnunet_plan_hashes_v2(frozen_record)

    ds_dir = Path(nnunet_raw_root) / dataset_name
    ds_json_path = ds_dir / "dataset.json"
    ds_json = json.loads(ds_json_path.read_text(encoding="utf-8"))
    file_ending = str(ds_json["file_ending"])

    images_tr = ds_dir / "imagesTr"
    labels_tr = ds_dir / "labelsTr"
    images_val_predict = ds_dir / "imagesVal_fold0"
    images_val_predict.mkdir(parents=True, exist_ok=True)

    train_set = set(fold0["train_cases"])
    val_cases = list(fold0["val_cases"])
    test_set = set(fold0["test_cases_locked"])

    for cid in val_cases:
        if cid in train_set or cid in test_set:
            raise ValueError(f"Leakage guard triggered for val case {cid}!")
        cfiles, ext = _resolve_brats_case_files(raw_data_dir, cid)
        if ext != file_ending:
            raise ValueError(f"Val case {cid} file_ending {ext} != {file_ending}")
        for ch_idx, mod in enumerate(MODALITY_ORDER_V2):
            _link_or_copy(cfiles[mod], images_tr / f"{cid}_{ch_idx:04d}{file_ending}", mode=link_mode)
            _link_or_copy(cfiles[mod], images_val_predict / f"{cid}_{ch_idx:04d}{file_ending}", mode=link_mode)
        _link_or_copy(cfiles["seg"], labels_tr / f"{cid}{file_ending}", mode=link_mode)

    ds_json["numTraining"] = len(train_set) + len(val_cases)
    ds_json["_cranovision_provenance"]["staging_phase"] = "phase_c_train_plus_inner_val_after_frozen_plan"
    ds_json["_cranovision_provenance"]["n_val_patients"] = len(fold0["val_patients"])
    ds_json["_cranovision_provenance"]["n_val_scans"] = len(val_cases)
    ds_json["_cranovision_provenance"]["frozen_train_fingerprint_sha256"] = frozen_record["dataset_fingerprint_sha256"]
    ds_json["_cranovision_provenance"]["frozen_train_plans_sha256"] = frozen_record["plans_sha256"]
    ds_json_path.write_text(json.dumps(ds_json, indent=2), encoding="utf-8")

    staged_labels = {p.name[:-len(file_ending)] for p in labels_tr.iterdir() if p.is_file() or p.is_symlink()}
    assert staged_labels == (train_set | set(val_cases))
    assert len(staged_labels & test_set) == 0

    return {
        "dataset_dir": str(ds_dir),
        "images_val_predict_dir": str(images_val_predict),
        "n_train_plus_val_staged": len(staged_labels),
        "n_outer_test_staged": 0,
        "frozen_plan_check": verify_frozen_nnunet_plan_hashes_v2(frozen_record),
    }


def write_nnunet_fold0_splits_final_v2(
    *,
    nnunet_preprocessed_root: Path,
    fold0: Mapping[str, Any],
    dataset_name: str = NNUNET_DATASET_NAME,
) -> Dict[str, Any]:
    """
    Write deterministic ``splits_final.json`` into ``nnUNet_preprocessed/<dataset_name>/``
    matching our exact patient-grouped Fold 0 train/val partition (never random splits,
    zero outer-test cases).
    """
    pp_dir = Path(nnunet_preprocessed_root) / dataset_name
    pp_dir.mkdir(parents=True, exist_ok=True)
    train_cases = sorted(fold0["train_cases"])
    val_cases = sorted(fold0["val_cases"])
    test_set = set(fold0["test_cases_locked"])
    assert len(set(train_cases) & set(val_cases)) == 0
    assert len((set(train_cases) | set(val_cases)) & test_set) == 0

    splits_payload = [{"train": train_cases, "val": val_cases}]
    splits_path = pp_dir / "splits_final.json"
    splits_path.write_text(json.dumps(splits_payload, indent=2), encoding="utf-8")
    return {
        "splits_final_path": str(splits_path),
        "splits_final_sha256": _sha256_file(splits_path),
        "n_folds_written": 1,
        "fold0_train_cases": len(train_cases),
        "fold0_val_cases": len(val_cases),
        "outer_test_cases_in_splits": 0,
    }


def preprocess_val_cases_with_frozen_plans_v2(
    *,
    nnunet_raw_root: Path,
    nnunet_preprocessed_root: Path,
    fold0: Mapping[str, Any],
    frozen_record: Mapping[str, Any],
    dataset_name: str = NNUNET_DATASET_NAME,
    configuration_name: str = NNUNET_PILOT_CONFIG,
    plans_filename: str = "nnUNetPlans.json",
    num_processes: int = 2,
) -> Dict[str, Any]:
    """
    Preprocess ONLY the 41 Fold 0 inner-validation cases using nnU-Net v2's
    ``DefaultPreprocessor`` driven strictly by the frozen training plans
    (``nnUNetPlans.json``). Never calls fingerprint extraction or planning.
    Asserts fingerprint and plan SHA-256 hashes remain bit-identical afterward.
    """
    verify_frozen_nnunet_plan_hashes_v2(frozen_record)
    from nnunetv2.preprocessing.preprocessors.default_preprocessor import DefaultPreprocessor
    from nnunetv2.utilities.plans_handling.plans_handler import PlansManager

    ds_raw = Path(nnunet_raw_root) / dataset_name
    ds_pp = Path(nnunet_preprocessed_root) / dataset_name
    dataset_json = json.loads((ds_raw / "dataset.json").read_text(encoding="utf-8"))
    plans_manager = PlansManager(str(ds_pp / plans_filename))
    config_manager = plans_manager.get_configuration(configuration_name)
    out_dir = ds_pp / config_manager.data_identifier
    out_dir.mkdir(parents=True, exist_ok=True)
    # Also keep preprocessed dataset.json synchronized for nnUNetTrainer
    (ds_pp / "dataset.json").write_text(json.dumps(dataset_json, indent=2), encoding="utf-8")

    file_ending = str(dataset_json["file_ending"])
    preprocessor = DefaultPreprocessor(verbose=False)
    val_cases = sorted(fold0["val_cases"])
    t0 = time.perf_counter()
    for cid in val_cases:
        img_files = [str(ds_raw / "imagesTr" / f"{cid}_{ch:04d}{file_ending}") for ch in range(len(MODALITY_ORDER_V2))]
        seg_file = str(ds_raw / "labelsTr" / f"{cid}{file_ending}")
        out_stub = str(out_dir / cid)
        preprocessor.run_case_save(out_stub, img_files, seg_file, plans_manager, config_manager, dataset_json)

    post_check = verify_frozen_nnunet_plan_hashes_v2(frozen_record)
    return {
        "n_val_cases_preprocessed": len(val_cases),
        "configuration": configuration_name,
        "output_dir": str(out_dir),
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
        "frozen_plan_post_check": post_check,
    }


# ══════════════════════════════════════════════════════════════════════════════
# 3. KAGGLE T4 FEASIBILITY PILOT SPEC & LIVE PREFLIGHT PROBE
# ══════════════════════════════════════════════════════════════════════════════


def build_nnunet_fold0_pilot_spec_v2(
    *,
    fold0: Mapping[str, Any],
    trainer_name: str = NNUNET_PILOT_TRAINER,
    num_epochs: int = 50,
    iterations_per_epoch: int = 250,
    gpu_memory_target_gb: float = NNUNET_T4_GPU_MEMORY_TARGET_GB,
) -> Dict[str, Any]:
    """Return the explicit Kaggle T4 nnU-Net v2 Fold 0 feasibility pilot specification."""
    total_updates = int(num_epochs) * int(iterations_per_epoch)
    return {
        "adapter_version": NNUNET_PILOT_ADAPTER_VERSION,
        "official_references": dict(NNUNET_OFFICIAL_REFERENCES),
        "experiment_type": "REDUCED_BUDGET_DEVELOPMENT_PILOT_AND_PIPELINE_COMPARISON",
        "dataset_id": NNUNET_DATASET_ID,
        "dataset_name": NNUNET_DATASET_NAME,
        "configuration": NNUNET_PILOT_CONFIG,
        "planner": NNUNET_PILOT_PLANNER,
        "trainer": trainer_name,
        "gpu_memory_target_gb": float(gpu_memory_target_gb),
        "target_hardware": "Kaggle NVIDIA Tesla T4 (15 GB VRAM, ~9-12 h session ceiling, 20 GB /kaggle/working)",
        "package_requirements": [
            NNUNET_V2_PINNED_SPEC,
            "torch>=2.1.2 (preserve Kaggle preinstalled CUDA wheel)",
            "nibabel",
            "SimpleITK",
            "scipy",
            "pandas",
            "matplotlib",
        ],
        "storage_estimate_gb": {
            "nnUNet_raw_symlinks": 0.005,
            "nnUNet_preprocessed_159_cases_3d_fullres": "1.8 - 3.2 GB",
            "nnUNet_results_checkpoints_and_41_val_preds": "0.6 - 1.2 GB",
            "total_estimated_working_gb": "2.5 - 4.5 GB (within 20 GB Kaggle /kaggle/working limit)",
        },
        "partition_contract": {
            "manifest_id": fold0["manifest_id"],
            "manifest_structure_sha256": fold0["manifest_structure_sha256"],
            "train_patients": len(fold0["train_patients"]),
            "train_scans": len(fold0["train_cases"]),
            "val_patients": len(fold0["val_patients"]),
            "val_scans": len(fold0["val_cases"]),
            "outer_test_patients_locked": len(fold0["test_patients_locked"]),
            "outer_test_scans_locked": len(fold0["test_cases_locked"]),
            "train_only_fingerprinting_and_planning": True,
            "custom_splits_final_json": True,
            "nnunet_default_random_splits_disabled": True,
        },
        "training_budget_and_schedule": {
            "pilot_label": "REDUCED-BUDGET DEVELOPMENT PILOT (NOT standard 1000-epoch nnU-Net)",
            "num_epochs": int(num_epochs),
            "iterations_per_epoch": int(iterations_per_epoch),
            "total_optimizer_updates": total_updates,
            "standard_nnunet_recipe_updates": 250_000,
            "m3e_attention_unet_completed_updates": 3_186,
            "epoch_equivalence_warning": (
                "Do NOT equate nnU-Net epochs (250 iter/ep, batch_size=2) with CranioVision Attention U-Net "
                "epochs (118 iter/ep, batch_size=1), and do NOT treat this 50-epoch pilot as the full "
                "1000-epoch nnU-Net v2 benchmark."
            ),
            "validation_cadence": (
                "Online patch-level pseudo-Dice every epoch (50 val steps/ep, EMA smoothing) for nnU-Net "
                "checkpoint_best.pth; followed by full native-space sliding-window validation on BOTH "
                "checkpoint_best.pth and checkpoint_final.pth evaluated with CranioVision metrics_v2."
            ),
            "checkpoint_selection_policy": (
                "nnU-Net selects checkpoint_best.pth via online EMA foreground pseudo-Dice (distinct from "
                "M3E's exact native-space patient-averaged Macro-4 selection). Both checkpoint_best.pth and "
                "checkpoint_final.pth are evaluated and reported separately in CranioVision metrics_v2."
            ),
            "resume_policy": (
                f"Resume interrupted sessions with `nnUNetv2_train {NNUNET_DATASET_ID} {NNUNET_PILOT_CONFIG} 0 "
                f"-tr {trainer_name} --c` after attaching the prior nnUNet_preprocessed & nnUNet_results directories."
            ),
        },
        "pipeline_comparison_disclosures": [
            "Architecture: nnU-Net v2 auto-configured PlainConvUNet (deep supervision, stride downsampling) vs M3E Attention U-Net (InstanceNorm3d, dropout=0.1).",
            "Optimizer & LR: nnU-Net SGD(lr=1e-2, Nesterov=0.99, PolyLR over 50 epochs) vs M3E AdamW(lr=1e-4, CosineAnnealingLR T_max=50).",
            "Loss: nnU-Net unweighted batch-Dice + unweighted CE with deep supervision vs M3E unweighted 4-class soft-Dice + NETC-weighted CE (1,5,1,1,1).",
            "Sampling & DA: nnU-Net oversample_foreground=0.33 + full 3D geometric/intensity/mirroring DA vs M3E patient-balanced sampler + conservative 3D DA.",
            "Checkpoint selection: nnU-Net online EMA pseudo-Dice vs M3E native-space patient-averaged Macro-4 All-State.",
        ],
    }


def run_nnunet_t4_preflight_probe_v2(
    *,
    nnunet_preprocessed_root: Path,
    dataset_name: str = NNUNET_DATASET_NAME,
    configuration_name: str = NNUNET_PILOT_CONFIG,
    trainer_name: str = NNUNET_PILOT_TRAINER,
    n_warmup: int = 2,
    n_timed: int = 5,
    max_safe_vram_gb: float = 13.5,
) -> Dict[str, Any]:
    """
    Run a bounded synthetic forward/backward/optimizer AMP timing and VRAM probe
    using the exact frozen nnUNetPlans.json 3d_fullres network on CUDA before
    launching long training. Never touches validation or outer-test data.
    """
    import torch
    from nnunetv2.training.nnUNetTrainer.variants.training_length.nnUNetTrainer_Xepochs import (
        nnUNetTrainer_50epochs,
    )

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required for T4 preflight VRAM/timing probe.")

    pp_dir = Path(nnunet_preprocessed_root) / dataset_name
    plans = json.loads((pp_dir / "nnUNetPlans.json").read_text(encoding="utf-8"))
    ds_json = json.loads((pp_dir / "dataset.json").read_text(encoding="utf-8"))
    cfg = plans["configurations"][configuration_name]
    patch_size = tuple(int(x) for x in cfg["patch_size"])
    batch_size = int(cfg["batch_size"])
    n_channels = len(ds_json["channel_names"])
    n_classes = len(ds_json["labels"])

    trainer = nnUNetTrainer_50epochs(
        plans=plans,
        configuration=configuration_name,
        fold=0,
        dataset_json=ds_json,
        device=torch.device("cuda"),
    )
    trainer.initialize()
    net = trainer.network
    opt = trainer.optimizer
    scaler = trainer.grad_scaler
    net.train()

    x = torch.randn((batch_size, n_channels, *patch_size), device="cuda", dtype=torch.float32)
    y = torch.randint(0, n_classes, (batch_size, 1, *patch_size), device="cuda", dtype=torch.long)

    def _one_step() -> None:
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", enabled=True):
            out = net(x)
            logits = out[0] if isinstance(out, (list, tuple)) else out
            loss = torch.nn.functional.cross_entropy(logits, y[:, 0])
        if scaler is not None:
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
        else:
            loss.backward()
            opt.step()

    torch.cuda.reset_peak_memory_stats()
    for _ in range(n_warmup):
        _one_step()
    torch.cuda.synchronize()

    step_times: List[float] = []
    for _ in range(n_timed):
        t0 = time.perf_counter()
        _one_step()
        torch.cuda.synchronize()
        step_times.append(time.perf_counter() - t0)

    peak_gb = float(torch.cuda.max_memory_allocated() / (1024.0**3))
    mean_step_s = float(np.mean(step_times))
    est_train_ep_s = mean_step_s * 250.0
    est_total_ep_s = est_train_ep_s * 1.25  # +~25% headroom for DA workers + online val
    est_50ep_h = (est_total_ep_s * 50.0) / 3600.0
    del x, y, net, opt, trainer
    torch.cuda.empty_cache()

    return {
        "gpu_name": torch.cuda.get_device_name(0),
        "gpu_total_vram_gb": round(torch.cuda.get_device_properties(0).total_memory / (1024.0**3), 2),
        "configuration": configuration_name,
        "trainer": trainer_name,
        "planned_batch_size": batch_size,
        "planned_patch_size": list(patch_size),
        "peak_vram_gb": round(peak_gb, 3),
        "within_vram_budget": peak_gb <= max_safe_vram_gb,
        "mean_step_seconds": round(mean_step_s, 4),
        "est_epoch_seconds_with_overhead": round(est_total_ep_s, 1),
        "est_50ep_wall_hours": round(est_50ep_h, 2),
    }


# ══════════════════════════════════════════════════════════════════════════════
# 4. NATIVE-SPACE RESTORATION CHECK & UNIFIED CRANIOVISION V2 EVALUATION BRIDGE
# ══════════════════════════════════════════════════════════════════════════════


def evaluate_nnunet_native_predictions_v2(
    *,
    pred_dir: Path,
    raw_data_dir: Path,
    fold0: Mapping[str, Any],
    checkpoint_label: str,
    affine_tol: float = 1e-4,
    n_bootstrap: int = 2000,
    penalty_hd95_mm: float = DEFAULT_HD95_PENALTY_MM,
) -> Dict[str, Any]:
    """
    Verify native-space restoration of nnU-Net v2 predictions on the exact Fold 0
    inner-validation set (41 scans / 8 patients; rejecting outer-test cases) and
    evaluate with CranioVision's exact ``metrics_v2`` contract.
    """
    pred_dir = Path(pred_dir)
    val_cases = sorted(fold0["val_cases"])
    test_set = set(fold0["test_cases_locked"])
    c2p = fold0["case_to_patient"]

    # Guard against outer-test leakage in prediction directory
    for f in pred_dir.iterdir():
        for tcid in test_set:
            if f.name.startswith(tcid):
                raise ValueError(f"OUTER-TEST LOCK VIOLATION: found outer-test prediction {f.name} in {pred_dir}!")

    case_results: List[Dict[str, Any]] = []
    netc_overlap_scans = 0
    netc_disjoint_scans = 0
    netc_missed_empty_scans = 0
    netc_present_scans = 0
    netc_tp_total = 0
    netc_within_fp_total = 0
    netc_absent_fp_total = 0
    netc_absent_fp_scans = 0
    et_absent_fp_total = 0
    rc_absent_fp_total = 0
    all_four_zero_fg_total = 0

    for cid in val_cases:
        pred_path: Optional[Path] = None
        for ext in (".nii.gz", ".nii"):
            cand = pred_dir / f"{cid}{ext}"
            if cand.is_file():
                pred_path = cand
                break
        if pred_path is None:
            raise FileNotFoundError(f"Missing nnU-Net prediction for validation case {cid} in {pred_dir}")

        cfiles, _ext = _resolve_brats_case_files(raw_data_dir, cid)
        ref_img = nib.load(str(cfiles["seg"]))
        pred_img = nib.load(str(pred_path))

        # Strict native-space restoration verification
        if tuple(pred_img.shape) != tuple(ref_img.shape):
            raise ValueError(f"[{cid}] Native shape mismatch: pred {pred_img.shape} != ref {ref_img.shape}")
        if not np.allclose(pred_img.affine, ref_img.affine, atol=affine_tol):
            max_diff = float(np.max(np.abs(pred_img.affine - ref_img.affine)))
            raise ValueError(f"[{cid}] Native affine mismatch (max_abs={max_diff:.6g} > {affine_tol})")
        if aff2axcodes(pred_img.affine) != aff2axcodes(ref_img.affine):
            raise ValueError(f"[{cid}] Native orientation mismatch: {aff2axcodes(pred_img.affine)} != {aff2axcodes(ref_img.affine)}")

        ref_arr = np.rint(np.asarray(ref_img.dataobj, dtype=np.float64)).astype(np.int64)
        pred_arr = np.rint(np.asarray(pred_img.dataobj, dtype=np.float64)).astype(np.int64)
        validate_raw_labels(ref_arr, context=f"{cid}:ref")
        validate_raw_labels(pred_arr, context=f"{cid}:pred")

        spacing = tuple(float(z) for z in ref_img.header.get_zooms()[:3])
        res = evaluate_case_v2(
            pred_arr,
            ref_arr,
            case_id=cid,
            patient_id=c2p[cid],
            spacing_mm=spacing,
            penalty_hd95_mm=penalty_hd95_mm,
        )
        case_results.append(res)

        # Operational all-four-zero background FG check
        any_nz = np.zeros(ref_arr.shape, dtype=bool)
        for mod in MODALITY_ORDER_V2:
            any_nz |= np.asarray(nib.load(str(cfiles[mod])).dataobj, dtype=np.float32) != 0.0
        all_four_zero_fg_total += int(((pred_arr > 0) & (~any_nz)).sum())

        r_netc = res["auxiliary_regions"]["NETC"]
        if r_netc["ref_voxels"] > 0:
            netc_present_scans += 1
            netc_tp_total += int(r_netc["intersection_voxels"])
            netc_within_fp_total += int(r_netc["fp_voxels"])
            if r_netc["intersection_voxels"] > 0:
                netc_overlap_scans += 1
            elif r_netc["pred_voxels"] > 0:
                netc_disjoint_scans += 1
            else:
                netc_missed_empty_scans += 1
        elif r_netc["pred_voxels"] > 0:
            netc_absent_fp_scans += 1
            netc_absent_fp_total += int(r_netc["pred_voxels"])

        r_et = res["primary_regions"]["ET"]
        if r_et["ref_voxels"] == 0 and r_et["pred_voxels"] > 0:
            et_absent_fp_total += int(r_et["pred_voxels"])
        r_rc = res["primary_regions"]["RC"]
        if r_rc["ref_voxels"] == 0 and r_rc["pred_voxels"] > 0:
            rc_absent_fp_total += int(r_rc["pred_voxels"])

    cohort = aggregate_cohort_metrics_v2(case_results, n_bootstrap=n_bootstrap, seed=2024)
    return {
        "adapter_version": NNUNET_PILOT_ADAPTER_VERSION,
        "checkpoint_label": checkpoint_label,
        "outer_test_locked": True,
        "native_geometry_verified_scans": len(case_results),
        "cohort_metrics_v2": cohort,
        "netc_overlap_and_fp_diagnostics": {
            "n_present_ref_scans": netc_present_scans,
            "n_nonzero_spatial_overlap_scans": netc_overlap_scans,
            "n_disjoint_both_present_scans": netc_disjoint_scans,
            "n_missed_empty_pred_scans": netc_missed_empty_scans,
            "total_overlap_tp_voxels": netc_tp_total,
            "total_within_scan_fp_voxels": netc_within_fp_total,
            "n_absent_ref_fp_scans": netc_absent_fp_scans,
            "total_absent_ref_fp_voxels": netc_absent_fp_total,
        },
        "other_empty_ref_fp_voxels": {
            "ET": et_absent_fp_total,
            "RC": rc_absent_fp_total,
            "all_four_zero_mri_fg": all_four_zero_fg_total,
        },
        "per_case_results": case_results,
    }


__all__ = [
    "NNUNET_CHANNEL_NAMES",
    "NNUNET_DATASET_ID",
    "NNUNET_DATASET_NAME",
    "NNUNET_LABELS_MAP",
    "NNUNET_OFFICIAL_REFERENCES",
    "NNUNET_PILOT_ADAPTER_VERSION",
    "NNUNET_PILOT_CONFIG",
    "NNUNET_PILOT_PLANNER",
    "NNUNET_PILOT_TRAINER",
    "NNUNET_T4_GPU_MEMORY_TARGET_GB",
    "NNUNET_V2_PINNED_SPEC",
    "build_nnunet_fold0_pilot_spec_v2",
    "evaluate_nnunet_native_predictions_v2",
    "load_fold0_manifest_partition_v2",
    "preprocess_val_cases_with_frozen_plans_v2",
    "record_frozen_nnunet_plan_hashes_v2",
    "run_nnunet_t4_preflight_probe_v2",
    "stage_nnunet_fold0_train_only_raw_v2",
    "stage_nnunet_fold0_val_after_frozen_plan_v2",
    "verify_frozen_nnunet_plan_hashes_v2",
    "write_nnunet_fold0_splits_final_v2",
]
