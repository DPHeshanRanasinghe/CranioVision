"""
CranioVision — Fold 0 Inner-Validation Benchmark for 3-Model Hard-Mask Ensemble (v2).

Strictly evaluation-only & leakage-free:
  - Operates ONLY on the 41 Fold 0 inner-validation scans (8 base-ID groups)
    from ``data/splits/brats_gli_2024_5fold_patient_grouped_v1.json``.
  - Strictly locks the 41-scan / 8-group outer test partition (zero access).
  - Read-only access to verified recovered checkpoints & native predictions;
    all generated outputs are written strictly under local ignored
    ``outputs/ensemble_fold0_benchmark/``.
  - Validates every checkpoint SHA-256, every prediction NIfTI geometry
    (``rtol=0.0, atol=1e-5``, orientation, finite affines, raw labels ``{0..4}``),
    and recomputes all four models (``attention_unet``, ``nnunet``, ``swin_unetr``,
    ``ensemble``) together under ``metrics_v2`` with ONE unified HD95 penalty:
    ``DEFAULT_HD95_PENALTY_MM = 337.0`` mm.
  - Evaluates the predeclared Ensemble UI Decision Rule verbatim.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import gc
import hashlib
import importlib.util
import json
import os
import sys
import threading
import time
import types
import uuid
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import nibabel as nib
import numpy as np


def _bootstrap_lightweight_v2_modules() -> None:
    """
    When executed directly as a script (``python src/cranovision/analysis/ensemble_benchmark_v2.py``),
    load the pure-NumPy/SciPy/NiBabel v2 modules (``labels_v2``, ``metrics_v2``, ``ensemble_v2``)
    directly without triggering legacy ``inference/__init__.py`` (which eagerly imports PyTorch/MONAI/TF).
    """
    repo_root = Path(__file__).resolve().parents[3]
    pkg_base = repo_root / "src" / "cranovision"

    for pkg_name, pkg_path in (
        ("src", repo_root / "src"),
        ("src.cranovision", pkg_base),
        ("src.cranovision.data", pkg_base / "data"),
        ("src.cranovision.training", pkg_base / "training"),
        ("src.cranovision.inference", pkg_base / "inference"),
        ("src.cranovision.analysis", pkg_base / "analysis"),
    ):
        if pkg_name not in sys.modules:
            mod = types.ModuleType(pkg_name)
            mod.__path__ = [str(pkg_path)]
            sys.modules[pkg_name] = mod

    for mod_name, file_path in (
        ("src.cranovision.data.labels_v2", pkg_base / "data" / "labels_v2.py"),
        ("src.cranovision.training.metrics_v2", pkg_base / "training" / "metrics_v2.py"),
        ("src.cranovision.inference.ensemble_v2", pkg_base / "inference" / "ensemble_v2.py"),
    ):
        if mod_name not in sys.modules:
            spec = importlib.util.spec_from_file_location(mod_name, str(file_path))
            assert spec is not None and spec.loader is not None
            mod = importlib.util.module_from_spec(spec)
            sys.modules[mod_name] = mod
            spec.loader.exec_module(mod)


if not __package__:
    _bootstrap_lightweight_v2_modules()
    from src.cranovision.data.labels_v2 import (
        ALL_BRATS_2024_SUBREGIONS_V2,
        CLASS_CODES_V2,
        NUM_CLASSES_V2,
        build_region_masks,
        validate_raw_labels,
    )
    from src.cranovision.inference.ensemble_v2 import (
        DEFAULT_AFFINE_ATOL_V2,
        DEFAULT_AFFINE_RTOL_V2,
        DEFAULT_TIE_BREAKER_MODEL_V2,
        ENSEMBLE_MODEL_ORDER_V2,
        ENSEMBLE_V2_VERSION,
        fuse_hard_masks_majority_v2,
        load_prediction_volume_v2,
        save_fused_mask_nifti_v2,
        validate_matched_prediction_triplet_v2,
    )
    from src.cranovision.training.metrics_v2 import (
        ALL_REPORTED_REGIONS_V2,
        AUXILIARY_REGIONS_V2,
        CASE_STATE_BOTH_EMPTY,
        CASE_STATE_BOTH_PRESENT,
        CASE_STATE_FN_EMPTY_PRED,
        CASE_STATE_FP_EMPTY_REF,
        DEFAULT_HD95_PENALTY_MM,
        PRIMARY_REGIONS_V2,
        aggregate_cohort_metrics_v2,
        evaluate_case_v2,
    )
else:
    from ..data.labels_v2 import (
        ALL_BRATS_2024_SUBREGIONS_V2,
        CLASS_CODES_V2,
        NUM_CLASSES_V2,
        build_region_masks,
        validate_raw_labels,
    )
    from ..inference.ensemble_v2 import (
        DEFAULT_AFFINE_ATOL_V2,
        DEFAULT_AFFINE_RTOL_V2,
        DEFAULT_TIE_BREAKER_MODEL_V2,
        ENSEMBLE_MODEL_ORDER_V2,
        ENSEMBLE_V2_VERSION,
        fuse_hard_masks_majority_v2,
        load_prediction_volume_v2,
        save_fused_mask_nifti_v2,
        validate_matched_prediction_triplet_v2,
    )
    from ..training.metrics_v2 import (
        ALL_REPORTED_REGIONS_V2,
        AUXILIARY_REGIONS_V2,
        CASE_STATE_BOTH_EMPTY,
        CASE_STATE_BOTH_PRESENT,
        CASE_STATE_FN_EMPTY_PRED,
        CASE_STATE_FP_EMPTY_REF,
        DEFAULT_HD95_PENALTY_MM,
        PRIMARY_REGIONS_V2,
        aggregate_cohort_metrics_v2,
        evaluate_case_v2,
    )

ENSEMBLE_BENCHMARK_V2_VERSION = "cranovision_ensemble_benchmark_v2.0.0"
ALL_BENCHMARK_MODELS_V2: Tuple[str, ...] = ("attention_unet", "nnunet", "swin_unetr", "ensemble")

# Expected verified SHA-256 digests of the three Fold 0 checkpoints & nnU-Net metadata
EXPECTED_ARTIFACT_SHA256_V2: Dict[str, str] = {
    "attention_unet_checkpoint": "469023f6bdd36877f8ecde3dbff91280a5c7c05e61da3efb9a5696f5f458d600",
    "nnunet_checkpoint_best": "db920fce0a5570266c49a2a0d3a58f59c84447c421347bffd95477ff476d3b80",
    "nnunet_dataset_json": "21d2fd8aae899b43342c7f9b3573b35ec368564f1ddbc897805904c635186c98",
    "nnunet_plans_json": "0f82bdaf2fe7128c042cdcdf0dd07a8347e2014193583e6d02ea22b974a6c7f4",
    "swin_unetr_checkpoint": "f9f694f131babd529e9e8d2feec1c73ace9a7b31797fb4fa2440de16fac72692",
}

# Recovered single-model baseline Macro-4 Dice references (exact values from recovered JSONs)
RECOVERED_BASELINE_MACRO4_V2: Dict[str, Dict[str, float]] = {
    "attention_unet": {
        "macro4_dice_all": 0.6065234123742176,
        "macro4_dice_present_ref": 0.6846846737447786,
        "macro4_hd95_defined_mm": 22.11949403183042,
        "macro4_hd95_penalized_mm": 70.09248660778435,
    },
    "nnunet": {
        "macro4_dice_all": 0.746137,
        "macro4_dice_present_ref": 0.761980,
        "macro4_hd95_defined_mm": 3.56,
        "macro4_hd95_penalized_mm": 58.31,
    },
    "swin_unetr": {
        "macro4_dice_all": 0.6581058632934799,
        "macro4_dice_present_ref": 0.7564934224035544,
        "macro4_hd95_defined_mm": 7.965513665229,
        "macro4_hd95_penalized_mm": 56.32182735991866,
    },
}

BASELINE_CONSISTENCY_TOLERANCE_DICE: float = 1e-4


def compute_file_sha256_v2(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _write_json_atomic(path: Path, payload: Mapping[str, Any]) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    token = f"{os.getpid()}.{threading.get_ident()}.{uuid.uuid4().hex[:8]}"
    tmp = path.parent / f".{path.name}.{token}.tmp"
    try:
        tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)
    return path


def default_ensemble_benchmark_paths_v2(
    *,
    repo_root: Optional[Path] = None,
    readonly_artifact_root: Optional[Path] = None,
) -> Dict[str, Path]:
    """Return canonical paths (writable outputs strictly in ``repo_root/outputs/``)."""
    root = Path(repo_root).resolve() if repo_root is not None else Path(__file__).resolve().parents[3]
    ro_env = os.getenv("CRANIOVISION_ARTIFACT_ROOT")
    ro_root = (
        Path(readonly_artifact_root).resolve()
        if readonly_artifact_root is not None
        else (Path(ro_env).resolve() if ro_env else root)
    )
    nnunet_model_dir = (
        ro_root
        / "outputs"
        / "nnunet_fold0_kaggle_recovered"
        / "outputs"
        / "nnunet_v2_fold0_pilot"
        / "nnUNet_results"
        / "Dataset501_CranioVisionBraTSF0"
        / "nnUNetTrainer_50epochs_SaveEveryEpoch__nnUNetPlans__3d_fullres"
    )
    return {
        "repo_root": root,
        "readonly_artifact_root": ro_root,
        "manifest_path": root / "data" / "splits" / "brats_gli_2024_5fold_patient_grouped_v1.json",
        "raw_data_dir": ro_root / "data" / "raw" / "BraTS2024_small_dataset",
        "attention_unet_checkpoint": (
            ro_root
            / "outputs"
            / "m3e_kaggle_recovered"
            / "m3e_fold0_instancenorm_cew5_50ep"
            / "checkpoints"
            / "best.pt"
        ),
        "attention_unet_pred_dir": (
            ro_root
            / "outputs"
            / "m3e_kaggle_recovered"
            / "m3e_fold0_instancenorm_cew5_50ep"
            / "post_eval"
            / "best_checkpoint"
            / "predictions"
        ),
        "nnunet_model_dir": nnunet_model_dir,
        "nnunet_checkpoint_best": nnunet_model_dir / "fold_0" / "checkpoint_best.pth",
        "nnunet_checkpoint_final": nnunet_model_dir / "fold_0" / "checkpoint_final.pth",
        "nnunet_dataset_json": nnunet_model_dir / "dataset.json",
        "nnunet_plans_json": nnunet_model_dir / "plans.json",
        "nnunet_pred_dir": nnunet_model_dir / "fold_0" / "validation",
        "swin_unetr_checkpoint": (
            ro_root
            / "outputs"
            / "swin_unetr_latest_review"
            / "outputs"
            / "swin_unetr_fold0_baseline"
            / "checkpoints"
            / "best.pt"
        ),
        "swin_unetr_pred_dir": (
            ro_root
            / "outputs"
            / "swin_unetr_latest_review"
            / "outputs"
            / "swin_unetr_fold0_baseline"
            / "native_preds_best"
        ),
        "output_dir": root / "outputs" / "ensemble_fold0_benchmark",
    }


def load_fold0_inner_val_partition_v2(manifest_path: Path) -> Dict[str, Any]:
    """Load Fold 0 partition from the canonical patient-grouped split manifest."""
    manifest_path = Path(manifest_path)
    doc = json.loads(manifest_path.read_text(encoding="utf-8"))
    fold0 = None
    for entry in doc["folds"]:
        if int(entry["fold"]) == 0:
            fold0 = entry
            break
    if fold0 is None:
        raise ValueError(f"Fold 0 entry not found in manifest: {manifest_path}")

    val_cases = sorted(str(c) for c in fold0["val_cases"])
    val_patients = sorted(str(p) for p in fold0["val_patients"])
    test_cases = sorted(str(c) for c in fold0["test_cases"])
    test_patients = sorted(str(p) for p in fold0["test_patients"])
    train_cases = sorted(str(c) for c in fold0["train_cases"])

    if len(val_cases) != 41 or len(val_patients) != 8:
        raise ValueError(
            f"Expected 41 Fold 0 inner-val cases across 8 groups, got {len(val_cases)} cases / {len(val_patients)} groups."
        )
    if set(val_cases) & set(test_cases):
        raise ValueError("Manifest integrity failure: Fold 0 val_cases and test_cases overlap!")
    if set(val_patients) & set(test_patients):
        raise ValueError("Manifest integrity failure: Fold 0 val_patients and test_patients overlap!")

    case_to_patient: Dict[str, str] = {}
    for cid in val_cases:
        pid = "-".join(cid.split("-")[:-1])
        if pid not in val_patients:
            raise ValueError(f"Derived patient_id={pid!r} for case {cid!r} not in Fold 0 val_patients.")
        case_to_patient[cid] = pid

    return {
        "manifest_id": str(doc["manifest_id"]),
        "manifest_structure_sha256": str(doc["manifest_structure_sha256"]),
        "manifest_file_sha256": compute_file_sha256_v2(manifest_path),
        "val_cases": val_cases,
        "val_patients": val_patients,
        "test_cases_locked": test_cases,
        "test_patients_locked": test_patients,
        "train_cases": train_cases,
        "case_to_patient": case_to_patient,
    }


def enforce_fold0_inner_val_only_v2(
    case_ids: Sequence[str],
    fold0: Mapping[str, Any],
    *,
    context: str = "",
) -> List[str]:
    """
    Strictly enforce that ``case_ids`` equals the exact 41 Fold 0 inner-validation
    cases and contains ZERO locked outer-test cases.
    """
    prefix = f"[{context}] " if context else ""
    seen_list = [str(c) for c in case_ids]
    if len(seen_list) != len(set(seen_list)):
        raise ValueError(f"{prefix}Duplicate case_ids detected.")
    seen_set = set(seen_list)
    locked_test = set(fold0["test_cases_locked"])
    test_overlap = sorted(seen_set & locked_test)
    if test_overlap:
        raise ValueError(
            f"{prefix}OUTER-TEST LOCK VIOLATION: {len(test_overlap)} locked outer-test case(s) "
            f"detected: {test_overlap[:5]}."
        )
    expected_val = set(fold0["val_cases"])
    missing = sorted(expected_val - seen_set)
    extra = sorted(seen_set - expected_val)
    if missing or extra:
        raise ValueError(
            f"{prefix}Case set does not match exact 41 Fold 0 inner-val cases: "
            f"missing={missing[:5]} (n={len(missing)}), extra={extra[:5]} (n={len(extra)})."
        )
    return sorted(seen_list)


def verify_checkpoint_and_artifact_hashes_v2(
    paths: Mapping[str, Path],
    *,
    expected_hashes: Mapping[str, str] = EXPECTED_ARTIFACT_SHA256_V2,
) -> Dict[str, Any]:
    """Verify SHA-256 digests of all required checkpoints and nnU-Net config artifacts."""
    results: Dict[str, Any] = {}
    errors: List[str] = []
    for key, exp_sha in expected_hashes.items():
        fp = Path(paths[key])
        if not fp.is_file():
            errors.append(f"Missing artifact {key}: {fp}")
            results[key] = {"path": str(fp), "exists": False, "expected_sha256": exp_sha, "actual_sha256": None, "matched": False}
            continue
        actual = compute_file_sha256_v2(fp)
        matched = (actual.lower() == exp_sha.lower())
        if not matched:
            errors.append(f"SHA-256 mismatch for {key} ({fp}): expected {exp_sha}, got {actual}")
        results[key] = {
            "path": str(fp),
            "exists": True,
            "bytes": int(fp.stat().st_size),
            "expected_sha256": exp_sha,
            "actual_sha256": actual,
            "matched": matched,
        }

    # Optional informational check: nnU-Net checkpoint_final.pth file hash
    if "nnunet_checkpoint_final" in paths and Path(paths["nnunet_checkpoint_final"]).is_file():
        cf = Path(paths["nnunet_checkpoint_final"])
        results["nnunet_checkpoint_final_info"] = {
            "path": str(cf),
            "bytes": int(cf.stat().st_size),
            "actual_sha256": compute_file_sha256_v2(cf),
        }

    if errors:
        raise RuntimeError("Artifact SHA-256 verification failed: " + "; ".join(errors))

    return {
        "all_verified": True,
        "n_artifacts_verified": len(expected_hashes),
        "artifacts": results,
    }


def _scan_prediction_dir_case_ids(pred_dir: Path, suffix: str) -> Dict[str, Path]:
    pred_dir = Path(pred_dir)
    if not pred_dir.is_dir():
        raise FileNotFoundError(f"Prediction directory not found: {pred_dir}")
    mapping: Dict[str, Path] = {}
    for fp in sorted(pred_dir.iterdir()):
        if not fp.is_file():
            continue
        if not fp.name.endswith(suffix):
            continue
        cid = fp.name[: -len(suffix)]
        mapping[cid] = fp
    return mapping


def _compute_all_four_zero_mri_mask(raw_case_dir: Path, case_id: str) -> np.ndarray:
    """Return boolean mask where all four raw MRI modalities (t1n, t1c, t2w, t2f) are exactly 0."""
    zero_mask: Optional[np.ndarray] = None
    for mod in ("t1n", "t1c", "t2w", "t2f"):
        p = raw_case_dir / f"{case_id}-{mod}.nii"
        if not p.is_file():
            p = raw_case_dir / f"{case_id}-{mod}.nii.gz"
        if not p.is_file():
            raise FileNotFoundError(f"[{case_id}] Missing modality {mod} in {raw_case_dir}")
        img = nib.load(str(p))
        arr = np.asanyarray(img.dataobj)
        if zero_mask is None:
            zero_mask = (arr == 0)
        else:
            zero_mask &= (arr == 0)
        del arr, img
    assert zero_mask is not None
    return zero_mask


def _summarize_model_diagnostics_v2(
    case_results: Sequence[Mapping[str, Any]],
    cohort_metrics: Mapping[str, Any],
    zero_mri_fg_voxels: Mapping[str, int],
) -> Dict[str, Any]:
    """Build structured headline, per-region, HD95 (defined-only vs penalized), and ET/NETC/RC FP/FN summaries."""
    pm = cohort_metrics["primary_macro_4"]

    # Macro-4 contributing counts for defined-only HD95
    m4_hd_def_scans = sum(1 for c in case_results if c["primary_macro_4"]["hd95_defined_mm"] is not None)
    m4_hd_def_pts = len({c["patient_id"] for c in case_results if c["primary_macro_4"]["hd95_defined_mm"] is not None})

    per_region: Dict[str, Any] = {}
    for grp, rlist in (("primary_regions", PRIMARY_REGIONS_V2), ("auxiliary_regions", AUXILIARY_REGIONS_V2)):
        for rname in rlist:
            rc = cohort_metrics[grp][rname]
            st = rc["state_counts"]
            def_scans = [c for c in case_results if c[grp][rname]["hd95_defined"]]
            def_pts = sorted({c["patient_id"] for c in def_scans})

            pres_scans = [c for c in case_results if c[grp][rname]["ref_voxels"] > 0]
            overlap_scans = [c for c in pres_scans if c[grp][rname]["intersection_voxels"] > 0]
            disjoint_scans = [
                c for c in pres_scans
                if c[grp][rname]["intersection_voxels"] == 0 and c[grp][rname]["pred_voxels"] > 0
            ]
            fn_scans = [c for c in pres_scans if c[grp][rname]["pred_voxels"] == 0]
            empty_ref_scans = [c for c in case_results if c[grp][rname]["ref_voxels"] == 0]
            fp_empty_ref_scans = [c for c in empty_ref_scans if c[grp][rname]["pred_voxels"] > 0]

            tp_vox = sum(int(c[grp][rname]["intersection_voxels"]) for c in pres_scans)
            within_fp_vox = sum(int(c[grp][rname]["fp_voxels"]) for c in pres_scans)
            absent_fp_vox = sum(int(c[grp][rname]["fp_voxels"]) for c in fp_empty_ref_scans)

            per_region[rname] = {
                "group": "primary" if grp == "primary_regions" else "auxiliary",
                "dice_all_patient_avg": rc["dice_all"]["patient_averaged"],
                "dice_all_scan_level": rc["dice_all"]["scan_level"],
                "dice_present_ref_patient_avg": rc["dice_present_ref"]["patient_averaged"],
                "dice_present_ref_scan_level": rc["dice_present_ref"]["scan_level"],
                "hd95_defined_mm_patient_avg": rc["hd95_defined_mm"]["patient_averaged"],
                "hd95_defined_contributing": {
                    "n_scans": len(def_scans),
                    "n_patients": len(def_pts),
                    "excluded_fn_empty_pred_scans": int(st[CASE_STATE_FN_EMPTY_PRED]),
                    "excluded_fp_empty_ref_scans": int(st[CASE_STATE_FP_EMPTY_REF]),
                    "excluded_both_empty_scans": int(st[CASE_STATE_BOTH_EMPTY]),
                },
                "hd95_penalized_mm_patient_avg": rc["hd95_penalized_mm"]["patient_averaged"],
                "state_counts": dict(st),
                "spatial_overlap_and_fp": {
                    "n_present_ref_scans": len(pres_scans),
                    "n_spatial_overlap_scans": len(overlap_scans),
                    "n_disjoint_pred_scans": len(disjoint_scans),
                    "n_empty_pred_fn_scans": len(fn_scans),
                    "n_empty_pred_fn_patients": len({c["patient_id"] for c in fn_scans}),
                    "total_tp_voxels_on_present_ref": int(tp_vox),
                    "total_within_scan_fp_voxels_on_present_ref": int(within_fp_vox),
                    "n_empty_ref_scans": len(empty_ref_scans),
                    "n_empty_ref_fp_scans": len(fp_empty_ref_scans),
                    "total_empty_ref_fp_voxels": int(absent_fp_vox),
                    "fn_case_ids": sorted(c["case_id"] for c in fn_scans),
                    "disjoint_case_ids": sorted(c["case_id"] for c in disjoint_scans),
                    "fp_empty_ref_case_ids": sorted(c["case_id"] for c in fp_empty_ref_scans),
                },
            }

    return {
        "primary_macro_4": {
            "dice_all_patient_avg": pm["dice_all"]["patient_averaged"],
            "dice_all_scan_level": pm["dice_all"]["scan_level"],
            "dice_present_ref_patient_avg": pm["dice_present_ref"]["patient_averaged"],
            "dice_present_ref_scan_level": pm["dice_present_ref"]["scan_level"],
            "hd95_defined_mm_patient_avg": pm["hd95_defined_mm"]["patient_averaged"],
            "hd95_defined_contributing": {
                "n_scans": m4_hd_def_scans,
                "n_patients": m4_hd_def_pts,
            },
            "hd95_penalized_mm_patient_avg": pm["hd95_penalized_mm"]["patient_averaged"],
        },
        "per_region": per_region,
        "all_four_zero_mri_fg": {
            "total_voxels": int(sum(zero_mri_fg_voxels.values())),
            "n_nonzero_scans": int(sum(1 for v in zero_mri_fg_voxels.values() if v > 0)),
        },
    }


def evaluate_ensemble_ui_gate_v2(
    *,
    ensemble_summary: Mapping[str, Any],
    nnunet_summary: Mapping[str, Any],
    paired_patient_vs_nnunet: Sequence[Mapping[str, Any]],
    n_integrity_or_baseline_errors: int,
) -> Dict[str, Any]:
    """
    Evaluate the predeclared Ensemble UI Decision Rule verbatim.

    PASS for experimental UI exposure ONLY IF ALL hold:
      (a) 0 artifact/geometry/baseline-consistency errors across 41 scans;
      (b) No material degradation vs. nnU-Net v2:
          - Macro-4 All-State delta >= -0.0050
          - Macro-4 Present-Ref delta >= -0.0050
          - Penalized Macro-4 HD95 (337 mm) delta <= +3.0 mm
      (c) ET/NETC/RC guardrails:
          - ET FN <= 9 scans
          - NETC spatial-overlap >= 11/17 scans
          - ET empty-ref FP <= 1 scan AND <= 100 vox
          - NETC empty-ref FP <= 1 scan AND <= 100 vox
          - RC empty-ref FP voxels <= 1.20x nnU-Net
      (d) Either improves at least one primary/key metric (Macro-4 All-State,
          Macro-4 Present-Ref, ET spatial-overlap, NETC spatial-overlap, or
          Penalized Macro-4 HD95) OR achieves parity within 0.005 on both
          Macro-4 Dice metrics while improving >= 4/8 patient groups.
    """
    ens_m4 = ensemble_summary["primary_macro_4"]
    nnu_m4 = nnunet_summary["primary_macro_4"]

    delta_all = float(ens_m4["dice_all_patient_avg"]["mean"]) - float(nnu_m4["dice_all_patient_avg"]["mean"])
    delta_pres = float(ens_m4["dice_present_ref_patient_avg"]["mean"]) - float(nnu_m4["dice_present_ref_patient_avg"]["mean"])
    delta_hd95_pen = float(ens_m4["hd95_penalized_mm_patient_avg"]["mean"]) - float(nnu_m4["hd95_penalized_mm_patient_avg"]["mean"])

    ens_et = ensemble_summary["per_region"]["ET"]["spatial_overlap_and_fp"]
    nnu_et = nnunet_summary["per_region"]["ET"]["spatial_overlap_and_fp"]
    ens_netc = ensemble_summary["per_region"]["NETC"]["spatial_overlap_and_fp"]
    nnu_netc = nnunet_summary["per_region"]["NETC"]["spatial_overlap_and_fp"]
    ens_rc = ensemble_summary["per_region"]["RC"]["spatial_overlap_and_fp"]
    nnu_rc = nnunet_summary["per_region"]["RC"]["spatial_overlap_and_fp"]

    et_fn_scans = int(ens_et["n_empty_pred_fn_scans"])
    netc_overlap_scans = int(ens_netc["n_spatial_overlap_scans"])
    et_fp_scans = int(ens_et["n_empty_ref_fp_scans"])
    et_fp_vox = int(ens_et["total_empty_ref_fp_voxels"])
    netc_fp_scans = int(ens_netc["n_empty_ref_fp_scans"])
    netc_fp_vox = int(ens_netc["total_empty_ref_fp_voxels"])
    rc_fp_vox = int(ens_rc["total_empty_ref_fp_voxels"])
    nnu_rc_fp_vox = int(nnu_rc["total_empty_ref_fp_voxels"])
    rc_fp_limit = 1.20 * float(nnu_rc_fp_vox)

    delta_et_overlap = int(ens_et["n_spatial_overlap_scans"]) - int(nnu_et["n_spatial_overlap_scans"])
    delta_netc_overlap = int(ens_netc["n_spatial_overlap_scans"]) - int(nnu_netc["n_spatial_overlap_scans"])
    n_patients_improved_all = sum(1 for p in paired_patient_vs_nnunet if float(p["delta_macro4_all"]) > 0.0)
    n_patients_total = len(paired_patient_vs_nnunet)

    # Rule (a)
    rule_a_pass = (int(n_integrity_or_baseline_errors) == 0)

    # Rule (b)
    b_all_pass = (delta_all >= -0.0050)
    b_pres_pass = (delta_pres >= -0.0050)
    b_hd95_pass = (delta_hd95_pen <= 3.0)
    rule_b_pass = b_all_pass and b_pres_pass and b_hd95_pass

    # Rule (c)
    c_et_fn_pass = (et_fn_scans <= 9)
    c_netc_ov_pass = (netc_overlap_scans >= 11)
    c_et_fp_pass = (et_fp_scans <= 1) and (et_fp_vox <= 100)
    c_netc_fp_pass = (netc_fp_scans <= 1) and (netc_fp_vox <= 100)
    c_rc_fp_pass = (float(rc_fp_vox) <= rc_fp_limit)
    rule_c_pass = c_et_fn_pass and c_netc_ov_pass and c_et_fp_pass and c_netc_fp_pass and c_rc_fp_pass

    # Rule (d)
    d_improves_key_metric = (
        (delta_all > 0.0)
        or (delta_pres > 0.0)
        or (delta_et_overlap > 0)
        or (delta_netc_overlap > 0)
        or (delta_hd95_pen < 0.0)
    )
    d_parity_and_patient_majority = (
        (abs(delta_all) <= 0.0050)
        and (abs(delta_pres) <= 0.0050)
        and (n_patients_improved_all >= 4)
    )
    rule_d_pass = d_improves_key_metric or d_parity_and_patient_majority

    overall_pass = rule_a_pass and rule_b_pass and rule_c_pass and rule_d_pass
    verdict = (
        "UI Gate: PASS (eligible for experimental UI exposure)"
        if overall_pass
        else "UI Gate: FAIL (withhold from UI)"
    )

    failing_reasons: List[str] = []
    if not rule_a_pass:
        failing_reasons.append(f"Rule (a): {n_integrity_or_baseline_errors} artifact/geometry/baseline errors (must be 0)")
    if not b_all_pass:
        failing_reasons.append(f"Rule (b1): Macro-4 All-State delta {delta_all:+.4f} < -0.0050")
    if not b_pres_pass:
        failing_reasons.append(f"Rule (b2): Macro-4 Present-Ref delta {delta_pres:+.4f} < -0.0050")
    if not b_hd95_pass:
        failing_reasons.append(f"Rule (b3): Penalized Macro-4 HD95 delta {delta_hd95_pen:+.2f} mm > +3.00 mm")
    if not c_et_fn_pass:
        failing_reasons.append(f"Rule (c1): ET FN {et_fn_scans} scans > 9")
    if not c_netc_ov_pass:
        failing_reasons.append(f"Rule (c2): NETC spatial overlap {netc_overlap_scans}/17 < 11/17")
    if not c_et_fp_pass:
        failing_reasons.append(f"Rule (c3): ET empty-ref FP {et_fp_scans} scans / {et_fp_vox} vox (limit <=1 scan & <=100 vox)")
    if not c_netc_fp_pass:
        failing_reasons.append(f"Rule (c4): NETC empty-ref FP {netc_fp_scans} scans / {netc_fp_vox} vox (limit <=1 scan & <=100 vox)")
    if not c_rc_fp_pass:
        failing_reasons.append(
            f"Rule (c5): RC empty-ref FP {rc_fp_vox} vox > 1.20x nnU-Net ({rc_fp_limit:.1f} vox = 1.20 * {nnu_rc_fp_vox})"
        )
    if not rule_d_pass:
        failing_reasons.append(
            f"Rule (d): Neither improved any primary/key metric nor achieved parity-within-0.005 with >=4/8 patient groups improved "
            f"(improved={n_patients_improved_all}/{n_patients_total})"
        )

    return {
        "passed": overall_pass,
        "verdict": verdict,
        "failing_reasons": failing_reasons,
        "rules": {
            "a_integrity_and_baseline_consistency": {
                "passed": rule_a_pass,
                "observed_errors": int(n_integrity_or_baseline_errors),
                "threshold": "0 errors",
            },
            "b_no_material_degradation_vs_nnunet": {
                "passed": rule_b_pass,
                "macro4_all_delta": {"observed": round(delta_all, 6), "threshold": ">= -0.0050", "passed": b_all_pass},
                "macro4_present_ref_delta": {"observed": round(delta_pres, 6), "threshold": ">= -0.0050", "passed": b_pres_pass},
                "macro4_hd95_penalized_delta_mm": {"observed": round(delta_hd95_pen, 4), "threshold": "<= +3.00 mm", "passed": b_hd95_pass},
            },
            "c_et_netc_rc_guardrails": {
                "passed": rule_c_pass,
                "et_fn_scans": {"observed": et_fn_scans, "threshold": "<= 9", "passed": c_et_fn_pass},
                "netc_spatial_overlap_scans": {"observed": netc_overlap_scans, "threshold": ">= 11/17", "passed": c_netc_ov_pass},
                "et_empty_ref_fp": {
                    "observed_scans": et_fp_scans,
                    "observed_voxels": et_fp_vox,
                    "threshold": "<= 1 scan AND <= 100 vox",
                    "passed": c_et_fp_pass,
                },
                "netc_empty_ref_fp": {
                    "observed_scans": netc_fp_scans,
                    "observed_voxels": netc_fp_vox,
                    "threshold": "<= 1 scan AND <= 100 vox",
                    "passed": c_netc_fp_pass,
                },
                "rc_empty_ref_fp_voxels": {
                    "observed_voxels": rc_fp_vox,
                    "nnunet_voxels": nnu_rc_fp_vox,
                    "ratio_vs_nnunet": round(rc_fp_vox / nnu_rc_fp_vox, 4) if nnu_rc_fp_vox > 0 else None,
                    "threshold": f"<= 1.20x nnU-Net ({rc_fp_limit:.1f} vox)",
                    "passed": c_rc_fp_pass,
                },
            },
            "d_improvement_or_patient_majority_parity": {
                "passed": rule_d_pass,
                "improves_any_primary_or_key_metric": d_improves_key_metric,
                "delta_macro4_all": round(delta_all, 6),
                "delta_macro4_present_ref": round(delta_pres, 6),
                "delta_et_spatial_overlap_scans": delta_et_overlap,
                "delta_netc_spatial_overlap_scans": delta_netc_overlap,
                "delta_macro4_hd95_penalized_mm": round(delta_hd95_pen, 4),
                "parity_within_0_005_and_ge_4_of_8_patients": d_parity_and_patient_majority,
                "n_patients_improved_macro4_all": n_patients_improved_all,
                "n_patients_total": n_patients_total,
            },
        },
    }


def _fast_case_dice_only_v2(pred_u8: np.ndarray, ref_u8: np.ndarray, *, case_id: str, patient_id: str) -> Dict[str, Any]:
    """Compute exact metrics_v2 Dice (all-state & present-ref) without HD95 EDT for tie-breaker sensitivity."""
    pred_regs = build_region_masks(pred_u8, ALL_BRATS_2024_SUBREGIONS_V2, validate=False)
    ref_regs = build_region_masks(ref_u8, ALL_BRATS_2024_SUBREGIONS_V2, validate=False)
    reg_dices: Dict[str, Dict[str, Optional[float]]] = {}
    for rname in ALL_REPORTED_REGIONS_V2:
        pb = pred_regs[rname]
        rb = ref_regs[rname]
        pv = int(np.count_nonzero(pb))
        rv = int(np.count_nonzero(rb))
        if rv == 0 and pv == 0:
            d = 1.0
        elif rv == 0 or pv == 0:
            d = 0.0
        else:
            inter = int(np.count_nonzero(pb & rb))
            d = float((2.0 * inter) / float(pv + rv))
        reg_dices[rname] = {"dice": d, "dice_present_ref": d if rv > 0 else None}
    prim_all = [float(reg_dices[r]["dice"]) for r in PRIMARY_REGIONS_V2]
    prim_pres = [float(reg_dices[r]["dice_present_ref"]) for r in PRIMARY_REGIONS_V2 if reg_dices[r]["dice_present_ref"] is not None]
    return {
        "case_id": case_id,
        "patient_id": patient_id,
        "macro4_dice_all": float(np.mean(prim_all)),
        "macro4_dice_present_ref": float(np.mean(prim_pres)) if prim_pres else None,
        "regions": reg_dices,
    }


def _aggregate_fast_dice_only_v2(rows: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    def _pt_avg(vals_by_pt: Mapping[str, List[Optional[float]]]) -> float:
        pmeans = []
        for vals in vals_by_pt.values():
            f = [float(v) for v in vals if v is not None]
            if f:
                pmeans.append(float(np.mean(f)))
        return float(np.mean(pmeans)) if pmeans else float("nan")

    m4_all: Dict[str, List[Optional[float]]] = defaultdict(list)
    m4_pres: Dict[str, List[Optional[float]]] = defaultdict(list)
    reg_all: Dict[str, Dict[str, List[Optional[float]]]] = {r: defaultdict(list) for r in ALL_REPORTED_REGIONS_V2}
    reg_pres: Dict[str, Dict[str, List[Optional[float]]]] = {r: defaultdict(list) for r in ALL_REPORTED_REGIONS_V2}
    for row in rows:
        pid = str(row["patient_id"])
        m4_all[pid].append(row["macro4_dice_all"])
        m4_pres[pid].append(row["macro4_dice_present_ref"])
        for r in ALL_REPORTED_REGIONS_V2:
            reg_all[r][pid].append(row["regions"][r]["dice"])
            reg_pres[r][pid].append(row["regions"][r]["dice_present_ref"])
    return {
        "macro4_dice_all_pt": round(_pt_avg(m4_all), 6),
        "macro4_dice_present_ref_pt": round(_pt_avg(m4_pres), 6),
        "per_region_present_ref_dice_pt": {r: round(_pt_avg(reg_pres[r]), 6) for r in ALL_REPORTED_REGIONS_V2},
        "per_region_all_dice_pt": {r: round(_pt_avg(reg_all[r]), 6) for r in ALL_REPORTED_REGIONS_V2},
    }


def _aggregate_tie_break_stats_v2(
    per_case_voting: Sequence[Mapping[str, Any]],
    alt_metric_sensitivity: Mapping[str, Mapping[str, Any]],
) -> Dict[str, Any]:
    """Aggregate exact 3-way tie-break and majority-vote statistics across all 41 scans."""
    tot_vox = sum(int(v["total_voxels"]) for v in per_case_voting)
    tot_unan = sum(int(v["unanimous_voxels"]) for v in per_case_voting)
    tot_unan_bg = sum(int(v["unanimous_background_voxels"]) for v in per_case_voting)
    tot_unan_fg = sum(int(v["unanimous_foreground_voxels"]) for v in per_case_voting)
    tot_maj = sum(int(v["majority_2of3_voxels"]) for v in per_case_voting)
    tot_pair_an = sum(int(v["majority_pair_breakdown"]["attention_unet_and_nnunet"]) for v in per_case_voting)
    tot_pair_as = sum(int(v["majority_pair_breakdown"]["attention_unet_and_swin_unetr"]) for v in per_case_voting)
    tot_pair_ns = sum(int(v["majority_pair_breakdown"]["nnunet_and_swin_unetr"]) for v in per_case_voting)
    tot_ties = sum(int(v["three_way_tie_voxels"]) for v in per_case_voting)
    tot_fg_union = sum(int(v["foreground_union_voxels"]) for v in per_case_voting)
    tot_fg_unan = sum(int(v["foreground_union_unanimous_voxels"]) for v in per_case_voting)
    tot_fg_maj = sum(int(v["foreground_union_majority_2of3_voxels"]) for v in per_case_voting)
    tot_fg_ties = sum(int(v["foreground_union_three_way_tie_voxels"]) for v in per_case_voting)

    diff_vs_alt = {
        m: sum(int(v["voxels_changed_vs_alternative_tie_breaker"][m]) for v in per_case_voting)
        for m in ENSEMBLE_MODEL_ORDER_V2
    }
    per_label_res = {
        m: {
            CLASS_CODES_V2[lbl]: sum(
                int(v["per_label_tie_resolution_by_tie_breaker"][m][CLASS_CODES_V2[lbl]])
                for v in per_case_voting
            )
            for lbl in range(NUM_CLASSES_V2)
        }
        for m in ENSEMBLE_MODEL_ORDER_V2
    }
    transitions_agg: Dict[str, Dict[str, int]] = defaultdict(lambda: defaultdict(int))
    triplets_agg: Dict[str, int] = defaultdict(int)
    for v in per_case_voting:
        for alt_m, tmap in v["tie_label_transitions_from_alternative_to_chosen"].items():
            for k, cnt in tmap.items():
                transitions_agg[alt_m][k] += int(cnt)
        for tk, cnt in v["three_way_tie_triplet_counts_attn_nnu_swin"].items():
            triplets_agg[tk] += int(cnt)

    tie_counts_per_scan = [int(v["three_way_tie_voxels"]) for v in per_case_voting]
    tie_frac_fg_per_scan = [float(v["foreground_union_three_way_tie_fraction"]) for v in per_case_voting]
    top_tie_scans = sorted(
        per_case_voting,
        key=lambda v: (-int(v["three_way_tie_voxels"]), str(v["case_id"])),
    )[:10]

    return {
        "ensemble_version": ENSEMBLE_V2_VERSION,
        "tie_breaker": DEFAULT_TIE_BREAKER_MODEL_V2,
        "n_scans": len(per_case_voting),
        "n_scans_with_nonzero_3way_ties": int(sum(1 for c in tie_counts_per_scan if c > 0)),
        "cohort_voxel_totals": {
            "total_voxels": tot_vox,
            "unanimous_voxels": tot_unan,
            "unanimous_fraction": float(tot_unan / tot_vox) if tot_vox > 0 else 0.0,
            "unanimous_background_voxels": tot_unan_bg,
            "unanimous_foreground_voxels": tot_unan_fg,
            "majority_2of3_voxels": tot_maj,
            "majority_2of3_fraction": float(tot_maj / tot_vox) if tot_vox > 0 else 0.0,
            "majority_pair_breakdown": {
                "attention_unet_and_nnunet": tot_pair_an,
                "attention_unet_and_swin_unetr": tot_pair_as,
                "nnunet_and_swin_unetr": tot_pair_ns,
            },
            "three_way_tie_voxels": tot_ties,
            "three_way_tie_fraction": float(tot_ties / tot_vox) if tot_vox > 0 else 0.0,
            "foreground_union_voxels": tot_fg_union,
            "foreground_union_unanimous_voxels": tot_fg_unan,
            "foreground_union_unanimous_fraction": float(tot_fg_unan / tot_fg_union) if tot_fg_union > 0 else 0.0,
            "foreground_union_majority_2of3_voxels": tot_fg_maj,
            "foreground_union_majority_2of3_fraction": float(tot_fg_maj / tot_fg_union) if tot_fg_union > 0 else 0.0,
            "foreground_union_three_way_tie_voxels": tot_fg_ties,
            "foreground_union_three_way_tie_fraction": float(tot_fg_ties / tot_fg_union) if tot_fg_union > 0 else 0.0,
        },
        "per_scan_3way_tie_distribution": {
            "min_voxels": int(min(tie_counts_per_scan)) if tie_counts_per_scan else 0,
            "median_voxels": float(np.median(tie_counts_per_scan)) if tie_counts_per_scan else 0.0,
            "mean_voxels": float(np.mean(tie_counts_per_scan)) if tie_counts_per_scan else 0.0,
            "max_voxels": int(max(tie_counts_per_scan)) if tie_counts_per_scan else 0,
            "median_fg_union_tie_fraction": float(np.median(tie_frac_fg_per_scan)) if tie_frac_fg_per_scan else 0.0,
            "max_fg_union_tie_fraction": float(max(tie_frac_fg_per_scan)) if tie_frac_fg_per_scan else 0.0,
        },
        "voxels_changed_vs_alternative_tie_breaker": diff_vs_alt,
        "per_label_tie_resolution_by_tie_breaker": per_label_res,
        "tie_label_transitions_from_alternative_to_nnunet": {
            k: dict(sorted(v.items(), key=lambda kv: (-kv[1], kv[0])))
            for k, v in transitions_agg.items()
        },
        "three_way_tie_triplet_counts_attn_nnu_swin": dict(
            sorted(triplets_agg.items(), key=lambda kv: (-kv[1], kv[0]))
        ),
        "alternative_tie_breaker_cohort_metric_sensitivity": alt_metric_sensitivity,
        "top_10_scans_by_3way_ties": [
            {
                "case_id": str(v["case_id"]),
                "three_way_tie_voxels": int(v["three_way_tie_voxels"]),
                "foreground_union_voxels": int(v["foreground_union_voxels"]),
                "foreground_union_three_way_tie_fraction": round(float(v["foreground_union_three_way_tie_fraction"]), 6),
                "nnunet_tie_labels": v["per_label_tie_resolution_by_tie_breaker"]["nnunet"],
            }
            for v in top_tie_scans
        ],
        "per_case_voting_stats": list(per_case_voting),
    }


def run_fold0_ensemble_benchmark_v2(
    *,
    paths: Optional[Mapping[str, Path]] = None,
    n_bootstrap: int = 2000,
    bootstrap_seed: int = 2024,
    penalty_hd95_mm: float = DEFAULT_HD95_PENALTY_MM,
    save_fused_niftis: bool = True,
    max_workers: int = 1,
    use_scan_cache: bool = True,
) -> Dict[str, Any]:
    """
    Execute the complete Fold 0 inner-validation 3-model hard-mask ensemble benchmark.
    """
    cfg = dict(default_ensemble_benchmark_paths_v2()) if paths is None else dict(paths)
    out_dir = Path(cfg["output_dir"])
    fused_dir = out_dir / "fused_predictions"
    out_dir.mkdir(parents=True, exist_ok=True)
    if save_fused_niftis:
        fused_dir.mkdir(parents=True, exist_ok=True)

    # 1. Verify checkpoint & config SHA-256 hashes (strictly read-only)
    hash_verification = verify_checkpoint_and_artifact_hashes_v2(cfg)

    # 2. Load Fold 0 inner-val manifest & enforce strict outer-test lock on all 3 pred dirs
    fold0 = load_fold0_inner_val_partition_v2(cfg["manifest_path"])

    pred_maps = {
        "attention_unet": _scan_prediction_dir_case_ids(cfg["attention_unet_pred_dir"], "_pred_native.nii.gz"),
        "nnunet": _scan_prediction_dir_case_ids(cfg["nnunet_pred_dir"], ".nii"),
        "swin_unetr": _scan_prediction_dir_case_ids(cfg["swin_unetr_pred_dir"], "_pred.nii.gz"),
    }
    for mname, pmap in pred_maps.items():
        enforce_fold0_inner_val_only_v2(list(pmap.keys()), fold0, context=f"pred_dir:{mname}")

    # 3. Validate every scan triplet against native reference grid, fuse, and score all 4 models
    per_model_case_results: Dict[str, List[Dict[str, Any]]] = {m: [] for m in ALL_BENCHMARK_MODELS_V2}
    per_model_zero_mri_fg: Dict[str, Dict[str, int]] = {m: {} for m in ALL_BENCHMARK_MODELS_V2}
    alt_tb_case_results: Dict[str, List[Dict[str, Any]]] = {
        "attention_unet": [],
        "swin_unetr": [],
    }
    per_case_voting_stats: List[Dict[str, Any]] = []
    per_case_geometry_audit: List[Dict[str, Any]] = []
    geometry_errors: List[str] = []

    raw_data_dir = Path(cfg["raw_data_dir"])
    cache_dir = out_dir / ".scan_cache"
    if use_scan_cache:
        cache_dir.mkdir(parents=True, exist_ok=True)
    n_total_cases = len(fold0["val_cases"])
    t_loop_start = time.monotonic()

    def _eval_case_with_oom_retry(
        m_arr: np.ndarray,
        r_arr: np.ndarray,
        *,
        cid_val: str,
        pid_val: str,
        sp_val: Tuple[float, float, float],
    ) -> Dict[str, Any]:
        for attempt in range(5):
            try:
                return evaluate_case_v2(
                    m_arr,
                    r_arr,
                    case_id=cid_val,
                    patient_id=pid_val,
                    spacing_mm=sp_val,
                    penalty_hd95_mm=penalty_hd95_mm,
                )
            except MemoryError:
                gc.collect()
                if attempt == 4:
                    raise
                time.sleep(2.5 * (attempt + 1))
        raise RuntimeError("Unreachable")

    def _process_single_scan(cid: str, pid: str, fused_nifti_p: Path) -> Dict[str, Any]:
        raw_case_dir = raw_data_dir / cid
        ref_seg_path = raw_case_dir / f"{cid}-seg.nii"
        if not ref_seg_path.is_file():
            ref_seg_path = raw_case_dir / f"{cid}-seg.nii.gz"
        if not ref_seg_path.is_file():
            raise FileNotFoundError(f"[{cid}] Missing reference segmentation mask in {raw_case_dir}")

        ref_img = nib.load(str(ref_seg_path))
        ref_arr_raw = np.asanyarray(ref_img.dataobj)
        validate_raw_labels(ref_arr_raw, context=f"{cid}:reference")
        ref_mask_u8 = (
            np.rint(ref_arr_raw).astype(np.uint8)
            if np.issubdtype(ref_arr_raw.dtype, np.floating)
            else ref_arr_raw.astype(np.uint8, copy=False)
        )
        ref_affine = np.asarray(ref_img.affine, dtype=np.float64)
        spacing_mm = tuple(float(s) for s in nib.affines.voxel_sizes(ref_affine))
        del ref_arr_raw, ref_img

        triplet = {
            mname: load_prediction_volume_v2(pred_maps[mname][cid], model_name=mname, case_id=cid)
            for mname in ENSEMBLE_MODEL_ORDER_V2
        }

        geom_check = validate_matched_prediction_triplet_v2(
            triplet,
            expected_case_id=cid,
            reference_shape=ref_mask_u8.shape,
            reference_affine=ref_affine,
            rtol=DEFAULT_AFFINE_RTOL_V2,
            atol=DEFAULT_AFFINE_ATOL_V2,
        )

        # Primary deterministic hard-mask majority vote (tie-breaker = nnunet)
        fused_res = fuse_hard_masks_majority_v2(
            triplet["attention_unet"].mask,
            triplet["nnunet"].mask,
            triplet["swin_unetr"].mask,
            tie_breaker=DEFAULT_TIE_BREAKER_MODEL_V2,
            case_id=cid,
            validate_labels=False,
        )
        fused_mask = fused_res["fused_mask"]

        if save_fused_niftis:
            save_fused_mask_nifti_v2(
                fused_mask,
                reference_affine=ref_affine,
                output_path=fused_nifti_p,
                case_id=cid,
            )

        # Exact Dice sensitivity for alternative fixed tie-breakers (attention_unet, swin_unetr)
        case_alt_dice: Dict[str, Any] = {}
        for alt_tb in ("attention_unet", "swin_unetr"):
            alt_fused = fuse_hard_masks_majority_v2(
                triplet["attention_unet"].mask,
                triplet["nnunet"].mask,
                triplet["swin_unetr"].mask,
                tie_breaker=alt_tb,
                case_id=cid,
                validate_labels=False,
            )["fused_mask"]
            case_alt_dice[alt_tb] = _fast_case_dice_only_v2(alt_fused, ref_mask_u8, case_id=cid, patient_id=pid)
            del alt_fused

        # All-4-zero-MRI mask check across all 4 outputs
        zero_mri_mask = _compute_all_four_zero_mri_mask(raw_case_dir, cid)

        masks_all_4 = {
            "attention_unet": triplet["attention_unet"].mask,
            "nnunet": triplet["nnunet"].mask,
            "swin_unetr": triplet["swin_unetr"].mask,
            "ensemble": fused_mask,
        }
        case_zero_fg: Dict[str, int] = {
            mname: int(np.count_nonzero(zero_mri_mask & (masks_all_4[mname] > 0)))
            for mname in ALL_BENCHMARK_MODELS_V2
        }
        del zero_mri_mask

        # Score all 4 models using exact metrics_v2.evaluate_case_v2
        case_cr_map: Dict[str, Any] = {}
        if int(max_workers) > 1:
            def _eval_one(mname: str) -> Tuple[str, Dict[str, Any]]:
                return mname, _eval_case_with_oom_retry(
                    masks_all_4[mname],
                    ref_mask_u8,
                    cid_val=cid,
                    pid_val=pid,
                    sp_val=spacing_mm,
                )

            with ThreadPoolExecutor(max_workers=int(max_workers)) as pool:
                for mname, cr in pool.map(_eval_one, ALL_BENCHMARK_MODELS_V2):
                    case_cr_map[mname] = cr
        else:
            for mname in ALL_BENCHMARK_MODELS_V2:
                case_cr_map[mname] = _eval_case_with_oom_retry(
                    masks_all_4[mname],
                    ref_mask_u8,
                    cid_val=cid,
                    pid_val=pid,
                    sp_val=spacing_mm,
                )

        del masks_all_4, fused_mask, triplet, ref_mask_u8
        gc.collect()
        return {
            "case_id": cid,
            "penalty_hd95_mm": float(penalty_hd95_mm),
            "geometry_audit": geom_check,
            "voting_stats": fused_res["voting_stats"],
            "alt_tb_dice": case_alt_dice,
            "zero_mri_fg": case_zero_fg,
            "case_results": case_cr_map,
        }

    for idx, cid in enumerate(fold0["val_cases"], start=1):
        t_case_start = time.monotonic()
        pid = fold0["case_to_patient"][cid]
        cache_file = cache_dir / f"{cid}.json"
        fused_nifti_p = fused_dir / f"{cid}_ensemble_pred.nii.gz"

        scan_record: Optional[Dict[str, Any]] = None
        from_cache = False
        if use_scan_cache and cache_file.is_file() and ((not save_fused_niftis) or fused_nifti_p.is_file()):
            cached = json.loads(cache_file.read_text(encoding="utf-8"))
            if float(cached.get("penalty_hd95_mm", -1.0)) == float(penalty_hd95_mm):
                scan_record = cached
                from_cache = True

        if scan_record is None:
            for attempt in range(10):
                try:
                    scan_record = _process_single_scan(cid, pid, fused_nifti_p)
                    break
                except MemoryError:
                    gc.collect()
                    if attempt == 9:
                        raise
                    print(f"[{idx:02d}/{n_total_cases}] transient MemoryError on {cid} (attempt {attempt + 1}/10); retrying in 5s...", flush=True)
                    time.sleep(5.0)
            assert scan_record is not None
            if use_scan_cache:
                _write_json_atomic(cache_file, scan_record)

        per_case_geometry_audit.append(scan_record["geometry_audit"])
        per_case_voting_stats.append(scan_record["voting_stats"])
        for alt_tb in ("attention_unet", "swin_unetr"):
            alt_tb_case_results[alt_tb].append(scan_record["alt_tb_dice"][alt_tb])
        for mname in ALL_BENCHMARK_MODELS_V2:
            per_model_zero_mri_fg[mname][cid] = int(scan_record["zero_mri_fg"][mname])
            per_model_case_results[mname].append(scan_record["case_results"][mname])

        dt_case = time.monotonic() - t_case_start
        dt_tot = time.monotonic() - t_loop_start
        if idx == 1 or idx % 5 == 0 or idx == n_total_cases:
            tag = "cached" if from_cache else f"{dt_case:.1f}s"
            print(f"[{idx:02d}/{n_total_cases}] scored {cid} ({tag}; total {dt_tot:.1f}s)", flush=True)

    # 4. Aggregate cohort metrics_v2 for all 4 models + alternative tie-breakers
    cohort_metrics: Dict[str, Dict[str, Any]] = {}
    model_summaries: Dict[str, Dict[str, Any]] = {}
    for mname in ALL_BENCHMARK_MODELS_V2:
        cm = aggregate_cohort_metrics_v2(
            per_model_case_results[mname],
            n_bootstrap=n_bootstrap,
            confidence_level=0.95,
            seed=bootstrap_seed,
        )
        cohort_metrics[mname] = cm
        model_summaries[mname] = _summarize_model_diagnostics_v2(
            per_model_case_results[mname],
            cm,
            per_model_zero_mri_fg[mname],
        )

    ens_cm = cohort_metrics["ensemble"]
    alt_metric_sensitivity: Dict[str, Dict[str, Any]] = {
        "nnunet": {
            "macro4_dice_all_pt": round(float(ens_cm["primary_macro_4"]["dice_all"]["patient_averaged"]["mean"]), 6),
            "macro4_dice_present_ref_pt": round(
                float(ens_cm["primary_macro_4"]["dice_present_ref"]["patient_averaged"]["mean"]), 6
            ),
            "per_region_present_ref_dice_pt": {
                r: round(
                    float(
                        ens_cm["primary_regions" if r in PRIMARY_REGIONS_V2 else "auxiliary_regions"][r][
                            "dice_present_ref"
                        ]["patient_averaged"]["mean"]
                    ),
                    6,
                )
                for r in ALL_REPORTED_REGIONS_V2
            },
            "per_region_all_dice_pt": {
                r: round(
                    float(
                        ens_cm["primary_regions" if r in PRIMARY_REGIONS_V2 else "auxiliary_regions"][r][
                            "dice_all"
                        ]["patient_averaged"]["mean"]
                    ),
                    6,
                )
                for r in ALL_REPORTED_REGIONS_V2
            },
        }
    }
    for alt_tb in ("attention_unet", "swin_unetr"):
        alt_metric_sensitivity[alt_tb] = _aggregate_fast_dice_only_v2(alt_tb_case_results[alt_tb])

    # 5. Baseline-consistency verification against recovered single-model reports
    baseline_consistency: Dict[str, Any] = {}
    baseline_errors: List[str] = []
    for mname, ref_vals in RECOVERED_BASELINE_MACRO4_V2.items():
        obs_all = float(model_summaries[mname]["primary_macro_4"]["dice_all_patient_avg"]["mean"])
        obs_pres = float(model_summaries[mname]["primary_macro_4"]["dice_present_ref_patient_avg"]["mean"])
        obs_hd_def = float(model_summaries[mname]["primary_macro_4"]["hd95_defined_mm_patient_avg"]["mean"])
        obs_hd_pen = float(model_summaries[mname]["primary_macro_4"]["hd95_penalized_mm_patient_avg"]["mean"])

        diff_all = obs_all - ref_vals["macro4_dice_all"]
        diff_pres = obs_pres - ref_vals["macro4_dice_present_ref"]
        diff_hd_def = obs_hd_def - ref_vals["macro4_hd95_defined_mm"]
        diff_hd_pen = obs_hd_pen - ref_vals["macro4_hd95_penalized_mm"]
        matched = (abs(diff_all) <= BASELINE_CONSISTENCY_TOLERANCE_DICE) and (
            abs(diff_pres) <= BASELINE_CONSISTENCY_TOLERANCE_DICE
        )
        if not matched:
            baseline_errors.append(
                f"Baseline Dice drift for {mname}: all_diff={diff_all:+.6f}, pres_diff={diff_pres:+.6f}"
            )
        baseline_consistency[mname] = {
            "recomputed_macro4_all": obs_all,
            "recovered_baseline_macro4_all": ref_vals["macro4_dice_all"],
            "diff_macro4_all": diff_all,
            "recomputed_macro4_present_ref": obs_pres,
            "recovered_baseline_macro4_present_ref": ref_vals["macro4_dice_present_ref"],
            "diff_macro4_present_ref": diff_pres,
            "recomputed_macro4_hd95_defined_mm": obs_hd_def,
            "recovered_baseline_macro4_hd95_defined_mm": ref_vals["macro4_hd95_defined_mm"],
            "diff_macro4_hd95_defined_mm": diff_hd_def,
            "recomputed_macro4_hd95_penalized_mm": obs_hd_pen,
            "recovered_baseline_macro4_hd95_penalized_mm": ref_vals["macro4_hd95_penalized_mm"],
            "diff_macro4_hd95_penalized_mm": diff_hd_pen,
            "dice_within_tolerance": matched,
        }

    # 6. Paired per-group (8 base-ID groups) comparisons vs each constituent model
    case_by_model_and_id = {
        m: {c["case_id"]: c for c in per_model_case_results[m]}
        for m in ALL_BENCHMARK_MODELS_V2
    }
    patient_level_table: List[Dict[str, Any]] = []
    paired_vs_model: Dict[str, List[Dict[str, Any]]] = {m: [] for m in ENSEMBLE_MODEL_ORDER_V2}

    for pid in fold0["val_patients"]:
        p_cids = [c for c in fold0["val_cases"] if fold0["case_to_patient"][c] == pid]
        row: Dict[str, Any] = {"patient_id": pid, "n_scans": len(p_cids)}
        for m in ALL_BENCHMARK_MODELS_V2:
            m_all = float(np.mean([case_by_model_and_id[m][c]["primary_macro_4"]["dice_all"] for c in p_cids]))
            m_pres = float(np.mean([case_by_model_and_id[m][c]["primary_macro_4"]["dice_present_ref"] for c in p_cids]))
            m_hd_pen = float(np.mean([case_by_model_and_id[m][c]["primary_macro_4"]["hd95_penalized_mm"] for c in p_cids]))
            row[m] = {
                "macro4_all": round(m_all, 6),
                "macro4_present_ref": round(m_pres, 6),
                "macro4_hd95_penalized_mm": round(m_hd_pen, 4),
            }
        patient_level_table.append(row)

        for ref_m in ENSEMBLE_MODEL_ORDER_V2:
            d_all = row["ensemble"]["macro4_all"] - row[ref_m]["macro4_all"]
            d_pres = row["ensemble"]["macro4_present_ref"] - row[ref_m]["macro4_present_ref"]
            d_hd = row["ensemble"]["macro4_hd95_penalized_mm"] - row[ref_m]["macro4_hd95_penalized_mm"]
            paired_vs_model[ref_m].append(
                {
                    "patient_id": pid,
                    "n_scans": len(p_cids),
                    f"{ref_m}_macro4_all": row[ref_m]["macro4_all"],
                    "ensemble_macro4_all": row["ensemble"]["macro4_all"],
                    "delta_macro4_all": round(d_all, 6),
                    f"{ref_m}_macro4_present_ref": row[ref_m]["macro4_present_ref"],
                    "ensemble_macro4_present_ref": row["ensemble"]["macro4_present_ref"],
                    "delta_macro4_present_ref": round(d_pres, 6),
                    f"{ref_m}_macro4_hd95_penalized_mm": row[ref_m]["macro4_hd95_penalized_mm"],
                    "ensemble_macro4_hd95_penalized_mm": row["ensemble"]["macro4_hd95_penalized_mm"],
                    "delta_macro4_hd95_penalized_mm": round(d_hd, 4),
                }
            )

    paired_group_win_loss: Dict[str, Any] = {}
    for ref_m in ENSEMBLE_MODEL_ORDER_V2:
        rows = paired_vs_model[ref_m]
        paired_group_win_loss[f"ensemble_vs_{ref_m}"] = {
            "macro4_all_improved": sum(1 for r in rows if r["delta_macro4_all"] > 0.0),
            "macro4_all_tied": sum(1 for r in rows if r["delta_macro4_all"] == 0.0),
            "macro4_all_worsened": sum(1 for r in rows if r["delta_macro4_all"] < 0.0),
            "macro4_present_ref_improved": sum(1 for r in rows if r["delta_macro4_present_ref"] > 0.0),
            "macro4_present_ref_tied": sum(1 for r in rows if r["delta_macro4_present_ref"] == 0.0),
            "macro4_present_ref_worsened": sum(1 for r in rows if r["delta_macro4_present_ref"] < 0.0),
            "macro4_hd95_penalized_improved": sum(1 for r in rows if r["delta_macro4_hd95_penalized_mm"] < 0.0),
            "macro4_hd95_penalized_worsened": sum(1 for r in rows if r["delta_macro4_hd95_penalized_mm"] > 0.0),
            "per_patient": rows,
        }

    # 7. Representative scan-level gains & regressions vs nnU-Net
    scan_deltas_vs_nnunet: List[Dict[str, Any]] = []
    for cid in fold0["val_cases"]:
        e_c = case_by_model_and_id["ensemble"][cid]
        n_c = case_by_model_and_id["nnunet"][cid]
        s_c = case_by_model_and_id["swin_unetr"][cid]
        a_c = case_by_model_and_id["attention_unet"][cid]
        scan_deltas_vs_nnunet.append(
            {
                "case_id": cid,
                "patient_id": fold0["case_to_patient"][cid],
                "ensemble_macro4_all": round(float(e_c["primary_macro_4"]["dice_all"]), 4),
                "nnunet_macro4_all": round(float(n_c["primary_macro_4"]["dice_all"]), 4),
                "swin_unetr_macro4_all": round(float(s_c["primary_macro_4"]["dice_all"]), 4),
                "attention_unet_macro4_all": round(float(a_c["primary_macro_4"]["dice_all"]), 4),
                "delta_all_vs_nnunet": round(
                    float(e_c["primary_macro_4"]["dice_all"]) - float(n_c["primary_macro_4"]["dice_all"]), 4
                ),
                "ensemble_macro4_pres": round(float(e_c["primary_macro_4"]["dice_present_ref"]), 4),
                "nnunet_macro4_pres": round(float(n_c["primary_macro_4"]["dice_present_ref"]), 4),
                "delta_pres_vs_nnunet": round(
                    float(e_c["primary_macro_4"]["dice_present_ref"]) - float(n_c["primary_macro_4"]["dice_present_ref"]), 4
                ),
                "et_state_nnunet": n_c["primary_regions"]["ET"]["state"],
                "et_state_ensemble": e_c["primary_regions"]["ET"]["state"],
                "et_dice_nnunet": round(float(n_c["primary_regions"]["ET"]["dice"]), 4),
                "et_dice_ensemble": round(float(e_c["primary_regions"]["ET"]["dice"]), 4),
                "et_fp_vox_ensemble": int(e_c["primary_regions"]["ET"]["fp_voxels"])
                if e_c["primary_regions"]["ET"]["state"] == CASE_STATE_FP_EMPTY_REF
                else 0,
                "netc_state_nnunet": n_c["auxiliary_regions"]["NETC"]["state"],
                "netc_state_ensemble": e_c["auxiliary_regions"]["NETC"]["state"],
                "netc_dice_nnunet": round(float(n_c["auxiliary_regions"]["NETC"]["dice"]), 4),
                "netc_dice_ensemble": round(float(e_c["auxiliary_regions"]["NETC"]["dice"]), 4),
                "rc_state_nnunet": n_c["primary_regions"]["RC"]["state"],
                "rc_state_ensemble": e_c["primary_regions"]["RC"]["state"],
                "rc_dice_nnunet": round(float(n_c["primary_regions"]["RC"]["dice"]), 4),
                "rc_dice_ensemble": round(float(e_c["primary_regions"]["RC"]["dice"]), 4),
            }
        )

    top_gains = sorted(scan_deltas_vs_nnunet, key=lambda r: (-r["delta_all_vs_nnunet"], r["case_id"]))[:5]
    top_regressions = sorted(scan_deltas_vs_nnunet, key=lambda r: (r["delta_all_vs_nnunet"], r["case_id"]))[:5]

    # 8. Aggregate 3-way tie-break stats
    tie_break_report = _aggregate_tie_break_stats_v2(per_case_voting_stats, alt_metric_sensitivity)

    # 9. Evaluate predeclared Ensemble UI Decision Rule
    n_total_errors = len(geometry_errors) + len(baseline_errors)
    ui_gate = evaluate_ensemble_ui_gate_v2(
        ensemble_summary=model_summaries["ensemble"],
        nnunet_summary=model_summaries["nnunet"],
        paired_patient_vs_nnunet=paired_vs_model["nnunet"],
        n_integrity_or_baseline_errors=n_total_errors,
    )

    # 10. Save JSON reports atomically under outputs/ensemble_fold0_benchmark/
    summary_payload: Dict[str, Any] = {
        "benchmark_version": ENSEMBLE_BENCHMARK_V2_VERSION,
        "ensemble_version": ENSEMBLE_V2_VERSION,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "fusion_method": "hard_mask_majority_vote_v2",
        "tie_breaker": DEFAULT_TIE_BREAKER_MODEL_V2,
        "partition": {
            "manifest_id": fold0["manifest_id"],
            "manifest_structure_sha256": fold0["manifest_structure_sha256"],
            "fold": 0,
            "split": "inner_val_only",
            "n_patients": len(fold0["val_patients"]),
            "n_scans": len(fold0["val_cases"]),
            "outer_test_locked": True,
            "outer_test_scans_touched": 0,
        },
        "hd95_penalty_policy": {
            "unified_penalty_hd95_mm": float(penalty_hd95_mm),
            "source_constant": "metrics_v2.DEFAULT_HD95_PENALTY_MM",
            "reconciliation_note": (
                "All four models are scored together with ONE unified HD95 penalty of 337.0 mm "
                "(BraTS-GLI 2024 182x218x182 diagonal cap in metrics_v2.DEFAULT_HD95_PENALTY_MM). "
                "An earlier standalone nnU-Net markdown review prose cited 373.13 mm, whereas the "
                "underlying metrics_v2 evaluation used 337.0 mm."
            ),
        },
        "bootstrap_config": {
            "method": "patient_clustered_percentile",
            "n_bootstrap": int(n_bootstrap),
            "confidence_level": 0.95,
            "seed": int(bootstrap_seed),
        },
        "artifact_sha256_verification": hash_verification,
        "geometry_validation_summary": {
            "n_scans_validated": len(per_case_geometry_audit),
            "n_errors": len(geometry_errors),
            "affine_rtol": DEFAULT_AFFINE_RTOL_V2,
            "affine_atol": DEFAULT_AFFINE_ATOL_V2,
            "max_triplet_affine_abs_diff": max(float(g["max_triplet_affine_abs_diff"]) for g in per_case_geometry_audit),
            "max_reference_affine_abs_diff": max(float(g["max_reference_affine_abs_diff"]) for g in per_case_geometry_audit),
        },
        "baseline_consistency_check": {
            "all_within_tolerance": len(baseline_errors) == 0,
            "tolerance_dice": BASELINE_CONSISTENCY_TOLERANCE_DICE,
            "errors": baseline_errors,
            "models": baseline_consistency,
        },
        "model_summaries": model_summaries,
        "patient_level_macro4": patient_level_table,
        "paired_group_comparisons": paired_group_win_loss,
        "representative_cases_vs_nnunet": {
            "top_5_gains": top_gains,
            "top_5_regressions": top_regressions,
        },
        "tie_break_headline": {
            "n_scans_with_nonzero_3way_ties": tie_break_report["n_scans_with_nonzero_3way_ties"],
            "cohort_voxel_totals": tie_break_report["cohort_voxel_totals"],
            "per_scan_3way_tie_distribution": tie_break_report["per_scan_3way_tie_distribution"],
            "voxels_changed_vs_alternative_tie_breaker": tie_break_report["voxels_changed_vs_alternative_tie_breaker"],
            "per_label_tie_resolution_by_tie_breaker": tie_break_report["per_label_tie_resolution_by_tie_breaker"],
            "alternative_tie_breaker_cohort_metric_sensitivity": tie_break_report[
                "alternative_tie_breaker_cohort_metric_sensitivity"
            ],
        },
        "ui_gate_decision": ui_gate,
    }

    per_case_payload: Dict[str, Any] = {
        "benchmark_version": ENSEMBLE_BENCHMARK_V2_VERSION,
        "penalty_hd95_mm": float(penalty_hd95_mm),
        "n_scans": len(fold0["val_cases"]),
        "scan_deltas_vs_nnunet": scan_deltas_vs_nnunet,
        "per_model_case_results": per_model_case_results,
        "per_model_zero_mri_fg_voxels": per_model_zero_mri_fg,
        "geometry_audit": per_case_geometry_audit,
    }

    summary_path = _write_json_atomic(out_dir / "benchmark_summary.json", summary_payload)
    per_case_path = _write_json_atomic(out_dir / "per_case_metrics.json", per_case_payload)
    tie_break_path = _write_json_atomic(out_dir / "tie_break_analysis.json", tie_break_report)

    # Clean up temporary per-scan cache once final reports are atomically written
    if use_scan_cache and cache_dir.is_dir():
        for cf in cache_dir.glob("*.json"):
            cf.unlink(missing_ok=True)
        try:
            cache_dir.rmdir()
        except OSError:
            pass

    return {
        "summary": summary_payload,
        "paths": {
            "output_dir": str(out_dir),
            "fused_predictions_dir": str(fused_dir) if save_fused_niftis else None,
            "benchmark_summary_json": str(summary_path),
            "per_case_metrics_json": str(per_case_path),
            "tie_break_analysis_json": str(tie_break_path),
        },
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run CranioVision Fold 0 inner-validation 3-model hard-mask ensemble benchmark (v2)."
    )
    parser.add_argument("--repo-root", type=Path, default=None, help="Writable repository root.")
    parser.add_argument(
        "--readonly-artifact-root",
        type=Path,
        default=None,
        help="Optional read-only artifact root containing raw data, checkpoints, and saved predictions (defaults to CRANIOVISION_ARTIFACT_ROOT or repo root).",
    )
    parser.add_argument("--n-bootstrap", type=int, default=2000, help="Patient-clustered bootstrap replicates.")
    parser.add_argument("--bootstrap-seed", type=int, default=2024, help="Bootstrap RNG seed.")
    parser.add_argument("--no-save-niftis", action="store_true", help="Skip writing fused NIfTI masks.")
    parser.add_argument("--workers", type=int, default=1, help="Per-scan EDT worker threads (default: 1).")
    parser.add_argument("--no-cache", action="store_true", help="Disable per-scan resume cache.")
    args = parser.parse_args(argv)

    paths = default_ensemble_benchmark_paths_v2(
        repo_root=args.repo_root,
        readonly_artifact_root=args.readonly_artifact_root,
    )
    result = run_fold0_ensemble_benchmark_v2(
        paths=paths,
        n_bootstrap=args.n_bootstrap,
        bootstrap_seed=args.bootstrap_seed,
        penalty_hd95_mm=DEFAULT_HD95_PENALTY_MM,
        save_fused_niftis=not args.no_save_niftis,
        max_workers=args.workers,
        use_scan_cache=not args.no_cache,
    )
    summary = result["summary"]
    print(f"Benchmark complete. Output dir: {result['paths']['output_dir']}")
    for m in ALL_BENCHMARK_MODELS_V2:
        m4 = summary["model_summaries"][m]["primary_macro_4"]
        print(
            f"  {m:15s} | Macro4 All={m4['dice_all_patient_avg']['mean']:.4f} "
            f"| Pres={m4['dice_present_ref_patient_avg']['mean']:.4f} "
            f"| HD95_def={m4['hd95_defined_mm_patient_avg']['mean']:.2f} "
            f"| HD95_pen={m4['hd95_penalized_mm_patient_avg']['mean']:.2f}"
        )
    print(f"UI Gate Verdict: {summary['ui_gate_decision']['verdict']}")
    if summary["ui_gate_decision"]["failing_reasons"]:
        for r in summary["ui_gate_decision"]["failing_reasons"]:
            print(f"  - FAIL: {r}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
