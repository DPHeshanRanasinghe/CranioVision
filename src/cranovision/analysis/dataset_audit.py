"""
CranioVision — Reproducible, read-only BraTS-GLI 2024 dataset & artifact audit.

Audits the raw BraTS-GLI 2024 dataset, longitudinal patient structure, raw 5-label
distributions, official BraTS-GLI 2024 TC/WT volumes (excluding resection cavity
label 4), legacy ``LABEL_MAP`` raw-1 (NETC) collision and raw-4 (RC) mislabeling
behavior, file-byte/unexpected-file/unreadable-file integrity, within-case and
cross-case geometry/affine consistency, intensity distributions (including
``max/p99.5`` tail ratios), crop loss through the actual production spatial
transform sequence (preserving raw labels for per-class counting), exact duplicate
hashes, historical split patient-leakage across simulated/committed/legacy/research
artifacts, atlas cache hygiene, and checkpoint SHA-256 provenance.

Historical reproduction is explicitly decoupled from mutable production settings
(``LEGACY_LABEL_MAP``, ``LEGACY_VAL_SPATIAL_SIZE``, ``LEGACY_SPLIT_SEED``, and
``legacy_random_split``) so Milestone 2+ changes to ``config.py`` or ``dataset.py``
cannot alter historical audit outputs.

Strictly read-only on all input data, splits, models, and legacy outputs.
Writes three output files into ``--out-dir``:
  - ``case_inventory.csv``
  - ``patient_summary.csv``
  - ``dataset_audit_summary.json``

Explicit failure semantics:
  All unreadable/corrupt/empty/missing/unexpected files and transform failures are
  recorded in ``dataset_audit_summary.json`` (``audit_status``) before exiting.
  When ``audit_status["ok"]`` is ``False``, the CLI returns exit code ``1``.

Usage
-----
    python -m src.cranovision.analysis.dataset_audit
    python -m src.cranovision.analysis.dataset_audit --out-dir outputs/audit
    python -m src.cranovision.analysis.dataset_audit --skip-hashes --no-monai-check
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import re
import sys
import time
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import nibabel as nib
import numpy as np

# Path defaults only — historical reproduction settings are explicitly frozen below
# so future Milestone 2+ changes to config.py or dataset.py cannot drift audit output.
from ..config import (
    MODELS_DIR,
    OUTPUTS_DIR,
    PROJECT_ROOT,
    RAW_DATA_DIR,
    SPLITS_DIR,
)

SCHEMA_VERSION = "1.1.0"
CASE_ID_REGEX = re.compile(r"^BraTS-GLI-(\d{5})-(\d{3})$")
EXPECTED_RAW_LABELS: Tuple[int, ...] = (0, 1, 2, 3, 4)

# ══════════════════════════════════════════════════════════════════════════════
# EXPLICIT FROZEN LEGACY SETTINGS (DECOUPLED FROM PRODUCTION CONFIG / DATASET)
# ══════════════════════════════════════════════════════════════════════════════

LEGACY_MODALITIES: Tuple[str, ...] = ("t1n", "t1c", "t2w", "t2f")
LEGACY_LABEL_MAP: Dict[int, int] = {0: 0, 2: 1, 3: 2, 4: 3}
LEGACY_CLASS_NAMES: Tuple[str, ...] = (
    "Background",
    "Edema",
    "Enhancing tumor",
    "Necrotic core",
)
LEGACY_VAL_SPATIAL_SIZE: Tuple[int, int, int] = (160, 192, 160)
LEGACY_ORIENTATION_AXCODES: str = "RAS"
LEGACY_SPLIT_SEED: int = 42
LEGACY_TRAIN_RATIO: float = 0.70
LEGACY_VAL_RATIO: float = 0.15

CASE_INVENTORY_COLUMNS: List[str] = [
    "case_id",
    "patient_id",
    "timepoint",
    "shape",
    "spacing_mm",
    "axcodes",
    "voxels_bg",
    "voxels_netc",
    "voxels_snfh",
    "voxels_et",
    "voxels_rc",
    "vol_netc_cm3",
    "vol_snfh_cm3",
    "vol_et_cm3",
    "vol_rc_cm3",
    "vol_tc_cm3",
    "vol_wt_cm3",
    "has_netc",
    "has_snfh",
    "has_et",
    "has_rc",
    "netc_collision_pct_of_mapped_class1",
    "fg_bbox_x",
    "fg_bbox_y",
    "fg_bbox_z",
    "clipped_tumor_voxels",
    "sim_split",
    "committed_split",
    "in_legacy_test_json",
    "t1c_sha256",
    "seg_sha256",
    "clipped_netc_voxels",
    "clipped_snfh_voxels",
    "clipped_et_voxels",
    "clipped_rc_voxels",
]

PATIENT_SUMMARY_COLUMNS: List[str] = [
    "patient_id",
    "n_timepoints",
    "timepoints",
    "n_has_netc",
    "n_has_snfh",
    "n_has_et",
    "n_has_rc",
    "n_sim_train",
    "n_sim_val",
    "n_sim_test",
    "n_committed_train",
    "n_committed_val",
    "n_committed_test",
    "leaks_train_val",
    "leaks_train_test",
    "leaks_any",
]


# ══════════════════════════════════════════════════════════════════════════════
# CORE MODULAR HELPERS
# ══════════════════════════════════════════════════════════════════════════════

def parse_case_id(case_id: str) -> Tuple[str, Optional[int], bool]:
    """
    Parse a BraTS-GLI case ID into ``(patient_id, timepoint, matched)``.

    Uses regex ``^BraTS-GLI-(\\d{5})-(\\d{3})$``. If ``case_id`` does not match,
    falls back to ``(case_id, None, False)``.
    """
    match = CASE_ID_REGEX.match(case_id)
    if match:
        patient_id = f"BraTS-GLI-{match.group(1)}"
        timepoint = int(match.group(2))
        return patient_id, timepoint, True
    return case_id, None, False


def legacy_random_split(
    case_ids: Sequence[str],
    train_ratio: float = LEGACY_TRAIN_RATIO,
    val_ratio: float = LEGACY_VAL_RATIO,
    seed: int = LEGACY_SPLIT_SEED,
) -> Tuple[List[str], List[str], List[str]]:
    """
    Reproduce the historical flat-shuffle ``split_dataset`` algorithm using
    explicit legacy parameters, completely decoupled from production
    ``src.cranovision.data.dataset.split_dataset``.
    """
    if not (0.0 < train_ratio < 1.0 and 0.0 < val_ratio < 1.0 and train_ratio + val_ratio < 1.0):
        raise ValueError(
            f"Invalid split ratios: train_ratio={train_ratio}, val_ratio={val_ratio}"
        )
    rng = random.Random(seed)
    shuffled = list(case_ids)
    rng.shuffle(shuffled)
    n = len(shuffled)
    n_train = int(n * train_ratio)
    n_val = int(n * val_ratio)
    return (
        shuffled[:n_train],
        shuffled[n_train : n_train + n_val],
        shuffled[n_train + n_val :],
    )


def compute_file_sha256(path: Path, chunk_size: int = 1024 * 1024) -> str:
    """Compute the SHA-256 hex digest of a file using streaming reads."""
    file_path = Path(path)
    hasher = hashlib.sha256()
    with file_path.open("rb") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            hasher.update(chunk)
    return hasher.hexdigest()


def resolve_nifti_file(case_dir: Path, case_id: str, suffix: str) -> Optional[Path]:
    """Resolve ``<case_id>-<suffix>.nii`` or ``<case_id>-<suffix>.nii.gz``."""
    base = Path(case_dir) / f"{case_id}-{suffix}.nii"
    if base.exists():
        return base
    gz = Path(case_dir) / f"{case_id}-{suffix}.nii.gz"
    if gz.exists():
        return gz
    return None


def analyze_split_leakage(
    case_to_patient: Dict[str, str],
    train_ids: List[str],
    val_ids: List[str],
    test_ids: List[str],
) -> Dict[str, Any]:
    """
    Measure patient-level and case-level leakage across train / val / test splits.
    """
    def _patient_of(cid: str) -> str:
        if cid in case_to_patient:
            return case_to_patient[cid]
        return parse_case_id(cid)[0]

    train_set = set(train_ids)
    val_set = set(val_ids)
    test_set = set(test_ids)

    train_patients = {_patient_of(c) for c in train_ids}
    val_patients = {_patient_of(c) for c in val_ids}
    test_patients = {_patient_of(c) for c in test_ids}
    all_patients = train_patients | val_patients | test_patients

    tv_patients = sorted(train_patients & val_patients)
    tt_patients = sorted(train_patients & test_patients)
    vt_patients = sorted(val_patients & test_patients)
    all_three_patients = sorted(train_patients & val_patients & test_patients)
    any_leak_patients = sorted(
        (train_patients & val_patients)
        | (train_patients & test_patients)
        | (val_patients & test_patients)
    )

    val_cases_leaked_from_train = [c for c in val_ids if _patient_of(c) in train_patients]
    test_cases_leaked_from_train = [c for c in test_ids if _patient_of(c) in train_patients]
    test_cases_leaked_from_val = [c for c in test_ids if _patient_of(c) in val_patients]
    test_cases_leaked_from_train_or_val = [
        c for c in test_ids if _patient_of(c) in (train_patients | val_patients)
    ]

    case_overlap_tv = sorted(train_set & val_set)
    case_overlap_tt = sorted(train_set & test_set)
    case_overlap_vt = sorted(val_set & test_set)

    n_val = len(val_ids)
    n_test = len(test_ids)

    return {
        "n_train_cases": len(train_ids),
        "n_val_cases": n_val,
        "n_test_cases": n_test,
        "n_train_patients": len(train_patients),
        "n_val_patients": len(val_patients),
        "n_test_patients": len(test_patients),
        "n_unique_patients_total": len(all_patients),
        "n_patients_train_val_overlap": len(tv_patients),
        "n_patients_train_test_overlap": len(tt_patients),
        "n_patients_val_test_overlap": len(vt_patients),
        "n_patients_all_three_overlap": len(all_three_patients),
        "n_patients_any_leakage": len(any_leak_patients),
        "train_val_overlap_patients": tv_patients,
        "train_test_overlap_patients": tt_patients,
        "val_test_overlap_patients": vt_patients,
        "all_three_overlap_patients": all_three_patients,
        "any_leakage_patients": any_leak_patients,
        "n_val_cases_leaked_from_train": len(val_cases_leaked_from_train),
        "val_cases_leaked_from_train_pct": (
            round(100.0 * len(val_cases_leaked_from_train) / n_val, 4) if n_val > 0 else 0.0
        ),
        "n_test_cases_leaked_from_train": len(test_cases_leaked_from_train),
        "test_cases_leaked_from_train_pct": (
            round(100.0 * len(test_cases_leaked_from_train) / n_test, 4) if n_test > 0 else 0.0
        ),
        "n_test_cases_leaked_from_val": len(test_cases_leaked_from_val),
        "n_test_cases_leaked_from_train_or_val": len(test_cases_leaked_from_train_or_val),
        "test_cases_leaked_from_train_or_val_pct": (
            round(100.0 * len(test_cases_leaked_from_train_or_val) / n_test, 4)
            if n_test > 0
            else 0.0
        ),
        "case_overlap_train_val": case_overlap_tv,
        "case_overlap_train_test": case_overlap_tt,
        "case_overlap_val_test": case_overlap_vt,
        "has_leakage": bool(
            len(any_leak_patients) > 0
            or len(case_overlap_tv) > 0
            or len(case_overlap_tt) > 0
            or len(case_overlap_vt) > 0
        ),
    }


def verify_monai_label_mapping(
    label_map: Optional[Dict[int, int]] = None,
    use_monai: bool = True,
    class_names: Sequence[str] = LEGACY_CLASS_NAMES,
) -> Dict[str, Any]:
    """
    Verify how the explicit legacy ``LABEL_MAP`` maps BraTS-GLI 2024 raw labels
    ``[0, 1, 2, 3, 4]`` using MONAI's ``MapLabelValued`` (matching the historical
    ``src/cranovision/data/transforms.py`` behavior).
    """
    effective_map = dict(LEGACY_LABEL_MAP if label_map is None else label_map)
    raw_labels = list(EXPECTED_RAW_LABELS)
    if use_monai:
        from monai.transforms import MapLabelValued

        mapper = MapLabelValued(
            keys=["label"],
            orig_labels=list(effective_map.keys()),
            target_labels=list(effective_map.values()),
        )
        mapped_arr = mapper({"label": np.array(raw_labels, dtype=np.int32)})["label"]
        mapped_output = [int(round(float(x))) for x in np.asarray(mapped_arr).tolist()]
    else:
        mapped_output = [int(effective_map.get(v, v)) for v in raw_labels]

    return {
        "checked_with_monai": bool(use_monai),
        "decoupled_from_production_config": True,
        "label_map": {str(k): int(v) for k, v in effective_map.items()},
        "legacy_class_names": list(class_names),
        "input_raw_labels": raw_labels,
        "mapped_output": mapped_output,
        "raw_0_bg_mapped_to": mapped_output[0],
        "raw_1_netc_mapped_to": mapped_output[1],
        "raw_2_snfh_mapped_to": mapped_output[2],
        "raw_3_et_mapped_to": mapped_output[3],
        "raw_4_rc_mapped_to": mapped_output[4],
        "raw_1_netc_collides_with_raw_2_snfh": bool(mapped_output[1] == mapped_output[2]),
        "raw_4_rc_mapped_to_necrotic_index_3": bool(mapped_output[4] == 3),
    }


def _load_nifti_array(img: nib.Nifti1Image) -> np.ndarray:
    """
    Load NIfTI voxel data without unnecessary float64 copies when scaling is identity.
    Applies ``scl_slope`` / ``scl_inter`` if non-trivial.
    """
    dataobj = img.dataobj
    slope = getattr(dataobj, "slope", 1.0)
    inter = getattr(dataobj, "inter", 0.0)
    slope_is_identity = slope is None or np.isnan(slope) or float(slope) == 1.0
    inter_is_identity = inter is None or np.isnan(inter) or float(inter) == 0.0
    if slope_is_identity and inter_is_identity:
        return np.asanyarray(dataobj)
    return img.get_fdata(dtype=np.float32)


def _count_raw_labels_from_tensor_or_array(arr: Any) -> Dict[str, int]:
    """
    Count exact raw foreground voxels for labels ``1, 2, 3, 4`` and total tumor
    (any label ``> 0``) from a numpy array or torch/MONAI MetaTensor.
    """
    if hasattr(arr, "detach"):
        np_arr = arr.detach().cpu().numpy()
    else:
        np_arr = np.asarray(arr)
    if np.issubdtype(np_arr.dtype, np.floating):
        finite = np_arr[np.isfinite(np_arr)]
        ints = np.rint(finite).astype(np.int64)
    else:
        ints = np_arr.astype(np.int64, copy=False)
    vals, cnts = np.unique(ints, return_counts=True)
    by_val = {int(v): int(c) for v, c in zip(vals.tolist(), cnts.tolist())}
    total_tumor = sum(c for v, c in by_val.items() if v > 0)
    return {
        "netc": by_val.get(1, 0),
        "snfh": by_val.get(2, 0),
        "et": by_val.get(3, 0),
        "rc": by_val.get(4, 0),
        "total_tumor": int(total_tumor),
    }


def build_production_spatial_audit_transforms(
    spatial_size: Tuple[int, int, int] = LEGACY_VAL_SPATIAL_SIZE,
) -> List[Any]:
    """
    Obtain the actual production validation spatial transform sequence from
    ``src.cranovision.data.transforms.get_val_transforms(spatial_size=...)``
    with ONLY ``MapLabelValued`` omitted so raw BraTS-GLI 2024 labels
    ``[0, 1, 2, 3, 4]`` are preserved for exact per-class crop-loss counting.
    """
    from monai.transforms import MapLabelValued
    from ..data.transforms import get_val_transforms

    prod_compose = get_val_transforms(spatial_size=tuple(int(v) for v in spatial_size))
    return [t for t in prod_compose.transforms if not isinstance(t, MapLabelValued)]


def verify_production_crop_loss(
    case_paths: Dict[str, Path],
    modalities: Sequence[str] = LEGACY_MODALITIES,
    spatial_size: Tuple[int, int, int] = LEGACY_VAL_SPATIAL_SIZE,
    transforms: Optional[Sequence[Any]] = None,
) -> Dict[str, Any]:
    """
    Run the actual production validation spatial transform sequence on a single
    case (omitting ``MapLabelValued`` to preserve raw labels ``0..4``), and measure:
      - post-``CropForegroundd`` spatial shape (``fg_bbox``),
      - per-class raw voxel loss from ``CropForegroundd`` (after ``NormalizeIntensityd``),
      - per-class raw voxel loss from ``CenterSpatialCropd`` (if present),
      - total per-class raw voxel loss across the full spatial sequence.
    """
    from monai.transforms import CenterSpatialCropd, CropForegroundd

    seq = (
        list(transforms)
        if transforms is not None
        else build_production_spatial_audit_transforms(spatial_size=spatial_size)
    )
    transform_names = [type(t).__name__ for t in seq]

    data: Dict[str, Any] = {
        "image": [str(case_paths[m]) for m in modalities],
        "label": str(case_paths["seg"]),
    }

    counts_initial: Optional[Dict[str, int]] = None
    counts_after_fg: Optional[Dict[str, int]] = None
    counts_after_final: Optional[Dict[str, int]] = None
    fg_bbox = (0, 0, 0)
    final_shape = (0, 0, 0)
    has_crop_foreground = False
    has_center_crop = False

    for tx in seq:
        data = tx(data)
        lbl = data["label"]
        if counts_initial is None and isinstance(lbl, (np.ndarray,)) or (
            counts_initial is None and hasattr(lbl, "shape")
        ):
            counts_initial = _count_raw_labels_from_tensor_or_array(lbl)

        if isinstance(tx, CropForegroundd):
            has_crop_foreground = True
            lbl_shape = tuple(int(s) for s in lbl.shape[-3:])
            fg_bbox = (lbl_shape[0], lbl_shape[1], lbl_shape[2])
            counts_after_fg = _count_raw_labels_from_tensor_or_array(lbl)

        if isinstance(tx, CenterSpatialCropd):
            has_center_crop = True

    final_lbl = data["label"]
    final_lbl_shape = tuple(int(s) for s in final_lbl.shape[-3:])
    final_shape = (final_lbl_shape[0], final_lbl_shape[1], final_lbl_shape[2])
    counts_after_final = _count_raw_labels_from_tensor_or_array(final_lbl)

    if counts_initial is None:
        counts_initial = {"netc": 0, "snfh": 0, "et": 0, "rc": 0, "total_tumor": 0}
    if counts_after_fg is None:
        counts_after_fg = dict(counts_initial)
        fg_bbox = final_shape

    keys = ("netc", "snfh", "et", "rc", "total_tumor")
    clipped_by_fg = {k: int(counts_initial[k] - counts_after_fg[k]) for k in keys}
    clipped_by_center = {k: int(counts_after_fg[k] - counts_after_final[k]) for k in keys}
    clipped_total = {k: int(counts_initial[k] - counts_after_final[k]) for k in keys}

    return {
        "transform_sequence": transform_names,
        "has_crop_foreground": has_crop_foreground,
        "has_center_spatial_crop": has_center_crop,
        "spatial_size": [int(v) for v in spatial_size],
        "fg_bbox": list(fg_bbox),
        "final_shape": list(final_shape),
        "initial_counts": counts_initial,
        "after_fg_counts": counts_after_fg,
        "final_counts": counts_after_final,
        "clipped_by_fg_crop": clipped_by_fg,
        "clipped_by_center_crop": clipped_by_center,
        "clipped_total": clipped_total,
    }


def _format_shape(shape: Tuple[int, ...]) -> str:
    return "x".join(str(int(s)) for s in shape)


def _format_spacing(spacing: Tuple[float, ...]) -> str:
    parts: List[str] = []
    for val in spacing:
        rounded = round(float(val), 4)
        parts.append(str(rounded))
    return "x".join(parts)


def audit_case_niftis(
    case_dir: Path,
    modalities: Sequence[str] = LEGACY_MODALITIES,
    compute_hashes: bool = True,
    val_spatial_size: Tuple[int, int, int] = LEGACY_VAL_SPATIAL_SIZE,
    production_spatial_transforms: Optional[Sequence[Any]] = None,
    run_production_crop_check: bool = True,
) -> Dict[str, Any]:
    """
    Strictly read-only audit of a single BraTS case directory.

    Reads all modalities (``t1n, t1c, t2w, t2f``) and ``seg`` (supporting ``.nii``
    and ``.nii.gz``), records file sizes, 0-byte empty files, unexpected files
    inside the case folder, and unreadable/corrupt NIfTI load/read errors without
    crashing; validates geometry/affine consistency and intensity integrity;
    computes exact 5-label voxel counts and official BraTS-GLI 2024 volumes
    (TC = NETC + ET; WT = NETC + SNFH + ET; RC excluded from TC/WT); computes the
    NETC-into-class-1 collision percentage; and verifies crop loss through the
    actual production spatial transform sequence with raw labels preserved.
    """
    case_dir = Path(case_dir)
    case_id = case_dir.name
    patient_id, timepoint, regex_matched = parse_case_id(case_id)

    expected_keys = list(modalities) + ["seg"]
    resolved_paths: Dict[str, Optional[Path]] = {
        key: resolve_nifti_file(case_dir, case_id, key) for key in expected_keys
    }
    missing_files = [key for key, p in resolved_paths.items() if p is None]

    # Unexpected / extra files or subdirectories inside the case directory
    resolved_names = {p.name for p in resolved_paths.values() if p is not None}
    unexpected_files: List[str] = []
    try:
        for entry in sorted(case_dir.iterdir(), key=lambda p: p.name):
            if entry.name not in resolved_names:
                unexpected_files.append(entry.name)
    except OSError as exc:
        unexpected_files.append(f"<dir_read_error: {type(exc).__name__}: {exc}>")

    file_extensions: Dict[str, Optional[str]] = {}
    file_sizes_bytes: Dict[str, Optional[int]] = {}
    empty_files: List[Dict[str, str]] = []
    unreadable_files: List[Dict[str, str]] = []

    for key, p in resolved_paths.items():
        if p is None:
            file_extensions[key] = None
            file_sizes_bytes[key] = None
            continue
        if p.name.endswith(".nii.gz"):
            file_extensions[key] = ".nii.gz"
        else:
            file_extensions[key] = p.suffix
        try:
            sz = int(p.stat().st_size)
            file_sizes_bytes[key] = sz
            if sz == 0:
                empty_files.append({"case_id": case_id, "key": key, "path": str(p)})
        except OSError as exc:
            file_sizes_bytes[key] = None
            unreadable_files.append(
                {
                    "case_id": case_id,
                    "key": key,
                    "path": str(p),
                    "stage": "stat",
                    "error_type": type(exc).__name__,
                    "error": str(exc),
                }
            )

    shapes: Dict[str, Tuple[int, ...]] = {}
    spacings: Dict[str, Tuple[float, float, float]] = {}
    affines: Dict[str, np.ndarray] = {}
    axcodes_map: Dict[str, str] = {}
    dtypes: Dict[str, str] = {}
    intensity_stats: Dict[str, Dict[str, Any]] = {}
    hashes: Dict[str, str] = {}

    seg_arr: Optional[np.ndarray] = None
    seg_stats: Dict[str, Any] = {
        "n_nan": 0,
        "n_inf": 0,
        "has_non_integer": False,
        "is_all_zero": True,
        "unexpected_labels": {},
    }

    hash_targets = {"t1c", "seg"}
    if modalities and "t1c" not in modalities:
        hash_targets.add(modalities[0])

    empty_keys = {e["key"] for e in empty_files}

    # Load and inspect every present, non-empty file with explicit error capture
    for key in expected_keys:
        path = resolved_paths[key]
        if path is None or key in empty_keys:
            continue

        try:
            img = nib.load(str(path))
            shape = tuple(int(x) for x in img.shape)
            zooms = tuple(float(x) for x in img.header.get_zooms()[:3])
            affine = np.asarray(img.affine, dtype=np.float64)
            axcodes = "".join(nib.aff2axcodes(affine))
            dtype_str = str(img.get_data_dtype())
        except Exception as exc:
            unreadable_files.append(
                {
                    "case_id": case_id,
                    "key": key,
                    "path": str(path),
                    "stage": "nib_load",
                    "error_type": type(exc).__name__,
                    "error": str(exc),
                }
            )
            continue

        try:
            arr = _load_nifti_array(img)
        except Exception as exc:
            unreadable_files.append(
                {
                    "case_id": case_id,
                    "key": key,
                    "path": str(path),
                    "stage": "read_data",
                    "error_type": type(exc).__name__,
                    "error": str(exc),
                }
            )
            continue

        shapes[key] = shape
        spacings[key] = zooms
        affines[key] = affine
        axcodes_map[key] = axcodes
        dtypes[key] = dtype_str

        if key == "seg":
            seg_arr = arr
            if np.issubdtype(arr.dtype, np.floating):
                nan_mask = np.isnan(arr)
                inf_mask = np.isinf(arr)
                n_nan = int(nan_mask.sum())
                n_inf = int(inf_mask.sum())
                finite_mask = ~(nan_mask | inf_mask)
                finite_vals = arr[finite_mask] if (n_nan > 0 or n_inf > 0) else arr
                has_non_int = bool(np.any(finite_vals != np.rint(finite_vals)))
            else:
                n_nan = 0
                n_inf = 0
                finite_vals = arr
                has_non_int = False

            seg_stats["n_nan"] = n_nan
            seg_stats["n_inf"] = n_inf
            seg_stats["has_non_integer"] = has_non_int
            seg_stats["is_all_zero"] = bool(not np.any(finite_vals != 0))
        else:
            if np.issubdtype(arr.dtype, np.floating):
                nan_mask = np.isnan(arr)
                inf_mask = np.isinf(arr)
                n_nan = int(nan_mask.sum())
                n_inf = int(inf_mask.sum())
                has_nonfinite = (n_nan > 0) or (n_inf > 0)
                if has_nonfinite:
                    finite_mask = ~(nan_mask | inf_mask)
                    finite_vals = arr[finite_mask]
                    nonzero_mask = finite_mask & (arr != 0)
                else:
                    finite_vals = arr
                    nonzero_mask = arr != 0
            else:
                n_nan = 0
                n_inf = 0
                finite_vals = arr
                nonzero_mask = arr != 0

            n_negative = int((finite_vals < 0).sum()) if finite_vals.size > 0 else 0
            n_nonzero = int(nonzero_mask.sum())
            is_all_zero = n_nonzero == 0

            if finite_vals.size > 0:
                min_val = float(finite_vals.min())
                max_val = float(finite_vals.max())
            else:
                min_val = 0.0
                max_val = 0.0

            if n_nonzero > 0:
                nz_vals = arr[nonzero_mask]
                p99_5 = float(np.percentile(nz_vals, 99.5))
                mean_nz = float(nz_vals.mean())
                std_nz = float(nz_vals.std())
            else:
                p99_5 = 0.0
                mean_nz = 0.0
                std_nz = 0.0

            max_to_p99_5 = float(max_val / p99_5) if p99_5 > 0.0 else 0.0

            intensity_stats[key] = {
                "n_nan": n_nan,
                "n_inf": n_inf,
                "n_negative": n_negative,
                "n_nonzero": n_nonzero,
                "is_all_zero": is_all_zero,
                "min": min_val,
                "max": max_val,
                "p99_5": p99_5,
                "max_to_p99_5_ratio": round(max_to_p99_5, 6),
                "mean_nonzero": mean_nz,
                "std_nonzero": std_nz,
            }

        if compute_hashes and key in hash_targets:
            try:
                hashes[key] = compute_file_sha256(path)
            except OSError as exc:
                unreadable_files.append(
                    {
                        "case_id": case_id,
                        "key": key,
                        "path": str(path),
                        "stage": "sha256",
                        "error_type": type(exc).__name__,
                        "error": str(exc),
                    }
                )

    # Geometry consistency across loaded files
    ref_key = "t1c" if "t1c" in shapes else (next(iter(shapes.keys()), None))
    if ref_key is not None:
        ref_shape = shapes[ref_key]
        ref_spacing = spacings[ref_key]
        ref_affine = affines[ref_key]
        ref_axcodes = axcodes_map[ref_key]

        shapes_consistent = all(s == ref_shape for s in shapes.values())
        spacings_consistent = all(
            bool(np.allclose(sp, ref_spacing, atol=1e-4)) for sp in spacings.values()
        )
        max_affine_diff = max(
            float(np.max(np.abs(aff - ref_affine))) for aff in affines.values()
        )
        affines_consistent = all(
            bool(np.allclose(aff, ref_affine, atol=1e-4)) for aff in affines.values()
        )
        axcodes_consistent = all(ax == ref_axcodes for ax in axcodes_map.values())
    else:
        ref_shape = (0, 0, 0)
        ref_spacing = (0.0, 0.0, 0.0)
        ref_affine = np.eye(4, dtype=np.float64)
        ref_axcodes = ""
        shapes_consistent = False
        spacings_consistent = False
        max_affine_diff = 0.0
        affines_consistent = False
        axcodes_consistent = False

    # Label counts & BraTS-GLI 2024 volumes
    voxels_by_label = {0: 0, 1: 0, 2: 0, 3: 0, 4: 0}
    unexpected_labels: Dict[int, int] = {}
    if seg_arr is not None:
        if np.issubdtype(seg_arr.dtype, np.floating):
            finite_seg = seg_arr[np.isfinite(seg_arr)]
            seg_ints = np.rint(finite_seg).astype(np.int64)
        else:
            seg_ints = seg_arr.astype(np.int64, copy=False)

        unique_vals, unique_counts = np.unique(seg_ints, return_counts=True)
        for val, cnt in zip(unique_vals.tolist(), unique_counts.tolist()):
            val_int = int(val)
            cnt_int = int(cnt)
            if val_int in voxels_by_label:
                voxels_by_label[val_int] = cnt_int
            else:
                unexpected_labels[val_int] = cnt_int

    seg_stats["unexpected_labels"] = unexpected_labels

    voxels_bg = voxels_by_label[0]
    voxels_netc = voxels_by_label[1]
    voxels_snfh = voxels_by_label[2]
    voxels_et = voxels_by_label[3]
    voxels_rc = voxels_by_label[4]

    seg_affine = affines.get("seg", ref_affine)
    voxel_vol_mm3 = float(abs(np.linalg.det(seg_affine[:3, :3])))
    voxel_vol_cm3 = voxel_vol_mm3 / 1000.0

    vol_netc_cm3 = voxels_netc * voxel_vol_cm3
    vol_snfh_cm3 = voxels_snfh * voxel_vol_cm3
    vol_et_cm3 = voxels_et * voxel_vol_cm3
    vol_rc_cm3 = voxels_rc * voxel_vol_cm3
    # Official BraTS-GLI 2024 definitions: RC (raw label 4) is EXCLUDED from TC and WT
    vol_tc_cm3 = vol_netc_cm3 + vol_et_cm3
    vol_wt_cm3 = vol_netc_cm3 + vol_snfh_cm3 + vol_et_cm3

    has_netc = int(voxels_netc > 0)
    has_snfh = int(voxels_snfh > 0)
    has_et = int(voxels_et > 0)
    has_rc = int(voxels_rc > 0)

    class1_denom = voxels_netc + voxels_snfh
    netc_collision_pct = (
        100.0 * voxels_netc / class1_denom if class1_denom > 0 else 0.0
    )

    is_complete_and_readable = (
        len(missing_files) == 0
        and len(empty_files) == 0
        and len(unreadable_files) == 0
    )

    # Crop-loss verification through the actual production spatial transform sequence
    # (omitting MapLabelValued so raw labels 0..4 are preserved for per-class counting).
    fg_bbox = (0, 0, 0)
    total_tumor_voxels = int(
        voxels_netc + voxels_snfh + voxels_et + voxels_rc + sum(
            c for lbl, c in unexpected_labels.items() if lbl > 0
        )
    )
    zero_class_counts = {"netc": 0, "snfh": 0, "et": 0, "rc": 0, "total_tumor": 0}
    clipped_by_fg_by_class = dict(zero_class_counts)
    clipped_by_center_by_class = dict(zero_class_counts)
    clipped_total_by_class = dict(zero_class_counts)
    crop_transform_sequence: List[str] = []
    crop_transform_error: Optional[Dict[str, str]] = None

    if run_production_crop_check and is_complete_and_readable and shapes_consistent:
        try:
            case_paths_nonnull = {
                k: p for k, p in resolved_paths.items() if p is not None
            }
            crop_res = verify_production_crop_loss(
                case_paths=case_paths_nonnull,
                modalities=modalities,
                spatial_size=val_spatial_size,
                transforms=production_spatial_transforms,
            )
            crop_transform_sequence = crop_res["transform_sequence"]
            fg_bbox = tuple(int(v) for v in crop_res["fg_bbox"])  # type: ignore[assignment]
            total_tumor_voxels = int(crop_res["initial_counts"]["total_tumor"])
            clipped_by_fg_by_class = crop_res["clipped_by_fg_crop"]
            clipped_by_center_by_class = crop_res["clipped_by_center_crop"]
            clipped_total_by_class = crop_res["clipped_total"]
        except Exception as exc:
            crop_transform_error = {
                "case_id": case_id,
                "error_type": type(exc).__name__,
                "error": str(exc),
            }

    total_case_bytes = sum(sz for sz in file_sizes_bytes.values() if sz is not None)

    return {
        "case_id": case_id,
        "patient_id": patient_id,
        "timepoint": timepoint,
        "regex_matched": regex_matched,
        "complete": is_complete_and_readable,
        "missing_files": missing_files,
        "empty_files": empty_files,
        "unreadable_files": unreadable_files,
        "unexpected_files": unexpected_files,
        "file_extensions": file_extensions,
        "file_sizes_bytes": file_sizes_bytes,
        "total_bytes": int(total_case_bytes),
        "shape": _format_shape(ref_shape[:3]) if len(ref_shape) >= 3 else "",
        "shape_tuple": list(ref_shape),
        "spacing_mm": _format_spacing(ref_spacing) if ref_key is not None else "",
        "spacing_tuple": [round(float(x), 6) for x in ref_spacing],
        "axcodes": ref_axcodes,
        "ref_affine": ref_affine.tolist() if ref_key is not None else None,
        "voxel_vol_mm3": voxel_vol_mm3,
        "dtypes": dtypes,
        "shapes_consistent": shapes_consistent,
        "spacings_consistent": spacings_consistent,
        "affines_consistent": affines_consistent,
        "axcodes_consistent": axcodes_consistent,
        "max_affine_diff": max_affine_diff,
        "per_file_shapes": {k: _format_shape(v) for k, v in shapes.items()},
        "per_file_spacings": {k: _format_spacing(v) for k, v in spacings.items()},
        "per_file_axcodes": axcodes_map,
        "voxels_bg": voxels_bg,
        "voxels_netc": voxels_netc,
        "voxels_snfh": voxels_snfh,
        "voxels_et": voxels_et,
        "voxels_rc": voxels_rc,
        "vol_netc_cm3": round(vol_netc_cm3, 6),
        "vol_snfh_cm3": round(vol_snfh_cm3, 6),
        "vol_et_cm3": round(vol_et_cm3, 6),
        "vol_rc_cm3": round(vol_rc_cm3, 6),
        "vol_tc_cm3": round(vol_tc_cm3, 6),
        "vol_wt_cm3": round(vol_wt_cm3, 6),
        "has_netc": has_netc,
        "has_snfh": has_snfh,
        "has_et": has_et,
        "has_rc": has_rc,
        "netc_collision_pct_of_mapped_class1": round(netc_collision_pct, 6),
        "fg_bbox_x": int(fg_bbox[0]),
        "fg_bbox_y": int(fg_bbox[1]),
        "fg_bbox_z": int(fg_bbox[2]),
        "total_tumor_voxels": int(total_tumor_voxels),
        "clipped_tumor_voxels": int(clipped_total_by_class["total_tumor"]),
        "clipped_netc_voxels": int(clipped_total_by_class["netc"]),
        "clipped_snfh_voxels": int(clipped_total_by_class["snfh"]),
        "clipped_et_voxels": int(clipped_total_by_class["et"]),
        "clipped_rc_voxels": int(clipped_total_by_class["rc"]),
        "clipped_by_fg_crop": int(clipped_by_fg_by_class["total_tumor"]),
        "clipped_by_center_crop": int(clipped_by_center_by_class["total_tumor"]),
        "clipped_by_fg_crop_by_class": clipped_by_fg_by_class,
        "clipped_by_center_crop_by_class": clipped_by_center_by_class,
        "clipped_total_by_class": clipped_total_by_class,
        "crop_transform_sequence": crop_transform_sequence,
        "crop_transform_error": crop_transform_error,
        "intensities": intensity_stats,
        "seg_stats": seg_stats,
        "t1c_sha256": hashes.get("t1c", ""),
        "seg_sha256": hashes.get("seg", ""),
    }


# ══════════════════════════════════════════════════════════════════════════════
# AGGREGATION & ARTIFACT AUDIT HELPERS
# ══════════════════════════════════════════════════════════════════════════════

def _numeric_summary(values: Sequence[float]) -> Dict[str, Any]:
    if not values:
        return {
            "count": 0,
            "min": None,
            "p25": None,
            "median": None,
            "mean": None,
            "p75": None,
            "p95": None,
            "max": None,
            "std": None,
        }
    arr = np.asarray(values, dtype=np.float64)
    return {
        "count": int(arr.size),
        "min": round(float(np.min(arr)), 6),
        "p25": round(float(np.percentile(arr, 25)), 6),
        "median": round(float(np.median(arr)), 6),
        "mean": round(float(np.mean(arr)), 6),
        "p75": round(float(np.percentile(arr, 75)), 6),
        "p95": round(float(np.percentile(arr, 95)), 6),
        "max": round(float(np.max(arr)), 6),
        "std": round(float(np.std(arr)), 6),
    }


def _load_json_if_exists(
    path: Path,
    error_sink: Optional[List[Dict[str, str]]] = None,
) -> Optional[Any]:
    path = Path(path)
    if not path.exists():
        return None
    try:
        with path.open("r", encoding="utf-8") as f:
            return json.load(f)
    except Exception as exc:
        if error_sink is not None:
            error_sink.append(
                {
                    "path": str(path),
                    "stage": "json_load",
                    "error_type": type(exc).__name__,
                    "error": str(exc),
                }
            )
        return None


def audit_legacy_test_results(
    outputs_dir: Path,
    sim_test_ids: List[str],
    case_records_by_id: Dict[str, Dict[str, Any]],
    artifact_errors: Optional[List[Dict[str, str]]] = None,
) -> Dict[str, Any]:
    """
    Compare legacy test-set JSON artifacts against the reproduced ``seed=42``
    test split and tally empty-ET / empty-RC cases on the legacy test set.
    """
    outputs_dir = Path(outputs_dir)
    specs = [
        ("ensemble_test_results.json", "per_case_ids"),
        ("swin_unetr_test_results.json", "per_case"),
        ("nnunet_test_results.json", "per_case"),
    ]
    results: Dict[str, Any] = {}
    extracted_lists: Dict[str, List[str]] = {}

    for filename, key_mode in specs:
        fpath = outputs_dir / filename
        payload = _load_json_if_exists(fpath, error_sink=artifact_errors)
        if payload is None:
            results[filename] = {"exists": fpath.exists(), "readable": False, "path": str(fpath)}
            continue

        if key_mode == "per_case_ids":
            case_ids = list(payload.get("per_case_ids", []))
        else:
            case_ids = [
                entry["case_id"]
                for entry in payload.get("per_case", [])
                if isinstance(entry, dict) and "case_id" in entry
            ]

        extracted_lists[filename] = case_ids
        in_dataset = [cid for cid in case_ids if cid in case_records_by_id]
        missing_from_dataset = [cid for cid in case_ids if cid not in case_records_by_id]

        empty_netc = [cid for cid in in_dataset if case_records_by_id[cid]["has_netc"] == 0]
        empty_snfh = [cid for cid in in_dataset if case_records_by_id[cid]["has_snfh"] == 0]
        empty_et = [cid for cid in in_dataset if case_records_by_id[cid]["has_et"] == 0]
        empty_rc = [cid for cid in in_dataset if case_records_by_id[cid]["has_rc"] == 0]

        results[filename] = {
            "exists": True,
            "readable": True,
            "path": str(fpath),
            "n_cases": len(case_ids),
            "exact_order_match_with_sim_test": case_ids == sim_test_ids,
            "exact_set_match_with_sim_test": set(case_ids) == set(sim_test_ids),
            "n_missing_from_dataset": len(missing_from_dataset),
            "missing_from_dataset": missing_from_dataset,
            "n_empty_netc": len(empty_netc),
            "empty_netc_case_ids": empty_netc,
            "n_empty_snfh": len(empty_snfh),
            "empty_snfh_case_ids": empty_snfh,
            "n_empty_et": len(empty_et),
            "empty_et_case_ids": empty_et,
            "n_empty_rc": len(empty_rc),
            "empty_rc_case_ids": empty_rc,
        }

    present_lists = list(extracted_lists.values())
    all_legacy_identical = (
        len(present_lists) > 0 and all(lst == present_lists[0] for lst in present_lists)
    )
    return {
        "files": results,
        "all_present_legacy_test_lists_identical_order": all_legacy_identical,
        "ensemble_test_case_ids": extracted_lists.get("ensemble_test_results.json", []),
    }


def audit_research_results(
    research_results_dir: Path,
    sim_split_map: Dict[str, str],
    case_to_patient: Dict[str, str],
    artifact_errors: Optional[List[Dict[str, str]]] = None,
) -> Dict[str, Any]:
    """
    Audit ``research/results/per_case_raw.json`` and ``validation_summary.json``
    against the simulated 200-case split.
    """
    research_results_dir = Path(research_results_dir)

    def _summarize_ids(case_ids: List[str]) -> Dict[str, Any]:
        patients = sorted(
            {case_to_patient.get(c, parse_case_id(c)[0]) for c in case_ids}
        )
        breakdown = Counter(sim_split_map.get(c, "missing") for c in case_ids)
        return {
            "n_cases": len(case_ids),
            "case_ids": case_ids,
            "n_unique_patients": len(patients),
            "unique_patients": patients,
            "sim_split_breakdown": {
                "train": int(breakdown.get("train", 0)),
                "val": int(breakdown.get("val", 0)),
                "test": int(breakdown.get("test", 0)),
                "missing": int(breakdown.get("missing", 0)),
            },
            "overlap_with_sim_train": [c for c in case_ids if sim_split_map.get(c) == "train"],
            "overlap_with_sim_val": [c for c in case_ids if sim_split_map.get(c) == "val"],
            "overlap_with_sim_test": [c for c in case_ids if sim_split_map.get(c) == "test"],
        }

    out: Dict[str, Any] = {}

    per_case_path = research_results_dir / "per_case_raw.json"
    per_case_payload = _load_json_if_exists(per_case_path, error_sink=artifact_errors)
    if per_case_payload is None:
        out["per_case_raw.json"] = {
            "exists": per_case_path.exists(),
            "readable": False,
            "path": str(per_case_path),
        }
    else:
        ids = [
            row["case_id"]
            for row in per_case_payload
            if isinstance(row, dict) and "case_id" in row
        ]
        out["per_case_raw.json"] = {
            "exists": True,
            "readable": True,
            "path": str(per_case_path),
            **_summarize_ids(ids),
        }

    val_sum_path = research_results_dir / "validation_summary.json"
    val_sum_payload = _load_json_if_exists(val_sum_path, error_sink=artifact_errors)
    if val_sum_payload is None:
        out["validation_summary.json"] = {
            "exists": val_sum_path.exists(),
            "readable": False,
            "path": str(val_sum_path),
        }
    else:
        ids = list(val_sum_payload.get("cases", []))
        out["validation_summary.json"] = {
            "exists": True,
            "readable": True,
            "path": str(val_sum_path),
            "reported_n_cases": val_sum_payload.get("n_cases"),
            **_summarize_ids(ids),
        }

    return out


def audit_atlas_cache(
    atlas_cache_dir: Path,
    sim_split_map: Dict[str, str],
    committed_split_map: Dict[str, str],
    artifact_errors: Optional[List[Dict[str, str]]] = None,
) -> Dict[str, Any]:
    """
    Audit ``outputs/atlas_cache/`` for cached cases, split breakdown,
    ``registration_mask_used``, ``t1_hash`` presence, and all-zero ``warped_mask`` files.
    """
    atlas_cache_dir = Path(atlas_cache_dir)
    if not atlas_cache_dir.exists():
        return {
            "exists": False,
            "path": str(atlas_cache_dir),
            "n_dirs": 0,
            "case_ids": [],
            "sim_split_breakdown": {"train": 0, "val": 0, "test": 0, "unmatched": 0},
            "committed_split_breakdown": {"train": 0, "val": 0, "test": 0, "unassigned": 0},
            "n_with_metadata": 0,
            "n_registration_mask_used": 0,
            "n_with_t1_hash": 0,
            "n_with_warped_mask": 0,
            "n_zero_warped_mask": 0,
            "zero_warped_mask_cases": [],
            "n_unreadable_warped_mask": 0,
            "cases": [],
        }

    dirs = sorted([d for d in atlas_cache_dir.iterdir() if d.is_dir()], key=lambda p: p.name)
    sim_counts: Counter = Counter()
    comm_counts: Counter = Counter()
    cases_detail: List[Dict[str, Any]] = []
    zero_warped_mask_cases: List[str] = []
    n_with_metadata = 0
    n_reg_mask_used = 0
    n_with_t1_hash = 0
    n_with_warped_mask = 0
    n_unreadable_warped_mask = 0

    for case_dir in dirs:
        cid = case_dir.name
        sim_s = sim_split_map.get(cid, "unmatched")
        comm_s = committed_split_map.get(cid, "") or "unassigned"
        sim_counts[sim_s] += 1
        comm_counts[comm_s] += 1

        meta_path = case_dir / "metadata.json"
        meta = _load_json_if_exists(meta_path, error_sink=artifact_errors)
        has_meta = meta is not None
        if has_meta:
            n_with_metadata += 1

        reg_mask_used = bool(meta.get("registration_mask_used", False)) if has_meta else False
        if reg_mask_used:
            n_reg_mask_used += 1

        has_t1_hash = bool(has_meta and meta.get("t1_hash"))
        if has_t1_hash:
            n_with_t1_hash += 1

        warped_mask_path: Optional[Path] = None
        for cand in ("warped_mask.nii.gz", "warped_mask.nii"):
            p = case_dir / cand
            if p.exists():
                warped_mask_path = p
                break

        warped_mask_nonzero_voxels: Optional[int] = None
        warped_mask_is_zero: Optional[bool] = None
        warped_mask_error: Optional[str] = None
        if warped_mask_path is not None:
            n_with_warped_mask += 1
            try:
                wm_img = nib.load(str(warped_mask_path))
                wm_arr = _load_nifti_array(wm_img)
                nz = int(np.count_nonzero(wm_arr))
                warped_mask_nonzero_voxels = nz
                warped_mask_is_zero = nz == 0
                if warped_mask_is_zero:
                    zero_warped_mask_cases.append(cid)
            except Exception as exc:
                n_unreadable_warped_mask += 1
                warped_mask_error = f"{type(exc).__name__}: {exc}"
                if artifact_errors is not None:
                    artifact_errors.append(
                        {
                            "path": str(warped_mask_path),
                            "stage": "atlas_cache_warped_mask",
                            "error_type": type(exc).__name__,
                            "error": str(exc),
                        }
                    )

        cases_detail.append(
            {
                "case_id": cid,
                "sim_split": sim_s,
                "committed_split": comm_s if comm_s != "unassigned" else "",
                "has_metadata": has_meta,
                "registration_mask_used": reg_mask_used,
                "has_t1_hash": has_t1_hash,
                "t1_hash": meta.get("t1_hash") if has_meta else None,
                "has_warped_mask": warped_mask_path is not None,
                "warped_mask_nonzero_voxels": warped_mask_nonzero_voxels,
                "warped_mask_is_zero": warped_mask_is_zero,
                "warped_mask_error": warped_mask_error,
            }
        )

    return {
        "exists": True,
        "path": str(atlas_cache_dir),
        "n_dirs": len(dirs),
        "case_ids": [d.name for d in dirs],
        "sim_split_breakdown": {
            "train": int(sim_counts.get("train", 0)),
            "val": int(sim_counts.get("val", 0)),
            "test": int(sim_counts.get("test", 0)),
            "unmatched": int(sim_counts.get("unmatched", 0)),
        },
        "committed_split_breakdown": {
            "train": int(comm_counts.get("train", 0)),
            "val": int(comm_counts.get("val", 0)),
            "test": int(comm_counts.get("test", 0)),
            "unassigned": int(comm_counts.get("unassigned", 0)),
        },
        "n_with_metadata": n_with_metadata,
        "n_registration_mask_used": n_reg_mask_used,
        "n_with_t1_hash": n_with_t1_hash,
        "n_with_warped_mask": n_with_warped_mask,
        "n_zero_warped_mask": len(zero_warped_mask_cases),
        "zero_warped_mask_cases": zero_warped_mask_cases,
        "n_unreadable_warped_mask": n_unreadable_warped_mask,
        "cases": cases_detail,
    }


def audit_checkpoints(
    models_dir: Path,
    resources_dir: Path,
    compute_hashes: bool = True,
    artifact_errors: Optional[List[Dict[str, str]]] = None,
) -> Dict[str, Any]:
    """
    Audit model checkpoint files across ``models/``, ``Resources/Models/``,
    and ``Resources/Maths/`` via file sizes and SHA-256 digests.
    """
    models_dir = Path(models_dir)
    resources_dir = Path(resources_dir)
    locations = [
        ("models", models_dir),
        ("resources_models", resources_dir / "Models"),
        ("resources_maths", resources_dir / "Maths"),
    ]
    ckpt_suffixes = {".pth", ".pt", ".ckpt"}

    files_info: List[Dict[str, Any]] = []
    by_hash: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    by_name: Dict[str, List[Dict[str, Any]]] = defaultdict(list)

    for loc_label, directory in locations:
        if not directory.exists() or not directory.is_dir():
            continue
        for fpath in sorted(directory.iterdir(), key=lambda p: p.name):
            if not fpath.is_file() or fpath.suffix.lower() not in ckpt_suffixes:
                continue
            digest: Optional[str] = None
            size_bytes: Optional[int] = None
            try:
                size_bytes = int(fpath.stat().st_size)
                if compute_hashes:
                    digest = compute_file_sha256(fpath)
            except OSError as exc:
                if artifact_errors is not None:
                    artifact_errors.append(
                        {
                            "path": str(fpath),
                            "stage": "checkpoint_read",
                            "error_type": type(exc).__name__,
                            "error": str(exc),
                        }
                    )
            entry = {
                "location": loc_label,
                "filename": fpath.name,
                "path": str(fpath),
                "size_bytes": size_bytes,
                "sha256": digest,
            }
            files_info.append(entry)
            by_name[fpath.name].append(entry)
            if digest is not None:
                by_hash[digest].append(entry)

    duplicate_groups = [
        {
            "sha256": digest,
            "count": len(entries),
            "files": [f"{e['location']}/{e['filename']}" for e in entries],
        }
        for digest, entries in sorted(by_hash.items())
        if len(entries) > 1
    ]

    redundant_bytes = 0
    for digest, entries in by_hash.items():
        if len(entries) > 1:
            sz = entries[0]["size_bytes"] or 0
            redundant_bytes += sz * (len(entries) - 1)

    by_filename_consistency: Dict[str, Any] = {}
    for fname, entries in sorted(by_name.items()):
        hashes_set = {e["sha256"] for e in entries if e["sha256"] is not None}
        sizes_set = {e["size_bytes"] for e in entries}
        by_filename_consistency[fname] = {
            "n_copies": len(entries),
            "locations": [e["location"] for e in entries],
            "all_sizes_identical": len(sizes_set) <= 1,
            "all_sha256_identical": (len(hashes_set) <= 1) if compute_hashes else None,
            "sha256_values": sorted(hashes_set) if compute_hashes else [],
        }

    return {
        "hashes_computed": bool(compute_hashes),
        "searched_directories": {label: str(d) for label, d in locations},
        "n_checkpoint_files": len(files_info),
        "redundant_duplicate_bytes": int(redundant_bytes),
        "files": files_info,
        "duplicate_sha256_groups": duplicate_groups,
        "by_filename_consistency": by_filename_consistency,
    }


# ══════════════════════════════════════════════════════════════════════════════
# MAIN ORCHESTRATOR
# ══════════════════════════════════════════════════════════════════════════════

def run_dataset_audit(
    data_dir: Path = RAW_DATA_DIR,
    out_dir: Path = OUTPUTS_DIR / "audit",
    split_file: Path = SPLITS_DIR / "data_split.json",
    outputs_dir: Path = OUTPUTS_DIR,
    models_dir: Path = MODELS_DIR,
    resources_dir: Path = PROJECT_ROOT.parent / "Resources",
    research_results_dir: Path = PROJECT_ROOT / "research" / "results",
    skip_hashes: bool = False,
    check_monai_mapping: bool = True,
    val_spatial_size: Tuple[int, int, int] = LEGACY_VAL_SPATIAL_SIZE,
    seed: int = LEGACY_SPLIT_SEED,
    train_ratio: float = LEGACY_TRAIN_RATIO,
    val_ratio: float = LEGACY_VAL_RATIO,
    legacy_label_map: Optional[Dict[int, int]] = None,
    modalities: Sequence[str] = LEGACY_MODALITIES,
    run_production_crop_check: bool = True,
    verbose: bool = True,
) -> Dict[str, Any]:
    """
    Execute the complete, strictly read-only dataset & artifact audit and write:
      - ``<out_dir>/case_inventory.csv``
      - ``<out_dir>/patient_summary.csv``
      - ``<out_dir>/dataset_audit_summary.json``

    All historical reproduction settings default to frozen ``LEGACY_*`` constants
    rather than mutable production config values. Crop loss is verified through
    the actual production validation spatial transform sequence (with
    ``MapLabelValued`` omitted to preserve raw labels ``0..4``).
    """
    t0 = time.perf_counter()
    data_dir = Path(data_dir)
    out_dir = Path(out_dir)
    split_file = Path(split_file)
    outputs_dir = Path(outputs_dir)
    models_dir = Path(models_dir)
    resources_dir = Path(resources_dir)
    research_results_dir = Path(research_results_dir)
    effective_label_map = dict(
        LEGACY_LABEL_MAP if legacy_label_map is None else legacy_label_map
    )

    if not data_dir.exists():
        raise FileNotFoundError(f"Dataset directory not found: {data_dir}")

    entries = sorted(list(data_dir.iterdir()), key=lambda p: p.name)
    case_dirs = [p for p in entries if p.is_dir()]
    non_dir_entries = [p.name for p in entries if not p.is_dir()]

    # Build the actual production spatial transform sequence ONCE (minus MapLabelValued)
    production_spatial_transforms: Optional[List[Any]] = None
    production_transform_names: List[str] = []
    production_transform_init_error: Optional[Dict[str, str]] = None
    if run_production_crop_check:
        try:
            production_spatial_transforms = build_production_spatial_audit_transforms(
                spatial_size=val_spatial_size
            )
            production_transform_names = [
                type(t).__name__ for t in production_spatial_transforms
            ]
        except Exception as exc:
            production_transform_init_error = {
                "stage": "init_production_spatial_transforms",
                "error_type": type(exc).__name__,
                "error": str(exc),
            }

    if verbose:
        print(f"[dataset_audit] Auditing {len(case_dirs)} case directories in {data_dir} ...")

    case_records: List[Dict[str, Any]] = []
    for idx, cdir in enumerate(case_dirs, start=1):
        rec = audit_case_niftis(
            cdir,
            modalities=modalities,
            compute_hashes=not skip_hashes,
            val_spatial_size=val_spatial_size,
            production_spatial_transforms=production_spatial_transforms,
            run_production_crop_check=(
                run_production_crop_check and production_transform_init_error is None
            ),
        )
        case_records.append(rec)
        if verbose and (idx % 50 == 0 or idx == len(case_dirs)):
            print(f"  processed {idx}/{len(case_dirs)} cases ({time.perf_counter() - t0:.1f}s)")

    complete_records = [r for r in case_records if r["complete"]]
    incomplete_records = [r for r in case_records if not r["complete"]]
    case_records_by_id = {r["case_id"]: r for r in case_records}
    case_to_patient = {r["case_id"]: r["patient_id"] for r in case_records}

    # Reproduce historical flat random split using frozen legacy_random_split
    # (complete cases in sorted case_id order, matching historical scan_brats_dataset).
    if complete_records:
        sim_train_ids, sim_val_ids, sim_test_ids = legacy_random_split(
            [r["case_id"] for r in complete_records],
            train_ratio=train_ratio,
            val_ratio=val_ratio,
            seed=seed,
        )
    else:
        sim_train_ids, sim_val_ids, sim_test_ids = [], [], []

    sim_split_map: Dict[str, str] = {}
    for cid in sim_train_ids:
        sim_split_map[cid] = "train"
    for cid in sim_val_ids:
        sim_split_map[cid] = "val"
    for cid in sim_test_ids:
        sim_split_map[cid] = "test"

    artifact_errors: List[Dict[str, str]] = []

    # Load committed split_file (strictly read-only)
    committed_payload = _load_json_if_exists(split_file, error_sink=artifact_errors)
    committed_split_map: Dict[str, str] = {}
    committed_train_ids: List[str] = []
    committed_val_ids: List[str] = []
    committed_test_ids: List[str] = []
    committed_seed: Optional[int] = None
    if committed_payload is not None:
        committed_seed = committed_payload.get("seed")
        committed_train_ids = list(committed_payload.get("train", []))
        committed_val_ids = list(committed_payload.get("val", []))
        committed_test_ids = list(committed_payload.get("test", []))
        for cid in committed_train_ids:
            committed_split_map[cid] = "train"
        for cid in committed_val_ids:
            committed_split_map[cid] = "val"
        for cid in committed_test_ids:
            committed_split_map[cid] = "test"

    # Audit legacy test JSONs, research results, atlas cache, checkpoints
    legacy_test_audit = audit_legacy_test_results(
        outputs_dir=outputs_dir,
        sim_test_ids=sim_test_ids,
        case_records_by_id=case_records_by_id,
        artifact_errors=artifact_errors,
    )
    legacy_test_id_set = set(legacy_test_audit.get("ensemble_test_case_ids", []))

    research_audit = audit_research_results(
        research_results_dir=research_results_dir,
        sim_split_map=sim_split_map,
        case_to_patient=case_to_patient,
        artifact_errors=artifact_errors,
    )
    atlas_cache_audit = audit_atlas_cache(
        atlas_cache_dir=outputs_dir / "atlas_cache",
        sim_split_map=sim_split_map,
        committed_split_map=committed_split_map,
        artifact_errors=artifact_errors,
    )
    checkpoints_audit = audit_checkpoints(
        models_dir=models_dir,
        resources_dir=resources_dir,
        compute_hashes=not skip_hashes,
        artifact_errors=artifact_errors,
    )

    # Build patient-level summary rows
    patient_groups: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for rec in case_records:
        patient_groups[rec["patient_id"]].append(rec)

    patient_rows: List[Dict[str, Any]] = []
    for pid in sorted(patient_groups.keys()):
        recs = patient_groups[pid]
        tps = sorted(r["timepoint"] for r in recs if r["timepoint"] is not None)
        n_sim_train = sum(1 for r in recs if sim_split_map.get(r["case_id"]) == "train")
        n_sim_val = sum(1 for r in recs if sim_split_map.get(r["case_id"]) == "val")
        n_sim_test = sum(1 for r in recs if sim_split_map.get(r["case_id"]) == "test")
        n_comm_train = sum(1 for r in recs if committed_split_map.get(r["case_id"]) == "train")
        n_comm_val = sum(1 for r in recs if committed_split_map.get(r["case_id"]) == "val")
        n_comm_test = sum(1 for r in recs if committed_split_map.get(r["case_id"]) == "test")

        leaks_tv = int(n_sim_train > 0 and n_sim_val > 0)
        leaks_tt = int(n_sim_train > 0 and n_sim_test > 0)
        leaks_any = int(sum([n_sim_train > 0, n_sim_val > 0, n_sim_test > 0]) > 1)

        patient_rows.append(
            {
                "patient_id": pid,
                "n_timepoints": len(recs),
                "timepoints": ";".join(str(tp) for tp in tps),
                "n_has_netc": sum(r["has_netc"] for r in recs),
                "n_has_snfh": sum(r["has_snfh"] for r in recs),
                "n_has_et": sum(r["has_et"] for r in recs),
                "n_has_rc": sum(r["has_rc"] for r in recs),
                "n_sim_train": n_sim_train,
                "n_sim_val": n_sim_val,
                "n_sim_test": n_sim_test,
                "n_committed_train": n_comm_train,
                "n_committed_val": n_comm_val,
                "n_committed_test": n_comm_test,
                "leaks_train_val": leaks_tv,
                "leaks_train_test": leaks_tt,
                "leaks_any": leaks_any,
            }
        )

    # Build case inventory rows
    case_inventory_rows: List[Dict[str, Any]] = []
    for rec in case_records:
        cid = rec["case_id"]
        case_inventory_rows.append(
            {
                "case_id": cid,
                "patient_id": rec["patient_id"],
                "timepoint": "" if rec["timepoint"] is None else rec["timepoint"],
                "shape": rec["shape"],
                "spacing_mm": rec["spacing_mm"],
                "axcodes": rec["axcodes"],
                "voxels_bg": rec["voxels_bg"],
                "voxels_netc": rec["voxels_netc"],
                "voxels_snfh": rec["voxels_snfh"],
                "voxels_et": rec["voxels_et"],
                "voxels_rc": rec["voxels_rc"],
                "vol_netc_cm3": rec["vol_netc_cm3"],
                "vol_snfh_cm3": rec["vol_snfh_cm3"],
                "vol_et_cm3": rec["vol_et_cm3"],
                "vol_rc_cm3": rec["vol_rc_cm3"],
                "vol_tc_cm3": rec["vol_tc_cm3"],
                "vol_wt_cm3": rec["vol_wt_cm3"],
                "has_netc": rec["has_netc"],
                "has_snfh": rec["has_snfh"],
                "has_et": rec["has_et"],
                "has_rc": rec["has_rc"],
                "netc_collision_pct_of_mapped_class1": rec["netc_collision_pct_of_mapped_class1"],
                "fg_bbox_x": rec["fg_bbox_x"],
                "fg_bbox_y": rec["fg_bbox_y"],
                "fg_bbox_z": rec["fg_bbox_z"],
                "clipped_tumor_voxels": rec["clipped_tumor_voxels"],
                "sim_split": sim_split_map.get(cid, ""),
                "committed_split": committed_split_map.get(cid, ""),
                "in_legacy_test_json": int(cid in legacy_test_id_set),
                "t1c_sha256": rec["t1c_sha256"],
                "seg_sha256": rec["seg_sha256"],
                "clipped_netc_voxels": rec["clipped_netc_voxels"],
                "clipped_snfh_voxels": rec["clipped_snfh_voxels"],
                "clipped_et_voxels": rec["clipped_et_voxels"],
                "clipped_rc_voxels": rec["clipped_rc_voxels"],
            }
        )

    # ── Aggregate completeness, file bytes, unexpected files, & unreadable files ──
    n_cases = len(case_records)
    file_ext_counter: Counter = Counter()
    all_keys = list(modalities) + ["seg"]
    per_key_bytes: Dict[str, int] = {k: 0 for k in all_keys}
    per_key_size_hist: Dict[str, Counter] = {k: Counter() for k in all_keys}
    all_empty_files: List[Dict[str, str]] = []
    all_unreadable_files: List[Dict[str, str]] = []
    unexpected_case_files: List[Dict[str, Any]] = []
    n_expected_files_found = 0

    for r in case_records:
        for k, ext in r["file_extensions"].items():
            if ext is not None:
                file_ext_counter[ext] += 1
                n_expected_files_found += 1
        for k, sz in r["file_sizes_bytes"].items():
            if sz is not None:
                per_key_bytes[k] += int(sz)
                per_key_size_hist[k][str(sz)] += 1
        all_empty_files.extend(r["empty_files"])
        all_unreadable_files.extend(r["unreadable_files"])
        if r["unexpected_files"]:
            unexpected_case_files.append(
                {"case_id": r["case_id"], "unexpected_files": r["unexpected_files"]}
            )

    total_bytes = int(sum(per_key_bytes.values()))
    n_unexpected_files_total = int(
        sum(len(item["unexpected_files"]) for item in unexpected_case_files)
    )

    completeness_section = {
        "n_case_dirs_found": n_cases,
        "n_complete_cases": len(complete_records),
        "n_incomplete_cases": len(incomplete_records),
        "incomplete_cases": [
            {
                "case_id": r["case_id"],
                "missing_files": r["missing_files"],
                "empty_files": r["empty_files"],
                "unreadable_files": r["unreadable_files"],
            }
            for r in incomplete_records
        ],
        "non_dir_entries": non_dir_entries,
        "n_non_dir_entries": len(non_dir_entries),
        "expected_files_per_case": len(all_keys),
        "n_expected_files_found": n_expected_files_found,
        "file_extension_counts": dict(sorted(file_ext_counter.items())),
        "total_bytes": total_bytes,
        "total_gib": round(total_bytes / (1024 ** 3), 4),
        "per_key_bytes": per_key_bytes,
        "per_key_file_size_counts": {
            k: dict(sorted(cnt.items(), key=lambda kv: -int(kv[0])))
            for k, cnt in per_key_size_hist.items()
        },
        "n_empty_files": len(all_empty_files),
        "empty_files": all_empty_files,
        "n_unreadable_files": len(all_unreadable_files),
        "unreadable_files": all_unreadable_files,
        "n_cases_with_unexpected_files": len(unexpected_case_files),
        "n_unexpected_files_total": n_unexpected_files_total,
        "unexpected_case_files": unexpected_case_files,
    }

    # Patients section
    tp_hist = Counter(row["n_timepoints"] for row in patient_rows)
    n_patients = len(patient_rows)
    n_multi_tp = sum(1 for row in patient_rows if row["n_timepoints"] > 1)
    n_single_tp = n_patients - n_multi_tp
    non_matching_ids = [r["case_id"] for r in case_records if not r["regex_matched"]]

    patients_section = {
        "n_unique_patients": n_patients,
        "n_cases_matching_brats_regex": n_cases - len(non_matching_ids),
        "n_cases_non_matching_regex": len(non_matching_ids),
        "non_matching_case_ids": non_matching_ids,
        "n_single_timepoint_patients": n_single_tp,
        "n_multi_timepoint_patients": n_multi_tp,
        "multi_timepoint_patient_pct": (
            round(100.0 * n_multi_tp / n_patients, 4) if n_patients > 0 else 0.0
        ),
        "min_timepoints_per_patient": min((row["n_timepoints"] for row in patient_rows), default=0),
        "median_timepoints_per_patient": (
            round(float(np.median([row["n_timepoints"] for row in patient_rows])), 4)
            if patient_rows
            else 0.0
        ),
        "max_timepoints_per_patient": max((row["n_timepoints"] for row in patient_rows), default=0),
        "mean_timepoints_per_patient": (
            round(n_cases / n_patients, 4) if n_patients > 0 else 0.0
        ),
        "timepoints_per_patient_histogram": {
            str(k): int(v) for k, v in sorted(tp_hist.items())
        },
    }

    # Labels section
    tot_bg = sum(r["voxels_bg"] for r in case_records)
    tot_netc = sum(r["voxels_netc"] for r in case_records)
    tot_snfh = sum(r["voxels_snfh"] for r in case_records)
    tot_et = sum(r["voxels_et"] for r in case_records)
    tot_rc = sum(r["voxels_rc"] for r in case_records)

    n_has_netc = sum(r["has_netc"] for r in case_records)
    n_has_snfh = sum(r["has_snfh"] for r in case_records)
    n_has_et = sum(r["has_et"] for r in case_records)
    n_has_rc = sum(r["has_rc"] for r in case_records)

    unexpected_cases = [
        {"case_id": r["case_id"], "unexpected_labels": r["seg_stats"]["unexpected_labels"]}
        for r in case_records
        if r["seg_stats"]["unexpected_labels"]
    ]

    def _vol_stats(field: str) -> Dict[str, Any]:
        vals = [r[field] for r in case_records]
        nz = [v for v in vals if v > 0]
        summary = _numeric_summary(vals)
        summary["nonzero_count"] = len(nz)
        summary["nonzero_median"] = round(float(np.median(nz)), 6) if nz else None
        summary["nonzero_mean"] = round(float(np.mean(nz)), 6) if nz else None
        return summary

    labels_section = {
        "raw_label_definitions": {
            "0": "BG (Background)",
            "1": "NETC (Non-Enhancing Tumor Core)",
            "2": "SNFH (Surrounding Non-enhancing FLAIR Hyperintensity)",
            "3": "ET (Enhancing Tumor)",
            "4": "RC (Resection Cavity)",
        },
        "brats_gli_2024_composite_definitions": {
            "TC": "NETC (raw 1) + ET (raw 3); excludes RC (raw 4)",
            "WT": "NETC (raw 1) + SNFH (raw 2) + ET (raw 3); excludes RC (raw 4)",
        },
        "total_voxels_by_raw_label": {
            "0": int(tot_bg),
            "1": int(tot_netc),
            "2": int(tot_snfh),
            "3": int(tot_et),
            "4": int(tot_rc),
        },
        "presence_counts": {
            "has_netc": int(n_has_netc),
            "has_snfh": int(n_has_snfh),
            "has_et": int(n_has_et),
            "has_rc": int(n_has_rc),
        },
        "absence_counts": {
            "empty_netc": int(n_cases - n_has_netc),
            "empty_snfh": int(n_cases - n_has_snfh),
            "empty_et": int(n_cases - n_has_et),
            "empty_rc": int(n_cases - n_has_rc),
        },
        "presence_pct": {
            "has_netc": round(100.0 * n_has_netc / n_cases, 4) if n_cases > 0 else 0.0,
            "has_snfh": round(100.0 * n_has_snfh / n_cases, 4) if n_cases > 0 else 0.0,
            "has_et": round(100.0 * n_has_et / n_cases, 4) if n_cases > 0 else 0.0,
            "has_rc": round(100.0 * n_has_rc / n_cases, 4) if n_cases > 0 else 0.0,
        },
        "volume_cm3_summary": {
            "netc": _vol_stats("vol_netc_cm3"),
            "snfh": _vol_stats("vol_snfh_cm3"),
            "et": _vol_stats("vol_et_cm3"),
            "rc": _vol_stats("vol_rc_cm3"),
            "tc": _vol_stats("vol_tc_cm3"),
            "wt": _vol_stats("vol_wt_cm3"),
        },
        "n_cases_with_unexpected_labels": len(unexpected_cases),
        "unexpected_label_cases": unexpected_cases,
        "n_cases_with_non_integer_seg": sum(
            1 for r in case_records if r["seg_stats"]["has_non_integer"]
        ),
        "n_cases_with_all_zero_seg": sum(
            1 for r in case_records if r["seg_stats"]["is_all_zero"]
        ),
    }

    # Label map audit section (uses explicit LEGACY_LABEL_MAP)
    monai_check = verify_monai_label_mapping(
        effective_label_map,
        use_monai=check_monai_mapping,
        class_names=LEGACY_CLASS_NAMES,
    )
    collision_pcts = [r["netc_collision_pct_of_mapped_class1"] for r in case_records]
    collision_pcts_affected = [
        r["netc_collision_pct_of_mapped_class1"] for r in case_records if r["has_netc"] == 1
    ]
    global_class1_denom = tot_netc + tot_snfh
    n_any_label_map_affected = sum(
        1 for r in case_records if (r["has_netc"] == 1 or r["has_rc"] == 1)
    )
    label_map_audit_section = {
        "monai_verification": monai_check,
        "n_cases_affected_any_error": int(n_any_label_map_affected),
        "cases_affected_any_error_pct": (
            round(100.0 * n_any_label_map_affected / n_cases, 4) if n_cases > 0 else 0.0
        ),
        "netc_collision_stats": {
            "n_cases_affected": int(n_has_netc),
            "cases_affected_pct": round(100.0 * n_has_netc / n_cases, 4) if n_cases > 0 else 0.0,
            "total_netc_voxels_merged_into_class1": int(tot_netc),
            "total_snfh_voxels_in_class1": int(tot_snfh),
            "global_netc_pct_of_mapped_class1": (
                round(100.0 * tot_netc / global_class1_denom, 4)
                if global_class1_denom > 0
                else 0.0
            ),
            "per_case_collision_pct_all_cases": _numeric_summary(collision_pcts),
            "per_case_collision_pct_affected_cases": _numeric_summary(collision_pcts_affected),
        },
        "rc_mislabeling_stats": {
            "n_cases_with_rc_mapped_to_necrotic_class3": int(n_has_rc),
            "cases_affected_pct": round(100.0 * n_has_rc / n_cases, 4) if n_cases > 0 else 0.0,
            "total_rc_voxels_mapped_to_class3": int(tot_rc),
        },
    }

    # Geometry section (within-case AND cross-case affine consistency)
    shape_counts = Counter(r["shape"] for r in case_records if r["shape"])
    spacing_counts = Counter(r["spacing_mm"] for r in case_records if r["spacing_mm"])
    axcodes_counts = Counter(r["axcodes"] for r in case_records if r["axcodes"])
    dtype_counts: Counter = Counter()
    for r in case_records:
        for dt in r["dtypes"].values():
            dtype_counts[dt] += 1

    shape_mismatch_cases = [r["case_id"] for r in case_records if not r["shapes_consistent"]]
    spacing_mismatch_cases = [r["case_id"] for r in case_records if not r["spacings_consistent"]]
    affine_mismatch_cases = [r["case_id"] for r in case_records if not r["affines_consistent"]]
    axcodes_mismatch_cases = [r["case_id"] for r in case_records if not r["axcodes_consistent"]]

    # Cross-case affine comparison
    readable_affine_cases = [
        (r["case_id"], np.asarray(r["ref_affine"], dtype=np.float64))
        for r in case_records
        if r["ref_affine"] is not None
    ]
    canonical_affine: Optional[List[List[float]]] = None
    cross_case_affine_mismatch_cases: List[Dict[str, Any]] = []
    max_cross_case_affine_diff = 0.0
    unique_affine_keys: set = set()

    if readable_affine_cases:
        canonical_case_id, canonical_aff_np = readable_affine_cases[0]
        canonical_affine = canonical_aff_np.tolist()
        for cid, aff_np in readable_affine_cases:
            rounded_key = tuple(round(float(x), 4) for x in aff_np.ravel())
            unique_affine_keys.add(rounded_key)
            diff = float(np.max(np.abs(aff_np - canonical_aff_np)))
            if diff > max_cross_case_affine_diff:
                max_cross_case_affine_diff = diff
            if not np.allclose(aff_np, canonical_aff_np, atol=1e-4):
                cross_case_affine_mismatch_cases.append(
                    {"case_id": cid, "max_abs_diff": round(diff, 6)}
                )
    else:
        canonical_case_id = None

    geometry_section = {
        "shape_counts": dict(sorted(shape_counts.items())),
        "spacing_mm_counts": dict(sorted(spacing_counts.items())),
        "axcodes_counts": dict(sorted(axcodes_counts.items())),
        "file_dtype_counts": dict(sorted(dtype_counts.items())),
        "n_cases_shape_mismatch": len(shape_mismatch_cases),
        "shape_mismatch_cases": shape_mismatch_cases,
        "n_cases_spacing_mismatch": len(spacing_mismatch_cases),
        "spacing_mismatch_cases": spacing_mismatch_cases,
        "n_cases_affine_mismatch": len(affine_mismatch_cases),
        "affine_mismatch_cases": affine_mismatch_cases,
        "n_cases_axcodes_mismatch": len(axcodes_mismatch_cases),
        "axcodes_mismatch_cases": axcodes_mismatch_cases,
        "canonical_affine_reference_case": canonical_case_id,
        "canonical_affine": canonical_affine,
        "n_unique_cross_case_affines": len(unique_affine_keys),
        "n_cases_cross_case_affine_mismatch": len(cross_case_affine_mismatch_cases),
        "cross_case_affine_mismatch_cases": cross_case_affine_mismatch_cases,
        "max_cross_case_affine_diff": round(max_cross_case_affine_diff, 6),
        "all_geometries_uniform": bool(
            len(shape_counts) <= 1
            and len(spacing_counts) <= 1
            and len(axcodes_counts) <= 1
            and len(unique_affine_keys) <= 1
            and not shape_mismatch_cases
            and not spacing_mismatch_cases
            and not affine_mismatch_cases
            and not axcodes_mismatch_cases
            and not cross_case_affine_mismatch_cases
        ),
    }

    # Intensities section (including max/p99.5 tail ratio summary)
    intensities_section: Dict[str, Any] = {}
    for mod in modalities:
        mod_recs = [
            (r["case_id"], r["intensities"][mod]) for r in case_records if mod in r["intensities"]
        ]
        nan_cases = [cid for cid, st in mod_recs if st["n_nan"] > 0]
        inf_cases = [cid for cid, st in mod_recs if st["n_inf"] > 0]
        neg_cases = [cid for cid, st in mod_recs if st["n_negative"] > 0]
        zero_cases = [cid for cid, st in mod_recs if st["is_all_zero"]]
        ratios = [(cid, st["max_to_p99_5_ratio"]) for cid, st in mod_recs if st["p99_5"] > 0]
        peak_ratio_case = max(ratios, key=lambda item: item[1])[0] if ratios else None
        intensities_section[mod] = {
            "n_cases_audited": len(mod_recs),
            "n_cases_with_nan": len(nan_cases),
            "nan_cases": nan_cases,
            "n_cases_with_inf": len(inf_cases),
            "inf_cases": inf_cases,
            "n_cases_with_negative": len(neg_cases),
            "negative_cases": neg_cases,
            "n_cases_all_zero": len(zero_cases),
            "all_zero_cases": zero_cases,
            "max_summary": _numeric_summary([st["max"] for _, st in mod_recs]),
            "p99_5_summary": _numeric_summary([st["p99_5"] for _, st in mod_recs]),
            "max_to_p99_5_ratio_summary": _numeric_summary([v for _, v in ratios]),
            "peak_max_to_p99_5_ratio_case_id": peak_ratio_case,
        }
    intensities_section["seg"] = {
        "n_cases_with_nan": sum(1 for r in case_records if r["seg_stats"]["n_nan"] > 0),
        "n_cases_with_inf": sum(1 for r in case_records if r["seg_stats"]["n_inf"] > 0),
        "n_cases_all_zero": sum(1 for r in case_records if r["seg_stats"]["is_all_zero"]),
    }

    # Crop audit section (verified via actual production spatial transform sequence)
    rx, ry, rz = (int(v) for v in val_spatial_size)
    exceeding_cases = [
        {
            "case_id": r["case_id"],
            "fg_bbox": [r["fg_bbox_x"], r["fg_bbox_y"], r["fg_bbox_z"]],
        }
        for r in case_records
        if r["fg_bbox_x"] > rx or r["fg_bbox_y"] > ry or r["fg_bbox_z"] > rz
    ]
    clipped_cases = [
        {
            "case_id": r["case_id"],
            "fg_bbox": [r["fg_bbox_x"], r["fg_bbox_y"], r["fg_bbox_z"]],
            "clipped_tumor_voxels": r["clipped_tumor_voxels"],
            "clipped_by_fg_crop": r["clipped_by_fg_crop"],
            "clipped_by_center_crop": r["clipped_by_center_crop"],
            "clipped_total_by_class": r["clipped_total_by_class"],
            "clipped_by_fg_crop_by_class": r["clipped_by_fg_crop_by_class"],
            "clipped_by_center_crop_by_class": r["clipped_by_center_crop_by_class"],
            "total_tumor_voxels": r["total_tumor_voxels"],
            "clipped_pct": (
                round(100.0 * r["clipped_tumor_voxels"] / r["total_tumor_voxels"], 4)
                if r["total_tumor_voxels"] > 0
                else 0.0
            ),
        }
        for r in case_records
        if r["clipped_tumor_voxels"] > 0
    ]
    crop_transform_errors: List[Dict[str, str]] = []
    if production_transform_init_error is not None:
        crop_transform_errors.append(production_transform_init_error)
    for r in case_records:
        if r["crop_transform_error"] is not None:
            crop_transform_errors.append(r["crop_transform_error"])

    class_keys = ("netc", "snfh", "et", "rc", "total_tumor")
    per_class_clipped_total = {
        k: int(sum(r["clipped_total_by_class"][k] for r in case_records)) for k in class_keys
    }
    per_class_clipped_fg = {
        k: int(sum(r["clipped_by_fg_crop_by_class"][k] for r in case_records)) for k in class_keys
    }
    per_class_clipped_center = {
        k: int(sum(r["clipped_by_center_crop_by_class"][k] for r in case_records))
        for k in class_keys
    }
    n_cases_clipped_by_class = {
        k: int(sum(1 for r in case_records if r["clipped_total_by_class"][k] > 0))
        for k in class_keys
    }

    crop_audit_section = {
        "verified_via_production_spatial_transforms": bool(run_production_crop_check),
        "raw_labels_preserved": True,
        "transform_sequence": production_transform_names,
        "val_spatial_size": [rx, ry, rz],
        "orientation_axcodes": LEGACY_ORIENTATION_AXCODES,
        "n_crop_transform_errors": len(crop_transform_errors),
        "crop_transform_errors": crop_transform_errors,
        "fg_bbox_summary": {
            "x": {
                **_numeric_summary([r["fg_bbox_x"] for r in case_records if r["complete"]]),
                "n_exceeding_val_spatial_size": sum(1 for r in case_records if r["fg_bbox_x"] > rx),
            },
            "y": {
                **_numeric_summary([r["fg_bbox_y"] for r in case_records if r["complete"]]),
                "n_exceeding_val_spatial_size": sum(1 for r in case_records if r["fg_bbox_y"] > ry),
            },
            "z": {
                **_numeric_summary([r["fg_bbox_z"] for r in case_records if r["complete"]]),
                "n_exceeding_val_spatial_size": sum(1 for r in case_records if r["fg_bbox_z"] > rz),
            },
        },
        "n_cases_exceeding_val_spatial_size_any_axis": len(exceeding_cases),
        "cases_exceeding_val_spatial_size": exceeding_cases,
        "n_cases_with_clipped_tumor": len(clipped_cases),
        "clipped_tumor_cases": clipped_cases,
        "total_clipped_tumor_voxels": per_class_clipped_total["total_tumor"],
        "per_class_clipped_voxels_total": per_class_clipped_total,
        "per_class_clipped_voxels_by_fg_crop": per_class_clipped_fg,
        "per_class_clipped_voxels_by_center_crop": per_class_clipped_center,
        "n_cases_with_clipped_by_class": n_cases_clipped_by_class,
    }

    # Duplicates section
    t1c_by_hash: Dict[str, List[str]] = defaultdict(list)
    seg_by_hash: Dict[str, List[str]] = defaultdict(list)
    if not skip_hashes:
        for r in case_records:
            if r["t1c_sha256"]:
                t1c_by_hash[r["t1c_sha256"]].append(r["case_id"])
            if r["seg_sha256"]:
                seg_by_hash[r["seg_sha256"]].append(r["case_id"])

    dup_t1c = [
        {"sha256": h, "case_ids": sorted(cids)}
        for h, cids in sorted(t1c_by_hash.items())
        if len(cids) > 1
    ]
    dup_seg = [
        {"sha256": h, "case_ids": sorted(cids)}
        for h, cids in sorted(seg_by_hash.items())
        if len(cids) > 1
    ]
    duplicates_section = {
        "hashes_computed": not skip_hashes,
        "n_unique_t1c_sha256": len(t1c_by_hash),
        "n_duplicate_t1c_groups": len(dup_t1c),
        "duplicate_t1c_groups": dup_t1c,
        "n_unique_seg_sha256": len(seg_by_hash),
        "n_duplicate_seg_groups": len(dup_seg),
        "duplicate_seg_groups": dup_seg,
    }

    # Splits section
    sim_leakage = analyze_split_leakage(
        case_to_patient, sim_train_ids, sim_val_ids, sim_test_ids
    )
    committed_leakage = analyze_split_leakage(
        case_to_patient, committed_train_ids, committed_val_ids, committed_test_ids
    )
    committed_all_ids = committed_train_ids + committed_val_ids + committed_test_ids
    committed_missing = [c for c in committed_all_ids if c not in case_records_by_id]
    committed_unassigned = [
        r["case_id"] for r in case_records if r["case_id"] not in committed_split_map
    ]

    splits_section = {
        "seed": int(seed),
        "train_ratio": float(train_ratio),
        "val_ratio": float(val_ratio),
        "decoupled_legacy_random_split": True,
        "simulated_split": {
            "n_train": len(sim_train_ids),
            "n_val": len(sim_val_ids),
            "n_test": len(sim_test_ids),
            "train_ids": sim_train_ids,
            "val_ids": sim_val_ids,
            "test_ids": sim_test_ids,
            "leakage": sim_leakage,
        },
        "committed_split": {
            "split_file": str(split_file),
            "exists": committed_payload is not None,
            "seed": committed_seed,
            "n_train": len(committed_train_ids),
            "n_val": len(committed_val_ids),
            "n_test": len(committed_test_ids),
            "n_total": len(committed_all_ids),
            "n_missing_from_dataset": len(committed_missing),
            "missing_from_dataset": committed_missing,
            "n_unassigned_in_dataset": len(committed_unassigned),
            "train_ids": committed_train_ids,
            "val_ids": committed_val_ids,
            "test_ids": committed_test_ids,
            "leakage": committed_leakage,
        },
        "legacy_test_results": legacy_test_audit,
        "research_results": research_audit,
    }

    # Explicit audit failure status
    failure_reasons: List[str] = []
    if all_unreadable_files:
        failure_reasons.append(
            f"{len(all_unreadable_files)} unreadable/corrupt dataset file(s)"
        )
    if all_empty_files:
        failure_reasons.append(f"{len(all_empty_files)} empty (0-byte) dataset file(s)")
    if incomplete_records:
        failure_reasons.append(f"{len(incomplete_records)} incomplete case(s)")
    if n_unexpected_files_total > 0:
        failure_reasons.append(
            f"{n_unexpected_files_total} unexpected file(s) inside {len(unexpected_case_files)} case folder(s)"
        )
    if non_dir_entries:
        failure_reasons.append(
            f"{len(non_dir_entries)} unexpected non-directory entry/entries in dataset root"
        )
    if crop_transform_errors:
        failure_reasons.append(
            f"{len(crop_transform_errors)} production spatial transform error(s)"
        )
    if artifact_errors:
        failure_reasons.append(
            f"{len(artifact_errors)} unreadable auxiliary artifact file(s)"
        )

    audit_ok = len(failure_reasons) == 0
    audit_status_section = {
        "ok": audit_ok,
        "exit_code": 0 if audit_ok else 1,
        "failure_reasons": failure_reasons,
        "n_unreadable_files": len(all_unreadable_files),
        "n_empty_files": len(all_empty_files),
        "n_incomplete_cases": len(incomplete_records),
        "n_unexpected_case_files": n_unexpected_files_total,
        "n_non_dir_entries": len(non_dir_entries),
        "n_crop_transform_errors": len(crop_transform_errors),
        "n_artifact_read_errors": len(artifact_errors),
        "artifact_read_errors": artifact_errors,
    }

    legacy_settings_section = {
        "modalities": list(modalities),
        "label_map": {str(k): int(v) for k, v in effective_label_map.items()},
        "class_names": list(LEGACY_CLASS_NAMES),
        "val_spatial_size": [rx, ry, rz],
        "orientation_axcodes": LEGACY_ORIENTATION_AXCODES,
        "split_seed": int(seed),
        "train_ratio": float(train_ratio),
        "val_ratio": float(val_ratio),
    }

    summary: Dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "data_dir": str(data_dir.resolve()),
        "legacy_settings": legacy_settings_section,
        "audit_status": audit_status_section,
        "completeness": completeness_section,
        "patients": patients_section,
        "labels": labels_section,
        "label_map_audit": label_map_audit_section,
        "geometry": geometry_section,
        "intensities": intensities_section,
        "crop_audit": crop_audit_section,
        "duplicates": duplicates_section,
        "splits": splits_section,
        "atlas_cache": atlas_cache_audit,
        "checkpoints": checkpoints_audit,
    }

    # Always write the 3 output artifacts even when audit_ok is False so diagnostics persist
    out_dir.mkdir(parents=True, exist_ok=True)

    case_csv_path = out_dir / "case_inventory.csv"
    with case_csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=CASE_INVENTORY_COLUMNS)
        writer.writeheader()
        writer.writerows(case_inventory_rows)

    patient_csv_path = out_dir / "patient_summary.csv"
    with patient_csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=PATIENT_SUMMARY_COLUMNS)
        writer.writeheader()
        writer.writerows(patient_rows)

    summary_json_path = out_dir / "dataset_audit_summary.json"
    with summary_json_path.open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, allow_nan=False)

    elapsed = time.perf_counter() - t0
    if verbose:
        status_label = "PASS" if audit_ok else "FAIL"
        print(f"[dataset_audit] Completed in {elapsed:.2f}s (status={status_label})")
        print(f"  Wrote: {case_csv_path}")
        print(f"  Wrote: {patient_csv_path}")
        print(f"  Wrote: {summary_json_path}")
        if not audit_ok:
            print(
                f"[dataset_audit] FAILURE REASONS: {'; '.join(failure_reasons)}",
                file=sys.stderr,
            )

    return summary


# ══════════════════════════════════════════════════════════════════════════════
# CLI
# ══════════════════════════════════════════════════════════════════════════════

def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="CranioVision — Strictly read-only BraTS-GLI 2024 dataset & artifact audit."
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=RAW_DATA_DIR,
        help=f"Raw BraTS dataset directory (default: {RAW_DATA_DIR})",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=OUTPUTS_DIR / "audit",
        help=f"Output directory for audit CSV/JSON artifacts (default: {OUTPUTS_DIR / 'audit'})",
    )
    parser.add_argument(
        "--split-file",
        type=Path,
        default=SPLITS_DIR / "data_split.json",
        help=f"Committed split JSON file (default: {SPLITS_DIR / 'data_split.json'})",
    )
    parser.add_argument(
        "--outputs-dir",
        type=Path,
        default=OUTPUTS_DIR,
        help=f"Outputs directory containing legacy test JSONs and atlas_cache (default: {OUTPUTS_DIR})",
    )
    parser.add_argument(
        "--models-dir",
        type=Path,
        default=MODELS_DIR,
        help=f"Trained checkpoints directory (default: {MODELS_DIR})",
    )
    parser.add_argument(
        "--resources-dir",
        type=Path,
        default=PROJECT_ROOT.parent / "Resources",
        help=f"External Resources directory (default: {PROJECT_ROOT.parent / 'Resources'})",
    )
    parser.add_argument(
        "--research-results-dir",
        type=Path,
        default=PROJECT_ROOT / "research" / "results",
        help=f"Research results directory (default: {PROJECT_ROOT / 'research' / 'results'})",
    )
    parser.add_argument(
        "--skip-hashes",
        action="store_true",
        help="Skip SHA-256 hashing of NIfTI files and checkpoints (faster dry runs/tests).",
    )
    parser.add_argument(
        "--check-monai-mapping",
        dest="check_monai_mapping",
        action="store_true",
        default=True,
        help="Verify legacy LABEL_MAP behavior via MONAI MapLabelValued on [0,1,2,3,4] (default: True).",
    )
    parser.add_argument(
        "--no-monai-check",
        dest="check_monai_mapping",
        action="store_false",
        help="Skip importing MONAI to check MapLabelValued (use static legacy LABEL_MAP check instead).",
    )
    parser.add_argument(
        "--no-production-crop-check",
        dest="run_production_crop_check",
        action="store_false",
        default=True,
        help="Skip running production MONAI spatial transforms for per-class crop-loss verification.",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    summary = run_dataset_audit(
        data_dir=args.data_dir,
        out_dir=args.out_dir,
        split_file=args.split_file,
        outputs_dir=args.outputs_dir,
        models_dir=args.models_dir,
        resources_dir=args.resources_dir,
        research_results_dir=args.research_results_dir,
        skip_hashes=args.skip_hashes,
        check_monai_mapping=args.check_monai_mapping,
        run_production_crop_check=args.run_production_crop_check,
        verbose=True,
    )
    return int(summary["audit_status"]["exit_code"])


if __name__ == "__main__":
    raise SystemExit(main())
