"""
CranioVision Milestone 2A — Deterministic Patient-Grouped 5-Fold Evaluation Splits.

Generates, validates, and visualizes deterministic, versioned 5-fold patient-grouped
evaluation manifests covering all local BraTS-GLI 2024 scans while keeping every
longitudinal visit from a given patient inside the same partition.

Design (Outer 5-Fold Patient-Grouped CV with Cyclic Inner Patient-Grouped Holdout):
  1. Partition all unique patients into ``K = 5`` balanced, patient-disjoint outer
     buckets ``B_0 .. B_4`` using a deterministic multi-objective greedy assignment
     that balances:
       - number of patients per bucket (e.g., 8, 8, 8, 8, 7 for 39 patients),
       - total scans per bucket (~40 scans each for 200 scans),
       - scan counts with NETC (1), ET (3), and RC (4) present (and empty-ET/RC).
  2. For each outer fold ``k in 0..K-1``:
       - ``test``  = bucket ``B_k``                (strictly locked outer test)
       - ``val``   = bucket ``B_{(k + 1) % K}``    (inner patient-grouped holdout)
       - ``train`` = union of remaining ``K - 2`` buckets
  Note: This is outer 5-fold cross-validation with a single cyclic patient-grouped
  inner holdout per outer fold (3/1/1 train/val/test rotation), not full nested
  cross-validation.

Protocol Lock Policy (Enforced in Manifest Metadata):
  Outer-test partitions MUST NEVER guide checkpoint selection, probability
  thresholds, post-processing rules, or ensemble weights. All model selection
  and hyperparameter tuning must use the fold's inner ``val`` partition only.

Isolated from legacy ``src/cranovision/data/dataset.py`` and
``data/splits/data_split.json`` so legacy splits and outputs are preserved.

CLI usage::

    python -m src.cranovision.data.patient_splits \\
        --case-inventory outputs/audit/case_inventory.csv \\
        --out-manifest data/splits/brats_gli_2024_5fold_patient_grouped_v1.json \\
        --out-audit-dir outputs/audit/milestone2a
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from ..analysis.dataset_audit import parse_case_id
from ..config import OUTPUTS_DIR, RAW_DATA_DIR, SPLITS_DIR
from .labels_v2 import (
    EVAL_REGIONS_V2,
    LABEL_DEFINITIONS_V2,
    LABEL_SCHEMA_VERSION,
    REGION_COLORS_V2,
    REGION_ORDER_V2,
    build_region_masks,
    label_schema_to_dict,
    validate_raw_labels,
)

MANIFEST_SCHEMA_VERSION = "1.0.0"
MANIFEST_ID = "brats_gli_2024_5fold_patient_grouped_v1"
DEFAULT_MANIFEST_PATH = SPLITS_DIR / f"{MANIFEST_ID}.json"
DEFAULT_N_FOLDS = 5
DEFAULT_SPLIT_SEED = 2024

OUTER_TEST_LOCK_POLICY = (
    "STRICT OUTER-TEST LOCK: Outer-test partitions must NEVER be used to guide "
    "checkpoint selection, early stopping, probability thresholds, post-processing "
    "rules, or ensemble weights. All such decisions must be made strictly on each "
    "fold's inner patient-grouped validation partition (val) before a single final "
    "evaluation on outer test."
)


# ══════════════════════════════════════════════════════════════════════════════
# LOADING CASE RECORDS (FROM AUDITED CSV OR DIRECT SCAN)
# ══════════════════════════════════════════════════════════════════════════════

def load_case_records_from_inventory(csv_path: Path) -> List[Dict[str, Any]]:
    """Load minimal case metadata + raw label presence flags from ``case_inventory.csv``."""
    csv_path = Path(csv_path)
    records: List[Dict[str, Any]] = []
    with csv_path.open("r", encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh):
            cid = str(row["case_id"]).strip()
            pid_parsed, tp_parsed, _ = parse_case_id(cid)
            pid = str(row.get("patient_id") or pid_parsed).strip()
            tp_raw = str(row.get("timepoint", "")).strip()
            tp = int(tp_raw) if tp_raw.isdigit() else tp_parsed
            records.append(
                {
                    "case_id": cid,
                    "patient_id": pid,
                    "timepoint": tp,
                    "has_netc": int(float(row.get("has_netc", 0))),
                    "has_snfh": int(float(row.get("has_snfh", 0))),
                    "has_et": int(float(row.get("has_et", 0))),
                    "has_rc": int(float(row.get("has_rc", 0))),
                    "voxels_netc": int(float(row.get("voxels_netc", 0))),
                    "voxels_snfh": int(float(row.get("voxels_snfh", 0))),
                    "voxels_et": int(float(row.get("voxels_et", 0))),
                    "voxels_rc": int(float(row.get("voxels_rc", 0))),
                }
            )
    records.sort(key=lambda r: r["case_id"])
    return records


def _group_records_by_patient(records: Sequence[Dict[str, Any]]) -> Dict[str, List[Dict[str, Any]]]:
    grouped: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for rec in records:
        grouped[rec["patient_id"]].append(rec)
    for pid in grouped:
        grouped[pid].sort(key=lambda r: r["case_id"])
    return dict(sorted(grouped.items()))


# ══════════════════════════════════════════════════════════════════════════════
# DETERMINISTIC STRATIFIED PATIENT-GROUPED BUCKETING
# ══════════════════════════════════════════════════════════════════════════════

def assign_patients_to_balanced_folds(
    case_records: Sequence[Dict[str, Any]],
    n_folds: int = DEFAULT_N_FOLDS,
    seed: int = DEFAULT_SPLIT_SEED,
) -> Tuple[List[List[str]], Dict[str, int]]:
    """
    Deterministically assign all unique patients to ``n_folds`` disjoint outer
    folds, keeping every longitudinal scan of each patient together and
    balancing patient count, scan count, and NETC/ET/RC scan prevalence.

    Input order of ``case_records`` does NOT affect output (records are sorted
    canonically by ``patient_id`` / ``case_id`` before deterministic seeding).
    """
    if n_folds < 3:
        raise ValueError(f"n_folds must be >= 3 for train/val/test rotation, got {n_folds}.")

    by_patient = _group_records_by_patient(case_records)
    patient_ids = sorted(by_patient.keys())
    n_patients = len(patient_ids)
    if n_patients < n_folds:
        raise ValueError(
            f"Cannot create {n_folds} patient-disjoint folds from only {n_patients} patients."
        )

    # Exact target patient capacities per fold: e.g. 39 patients -> [8, 8, 8, 8, 7]
    base_cap = n_patients // n_folds
    rem = n_patients % n_folds
    fold_patient_caps = [base_cap + (1 if k < rem else 0) for k in range(n_folds)]

    # Per-patient feature vector: [n_scans, n_netc, n_et, n_rc, n_empty_et]
    pt_feats: Dict[str, np.ndarray] = {}
    for pid, recs in by_patient.items():
        n_s = len(recs)
        n_netc = sum(int(r.get("has_netc", 0)) for r in recs)
        n_et = sum(int(r.get("has_et", 0)) for r in recs)
        n_rc = sum(int(r.get("has_rc", 0)) for r in recs)
        n_empty_et = n_s - n_et
        pt_feats[pid] = np.array([n_s, n_netc, n_et, n_rc, n_empty_et], dtype=np.float64)

    total_feats = np.sum(list(pt_feats.values()), axis=0)
    # Scale targets proportionally to each fold's patient capacity
    fold_targets = [
        total_feats * (fold_patient_caps[k] / float(n_patients)) for k in range(n_folds)
    ]
    # Normalization scale per feature (avoid div-by-zero)
    feat_scales = np.maximum(total_feats / float(n_folds), 1.0)
    # Feature weights: prioritize scan count, then NETC/ET/RC/empty-ET balance
    feat_weights = np.array([2.5, 1.5, 1.5, 1.5, 1.0], dtype=np.float64)

    # Deterministic tie-break key from seed
    rng = random.Random(int(seed))
    tie_keys = {pid: rng.random() for pid in patient_ids}

    # Place largest/most-informative patients first (classic LPT multi-way balance)
    ordered_patients = sorted(
        patient_ids,
        key=lambda pid: (
            -int(pt_feats[pid][0]),
            -int(pt_feats[pid][1]),
            -int(pt_feats[pid][3]),
            tie_keys[pid],
            pid,
        ),
    )

    fold_patients: List[List[str]] = [[] for _ in range(n_folds)]
    fold_sums = [np.zeros(5, dtype=np.float64) for _ in range(n_folds)]

    for pid in ordered_patients:
        vec = pt_feats[pid]
        best_fold: Optional[int] = None
        best_score: Optional[Tuple[float, int, int]] = None

        for k in range(n_folds):
            if len(fold_patients[k]) >= fold_patient_caps[k]:
                continue
            # Evaluate global L2 imbalance across all folds if pid is placed in fold k
            cand_sum = fold_sums[k] + vec
            # Marginal increase in normalized squared error vs target
            before_err = np.sum(
                feat_weights * ((fold_sums[k] - fold_targets[k]) / feat_scales) ** 2
            )
            after_err = np.sum(
                feat_weights * ((cand_sum - fold_targets[k]) / feat_scales) ** 2
            )
            delta = float(after_err - before_err)
            score = (round(delta, 10), len(fold_patients[k]), k)
            if best_score is None or score < best_score:
                best_score = score
                best_fold = k

        assert best_fold is not None
        fold_patients[best_fold].append(pid)
        fold_sums[best_fold] += vec

    # Canonical sort within each fold
    for k in range(n_folds):
        fold_patients[k].sort()

    # Deterministic local pairwise swap refinement to further reduce scan/label imbalance
    def _total_objective(sums_list: List[np.ndarray]) -> float:
        return float(
            sum(
                np.sum(feat_weights * ((sums_list[k] - fold_targets[k]) / feat_scales) ** 2)
                for k in range(n_folds)
            )
        )

    improved = True
    max_iters = 50
    it = 0
    while improved and it < max_iters:
        improved = False
        it += 1
        cur_obj = _total_objective(fold_sums)
        best_swap: Optional[Tuple[float, int, int, str, str]] = None

        for k1 in range(n_folds):
            for k2 in range(k1 + 1, n_folds):
                for p1 in fold_patients[k1]:
                    v1 = pt_feats[p1]
                    for p2 in fold_patients[k2]:
                        v2 = pt_feats[p2]
                        # Evaluate objective after swapping p1 <-> p2
                        old_pair = (
                            np.sum(feat_weights * ((fold_sums[k1] - fold_targets[k1]) / feat_scales) ** 2)
                            + np.sum(feat_weights * ((fold_sums[k2] - fold_targets[k2]) / feat_scales) ** 2)
                        )
                        new_s1 = fold_sums[k1] - v1 + v2
                        new_s2 = fold_sums[k2] - v2 + v1
                        new_pair = (
                            np.sum(feat_weights * ((new_s1 - fold_targets[k1]) / feat_scales) ** 2)
                            + np.sum(feat_weights * ((new_s2 - fold_targets[k2]) / feat_scales) ** 2)
                        )
                        new_obj = cur_obj - float(old_pair) + float(new_pair)
                        if new_obj + 1e-12 < cur_obj:
                            cand = (new_obj, k1, k2, p1, p2)
                            if best_swap is None or cand < best_swap:
                                best_swap = cand

        if best_swap is not None:
            _, k1, k2, p1, p2 = best_swap
            fold_patients[k1].remove(p1)
            fold_patients[k2].remove(p2)
            fold_patients[k1].append(p2)
            fold_patients[k2].append(p1)
            fold_patients[k1].sort()
            fold_patients[k2].sort()
            fold_sums[k1] = fold_sums[k1] - pt_feats[p1] + pt_feats[p2]
            fold_sums[k2] = fold_sums[k2] - pt_feats[p2] + pt_feats[p1]
            improved = True

    patient_to_outer_fold: Dict[str, int] = {}
    for k, pids in enumerate(fold_patients):
        for pid in pids:
            patient_to_outer_fold[pid] = k

    return fold_patients, dict(sorted(patient_to_outer_fold.items()))


def _partition_stats(
    case_ids: Sequence[str],
    records_by_id: Mapping[str, Dict[str, Any]],
) -> Dict[str, Any]:
    n_scans = len(case_ids)
    pids = sorted({records_by_id[c]["patient_id"] for c in case_ids})
    n_netc = sum(int(records_by_id[c].get("has_netc", 0)) for c in case_ids)
    n_snfh = sum(int(records_by_id[c].get("has_snfh", 0)) for c in case_ids)
    n_et = sum(int(records_by_id[c].get("has_et", 0)) for c in case_ids)
    n_rc = sum(int(records_by_id[c].get("has_rc", 0)) for c in case_ids)
    n_tc = sum(
        1
        for c in case_ids
        if int(records_by_id[c].get("has_netc", 0)) == 1
        or int(records_by_id[c].get("has_et", 0)) == 1
    )
    n_wt = sum(
        1
        for c in case_ids
        if int(records_by_id[c].get("has_netc", 0)) == 1
        or int(records_by_id[c].get("has_snfh", 0)) == 1
        or int(records_by_id[c].get("has_et", 0)) == 1
    )

    def _pct(count: int) -> float:
        return round(100.0 * count / n_scans, 2) if n_scans > 0 else 0.0

    return {
        "n_patients": len(pids),
        "n_scans": n_scans,
        "label_presence": {
            "NETC": {"n": n_netc, "pct": _pct(n_netc)},
            "SNFH": {"n": n_snfh, "pct": _pct(n_snfh)},
            "ET": {"n": n_et, "pct": _pct(n_et)},
            "RC": {"n": n_rc, "pct": _pct(n_rc)},
            "TC": {"n": n_tc, "pct": _pct(n_tc)},
            "WT": {"n": n_wt, "pct": _pct(n_wt)},
        },
        "empty_counts": {
            "NETC": n_scans - n_netc,
            "ET": n_scans - n_et,
            "RC": n_scans - n_rc,
        },
    }


def _is_strict_int(value: Any) -> bool:
    """Return True iff ``value`` is an ``int`` and not a ``bool``."""
    return isinstance(value, int) and not isinstance(value, bool)


def _find_duplicates(items: Sequence[Any]) -> List[Any]:
    seen = set()
    dups: List[Any] = []
    for item in items:
        if item in seen and item not in dups:
            dups.append(item)
        seen.add(item)
    return dups


def compute_manifest_structure_sha256(manifest: Mapping[str, Any]) -> str:
    """
    Compute the deterministic SHA-256 fingerprint over the canonical split
    structure (excluding timestamps and auxiliary statistics).
    """
    canonical_core = {
        "manifest_id": manifest["manifest_id"],
        "n_folds": int(manifest["n_folds"]),
        "seed": int(manifest["seed"]),
        "patient_outer_fold": manifest["patient_outer_fold"],
        "folds": [
            {
                "fold": f["fold"],
                "train_cases": f["train_cases"],
                "val_cases": f["val_cases"],
                "test_cases": f["test_cases"],
            }
            for f in manifest["folds"]
        ],
    }
    return hashlib.sha256(
        json.dumps(canonical_core, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()


def generate_patient_grouped_5fold_manifest(
    case_records: Sequence[Dict[str, Any]],
    *,
    n_folds: int = DEFAULT_N_FOLDS,
    seed: int = DEFAULT_SPLIT_SEED,
    manifest_id: str = MANIFEST_ID,
    source_inventory_path: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Build the complete versioned 5-fold patient-grouped manifest dictionary with
    cyclic inner patient-grouped validation holdout partitions and strict
    verification metadata.
    """
    records_sorted = sorted(case_records, key=lambda r: r["case_id"])
    records_by_id = {r["case_id"]: r for r in records_sorted}
    if len(records_by_id) != len(records_sorted):
        raise ValueError("Duplicate case_id entries detected in case_records.")

    by_patient = _group_records_by_patient(records_sorted)
    fold_buckets, patient_to_outer_fold = assign_patients_to_balanced_folds(
        records_sorted, n_folds=n_folds, seed=seed
    )

    folds_payload: List[Dict[str, Any]] = []
    for k in range(n_folds):
        val_bucket_idx = (k + 1) % n_folds
        test_patients = list(fold_buckets[k])
        val_patients = list(fold_buckets[val_bucket_idx])
        train_patients = sorted(
            pid
            for b_idx in range(n_folds)
            if b_idx not in (k, val_bucket_idx)
            for pid in fold_buckets[b_idx]
        )

        train_cases = sorted(
            r["case_id"] for pid in train_patients for r in by_patient[pid]
        )
        val_cases = sorted(
            r["case_id"] for pid in val_patients for r in by_patient[pid]
        )
        test_cases = sorted(
            r["case_id"] for pid in test_patients for r in by_patient[pid]
        )

        folds_payload.append(
            {
                "fold": k,
                "outer_test_bucket": k,
                "inner_val_bucket": val_bucket_idx,
                "train_buckets": [
                    b for b in range(n_folds) if b not in (k, val_bucket_idx)
                ],
                "train_patients": train_patients,
                "val_patients": val_patients,
                "test_patients": test_patients,
                "train_cases": train_cases,
                "val_cases": val_cases,
                "test_cases": test_cases,
                "stats": {
                    "train": _partition_stats(train_cases, records_by_id),
                    "val": _partition_stats(val_cases, records_by_id),
                    "test": _partition_stats(test_cases, records_by_id),
                },
            }
        )

    manifest: Dict[str, Any] = {
        "manifest_schema_version": MANIFEST_SCHEMA_VERSION,
        "manifest_id": manifest_id,
        "manifest_structure_sha256": "",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "source_inventory": source_inventory_path or "",
        "n_folds": int(n_folds),
        "seed": int(seed),
        "inner_validation_strategy": "cyclic_next_bucket_patient_grouped",
        "protocol_policy": {
            "outer_test_lock_rule": OUTER_TEST_LOCK_POLICY,
            "checkpoint_selection_partition": "val",
            "threshold_tuning_partition": "val",
            "postprocessing_selection_partition": "val",
            "ensemble_weight_selection_partition": "val",
            "final_reporting_partition": "test",
            "patient_grouping_rule": "All longitudinal visits of a patient (BraTS-GLI-XXXXX) must remain in the same partition within every fold.",
        },
        "label_schema": label_schema_to_dict(),
        "cohort_summary": {
            "n_total_cases": len(records_sorted),
            "n_unique_patients": len(by_patient),
            "all_cases_stats": _partition_stats(
                [r["case_id"] for r in records_sorted], records_by_id
            ),
        },
        "patient_outer_fold": patient_to_outer_fold,
        "folds": folds_payload,
    }
    manifest["manifest_structure_sha256"] = compute_manifest_structure_sha256(manifest)

    # Validate every invariant before returning
    verification = verify_patient_grouped_manifest(manifest, expected_case_records=records_sorted)
    if not verification["all_passed"]:
        raise AssertionError(f"Generated manifest failed verification: {verification['errors']}")
    manifest["verification"] = verification
    return manifest


# ══════════════════════════════════════════════════════════════════════════════
# STRICT INVARIANT VERIFICATION
# ══════════════════════════════════════════════════════════════════════════════

def verify_patient_grouped_manifest(
    manifest: Mapping[str, Any],
    expected_case_records: Optional[Sequence[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """
    Verify all required patient-grouped outer 5-fold CV + inner holdout invariants:
      1. Valid, unique fold IDs covering ``0 .. n_folds - 1`` exactly once.
      2. Valid ``manifest_structure_sha256`` matching the canonical split structure.
      3. No duplicate patient or case entries within any fold partition list.
      4. Zero patient overlap and zero case overlap between train, val, and test
         within every fold.
      5. Complete case & patient coverage in every fold, with all longitudinal
         visits of each patient kept in the same partition.
      6. Consistency across ``patient_outer_fold``, per-fold bucket metadata
         (``outer_test_bucket``, ``inner_val_bucket``, ``train_buckets``), and
         actual partition patient membership.
      7. Exactly ONE outer-test assignment per patient (and per scan) across
         all ``n_folds`` folds, and non-empty inner holdout ``val`` in every fold.
    """
    errors: List[str] = []

    raw_n_folds = manifest.get("n_folds")
    if not _is_strict_int(raw_n_folds) or raw_n_folds < 3:
        errors.append(f"Invalid n_folds={raw_n_folds!r}; expected integer >= 3.")
        n_folds = int(raw_n_folds) if isinstance(raw_n_folds, int) else 0
    else:
        n_folds = raw_n_folds

    folds_raw = manifest.get("folds")
    if not isinstance(folds_raw, list):
        errors.append("Manifest 'folds' must be a list.")
        folds: List[Mapping[str, Any]] = []
    else:
        folds = list(folds_raw)

    if n_folds >= 3 and len(folds) != n_folds:
        errors.append(f"Expected {n_folds} folds, found {len(folds)}.")

    # 1. Validate unique, valid fold IDs covering 0 .. n_folds - 1
    valid_unique_fold_ids = True
    seen_fold_ids: set[int] = set()
    valid_fold_range = set(range(n_folds)) if n_folds >= 3 else set()
    for idx, f in enumerate(folds):
        fid = f.get("fold")
        if not _is_strict_int(fid) or fid not in valid_fold_range:
            valid_unique_fold_ids = False
            errors.append(
                f"Fold entry at index {idx} has invalid fold ID {fid!r}; expected integer in 0..{n_folds - 1}."
            )
        elif fid in seen_fold_ids:
            valid_unique_fold_ids = False
            errors.append(f"Duplicate fold ID detected: {fid}.")
        else:
            seen_fold_ids.add(fid)

    if n_folds >= 3 and seen_fold_ids != valid_fold_range:
        valid_unique_fold_ids = False
        missing_fids = sorted(valid_fold_range - seen_fold_ids)
        errors.append(f"Fold IDs do not cover 0..{n_folds - 1} exactly; missing={missing_fids}.")

    # 2. Validate manifest_structure_sha256
    structure_sha256_valid = True
    recorded_sha = manifest.get("manifest_structure_sha256")
    if not isinstance(recorded_sha, str) or not recorded_sha:
        structure_sha256_valid = False
        errors.append("Missing or empty 'manifest_structure_sha256'.")
    else:
        try:
            computed_sha = compute_manifest_structure_sha256(manifest)
        except (KeyError, TypeError, ValueError) as exc:
            structure_sha256_valid = False
            errors.append(f"Could not compute manifest_structure_sha256: {exc}")
        else:
            if recorded_sha != computed_sha:
                structure_sha256_valid = False
                errors.append(
                    f"manifest_structure_sha256 mismatch: recorded={recorded_sha}, computed={computed_sha}."
                )

    expected_cases: set[str] = set()
    expected_patients: set[str] = set()
    case_to_patient: Dict[str, str] = {}

    if expected_case_records is not None:
        expected_cases = {r["case_id"] for r in expected_case_records}
        expected_patients = {r["patient_id"] for r in expected_case_records}
        case_to_patient = {r["case_id"]: r["patient_id"] for r in expected_case_records}
    else:
        for f in folds:
            for cid in list(f.get("train_cases", [])) + list(f.get("val_cases", [])) + list(f.get("test_cases", [])):
                case_to_patient[cid] = parse_case_id(cid)[0]
        expected_cases = set(case_to_patient.keys())
        expected_patients = set(case_to_patient.values())

    # 3. Validate patient_outer_fold mapping and derive canonical buckets
    patient_outer_fold_and_buckets_consistent = True
    patient_outer_raw = manifest.get("patient_outer_fold")
    buckets_from_map: Optional[Dict[int, set[str]]] = None
    if not isinstance(patient_outer_raw, Mapping):
        patient_outer_fold_and_buckets_consistent = False
        errors.append("Manifest 'patient_outer_fold' must be a mapping.")
    else:
        map_keys = set(patient_outer_raw.keys())
        if map_keys != expected_patients:
            patient_outer_fold_and_buckets_consistent = False
            missing_p = sorted(expected_patients - map_keys)
            extra_p = sorted(map_keys - expected_patients)
            errors.append(
                f"patient_outer_fold keys mismatch expected patients: missing={missing_p[:5]}, extra={extra_p[:5]}."
            )
        invalid_map_vals = {
            pid: val
            for pid, val in patient_outer_raw.items()
            if not _is_strict_int(val) or val not in valid_fold_range
        }
        if invalid_map_vals:
            patient_outer_fold_and_buckets_consistent = False
            errors.append(
                f"patient_outer_fold contains invalid fold assignments: {list(invalid_map_vals.items())[:5]}."
            )
        else:
            buckets_from_map = {b: set() for b in valid_fold_range}
            for pid, b_idx in patient_outer_raw.items():
                buckets_from_map[b_idx].add(pid)

    inner_strategy = manifest.get("inner_validation_strategy")
    no_duplicate_entries_all_folds = True
    patient_test_counts: Dict[str, int] = defaultdict(int)
    case_test_counts: Dict[str, int] = defaultdict(int)
    patient_val_counts: Dict[str, int] = defaultdict(int)
    fold_checks: List[Dict[str, Any]] = []

    for f in folds:
        k = f.get("fold")
        tr_p_list = list(f.get("train_patients", []))
        va_p_list = list(f.get("val_patients", []))
        te_p_list = list(f.get("test_patients", []))
        tr_c_list = list(f.get("train_cases", []))
        va_c_list = list(f.get("val_cases", []))
        te_c_list = list(f.get("test_cases", []))

        # Reject duplicate patient/case entries within any partition list
        fold_has_duplicates = False
        for field_name, items in (
            ("train_patients", tr_p_list),
            ("val_patients", va_p_list),
            ("test_patients", te_p_list),
            ("train_cases", tr_c_list),
            ("val_cases", va_c_list),
            ("test_cases", te_c_list),
        ):
            dups = _find_duplicates(items)
            if dups:
                fold_has_duplicates = True
                no_duplicate_entries_all_folds = False
                errors.append(f"Fold {k} has duplicate entries in '{field_name}': {dups[:5]}.")

        tr_p, va_p, te_p = set(tr_p_list), set(va_p_list), set(te_p_list)
        tr_c, va_c, te_c = set(tr_c_list), set(va_c_list), set(te_c_list)

        # 4. Zero patient overlap
        p_tv = sorted(tr_p & va_p)
        p_tt = sorted(tr_p & te_p)
        p_vt = sorted(va_p & te_p)
        if p_tv or p_tt or p_vt:
            errors.append(f"Fold {k} patient overlap: tr∩va={p_tv}, tr∩te={p_tt}, va∩te={p_vt}.")

        # 5. Zero case overlap
        if (tr_c & va_c) or (tr_c & te_c) or (va_c & te_c):
            errors.append(f"Fold {k} case overlap across train/val/test.")

        # 6. Non-empty partitions
        if not tr_p or not va_p or not te_p:
            errors.append(f"Fold {k} has an empty patient partition.")

        # 7. Every case's patient matches declared partition patients (visits kept together)
        tr_c_pts = {case_to_patient.get(c, parse_case_id(c)[0]) for c in tr_c}
        va_c_pts = {case_to_patient.get(c, parse_case_id(c)[0]) for c in va_c}
        te_c_pts = {case_to_patient.get(c, parse_case_id(c)[0]) for c in te_c}
        if tr_c_pts != tr_p or va_c_pts != va_p or te_c_pts != te_p:
            errors.append(f"Fold {k} case-derived patients do not match declared patient lists.")
        if (tr_c_pts & va_c_pts) or (tr_c_pts & te_c_pts) or (va_c_pts & te_c_pts):
            errors.append(f"Fold {k} splits a patient's longitudinal visits across partitions.")

        # 8. Complete coverage in fold k
        union_c = tr_c | va_c | te_c
        union_p = tr_p | va_p | te_p
        if union_c != expected_cases:
            errors.append(
                f"Fold {k} case coverage mismatch: got {len(union_c)}, expected {len(expected_cases)}."
            )
        if union_p != expected_patients:
            errors.append(
                f"Fold {k} patient coverage mismatch: got {len(union_p)}, expected {len(expected_patients)}."
            )

        # 9. Validate bucket metadata & consistency with patient_outer_fold + partitions
        fold_buckets_ok = True
        outer_b = f.get("outer_test_bucket")
        val_b = f.get("inner_val_bucket")
        train_bs = f.get("train_buckets")

        outer_b_valid = _is_strict_int(outer_b) and outer_b in valid_fold_range
        val_b_valid = _is_strict_int(val_b) and val_b in valid_fold_range
        train_bs_valid = (
            isinstance(train_bs, list)
            and all(_is_strict_int(b) and b in valid_fold_range for b in train_bs)
            and len(train_bs) == len(set(train_bs))
        )

        if not outer_b_valid:
            fold_buckets_ok = False
            errors.append(f"Fold {k} has invalid outer_test_bucket={outer_b!r}.")
        elif _is_strict_int(k) and outer_b != k:
            fold_buckets_ok = False
            errors.append(f"Fold {k} outer_test_bucket={outer_b} does not match fold ID {k}.")

        if not val_b_valid:
            fold_buckets_ok = False
            errors.append(f"Fold {k} has invalid inner_val_bucket={val_b!r}.")
        elif outer_b_valid and val_b == outer_b:
            fold_buckets_ok = False
            errors.append(f"Fold {k} inner_val_bucket={val_b} collides with outer_test_bucket={outer_b}.")
        elif (
            outer_b_valid
            and inner_strategy == "cyclic_next_bucket_patient_grouped"
            and val_b != (outer_b + 1) % n_folds
        ):
            fold_buckets_ok = False
            errors.append(
                f"Fold {k} inner_val_bucket={val_b} violates cyclic_next_bucket_patient_grouped "
                f"(expected {(outer_b + 1) % n_folds})."
            )

        if not train_bs_valid:
            fold_buckets_ok = False
            errors.append(f"Fold {k} has invalid or duplicate train_buckets={train_bs!r}.")
        elif outer_b_valid and val_b_valid:
            train_b_set = set(train_bs)
            if (outer_b in train_b_set) or (val_b in train_b_set):
                fold_buckets_ok = False
                errors.append(
                    f"Fold {k} train_buckets={train_bs} overlaps outer_test_bucket={outer_b} or inner_val_bucket={val_b}."
                )
            elif (train_b_set | {outer_b, val_b}) != valid_fold_range:
                fold_buckets_ok = False
                errors.append(
                    f"Fold {k} buckets (train={train_bs}, val={val_b}, test={outer_b}) do not partition 0..{n_folds - 1}."
                )

        if buckets_from_map is not None:
            if outer_b_valid and te_p != buckets_from_map[outer_b]:
                fold_buckets_ok = False
                errors.append(
                    f"Fold {k} test_patients does not match patient_outer_fold bucket {outer_b}."
                )
            if val_b_valid and va_p != buckets_from_map[val_b]:
                fold_buckets_ok = False
                errors.append(
                    f"Fold {k} val_patients does not match patient_outer_fold bucket {val_b}."
                )
            if train_bs_valid:
                expected_tr_from_buckets: set[str] = set()
                for b_idx in train_bs:
                    expected_tr_from_buckets |= buckets_from_map[b_idx]
                if tr_p != expected_tr_from_buckets:
                    fold_buckets_ok = False
                    errors.append(
                        f"Fold {k} train_patients does not match patient_outer_fold train_buckets={train_bs}."
                    )

        if not fold_buckets_ok:
            patient_outer_fold_and_buckets_consistent = False

        for p in te_p:
            patient_test_counts[p] += 1
        for c in te_c:
            case_test_counts[c] += 1
        for p in va_p:
            patient_val_counts[p] += 1

        fold_checks.append(
            {
                "fold": k,
                "no_duplicate_entries": not fold_has_duplicates,
                "zero_patient_overlap": not (p_tv or p_tt or p_vt),
                "complete_case_coverage": union_c == expected_cases,
                "complete_patient_coverage": union_p == expected_patients,
                "buckets_and_patient_map_consistent": fold_buckets_ok,
                "n_train_patients": len(tr_p),
                "n_val_patients": len(va_p),
                "n_test_patients": len(te_p),
                "n_train_cases": len(tr_c),
                "n_val_cases": len(va_c),
                "n_test_cases": len(te_c),
            }
        )

    # 10. Exactly one outer-test assignment per patient and per scan across all folds
    patients_not_once = sorted(
        p for p in expected_patients if patient_test_counts.get(p, 0) != 1
    )
    cases_not_once = sorted(
        c for c in expected_cases if case_test_counts.get(c, 0) != 1
    )
    if patients_not_once:
        errors.append(
            f"{len(patients_not_once)} patient(s) did not appear in outer test exactly once: {patients_not_once[:5]}"
        )
    if cases_not_once:
        errors.append(
            f"{len(cases_not_once)} case(s) did not appear in outer test exactly once: {cases_not_once[:5]}"
        )

    return {
        "all_passed": len(errors) == 0,
        "errors": errors,
        "n_folds_checked": len(folds),
        "n_expected_cases": len(expected_cases),
        "n_expected_patients": len(expected_patients),
        "valid_unique_fold_ids": valid_unique_fold_ids,
        "structure_sha256_valid": structure_sha256_valid,
        "no_duplicate_entries_all_folds": no_duplicate_entries_all_folds,
        "patient_outer_fold_and_buckets_consistent": patient_outer_fold_and_buckets_consistent,
        "zero_patient_overlap_all_folds": all(fc["zero_patient_overlap"] for fc in fold_checks),
        "complete_case_coverage_all_folds": all(fc["complete_case_coverage"] for fc in fold_checks),
        "complete_patient_coverage_all_folds": all(fc["complete_patient_coverage"] for fc in fold_checks),
        "exactly_one_outer_test_per_patient": len(patients_not_once) == 0,
        "exactly_one_outer_test_per_case": len(cases_not_once) == 0,
        "fold_checks": fold_checks,
    }


# ══════════════════════════════════════════════════════════════════════════════
# VISUAL EVIDENCE HELPERS (PATIENT-BY-FOLD & RAW-VS-COMPOSITE REGIONS)
# ══════════════════════════════════════════════════════════════════════════════

def plot_patient_by_fold_splits(
    manifest: Mapping[str, Any],
    output_path: Path,
) -> Dict[str, Any]:
    """
    Render a two-panel Milestone 2A split verification figure:
      - Panel A: 39-patient × 5-fold partition matrix (Train / Inner Val / Outer Test)
        with each patient's total scan count annotated, visually demonstrating
        zero patient overlap per fold and exactly one Outer Test assignment per patient.
      - Panel B: Grouped per-fold Outer Test scan counts & NETC / ET / RC / TC / WT
        presence counts across Folds 0–4.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.gridspec as gridspec
    import matplotlib.patches as mpatches
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap

    folds = manifest["folds"]
    n_folds = int(manifest["n_folds"])
    patient_outer = manifest["patient_outer_fold"]

    # Compute scan counts per patient across fold 0 (which covers all patients)
    f0 = folds[0]
    all_case_ids = f0["train_cases"] + f0["val_cases"] + f0["test_cases"]
    pt_scan_counts: Dict[str, int] = defaultdict(int)
    for cid in all_case_ids:
        pt_scan_counts[parse_case_id(cid)[0]] += 1

    # Order patients by outer_test fold ascending, then scan count descending, then ID
    ordered_patients = sorted(
        patient_outer.keys(),
        key=lambda p: (patient_outer[p], -pt_scan_counts[p], p),
    )
    n_patients = len(ordered_patients)

    # Matrix codes: 0 = Train, 1 = Inner Val, 2 = Outer Test
    mat = np.zeros((n_patients, n_folds), dtype=int)
    for k, f in enumerate(folds):
        va_set = set(f["val_patients"])
        te_set = set(f["test_patients"])
        for i, pid in enumerate(ordered_patients):
            if pid in te_set:
                mat[i, k] = 2
            elif pid in va_set:
                mat[i, k] = 1
            else:
                mat[i, k] = 0

    fig_h = max(8.5, 0.25 * n_patients + 2.4)
    fig = plt.figure(figsize=(16.0, fig_h), dpi=220, facecolor="#FFFFFF")
    gs = gridspec.GridSpec(
        1, 2, width_ratios=[1.25, 1.15], wspace=0.25, left=0.12, right=0.97, top=0.88, bottom=0.10
    )

    # ── Panel A: Patient × Fold Matrix ───────────────────────────────────────
    ax_a = fig.add_subplot(gs[0, 0])
    cmap = ListedColormap(["#DBEAFE", "#FEF3C7", "#FECACA"])
    ax_a.imshow(mat, aspect="auto", cmap=cmap, vmin=0, vmax=2, interpolation="nearest")

    code_txt = {0: "TR", 1: "VAL", 2: "TEST"}
    txt_col = {0: "#1E3A8A", 1: "#92400E", 2: "#991B1B"}
    for i in range(n_patients):
        for k in range(n_folds):
            val = int(mat[i, k])
            ax_a.text(
                k,
                i,
                code_txt[val],
                ha="center",
                va="center",
                fontsize=7.3,
                fontweight="bold" if val > 0 else "normal",
                color=txt_col[val],
            )

    ax_a.set_xticks(range(n_folds))
    ax_a.set_xticklabels([f"Fold {k}" for k in range(n_folds)], fontsize=9.5, fontweight="bold")
    ax_a.set_yticks(range(n_patients))
    ax_a.set_yticklabels(
        [f"{pid}  ({pt_scan_counts[pid]} scans)" for pid in ordered_patients],
        fontsize=7.6,
    )
    ax_a.set_xticks(np.arange(-0.5, n_folds, 1), minor=True)
    ax_a.set_yticks(np.arange(-0.5, n_patients, 1), minor=True)
    ax_a.grid(which="minor", color="#FFFFFF", linewidth=0.9)
    ax_a.tick_params(which="minor", bottom=False, left=False)
    ax_a.set_title(
        "A. Patient Assignment Across Folds (Zero Patient Overlap; 1 Outer-Test / Patient)",
        fontsize=10.5,
        fontweight="bold",
        pad=10,
    )

    legend_handles = [
        mpatches.Patch(facecolor="#DBEAFE", edgecolor="#1E3A8A", label="TR — Outer Train (3 buckets)"),
        mpatches.Patch(facecolor="#FEF3C7", edgecolor="#92400E", label="VAL — Inner Patient-Grouped Val (checkpoint/tuning)"),
        mpatches.Patch(facecolor="#FECACA", edgecolor="#991B1B", label="TEST — Strictly Locked Outer Test"),
    ]
    ax_a.legend(
        handles=legend_handles,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.05),
        ncol=1,
        frameon=True,
        facecolor="#F8FAFC",
        edgecolor="#CBD5E1",
        fontsize=8.3,
    )

    # ── Panel B: Per-Fold Outer-Test Scan & Label Balance ────────────────────
    gs_b = gridspec.GridSpecFromSubplotSpec(2, 1, subplot_spec=gs[0, 1], hspace=0.34)
    ax_b1 = fig.add_subplot(gs_b[0, 0])
    ax_b2 = fig.add_subplot(gs_b[1, 0])

    x = np.arange(n_folds)
    te_scans = [f["stats"]["test"]["n_scans"] for f in folds]
    te_pts = [f["stats"]["test"]["n_patients"] for f in folds]
    va_scans = [f["stats"]["val"]["n_scans"] for f in folds]
    tr_scans = [f["stats"]["train"]["n_scans"] for f in folds]

    w = 0.25
    b_tr = ax_b1.bar(x - w, tr_scans, width=w, color="#2563EB", label="Train scans")
    b_va = ax_b1.bar(x, va_scans, width=w, color="#F59E0B", label="Inner Val scans")
    b_te = ax_b1.bar(x + w, te_scans, width=w, color="#DC2626", label="Outer Test scans")
    for bars in (b_tr, b_va, b_te):
        for rect in bars:
            h = int(rect.get_height())
            ax_b1.text(
                rect.get_x() + rect.get_width() / 2.0,
                h + 2.0,
                f"{h}",
                ha="center",
                va="bottom",
                fontsize=8.0,
                fontweight="bold",
                color="#0F172A",
            )
    ax_b1.set_xticks(x)
    ax_b1.set_xticklabels(
        [f"Fold {k}\n(Test: {te_pts[k]} pts)" for k in range(n_folds)],
        fontsize=8.8,
    )
    ax_b1.set_ylim(0, max(tr_scans) * 1.25)
    ax_b1.set_ylabel("Number of Scans")
    ax_b1.set_title("B1. Partition Scan Balance per Fold (All 200 Scans Covered)", fontsize=10.3, fontweight="bold")
    ax_b1.grid(axis="y", alpha=0.45, linestyle="--")
    ax_b1.set_axisbelow(True)
    ax_b1.spines["top"].set_visible(False)
    ax_b1.spines["right"].set_visible(False)
    ax_b1.legend(loc="upper right", fontsize=8.2, frameon=True)

    # Outer-Test foreground label presence across folds
    lbl_specs = [
        ("NETC", "#00B8D4", "NETC (1)"),
        ("ET", "#FF3B30", "ET (3)"),
        ("RC", "#A855F7", "RC (4)"),
        ("TC", "#F97316", "TC (1+3)"),
        ("WT", "#10B981", "WT (1+2+3)"),
    ]
    bw = 0.16
    offsets = np.linspace(-2 * bw, 2 * bw, len(lbl_specs))
    for off, (key, color, lbl) in zip(offsets, lbl_specs):
        vals = [f["stats"]["test"]["label_presence"][key]["n"] for f in folds]
        rects = ax_b2.bar(x + off, vals, width=bw, color=color, edgecolor="#1E293B", linewidth=0.5, label=lbl)
        for rect, val in zip(rects, vals):
            ax_b2.text(
                rect.get_x() + rect.get_width() / 2.0,
                val + 0.6,
                f"{val}",
                ha="center",
                va="bottom",
                fontsize=7.0,
                fontweight="bold",
                color="#0F172A",
            )
    ax_b2.set_xticks(x)
    ax_b2.set_xticklabels([f"Fold {k}\n(n={te_scans[k]})" for k in range(n_folds)], fontsize=8.8)
    ax_b2.set_ylim(0, max(te_scans) * 1.32)
    ax_b2.set_ylabel("Outer-Test Scans with Region > 0")
    ax_b2.set_title("B2. Outer-Test Label & Composite-Region Presence Across Folds", fontsize=10.3, fontweight="bold")
    ax_b2.grid(axis="y", alpha=0.45, linestyle="--")
    ax_b2.set_axisbelow(True)
    ax_b2.spines["top"].set_visible(False)
    ax_b2.spines["right"].set_visible(False)
    ax_b2.legend(loc="upper center", bbox_to_anchor=(0.5, 1.01), ncol=5, fontsize=7.6, frameon=True)

    fig.suptitle(
        f"Milestone 2A — Patient-Grouped 5-Fold CV Manifest ({manifest['manifest_id']} | "
        f"{manifest['cohort_summary']['n_total_cases']} Scans, {n_patients} Patients)",
        fontsize=12.8,
        fontweight="bold",
        y=0.955,
    )

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=220, bbox_inches="tight")
    plt.close(fig)

    return {
        "output_path": str(output_path),
        "n_patients": n_patients,
        "n_folds": n_folds,
        "outer_test_scans_per_fold": te_scans,
        "outer_test_patients_per_fold": te_pts,
    }


def render_raw_vs_composite_regions_example(
    case_id: str,
    data_dir: Path,
    output_path: Path,
) -> Dict[str, Any]:
    """
    Render a 1-row × 5-panel axial comparison on a real scan showing:
      1. Raw 5-class BraTS-GLI 2024 reference mask (``0..4``),
      2. ``ET = {3}``,
      3. ``TC = {1, 3}`` (NETC + ET; RC excluded),
      4. ``WT = {1, 2, 3}`` (NETC + SNFH + ET; RC excluded),
      5. ``RC = {4}`` (Resection Cavity, separate post-treatment compartment).

    Validates raw labels strictly via ``labels_v2.validate_raw_labels`` and builds
    the composite masks via ``labels_v2.build_region_masks``.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.patches as mpatches
    import matplotlib.pyplot as plt
    from matplotlib.colors import to_rgb
    import nibabel as nib

    from ..analysis.dataset_audit_viz import (
        _add_orientation_labels,
        _compose_5class_overlay,
        _draw_contours,
        _load_canonical_case_volumes,
        select_focus_slice_coords,
    )

    t1c, t2f, seg, zooms = _load_canonical_case_volumes(Path(data_dir), case_id)
    validate_raw_labels(seg, context=case_id)
    region_masks = build_region_masks(seg, EVAL_REGIONS_V2, validate=False)

    # Pick an axial slice showing NETC + RC + ET simultaneously when available
    if np.any(seg == 1):
        # Prefer axial slice maximizing min(NETC, RC) if both present, else NETC focus
        z_scores = []
        for z in range(seg.shape[2]):
            sl = seg[:, :, z]
            c1 = int(np.count_nonzero(sl == 1))
            c3 = int(np.count_nonzero(sl == 3))
            c4 = int(np.count_nonzero(sl == 4))
            z_scores.append((int(c1 > 0 and c3 > 0 and c4 > 0), min(c1, c4), c1 + c3 + c4, z))
        z0 = max(z_scores)[3]
    else:
        _, _, z0 = select_focus_slice_coords(seg, focus_label=None)

    dx, dy, _ = zooms
    aspect = dy / dx
    t1c_2d = t1c[:, :, z0].T
    t2f_2d = t2f[:, :, z0].T
    seg_2d = seg[:, :, z0].T

    fig, axes = plt.subplots(1, 5, figsize=(17.5, 5.4), dpi=220, facecolor="#0F172A")
    fig.subplots_adjust(left=0.02, right=0.98, top=0.70, bottom=0.14, wspace=0.07)

    # Panel 0: Raw 5-class overlay on T1c
    ax0 = axes[0]
    ax0.set_facecolor("#000000")
    rgb_raw = _compose_5class_overlay(t1c_2d, seg_2d, alpha=0.50)
    ax0.imshow(rgb_raw, origin="lower", aspect=aspect, interpolation="nearest")
    _draw_contours(ax0, seg_2d, linewidth=0.9)
    _add_orientation_labels(ax0, "A", "P", "L", "R")
    ax0.set_title("Raw 5-Class Mask\n(0=BG, 1=NETC, 2=SNFH, 3=ET, 4=RC)", color="#F8FAFC", fontsize=8.8, fontweight="bold", pad=6)
    ax0.set_xticks([])
    ax0.set_yticks([])

    region_specs = [
        ("ET", "ET = {3}\n(Enhancing Tissue)", t1c_2d, "T1c"),
        ("TC", "TC = {1, 3}\n(NETC + ET; RC excluded)", t1c_2d, "T1c"),
        ("WT", "WT = {1, 2, 3}\n(NETC + SNFH + ET; RC excl.)", t2f_2d, "T2-FLAIR"),
        ("RC", "RC = {4}\n(Resection Cavity only)", t1c_2d, "T1c"),
    ]

    region_vols: Dict[str, float] = {}
    vox_cm3 = float(dx * dy * zooms[2]) / 1000.0

    for ax, (rname, title, bg_2d, bg_label) in zip(axes[1:], region_specs):
        rm3d = region_masks[rname]
        rm2d = rm3d[:, :, z0].T
        vol = round(int(np.count_nonzero(rm3d)) * vox_cm3, 2)
        region_vols[rname] = vol

        r, g, b = to_rgb(REGION_COLORS_V2[rname])
        rgb = np.stack([bg_2d, bg_2d, bg_2d], axis=-1).astype(np.float32)
        alpha = 0.52
        rgb[rm2d, 0] = (1.0 - alpha) * rgb[rm2d, 0] + alpha * r
        rgb[rm2d, 1] = (1.0 - alpha) * rgb[rm2d, 1] + alpha * g
        rgb[rm2d, 2] = (1.0 - alpha) * rgb[rm2d, 2] + alpha * b

        ax.set_facecolor("#000000")
        ax.imshow(np.clip(rgb, 0.0, 1.0), origin="lower", aspect=aspect, interpolation="nearest")
        if rm2d.any() and not rm2d.all():
            ax.contour(rm2d.astype(np.float32), levels=[0.5], colors=[REGION_COLORS_V2[rname]], linewidths=1.0, origin="lower")
        _add_orientation_labels(ax, "A", "P", "L", "R")
        ax.set_title(f"{title}\nVol = {vol:.2f} cm³  [{bg_label}]", color="#F8FAFC", fontsize=8.8, fontweight="bold", pad=6)
        ax.set_xticks([])
        ax.set_yticks([])

    for ax in axes:
        for sp in ax.spines.values():
            sp.set_edgecolor("#334155")
            sp.set_linewidth(1.0)

    fig.text(
        0.50,
        0.965,
        f"[REFERENCE ANNOTATION — Milestone 2A Canonical 5-Class & Composite Regions]  {case_id}  |  Axial RAS z={z0}",
        ha="center",
        va="top",
        color="#FFFFFF",
        fontsize=11.6,
        fontweight="bold",
    )
    fig.text(
        0.50,
        0.905,
        "BraTS-GLI 2024 Reference Mask (*-seg.nii) — NOT a model prediction. Notice RC (purple, label 4) is excluded from both TC and WT.",
        ha="center",
        va="top",
        color="#CBD5E1",
        fontsize=9.1,
    )

    handles = [
        mpatches.Patch(facecolor=LABEL_DEFINITIONS_V2[i].hex_color, edgecolor="#FFFFFF", linewidth=0.7, label=f"{i}: {LABEL_DEFINITIONS_V2[i].code}")
        for i in (1, 2, 3, 4)
    ] + [
        mpatches.Patch(facecolor=REGION_COLORS_V2["TC"], edgecolor="#FFFFFF", linewidth=0.7, label="TC = {1,3}"),
        mpatches.Patch(facecolor=REGION_COLORS_V2["WT"], edgecolor="#FFFFFF", linewidth=0.7, label="WT = {1,2,3}"),
    ]
    leg = fig.legend(
        handles=handles,
        loc="lower center",
        bbox_to_anchor=(0.50, 0.02),
        ncol=6,
        frameon=True,
        facecolor="#1E293B",
        edgecolor="#475569",
        fontsize=8.6,
    )
    for t in leg.get_texts():
        t.set_color("#F8FAFC")

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=220, bbox_inches="tight", facecolor="#0F172A")
    plt.close(fig)

    return {
        "case_id": case_id,
        "axial_z_ras": int(z0),
        "region_volumes_cm3": region_vols,
        "output_path": str(output_path),
    }


# ══════════════════════════════════════════════════════════════════════════════
# CLI ENTRYPOINT
# ══════════════════════════════════════════════════════════════════════════════

def write_milestone2a_outputs(
    manifest: Mapping[str, Any],
    *,
    out_manifest: Path = DEFAULT_MANIFEST_PATH,
    out_audit_dir: Path = OUTPUTS_DIR / "audit" / "milestone2a",
    data_dir: Path = RAW_DATA_DIR,
    example_case_id: str = "BraTS-GLI-02143-104",
) -> Dict[str, Any]:
    """Write versioned manifest JSON, CSV summary tables, and Milestone 2A figures."""
    out_manifest = Path(out_manifest)
    out_audit_dir = Path(out_audit_dir)
    out_manifest.parent.mkdir(parents=True, exist_ok=True)
    out_audit_dir.mkdir(parents=True, exist_ok=True)

    with out_manifest.open("w", encoding="utf-8") as fh:
        json.dump(manifest, fh, indent=2, allow_nan=False)

    # Flat per-fold summary CSV
    fold_summary_rows: List[Dict[str, Any]] = []
    for f in manifest["folds"]:
        for part in ("train", "val", "test"):
            st = f["stats"][part]
            lp = st["label_presence"]
            fold_summary_rows.append(
                {
                    "fold": f["fold"],
                    "partition": part,
                    "n_patients": st["n_patients"],
                    "n_scans": st["n_scans"],
                    "netc_present": lp["NETC"]["n"],
                    "netc_pct": lp["NETC"]["pct"],
                    "snfh_present": lp["SNFH"]["n"],
                    "snfh_pct": lp["SNFH"]["pct"],
                    "et_present": lp["ET"]["n"],
                    "et_pct": lp["ET"]["pct"],
                    "rc_present": lp["RC"]["n"],
                    "rc_pct": lp["RC"]["pct"],
                    "tc_present": lp["TC"]["n"],
                    "tc_pct": lp["TC"]["pct"],
                    "wt_present": lp["WT"]["n"],
                    "wt_pct": lp["WT"]["pct"],
                }
            )

    fold_summary_csv = out_audit_dir / "fold_summary_v1.csv"
    with fold_summary_csv.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(fold_summary_rows[0].keys()))
        writer.writeheader()
        writer.writerows(fold_summary_rows)

    # Flat patient-to-fold assignment CSV
    patient_csv = out_audit_dir / "patient_fold_assignments_v1.csv"
    with patient_csv.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(
            fh,
            fieldnames=["patient_id", "outer_test_fold", "inner_val_fold"],
        )
        writer.writeheader()
        n_folds = int(manifest["n_folds"])
        for pid, outer_k in sorted(manifest["patient_outer_fold"].items()):
            # Under cyclic next-bucket val: bucket b is val for fold (b - 1) % n_folds
            val_for_fold = (outer_k - 1) % n_folds
            writer.writerow(
                {
                    "patient_id": pid,
                    "outer_test_fold": outer_k,
                    "inner_val_fold": val_for_fold,
                }
            )

    split_fig_path = out_audit_dir / "patient_grouped_5fold_splits.png"
    split_fig_meta = plot_patient_by_fold_splits(manifest, split_fig_path)

    regions_fig_meta = None
    if Path(data_dir).exists() and (Path(data_dir) / example_case_id).exists():
        regions_fig_path = out_audit_dir / f"raw_vs_composite_regions_{example_case_id}.png"
        regions_fig_meta = render_raw_vs_composite_regions_example(
            example_case_id, Path(data_dir), regions_fig_path
        )

    return {
        "manifest_path": str(out_manifest),
        "fold_summary_csv": str(fold_summary_csv),
        "patient_fold_assignments_csv": str(patient_csv),
        "split_figure": split_fig_meta,
        "regions_figure": regions_fig_meta,
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="CranioVision Milestone 2A — Generate & verify patient-grouped 5-fold CV manifest."
    )
    parser.add_argument(
        "--case-inventory",
        type=Path,
        default=OUTPUTS_DIR / "audit" / "case_inventory.csv",
        help="Path to audited Milestone 1 case_inventory.csv.",
    )
    parser.add_argument(
        "--out-manifest",
        type=Path,
        default=DEFAULT_MANIFEST_PATH,
        help=f"Output versioned manifest JSON path (default: {DEFAULT_MANIFEST_PATH}).",
    )
    parser.add_argument(
        "--out-audit-dir",
        type=Path,
        default=OUTPUTS_DIR / "audit" / "milestone2a",
        help="Output directory for Milestone 2A CSV summaries and visual figures.",
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=RAW_DATA_DIR,
        help="Raw BraTS dataset directory for rendering the raw-vs-composite example figure.",
    )
    parser.add_argument(
        "--example-case-id",
        type=str,
        default="BraTS-GLI-02143-104",
        help="Reference case ID for the raw-vs-composite regions figure.",
    )
    parser.add_argument("--n-folds", type=int, default=DEFAULT_N_FOLDS)
    parser.add_argument("--seed", type=int, default=DEFAULT_SPLIT_SEED)
    args = parser.parse_args(argv)

    records = load_case_records_from_inventory(args.case_inventory)
    manifest = generate_patient_grouped_5fold_manifest(
        records,
        n_folds=args.n_folds,
        seed=args.seed,
        source_inventory_path=str(args.case_inventory),
    )
    outputs = write_milestone2a_outputs(
        manifest,
        out_manifest=args.out_manifest,
        out_audit_dir=args.out_audit_dir,
        data_dir=args.data_dir,
        example_case_id=args.example_case_id,
    )
    print(f"[patient_splits] Manifest verified PASS: {outputs['manifest_path']}")
    print(f"  structure_sha256 : {manifest['manifest_structure_sha256']}")
    print(f"  cohort           : {manifest['cohort_summary']['n_total_cases']} scans, {manifest['cohort_summary']['n_unique_patients']} patients")
    for f in manifest["folds"]:
        st_tr, st_va, st_te = f["stats"]["train"], f["stats"]["val"], f["stats"]["test"]
        print(
            f"  Fold {f['fold']}: "
            f"Train {st_tr['n_patients']:2d} pts/{st_tr['n_scans']:3d} scans | "
            f"Val {st_va['n_patients']:2d} pts/{st_va['n_scans']:2d} scans | "
            f"Test {st_te['n_patients']:2d} pts/{st_te['n_scans']:2d} scans "
            f"(NETC={st_te['label_presence']['NETC']['n']}, ET={st_te['label_presence']['ET']['n']}, RC={st_te['label_presence']['RC']['n']})"
        )
    print(f"  split_figure     : {outputs['split_figure']['output_path']}")
    if outputs["regions_figure"]:
        print(f"  regions_figure   : {outputs['regions_figure']['output_path']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
