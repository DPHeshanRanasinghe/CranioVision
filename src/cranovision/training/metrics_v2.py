"""
CranioVision Milestone 2C.1 — Isolated v2 Segmentation Evaluation Metrics,
Patient-Averaged Primary Summaries, Scan-Level Secondary Summaries, and
Patient-Clustered Bootstrap Confidence Intervals.

Isolated from legacy ``src/cranovision/training/metrics.py`` and ``config.py``.
Uses the canonical five-class BraTS-GLI 2024 label specification
(``src/cranovision/data/labels_v2.py``).

Explicit distinction from official BraTS-GLI 2024 challenge metrics:
  - Official BraTS-GLI 2024 challenge ranking (de Verdier et al., 2024,
    arXiv:2405.18368v1; reference code ``rachitsaluja/BraTS-2024-Metrics``
    commit ``f1131e340e155908553c226675644a6363b998b7``, ``metrics_GLI.py``)
    uses lesion-wise (instance-level) Dice and HD95 with morphological dilation
    (``dil_factor=3`` / ``5``), lesion volume thresholds (``10`` voxels for ET,
    ``20`` voxels for other sub-regions; L892-895), and a ``337 mm`` HD95
    penalty for infinite/unmatched components on the ``182x218x182`` grid
    (L922-923, L952, L997; cf. ``374 mm`` on the BraTS-2023 ``240x240x155``
    grid in ``rachitsaluja/BraTS-2023-Metrics@43c90524``).
  - This module implements CranioVision's pilot whole-volume (global)
    per-region Dice and symmetric surface HD95 (mm) without lesion-size
    filtering, reporting:
      * Primary clinical regions : ET={3}, TC={1,3}, WT={1,2,3}, RC={4}
        (plus macro average across those 4 primary regions only),
      * Auxiliary atomic regions (reported separately): NETC={1}, SNFH={2},
      * Explicit 4-state stratification (both_present, both_empty,
        false_positive_empty_ref, false_negative_empty_pred) so undefined
        surface distances and empty references are never silently hidden,
      * ``nonempty_pred_rate_on_present_ref`` (non-empty prediction rate among
        reference-positive scans; explicitly NOT spatially correct lesion
        detection, since a disjoint prediction with Dice=0 still counts as 1),
      * Patient-averaged primary summaries (averaging visits within each
        patient before averaging across patients), scan-level secondary
        summaries, and patient-clustered bootstrap confidence intervals.
"""
from __future__ import annotations

from collections import defaultdict
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
from scipy import ndimage

from ..data.labels_v2 import (
    ALL_BRATS_2024_SUBREGIONS_V2,
    EVAL_REGIONS_V2,
    LABEL_SCHEMA_VERSION,
    build_region_masks,
    validate_raw_labels,
)

METRICS_V2_VERSION = "cranovision_metrics_v2.0.0"
PRIMARY_REGIONS_V2: Tuple[str, ...] = ("ET", "TC", "WT", "RC")
AUXILIARY_REGIONS_V2: Tuple[str, ...] = ("NETC", "SNFH")
ALL_REPORTED_REGIONS_V2: Tuple[str, ...] = PRIMARY_REGIONS_V2 + AUXILIARY_REGIONS_V2
# Pilot convention adopted from BraTS-GLI 2024 (182x218x182 diagonal = 337 mm in
# rachitsaluja/BraTS-2024-Metrics@f1131e34 metrics_GLI.py L923, L952, L997).
DEFAULT_HD95_PENALTY_MM: float = 337.0

CASE_STATE_BOTH_PRESENT = "both_present"
CASE_STATE_BOTH_EMPTY = "both_empty"
CASE_STATE_FP_EMPTY_REF = "false_positive_empty_ref"
CASE_STATE_FN_EMPTY_PRED = "false_negative_empty_pred"


def metrics_spec_v2(*, penalty_hd95_mm: float = DEFAULT_HD95_PENALTY_MM) -> Dict[str, Any]:
    """Return a machine-readable description of the Milestone 2C.1 evaluation contract."""
    return {
        "metrics_version": METRICS_V2_VERSION,
        "label_schema_version": LABEL_SCHEMA_VERSION,
        "metric_scope": (
            "CranioVision pilot whole-volume (global) per-region Dice and symmetric "
            "surface HD95 (mm), distinct from official BraTS-GLI 2024 lesion-wise "
            "challenge ranking (de Verdier et al., 2024, arXiv:2405.18368v1; "
            "rachitsaluja/BraTS-2024-Metrics@f1131e34 metrics_GLI.py)."
        ),
        "pilot_conventions": {
            "global_without_lesion_filtering": True,
            "hd95_penalty_mm": float(penalty_hd95_mm),
            "hd95_penalty_source": (
                "Adopted as a configurable pilot cap matching BraTS-GLI 2024 metrics_GLI.py "
                "(337 mm on 182x218x182 grid); unpenalized hd95_defined_mm is always reported alongside."
            ),
            "nonempty_pred_rate_on_present_ref_note": (
                "Measures only the fraction of reference-positive scans receiving any non-empty "
                "prediction (|P|>0); does NOT measure spatially correct lesion detection "
                "(a disjoint prediction with Dice=0 still counts as non-empty)."
            ),
        },
        "primary_regions": {k: sorted(EVAL_REGIONS_V2[k]) for k in PRIMARY_REGIONS_V2},
        "auxiliary_regions": {k: sorted(ALL_BRATS_2024_SUBREGIONS_V2[k]) for k in AUXILIARY_REGIONS_V2},
        "surface_extraction": "6-connected 3D binary erosion with border_value=0",
        "hd95_definition": "95th percentile of pooled symmetric surface-to-surface Euclidean distances (mm)",
        "empty_and_undefined_handling": {
            CASE_STATE_BOTH_PRESENT: "dice = 2|P∩R|/(|P|+|R|); hd95_mm = finite symmetric surface HD95 (mm); hd95_defined=True",
            CASE_STATE_BOTH_EMPTY: "dice = 1.0 (excluded from dice_present_ref); hd95_mm = None/undefined (hd95_defined=False); hd95_penalized_mm = 0.0",
            CASE_STATE_FN_EMPTY_PRED: f"dice = 0.0; hd95_mm = None/undefined (hd95_defined=False); hd95_penalized_mm = {penalty_hd95_mm}",
            CASE_STATE_FP_EMPTY_REF: f"dice = 0.0 (excluded from dice_present_ref); hd95_mm = None/undefined (hd95_defined=False); hd95_penalized_mm = {penalty_hd95_mm}",
        },
        "aggregation": {
            "primary": "patient_averaged (average visits within each patient first, then average equally across patients)",
            "secondary": "scan_level (unweighted across scans)",
            "confidence_intervals": "patient_clustered_bootstrap (resample patients with replacement, keeping longitudinal clusters intact)",
        },
    }


def _to_3d_int_mask(mask: Any, *, name: str, context: str = "") -> np.ndarray:
    """Convert numpy/torch mask of shape (X,Y,Z) or (1,X,Y,Z) to validated 3D int64."""
    if hasattr(mask, "detach"):
        arr = mask.detach().cpu().numpy()
    else:
        arr = np.asarray(mask)
    if arr.ndim == 4 and arr.shape[0] == 1:
        arr = arr[0]
    if arr.ndim != 3:
        raise ValueError(f"[{context}:{name}] Expected 3D mask (X,Y,Z) or (1,X,Y,Z), got shape {arr.shape}.")
    validate_raw_labels(arr, context=f"{context}:{name}" if context else name)
    if np.issubdtype(arr.dtype, np.floating):
        return np.rint(arr).astype(np.int64)
    return arr.astype(np.int64, copy=False)


def _validate_spacing(spacing_mm: Sequence[float]) -> Tuple[float, float, float]:
    if len(spacing_mm) != 3:
        raise ValueError(f"spacing_mm must have length 3, got {spacing_mm!r}.")
    sp = tuple(float(s) for s in spacing_mm)
    if any(not np.isfinite(s) or s <= 0.0 for s in sp):
        raise ValueError(f"spacing_mm values must be finite and > 0, got {sp!r}.")
    return sp  # type: ignore[return-value]


# ══════════════════════════════════════════════════════════════════════════════
# SURFACE EXTRACTION & PER-REGION BINARY DICE / HD95
# ══════════════════════════════════════════════════════════════════════════════

def extract_binary_surface_3d(mask: np.ndarray) -> np.ndarray:
    """
    Extract 6-connected binary surface voxels of a 3D boolean mask.

    Uses ``border_value=0`` so voxels on the volume boundary are always surface
    voxels and 1-voxel / 1-voxel-thick lesions retain 100% of their voxels.
    """
    b = np.asarray(mask, dtype=np.bool_)
    if b.ndim != 3:
        raise ValueError(f"Expected 3D boolean mask, got shape {b.shape}.")
    if not b.any():
        return np.zeros_like(b, dtype=np.bool_)
    struct = ndimage.generate_binary_structure(3, 1)  # 6-connected
    eroded = ndimage.binary_erosion(b, structure=struct, border_value=0)
    return b & (~eroded)


def compute_binary_region_metrics(
    pred_mask: np.ndarray,
    ref_mask: np.ndarray,
    *,
    spacing_mm: Sequence[float] = (1.0, 1.0, 1.0),
    penalty_hd95_mm: float = DEFAULT_HD95_PENALTY_MM,
) -> Dict[str, Any]:
    """
    Compute exact whole-volume Dice and symmetric surface HD95 (mm) for a single
    binary region pair ``(pred_mask, ref_mask)`` with explicit 4-state handling.
    """
    pred_b = np.asarray(pred_mask, dtype=np.bool_)
    ref_b = np.asarray(ref_mask, dtype=np.bool_)
    if pred_b.ndim != 3 or ref_b.ndim != 3 or pred_b.shape != ref_b.shape:
        raise ValueError(
            f"pred_mask shape {pred_b.shape} and ref_mask shape {ref_b.shape} must be identical 3D arrays."
        )
    sp = _validate_spacing(spacing_mm)
    if not np.isfinite(penalty_hd95_mm) or penalty_hd95_mm < 0.0:
        raise ValueError(f"penalty_hd95_mm must be finite and >= 0, got {penalty_hd95_mm!r}.")
    vox_cm3 = (sp[0] * sp[1] * sp[2]) / 1000.0

    pred_vox = int(np.count_nonzero(pred_b))
    ref_vox = int(np.count_nonzero(ref_b))
    inter_vox = int(np.count_nonzero(pred_b & ref_b)) if (pred_vox > 0 and ref_vox > 0) else 0
    fp_vox = int(pred_vox - inter_vox)
    fn_vox = int(ref_vox - inter_vox)

    if ref_vox == 0 and pred_vox == 0:
        state = CASE_STATE_BOTH_EMPTY
        dice = 1.0
        hd95_mm: Optional[float] = None
        hd95_defined = False
        hd95_penalized = 0.0
    elif ref_vox == 0 and pred_vox > 0:
        state = CASE_STATE_FP_EMPTY_REF
        dice = 0.0
        hd95_mm = None
        hd95_defined = False
        hd95_penalized = float(penalty_hd95_mm)
    elif ref_vox > 0 and pred_vox == 0:
        state = CASE_STATE_FN_EMPTY_PRED
        dice = 0.0
        hd95_mm = None
        hd95_defined = False
        hd95_penalized = float(penalty_hd95_mm)
    else:
        state = CASE_STATE_BOTH_PRESENT
        dice = float((2.0 * inter_vox) / float(pred_vox + ref_vox))
        if inter_vox == pred_vox == ref_vox:
            hd95_mm = 0.0
        else:
            surf_p = extract_binary_surface_3d(pred_b)
            surf_r = extract_binary_surface_3d(ref_b)
            edt_to_r = ndimage.distance_transform_edt(~surf_r, sampling=sp)
            edt_to_p = ndimage.distance_transform_edt(~surf_p, sampling=sp)
            d_pr = edt_to_r[surf_p]
            d_rp = edt_to_p[surf_r]
            sym = np.concatenate([d_pr, d_rp])
            hd95_mm = float(np.percentile(sym, 95))
        hd95_defined = True
        hd95_penalized = float(hd95_mm)

    return {
        "state": state,
        "dice": dice,
        "dice_present_ref": dice if ref_vox > 0 else None,
        "hd95_mm": hd95_mm,
        "hd95_defined": hd95_defined,
        "hd95_penalized_mm": hd95_penalized,
        "pred_voxels": pred_vox,
        "ref_voxels": ref_vox,
        "intersection_voxels": inter_vox,
        "fp_voxels": fp_vox,
        "fn_voxels": fn_vox,
        "pred_volume_cm3": round(pred_vox * vox_cm3, 6),
        "ref_volume_cm3": round(ref_vox * vox_cm3, 6),
    }


def evaluate_case_v2(
    pred_labels: Any,
    ref_labels: Any,
    *,
    case_id: str = "",
    patient_id: str = "",
    spacing_mm: Sequence[float] = (1.0, 1.0, 1.0),
    penalty_hd95_mm: float = DEFAULT_HD95_PENALTY_MM,
) -> Dict[str, Any]:
    """
    Evaluate one predicted 5-class integer mask against one reference 5-class
    integer mask across all primary (ET, TC, WT, RC) and auxiliary (NETC, SNFH)
    BraTS-GLI 2024 regions.
    """
    sp = _validate_spacing(spacing_mm)
    pred = _to_3d_int_mask(pred_labels, name="pred_labels", context=case_id)
    ref = _to_3d_int_mask(ref_labels, name="ref_labels", context=case_id)
    if pred.shape != ref.shape:
        raise ValueError(f"[{case_id}] pred_labels shape {pred.shape} != ref_labels shape {ref.shape}.")

    pred_regions = build_region_masks(pred, ALL_BRATS_2024_SUBREGIONS_V2, validate=False)
    ref_regions = build_region_masks(ref, ALL_BRATS_2024_SUBREGIONS_V2, validate=False)

    all_res: Dict[str, Dict[str, Any]] = {}
    for rname in ALL_REPORTED_REGIONS_V2:
        all_res[rname] = compute_binary_region_metrics(
            pred_regions[rname],
            ref_regions[rname],
            spacing_mm=sp,
            penalty_hd95_mm=penalty_hd95_mm,
        )

    primary = {r: all_res[r] for r in PRIMARY_REGIONS_V2}
    auxiliary = {r: all_res[r] for r in AUXILIARY_REGIONS_V2}

    prim_dices = [primary[r]["dice"] for r in PRIMARY_REGIONS_V2]
    prim_present_dices = [primary[r]["dice_present_ref"] for r in PRIMARY_REGIONS_V2 if primary[r]["dice_present_ref"] is not None]
    prim_hd95_def = [primary[r]["hd95_mm"] for r in PRIMARY_REGIONS_V2 if primary[r]["hd95_defined"]]
    prim_hd95_pen = [primary[r]["hd95_penalized_mm"] for r in PRIMARY_REGIONS_V2]

    return {
        "metrics_version": METRICS_V2_VERSION,
        "case_id": str(case_id),
        "patient_id": str(patient_id),
        "spacing_mm": list(sp),
        "penalty_hd95_mm": float(penalty_hd95_mm),
        "primary_regions": primary,
        "auxiliary_regions": auxiliary,
        "primary_macro_4": {
            "dice_all": float(np.mean(prim_dices)),
            "dice_present_ref": float(np.mean(prim_present_dices)) if prim_present_dices else None,
            "hd95_defined_mm": float(np.mean(prim_hd95_def)) if prim_hd95_def else None,
            "hd95_penalized_mm": float(np.mean(prim_hd95_pen)),
            "n_primary_regions_hd95_defined": len(prim_hd95_def),
        },
    }


# ══════════════════════════════════════════════════════════════════════════════
# PATIENT-AVERAGED PRIMARY, SCAN-LEVEL SECONDARY & PATIENT-CLUSTERED BOOTSTRAP
# ══════════════════════════════════════════════════════════════════════════════

def _finite_values(vals: Sequence[Optional[float]]) -> np.ndarray:
    out = [float(v) for v in vals if v is not None and np.isfinite(float(v))]
    return np.asarray(out, dtype=np.float64)


def _descriptive_stats(arr: np.ndarray) -> Dict[str, Optional[float]]:
    if arr.size == 0:
        return {"mean": None, "std": None, "median": None, "q25": None, "q75": None, "iqr": None}
    q25, med, q75 = np.percentile(arr, [25.0, 50.0, 75.0])
    return {
        "mean": float(arr.mean()),
        "std": float(arr.std(ddof=1)) if arr.size > 1 else 0.0,
        "median": float(med),
        "q25": float(q25),
        "q75": float(q75),
        "iqr": float(q75 - q25),
    }


def _require_valid_identifier(value: Any, *, field_name: str, context: str) -> str:
    """
    Validate that an identifier is a non-empty, non-blank ``str`` BEFORE any
    string coercion (rejects missing, None, bool, int, float, or whitespace-only).
    """
    if not isinstance(value, str):
        raise ValueError(
            f"{context}: '{field_name}' must be a non-empty string, got {type(value).__name__} ({value!r})."
        )
    if not value.strip():
        raise ValueError(f"{context}: '{field_name}' must not be empty or whitespace-only.")
    return value


def patient_clustered_bootstrap_ci(
    patient_clusters: Mapping[str, Sequence[Optional[float]]],
    *,
    n_bootstrap: int = 2000,
    confidence_level: float = 0.95,
    seed: int = 2024,
) -> Dict[str, Any]:
    """
    Compute patient-averaged (primary) and scan-level (secondary) summaries
    paired with patient-clustered bootstrap confidence intervals.

    In each bootstrap replicate, ``N_p`` patients are resampled WITH replacement,
    keeping each patient's longitudinal cluster of visits intact. Within each
    patient, visits are averaged FIRST before averaging across patients.
    """
    if not (0.0 < float(confidence_level) < 1.0):
        raise ValueError(f"confidence_level must be in (0, 1), got {confidence_level!r}.")
    if int(n_bootstrap) < 1:
        raise ValueError(f"n_bootstrap must be >= 1, got {n_bootstrap!r}.")

    for idx, raw_pid in enumerate(patient_clusters.keys()):
        _require_valid_identifier(
            raw_pid, field_name="patient_id", context=f"patient_clusters[{idx}]"
        )

    pids = sorted(patient_clusters.keys())
    n_patients_total = len(pids)
    if n_patients_total == 0:
        raise ValueError("patient_clusters cannot be empty.")

    # Pre-extract finite visit arrays & per-patient means
    visit_arrays: List[np.ndarray] = []
    pt_means: List[float] = []
    all_finite_scans: List[float] = []

    for pid in pids:
        arr = _finite_values(patient_clusters[pid])
        visit_arrays.append(arr)
        if arr.size > 0:
            pt_means.append(float(arr.mean()))
            all_finite_scans.extend(arr.tolist())
        else:
            pt_means.append(float("nan"))

    pt_means_arr = np.asarray(pt_means, dtype=np.float64)
    finite_pt_means = pt_means_arr[np.isfinite(pt_means_arr)]
    scan_arr = np.asarray(all_finite_scans, dtype=np.float64)

    pt_desc = _descriptive_stats(finite_pt_means)
    sc_desc = _descriptive_stats(scan_arr)

    # Patient-clustered bootstrap resampling
    rng = np.random.default_rng(int(seed))
    alpha = 1.0 - float(confidence_level)
    lo_q = 100.0 * (alpha / 2.0)
    hi_q = 100.0 * (1.0 - alpha / 2.0)

    boot_pt: List[float] = []
    boot_sc: List[float] = []
    if n_patients_total >= 2 and finite_pt_means.size >= 1:
        # Draw (n_bootstrap, n_patients_total) indices deterministically
        idx_mat = rng.integers(0, n_patients_total, size=(int(n_bootstrap), n_patients_total))
        for row in idx_mat:
            # Patient-averaged replicate (average visits within each patient first, then patients)
            sampled_pt = pt_means_arr[row]
            valid_pt = sampled_pt[np.isfinite(sampled_pt)]
            if valid_pt.size > 0:
                boot_pt.append(float(valid_pt.mean()))
            # Scan-level cluster-pooled replicate
            s_sum = 0.0
            s_cnt = 0
            for idx in row:
                va = visit_arrays[int(idx)]
                if va.size > 0:
                    s_sum += float(va.sum())
                    s_cnt += int(va.size)
            if s_cnt > 0:
                boot_sc.append(s_sum / s_cnt)

    def _ci(vals: List[float]) -> Tuple[Optional[float], Optional[float], int]:
        if len(vals) == 0:
            return None, None, 0
        lo, hi = np.percentile(np.asarray(vals, dtype=np.float64), [lo_q, hi_q])
        return float(lo), float(hi), len(vals)

    pt_lo, pt_hi, pt_n_rep = _ci(boot_pt)
    sc_lo, sc_hi, sc_n_rep = _ci(boot_sc)

    return {
        "patient_averaged": {
            **pt_desc,
            "n_patients_total": n_patients_total,
            "n_patients_contributing": int(finite_pt_means.size),
            "ci_low": pt_lo,
            "ci_high": pt_hi,
            "confidence_level": float(confidence_level),
            "n_valid_bootstrap_replicates": pt_n_rep,
        },
        "scan_level": {
            **sc_desc,
            "n_scans_contributing": int(scan_arr.size),
            "ci_low": sc_lo,
            "ci_high": sc_hi,
            "confidence_level": float(confidence_level),
            "n_valid_bootstrap_replicates": sc_n_rep,
        },
    }


def _aggregate_region_group(
    case_results: Sequence[Mapping[str, Any]],
    region_names: Sequence[str],
    group_key: str,
    *,
    n_bootstrap: int,
    confidence_level: float,
    seed: int,
) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for r_idx, rname in enumerate(region_names):
        clusters_dice_all: Dict[str, List[Optional[float]]] = defaultdict(list)
        clusters_dice_pres: Dict[str, List[Optional[float]]] = defaultdict(list)
        clusters_hd95_def: Dict[str, List[Optional[float]]] = defaultdict(list)
        clusters_hd95_pen: Dict[str, List[Optional[float]]] = defaultdict(list)

        st_counts = {
            CASE_STATE_BOTH_PRESENT: 0,
            CASE_STATE_BOTH_EMPTY: 0,
            CASE_STATE_FP_EMPTY_REF: 0,
            CASE_STATE_FN_EMPTY_PRED: 0,
        }
        fp_vox_on_empty_ref = 0

        for cr in case_results:
            pid = str(cr["patient_id"])
            rm = cr[group_key][rname]
            st_counts[rm["state"]] += 1
            if rm["state"] == CASE_STATE_FP_EMPTY_REF:
                fp_vox_on_empty_ref += int(rm["fp_voxels"])
            clusters_dice_all[pid].append(rm["dice"])
            clusters_dice_pres[pid].append(rm["dice_present_ref"])
            clusters_hd95_def[pid].append(rm["hd95_mm"])
            clusters_hd95_pen[pid].append(rm["hd95_penalized_mm"])

        n_empty_ref = st_counts[CASE_STATE_BOTH_EMPTY] + st_counts[CASE_STATE_FP_EMPTY_REF]
        n_pres_ref = st_counts[CASE_STATE_BOTH_PRESENT] + st_counts[CASE_STATE_FN_EMPTY_PRED]
        n_hd95_def = st_counts[CASE_STATE_BOTH_PRESENT]
        n_hd95_undef = len(case_results) - n_hd95_def

        base_s = int(seed) + 101 * r_idx
        out[rname] = {
            "dice_all": patient_clustered_bootstrap_ci(
                clusters_dice_all, n_bootstrap=n_bootstrap, confidence_level=confidence_level, seed=base_s + 1
            ),
            "dice_present_ref": patient_clustered_bootstrap_ci(
                clusters_dice_pres, n_bootstrap=n_bootstrap, confidence_level=confidence_level, seed=base_s + 2
            ),
            "hd95_defined_mm": patient_clustered_bootstrap_ci(
                clusters_hd95_def, n_bootstrap=n_bootstrap, confidence_level=confidence_level, seed=base_s + 3
            ),
            "hd95_penalized_mm": patient_clustered_bootstrap_ci(
                clusters_hd95_pen, n_bootstrap=n_bootstrap, confidence_level=confidence_level, seed=base_s + 4
            ),
            "state_counts": {
                **st_counts,
                "n_scans_total": len(case_results),
                "n_hd95_defined": n_hd95_def,
                "n_hd95_undefined": n_hd95_undef,
                "empty_ref_specificity": (
                    float(st_counts[CASE_STATE_BOTH_EMPTY] / n_empty_ref) if n_empty_ref > 0 else None
                ),
                # Fraction of reference-positive scans receiving ANY non-empty prediction (|P| > 0).
                # Does NOT measure spatially correct lesion detection (disjoint predictions with
                # Dice = 0 still count as non-empty).
                "nonempty_pred_rate_on_present_ref": (
                    float(st_counts[CASE_STATE_BOTH_PRESENT] / n_pres_ref) if n_pres_ref > 0 else None
                ),
                "total_fp_voxels_on_empty_ref": fp_vox_on_empty_ref,
            },
        }
    return out


def aggregate_cohort_metrics_v2(
    case_results: Sequence[Mapping[str, Any]],
    *,
    n_bootstrap: int = 2000,
    confidence_level: float = 0.95,
    seed: int = 2024,
) -> Dict[str, Any]:
    """
    Aggregate per-case ``evaluate_case_v2`` outputs into:
      - ``primary_regions``: ET, TC, WT, RC
      - ``primary_macro_4``: unweighted macro mean over ET, TC, WT, RC only
      - ``auxiliary_regions``: NETC, SNFH (reported strictly separately)

    Safeguards:
      - Rejects missing, null (None), blank, or non-string ``case_id`` /
        ``patient_id`` values before any string coercion.
      - Rejects duplicate ``case_id`` entries.

    Every metric includes patient-averaged (primary), scan-level (secondary),
    and patient-clustered bootstrap confidence intervals.
    """
    if len(case_results) == 0:
        raise ValueError("case_results cannot be empty.")

    seen_case_ids: set[str] = set()
    validated_patients: set[str] = set()
    for idx, cr in enumerate(case_results):
        ctx = f"case_results[{idx}]"
        if "case_id" not in cr:
            raise ValueError(f"{ctx}: missing required 'case_id' key.")
        if "patient_id" not in cr:
            raise ValueError(f"{ctx}: missing required 'patient_id' key.")
        cid = _require_valid_identifier(cr["case_id"], field_name="case_id", context=ctx)
        pid = _require_valid_identifier(cr["patient_id"], field_name="patient_id", context=ctx)
        if cid in seen_case_ids:
            raise ValueError(f"{ctx}: duplicate case_id {cid!r} in case_results.")
        seen_case_ids.add(cid)
        validated_patients.add(pid)

    unique_patients = sorted(validated_patients)
    primary_agg = _aggregate_region_group(
        case_results, PRIMARY_REGIONS_V2, "primary_regions",
        n_bootstrap=n_bootstrap, confidence_level=confidence_level, seed=seed,
    )
    auxiliary_agg = _aggregate_region_group(
        case_results, AUXILIARY_REGIONS_V2, "auxiliary_regions",
        n_bootstrap=n_bootstrap, confidence_level=confidence_level, seed=seed + 1000,
    )

    # Primary 4-region macro summary (ET, TC, WT, RC only)
    macro_dice_all: Dict[str, List[Optional[float]]] = defaultdict(list)
    macro_dice_pres: Dict[str, List[Optional[float]]] = defaultdict(list)
    macro_hd95_def: Dict[str, List[Optional[float]]] = defaultdict(list)
    macro_hd95_pen: Dict[str, List[Optional[float]]] = defaultdict(list)
    for cr in case_results:
        pid = str(cr["patient_id"])
        pm = cr["primary_macro_4"]
        macro_dice_all[pid].append(pm["dice_all"])
        macro_dice_pres[pid].append(pm["dice_present_ref"])
        macro_hd95_def[pid].append(pm["hd95_defined_mm"])
        macro_hd95_pen[pid].append(pm["hd95_penalized_mm"])

    primary_macro = {
        "regions_included": list(PRIMARY_REGIONS_V2),
        "dice_all": patient_clustered_bootstrap_ci(
            macro_dice_all, n_bootstrap=n_bootstrap, confidence_level=confidence_level, seed=seed + 2001
        ),
        "dice_present_ref": patient_clustered_bootstrap_ci(
            macro_dice_pres, n_bootstrap=n_bootstrap, confidence_level=confidence_level, seed=seed + 2002
        ),
        "hd95_defined_mm": patient_clustered_bootstrap_ci(
            macro_hd95_def, n_bootstrap=n_bootstrap, confidence_level=confidence_level, seed=seed + 2003
        ),
        "hd95_penalized_mm": patient_clustered_bootstrap_ci(
            macro_hd95_pen, n_bootstrap=n_bootstrap, confidence_level=confidence_level, seed=seed + 2004
        ),
    }

    return {
        "metrics_version": METRICS_V2_VERSION,
        "label_schema_version": LABEL_SCHEMA_VERSION,
        "n_patients": len(unique_patients),
        "n_scans": len(case_results),
        "bootstrap_config": {
            "method": "patient_clustered_percentile",
            "n_bootstrap": int(n_bootstrap),
            "confidence_level": float(confidence_level),
            "seed": int(seed),
        },
        "primary_regions": primary_agg,
        "primary_macro_4": primary_macro,
        "auxiliary_regions": auxiliary_agg,
    }
