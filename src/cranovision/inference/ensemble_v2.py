"""
CranioVision — Isolated v2 Hard-Mask Majority-Vote Ensemble & Geometry Validator.

Strictly isolated from legacy ``src/cranovision/inference/ensemble.py`` and
legacy 4-class weights. Operates exclusively on canonical BraTS-GLI 2024
5-class integer masks (``{0: BG, 1: NETC, 2: SNFH, 3: ET, 4: RC}``) in native
space:
  - Never treats discrete integer masks as probabilities.
  - Never reuses legacy Dice-proportional or soft-voting weights.
  - Validates exact 3D shape, finite affines (``rtol=0.0, atol=1e-5``),
    orientation (``aff2axcodes``), exact model/case matching, and pre-cast raw
    integer labels via ``labels_v2.validate_raw_labels``.
  - Applies deterministic voxel-wise 3-model hard-mask majority voting across
    ``(attention_unet, nnunet, swin_unetr)``: any 2-of-3 or 3-of-3 agreement
    wins; on a 3-way tie (all three labels distinct), outputs the fixed
    prespecified tie-breaker (default: ``nnunet``) while recording exact
    agreement, tie, foreground-union, alternative-tie-breaker, and per-label
    resolution counts.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Sequence, Tuple, Union

import nibabel as nib
import numpy as np
from nibabel.orientations import aff2axcodes

from ..data.labels_v2 import (
    CLASS_CODES_V2,
    NUM_CLASSES_V2,
    VALID_RAW_LABELS_V2,
    validate_raw_labels,
)

ENSEMBLE_V2_VERSION = "cranovision_ensemble_v2.0.0"
ENSEMBLE_MODEL_ORDER_V2: Tuple[str, ...] = ("attention_unet", "nnunet", "swin_unetr")
DEFAULT_TIE_BREAKER_MODEL_V2 = "nnunet"
DEFAULT_AFFINE_RTOL_V2: float = 0.0
DEFAULT_AFFINE_ATOL_V2: float = 1e-5


@dataclass(frozen=True)
class PredictionVolumeV2:
    """Validated native-space 5-class integer prediction mask with affine geometry."""

    model_name: str
    case_id: str
    mask: np.ndarray
    affine: np.ndarray
    source_path: Optional[str] = None


def _validate_nonempty_str(value: Any, *, field_name: str, context: str = "") -> str:
    prefix = f"[{context}] " if context else ""
    if not isinstance(value, str) or not value.strip():
        raise ValueError(
            f"{prefix}'{field_name}' must be a non-empty string, got {value!r}."
        )
    return value.strip()


def _validate_affine_matrix(affine: Any, *, context: str) -> Tuple[np.ndarray, Tuple[str, ...], Tuple[float, float, float]]:
    """Validate that ``affine`` is a finite (4, 4) matrix with valid orientation and positive spacing."""
    aff = np.asarray(affine, dtype=np.float64)
    if aff.shape != (4, 4):
        raise ValueError(f"[{context}] Affine must have shape (4, 4), got {aff.shape}.")
    if not np.all(np.isfinite(aff)):
        raise ValueError(f"[{context}] Affine contains non-finite values (NaN/Inf).")
    axcodes = tuple(aff2axcodes(aff))
    if len(axcodes) != 3 or any(ax is None for ax in axcodes):
        raise ValueError(f"[{context}] Affine has degenerate/invalid orientation axcodes={axcodes!r}.")
    spacing = tuple(float(s) for s in nib.affines.voxel_sizes(aff))
    if len(spacing) != 3 or any((not np.isfinite(s)) or s <= 0.0 for s in spacing):
        raise ValueError(f"[{context}] Affine has invalid voxel spacing {spacing!r}.")
    return aff, axcodes, spacing  # type: ignore[return-value]


def _validate_and_cast_mask_uint8(mask: Any, *, context: str) -> np.ndarray:
    """Validate 3D raw labels ``{0..4}`` BEFORE casting to ``np.uint8``."""
    arr = np.asarray(mask)
    if arr.ndim != 3:
        raise ValueError(f"[{context}] Expected 3D segmentation mask (X,Y,Z), got shape {arr.shape}.")
    validate_raw_labels(arr, allowed_labels=VALID_RAW_LABELS_V2, context=context)
    if np.issubdtype(arr.dtype, np.floating):
        arr = np.rint(arr)
    return arr.astype(np.uint8, copy=False)


def load_prediction_volume_v2(
    nifti_path: Union[str, Path],
    *,
    model_name: str,
    case_id: str,
) -> PredictionVolumeV2:
    """Load a native-space NIfTI prediction and validate affine & raw labels pre-cast."""
    model_name = _validate_nonempty_str(model_name, field_name="model_name")
    case_id = _validate_nonempty_str(case_id, field_name="case_id")
    path = Path(nifti_path)
    if not path.is_file():
        raise FileNotFoundError(f"[{case_id}:{model_name}] Missing prediction NIfTI: {path}")

    img = nib.load(str(path))
    ctx = f"{case_id}:{model_name}"
    aff, _, _ = _validate_affine_matrix(img.affine, context=ctx)
    raw = np.asanyarray(img.dataobj)
    mask_u8 = _validate_and_cast_mask_uint8(raw, context=ctx)
    return PredictionVolumeV2(
        model_name=model_name,
        case_id=case_id,
        mask=mask_u8,
        affine=aff,
        source_path=str(path),
    )


def _coerce_prediction_record(
    model_key: str,
    item: Union[PredictionVolumeV2, Mapping[str, Any]],
) -> PredictionVolumeV2:
    if isinstance(item, PredictionVolumeV2):
        if item.model_name != model_key:
            raise ValueError(
                f"Model key {model_key!r} does not match PredictionVolumeV2.model_name={item.model_name!r}."
            )
        return item
    if isinstance(item, Mapping):
        missing = [k for k in ("case_id", "mask", "affine") if k not in item]
        if missing:
            raise ValueError(f"[{model_key}] Prediction mapping missing required key(s): {missing}.")
        rec_model = item.get("model_name", model_key)
        if rec_model != model_key:
            raise ValueError(f"Model key {model_key!r} does not match record model_name={rec_model!r}.")
        return PredictionVolumeV2(
            model_name=str(model_key),
            case_id=item["case_id"],  # validated downstream
            mask=np.asarray(item["mask"]),
            affine=np.asarray(item["affine"]),
            source_path=item.get("source_path"),
        )
    raise TypeError(
        f"[{model_key}] Expected PredictionVolumeV2 or mapping with case_id/mask/affine, got {type(item).__name__}."
    )


def validate_matched_prediction_triplet_v2(
    predictions: Mapping[str, Union[PredictionVolumeV2, Mapping[str, Any]]],
    *,
    expected_case_id: Optional[str] = None,
    reference_shape: Optional[Sequence[int]] = None,
    reference_affine: Optional[np.ndarray] = None,
    rtol: float = DEFAULT_AFFINE_RTOL_V2,
    atol: float = DEFAULT_AFFINE_ATOL_V2,
) -> Dict[str, Any]:
    """
    Strictly validate a matched 3-model prediction triplet
    ``(attention_unet, nnunet, swin_unetr)`` before fusion.

    Enforces:
      - Exact 3-model key set ``{"attention_unet", "nnunet", "swin_unetr"}``.
      - Non-empty, identical ``case_id`` across all three models (and matching
        ``expected_case_id`` if provided).
      - Valid 3D raw integer labels in ``{0..4}`` via ``labels_v2.validate_raw_labels``
        before integer conversion.
      - Identical 3D shapes across all three models (and ``reference_shape`` if provided).
      - Finite ``(4, 4)`` affines matching within ``rtol=0.0, atol=1e-5`` across all
        three models (and ``reference_affine`` if provided).
      - Identical orientation ``aff2axcodes`` across all three models (and reference).
    """
    expected_models = set(ENSEMBLE_MODEL_ORDER_V2)
    actual_models = set(predictions.keys())
    if actual_models != expected_models:
        missing = sorted(expected_models - actual_models)
        extra = sorted(actual_models - expected_models)
        raise ValueError(
            f"Prediction triplet model keys mismatch: missing={missing}, unexpected={extra}; "
            f"required exact keys={list(ENSEMBLE_MODEL_ORDER_V2)}."
        )

    if expected_case_id is not None:
        expected_case_id = _validate_nonempty_str(expected_case_id, field_name="expected_case_id")

    validated_records: Dict[str, Tuple[PredictionVolumeV2, np.ndarray, np.ndarray, Tuple[str, ...], Tuple[float, float, float]]] = {}
    case_ids_seen: Dict[str, str] = {}

    for mname in ENSEMBLE_MODEL_ORDER_V2:
        rec = _coerce_prediction_record(mname, predictions[mname])
        cid = _validate_nonempty_str(rec.case_id, field_name="case_id", context=mname)
        case_ids_seen[mname] = cid
        ctx = f"{cid}:{mname}"
        aff, axcodes, spacing = _validate_affine_matrix(rec.affine, context=ctx)
        mask_u8 = _validate_and_cast_mask_uint8(rec.mask, context=ctx)
        validated_records[mname] = (rec, mask_u8, aff, axcodes, spacing)

    unique_case_ids = sorted(set(case_ids_seen.values()))
    if len(unique_case_ids) != 1:
        raise ValueError(f"Mismatched case_id across prediction triplet: {case_ids_seen}.")
    case_id = unique_case_ids[0]
    if expected_case_id is not None and case_id != expected_case_id:
        raise ValueError(
            f"Prediction triplet case_id={case_id!r} does not match expected_case_id={expected_case_id!r}."
        )

    # Anchor geometry on first model (attention_unet) and compare all pairs + optional reference
    anchor_model = ENSEMBLE_MODEL_ORDER_V2[0]
    _, anchor_mask, anchor_aff, anchor_axcodes, anchor_spacing = validated_records[anchor_model]
    anchor_shape = tuple(int(d) for d in anchor_mask.shape)

    max_triplet_affine_diff = 0.0
    for m1 in ENSEMBLE_MODEL_ORDER_V2:
        _, mask1, _, ax1, _ = validated_records[m1]
        if tuple(int(d) for d in mask1.shape) != anchor_shape:
            raise ValueError(
                f"[{case_id}] Shape mismatch: {m1} has shape {mask1.shape} != {anchor_model} shape {anchor_shape}."
            )
        if ax1 != anchor_axcodes:
            raise ValueError(
                f"[{case_id}] Orientation mismatch: {m1} has axcodes {ax1} != {anchor_model} axcodes {anchor_axcodes}."
            )

    for i, m1 in enumerate(ENSEMBLE_MODEL_ORDER_V2):
        _, _, aff1, _, _ = validated_records[m1]
        for m2 in ENSEMBLE_MODEL_ORDER_V2[i + 1 :]:
            _, _, aff2, _, _ = validated_records[m2]
            abs_diff = float(np.max(np.abs(aff1 - aff2)))
            max_triplet_affine_diff = max(max_triplet_affine_diff, abs_diff)
            if not np.allclose(aff1, aff2, rtol=float(rtol), atol=float(atol)):
                raise ValueError(
                    f"[{case_id}] Affine mismatch between {m1} and {m2}: "
                    f"max_abs_diff={abs_diff:.3e} exceeds (rtol={rtol}, atol={atol})."
                )

    ref_max_affine_diff: Optional[float] = None
    if reference_shape is not None:
        ref_shape_tuple = tuple(int(d) for d in reference_shape)
        if len(ref_shape_tuple) != 3:
            raise ValueError(f"[{case_id}] reference_shape must be 3D, got {ref_shape_tuple}.")
        if anchor_shape != ref_shape_tuple:
            raise ValueError(
                f"[{case_id}] Prediction shape {anchor_shape} != reference shape {ref_shape_tuple}."
            )

    if reference_affine is not None:
        ref_aff, ref_axcodes, _ = _validate_affine_matrix(reference_affine, context=f"{case_id}:reference")
        if anchor_axcodes != ref_axcodes:
            raise ValueError(
                f"[{case_id}] Prediction orientation {anchor_axcodes} != reference orientation {ref_axcodes}."
            )
        ref_max_affine_diff = 0.0
        for mname in ENSEMBLE_MODEL_ORDER_V2:
            _, _, aff_m, _, _ = validated_records[mname]
            d = float(np.max(np.abs(aff_m - ref_aff)))
            ref_max_affine_diff = max(ref_max_affine_diff, d)
            if not np.allclose(aff_m, ref_aff, rtol=float(rtol), atol=float(atol)):
                raise ValueError(
                    f"[{case_id}] Affine mismatch between {mname} and reference: "
                    f"max_abs_diff={d:.3e} exceeds (rtol={rtol}, atol={atol})."
                )

    return {
        "valid": True,
        "ensemble_version": ENSEMBLE_V2_VERSION,
        "case_id": case_id,
        "models_validated": list(ENSEMBLE_MODEL_ORDER_V2),
        "shape": list(anchor_shape),
        "axcodes": list(anchor_axcodes),
        "spacing_mm": list(anchor_spacing),
        "affine_rtol": float(rtol),
        "affine_atol": float(atol),
        "max_triplet_affine_abs_diff": max_triplet_affine_diff,
        "max_reference_affine_abs_diff": ref_max_affine_diff,
    }


def fuse_hard_masks_majority_v2(
    attention_unet_mask: Any,
    nnunet_mask: Any,
    swin_unetr_mask: Any,
    *,
    tie_breaker: str = DEFAULT_TIE_BREAKER_MODEL_V2,
    case_id: str = "",
    validate_labels: bool = True,
) -> Dict[str, Any]:
    """
    Deterministic voxel-wise hard-mask majority vote across three 5-class masks
    ``(attention_unet, nnunet, swin_unetr)``.

    Rules:
      - 3-of-3 unanimous agreement -> unanimous label.
      - Any 2-of-3 agreement -> the agreeing majority label.
      - 3-way tie (all three labels differ) -> fixed prespecified ``tie_breaker``
        model's label (default ``"nnunet"``).
      - Hard masks are never treated as probabilities and legacy weights are never used.

    Returns a dictionary containing:
      - ``fused_mask``: ``np.ndarray`` of dtype ``np.uint8`` with labels in ``{0..4}``.
      - ``tie_breaker``: name of the fixed tie-breaker model used.
      - ``fusion_method``: ``"hard_mask_majority_vote_v2"``.
      - ``voting_stats``: exact counts of unanimous, 2-of-3 majority, 3-way ties
        (overall and within foreground union), alternative tie-breaker differences,
        per-label tie resolution counts, and ordered 3-way tie triplet counts.
    """
    if tie_breaker not in ENSEMBLE_MODEL_ORDER_V2:
        raise ValueError(
            f"tie_breaker must be one of {ENSEMBLE_MODEL_ORDER_V2}, got {tie_breaker!r}."
        )

    ctx_prefix = f"{case_id}:" if case_id else ""
    if validate_labels:
        a = _validate_and_cast_mask_uint8(attention_unet_mask, context=f"{ctx_prefix}attention_unet")
        n = _validate_and_cast_mask_uint8(nnunet_mask, context=f"{ctx_prefix}nnunet")
        s = _validate_and_cast_mask_uint8(swin_unetr_mask, context=f"{ctx_prefix}swin_unetr")
    else:
        a = np.asarray(attention_unet_mask, dtype=np.uint8)
        n = np.asarray(nnunet_mask, dtype=np.uint8)
        s = np.asarray(swin_unetr_mask, dtype=np.uint8)
        if a.ndim != 3 or n.ndim != 3 or s.ndim != 3:
            raise ValueError(f"[{case_id}] All input masks must be 3D, got shapes {a.shape}, {n.shape}, {s.shape}.")

    if not (a.shape == n.shape == s.shape):
        raise ValueError(
            f"[{case_id}] Input masks must have identical shapes, got "
            f"attention_unet={a.shape}, nnunet={n.shape}, swin_unetr={s.shape}."
        )

    model_masks = {
        "attention_unet": a,
        "nnunet": n,
        "swin_unetr": s,
    }
    tie_mask = model_masks[tie_breaker]

    # Exact pairwise equality predicates
    eq_an = (a == n)
    eq_as = (a == s)
    eq_ns = (n == s)

    unanimous = eq_an & eq_ns
    pair_an_only = eq_an & (~unanimous)
    pair_as_only = eq_as & (~unanimous)
    pair_ns_only = eq_ns & (~unanimous)
    majority_2of3 = pair_an_only | pair_as_only | pair_ns_only
    three_way_tie = ~(unanimous | majority_2of3)

    # Exact majority-vote fusion:
    # - unanimous or pair_an or pair_as -> a
    # - pair_ns -> n
    # - three_way_tie -> tie_mask
    fused = np.where(eq_an | eq_as, a, np.where(eq_ns, n, tie_mask)).astype(np.uint8, copy=False)
    if validate_labels:
        validate_raw_labels(fused, allowed_labels=VALID_RAW_LABELS_V2, context=f"{ctx_prefix}ensemble_fused")

    # Exact voxel accounting
    total_voxels = int(a.size)
    n_unanimous = int(np.count_nonzero(unanimous))
    n_unanimous_bg = int(np.count_nonzero(unanimous & (a == 0)))
    n_unanimous_fg = int(n_unanimous - n_unanimous_bg)
    n_pair_an = int(np.count_nonzero(pair_an_only))
    n_pair_as = int(np.count_nonzero(pair_as_only))
    n_pair_ns = int(np.count_nonzero(pair_ns_only))
    n_majority_2of3 = int(n_pair_an + n_pair_as + n_pair_ns)
    n_ties = int(np.count_nonzero(three_way_tie))

    # Foreground union accounting
    fg_union = (a > 0) | (n > 0) | (s > 0)
    n_fg_union = int(np.count_nonzero(fg_union))
    n_fg_unanimous = int(np.count_nonzero(fg_union & unanimous))
    n_fg_majority_2of3 = int(np.count_nonzero(fg_union & majority_2of3))
    n_fg_ties = int(np.count_nonzero(fg_union & three_way_tie))

    # Per-label tie resolution and alternative fixed tie-breaker comparison
    tie_a = a[three_way_tie]
    tie_n = n[three_way_tie]
    tie_s = s[three_way_tie]
    tie_chosen = tie_mask[three_way_tie]

    tie_vals_by_model = {
        "attention_unet": tie_a,
        "nnunet": tie_n,
        "swin_unetr": tie_s,
    }

    diff_vs_alt_tie_breaker: Dict[str, int] = {}
    per_label_tie_resolution: Dict[str, Dict[str, int]] = {}
    tie_transitions_vs_alt: Dict[str, Dict[str, int]] = {}

    for mname in ENSEMBLE_MODEL_ORDER_V2:
        m_tie_vals = tie_vals_by_model[mname]
        diff_vs_alt_tie_breaker[mname] = int(np.count_nonzero(tie_chosen != m_tie_vals))
        per_label_tie_resolution[mname] = {
            CLASS_CODES_V2[lbl]: int(np.count_nonzero(m_tie_vals == lbl))
            for lbl in range(NUM_CLASSES_V2)
        }
        if mname != tie_breaker and n_ties > 0:
            # Transition key: "<alt_label>-><chosen_label>"
            codes = m_tie_vals.astype(np.int32) * NUM_CLASSES_V2 + tie_chosen.astype(np.int32)
            uniq_codes, counts = np.unique(codes, return_counts=True)
            trans: Dict[str, int] = {}
            for code_val, cnt in zip(uniq_codes.tolist(), counts.tolist()):
                alt_lbl = int(code_val // NUM_CLASSES_V2)
                ch_lbl = int(code_val % NUM_CLASSES_V2)
                trans[f"{CLASS_CODES_V2[alt_lbl]}->{CLASS_CODES_V2[ch_lbl]}"] = int(cnt)
            tie_transitions_vs_alt[mname] = trans
        elif mname != tie_breaker:
            tie_transitions_vs_alt[mname] = {}

    # Ordered (attention_unet, nnunet, swin_unetr) label triplet counts on 3-way ties
    tie_triplet_counts: Dict[str, int] = {}
    if n_ties > 0:
        trip_codes = (
            tie_a.astype(np.int32) * (NUM_CLASSES_V2 * NUM_CLASSES_V2)
            + tie_n.astype(np.int32) * NUM_CLASSES_V2
            + tie_s.astype(np.int32)
        )
        uniq_trips, trip_cnts = np.unique(trip_codes, return_counts=True)
        for tc, cnt in zip(uniq_trips.tolist(), trip_cnts.tolist()):
            la = int(tc // (NUM_CLASSES_V2 * NUM_CLASSES_V2))
            ln = int((tc // NUM_CLASSES_V2) % NUM_CLASSES_V2)
            ls = int(tc % NUM_CLASSES_V2)
            key = f"{CLASS_CODES_V2[la]}|{CLASS_CODES_V2[ln]}|{CLASS_CODES_V2[ls]}"
            tie_triplet_counts[key] = int(cnt)

    voting_stats: Dict[str, Any] = {
        "case_id": str(case_id),
        "tie_breaker": tie_breaker,
        "total_voxels": total_voxels,
        "unanimous_voxels": n_unanimous,
        "unanimous_fraction": float(n_unanimous / total_voxels) if total_voxels > 0 else 0.0,
        "unanimous_background_voxels": n_unanimous_bg,
        "unanimous_foreground_voxels": n_unanimous_fg,
        "majority_2of3_voxels": n_majority_2of3,
        "majority_2of3_fraction": float(n_majority_2of3 / total_voxels) if total_voxels > 0 else 0.0,
        "majority_pair_breakdown": {
            "attention_unet_and_nnunet": n_pair_an,
            "attention_unet_and_swin_unetr": n_pair_as,
            "nnunet_and_swin_unetr": n_pair_ns,
        },
        "three_way_tie_voxels": n_ties,
        "three_way_tie_fraction": float(n_ties / total_voxels) if total_voxels > 0 else 0.0,
        "foreground_union_voxels": n_fg_union,
        "foreground_union_unanimous_voxels": n_fg_unanimous,
        "foreground_union_majority_2of3_voxels": n_fg_majority_2of3,
        "foreground_union_three_way_tie_voxels": n_fg_ties,
        "foreground_union_three_way_tie_fraction": (
            float(n_fg_ties / n_fg_union) if n_fg_union > 0 else 0.0
        ),
        "voxels_changed_vs_alternative_tie_breaker": diff_vs_alt_tie_breaker,
        "per_label_tie_resolution_by_tie_breaker": per_label_tie_resolution,
        "tie_label_transitions_from_alternative_to_chosen": tie_transitions_vs_alt,
        "three_way_tie_triplet_counts_attn_nnu_swin": tie_triplet_counts,
    }

    return {
        "ensemble_version": ENSEMBLE_V2_VERSION,
        "fusion_method": "hard_mask_majority_vote_v2",
        "tie_breaker": tie_breaker,
        "case_id": str(case_id),
        "fused_mask": fused,
        "voting_stats": voting_stats,
    }


def save_fused_mask_nifti_v2(
    fused_mask: np.ndarray,
    *,
    reference_affine: np.ndarray,
    output_path: Union[str, Path],
    case_id: str = "",
) -> Path:
    """Save a validated uint8 5-class fused mask to NIfTI preserving the exact reference affine."""
    mask_u8 = _validate_and_cast_mask_uint8(fused_mask, context=f"{case_id}:save_fused")
    aff, _, _ = _validate_affine_matrix(reference_affine, context=f"{case_id}:save_fused_affine")
    out_p = Path(output_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    header = nib.Nifti1Header()
    header.set_data_dtype(np.uint8)
    img = nib.Nifti1Image(mask_u8, aff, header=header)
    img.set_sform(aff, code=1)
    img.set_qform(aff, code=1)
    nib.save(img, str(out_p))
    return out_p
