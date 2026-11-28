"""
CranioVision Milestone 2A — Canonical BraTS-GLI 2024 Five-Class Label Specification.

Isolated from legacy ``config.LABEL_MAP`` / ``training/metrics.py`` so legacy
checkpoints, inference, and demo artifacts remain untouched.

Raw BraTS-GLI 2024 post-treatment adult glioma labels (preserved verbatim):
  - 0 : BG   (Background)
  - 1 : NETC (Non-Enhancing Tumor Core)
  - 2 : SNFH (Surrounding Non-Enhancing FLAIR Hyperintensity)
  - 3 : ET   (Enhancing Tissue)
  - 4 : RC   (Resection Cavity)

Primary evaluation regions (de Verdier et al., 2024):
  - ET : {3}
  - TC : {1, 3}        (NETC + ET; RC strictly excluded)
  - WT : {1, 2, 3}     (NETC + SNFH + ET; RC strictly excluded)
  - RC : {4}           (Resection Cavity; separate post-treatment compartment)

Unexpected, non-integer, or non-finite labels are rejected explicitly via
``ValueError`` rather than silently remapped or dropped.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, FrozenSet, Mapping, Optional, Sequence, Tuple, Union

import numpy as np

LABEL_SCHEMA_VERSION = "brats_gli_2024_5class_v1"
NUM_CLASSES_V2 = 5
VALID_RAW_LABELS_V2: FrozenSet[int] = frozenset({0, 1, 2, 3, 4})
FOREGROUND_LABELS_V2: Tuple[int, ...] = (1, 2, 3, 4)

# Explicit identity mapping preserving all five raw BraTS-GLI 2024 labels 0..4
RAW_LABEL_MAP_V2: Dict[int, int] = {0: 0, 1: 1, 2: 2, 3: 3, 4: 4}


@dataclass(frozen=True)
class LabelDefinition:
    index: int
    code: str
    name: str
    hex_color: str
    description: str


LABEL_DEFINITIONS_V2: Dict[int, LabelDefinition] = {
    0: LabelDefinition(
        index=0,
        code="BG",
        name="Background",
        hex_color="#111827",
        description="Unlabeled brain tissue and air outside the four annotated compartments.",
    ),
    1: LabelDefinition(
        index=1,
        code="NETC",
        name="Non-Enhancing Tumor Core",
        hex_color="#00E5FF",
        description="Non-enhancing necrotic or cystic core components of the tumor.",
    ),
    2: LabelDefinition(
        index=2,
        code="SNFH",
        name="Surrounding Non-Enhancing FLAIR Hyperintensity",
        hex_color="#FFD700",
        description="Peritumoral FLAIR hyperintensity (edema, infiltrating tumor, or post-treatment change).",
    ),
    3: LabelDefinition(
        index=3,
        code="ET",
        name="Enhancing Tissue",
        hex_color="#FF3B30",
        description="Contrast-enhancing tissue on post-contrast T1c.",
    ),
    4: LabelDefinition(
        index=4,
        code="RC",
        name="Resection Cavity",
        hex_color="#A855F7",
        description="Post-surgical resection cavity; excluded from TC and WT.",
    ),
}

CLASS_CODES_V2: Tuple[str, ...] = tuple(LABEL_DEFINITIONS_V2[i].code for i in range(NUM_CLASSES_V2))
CLASS_NAMES_V2: Tuple[str, ...] = tuple(LABEL_DEFINITIONS_V2[i].name for i in range(NUM_CLASSES_V2))

# Canonical BraTS-GLI 2024 evaluation regions (RC strictly excluded from TC and WT)
EVAL_REGIONS_V2: Dict[str, FrozenSet[int]] = {
    "ET": frozenset({3}),
    "TC": frozenset({1, 3}),
    "WT": frozenset({1, 2, 3}),
    "RC": frozenset({4}),
}

# Full 6-subregion BraTS-GLI 2024 set (primary 4 + atomic NETC & SNFH)
ALL_BRATS_2024_SUBREGIONS_V2: Dict[str, FrozenSet[int]] = {
    "ET": frozenset({3}),
    "NETC": frozenset({1}),
    "SNFH": frozenset({2}),
    "RC": frozenset({4}),
    "TC": frozenset({1, 3}),
    "WT": frozenset({1, 2, 3}),
}

REGION_ORDER_V2: Tuple[str, ...] = ("ET", "TC", "WT", "RC")

REGION_COLORS_V2: Dict[str, str] = {
    "ET": "#FF3B30",
    "TC": "#F97316",
    "WT": "#10B981",
    "RC": "#A855F7",
    "NETC": "#00E5FF",
    "SNFH": "#FFD700",
}


def _to_numpy(mask: Any) -> Tuple[np.ndarray, bool]:
    """Return ``(np_array, is_torch_tensor)`` without mutating the input."""
    if hasattr(mask, "detach") and hasattr(mask, "cpu"):
        return mask.detach().cpu().numpy(), True
    return np.asarray(mask), False


def validate_raw_labels(
    mask: Any,
    *,
    allowed_labels: FrozenSet[int] = VALID_RAW_LABELS_V2,
    context: str = "",
) -> Any:
    """
    Validate that ``mask`` contains only finite integer values in ``{0, 1, 2, 3, 4}``.

    Rejects NaN/Inf, fractional floating-point values, negative values, or any
    integer outside ``allowed_labels`` by raising ``ValueError`` with clear context.
    Returns the original ``mask`` unchanged on success.
    """
    prefix = f"[{context}] " if context else ""
    arr, _ = _to_numpy(mask)

    if arr.size == 0:
        raise ValueError(f"{prefix}Segmentation mask is empty (shape={arr.shape}).")

    if np.issubdtype(arr.dtype, np.bool_):
        raise ValueError(
            f"{prefix}Expected integer multi-class label mask in {sorted(allowed_labels)}, got bool dtype."
        )

    if np.issubdtype(arr.dtype, np.floating):
        if not np.all(np.isfinite(arr)):
            n_nan = int(np.isnan(arr).sum())
            n_inf = int(np.isinf(arr).sum())
            raise ValueError(
                f"{prefix}Segmentation mask contains non-finite values (NaN={n_nan}, Inf={n_inf})."
            )
        rounded = np.rint(arr)
        if not np.array_equal(arr, rounded):
            bad_vals = sorted({float(v) for v in np.unique(arr[arr != rounded])[:10]})
            raise ValueError(
                f"{prefix}Segmentation mask contains non-integer label values: {bad_vals}."
            )
        int_arr = rounded.astype(np.int64)
    elif np.issubdtype(arr.dtype, np.integer):
        int_arr = arr.astype(np.int64, copy=False)
    else:
        raise ValueError(f"{prefix}Unsupported segmentation mask dtype: {arr.dtype}.")

    unique_vals = [int(v) for v in np.unique(int_arr).tolist()]
    unexpected = sorted(set(unique_vals) - set(allowed_labels))
    if unexpected:
        raise ValueError(
            f"{prefix}Unexpected raw label value(s) {unexpected}; "
            f"allowed labels for {LABEL_SCHEMA_VERSION} are {sorted(allowed_labels)}."
        )

    return mask


def build_region_mask(
    mask: Any,
    label_ids: Union[Sequence[int], FrozenSet[int]],
    *,
    validate: bool = True,
    context: str = "",
) -> Any:
    """
    Build a boolean binary mask for a single region defined by ``label_ids``.

    Preserves array type (``torch.Tensor`` -> ``torch.bool`` tensor on same
    device; ``numpy.ndarray`` -> ``np.bool_`` array).
    """
    if validate:
        validate_raw_labels(mask, context=context)

    ids_tuple = tuple(sorted(int(v) for v in label_ids))
    invalid_ids = sorted(set(ids_tuple) - set(VALID_RAW_LABELS_V2))
    if invalid_ids:
        raise ValueError(
            f"Region references invalid label IDs {invalid_ids}; allowed: {sorted(VALID_RAW_LABELS_V2)}."
        )

    if hasattr(mask, "detach") and hasattr(mask, "device"):
        import torch

        out = torch.zeros_like(mask, dtype=torch.bool)
        for lbl in ids_tuple:
            out |= (mask == lbl)
        return out

    arr = np.asarray(mask)
    if np.issubdtype(arr.dtype, np.floating):
        arr = np.rint(arr).astype(np.int64)
    return np.isin(arr, ids_tuple)


def build_region_masks(
    mask: Any,
    regions: Mapping[str, Union[Sequence[int], FrozenSet[int]]] = EVAL_REGIONS_V2,
    *,
    validate: bool = True,
    context: str = "",
) -> Dict[str, Any]:
    """
    Convert a 5-class integer segmentation mask into binary masks for each
    requested evaluation region (default: ``ET``, ``TC``, ``WT``, ``RC``).
    """
    if validate:
        validate_raw_labels(mask, context=context)

    return {
        name: build_region_mask(mask, label_ids, validate=False, context=context)
        for name, label_ids in regions.items()
    }


def summarize_mask_labels_and_regions(
    mask: Any,
    *,
    voxel_volume_mm3: float = 1.0,
    context: str = "",
) -> Dict[str, Any]:
    """
    Validate raw labels and return exact per-label and per-region voxel counts
    and volumes (cm³) under the canonical BraTS-GLI 2024 specification.
    """
    validate_raw_labels(mask, context=context)
    arr, _ = _to_numpy(mask)
    if np.issubdtype(arr.dtype, np.floating):
        int_arr = np.rint(arr).astype(np.int64)
    else:
        int_arr = arr.astype(np.int64, copy=False)

    vox_cm3 = float(voxel_volume_mm3) / 1000.0
    raw_counts = {
        LABEL_DEFINITIONS_V2[i].code: int(np.count_nonzero(int_arr == i))
        for i in range(NUM_CLASSES_V2)
    }
    raw_volumes = {k: round(v * vox_cm3, 6) for k, v in raw_counts.items()}

    region_masks = build_region_masks(int_arr, EVAL_REGIONS_V2, validate=False)
    region_counts = {name: int(np.count_nonzero(rm)) for name, rm in region_masks.items()}
    region_volumes = {k: round(v * vox_cm3, 6) for k, v in region_counts.items()}

    return {
        "schema_version": LABEL_SCHEMA_VERSION,
        "raw_voxels": raw_counts,
        "raw_volumes_cm3": raw_volumes,
        "region_voxels": region_counts,
        "region_volumes_cm3": region_volumes,
    }


class ValidateRawLabelsV2d:
    """
    Dictionary-style transform (compatible with MONAI ``Compose`` pipelines) that
    preserves raw labels ``0..4`` verbatim as integer arrays/tensors and rejects
    any unexpected, fractional, or non-finite label values.
    """

    def __init__(
        self,
        keys: Sequence[str] = ("label",),
        allow_missing_keys: bool = True,
        allowed_labels: FrozenSet[int] = VALID_RAW_LABELS_V2,
    ) -> None:
        self.keys = tuple(keys)
        self.allow_missing_keys = bool(allow_missing_keys)
        self.allowed_labels = frozenset(allowed_labels)

    def __call__(self, data: Mapping[str, Any]) -> Dict[str, Any]:
        out = dict(data)
        case_id = str(out.get("case_id", ""))
        for key in self.keys:
            if key not in out:
                if self.allow_missing_keys:
                    continue
                raise KeyError(f"Missing required label key '{key}' in sample dict.")
            ctx = f"{case_id}:{key}" if case_id else key
            validate_raw_labels(out[key], allowed_labels=self.allowed_labels, context=ctx)
        return out


def label_schema_to_dict() -> Dict[str, Any]:
    """Serialize the canonical 5-class specification to a JSON-friendly dictionary."""
    return {
        "schema_version": LABEL_SCHEMA_VERSION,
        "num_classes": NUM_CLASSES_V2,
        "raw_label_map": {str(k): int(v) for k, v in RAW_LABEL_MAP_V2.items()},
        "allowed_raw_labels": sorted(VALID_RAW_LABELS_V2),
        "reject_unexpected_labels": True,
        "classes": {
            str(idx): {
                "code": d.code,
                "name": d.name,
                "hex_color": d.hex_color,
                "description": d.description,
            }
            for idx, d in LABEL_DEFINITIONS_V2.items()
        },
        "eval_regions": {
            name: sorted(lbls) for name, lbls in EVAL_REGIONS_V2.items()
        },
        "all_brats_2024_subregions": {
            name: sorted(lbls) for name, lbls in ALL_BRATS_2024_SUBREGIONS_V2.items()
        },
        "rc_excluded_from_tc_and_wt": True,
    }
