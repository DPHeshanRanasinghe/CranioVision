"""
CranioVision Milestone 2B.1 — Deterministic v2 preprocessing with exact
native-space restoration.

Isolated from the legacy ``src/cranovision/data/transforms.py`` pipeline
(legacy ``LABEL_MAP``, ``CenterSpatialCropd``, and ``data_split.json`` are
untouched). Uses the canonical five-class specification (``labels_v2.py``)
and the approved patient-grouped manifest (``patient_splits.py``).

Fixed, documented preprocessing contract (``PREPROCESSING_VERSION``):

  1. Channel order     : ``(t1n, t1c, t2w, t2f)`` stacked channel-first ``(C, X, Y, Z)``.
  2. Geometry checks   : all four modalities (and the label, when supplied)
                         must share identical shape and affine (``atol=1e-4``).
  3. Orientation       : reorient to ``RAS`` using pure axis flips/permutations
                         (``nibabel.orientations``; no interpolation).
  4. Spacing           : target ``1.0 x 1.0 x 1.0 mm``. When the input already
                         matches within ``1e-3 mm`` (true for the whole audited
                         cohort), NO resampling is performed. Otherwise images
                         use linear (order 1) and labels nearest-neighbour
                         (order 0) interpolation, recorded in the metadata.
  5. Foreground crop   : bounding box of voxels where ANY MRI channel is non-zero,
                         computed from the images BEFORE normalisation. The
                         segmentation is NEVER used, so image preprocessing is
                         identical whether reference labels are supplied or absent.
  6. Normalisation     : per-channel z-score using float64 statistics over the
                         image-derived foreground mask; voxels outside the mask
                         are set to ``0``.
  7. Padding           : symmetric constant padding (image ``0.0``, label ``0``)
                         so every spatial axis is ``>= 128`` and divisible by ``32``.
                         No centre crop is applied, so the full foreground volume
                         (and every annotated voxel inside it) is preserved.
  8. Dtypes            : image ``float32``; label ``uint8`` with raw values ``0..4``
                         preserved verbatim (validated by ``labels_v2``).
  9. Restoration       : every step is recorded in a JSON-serialisable record and
                         inverted by ``restore_to_native`` (unpad -> uncrop ->
                         optional nearest-neighbour un-resample for labels ->
                         inverse reorientation) onto the original NIfTI shape,
                         affine, and orientation. Voxel-exact restoration is
                         verified for the current no-resampling cohort; resampled
                         inputs retain native output geometry without a general
                         guarantee of exact voxel recovery.
"""
from __future__ import annotations

import copy
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import nibabel as nib
import numpy as np
from nibabel.orientations import (
    aff2axcodes,
    apply_orientation,
    axcodes2ornt,
    inv_ornt_aff,
    io_orientation,
    ornt_transform,
)

from ..analysis.dataset_audit import parse_case_id, resolve_nifti_file
from ..config import RAW_DATA_DIR
from .labels_v2 import (
    LABEL_DEFINITIONS_V2,
    LABEL_SCHEMA_VERSION,
    NUM_CLASSES_V2,
    validate_raw_labels,
)
from .patient_splits import DEFAULT_MANIFEST_PATH, verify_patient_grouped_manifest

PREPROCESSING_VERSION = "cranovision_preproc_v2.0.0"

MODALITY_ORDER_V2: Tuple[str, ...] = ("t1n", "t1c", "t2w", "t2f")
MODALITY_DESCRIPTIONS_V2: Dict[str, str] = {
    "t1n": "Native (pre-contrast) T1-weighted",
    "t1c": "Post-contrast T1-weighted",
    "t2w": "T2-weighted",
    "t2f": "T2-FLAIR",
}
TARGET_AXCODES_V2: Tuple[str, str, str] = ("R", "A", "S")
TARGET_SPACING_MM_V2: Tuple[float, float, float] = (1.0, 1.0, 1.0)
IMAGE_DTYPE_V2 = np.float32
LABEL_DTYPE_V2 = np.uint8

NORMALIZATION_METHOD_V2 = (
    "per-channel z-score (float64 statistics) over the image-derived foreground "
    "mask (any channel != 0); voxels outside the mask set to 0"
)
FOREGROUND_SOURCE_V2 = (
    "MRI images before normalisation: voxels where any of the four channels != 0; "
    "the segmentation mask is never used"
)


class PreprocessingError(ValueError):
    """Raised when an input case violates the v2 preprocessing contract."""


@dataclass(frozen=True)
class PreprocessConfigV2:
    """Immutable, versioned preprocessing configuration."""

    modality_order: Tuple[str, ...] = MODALITY_ORDER_V2
    target_axcodes: Tuple[str, str, str] = TARGET_AXCODES_V2
    target_spacing_mm: Tuple[float, float, float] = TARGET_SPACING_MM_V2
    spacing_tolerance_mm: float = 1e-3
    affine_tolerance: float = 1e-4
    foreground_margin_voxels: int = 0
    pad_divisor: int = 32
    min_spatial_size: Tuple[int, int, int] = (128, 128, 128)
    normalization_eps: float = 1e-8

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        return {k: (list(v) if isinstance(v, tuple) else v) for k, v in d.items()}


DEFAULT_PREPROCESS_CONFIG_V2 = PreprocessConfigV2()


def preprocessing_spec_v2(config: PreprocessConfigV2 = DEFAULT_PREPROCESS_CONFIG_V2) -> Dict[str, Any]:
    """Human- and machine-readable description of the fixed preprocessing contract."""
    return {
        "preprocessing_version": PREPROCESSING_VERSION,
        "label_schema_version": LABEL_SCHEMA_VERSION,
        "channel_order": list(config.modality_order),
        "channel_descriptions": {m: MODALITY_DESCRIPTIONS_V2.get(m, m) for m in config.modality_order},
        "array_layout": "channel-first (C, X, Y, Z); label (1, X, Y, Z)",
        "orientation": "".join(config.target_axcodes) + " (axis flips/permutations only; no interpolation)",
        "spacing_mm": list(config.target_spacing_mm),
        "resampling_policy": (
            f"none when native spacing matches target within {config.spacing_tolerance_mm} mm; "
            "otherwise images linear (order 1), labels nearest-neighbour (order 0)"
        ),
        "foreground_crop": FOREGROUND_SOURCE_V2,
        "foreground_margin_voxels": config.foreground_margin_voxels,
        "normalization": NORMALIZATION_METHOD_V2,
        "padding": (
            f"symmetric constant padding (image 0.0, label 0) to >= {list(config.min_spatial_size)} "
            f"and divisible by {config.pad_divisor}; no centre crop"
        ),
        "image_dtype": np.dtype(IMAGE_DTYPE_V2).name,
        "label_dtype": np.dtype(LABEL_DTYPE_V2).name,
        "label_values": "raw 0..4 preserved verbatim (0=BG, 1=NETC, 2=SNFH, 3=ET, 4=RC)",
        "restoration": (
            "unpad -> uncrop (fill 0) -> nearest-neighbour un-resample for labels if resampled "
            "-> inverse reorientation -> original NIfTI shape, affine, and orientation"
        ),
        "config": config.to_dict(),
    }


# ══════════════════════════════════════════════════════════════════════════════
# CASE PATHS & LOADING
# ══════════════════════════════════════════════════════════════════════════════

def resolve_case_paths_v2(
    case_dir: Path,
    case_id: str,
    *,
    require_label: bool = True,
    modality_order: Sequence[str] = MODALITY_ORDER_V2,
) -> Dict[str, Optional[Path]]:
    """Resolve the four modality NIfTIs (and optionally the segmentation) for one case."""
    case_dir = Path(case_dir)
    paths: Dict[str, Optional[Path]] = {}
    missing: List[str] = []
    for m in modality_order:
        p = resolve_nifti_file(case_dir, case_id, m)
        if p is None:
            missing.append(m)
        paths[m] = p
    seg = resolve_nifti_file(case_dir, case_id, "seg")
    if seg is None and require_label:
        missing.append("seg")
    paths["seg"] = seg
    if missing:
        raise FileNotFoundError(f"[{case_id}] Missing NIfTI file(s): {missing} in {case_dir}")
    return paths


@dataclass
class LoadedCaseV2:
    case_id: str
    image_paths: Tuple[str, ...]
    label_path: Optional[str]
    images: List[np.ndarray]
    image_affines: List[np.ndarray]
    label: Optional[np.ndarray]
    label_affine: Optional[np.ndarray]
    reference_header: Any
    label_header: Any


def _load_volume_float32(path: Path) -> Tuple[np.ndarray, np.ndarray, Any]:
    img = nib.load(str(path))
    arr = img.get_fdata(dtype=np.float32)
    while arr.ndim > 3 and arr.shape[-1] == 1:
        arr = arr[..., 0]
    if arr.ndim != 3:
        raise PreprocessingError(f"Expected 3D volume in {path}, got shape {arr.shape}.")
    return np.ascontiguousarray(arr), np.asarray(img.affine, dtype=np.float64), img.header.copy()


def load_case_v2(
    case_paths: Mapping[str, Optional[Path]],
    *,
    case_id: str = "",
    include_label: bool = True,
    modality_order: Sequence[str] = MODALITY_ORDER_V2,
) -> LoadedCaseV2:
    """Load the four modalities (fixed channel order) and optionally the raw label as float32."""
    images: List[np.ndarray] = []
    affines: List[np.ndarray] = []
    ref_header = None
    for m in modality_order:
        p = case_paths.get(m)
        if p is None:
            raise FileNotFoundError(f"[{case_id}] Missing modality '{m}'.")
        arr, aff, hdr = _load_volume_float32(Path(p))
        images.append(arr)
        affines.append(aff)
        if ref_header is None:
            ref_header = hdr

    label = label_aff = label_hdr = None
    label_path = None
    if include_label:
        seg_p = case_paths.get("seg")
        if seg_p is None:
            raise FileNotFoundError(f"[{case_id}] include_label=True but no segmentation path supplied.")
        label, label_aff, label_hdr = _load_volume_float32(Path(seg_p))
        label_path = str(seg_p)

    return LoadedCaseV2(
        case_id=case_id,
        image_paths=tuple(str(case_paths[m]) for m in modality_order),
        label_path=label_path,
        images=images,
        image_affines=affines,
        label=label,
        label_affine=label_aff,
        reference_header=ref_header,
        label_header=label_hdr,
    )


def check_case_geometry_v2(
    images: Sequence[np.ndarray],
    image_affines: Sequence[np.ndarray],
    label: Optional[np.ndarray] = None,
    label_affine: Optional[np.ndarray] = None,
    *,
    affine_tolerance: float = DEFAULT_PREPROCESS_CONFIG_V2.affine_tolerance,
) -> Dict[str, Any]:
    """Return explicit modality-modality and image-label alignment checks (no raising)."""
    ref_shape = tuple(images[0].shape)
    ref_aff = np.asarray(image_affines[0], dtype=np.float64)
    shapes_ok = all(tuple(a.shape) == ref_shape for a in images)
    mod_aff_diff = max(float(np.max(np.abs(np.asarray(a) - ref_aff))) for a in image_affines)
    report: Dict[str, Any] = {
        "native_shape": list(ref_shape),
        "native_axcodes": "".join(aff2axcodes(ref_aff)),
        "modalities_same_shape": bool(shapes_ok),
        "max_modality_affine_diff": mod_aff_diff,
        "modalities_same_affine": bool(mod_aff_diff <= affine_tolerance),
        "label_supplied": label is not None,
        "label_same_shape": None,
        "max_label_affine_diff": None,
        "label_same_affine": None,
        "label_axcodes": None,
    }
    if label is not None:
        report["label_same_shape"] = bool(tuple(label.shape) == ref_shape)
        if label_affine is not None:
            lad = float(np.max(np.abs(np.asarray(label_affine, dtype=np.float64) - ref_aff)))
            report["max_label_affine_diff"] = lad
            report["label_same_affine"] = bool(lad <= affine_tolerance)
            report["label_axcodes"] = "".join(aff2axcodes(np.asarray(label_affine)))
        else:
            report["label_same_affine"] = True
            report["label_axcodes"] = report["native_axcodes"]
    report["modalities_aligned"] = bool(report["modalities_same_shape"] and report["modalities_same_affine"])
    report["image_label_aligned"] = (
        None if label is None else bool(report["label_same_shape"] and report["label_same_affine"])
    )
    return report


def _raise_on_geometry(report: Mapping[str, Any], case_id: str) -> None:
    problems = []
    if not report["modalities_same_shape"]:
        problems.append("modality shapes differ")
    if not report["modalities_same_affine"]:
        problems.append(f"modality affines differ (max diff {report['max_modality_affine_diff']:.3g})")
    if report["label_supplied"]:
        if not report["label_same_shape"]:
            problems.append("label shape differs from images")
        if not report["label_same_affine"]:
            problems.append(f"label affine differs from images (max diff {report['max_label_affine_diff']:.3g})")
    if problems:
        raise PreprocessingError(f"[{case_id}] Geometry check failed: {'; '.join(problems)}.")


# ══════════════════════════════════════════════════════════════════════════════
# CORE PREPROCESSING
# ══════════════════════════════════════════════════════════════════════════════

@dataclass
class PreprocessResultV2:
    image: np.ndarray                      # (C, X, Y, Z) float32
    label: Optional[np.ndarray]            # (1, X, Y, Z) uint8 or None
    foreground_mask: np.ndarray            # (X, Y, Z) bool, image-derived
    record: Dict[str, Any]


def _zooms_from_affine(affine: np.ndarray) -> Tuple[float, float, float]:
    z = np.sqrt((np.asarray(affine, dtype=np.float64)[:3, :3] ** 2).sum(axis=0))
    return (float(z[0]), float(z[1]), float(z[2]))


def _resample_axis_aligned(
    vol: np.ndarray,
    scale: Sequence[float],
    output_shape: Sequence[int],
    order: int,
) -> np.ndarray:
    """
    Axis-aligned resampling with voxel-centre alignment:
    ``input_index = (output_index + 0.5) * scale - 0.5``.
    ``order=0`` is nearest-neighbour (labels); ``order=1`` is linear (images).
    """
    from scipy import ndimage

    scale_arr = np.asarray(scale, dtype=np.float64)
    offset = 0.5 * scale_arr - 0.5
    return ndimage.affine_transform(
        vol,
        matrix=np.diag(scale_arr),
        offset=offset,
        output_shape=tuple(int(s) for s in output_shape),
        order=int(order),
        mode="nearest",
        prefilter=False,
    )


def _class_counts(lbl: np.ndarray) -> Dict[str, int]:
    vals, cnts = np.unique(np.asarray(lbl), return_counts=True)
    by = {int(v): int(c) for v, c in zip(vals.tolist(), cnts.tolist())}
    return {LABEL_DEFINITIONS_V2[i].code: by.get(i, 0) for i in range(NUM_CLASSES_V2)}


def _bbox_of_mask(mask: np.ndarray) -> Optional[Tuple[List[int], List[int]]]:
    if not mask.any():
        return None
    starts, ends = [], []
    for ax in range(3):
        other = tuple(a for a in range(3) if a != ax)
        idx = np.nonzero(mask.any(axis=other))[0]
        starts.append(int(idx[0]))
        ends.append(int(idx[-1]) + 1)
    return starts, ends


def _to_uint8_labels(label: np.ndarray, case_id: str) -> np.ndarray:
    lbl = np.asarray(label)
    if lbl.dtype == np.bool_:
        raise PreprocessingError(f"[{case_id}] Boolean label masks are not valid 5-class labels.")
    validate_raw_labels(lbl, context=case_id)
    if np.issubdtype(lbl.dtype, np.floating):
        return np.rint(lbl).astype(LABEL_DTYPE_V2)
    return lbl.astype(LABEL_DTYPE_V2)


def preprocess_case(
    images: Sequence[np.ndarray],
    affine: np.ndarray,
    label: Optional[np.ndarray] = None,
    *,
    label_affine: Optional[np.ndarray] = None,
    case_id: str = "",
    config: PreprocessConfigV2 = DEFAULT_PREPROCESS_CONFIG_V2,
) -> PreprocessResultV2:
    """
    Apply the fixed v2 preprocessing contract to one case.

    ``images`` must be the four native 3D modality arrays in ``config.modality_order``
    sharing ``affine``. ``label`` (optional) is the raw native segmentation. The image
    path never reads ``label``; the crop is derived from the images only.
    """
    cfg = config
    n_ch = len(cfg.modality_order)
    if len(images) != n_ch:
        raise PreprocessingError(f"[{case_id}] Expected {n_ch} channels {cfg.modality_order}, got {len(images)}.")
    arrs = [np.asarray(a) for a in images]
    native_shape = tuple(int(s) for s in arrs[0].shape)
    if any(a.ndim != 3 for a in arrs) or any(tuple(a.shape) != native_shape for a in arrs):
        raise PreprocessingError(f"[{case_id}] All channels must be 3D with identical shape; got {[a.shape for a in arrs]}.")
    affine = np.asarray(affine, dtype=np.float64)
    if affine.shape != (4, 4) or not np.all(np.isfinite(affine)):
        raise PreprocessingError(f"[{case_id}] Invalid affine: {affine}.")

    img = np.stack([a.astype(IMAGE_DTYPE_V2, copy=False) for a in arrs], axis=0)
    nonfinite = (~np.isfinite(img)).reshape(n_ch, -1).sum(axis=1)
    if np.any(nonfinite):
        raise PreprocessingError(
            f"[{case_id}] Non-finite image values per channel {dict(zip(cfg.modality_order, nonfinite.tolist()))}."
        )

    # ── 1. Orientation (pure flips / permutations) ─────────────────────────
    src_ornt = io_orientation(affine)
    tgt_ornt = axcodes2ornt(cfg.target_axcodes)
    xform = ornt_transform(src_ornt, tgt_ornt)
    img_ras = np.ascontiguousarray(np.stack([apply_orientation(img[c], xform) for c in range(n_ch)], axis=0))
    affine_ras = affine @ inv_ornt_aff(xform, native_shape)
    ras_shape = tuple(int(s) for s in img_ras.shape[1:])

    # ── 2. Spacing (no resampling when already at target) ──────────────────
    zooms_ras = _zooms_from_affine(affine_ras)
    needs_resample = any(
        abs(z - t) > cfg.spacing_tolerance_mm for z, t in zip(zooms_ras, cfg.target_spacing_mm)
    )
    if needs_resample:
        scale = [t / z for t, z in zip(cfg.target_spacing_mm, zooms_ras)]
        rs_shape = tuple(max(1, int(round(s * z / t))) for s, z, t in zip(ras_shape, zooms_ras, cfg.target_spacing_mm))
        img_rs = np.stack(
            [_resample_axis_aligned(img_ras[c], scale, rs_shape, order=1) for c in range(n_ch)], axis=0
        ).astype(IMAGE_DTYPE_V2)
        m = np.eye(4)
        m[:3, :3] = np.diag(scale)
        m[:3, 3] = 0.5 * np.asarray(scale) - 0.5
        affine_rs = affine_ras @ m
    else:
        scale = [1.0, 1.0, 1.0]
        rs_shape = ras_shape
        img_rs = img_ras
        affine_rs = affine_ras

    # ── 3. Foreground crop from images BEFORE normalisation ────────────────
    fg_full = np.any(img_rs != 0, axis=0)
    bb = _bbox_of_mask(fg_full)
    if bb is None:
        raise PreprocessingError(f"[{case_id}] Image foreground is empty (all channels zero).")
    mg = int(cfg.foreground_margin_voxels)
    starts = [max(0, s - mg) for s in bb[0]]
    ends = [min(n, e + mg) for e, n in zip(bb[1], rs_shape)]
    sl = tuple(slice(s, e) for s, e in zip(starts, ends))
    img_c = img_rs[(slice(None),) + sl]
    fg_c = fg_full[sl]
    crop_shape = tuple(int(e - s) for s, e in zip(starts, ends))

    # ── 4. Per-channel z-score over image-derived foreground ───────────────
    img_n = np.zeros(img_c.shape, dtype=IMAGE_DTYPE_V2)
    norm_stats: List[Dict[str, Any]] = []
    n_fg = int(fg_c.sum())
    for c, mod in enumerate(cfg.modality_order):
        vals = img_c[c][fg_c].astype(np.float64)
        mean = float(vals.mean())
        std = float(vals.std())
        degenerate = bool(std < cfg.normalization_eps)
        if not degenerate:
            ch = img_n[c]
            ch[fg_c] = ((vals - mean) / std).astype(IMAGE_DTYPE_V2)
        norm_stats.append({"modality": mod, "mean": mean, "std": std, "n_voxels": n_fg, "degenerate": degenerate})

    # ── 5. Symmetric padding (>= min size, divisible by pad_divisor) ────────
    div = int(cfg.pad_divisor)
    final_shape = tuple(
        int(max(mn, int(np.ceil(cs / div)) * div)) for cs, mn in zip(crop_shape, cfg.min_spatial_size)
    )
    pad_before = [int((fs - cs) // 2) for fs, cs in zip(final_shape, crop_shape)]
    pad_after = [int(fs - cs - pb) for fs, cs, pb in zip(final_shape, crop_shape, pad_before)]
    pad_spec = list(zip(pad_before, pad_after))
    img_p = np.pad(img_n, [(0, 0)] + pad_spec, mode="constant", constant_values=0.0).astype(IMAGE_DTYPE_V2)
    fg_p = np.pad(fg_c, pad_spec, mode="constant", constant_values=False)

    t = np.eye(4)
    t[:3, 3] = np.asarray(starts, dtype=np.float64) - np.asarray(pad_before, dtype=np.float64)
    affine_pp = affine_rs @ t

    image_pipeline: Dict[str, Any] = {
        "modality_order": list(cfg.modality_order),
        "n_channels": n_ch,
        "native": {
            "shape": list(native_shape),
            "affine": affine.tolist(),
            "axcodes": "".join(aff2axcodes(affine)),
            "zooms_mm": list(_zooms_from_affine(affine)),
        },
        "orientation": {
            "target_axcodes": "".join(cfg.target_axcodes),
            "ornt_transform": xform.tolist(),
            "ras_shape": list(ras_shape),
            "ras_affine": affine_ras.tolist(),
            "interpolation": "none (axis flips/permutations only)",
        },
        "spacing": {
            "zooms_mm_after_orientation": list(zooms_ras),
            "target_spacing_mm": list(cfg.target_spacing_mm),
            "resampled": bool(needs_resample),
            "scale_input_per_output_voxel": [float(s) for s in scale],
            "resampled_shape": list(rs_shape),
            "resampled_affine": affine_rs.tolist(),
            "image_interpolation": "linear (order 1)" if needs_resample else "none",
            "label_interpolation": "nearest-neighbour (order 0)" if needs_resample else "none",
        },
        "foreground_crop": {
            "source": FOREGROUND_SOURCE_V2,
            "margin_voxels": mg,
            "bbox_start": starts,
            "bbox_end_exclusive": ends,
            "crop_shape": list(crop_shape),
            "n_foreground_voxels": n_fg,
        },
        "normalization": {"method": NORMALIZATION_METHOD_V2, "per_channel": norm_stats},
        "padding": {
            "pad_divisor": div,
            "min_spatial_size": list(cfg.min_spatial_size),
            "pad_before": pad_before,
            "pad_after": pad_after,
            "final_shape": list(final_shape),
            "mode": "constant",
            "image_value": 0.0,
            "label_value": 0,
        },
        "output": {
            "image_shape": [n_ch] + list(final_shape),
            "image_dtype": np.dtype(IMAGE_DTYPE_V2).name,
            "label_shape": [1] + list(final_shape),
            "label_dtype": np.dtype(LABEL_DTYPE_V2).name,
            "preprocessed_affine": affine_pp.tolist(),
        },
    }

    # ── Label path (never influences the image path) ──────────────────────
    label_out: Optional[np.ndarray] = None
    label_pipeline: Optional[Dict[str, Any]] = None
    if label is not None:
        lbl_arr = np.asarray(label)
        if tuple(lbl_arr.shape) != native_shape:
            raise PreprocessingError(
                f"[{case_id}] Label shape {lbl_arr.shape} does not match image shape {native_shape}."
            )
        if label_affine is not None:
            lad = float(np.max(np.abs(np.asarray(label_affine, dtype=np.float64) - affine)))
            if lad > cfg.affine_tolerance:
                raise PreprocessingError(f"[{case_id}] Label affine differs from image affine (max diff {lad:.3g}).")
        lbl_u8 = _to_uint8_labels(lbl_arr, case_id)
        counts_native = _class_counts(lbl_u8)
        lbl_ras = np.ascontiguousarray(apply_orientation(lbl_u8, xform)).astype(LABEL_DTYPE_V2)
        if needs_resample:
            lbl_rs = _resample_axis_aligned(lbl_ras, scale, rs_shape, order=0).astype(LABEL_DTYPE_V2)
        else:
            lbl_rs = lbl_ras
        counts_before_crop = _class_counts(lbl_rs)
        lbl_c = lbl_rs[sl]
        lbl_p = np.pad(lbl_c, pad_spec, mode="constant", constant_values=0).astype(LABEL_DTYPE_V2)
        counts_pp = _class_counts(lbl_p)
        loss = {k: int(counts_before_crop[k] - counts_pp[k]) for k in counts_pp if k != "BG"}

        fg_lbl = lbl_rs > 0
        outside_fg = int(np.count_nonzero(fg_lbl & ~fg_full))
        lbb = _bbox_of_mask(fg_lbl)
        if lbb is not None:
            min_to_crop = int(min(min(ls - s, e - le) for ls, le, s, e in zip(lbb[0], lbb[1], starts, ends)))
            min_to_vol = int(min(min(ls, n - le) for ls, le, n in zip(lbb[0], lbb[1], rs_shape)))
        else:
            min_to_crop = min_to_vol = None

        label_out = lbl_p[None]
        label_pipeline = {
            "label_schema_version": LABEL_SCHEMA_VERSION,
            "counts_native": counts_native,
            "counts_after_orientation_spacing": counts_before_crop,
            "counts_preprocessed": counts_pp,
            "voxels_lost_by_crop": loss,
            "total_foreground_voxels_lost": int(sum(loss.values())),
            "label_voxels_outside_image_foreground": outside_fg,
            "label_bbox_start": None if lbb is None else lbb[0],
            "label_bbox_end_exclusive": None if lbb is None else lbb[1],
            "min_label_distance_to_crop_boundary_vox": min_to_crop,
            "min_label_distance_to_volume_edge_vox": min_to_vol,
        }

    record = {
        "preprocessing_version": PREPROCESSING_VERSION,
        "label_schema_version": LABEL_SCHEMA_VERSION,
        "case_id": case_id,
        "config": cfg.to_dict(),
        "image_pipeline": image_pipeline,
        "label_supplied": label is not None,
        "label_pipeline": label_pipeline,
    }
    return PreprocessResultV2(image=img_p, label=label_out, foreground_mask=fg_p, record=record)


def preprocess_loaded_case(
    loaded: LoadedCaseV2,
    *,
    include_label: bool = True,
    config: PreprocessConfigV2 = DEFAULT_PREPROCESS_CONFIG_V2,
) -> PreprocessResultV2:
    """Strict geometry validation followed by ``preprocess_case``."""
    use_label = include_label and loaded.label is not None
    report = check_case_geometry_v2(
        loaded.images,
        loaded.image_affines,
        loaded.label if use_label else None,
        loaded.label_affine if use_label else None,
        affine_tolerance=config.affine_tolerance,
    )
    _raise_on_geometry(report, loaded.case_id)
    return preprocess_case(
        loaded.images,
        loaded.image_affines[0],
        loaded.label if use_label else None,
        label_affine=loaded.label_affine if use_label else None,
        case_id=loaded.case_id,
        config=config,
    )


def preprocess_case_from_paths(
    case_paths: Mapping[str, Optional[Path]],
    *,
    case_id: str = "",
    include_label: bool = True,
    config: PreprocessConfigV2 = DEFAULT_PREPROCESS_CONFIG_V2,
) -> PreprocessResultV2:
    loaded = load_case_v2(case_paths, case_id=case_id, include_label=include_label, modality_order=config.modality_order)
    return preprocess_loaded_case(loaded, include_label=include_label, config=config)


# ══════════════════════════════════════════════════════════════════════════════
# NATIVE-SPACE RESTORATION
# ══════════════════════════════════════════════════════════════════════════════

def apply_record_orientation(volume: np.ndarray, record: Mapping[str, Any]) -> np.ndarray:
    """Reorient a native 3D volume to the record's target orientation (display helper)."""
    xform = np.asarray(record["image_pipeline"]["orientation"]["ornt_transform"])
    return np.ascontiguousarray(apply_orientation(np.asarray(volume), xform))


def preprocessed_to_oriented_index(ijk_pp: Sequence[int], record: Mapping[str, Any]) -> Tuple[int, int, int]:
    """Map a preprocessed-grid voxel index to the oriented (and resampled) full grid."""
    ip = record["image_pipeline"]
    s = ip["foreground_crop"]["bbox_start"]
    pb = ip["padding"]["pad_before"]
    return tuple(int(i) - int(b) + int(st) for i, b, st in zip(ijk_pp, pb, s))  # type: ignore[return-value]


def oriented_to_preprocessed_index(ijk_or: Sequence[int], record: Mapping[str, Any]) -> Tuple[int, int, int]:
    ip = record["image_pipeline"]
    s = ip["foreground_crop"]["bbox_start"]
    pb = ip["padding"]["pad_before"]
    return tuple(int(i) - int(st) + int(b) for i, b, st in zip(ijk_or, pb, s))  # type: ignore[return-value]


def restore_to_native(
    array: Any,
    record: Mapping[str, Any],
    *,
    is_label: bool,
) -> np.ndarray:
    """
    Invert the recorded v2 preprocessing for a preprocessed-grid array.

    Accepts ``(X, Y, Z)``, ``(1, X, Y, Z)``, or ``(C, X, Y, Z)`` (numpy or torch).
    Labels are validated against ``0..4``, restored with nearest-neighbour logic only,
    and returned as ``uint8``; images are returned as ``float32``.
    """
    if hasattr(array, "detach"):
        array = array.detach().cpu().numpy()
    arr = np.asarray(array)
    ip = record["image_pipeline"]
    final_shape = tuple(ip["padding"]["final_shape"])
    if arr.ndim not in (3, 4) or tuple(arr.shape[-3:]) != final_shape:
        raise PreprocessingError(
            f"Array shape {arr.shape} incompatible with preprocessed grid {final_shape}."
        )
    if is_label:
        if arr.dtype == np.bool_:
            arr = arr.astype(LABEL_DTYPE_V2)
        validate_raw_labels(arr, context=f"{record.get('case_id', '')}:restore")
        arr = (np.rint(arr) if np.issubdtype(arr.dtype, np.floating) else arr).astype(LABEL_DTYPE_V2)
        out_dtype = LABEL_DTYPE_V2
    else:
        arr = arr.astype(IMAGE_DTYPE_V2, copy=False)
        out_dtype = IMAGE_DTYPE_V2

    channel_first = arr.ndim == 4
    vols = arr if channel_first else arr[None]

    pb = ip["padding"]["pad_before"]
    cs = ip["foreground_crop"]["crop_shape"]
    starts = ip["foreground_crop"]["bbox_start"]
    ends = ip["foreground_crop"]["bbox_end_exclusive"]
    rs_shape = tuple(ip["spacing"]["resampled_shape"])
    ras_shape = tuple(ip["orientation"]["ras_shape"])
    native_shape = tuple(ip["native"]["shape"])
    resampled = bool(ip["spacing"]["resampled"])
    native_affine = np.asarray(ip["native"]["affine"], dtype=np.float64)
    inv_xform = ornt_transform(axcodes2ornt(tuple(ip["orientation"]["target_axcodes"])), io_orientation(native_affine))

    restored: List[np.ndarray] = []
    for v in vols:
        v_c = v[pb[0]:pb[0] + cs[0], pb[1]:pb[1] + cs[1], pb[2]:pb[2] + cs[2]]
        full = np.zeros(rs_shape, dtype=out_dtype)
        full[starts[0]:ends[0], starts[1]:ends[1], starts[2]:ends[2]] = v_c
        if resampled:
            inv_scale = [1.0 / s for s in ip["spacing"]["scale_input_per_output_voxel"]]
            full = _resample_axis_aligned(full, inv_scale, ras_shape, order=0 if is_label else 1).astype(out_dtype)
        nat = np.ascontiguousarray(apply_orientation(full, inv_xform)).astype(out_dtype)
        if tuple(nat.shape) != native_shape:
            raise PreprocessingError(f"Restored shape {nat.shape} != native shape {native_shape}.")
        restored.append(nat)
    return np.stack(restored, axis=0) if channel_first else restored[0]


def restore_label_to_native_nifti(
    label_pp: Any,
    record: Mapping[str, Any],
    *,
    reference_header: Any = None,
) -> nib.Nifti1Image:
    """Restore a preprocessed-grid label/prediction to a NIfTI with the original affine."""
    data = restore_to_native(label_pp, record, is_label=True)
    if data.ndim == 4:
        if data.shape[0] != 1:
            raise PreprocessingError("Label restoration expects a single channel.")
        data = data[0]
    affine = np.asarray(record["image_pipeline"]["native"]["affine"], dtype=np.float64)
    header = copy.deepcopy(reference_header) if reference_header is not None else None
    img = nib.Nifti1Image(data, affine, header=header)
    img.set_data_dtype(LABEL_DTYPE_V2)
    img.header.set_slope_inter(1.0, 0.0)
    return img


def denormalize_native_image(
    restored_image: np.ndarray,
    restored_foreground: np.ndarray,
    record: Mapping[str, Any],
) -> np.ndarray:
    """Undo z-scoring on restored native-grid images (inside the image foreground only)."""
    stats = record["image_pipeline"]["normalization"]["per_channel"]
    out = np.zeros(restored_image.shape, dtype=np.float64)
    mask = np.asarray(restored_foreground, dtype=bool)
    for c, st in enumerate(stats):
        out[c][mask] = restored_image[c][mask].astype(np.float64) * st["std"] + st["mean"]
    return out


# ══════════════════════════════════════════════════════════════════════════════
# MANIFEST INTEGRATION
# ══════════════════════════════════════════════════════════════════════════════

def load_verified_manifest_v2(
    manifest_path: Path = DEFAULT_MANIFEST_PATH,
    expected_case_records: Optional[Sequence[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """Load the approved patient-grouped manifest and refuse to proceed unless it verifies."""
    manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    ver = verify_patient_grouped_manifest(manifest, expected_case_records=expected_case_records)
    if not ver["all_passed"]:
        raise PreprocessingError(f"Manifest {manifest_path} failed verification: {ver['errors'][:5]}")
    return manifest


def manifest_all_case_ids(manifest: Mapping[str, Any]) -> List[str]:
    f0 = manifest["folds"][0]
    return sorted(set(f0["train_cases"]) | set(f0["val_cases"]) | set(f0["test_cases"]))


def build_manifest_case_dicts_v2(
    manifest: Mapping[str, Any],
    fold: int,
    partition: str,
    *,
    data_dir: Path = RAW_DATA_DIR,
    require_label: bool = True,
) -> List[Dict[str, Any]]:
    """Return case dicts (fixed channel order) for one fold partition of the manifest."""
    if partition not in ("train", "val", "test"):
        raise ValueError(f"partition must be train/val/test, got {partition!r}")
    folds = {f["fold"]: f for f in manifest["folds"]}
    if fold not in folds:
        raise ValueError(f"Fold {fold} not in manifest (available: {sorted(folds)}).")
    out: List[Dict[str, Any]] = []
    for cid in folds[fold][f"{partition}_cases"]:
        paths = resolve_case_paths_v2(Path(data_dir) / cid, cid, require_label=require_label)
        out.append(
            {
                "case_id": cid,
                "patient_id": parse_case_id(cid)[0],
                "fold": int(fold),
                "partition": partition,
                "image": [str(paths[m]) for m in MODALITY_ORDER_V2],
                "label": str(paths["seg"]) if paths.get("seg") is not None else None,
            }
        )
    return out
